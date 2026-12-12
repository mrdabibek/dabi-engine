//! Editor scene-to-draws conversion benchmark: a loaded
//! `CanonicalScene` through the public, CPU-only
//! `dabi_editor::viewport_mesh_worlds` path (static or posed local
//! matrices per node, one union orbit fit over every entry's world
//! bounds, per-mesh live base-colour resolution, skin-matrix branch
//! when a mesh carries skinning data) followed by
//! `dabi_editor::render_mesh_draws` to borrowed `dabi_render` draws.
//!
//! API probe note: the shared core `compute_mesh_draws` in
//! `src/lib.rs` is private (`fn`, not `pub`), so an external bench
//! crate cannot call it directly. Its production entry point
//! `viewport_mesh_worlds` is `pub` and delegates to it with
//! `pie_override = None, static_locals = None`; this bench drives
//! that entry point — the exact call the windowed host makes per
//! viewport refresh. The measured cost therefore includes the
//! entry point's own per-call local-matrix computation
//! (`node_local_matrix` per node on the static path,
//! `posed_local_matrices` on the clipped path) on top of the
//! private core; both take only shared references (no
//! `EditorState`, no mutation), so fixtures are built once outside
//! the timed region and no clone/reset per iteration is needed.
//! The PIE variant (`pie_viewport_mesh_draws`, also delegating to
//! the same core) is not benched here: it needs a `PieWorld` ECS
//! session, which is playback state, not scene conversion.
//!
//! Fixture composition mirrors `crates/dabi_runtime/benches/
//! runtime_draws.rs` so the numbers are comparable shape-for-shape:
//! - `static_100`: 100 flat root nodes / 10 meshes / 10 materials
//! - `static_1000`: 1000 flat root nodes / 100 meshes / 100 materials
//! - `static_10000`: 10000 flat root nodes / 1000 meshes / 1000 materials
//! - `static_chain_10000`: 10000 nodes in one deep chain (each node
//!   the parent of the next, `T(0.25, 0, 0)` per node) / 1000 meshes
//!   / 1000 materials
//! - `skinned_fox_posed`: the real Fox.glb loaded once via the pub
//!   `load_scene` (the editor's own test-fixture pattern,
//!   `CARGO_MANIFEST_DIR/../../fixtures/glb/Fox.glb`), posed by its
//!   first animation clip at half duration — exercises the pose
//!   sampling and per-node skin-matrix branches.
//!
//! Every static node carries a mesh (`node_index % mesh_count`,
//! round-robin) with a distinct grid translation, identity
//! rotation/scale, no children, skins, or prefab overrides, so each
//! node yields exactly one draw. Meshes are clones of the
//! one-triangle template the runtime bench/tests build
//! (`MeshData::compute_bounds`, 3 positions / normals / uvs,
//! `indices = [0, 1, 2]`), retargeted at one material each
//! (`mesh.material = Some(mesh_index)`). Materials cycle four base
//! colours by index. The `LoadedScene` is assembled through its
//! public fields exactly as the editor tests construct it
//! (`mesh_index = 0`, base colour from mesh 0's material — the
//! `loaded_from_canonical` rule), with `source_path` synthetic.
//! Camera inputs are the production defaults
//! (`DEFAULT_YAW` / `DEFAULT_PITCH`, aspect 1.0, no frozen target).
//!
//! Run with e.g.
//! `cargo bench -p dabi_editor --bench compute_draws -- --quick`.

use std::path::{Path, PathBuf};

use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_editor::{
    DEFAULT_PITCH, DEFAULT_YAW, LoadedScene, clip_duration, load_scene, render_mesh_draws,
    viewport_mesh_worlds,
};

const SMALL_NODES: usize = 100;
const SMALL_MESHES: usize = 10;
const MEDIUM_NODES: usize = 1000;
const MEDIUM_MESHES: usize = 100;
const LARGE_NODES: usize = 10_000;
const LARGE_MESHES: usize = 1000;

/// Deterministic base colour by material index (four-way cycle).
fn base_color_for(index: usize) -> [f32; 4] {
    match index % 4 {
        0 => [0.9, 0.1, 0.1, 1.0],
        1 => [0.1, 0.9, 0.1, 1.0],
        2 => [0.1, 0.1, 0.9, 1.0],
        _ => [0.9, 0.9, 0.1, 1.0],
    }
}

/// Deterministic grid translation by node index: 100 columns, 100
/// rows, then layers, at 0.25 m spacing (components fit `u8`).
fn translation_for(index: usize) -> [f32; 3] {
    let column = u8::try_from(index % 100).expect("column < 100 fits u8");
    let row = u8::try_from((index / 100) % 100).expect("row < 100 fits u8");
    let layer = u8::try_from((index / 10_000) % 10).expect("layer < 10 fits u8");
    [
        f32::from(column) * 0.25,
        f32::from(row) * 0.25,
        f32::from(layer),
    ]
}

/// One-triangle mesh template, as built by the runtime bench/tests,
/// cloned per fixture mesh and retargeted at its own material.
fn mesh_template() -> MeshData {
    let positions = vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]];
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    MeshData {
        name: "tri".to_owned(),
        positions,
        normals: vec![[0.0, 0.0, 1.0]; 3],
        indices: vec![0, 1, 2],
        bounds_min,
        bounds_max,
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
        material: Some(0),
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

/// The fixture `LoadedScene`: `node_count` mesh nodes round-robin
/// over `mesh_count` cloned meshes, one material per mesh. With
/// `chain`, each node is the parent of the next (a deep hierarchy,
/// `T(0.25, 0, 0)` per node); otherwise flat roots with the grid
/// translation.
fn loaded_scene(node_count: usize, mesh_count: usize, chain: bool) -> LoadedScene {
    assert!(mesh_count > 0, "fixture needs at least one mesh");
    let template = mesh_template();
    let materials: Vec<MaterialData> = (0..mesh_count)
        .map(|mesh_index| MaterialData {
            name: format!("mat-{mesh_index}"),
            base_color_factor: base_color_for(mesh_index),
            ..MaterialData::default()
        })
        .collect();
    let base_color = materials
        .first()
        .map_or([1.0, 1.0, 1.0, 1.0], |material| material.base_color_factor);
    let meshes: Vec<MeshData> = (0..mesh_count)
        .map(|mesh_index| {
            let mut mesh = template.clone();
            mesh.name = format!("mesh-{mesh_index}");
            mesh.material = Some(mesh_index);
            mesh
        })
        .collect();
    let nodes: Vec<NodeData> = (0..node_count)
        .map(|node_index| NodeData {
            name: format!("node-{node_index}"),
            translation: if chain {
                [0.25, 0.0, 0.0]
            } else {
                translation_for(node_index)
            },
            mesh: Some(node_index % mesh_count),
            children: if chain && node_index + 1 < node_count {
                vec![node_index + 1]
            } else {
                Vec::new()
            },
            ..NodeData::default()
        })
        .collect();
    let scene = CanonicalScene {
        name: format!("compute_draws_{node_count}_{mesh_count}"),
        nodes,
        meshes,
        materials,
        ..CanonicalScene::default()
    };
    LoadedScene {
        scene,
        mesh_index: 0,
        base_color,
        source_path: PathBuf::from("<compute-draws-bench>"),
    }
}

/// The real Fox.glb path, as the editor's own internal tests build
/// it (`fox_glb_path`): relative to this crate's manifest dir.
fn fox_glb_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Fox.glb")
}

/// Bench one static fixture size: pre-timing asserts pin the draw
/// count (one per mesh node, mesh 0 referenced so no
/// orphan-primary entry), then each iteration runs the full
/// `viewport_mesh_worlds` -> `render_mesh_draws` conversion.
fn bench_scene_to_draws(
    group: &mut BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &'static str,
    node_count: usize,
    mesh_count: usize,
    chain: bool,
) {
    let loaded = loaded_scene(node_count, mesh_count, chain);

    // Sanity outside the timed region: every mesh node yields one
    // draw, and every draw converts to a render draw. Fails loudly
    // if the conversion API changes semantics.
    let draws = viewport_mesh_worlds(
        &loaded.scene,
        &loaded,
        None,
        None,
        0.0,
        DEFAULT_YAW,
        DEFAULT_PITCH,
        1.0,
    );
    assert_eq!(
        draws.len(),
        node_count,
        "fixture must yield one editor draw per mesh node"
    );
    assert_eq!(draws[0].mesh_index, 0);
    assert_eq!(draws[0].node_index, Some(0));
    let last = draws.len() - 1;
    assert_eq!(draws[last].mesh_index, last % mesh_count);
    assert_eq!(draws[last].node_index, Some(last));
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    assert_eq!(
        render_draws.len(),
        node_count,
        "every editor draw must convert to a render draw"
    );

    group.bench_function(name, |bencher| {
        bencher.iter(|| {
            let draws = viewport_mesh_worlds(
                std::hint::black_box(&loaded.scene),
                std::hint::black_box(&loaded),
                None,
                None,
                0.0,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0,
            );
            let render_draws = render_mesh_draws(&loaded.scene, &draws);
            std::hint::black_box(render_draws);
            std::hint::black_box(draws)
        });
    });
}

/// Bench the posed/skinned Fox fixture: loaded once outside the
/// timed region through the pub `load_scene`; each iteration poses
/// clip 0 at half duration (pose sampling + skin matrices) and
/// converts to render draws.
fn bench_skinned_fox(group: &mut BenchmarkGroup<'_, criterion::measurement::WallTime>) {
    let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load (bench fixture)");
    let clip = loaded
        .scene
        .animations
        .first()
        .expect("Fox.glb must carry animation clip 0 (bench fixture)");
    let time = clip_duration(clip) * 0.5;
    let joint_count = loaded
        .scene
        .skins
        .first()
        .expect("Fox.glb must carry one skin (bench fixture)")
        .joints
        .len();
    let mesh_node_count = loaded
        .scene
        .nodes
        .iter()
        .filter(|node| {
            node.mesh
                .is_some_and(|mesh_index| mesh_index < loaded.scene.meshes.len())
        })
        .count();

    // Sanity outside the timed region: one draw per mesh node, and
    // the primary (skinned) draw carries one skin matrix per joint
    // of the scene's only skin.
    let draws = viewport_mesh_worlds(
        &loaded.scene,
        &loaded,
        None,
        Some(clip),
        time,
        DEFAULT_YAW,
        DEFAULT_PITCH,
        1.0,
    );
    assert_eq!(
        draws.len(),
        mesh_node_count,
        "Fox fixture must yield one editor draw per mesh node"
    );
    let primary = draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .expect("Fox fixture must draw its primary mesh");
    assert_eq!(
        primary.skin.as_ref().map(Vec::len),
        Some(joint_count),
        "posed Fox draw must carry one skin matrix per joint"
    );
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    assert_eq!(render_draws.len(), mesh_node_count);

    group.bench_function("skinned_fox_posed", |bencher| {
        bencher.iter(|| {
            let draws = viewport_mesh_worlds(
                std::hint::black_box(&loaded.scene),
                std::hint::black_box(&loaded),
                None,
                std::hint::black_box(Some(clip)),
                time,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0,
            );
            let render_draws = render_mesh_draws(&loaded.scene, &draws);
            std::hint::black_box(render_draws);
            std::hint::black_box(draws)
        });
    });
}

fn bench_editor_compute_draws(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("editor_compute_draws");
    bench_scene_to_draws(&mut group, "static_100", SMALL_NODES, SMALL_MESHES, false);
    bench_scene_to_draws(
        &mut group,
        "static_1000",
        MEDIUM_NODES,
        MEDIUM_MESHES,
        false,
    );
    bench_scene_to_draws(&mut group, "static_10000", LARGE_NODES, LARGE_MESHES, false);
    bench_scene_to_draws(
        &mut group,
        "static_chain_10000",
        LARGE_NODES,
        LARGE_MESHES,
        true,
    );
    bench_skinned_fox(&mut group);
    group.finish();
}

criterion_group!(benches, bench_editor_compute_draws);
criterion_main!(benches);
