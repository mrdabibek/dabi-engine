//! Scene-to-draws conversion benchmark: a loaded `CanonicalScene`
//! through the public, CPU-only `dabi_runtime::runtime_mesh_draws`
//! path (hierarchy-aware posed world matrices, one union orbit fit,
//! per-mesh material base-color resolution, skin check) followed by
//! `dabi_runtime::render_mesh_draws` to borrowed `dabi_render` draws.
//! This is the exact pair the headless tests in
//! `crates/dabi_runtime/tests/terrain_scene.rs` / `terrain.rs` drive;
//! the PBR sibling `with_pbr_mesh_draws` is deliberately not used
//! here because it requires a `wgpu::Device`/`Queue` for texture
//! upload. No GPU, window, or file I/O is involved.
//!
//! Fixture composition (built once per size, outside the timed
//! region, `std`-only and deterministic):
//! - small: 100 flat root nodes / 10 meshes / 10 materials
//! - medium: 1000 flat root nodes / 100 meshes / 100 materials
//! - large: 10000 flat root nodes / 1000 meshes / 1000 materials
//! - chain: 10000 nodes in one deep chain (each node the parent of
//!   the next, `T(0.25, 0, 0)` per node) / 1000 meshes / 1000 materials
//! - `skinned_100`: 100 skinned mesh entries (draws) sharing one
//!   16-joint skeleton / 10 meshes / 10 materials (117 nodes total)
//! - `skinned_1000`: 1000 skinned mesh entries sharing the same
//!   16-joint skeleton / 100 meshes / 100 materials (1017 nodes total)
//!
//! The skinned fixtures use one shared skeleton (the realistic
//! shape: many skinned meshes deforming against the same joints):
//! a skeleton root, a 16-joint chain under it (`T(0.25, 0, 0)` per
//! joint), then the flat mesh entries, each carrying
//! `skin = Some(0)` and round-robin over skinned meshes
//! (`joint_indices`/`joint_weights` populated, which is what
//! `MeshData::has_skinning` checks). The single `SkinData` lists the
//! joint nodes in chain order with inverse bind matrices equal to
//! the inverse of each joint's rest world (`T(-0.25 * (j + 1), 0, 0)`
//! column-major, root at identity). Total node count is therefore
//! `1 + joints + entries` (= entries + 17 here), not just the entry
//! count, while mesh/material counts mirror the matching flat case.
//! Neither fixture has animation clips, so the shared
//! `PlaybackState::default()` poses at the rest pose (static
//! locals); the skinning cost measured is the per-entry
//! `skin_matrices_with_worlds` work (`mesh_inverse * joint_world *
//! IBM` per joint), recomputed per entry even though the skeleton
//! and its worlds are shared. Per-vertex joint values are never
//! read by this CPU conversion path (only their non-emptiness
//! gates the skin branch); GPU vertex skinning is out of scope.
//!
//! Every node carries a mesh (`node_index % mesh_count`, round-robin)
//! with a distinct grid translation, identity rotation/scale, no
//! children, skins, or prefab overrides, so each node yields exactly
//! one draw. Meshes are clones of the one-triangle template the
//! runtime tests build (`MeshData::compute_bounds`, 3 positions /
//! normals / uvs, `indices = [0, 1, 2]`), retargeted at one material
//! each (`mesh.material = Some(mesh_index)`), mirroring the tests'
//! one-material-per-mesh binding. Materials cycle four base colours
//! by index. The `LoadedRuntimeScene` is assembled through its
//! public fields exactly as the private `finish_loaded` does
//! (`mesh_index = 0`, base colour from mesh 0's material), the same
//! manual construction the crate's own `main.rs` tests use.
//!
//! Run with e.g.
//! `cargo bench -p dabi_runtime --bench runtime_draws -- --quick`.

use std::path::PathBuf;

use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData, SkinData};
use dabi_runtime::{
    LoadedRuntimeScene, OrbitState, PlaybackState, render_mesh_draws, runtime_mesh_draws,
};

const SMALL_NODES: usize = 100;
const SMALL_MESHES: usize = 10;
const MEDIUM_NODES: usize = 1000;
const MEDIUM_MESHES: usize = 100;
const LARGE_NODES: usize = 10_000;
const LARGE_MESHES: usize = 1000;
/// Joints in the single shared skeleton of the skinned fixtures
/// (plus its one root node: 17 non-entry nodes per skinned scene).
const SHARED_SKELETON_JOINTS: usize = 16;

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

/// One-triangle mesh template, as built by the runtime tests, cloned
/// per fixture mesh and retargeted at its own material.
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

/// The fixture `LoadedRuntimeScene`: `node_count` mesh nodes
/// round-robin over `mesh_count` cloned meshes, one material per
/// mesh. With `chain`, each node is the parent of the next (a deep
/// hierarchy, `T(0.25, 0, 0)` per node); otherwise flat roots with the
/// grid translation.
fn loaded_scene(node_count: usize, mesh_count: usize, chain: bool) -> LoadedRuntimeScene {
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
        name: format!("runtime_draws_{node_count}_{mesh_count}"),
        nodes,
        meshes,
        materials,
        ..CanonicalScene::default()
    };
    LoadedRuntimeScene {
        scene,
        mesh_index: 0,
        base_color,
        source_path: PathBuf::from("<runtime-draws-bench>"),
    }
}

/// Skinned variant of [`mesh_template`]: per-vertex joint indices
/// cycling through the shared skeleton's joints with equal weights.
/// The conversion path only checks that `joint_indices` is
/// non-empty (`has_skinning`); the values must still be valid
/// indices into the referencing skin's `joints` list (<
/// `joint_count`), as the importer invariant requires.
fn skinned_mesh_template(joint_count: usize) -> MeshData {
    assert!(joint_count > 0, "skinned fixture needs at least one joint");
    let mut joint_indices: Vec<[u16; 4]> = Vec::with_capacity(3);
    for vertex in 0_usize..3 {
        let mut influences = [0_u16; 4];
        for (slot, influence) in influences.iter_mut().enumerate() {
            let joint = (vertex * 4 + slot) % joint_count;
            *influence = u16::try_from(joint).expect("joint index < 16 fits u16");
        }
        joint_indices.push(influences);
    }
    MeshData {
        joint_indices,
        joint_weights: vec![[0.25; 4]; 3],
        ..mesh_template()
    }
}

/// The skinned fixture `LoadedRuntimeScene`: one skeleton root, a
/// `joint_count`-long joint chain under it (`T(0.25, 0, 0)` per
/// joint), then `entry_count` flat mesh nodes sharing the single
/// skin over those joints — `1 + joint_count + entry_count` nodes
/// total, one draw per entry. Inverse bind matrices are the
/// inverse of each joint's rest world (root identity, so joint `j`
/// rests at `T(0.25 * (j + 1), 0, 0)`), stored column-major like
/// the importers' glTF MAT4 accessors.
fn loaded_skinned_scene(
    entry_count: usize,
    mesh_count: usize,
    joint_count: usize,
) -> LoadedRuntimeScene {
    assert!(mesh_count > 0, "fixture needs at least one mesh");
    assert!(joint_count > 0, "fixture needs at least one joint");
    let template = skinned_mesh_template(joint_count);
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
            mesh.name = format!("skinned-mesh-{mesh_index}");
            mesh.material = Some(mesh_index);
            mesh
        })
        .collect();
    let mut nodes: Vec<NodeData> = Vec::with_capacity(1 + joint_count + entry_count);
    nodes.push(NodeData {
        name: "skeleton-root".to_owned(),
        children: vec![1],
        ..NodeData::default()
    });
    for joint in 0..joint_count {
        nodes.push(NodeData {
            name: format!("joint-{joint}"),
            translation: [0.25, 0.0, 0.0],
            // Joint `joint` is node `joint + 1`; its child (the next
            // joint) is node `joint + 2`.
            children: if joint + 1 < joint_count {
                vec![joint + 2]
            } else {
                Vec::new()
            },
            ..NodeData::default()
        });
    }
    for entry in 0..entry_count {
        nodes.push(NodeData {
            name: format!("skinned-node-{entry}"),
            translation: translation_for(entry),
            mesh: Some(entry % mesh_count),
            skin: Some(0),
            ..NodeData::default()
        });
    }
    let mut inverse_bind_matrices: Vec<[f32; 16]> = Vec::with_capacity(joint_count);
    let mut bind_x = 0.0_f32;
    for _ in 0..joint_count {
        bind_x -= 0.25;
        inverse_bind_matrices.push([
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            bind_x, 0.0, 0.0, 1.0,
        ]);
    }
    let scene = CanonicalScene {
        name: format!("runtime_draws_skinned_{entry_count}_{mesh_count}_{joint_count}"),
        nodes,
        meshes,
        materials,
        skins: vec![SkinData {
            name: "shared-skeleton".to_owned(),
            joints: (1..=joint_count).collect(),
            inverse_bind_matrices,
            skeleton: Some(0),
        }],
        ..CanonicalScene::default()
    };
    LoadedRuntimeScene {
        scene,
        mesh_index: 0,
        base_color,
        source_path: PathBuf::from("<runtime-draws-bench>"),
    }
}

/// Bench one fixture size: pre-timing asserts pin the draw count
/// (one per mesh node, mesh 0 referenced so no orphan-primary entry),
/// then each iteration runs the full `runtime_mesh_draws` ->
/// `render_mesh_draws` conversion.
fn bench_scene_to_draws(
    group: &mut BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &'static str,
    node_count: usize,
    mesh_count: usize,
    chain: bool,
) {
    let loaded = loaded_scene(node_count, mesh_count, chain);
    let playback = PlaybackState::default();
    let orbit = OrbitState::default();

    // Sanity outside the timed region: every mesh node yields one
    // draw, and every draw converts to a render draw. Fails loudly
    // if the conversion API changes semantics.
    let draws = runtime_mesh_draws(&loaded.scene, &loaded, &playback, &orbit, 1.0, None);
    assert_eq!(
        draws.len(),
        node_count,
        "fixture must yield one runtime draw per mesh node"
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
        "every runtime draw must convert to a render draw"
    );

    group.bench_function(name, |bencher| {
        bencher.iter(|| {
            let draws = runtime_mesh_draws(
                std::hint::black_box(&loaded.scene),
                std::hint::black_box(&loaded),
                std::hint::black_box(&playback),
                std::hint::black_box(&orbit),
                1.0,
                None,
            );
            let render_draws = render_mesh_draws(&loaded.scene, &draws);
            std::hint::black_box(render_draws);
            std::hint::black_box(draws)
        });
    });
}

/// Bench one shared-skeleton skinned fixture size: pre-timing
/// asserts pin the draw count (one per skinned entry), the total
/// node accounting (`1 + joints + entries`), and that every draw —
/// runtime and converted render draw alike — carries exactly one
/// skin matrix per joint. Pose is the rest pose: the fixture has
/// no clips, so `PlaybackState::default()` resolves static locals
/// and the timed region measures the per-entry skin-matrix
/// computation over the shared joints (see the crate docs).
fn bench_skinned_scene_to_draws(
    group: &mut BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &'static str,
    entry_count: usize,
    mesh_count: usize,
    joint_count: usize,
) {
    let loaded = loaded_skinned_scene(entry_count, mesh_count, joint_count);
    let playback = PlaybackState::default();
    let orbit = OrbitState::default();

    assert_eq!(
        loaded.scene.nodes.len(),
        1 + joint_count + entry_count,
        "fixture nodes = skeleton root + joints + skinned entries"
    );
    assert_eq!(loaded.scene.skins.len(), 1, "one shared skin");
    assert_eq!(loaded.scene.skins[0].joints.len(), joint_count);
    assert!(
        loaded.scene.meshes.iter().all(MeshData::has_skinning),
        "every fixture mesh must carry skinning data"
    );

    // Sanity outside the timed region: every skinned entry yields
    // one draw whose skin carries one matrix per joint.
    let draws = runtime_mesh_draws(&loaded.scene, &loaded, &playback, &orbit, 1.0, None);
    assert_eq!(
        draws.len(),
        entry_count,
        "fixture must yield one runtime draw per skinned entry"
    );
    assert_eq!(draws[0].mesh_index, 0);
    assert_eq!(draws[0].node_index, Some(joint_count + 1));
    let last = draws.len() - 1;
    assert_eq!(draws[last].mesh_index, last % mesh_count);
    assert_eq!(draws[last].node_index, Some(joint_count + entry_count));
    for draw in &draws {
        assert_eq!(
            draw.skin.as_ref().map(Vec::len),
            Some(joint_count),
            "every skinned draw must carry one skin matrix per joint"
        );
    }
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    assert_eq!(
        render_draws.len(),
        entry_count,
        "every runtime draw must convert to a render draw"
    );
    for render_draw in &render_draws {
        assert!(
            render_draw
                .skin
                .is_some_and(|skin| skin.len() == joint_count),
            "every render draw must borrow one skin matrix per joint"
        );
    }

    group.bench_function(name, |bencher| {
        bencher.iter(|| {
            let draws = runtime_mesh_draws(
                std::hint::black_box(&loaded.scene),
                std::hint::black_box(&loaded),
                std::hint::black_box(&playback),
                std::hint::black_box(&orbit),
                1.0,
                None,
            );
            let render_draws = render_mesh_draws(&loaded.scene, &draws);
            std::hint::black_box(render_draws);
            std::hint::black_box(draws)
        });
    });
}

fn bench_runtime_draws(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("runtime_draws");
    bench_scene_to_draws(
        &mut group,
        "scene_to_draws_100",
        SMALL_NODES,
        SMALL_MESHES,
        false,
    );
    bench_scene_to_draws(
        &mut group,
        "scene_to_draws_1000",
        MEDIUM_NODES,
        MEDIUM_MESHES,
        false,
    );
    bench_scene_to_draws(
        &mut group,
        "scene_to_draws_10000",
        LARGE_NODES,
        LARGE_MESHES,
        false,
    );
    bench_scene_to_draws(
        &mut group,
        "scene_to_draws_chain_10000",
        LARGE_NODES,
        LARGE_MESHES,
        true,
    );
    bench_skinned_scene_to_draws(
        &mut group,
        "skinned_100",
        SMALL_NODES,
        SMALL_MESHES,
        SHARED_SKELETON_JOINTS,
    );
    bench_skinned_scene_to_draws(
        &mut group,
        "skinned_1000",
        MEDIUM_NODES,
        MEDIUM_MESHES,
        SHARED_SKELETON_JOINTS,
    );
    group.finish();
}

criterion_group!(benches, bench_runtime_draws);
criterion_main!(benches);
