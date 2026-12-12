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
use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_runtime::{
    LoadedRuntimeScene, OrbitState, PlaybackState, render_mesh_draws, runtime_mesh_draws,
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
    group.finish();
}

criterion_group!(benches, bench_runtime_draws);
criterion_main!(benches);
