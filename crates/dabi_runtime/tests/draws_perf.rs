//! Large-scene draw-conversion correctness (no timing asserts —
//! timing proof lives in the `runtime_draws` bench): a 2000-node flat
//! scene and a 2000-deep chain must convert through
//! `runtime_mesh_draws` completely (the chain depth also proves the
//! world resolution is iterative, not recursive), with spot-checked
//! draw worlds matching hand-computed accumulations bit-exactly.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_runtime::{LoadedRuntimeScene, OrbitState, PlaybackState, runtime_mesh_draws};

const NODE_COUNT: usize = 2000;

/// Deterministic grid translation (the bench fixture's formula).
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

fn loaded_scene(nodes: Vec<NodeData>) -> LoadedRuntimeScene {
    let positions = vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]];
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    let scene = CanonicalScene {
        name: "draws_perf".to_owned(),
        nodes,
        meshes: vec![MeshData {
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
        }],
        materials: vec![MaterialData {
            name: "red".to_owned(),
            base_color_factor: [0.9, 0.1, 0.1, 1.0],
            ..MaterialData::default()
        }],
        ..CanonicalScene::default()
    };
    LoadedRuntimeScene {
        scene,
        mesh_index: 0,
        base_color: [0.9, 0.1, 0.1, 1.0],
        source_path: PathBuf::from("<draws-perf-test>"),
    }
}

fn draws_for(loaded: &LoadedRuntimeScene) -> Vec<dabi_runtime::MeshDraw> {
    runtime_mesh_draws(
        &loaded.scene,
        loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    )
}

/// Translation column (elements 12..15) of a draw's world matrix.
fn world_translation(draw: &dabi_runtime::MeshDraw) -> [f32; 3] {
    let cols = draw.world.to_cols_array();
    [cols[12], cols[13], cols[14]]
}

#[test]
fn flat_2000_node_scene_converts_and_spot_checks() {
    let nodes: Vec<NodeData> = (0..NODE_COUNT)
        .map(|index| NodeData {
            name: format!("node-{index}"),
            translation: translation_for(index),
            mesh: Some(0),
            ..NodeData::default()
        })
        .collect();
    let loaded = loaded_scene(nodes);

    let draws = draws_for(&loaded);
    assert_eq!(draws.len(), NODE_COUNT);
    for index in [0_usize, 1, 999, NODE_COUNT - 1] {
        let draw = &draws[index];
        assert_eq!(draw.node_index, Some(index));
        assert_eq!(draw.mesh_index, 0);
        assert_eq!(
            world_translation(draw).map(f32::to_bits),
            translation_for(index).map(f32::to_bits),
            "flat node {index} world translation must be its local"
        );
    }
}

#[test]
fn deep_chain_2000_nodes_converts_and_leaf_accumulates() {
    // Chain: node i's parent is i-1, every local is T(1,0,0), so
    // node i's world translation is (i+1, 0, 0). Depth 2000 also
    // proves the resolver does not recurse per ancestry level.
    let nodes: Vec<NodeData> = (0..NODE_COUNT)
        .map(|index| NodeData {
            name: format!("node-{index}"),
            translation: [1.0, 0.0, 0.0],
            mesh: Some(0),
            children: if index + 1 < NODE_COUNT {
                vec![index + 1]
            } else {
                Vec::new()
            },
            ..NodeData::default()
        })
        .collect();
    let loaded = loaded_scene(nodes);

    let draws = draws_for(&loaded);
    assert_eq!(draws.len(), NODE_COUNT);
    for index in [0_usize, 999, NODE_COUNT - 1] {
        let draw = &draws[index];
        assert_eq!(draw.node_index, Some(index));
        let expected_x = (0..=index).fold(0.0_f32, |acc, _| acc + 1.0);
        let expected = [expected_x, 0.0, 0.0];
        assert_eq!(
            world_translation(draw).map(f32::to_bits),
            expected.map(f32::to_bits),
            "chain node {index} world translation must be the accumulated sum"
        );
    }
}
