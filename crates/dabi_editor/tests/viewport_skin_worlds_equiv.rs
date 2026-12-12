//! Bit-exact equivalence of the single-resolution rewrite of
//! [`dabi_editor::viewport_skin_matrices`]: worlds are now resolved
//! once via `dabi_anim::world_transforms` and the mesh node's world
//! indexed out of that resolution, instead of a `world_from_locals`
//! walk for the mesh node plus the second full resolution inside
//! `skin_matrices`. The helper's output must match both the
//! hand-computed single-resolution composition
//! (`skin_matrices_with_worlds` over `world_transforms`) and the
//! former two-step composition, element-for-element in `f32` bits.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use dabi_anim::{
    find_mesh_node, node_local_matrix, skin_matrices, skin_matrices_with_worlds, world_from_locals,
    world_transforms,
};
use dabi_asset_types::{CanonicalScene, MeshData, NodeData, SkinData};
use dabi_editor::{LoadedScene, viewport_skin_matrices};
use dabi_math::{Mat4, Vec3};

fn node(
    name: &str,
    translation: [f32; 3],
    rotation_xyzw: [f32; 4],
    scale: [f32; 3],
    mesh: Option<usize>,
    children: Vec<usize>,
) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        rotation_xyzw,
        scale,
        mesh,
        children,
        ..NodeData::default()
    }
}

fn bits(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}

fn assert_bit_exact(actual: &[Mat4], expected: &[Mat4], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(bits(*a), bits(*e), "{what}: joint {index} must bit-match");
    }
}

#[test]
fn viewport_skin_matrices_matches_single_resolution_and_old_two_step() {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    // Nested hierarchy (non-commuting TRS per node so composition
    // order is observable); node 1 is the first mesh node and a
    // joint, nodes 0/2/3 are the remaining joints.
    let scene = CanonicalScene {
        nodes: vec![
            node(
                "root",
                [1.0, 0.5, -1.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                None,
                vec![1, 3],
            ),
            node(
                "mesh",
                [0.0, 2.0, 0.25],
                [0.0, 0.0, s, s],
                [2.0, 1.0, 0.5],
                Some(0),
                vec![2],
            ),
            node(
                "joint-a",
                [-1.0, 0.0, 3.0],
                [0.0, s, 0.0, s],
                [0.5, 2.0, 1.5],
                None,
                vec![],
            ),
            node(
                "joint-b",
                [0.25, -0.5, 1.0],
                [s, 0.0, 0.0, s],
                [1.25, 0.75, 2.0],
                None,
                vec![],
            ),
        ],
        meshes: vec![MeshData::default()],
        ..CanonicalScene::default()
    };
    let skin = SkinData {
        name: "test skin".to_owned(),
        joints: vec![0, 1, 2, 3],
        inverse_bind_matrices: [
            ([-1.0, 0.5, 0.25], [1.0, 1.0, 0.75]),
            ([-2.0, 0.5, 0.25], [1.25, 1.0, 0.75]),
            ([-3.0, 0.5, 0.25], [1.5, 1.0, 0.75]),
            ([-4.0, 0.5, 0.25], [1.75, 1.0, 0.75]),
        ]
        .iter()
        .map(|&(translation, scale)| {
            (Mat4::from_translation(Vec3::from(translation)) * Mat4::from_scale(Vec3::from(scale)))
                .to_cols_array()
        })
        .collect(),
        skeleton: None,
    };
    let loaded = LoadedScene {
        scene: scene.clone(),
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path: PathBuf::from("synthetic-skin.glb"),
    };

    let actual = viewport_skin_matrices(&scene, &loaded, &skin, None, 0.0);
    assert_eq!(actual.len(), skin.joints.len());

    // Hand-computed single-resolution expectation: static locals,
    // worlds resolved once, mesh-node world indexed, then the
    // pre-resolved-worlds skin core.
    let locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
    let worlds = world_transforms(&scene, &locals);
    let mesh_node = find_mesh_node(&scene, loaded.mesh_index).expect("mesh node");
    let single_resolution = skin_matrices_with_worlds(&skin, &worlds, worlds[mesh_node]);
    assert_bit_exact(&actual, &single_resolution, "single-resolution");

    // Former two-step composition (replayed by hand): single-node
    // walk for the mesh world, then `skin_matrices` re-resolving
    // the worlds internally.
    let old_mesh_world = world_from_locals(&scene, &locals, mesh_node);
    let old_two_step = skin_matrices(&scene, &skin, &locals, old_mesh_world);
    assert_bit_exact(&actual, &old_two_step, "old two-step");

    // Non-vacuous: the varied TRS/IBM data must not collapse every
    // row to identity.
    assert!(
        actual
            .iter()
            .any(|matrix| bits(*matrix) != bits(Mat4::IDENTITY)),
        "skin matrices must not all be identity for the varied fixture"
    );
}
