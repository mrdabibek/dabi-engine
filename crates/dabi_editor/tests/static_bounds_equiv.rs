//! Equivalence proof for the single-resolution rewrite of the
//! editor's static union bounds (`static_union_bounds`, reached
//! through the fit-centre freeze): worlds are now resolved once via
//! `dabi_anim::world_transforms` over the static locals instead of
//! one `node_world_matrix` call per mesh node. The frozen centre
//! observed through the public drag entry point must match the
//! hand-computed union midpoint of a nested three-node scene
//! exactly (all values are exact in `f32`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{CanonicalScene, MeshData, NodeData};
use dabi_editor::{EditorState, LoadedScene, apply_viewport_drag};

/// Hermetic editor state: explicit temp settings path so tests never
/// read/write the developer's real settings file (same pattern as
/// the other editor test files).
fn test_editor_state() -> EditorState {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "dabi-editor-static-bounds-tests-{}-{n}",
        std::process::id()
    ));
    EditorState::new_with_settings_path(path.join("settings.json"))
}

fn mesh_with_bounds(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> MeshData {
    MeshData {
        positions: vec![[0.0, 0.0, 0.0]],
        bounds_min,
        bounds_max,
        ..MeshData::default()
    }
}

fn node(
    name: &str,
    translation: [f32; 3],
    scale: [f32; 3],
    mesh: Option<usize>,
    children: Vec<usize>,
) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        scale,
        mesh,
        children,
        ..NodeData::default()
    }
}

#[test]
fn frozen_fit_centre_is_hand_computed_union_midpoint_of_nested_scene() {
    // Hand computation (locals compose T * R * S, root first):
    // - node 0 (root, no mesh): T(10, 0, 0)
    // - node 1 (mesh 0): T(0, 2, 0) * S(2, 1, 1), so its world is
    //   T(10, 2, 0) * S(2, 1, 1). Mesh 0 bounds [-1, -1, -1]..[1, 1, 1]
    //   map to [8, 1, -1]..[12, 3, 1].
    // - node 2 (mesh 1, child of node 1): local T(1, 0, -1), so its
    //   world translation is (10 + 2*1, 2, -1) = (12, 2, -1) with the
    //   inherited x2 scale. Mesh 1 bounds [0, 0, 0]..[2, 1, 4] map to
    //   [12, 2, -1]..[16, 3, 3].
    // Union: [8, 1, -1]..[16, 3, 3]; midpoint: [12, 2, 1].
    let loaded = LoadedScene {
        scene: CanonicalScene {
            nodes: vec![
                node("root", [10.0, 0.0, 0.0], [1.0; 3], None, vec![1]),
                node("mid", [0.0, 2.0, 0.0], [2.0, 1.0, 1.0], Some(0), vec![2]),
                node("leaf", [1.0, 0.0, -1.0], [1.0; 3], Some(1), vec![]),
            ],
            meshes: vec![
                mesh_with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
                mesh_with_bounds([0.0, 0.0, 0.0], [2.0, 1.0, 4.0]),
            ],
            ..CanonicalScene::default()
        },
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path: PathBuf::from("nested-static-bounds.glb"),
    };
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();

    // A zero-pixel drag creates the session (freezing the fit
    // centre from the pre-edit static union bounds) without moving
    // the mesh node.
    assert!(apply_viewport_drag(
        &mut state, &mut scene, &loaded, false, 0.0, 0.0
    ));
    assert_eq!(
        scene.nodes[1].translation.map(f32::to_bits),
        [0.0_f32, 2.0, 0.0].map(f32::to_bits),
        "zero drag must not move the mesh node"
    );
    assert_eq!(
        state.camera_target,
        Some([12.0, 2.0, 1.0]),
        "frozen centre must be the hand-computed union midpoint"
    );
}

#[test]
fn no_mesh_node_leaves_fit_centre_unfrozen() {
    // Empty-union fallback preserved: with no meshes at all the
    // static union is `None`, and the drag wrapper (which needs a
    // mesh node for the primary mesh) is a no-op leaving the
    // auto-fit target untouched.
    let loaded = LoadedScene {
        scene: CanonicalScene {
            nodes: vec![node("root", [1.0, 2.0, 3.0], [1.0; 3], None, vec![])],
            meshes: vec![],
            ..CanonicalScene::default()
        },
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path: PathBuf::from("empty.glb"),
    };
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();

    assert!(!apply_viewport_drag(
        &mut state, &mut scene, &loaded, false, 1.0, 1.0
    ));
    assert_eq!(state.camera_target, None);
    assert_eq!(state.viewport_drag, None);
}
