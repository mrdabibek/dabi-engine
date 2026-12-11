//! Integration tests for the FBX importer.
//!
//! Positive cases run against the committed Blender-generated fixture
//! `fixtures/fbx/cube.fbx` (see `fixtures/fbx/MANIFEST.md`: one cube mesh
//! "`Cube`" of size 2, one material "`ProbeMat`" with base color
//! (0.8, 0.2, 0.1)). Negative cases use garbage, truncated, and empty
//! inputs and must fail cleanly with `ImportError::FbxLoadFailed`.

use dabi_import::{FBX_SCENE_NAME, ImportError, import_fbx};

const CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/cube.fbx");

fn has_diagnostic(diagnostics: &[String], needle: &str) -> bool {
    diagnostics.iter().any(|entry| entry.contains(needle))
}

fn assert_approx(actual: f32, expected: f32, tolerance: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected} ± {tolerance}, got {actual}"
    );
}

#[test]
fn cube_fixture_imports_with_expected_geometry() {
    let outcome = import_fbx(CUBE_FBX).expect("committed cube fixture must import");
    let scene = &outcome.scene;

    assert_eq!(scene.name, FBX_SCENE_NAME);
    assert_eq!(FBX_SCENE_NAME, "fbx_import");
    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.triangle_count, 12);

    let mesh = &scene.meshes[0];
    assert_eq!(mesh.name, "Cube");
    // Cube corners are split by face normals: 8 logical vertices expand
    // to 24 canonical vertices, one per face corner (24 corners total).
    assert_eq!(mesh.positions.len(), 24);
    assert_eq!(mesh.normals.len(), mesh.positions.len());
    assert_eq!(outcome.report.vertex_count, 24);
    assert_eq!(mesh.indices.len(), 36);
    assert!(
        mesh.indices
            .iter()
            .all(|&index| (index as usize) < mesh.positions.len()),
        "every index must address a canonical vertex"
    );
    assert!(
        mesh.positions
            .iter()
            .all(|point| point.iter().all(|component| component.is_finite())),
        "all imported positions must be finite"
    );
    assert!(
        mesh.normals
            .iter()
            .all(|normal| normal.iter().all(|component| component.is_finite())),
        "all imported normals must be finite"
    );

    // Bounds are canonical meters: with AdjustTransforms space conversion
    // the loader folds the 0.01 unit ratio into the top node's scale (see
    // the importer docs), so the size-2 cube keeps extent 2.0 per axis,
    // symmetric around the origin.
    for axis in 0..3 {
        assert_approx(
            mesh.bounds_max[axis] - mesh.bounds_min[axis],
            2.0,
            1e-3,
            "bounds extent",
        );
        assert_approx(mesh.bounds_min[axis], -1.0, 1e-3, "bounds min");
        assert_approx(mesh.bounds_max[axis], 1.0, 1e-3, "bounds max");
    }
}

#[test]
fn cube_fixture_material_and_nodes() {
    let outcome = import_fbx(CUBE_FBX).expect("committed cube fixture must import");
    let scene = &outcome.scene;

    // Material: unified PBR base color is readable on this fixture.
    assert_eq!(scene.materials.len(), 1);
    let material = &scene.materials[0];
    assert_eq!(material.name, "ProbeMat");
    let expected = [0.8_f32, 0.2, 0.1, 1.0];
    for axis in 0..4 {
        assert_approx(
            material.base_color_factor[axis],
            expected[axis],
            0.02,
            "base_color_factor",
        );
    }

    // Nodes: ufbx reports a synthetic root plus the cube node.
    assert_eq!(scene.nodes.len(), 2);
    assert_eq!(outcome.report.node_count, 2);
    let root = &scene.nodes[0];
    assert_eq!(root.name, "");
    assert_eq!(root.children, vec![1]);
    assert_eq!(root.mesh, None);

    let cube_node = &scene.nodes[1];
    assert_eq!(cube_node.name, "ProbeCube");
    assert_eq!(cube_node.mesh, Some(0));
    assert_eq!(cube_node.children, Vec::<usize>::new());
    for component in cube_node.translation {
        assert_approx(component, 0.0, 1e-3, "node translation");
    }
    // AdjustTransforms folds the 0.01 unit ratio into the file's node
    // scale of 100, giving unit scale; the Blender `-90°` X rotation
    // (Z-up bake) is preserved in the quaternion.
    for component in cube_node.scale {
        assert_approx(component, 1.0, 1e-3, "node scale");
    }
    let half_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    assert_approx(cube_node.rotation_xyzw[0], -half_sqrt2, 1e-3, "rotation x");
    assert_approx(cube_node.rotation_xyzw[1], 0.0, 1e-3, "rotation y");
    assert_approx(cube_node.rotation_xyzw[2], 0.0, 1e-3, "rotation z");
    assert_approx(cube_node.rotation_xyzw[3], half_sqrt2, 1e-3, "rotation w");
}

#[test]
fn cube_fixture_diagnostics_pin_current_slice() {
    let outcome = import_fbx(CUBE_FBX).expect("committed cube fixture must import");
    let diagnostics = &outcome.report.diagnostics;

    // Space conversion fired: the source declares 0.01 m units.
    assert!(has_diagnostic(diagnostics, "space conversion applied"));
    // The cube references its material; the binding cannot be represented
    // in canonical data yet (same known limitation as GLB/OBJ).
    assert!(has_diagnostic(
        diagnostics,
        "material assignment not bound to mesh in canonical data (Phase 2)"
    ));
    // This fixture has no textures, animation, skins, blend shapes,
    // lights, or cameras, so none of those diagnostics may appear.
    assert!(!has_diagnostic(diagnostics, "textures are not imported"));
    assert!(!has_diagnostic(
        diagnostics,
        "animation stacks are not imported"
    ));
    assert!(!has_diagnostic(diagnostics, "skins are not imported"));
    assert!(!has_diagnostic(diagnostics, "blend shapes"));
    assert!(!has_diagnostic(diagnostics, "lights are not imported"));
    assert!(!has_diagnostic(diagnostics, "cameras are not imported"));
    // Normals are present in the fixture.
    assert!(!has_diagnostic(diagnostics, "zero normals substituted"));
}

#[test]
fn garbage_bytes_fail_cleanly() {
    for garbage in [&[0u8; 64][..], &b"not an fbx"[..]] {
        match import_fbx(garbage) {
            Err(ImportError::FbxLoadFailed(message)) => {
                assert!(
                    !message.is_empty(),
                    "load failure should carry a description"
                );
            }
            Err(other) => panic!("garbage input must fail with FbxLoadFailed, got {other:?}"),
            Ok(_) => panic!("garbage input must not import successfully"),
        }
    }
}

#[test]
fn truncated_fixture_fails_cleanly() {
    let truncated = &CUBE_FBX[..256];
    match import_fbx(truncated) {
        Err(ImportError::FbxLoadFailed(_)) => {}
        Err(other) => panic!("truncated fixture must fail with FbxLoadFailed, got {other:?}"),
        Ok(_) => panic!("truncated fixture must not import successfully"),
    }
}

#[test]
fn empty_input_fails_cleanly() {
    match import_fbx(&[]) {
        Err(ImportError::FbxLoadFailed(_)) => {}
        Err(other) => panic!("empty input must fail with FbxLoadFailed, got {other:?}"),
        Ok(_) => panic!("empty input must not import successfully"),
    }
}
