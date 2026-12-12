//! Integration tests for the FBX importer.
//!
//! Positive cases run against the committed Blender-generated fixtures
//! `fixtures/fbx/cube.fbx` (see `fixtures/fbx/MANIFEST.md`: one cube mesh
//! "`Cube`" of size 2 with UVs, one material "`ProbeMat`" with base color
//! (0.8, 0.2, 0.1)) and `fixtures/fbx/textured_cube.fbx` (same cube plus a
//! packed checker image embedded in the file and bound to the material's
//! base color) and `fixtures/fbx/skinned_cube.fbx` (subdivided cube
//! skinned to a two-bone vertical armature chain "`BoneA`" -> "`BoneB`":
//! top verts weight `BoneB` 1.0, bottom verts `BoneA` 1.0, middle ring
//! 0.5/0.5). Negative cases use garbage, truncated, and empty inputs
//! and must fail cleanly with `ImportError::FbxLoadFailed`.

use dabi_asset_types::{ColorSpace, TextureSource};
use dabi_import::{FBX_SCENE_NAME, ImportError, import_fbx};

const CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/cube.fbx");
const TEXTURED_CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/textured_cube.fbx");
const SKINNED_CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/skinned_cube.fbx");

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
    // The Blender cube carries a UV set; UVs are stored parallel to the
    // deduplicated positions (ADR-0005), one per canonical vertex.
    assert!(mesh.has_uvs());
    assert_eq!(mesh.uvs.len(), mesh.positions.len());
    assert!(
        mesh.uvs
            .iter()
            .all(|uv| uv.iter().all(|component| component.is_finite())),
        "all imported UVs must be finite"
    );
    // Per-vertex values, not a placeholder fill: the cube's faces span
    // distinct UV corners.
    let first_uv = mesh.uvs[0];
    assert!(
        mesh.uvs
            .iter()
            .any(|uv| (uv[0] - first_uv[0]).abs() > 1e-6 || (uv[1] - first_uv[1]).abs() > 1e-6),
        "imported UVs must vary per canonical vertex"
    );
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

    // Material binding: the mesh's ufbx material list resolves to the
    // single scene material (ADR-0005 `MeshData::material`).
    assert_eq!(scene.meshes[0].material, Some(0));

    // Material: unified PBR base color is readable on this fixture.
    assert_eq!(scene.materials.len(), 1);
    let material = &scene.materials[0];
    // This fixture has no image texture, so no texture binding.
    assert_eq!(material.base_color_texture, None);
    assert_eq!(scene.textures, Vec::new());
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
    // UVs and the mesh↔material binding are imported now (ADR-0005);
    // the Phase 1 "not imported / not bound" diagnostics must be gone.
    assert!(!has_diagnostic(
        diagnostics,
        "uv coordinates present but not imported"
    ));
    assert!(!has_diagnostic(
        diagnostics,
        "material assignment not bound to mesh in canonical data (Phase 2)"
    ));
    // The cube has a single UV set, so the multi-set diagnostic stays off.
    assert!(!has_diagnostic(diagnostics, "multiple UV sets"));
    // This fixture has no textures, animation, skins, blend shapes,
    // lights, or cameras, so none of those diagnostics may appear.
    assert!(!has_diagnostic(diagnostics, "textures are not imported"));
    assert!(!has_diagnostic(diagnostics, "external FBX textures"));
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
fn textured_cube_fixture_imports_embedded_texture() {
    let outcome = import_fbx(TEXTURED_CUBE_FBX).expect("committed textured fixture must import");
    let scene = &outcome.scene;

    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 2);
    assert_eq!(outcome.report.triangle_count, 12);
    let mesh = &scene.meshes[0];
    assert!(mesh.has_uvs());
    assert_eq!(mesh.uvs.len(), mesh.positions.len());
    assert_eq!(mesh.material, Some(0));

    // The packed checker image is embedded in the FBX (binary `Content`
    // node: 630 bytes starting with the PNG magic, probed verbatim):
    // exactly one texture, and it is the one the material's PBR base
    // color references.
    assert_eq!(scene.textures.len(), 1);
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.materials[0].name, "ProbeMat");
    assert_eq!(scene.materials[0].base_color_texture, Some(0));

    let texture = &scene.textures[0];
    // Canonical name is the ufbx filename (the `.fbm` relative path
    // Blender recorded for the packed image; no extension is present).
    assert_eq!(texture.name, "textured_cube.fbm/ProbeChecker");
    assert_eq!(texture.width, None);
    assert_eq!(texture.height, None);
    assert_eq!(texture.color_space, ColorSpace::Unknown);
    match &texture.source {
        TextureSource::Embedded { bytes, mime } => {
            // Byte-level pin from the probe: the fixture's `Content`
            // blob is a 630-byte PNG (4x4 IHDR), not merely "some bytes".
            assert_eq!(bytes.len(), 630, "embedded PNG content length");
            assert!(
                bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
                "embedded texture must start with the PNG magic prefix"
            );
            assert_eq!(mime.as_deref(), Some("image/png"));
        }
        TextureSource::External { relative_path } => {
            panic!("textured fixture texture must be embedded, got external path {relative_path:?}")
        }
    }

    // Deterministic: a second import yields identical texture bytes
    // and identical material texture indices.
    let second = import_fbx(TEXTURED_CUBE_FBX).expect("committed textured fixture must import");
    assert_eq!(second.scene.textures, scene.textures);
    assert_eq!(second.scene.materials, scene.materials);

    let diagnostics = &outcome.report.diagnostics;
    assert!(!has_diagnostic(diagnostics, "textures are not imported"));
    assert!(!has_diagnostic(diagnostics, "external FBX textures"));
    assert!(!has_diagnostic(
        diagnostics,
        "FBX textures without embedded content"
    ));
    assert!(!has_diagnostic(
        diagnostics,
        "uv coordinates present but not imported"
    ));
    assert!(!has_diagnostic(
        diagnostics,
        "material assignment not bound to mesh in canonical data (Phase 2)"
    ));
}

#[test]
fn skinned_cube_fixture_imports_skin() {
    let outcome = import_fbx(SKINNED_CUBE_FBX).expect("committed skinned fixture must import");
    let scene = &outcome.scene;

    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(scene.skins.len(), 1);
    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(scene.skin_count(), 1);
    // Regression: this fixture carries no textures (probe-verified), so
    // the texture table stays empty and no base-color texture is bound.
    assert_eq!(scene.textures, Vec::new());
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.materials[0].base_color_texture, None);

    let skin = &scene.skins[0];
    assert_eq!(skin.name, "Armature");
    assert!(skin.joints.len() >= 2, "expected at least 2 joints");
    assert_eq!(skin.joints.len(), 2);
    // Joints are canonical node indices resolved by identity: the
    // fixture node order is root, Armature, SkinnedCube, BoneA, BoneB,
    // BoneB_end (ufbx probe dump).
    assert_eq!(skin.joints, vec![3, 4]);
    assert_eq!(scene.nodes[skin.joints[0]].name, "BoneA");
    assert_eq!(scene.nodes[skin.joints[1]].name, "BoneB");
    assert_eq!(skin.skeleton, None);
    assert_eq!(skin.inverse_bind_matrices.len(), skin.joints.len());
    for matrix in &skin.inverse_bind_matrices {
        assert!(
            matrix.iter().all(|component| component.is_finite()),
            "inverse bind matrices must be finite"
        );
    }
    // Measured `geometry_to_bone` fields (probe dump): cluster 0 basis
    // columns (1,0,0), (0,0,-1), (0,1,0) with translation (0,1,0);
    // cluster 1 the same rotation with zero translation. Column-major
    // storage places -1 at index 6, +1 at index 9, and the translation
    // column at indices 12..16 — this pins the non-transposed layout.
    let ibm0 = &skin.inverse_bind_matrices[0];
    assert_approx(ibm0[0], 1.0, 1e-5, "ibm0 m00");
    assert_approx(ibm0[6], -1.0, 1e-5, "ibm0 m21");
    assert_approx(ibm0[9], 1.0, 1e-5, "ibm0 m12");
    assert_approx(ibm0[12], 0.0, 1e-5, "ibm0 tx");
    assert_approx(ibm0[13], 1.0, 1e-5, "ibm0 ty");
    assert_approx(ibm0[14], 0.0, 1e-5, "ibm0 tz");
    assert_approx(ibm0[15], 1.0, 1e-5, "ibm0 tw");
    let ibm1 = &skin.inverse_bind_matrices[1];
    assert_approx(ibm1[6], -1.0, 1e-5, "ibm1 m21");
    assert_approx(ibm1[9], 1.0, 1e-5, "ibm1 m12");
    assert_approx(ibm1[13], 0.0, 1e-5, "ibm1 ty");

    let mesh = &scene.meshes[0];
    assert!(mesh.has_skinning());
    assert_eq!(mesh.joint_indices.len(), mesh.positions.len());
    assert_eq!(mesh.joint_weights.len(), mesh.positions.len());
    let joint_count = skin.joints.len();
    for (joints, weights) in mesh.joint_indices.iter().zip(&mesh.joint_weights) {
        for &joint in joints {
            assert!(
                (joint as usize) < joint_count,
                "joint index {joint} must be below skin joint count {joint_count}"
            );
        }
        let sum: f32 = weights.iter().sum();
        assert!(
            (0.99..=1.01).contains(&sum),
            "fixture weights are untruncated and must sum to ~1, got {sum} (row {weights:?})"
        );
    }
    // The fixture has rigid top/bottom rows (one 1.0 influence) and
    // blended middle rows (0.5/0.5): both shapes must be present.
    assert!(
        mesh.joint_weights.iter().any(|row| row.contains(&1.0)),
        "expected a rigid row with a single 1.0 weight"
    );
    assert!(
        mesh.joint_weights.iter().any(|row| row
            .iter()
            .filter(|&&w| (w - 0.5).abs() <= 1e-6)
            .count()
            == 2),
        "expected a blended row with two 0.5 weights"
    );

    let diagnostics = &outcome.report.diagnostics;
    assert!(!has_diagnostic(diagnostics, "skins are not imported"));
    assert!(!has_diagnostic(diagnostics, "skin deformer"));
    assert!(!has_diagnostic(diagnostics, "truncated to the 4 strongest"));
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
