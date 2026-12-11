//! Integration test for a real, licensed Khronos sample GLB.
//!
//! The fixture is the `Box` model from `KhronosGroup/glTF-Sample-Assets`
//! (`Models/Box/glTF-Binary/Box.glb`), stored verbatim at
//! `fixtures/glb/Box.glb` with its per-model license alongside it. Source
//! URL, license terms, file size, SHA-256, retrieval date, and the importer
//! limitations exercised by this file are recorded in `fixtures/MANIFEST.md`.
//! Unlike the synthetic byte-assembled fixtures in `glb_import.rs`, this file
//! is evidence that the importer handles a real-world GLB container.

use dabi_import::import_glb;

/// The real Khronos `Box` GLB, embedded at compile time.
///
/// Path is relative to this test file:
/// `crates/dabi_import/tests/` -> repo root is `../../../`.
const BOX_GLB: &[u8] = include_bytes!("../../../fixtures/glb/Box.glb");

#[test]
fn khronos_box_glb_imports() {
    // The fixture really is a GLB container (magic checked independently of
    // the importer, which also validates it).
    assert_eq!(
        BOX_GLB.first_chunk::<4>(),
        Some(b"glTF"),
        "fixture must start with the GLB magic"
    );

    let outcome = import_glb(BOX_GLB).expect("real Khronos Box GLB must import");

    // Required Phase 1 guarantees for this real fixture.
    assert!(
        outcome.report.mesh_count >= 1,
        "expected at least one mesh, got {}",
        outcome.report.mesh_count
    );
    assert!(
        outcome.report.vertex_count > 0,
        "expected a positive vertex count, got {}",
        outcome.report.vertex_count
    );
    assert!(
        outcome.report.triangle_count > 0,
        "expected a positive triangle count, got {}",
        outcome.report.triangle_count
    );

    // Exact facts verified by parsing the GLB JSON/BIN chunks directly:
    // one mesh ("Mesh") with 24 POSITION/NORMAL vertices and 36 u16
    // indices (12 triangles), two nodes, one material.
    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 2);
    assert_eq!(outcome.report.vertex_count, 24);
    assert_eq!(outcome.report.triangle_count, 12);
    assert_eq!(outcome.scene.meshes[0].name, "Mesh");
    assert_eq!(outcome.scene.meshes[0].bounds_min, [-0.5, -0.5, -0.5]);
    assert_eq!(outcome.scene.meshes[0].bounds_max, [0.5, 0.5, 0.5]);
    // Measured from the fixture's own glTF JSON (parsed directly):
    // material "Red" is
    // `{"baseColorFactor":[0.800000011920929,0,0,1],"metallicFactor":0.0}`
    // with NO roughnessFactor. So metallic stores 0.0 verbatim and
    // roughness takes the glTF spec default 1.0 (not a canonical
    // serde default — importers never use those).
    assert_eq!(outcome.scene.materials.len(), 1);
    assert_eq!(outcome.scene.materials[0].name, "Red");
    assert_eq!(outcome.scene.materials[0].metallic_factor, 0.0);
    assert_eq!(outcome.scene.materials[0].roughness_factor, 1.0);

    // Every imported position (and scene/mesh bound) is finite.
    for mesh in &outcome.scene.meshes {
        for position in &mesh.positions {
            assert!(
                position.iter().all(|component| component.is_finite()),
                "non-finite position {position:?} in mesh {:?}",
                mesh.name
            );
        }
        assert!(
            mesh.bounds_min
                .iter()
                .chain(mesh.bounds_max.iter())
                .all(|component| component.is_finite()),
            "non-finite bounds for mesh {:?}",
            mesh.name
        );
        for (min, max) in mesh.bounds_min.iter().zip(mesh.bounds_max.iter()) {
            assert!(
                min <= max,
                "mesh {:?} bounds min {min} exceeds max {max}",
                mesh.name
            );
        }
    }

    // Documented Phase 1 limitation exercised by this real file: node 0
    // carries a glTF `matrix` (a Y-up/Z-up axis-conversion rotation), which
    // the importer does not apply. TRS defaults are used instead and the
    // loss is reported, not silent. No other diagnostics are expected: the
    // model has no textures, skins, animations, cameras, or extensions.
    assert_eq!(
        outcome.report.diagnostics.len(),
        1,
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        outcome.report.diagnostics[0].contains("matrix transform is not imported"),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}
