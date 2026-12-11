//! Integration tests for the OBJ (+MTL subset) importer.
//!
//! All inputs are hand-written OBJ/MTL strings parsed exclusively through
//! `dabi_import::import_obj`, plus one on-disk fixture loaded with
//! `include_str!`.

use dabi_import::{ImportError, OBJ_SCENE_NAME, import_obj};

fn has_diagnostic(diagnostics: &[String], needle: &str) -> bool {
    diagnostics.iter().any(|entry| entry.contains(needle))
}

fn diagnostic_count(diagnostics: &[String], needle: &str) -> usize {
    diagnostics
        .iter()
        .filter(|entry| entry.contains(needle))
        .count()
}

const TRIANGLE_V_VN: &str = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
vn 0 0 1
vn 0 0 1
f 1//1 2//2 3//3
";

#[test]
fn single_triangle_v_vn_positions_normals_indices_bounds() {
    let outcome = import_obj(TRIANGLE_V_VN, None).expect("valid triangle must import");
    assert_eq!(outcome.scene.name, OBJ_SCENE_NAME);
    assert_eq!(OBJ_SCENE_NAME, "obj_import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.nodes.len(), 0);
    assert_eq!(outcome.scene.materials.len(), 0);

    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.name, "mesh0");
    assert_eq!(
        mesh.positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(
        mesh.normals,
        vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    );
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);

    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 0);
    assert_eq!(outcome.report.triangle_count, 1);
    assert_eq!(outcome.report.vertex_count, 3);
    assert_eq!(outcome.report.diagnostics.len(), 0);
}

#[test]
fn quad_face_fan_triangulates_and_dedupes() {
    let obj = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1 4//1
";
    let outcome = import_obj(obj, None).expect("quad must import");
    let mesh = &outcome.scene.meshes[0];
    // Fan (0,1,2) + (0,2,3); the shared normal reuses vertices, so exactly
    // 4 canonical vertices rather than 6 corner instances.
    assert_eq!(mesh.positions.len(), 4);
    assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
    assert_eq!(mesh.triangle_count(), 2);
    assert_eq!(outcome.report.triangle_count, 2);
    assert_eq!(outcome.report.vertex_count, 4);
}

#[test]
fn negative_indices_are_relative_to_last_defined() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
vn 0 0 1
vn 0 0 1
f -3//-3 -2//-2 -1//-1
";
    let outcome = import_obj(obj, None).expect("relative indices must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(
        mesh.positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.indices, vec![0, 1, 2]);
}

#[test]
fn v_only_corners_get_zero_normals_and_one_diagnostic() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
";
    let outcome = import_obj(obj, None).expect("v-only face must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(
        mesh.normals,
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    );
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "missing vertex normals; zero normals substituted"
        ),
        1
    );
}

#[test]
fn v_vt_vn_form_keeps_normals_and_reports_uv_diagnostic() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
f 1/1/1 2/2/2 3/3/3
";
    let outcome = import_obj(obj, None).expect("v/vt/vn face must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 1.0]; 3]);
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "uv coordinates present but not imported (no canonical UV field yet)"
        ),
        1
    );
    // Normals were supplied for every corner: no missing-normals diagnostic.
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals"
    ));
}

#[test]
fn v_vt_form_gets_uv_diagnostic_and_zero_normals() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
f 1/1 2/2 3/3
";
    let outcome = import_obj(obj, None).expect("v/vt face must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 3]);
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "uv coordinates present but not imported"
    ));
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals; zero normals substituted"
    ));
}

#[test]
fn mixed_corner_forms_in_one_face_are_an_error() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
f 1//1 2 3//1
";
    assert_eq!(
        import_obj(obj, None),
        Err(ImportError::InvalidObjLine {
            line: 5,
            message: "mixed face corner forms in one face are not supported",
        })
    );
}

#[test]
fn zero_face_index_is_an_error() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
f 0 2 3
";
    assert_eq!(
        import_obj(obj, None),
        Err(ImportError::InvalidObjLine {
            line: 4,
            message: "face index must not be zero",
        })
    );
}

#[test]
fn out_of_range_face_index_is_an_error() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 4
";
    assert_eq!(
        import_obj(obj, None),
        Err(ImportError::InvalidObjLine {
            line: 4,
            message: "face index out of range",
        })
    );

    let negative_too_far = "\
v 0 0 0
v 1 0 0
v 0 1 0
f -4 -2 -1
";
    assert_eq!(
        import_obj(negative_too_far, None),
        Err(ImportError::InvalidObjLine {
            line: 4,
            message: "face index out of range",
        })
    );
}

#[test]
fn non_finite_vertex_is_an_error() {
    let obj = "\
v 0 0 0
v inf 0 0
v 0 1 0
f 1 2 3
";
    assert_eq!(
        import_obj(obj, None),
        Err(ImportError::InvalidObjLine {
            line: 2,
            message: "expected 3 finite vertex coordinates",
        })
    );
}

#[test]
fn malformed_vertex_line_is_an_error() {
    // Wrong token count.
    assert!(matches!(
        import_obj("v 0 0\n", None),
        Err(ImportError::InvalidObjLine { line: 1, .. })
    ));
    // Face with fewer than 3 corners.
    let obj = "v 0 0 0\nv 1 0 0\nf 1 2\n";
    assert_eq!(
        import_obj(obj, None),
        Err(ImportError::InvalidObjLine {
            line: 3,
            message: "face needs at least 3 vertices",
        })
    );
}

#[test]
fn two_o_groups_with_faces_produce_two_meshes() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
o alpha
f 1//1 2//1 3//1
o beta
f 1//1 3//1 2//1
";
    let outcome = import_obj(obj, None).expect("two groups must import");
    assert_eq!(outcome.scene.meshes.len(), 2);
    assert_eq!(outcome.scene.meshes[0].name, "alpha");
    assert_eq!(outcome.scene.meshes[1].name, "beta");
    assert_eq!(outcome.scene.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(outcome.report.mesh_count, 2);
    assert_eq!(outcome.report.triangle_count, 2);
    assert_eq!(outcome.report.vertex_count, 6);
}

#[test]
fn g_directive_also_starts_a_group() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
g first
f 1 2 3
g second
f 1 3 2
";
    let outcome = import_obj(obj, None).expect("g groups must import");
    assert_eq!(outcome.scene.meshes.len(), 2);
    assert_eq!(outcome.scene.meshes[0].name, "first");
    assert_eq!(outcome.scene.meshes[1].name, "second");
}

#[test]
fn empty_group_creates_no_mesh() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
o empty
o real
f 1 2 3
o trailing_with_no_faces
";
    let outcome = import_obj(obj, None).expect("empty groups must import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.meshes[0].name, "real");
}

#[test]
fn faces_before_any_group_form_unnamed_mesh() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
o later
f 1 3 2
";
    let outcome = import_obj(obj, None).expect("preamble faces must import");
    assert_eq!(outcome.scene.meshes.len(), 2);
    assert_eq!(outcome.scene.meshes[0].name, "mesh0");
    assert_eq!(outcome.scene.meshes[1].name, "later");
}

#[test]
fn usemtl_with_mtl_kd_applies_color_to_materials() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
usemtl red
f 1 2 3
";
    let mtl = "\
newmtl red
Kd 1 0 0
";
    let outcome = import_obj(obj, Some(mtl)).expect("usemtl+MTL must import");
    assert_eq!(outcome.scene.materials.len(), 1);
    assert_eq!(outcome.scene.materials[0].name, "red");
    assert_eq!(
        outcome.scene.materials[0].base_color_factor,
        [1.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "material assignment not bound to mesh in canonical data (Phase 2)"
        ),
        1
    );
}

#[test]
fn usemtl_without_mtl_collects_white_material_once() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
usemtl ghost
f 1 2 3
usemtl ghost
f 1 3 2
usemtl other
f 1 2 3
";
    let outcome = import_obj(obj, None).expect("usemtl without MTL must import");
    assert_eq!(outcome.scene.materials.len(), 2);
    assert_eq!(outcome.scene.materials[0].name, "ghost");
    assert_eq!(
        outcome.scene.materials[0].base_color_factor,
        [1.0, 1.0, 1.0, 1.0]
    );
    assert_eq!(outcome.scene.materials[1].name, "other");
    // One binding diagnostic for the whole import, not one per usemtl line.
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "material assignment not bound to mesh in canonical data (Phase 2)"
        ),
        1
    );
}

#[test]
fn malformed_kd_falls_back_to_white_with_diagnostic() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
usemtl broken
f 1 2 3
";
    for mtl in [
        "newmtl broken\nKd 2 0 0\n",
        "newmtl broken\nKd 0.5 0.5\n",
        "newmtl broken\nKd nan 0 0\n",
    ] {
        let outcome = import_obj(obj, Some(mtl)).expect("malformed Kd must not be an error");
        assert_eq!(outcome.scene.materials.len(), 1);
        assert_eq!(
            outcome.scene.materials[0].base_color_factor,
            [1.0, 1.0, 1.0, 1.0]
        );
        assert!(has_diagnostic(
            &outcome.report.diagnostics,
            "Kd is malformed"
        ));
    }
}

#[test]
fn mtllib_line_is_a_diagnostic_and_never_read_from_disk() {
    // The path points outside the repo on purpose: import_obj receives only
    // strings and must succeed without touching the filesystem.
    let obj = "\
mtllib ../../etc/passwd
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
";
    let outcome = import_obj(obj, None).expect("mtllib line must not be an error");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.materials.len(), 0);
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "external mtllib not loaded by import_obj (pass mtl_text)"
        ),
        1
    );
}

#[test]
fn mtl_properties_beyond_kd_get_one_summary_diagnostic() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n";
    let mtl = "\
newmtl m
Kd 0 1 0
Ns 96.078431
d 1.000000
illum 2
map_Kd texture.png
";
    let outcome = import_obj(obj, Some(mtl)).expect("MTL extras must import");
    assert_eq!(
        outcome.scene.materials[0].base_color_factor,
        [0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "mtl properties beyond Kd are not imported"
        ),
        1
    );
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "mtl properties beyond Kd are not imported (4 lines)"
    ));
}

#[test]
fn crlf_input_parses() {
    let obj = "v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nvn 0 0 1\r\nf 1//1 2//1 3//1\r\n";
    let outcome = import_obj(obj, None).expect("CRLF OBJ must import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(outcome.scene.meshes[0].bounds_max, [1.0, 1.0, 0.0]);
}

#[test]
fn empty_obj_text_is_ok_empty_scene_with_no_faces_diagnostic() {
    let outcome = import_obj("", None).expect("empty OBJ must be Ok-empty");
    assert_eq!(outcome.scene.name, OBJ_SCENE_NAME);
    assert_eq!(outcome.scene.meshes.len(), 0);
    assert_eq!(outcome.scene.materials.len(), 0);
    assert_eq!(outcome.report.mesh_count, 0);
    assert_eq!(outcome.report.triangle_count, 0);
    assert_eq!(
        outcome.report.diagnostics,
        vec!["no faces found".to_owned()]
    );
}

#[test]
fn comments_blank_lines_and_smoothing_are_ignored() {
    let obj = "\
# leading comment

v 0 0 0
v 1 0 0
v 0 1 0
s off
f 1 2 3 # trailing comment
s 1
";
    let outcome = import_obj(obj, None).expect("comments/smoothing must import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "unsupported OBJ directives"
    ));
}

#[test]
fn unknown_directives_get_one_aggregated_diagnostic() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
l 1 2
p 1
curv 0 1 2
f 1 2 3
";
    let outcome = import_obj(obj, None).expect("unknown directives must not be errors");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "unsupported OBJ directives ignored"
        ),
        1
    );
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "unsupported OBJ directives ignored (3 lines)"
    ));
}

#[test]
fn shared_edge_vertices_dedup_across_faces() {
    // Two triangles sharing edge (2,3) with identical normals: 4 vertices.
    let obj = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1
f 1//1 3//1 4//1
";
    let outcome = import_obj(obj, None).expect("shared-edge triangles must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.positions.len(), 4);
    assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
    assert_eq!(outcome.report.vertex_count, 4);
}

#[test]
fn same_position_with_different_normals_dedupes_to_two_vertices() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
vn 0 0 -1
f 1//1 2//1 3//1
f 1//2 3//2 2//2
";
    let outcome = import_obj(obj, None).expect("split normals must import");
    let mesh = &outcome.scene.meshes[0];
    // (pos0, n0), (pos1, n0), (pos2, n0), (pos0, n1), (pos2, n1), (pos1, n1)
    assert_eq!(mesh.positions.len(), 6);
    assert_eq!(mesh.normals[0], [0.0, 0.0, 1.0]);
    assert_eq!(mesh.normals[3], [0.0, 0.0, -1.0]);
    assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn fixture_triangle_obj_imports() {
    let obj = include_str!("../../../fixtures/obj/triangle.obj");
    let outcome = import_obj(obj, None).expect("fixture triangle must import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(
        mesh.positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 1.0]; 3]);
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);
    assert_eq!(outcome.report.triangle_count, 1);
}
