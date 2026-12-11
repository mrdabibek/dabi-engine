//! Integration tests for the OBJ (+MTL subset) importer.
//!
//! All inputs are hand-written OBJ/MTL strings parsed exclusively through
//! `dabi_import::import_obj`, plus one on-disk fixture loaded with
//! `include_str!`.

use dabi_asset_types::{ColorSpace, TextureSource};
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
    // No vt anywhere: uvs stays empty (invariant) and no material is bound.
    assert_eq!(mesh.uvs, Vec::<[f32; 2]>::new());
    assert!(!mesh.has_uvs());
    assert_eq!(mesh.material, None);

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
fn v_vt_vn_form_stores_exact_uvs_and_keeps_normals() {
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
    assert_eq!(mesh.uvs, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    assert!(mesh.has_uvs());
    // UVs are now imported: the old "not imported" diagnostic is gone.
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "uv coordinates present but not imported"
    ));
    assert_eq!(outcome.report.diagnostics.len(), 0);
    // Normals were supplied for every corner: no missing-normals diagnostic.
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals"
    ));
}

#[test]
fn v_vt_form_stores_uvs_and_zero_normals() {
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
    assert_eq!(mesh.uvs, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    assert!(mesh.has_uvs());
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "uv coordinates present but not imported"
    ));
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals; zero normals substituted"
    ));
}

#[test]
fn quad_fan_with_uvs_stores_uvs() {
    let obj = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1 4/4/1
";
    let outcome = import_obj(obj, None).expect("quad with uvs must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.positions.len(), 4);
    assert_eq!(
        mesh.uvs,
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    );
    assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
    assert_eq!(outcome.report.diagnostics.len(), 0);
}

#[test]
fn mixed_uv_presence_in_mesh_fills_zero_and_dedup_splits_by_vt() {
    // First face has no vt (v//vn), second has vt (v/vt/vn) reusing the same
    // positions/normal: dedup key (v, vn, vt) must split them, and the
    // no-vt corners get [0, 0] fill with one diagnostic.
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
v 1 1 0
vt 0 0
vt 1 0
vt 0.5 0.5
vn 0 0 1
f 1//1 2//1 3//1
f 1/1/1 2/2/1 4/3/1
";
    let outcome = import_obj(obj, None).expect("mixed vt/no-vt mesh must import");
    let mesh = &outcome.scene.meshes[0];
    // Same (position, normal) with different vt -> distinct canonical verts.
    assert_eq!(mesh.positions.len(), 6);
    assert_eq!(
        mesh.positions,
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    );
    assert_eq!(
        mesh.uvs,
        vec![
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.5],
        ]
    );
    assert_eq!(mesh.uvs.len(), mesh.positions.len());
    assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "uv coordinates missing for some corners; [0, 0] substituted"
        ),
        1
    );
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "uv coordinates present but not imported"
    ));
}

#[test]
fn same_position_and_normal_with_different_vt_dedupes_to_two_vertices() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
vt 1 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1
f 1/4/1 3/4/1 2/4/1
";
    let outcome = import_obj(obj, None).expect("vt-split triangles must import");
    let mesh = &outcome.scene.meshes[0];
    // Position 1 (and others) reused with a different vt -> new vertices.
    assert_eq!(mesh.positions.len(), 6);
    assert_eq!(mesh.uvs[0], [0.0, 0.0]);
    assert_eq!(mesh.uvs[3], [1.0, 1.0]);
    assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
    // Every corner has a vt: no fill diagnostic.
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "uv coordinates missing for some corners"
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
fn usemtl_with_mtl_kd_binds_material_to_mesh() {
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
    assert_eq!(outcome.scene.meshes[0].material, Some(0));
    // Binding is now represented: the old diagnostic is gone.
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "material assignment not bound to mesh in canonical data (Phase 2)"
    ));
}

#[test]
fn usemtl_without_mtl_collects_white_materials_and_binds_first() {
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
    // All faces are one mesh: first material (ghost) is bound, the later
    // differing usemtl yields exactly one multi-material diagnostic.
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.meshes[0].material, Some(0));
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "mesh spans multiple usemtl materials; first material bound"
        ),
        1
    );
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "material assignment not bound to mesh in canonical data (Phase 2)"
    ));
}

#[test]
fn mid_mesh_usemtl_switch_binds_first_material_with_diagnostic() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
usemtl first
f 1 2 3
usemtl second
f 1 3 2
";
    let outcome = import_obj(obj, None).expect("mid-mesh usemtl switch must import");
    assert_eq!(outcome.scene.materials.len(), 2);
    assert_eq!(outcome.scene.materials[0].name, "first");
    assert_eq!(outcome.scene.materials[1].name, "second");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.meshes[0].material, Some(0));
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "mesh spans multiple usemtl materials; first material bound"
        ),
        1
    );
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "material assignment not bound to mesh in canonical data (Phase 2)"
    ));
}

#[test]
fn usemtl_in_second_group_binds_only_second_mesh() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
o first
f 1 2 3
o second
usemtl blue
f 1 3 2
";
    let outcome = import_obj(obj, None).expect("grouped usemtl must import");
    assert_eq!(outcome.scene.meshes.len(), 2);
    assert_eq!(outcome.scene.meshes[0].material, None);
    assert_eq!(outcome.scene.meshes[1].material, Some(0));
    assert_eq!(outcome.scene.materials[0].name, "blue");
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "mesh spans multiple usemtl materials"
    ));
}

#[test]
fn active_usemtl_persists_across_groups_until_changed() {
    let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
usemtl red
o first
f 1 2 3
o second
f 1 3 2
";
    let outcome = import_obj(obj, None).expect("persistent usemtl must import");
    assert_eq!(outcome.scene.meshes.len(), 2);
    assert_eq!(outcome.scene.meshes[0].material, Some(0));
    assert_eq!(outcome.scene.meshes[1].material, Some(0));
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "mesh spans multiple usemtl materials"
    ));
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
    // map_Kd is now handled (recorded as a texture), so only Ns/d/illum
    // remain in the beyond-Kd summary.
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(outcome.scene.textures.len(), 1);
    assert_eq!(
        diagnostic_count(
            &outcome.report.diagnostics,
            "mtl properties beyond Kd are not imported"
        ),
        1
    );
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "mtl properties beyond Kd are not imported (3 lines)"
    ));
}

#[test]
fn map_kd_records_external_texture_and_binds_material() {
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
map_Kd textures/red.png
";
    let outcome = import_obj(obj, Some(mtl)).expect("map_Kd MTL must import");
    assert_eq!(outcome.scene.materials.len(), 1);
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(outcome.scene.meshes[0].material, Some(0));
    assert_eq!(outcome.scene.textures.len(), 1);
    let texture = &outcome.scene.textures[0];
    assert_eq!(texture.name, "textures/red.png");
    assert_eq!(
        texture.source,
        TextureSource::External {
            relative_path: "textures/red.png".to_owned()
        }
    );
    assert_eq!(texture.width, None);
    assert_eq!(texture.height, None);
    assert_eq!(texture.color_space, ColorSpace::Unknown);
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "mtl properties beyond Kd are not imported"
    ));
}

#[test]
fn map_kd_before_kd_both_apply() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n";
    let mtl = "newmtl m\nmap_Kd tex.png\nKd 0 1 0\n";
    let outcome = import_obj(obj, Some(mtl)).expect("map_Kd before Kd must import");
    assert_eq!(
        outcome.scene.materials[0].base_color_factor,
        [0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(outcome.scene.textures.len(), 1);
}

#[test]
fn map_kd_traversal_path_is_rejected_without_texture() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n";
    let mtl = "newmtl red\nKd 1 0 0\nmap_Kd ../escape.png\n";
    let outcome = import_obj(obj, Some(mtl)).expect("rejected map_Kd must not be an error");
    assert_eq!(outcome.scene.textures.len(), 0);
    assert_eq!(outcome.scene.materials[0].base_color_texture, None);
    assert_eq!(
        diagnostic_count(&outcome.report.diagnostics, "map_Kd path rejected"),
        1
    );
}

#[test]
fn map_kd_with_options_uses_last_token_as_filename() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n";
    let mtl = "newmtl m\nmap_Kd -s 2 2 2 tex.png\n";
    let outcome = import_obj(obj, Some(mtl)).expect("map_Kd with options must import");
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(outcome.scene.textures.len(), 1);
    assert_eq!(outcome.scene.textures[0].name, "tex.png");
    assert_eq!(
        outcome.scene.textures[0].source,
        TextureSource::External {
            relative_path: "tex.png".to_owned()
        }
    );
}

#[test]
fn multiple_map_kd_first_wins_with_diagnostic() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n";
    let mtl = "newmtl m\nmap_Kd first.png\nmap_Kd second.png\n";
    let outcome = import_obj(obj, Some(mtl)).expect("multiple map_Kd must import");
    assert_eq!(outcome.scene.textures.len(), 1);
    assert_eq!(outcome.scene.textures[0].name, "first.png");
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(
        diagnostic_count(&outcome.report.diagnostics, "multiple map_Kd"),
        1
    );
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "first map_Kd retained"
    ));
}

#[test]
fn rejected_map_kd_does_not_block_later_valid_map_kd() {
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n";
    let mtl = "newmtl m\nmap_Kd ../escape.png\nmap_Kd good.png\n";
    let outcome = import_obj(obj, Some(mtl)).expect("rejected-then-valid map_Kd must import");
    assert_eq!(outcome.scene.textures.len(), 1);
    assert_eq!(outcome.scene.textures[0].name, "good.png");
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(
        diagnostic_count(&outcome.report.diagnostics, "map_Kd path rejected"),
        1
    );
    assert!(!has_diagnostic(
        &outcome.report.diagnostics,
        "multiple map_Kd"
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
