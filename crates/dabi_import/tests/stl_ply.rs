//! Integration tests for the STL (ASCII + binary) and PLY (ASCII +
//! binary-little-endian) importers.
//!
//! All inputs are inline fixtures built in-test (strings and byte
//! builders) and parsed exclusively through `dabi_import::import_stl`,
//! `import_ply`, and `import_ply_bytes`.

use dabi_import::{
    ImportError, PLY_SCENE_NAME, STL_SCENE_NAME, import_ply, import_ply_bytes, import_stl,
};

fn has_diagnostic(diagnostics: &[String], needle: &str) -> bool {
    diagnostics.iter().any(|entry| entry.contains(needle))
}

/// One binary STL test facet: `(normal, [v0, v1, v2], attribute)`.
type FacetSpec = ([f32; 3], [[f32; 3]; 3], u16);

/// Builds a binary STL byte vector from `(normal, v0, v1, v2, attr)`
/// facets with the given 80-byte header content.
fn binary_stl(header80: &[u8; 80], facets: &[FacetSpec]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(header80);
    bytes.extend_from_slice(
        &(u32::try_from(facets.len()).expect("facet count fits u32")).to_le_bytes(),
    );
    for (normal, vertices, attr) in facets {
        for component in normal {
            bytes.extend_from_slice(&component.to_le_bytes());
        }
        for vertex in vertices {
            for component in vertex {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&attr.to_le_bytes());
    }
    bytes
}

const ASCII_TRIANGLE: &str = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid tri
";

// -- STL --------------------------------------------------------------------

#[test]
fn ascii_stl_single_triangle_exact() {
    let outcome = import_stl(ASCII_TRIANGLE.as_bytes()).expect("valid ASCII STL imports");
    assert_eq!(outcome.scene.name, STL_SCENE_NAME);
    assert_eq!(STL_SCENE_NAME, "stl_import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.nodes.len(), 1);
    assert_eq!(outcome.scene.nodes[0].mesh, Some(0));
    assert_eq!(outcome.scene.materials.len(), 0);

    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.name, "tri");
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
    assert_eq!(mesh.uvs, Vec::<[f32; 2]>::new());
    assert_eq!(mesh.material, None);

    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 1);
    assert_eq!(outcome.report.triangle_count, 1);
    assert_eq!(outcome.report.vertex_count, 3);
    assert_eq!(outcome.report.diagnostics.len(), 0);
}

#[test]
fn binary_stl_two_triangles_attr_ignored() {
    let facets = [
        (
            [0.0, 0.0, 1.0],
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
            7_u16,
        ),
        (
            [1.0, 0.0, 0.0],
            [[2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 3.0, 0.0]],
            9_u16,
        ),
    ];
    let bytes = binary_stl(&[0_u8; 80], &facets);
    assert_eq!(bytes.len(), 84 + 2 * 50);
    let outcome = import_stl(&bytes).expect("valid binary STL imports");
    assert_eq!(outcome.scene.name, STL_SCENE_NAME);
    let mesh = &outcome.scene.meshes[0];
    // Binary headers carry no reliable name.
    assert_eq!(mesh.name, "mesh0");
    assert_eq!(
        mesh.positions,
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
        ]
    );
    assert_eq!(
        mesh.normals,
        vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    );
    assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [2.0, 3.0, 0.0]);
    assert_eq!(outcome.report.triangle_count, 2);
    assert_eq!(outcome.report.vertex_count, 6);
    assert_eq!(outcome.report.diagnostics.len(), 0);
}

#[test]
fn binary_stl_precedence_beats_solid_header() {
    // Header starts with "solid" (the classic ambiguity): the binary
    // size equation matches, so binary wins.
    let mut header = [b' '; 80];
    header[..5].copy_from_slice(b"solid");
    let facets = [(
        [0.0, 1.0, 0.0],
        [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]],
        0_u16,
    )];
    let bytes = binary_stl(&header, &facets);
    assert!(bytes.starts_with(b"solid"));
    let outcome = import_stl(&bytes).expect("binary-size match must parse as binary");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.name, "mesh0");
    assert_eq!(
        mesh.positions,
        vec![[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.normals, vec![[0.0, 1.0, 0.0]; 3]);
    assert_eq!(outcome.report.triangle_count, 1);
}

#[test]
fn truncated_binary_stl_errors_without_panic() {
    let facets = [(
        [0.0, 0.0, 1.0],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        0_u16,
    )];
    let mut bytes = binary_stl(&[0_u8; 80], &facets);
    bytes.truncate(84 + 25); // half a record
    let error = import_stl(&bytes).expect_err("truncated binary STL must err");
    assert!(
        matches!(error, ImportError::InvalidStl(_)),
        "error: {error:?}"
    );
}

#[test]
fn garbage_stl_errors_without_panic() {
    for garbage in [
        &b""[..],
        b"hello world",
        b"solid",
        b"solid x\nfacet bogus\n",
        &[0xFF_u8; 40],
    ] {
        let error = import_stl(garbage).expect_err("garbage must err");
        assert!(
            matches!(error, ImportError::InvalidStl(_)),
            "garbage {garbage:?}: {error:?}"
        );
    }
    // Non-finite coordinates are rejected on both paths.
    let nan_ascii = "\
solid bad
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex NaN 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid bad
";
    assert!(matches!(
        import_stl(nan_ascii.as_bytes()),
        Err(ImportError::InvalidStl(_))
    ));
    let facets = [(
        [0.0, 0.0, 1.0],
        [[0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0]],
        0_u16,
    )];
    assert!(matches!(
        import_stl(&binary_stl(&[0_u8; 80], &facets)),
        Err(ImportError::InvalidStl(_))
    ));
}

// -- PLY --------------------------------------------------------------------

const PLY_QUAD: &str = "\
ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
1 1 0
0 1 0
4 0 1 2 3
";

#[test]
fn ply_ascii_quad_face_fan_triangulates() {
    let outcome = import_ply(PLY_QUAD).expect("valid PLY quad imports");
    assert_eq!(outcome.scene.name, PLY_SCENE_NAME);
    assert_eq!(PLY_SCENE_NAME, "ply_import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.nodes.len(), 1);
    assert_eq!(outcome.scene.nodes[0].mesh, Some(0));

    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.name, "mesh0");
    assert_eq!(
        mesh.positions,
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    );
    // [0,1,2,3] fans to (0,1,2) + (0,2,3): 6 indices, 2 triangles.
    assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
    assert_eq!(mesh.triangle_count(), 2);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);
    assert_eq!(mesh.uvs, Vec::<[f32; 2]>::new());
    assert_eq!(mesh.material, None);
    assert_eq!(outcome.report.triangle_count, 2);
    assert_eq!(outcome.report.vertex_count, 4);
    // No normals in the fixture: zero-filled with the OBJ-policy diagnostic.
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 4]);
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals; zero normals substituted"
    ));
}

const PLY_NORMALS_UVS: &str = "\
ply
format ascii 1.0
comment a triangle with normals and uvs
element vertex 3
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float u
property float v
element face 1
property list uchar int vertex_indices
end_header
0 0 0 0 0 1 0.25 0.5
1 0 0 0 0 1 1 0.5
0 1 0 0 0 1 0.25 1
3 0 1 2
";

#[test]
fn ply_normals_and_uvs_preserved() {
    let outcome = import_ply(PLY_NORMALS_UVS).expect("PLY with normals/uvs imports");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 1.0]; 3]);
    assert_eq!(mesh.uvs, vec![[0.25, 0.5], [1.0, 0.5], [0.25, 1.0]]);
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(outcome.report.diagnostics.len(), 0);
}

const PLY_NO_NORMALS: &str = "\
ply
format ascii 1.0
element vertex 3
property double x
property double y
property double z
element face 1
property list uint8 int32 vertex_indices
end_header
0 0 0
1.5 0 0
0 2.5 0
3 0 1 2
";

#[test]
fn ply_missing_normals_zero_filled_with_diagnostic() {
    let outcome = import_ply(PLY_NO_NORMALS).expect("PLY without normals imports");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(
        mesh.positions,
        vec![[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.5, 0.0]]
    );
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 3]);
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals; zero normals substituted"
    ));
    assert_eq!(outcome.report.diagnostics.len(), 1);
}

const PLY_VERTEX_ONLY: &str = "\
ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
end_header
0 0 0
1.5 0 0
0 2.5 0
";

#[test]
fn ply_vertex_only_no_face_element_imports() {
    // Vertex-only PLY (no `element face`): already supported by the
    // face-optionality in ply.rs — indices empty, positions kept in
    // file order, `no faces found` diagnostic (the point-cloud shape).
    let check = |outcome: &dabi_import::ImportOutcome| {
        assert_eq!(outcome.scene.name, PLY_SCENE_NAME);
        let mesh = &outcome.scene.meshes[0];
        assert_eq!(mesh.name, "mesh0");
        assert_eq!(
            mesh.positions,
            vec![[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.5, 0.0]]
        );
        assert_eq!(mesh.indices, Vec::<u32>::new());
        assert_eq!(mesh.triangle_count(), 0);
        assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
        assert_eq!(mesh.bounds_max, [1.5, 2.5, 0.0]);
        assert_eq!(mesh.uvs, Vec::<[f32; 2]>::new());
        assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 3]);
        assert_eq!(outcome.report.triangle_count, 0);
        assert_eq!(outcome.report.vertex_count, 3);
        assert!(has_diagnostic(
            &outcome.report.diagnostics,
            "missing vertex normals; zero normals substituted"
        ));
        assert!(has_diagnostic(
            &outcome.report.diagnostics,
            "no faces found"
        ));
        assert_eq!(outcome.report.diagnostics.len(), 2);
    };
    check(&import_ply(PLY_VERTEX_ONLY).expect("vertex-only ASCII PLY imports"));
    check(
        &import_ply_bytes(PLY_VERTEX_ONLY.as_bytes())
            .expect("vertex-only ASCII PLY via bytes imports"),
    );

    // Binary-little-endian vertex-only body takes the same path.
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(
        b"\
ply
format binary_little_endian 1.0
element vertex 3
property float x
property float y
property float z
end_header
",
    );
    for component in [0.0_f32, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 2.5, 0.0] {
        bytes.extend_from_slice(&component.to_le_bytes());
    }
    check(&import_ply_bytes(&bytes).expect("vertex-only binary PLY imports"));
}

#[test]
fn ply_unknown_format_line_errors() {
    let ply = "\
ply
format madeup 1.0
element vertex 0
end_header
";
    let error = import_ply(ply).expect_err("unknown format must err");
    assert!(
        matches!(&error, ImportError::InvalidPly(msg) if msg.contains("unsupported PLY format")),
        "error: {error:?}"
    );
    // A binary format line is rejected by the ASCII entry point...
    let binary = PLY_QUAD.replace("format ascii 1.0", "format binary_little_endian 1.0");
    assert!(matches!(
        import_ply(&binary),
        Err(ImportError::InvalidPly(_))
    ));
    // ...and big-endian is rejected by the byte entry point too.
    let big_endian = PLY_QUAD.replace("format ascii 1.0", "format binary_big_endian 1.0");
    let error = import_ply_bytes(big_endian.as_bytes()).expect_err("big-endian must err");
    assert!(
        matches!(&error, ImportError::InvalidPly(msg) if msg.contains("unsupported PLY format")),
        "error: {error:?}"
    );
}

#[test]
fn ply_list_on_vertex_property_errors() {
    let ply = "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property list uchar float texcoord
element face 0
property list uchar int vertex_indices
end_header
0 0 0 0
";
    let error = import_ply(ply).expect_err("list on vertex must err");
    assert!(
        matches!(&error, ImportError::InvalidPly(msg) if msg.contains("list property")),
        "error: {error:?}"
    );
}

#[test]
fn ply_binary_little_endian_roundtrip() {
    // Header + one triangle: vertex xyz float32, face list uchar/int32.
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(
        b"\
ply
format binary_little_endian 1.0
element vertex 3
property float x
property float y
property float z
property uchar red
element face 1
property list uchar int32 vertex_indices
end_header
",
    );
    for (x, y, z) in [
        (0.0_f32, 0.0_f32, 0.0_f32),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ] {
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.extend_from_slice(&y.to_le_bytes());
        bytes.extend_from_slice(&z.to_le_bytes());
        bytes.push(200); // red, parsed and ignored
    }
    bytes.push(3_u8); // face vertex count
    for index in [0_i32, 1, 2] {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    let outcome = import_ply_bytes(&bytes).expect("binary LE PLY imports");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(
        mesh.positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(outcome.report.triangle_count, 1);
    // Colors present -> parsed-and-ignored diagnostic alongside the
    // missing-normals one.
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "vertex colors are not imported"
    ));
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals; zero normals substituted"
    ));
}

#[test]
fn ply_ascii_via_bytes_entry_and_garbage_errors() {
    // The byte entry point sniffs ASCII headers too.
    let outcome = import_ply_bytes(PLY_QUAD.as_bytes()).expect("ASCII PLY via bytes imports");
    assert_eq!(outcome.report.triangle_count, 2);

    for garbage in ["", "not a ply\n", "ply\nformat ascii 1.0\n"] {
        let error = import_ply(garbage).expect_err("garbage must err");
        assert!(
            matches!(error, ImportError::InvalidPly(_)),
            "garbage {garbage:?}: {error:?}"
        );
    }
    // Missing x/y/z.
    let no_x = "\
ply
format ascii 1.0
element vertex 1
property float y
property float z
end_header
0 0
";
    let error = import_ply(no_x).expect_err("missing x must err");
    assert!(
        matches!(&error, ImportError::InvalidPly(msg) if msg.contains("missing required scalar property 'x'")),
        "error: {error:?}"
    );
    // Truncated binary body.
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(
        b"\
ply
format binary_little_endian 1.0
element vertex 2
property float x
property float y
property float z
end_header
",
    );
    bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // only x of vertex 0
    assert!(matches!(
        import_ply_bytes(&bytes),
        Err(ImportError::InvalidPly(_))
    ));
}
