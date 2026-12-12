//! Integration tests for the text USD (`.usda` subset) importer.
//!
//! All inputs are hand-written `.usda` strings parsed through
//! `dabi_import::import_usda` (text entry point) and
//! `dabi_import::import_usd` (byte-sniffing entry point; there is no
//! extension dispatcher inside `dabi_import` itself — per-format
//! functions are the public entry points, as for GLB/FBX/OBJ).

use dabi_import::{ImportError, USD_SCENE_NAME, import_usd, import_usda};

fn has_diagnostic(diagnostics: &[String], needle: &str) -> bool {
    diagnostics.iter().any(|entry| entry.contains(needle))
}

fn assert_approx(actual: f32, expected: f32, tolerance: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected} ± {tolerance}, got {actual}"
    );
}

/// Asserts `input` fails with `InvalidUsd` carrying a `line N:` prefix
/// mentioning `needle` (when given), and returns the message.
fn assert_invalid_usd(input: &str, needle: Option<&str>) -> String {
    let error = import_usda(input).expect_err("malformed USD must be rejected");
    match &error {
        ImportError::InvalidUsd(message) => {
            assert!(
                message.starts_with("line "),
                "parse errors carry a line prefix: {message}"
            );
            if let Some(needle) = needle {
                assert!(
                    message.contains(needle),
                    "message {message:?} must contain {needle:?}"
                );
            }
            message.clone()
        }
        other => panic!("expected InvalidUsd, got {other:?}"),
    }
}

const TRIANGLE_USDA: &str = r#"#usda 1.0
def Mesh "Tri"
{
    float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
"#;

/// 8 points, 6 quad faces (fan -> 12 triangles / 36 indices), per-vertex
/// normals and `primvars:st`, an ignored `extent`, multi-line arrays,
/// and an exponent-form coordinate (`1e0`).
const CUBE_USDA: &str = r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "World"
{
    double3 xformOp:translate = (1, 2, 3)
    float3 xformOp:rotateXYZ = (0, 0, 0)
    float3 xformOp:scale = (1, 1, 1)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]

    def Mesh "Cube"
    {
        float3[] points = [
            (-1, -1, -1), (1e0, -1, -1),
            (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1),
            (1, 1, 1), (-1, 1, 1)
        ]
        int[] faceVertexCounts = [4, 4,
            4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 1, 2, 3,
            4, 5, 6, 7,
            0, 4, 5, 1,
            3, 2, 6, 7,
            0, 3, 7, 4,
            1, 5, 6, 2
        ]
        normal3f[] normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 1, 0), (0, 1, 1)] (
            interpolation = "vertex"
        )
        float2[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1, 0.5)] (
            interpolation = "vertex"
        )
        uniform token[] extent = [(-1, -1, -1), (1, 1, 1)]
    }
}
"#;

#[test]
fn cube_usda_imports_with_expected_geometry() {
    let outcome = import_usda(CUBE_USDA).expect("valid cube .usda must import");
    let scene = &outcome.scene;
    assert_eq!(scene.name, USD_SCENE_NAME);
    assert_eq!(USD_SCENE_NAME, "usd_import");
    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(scene.nodes.len(), 2);
    // v1 imports no materials: nothing bound, no materials collected.
    assert_eq!(scene.materials.len(), 0);

    let mesh = &scene.meshes[0];
    assert_eq!(mesh.name, "Cube");
    assert_eq!(
        mesh.positions,
        vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    );
    assert_eq!(mesh.bounds_min, [-1.0, -1.0, -1.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 1.0]);
    // Normals/UVs preserved verbatim (parallel to points).
    assert_eq!(mesh.normals.len(), 8);
    assert_eq!(mesh.normals[0], [1.0, 0.0, 0.0]);
    assert_eq!(mesh.normals[6], [1.0, 1.0, 0.0]);
    assert_eq!(mesh.normals[7], [0.0, 1.0, 1.0]);
    assert_eq!(mesh.uvs.len(), 8);
    assert!(mesh.has_uvs());
    assert_eq!(mesh.uvs[1], [1.0, 0.0]);
    assert_eq!(mesh.uvs[4], [0.25, 0.75]);
    assert_eq!(mesh.material, None);
    // 6 quads fan-triangulated: 12 triangles, 36 indices.
    assert_eq!(
        mesh.indices,
        vec![
            0, 1, 2, 0, 2, 3, // face 0,1,2,3
            4, 5, 6, 4, 6, 7, // face 4,5,6,7
            0, 4, 5, 0, 5, 1, // face 0,4,5,1
            3, 2, 6, 3, 6, 7, // face 3,2,6,7
            0, 3, 7, 0, 7, 4, // face 0,3,7,4
            1, 5, 6, 1, 6, 2, // face 1,5,6,2
        ]
    );
    assert_eq!(mesh.triangle_count(), 12);

    let world = &scene.nodes[0];
    assert_eq!(world.name, "World");
    assert_eq!(world.translation, [1.0, 2.0, 3.0]);
    assert_eq!(world.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(world.scale, [1.0, 1.0, 1.0]);
    assert_eq!(world.mesh, None);
    assert_eq!(world.children, vec![1]);

    let cube = &scene.nodes[1];
    assert_eq!(cube.name, "Cube");
    assert_eq!(cube.mesh, Some(0));
    assert_eq!(cube.children, Vec::<usize>::new());
    assert_eq!(cube.translation, [0.0, 0.0, 0.0]);
    assert_eq!(cube.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(cube.scale, [1.0, 1.0, 1.0]);

    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 2);
    assert_eq!(outcome.report.triangle_count, 12);
    assert_eq!(outcome.report.vertex_count, 8);
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn nested_xform_mesh_composes_world_transform() {
    let usda = r#"#usda 1.0
def Xform "Parent"
{
    double3 xformOp:translate = (10, 0, 0)
    float3 xformOp:rotateXYZ = (0, 0, 90)
    float3 xformOp:scale = (2, 2, 2)

    def Mesh "Child"
    {
        double3 xformOp:translate = (0, 2, 3)
        float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
"#;
    let outcome = import_usda(usda).expect("nested Xform/Mesh must import");
    let scene = &outcome.scene;
    assert_eq!(scene.nodes.len(), 2);
    assert_eq!(scene.meshes.len(), 1);

    let parent = &scene.nodes[0];
    assert_eq!(parent.name, "Parent");
    assert_eq!(parent.translation, [10.0, 0.0, 0.0]);
    assert_eq!(parent.scale, [2.0, 2.0, 2.0]);
    assert_eq!(parent.children, vec![1]);
    // rotateZ(90°) = (0, 0, sin45, cos45).
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    assert_approx(parent.rotation_xyzw[0], 0.0, 1e-6, "parent qx");
    assert_approx(parent.rotation_xyzw[1], 0.0, 1e-6, "parent qy");
    assert_approx(parent.rotation_xyzw[2], s45, 1e-6, "parent qz");
    assert_approx(parent.rotation_xyzw[3], s45, 1e-6, "parent qw");

    let child = &scene.nodes[1];
    assert_eq!(child.name, "Child");
    assert_eq!(child.translation, [0.0, 2.0, 3.0]);
    assert_eq!(child.mesh, Some(0));

    // Composed world origin of the child node:
    // parent_t + R_parent * S_parent * child_t
    // = (10,0,0) + Rz90*(2,2,2)·(0,2,3) = (10,0,0) + (-4,0,6) = (6,0,6).
    let scaled = [
        parent.scale[0] * child.translation[0],
        parent.scale[1] * child.translation[1],
        parent.scale[2] * child.translation[2],
    ];
    let rotated = quat_rotate(parent.rotation_xyzw, scaled);
    let world = [
        parent.translation[0] + rotated[0],
        parent.translation[1] + rotated[1],
        parent.translation[2] + rotated[2],
    ];
    for axis in 0..3 {
        assert_approx(
            world[axis],
            [6.0, 0.0, 6.0][axis],
            1e-5,
            "composed world origin",
        );
    }
}

/// Rotates `v` by quaternion `(x, y, z, w)` (test-local helper mirroring
/// the canonical `T * R * S` node semantics).
fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    let u = [q[0], q[1], q[2]];
    // v' = v + w*t + (u x t), where t = 2 * (u x v):
    let t = [
        2.0 * (u[1] * v[2] - u[2] * v[1]),
        2.0 * (u[2] * v[0] - u[0] * v[2]),
        2.0 * (u[0] * v[1] - u[1] * v[0]),
    ];
    let u_cross_t = cross(u, t);
    [
        v[0] + q[3] * t[0] + u_cross_t[0],
        v[1] + q[3] * t[1] + u_cross_t[1],
        v[2] + q[3] * t[2] + u_cross_t[2],
    ]
}

#[test]
fn rotate_xyz_single_axis_quaternions() {
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    for (angles, expected, what) in [
        ("(90, 0, 0)", [s45, 0.0, 0.0, s45], "rotateX 90"),
        ("(0, -90, 0)", [0.0, -s45, 0.0, s45], "rotateY -90"),
    ] {
        let usda = format!("def Xform \"R\" {{ float3 xformOp:rotateXYZ = {angles} }}\n");
        let outcome = import_usda(&usda).expect("rotateXYZ must import");
        let q = outcome.scene.nodes[0].rotation_xyzw;
        for axis in 0..4 {
            assert_approx(q[axis], expected[axis], 1e-6, what);
        }
    }
}

#[test]
fn mesh_without_normals_or_uvs_gets_zero_normals_and_empty_uvs() {
    let outcome = import_usda(TRIANGLE_USDA).expect("bare triangle must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.name, "Tri");
    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    // Mirrors the OBJ policy: canonical normals are a parallel Vec, so
    // missing normals become zeros plus a diagnostic; missing UVs
    // leave `uvs` empty.
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 3]);
    assert_eq!(mesh.uvs, Vec::<[f32; 2]>::new());
    assert!(!mesh.has_uvs());
    assert_eq!(mesh.material, None);
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing normals; zero normals substituted"
    ));
    assert_eq!(outcome.scene.nodes.len(), 1);
    assert_eq!(outcome.scene.nodes[0].mesh, Some(0));
}

#[test]
fn triangle_and_pentagon_faces_fan_triangulate() {
    let usda = r#"#usda 1.0
def Mesh "Fan"
{
    float3[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0.5, 1.5, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3, 5]
    int[] faceVertexIndices = [0, 1, 2, 0, 1, 2, 3, 4]
}
"#;
    let outcome = import_usda(usda).expect("triangle+pentagon must import");
    let mesh = &outcome.scene.meshes[0];
    // Triangle (0,1,2); pentagon fan (0,1,2) (0,2,3) (0,3,4): 4 triangles.
    assert_eq!(mesh.indices, vec![0, 1, 2, 0, 1, 2, 0, 2, 3, 0, 3, 4]);
    assert_eq!(mesh.triangle_count(), 4);
    assert_eq!(outcome.report.triangle_count, 4);
    assert_eq!(mesh.positions.len(), 5);
}

#[test]
fn indexed_primvars_st_expands_against_st_array() {
    let usda = r#"#usda 1.0
def Mesh "Indexed"
{
    float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    float2[] primvars:st = [(0, 0), (1, 0)] (
        interpolation = "vertex"
    )
    int[] primvars:st:indices = [0, 1, 0]
}
"#;
    let outcome = import_usda(usda).expect("indexed st must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.uvs, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]);
}

#[test]
fn camera_and_material_prims_are_skipped_with_diagnostic() {
    let usda = r#"#usda 1.0
def Camera "Cam"
{
    float3 focalLength = (35, 35, 35)
    string note = "} { braces inside a string do not nest"
}
def Material "Mat"
{
    def Shader "Preview"
    {
        uniform token info:id = "PreviewSurface"
    }
}
def Mesh "Tri"
{
    rel material:binding = </World/Mat>
    float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
"#;
    let outcome = import_usda(usda).expect("skipped prims must not fail the import");
    let scene = &outcome.scene;
    assert_eq!(scene.meshes.len(), 1);
    // Skipped prims create no nodes; only the mesh node remains.
    assert_eq!(scene.nodes.len(), 1);
    assert_eq!(scene.nodes[0].name, "Tri");
    assert_eq!(scene.meshes[0].material, None);
    assert_eq!(scene.materials.len(), 0);
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "USD prim types skipped in v1 (Camera: 1, Material: 1)"
    ));
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "USD material bindings ignored in v1 (1 binding(s))"
    ));
}

#[test]
fn scope_prim_is_a_grouping_node() {
    let usda = "def Scope \"Group\" { def Mesh \"Tri\" { \
        float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] \
        int[] faceVertexCounts = [3] \
        int[] faceVertexIndices = [0, 1, 2] } }\n";
    let outcome = import_usda(usda).expect("Scope group must import");
    assert_eq!(outcome.scene.nodes.len(), 2);
    assert_eq!(outcome.scene.nodes[0].name, "Group");
    assert_eq!(outcome.scene.nodes[0].translation, [0.0, 0.0, 0.0]);
    assert_eq!(outcome.scene.nodes[0].rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(outcome.scene.nodes[0].scale, [1.0, 1.0, 1.0]);
    assert_eq!(outcome.scene.nodes[0].children, vec![1]);
    assert_eq!(outcome.scene.nodes[1].mesh, Some(0));
}

#[test]
fn headerless_and_crlf_text_import() {
    // No `#usda` header: the str entry point is lenient (documented).
    let headerless = TRIANGLE_USDA
        .strip_prefix("#usda 1.0\n")
        .expect("fixture header");
    let outcome = import_usda(headerless).expect("headerless text must import");
    assert_eq!(outcome.scene.meshes.len(), 1);

    let crlf = TRIANGLE_USDA.replace('\n', "\r\n");
    let outcome = import_usda(&crlf).expect("CRLF text must import");
    assert_eq!(outcome.scene.meshes[0].indices, vec![0, 1, 2]);
}

#[test]
fn byte_entry_point_sniffs_usda_header_and_rejects_binary() {
    // import_usd (bytes) with a `#usda` header routes to the same
    // parser as import_usda (str) with an identical outcome.
    let via_bytes = import_usd(CUBE_USDA.as_bytes()).expect("#usda bytes must import");
    let via_text = import_usda(CUBE_USDA).expect("#usda text must import");
    assert_eq!(via_bytes, via_text);

    // A UTF-8 BOM before the header is accepted.
    let mut bommed = vec![0xEF_u8, 0xBB, 0xBF];
    bommed.extend_from_slice(CUBE_USDA.as_bytes());
    assert_eq!(
        import_usd(&bommed).expect("BOM + #usda must import"),
        via_text
    );

    // Binary USDC crate magic: honest typed unsupported-binary error.
    let usdc = b"PXR-USDC\x00\x08\x00\x00\x00some binary payload";
    match import_usd(usdc) {
        Err(ImportError::InvalidUsd(message)) => {
            assert!(
                message.contains("unsupported binary USD"),
                "message: {message}"
            );
        }
        other => panic!("binary USD must be InvalidUsd, got {other:?}"),
    }
    // Any other non-`#usda` bytes get the same honest error.
    for bytes in [&b"\x00\x01\x02\xff"[..], b"not usd", b""] {
        match import_usd(bytes) {
            Err(ImportError::InvalidUsd(message)) => {
                assert!(
                    message.contains("unsupported binary USD"),
                    "message: {message}"
                );
            }
            other => panic!("non-#usda bytes must be InvalidUsd, got {other:?}"),
        }
    }
    // A `#usda` header with invalid UTF-8 after it is a typed error,
    // not a panic.
    match import_usd(b"#usda 1.0\n\xff\xfe garbage") {
        Err(ImportError::InvalidUsd(message)) => {
            assert!(message.contains("not valid UTF-8"), "message: {message}");
        }
        other => panic!("expected UTF-8 InvalidUsd, got {other:?}"),
    }
}

#[test]
fn garbage_and_empty_text_are_errors() {
    assert_invalid_usd("this is not usd at all {{{\n", Some("expected a 'def'"));
    assert_invalid_usd("", Some("empty USD text"));
    assert_invalid_usd("  \n# only a comment\n", Some("empty USD text"));
    assert_invalid_usd("#usda 1.0\n", Some("empty USD text"));
}

#[test]
fn truncated_inputs_are_errors_not_panics() {
    // Unterminated points array (EOF inside a tuple element).
    assert_invalid_usd(
        "def Mesh \"M\" { float3[] points = [(0, 0, 0), (1, 0",
        Some("unterminated tuple"),
    );
    // Complete attributes but the prim bodies are never closed.
    let unclosed = TRIANGLE_USDA.strip_suffix("}\n").expect("fixture tail");
    assert_invalid_usd(unclosed, Some("not closed"));
    // Unterminated string literal and asset path.
    assert_invalid_usd("def Mesh \"M {", Some("unterminated string"));
    assert_invalid_usd(
        "def Mesh \"M\" { prepend references = @./x.usda",
        Some("unterminated asset path"),
    );
    // Truncated top-level prim header.
    assert_invalid_usd("#usda 1.0\ndef Mesh", Some("prim name"));
}

#[test]
fn mesh_validation_errors_are_typed() {
    // Face index out of range for the points array.
    let oor = TRIANGLE_USDA.replace(
        "faceVertexIndices = [0, 1, 2]",
        "faceVertexIndices = [0, 1, 99]",
    );
    assert_invalid_usd(&oor, Some("out of range for 3 points"));

    // Negative face index.
    let neg = TRIANGLE_USDA.replace(
        "faceVertexIndices = [0, 1, 2]",
        "faceVertexIndices = [0, 1, -1]",
    );
    assert_invalid_usd(&neg, Some("out of range"));

    // Counts sum (3) vs indices length (2) mismatch.
    let mismatch = TRIANGLE_USDA.replace(
        "faceVertexIndices = [0, 1, 2]",
        "faceVertexIndices = [0, 1]",
    );
    assert_invalid_usd(&mismatch, Some("faceVertexCounts sum to 3"));

    // Degenerate face count below a triangle.
    let degenerate = TRIANGLE_USDA.replace("faceVertexCounts = [3]", "faceVertexCounts = [2]");
    assert_invalid_usd(&degenerate, Some("less than 3"));

    // Missing a required array entirely.
    let no_points =
        "def Mesh \"M\" { int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }\n";
    assert_invalid_usd(no_points, Some("missing required 'points'"));

    // Normals parallel-array length mismatch.
    let bad_normals = TRIANGLE_USDA.replace(
        "int[] faceVertexCounts = [3]",
        "normal3f[] normals = [(0, 0, 1), (0, 0, 1)]\n    int[] faceVertexCounts = [3]",
    );
    assert_invalid_usd(&bad_normals, Some("normals has 2 entries"));

    // Non-vertex normals interpolation.
    let face_varying = TRIANGLE_USDA.replace(
        "int[] faceVertexCounts = [3]",
        "normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)] (\n        interpolation = \"faceVarying\"\n    )\n    int[] faceVertexCounts = [3]",
    );
    assert_invalid_usd(&face_varying, Some("interpolation 'faceVarying'"));

    // st:indices out of range.
    let bad_st = TRIANGLE_USDA.replace(
        "int[] faceVertexIndices = [0, 1, 2]",
        "float2[] primvars:st = [(0, 0), (1, 0)]\n    int[] primvars:st:indices = [0, 1, 9]\n    int[] faceVertexIndices = [0, 1, 2]",
    );
    // (st direct would also mismatch points length; the indexed error
    // is checked on its own construction below.)
    let bad_st_indexed = bad_st.replace(
        "int[] primvars:st:indices = [0, 1, 9]",
        "int[] primvars:st:indices = [0, 9, 0]",
    );
    assert_invalid_usd(&bad_st_indexed, Some("primvars:st:indices value 9"));

    // Unknown attribute inside a Mesh prim.
    let bogus = TRIANGLE_USDA.replace(
        "int[] faceVertexCounts = [3]",
        "float3 bogusAttr = (0, 0, 0)\n    int[] faceVertexCounts = [3]",
    );
    assert_invalid_usd(&bogus, Some("unknown attribute 'bogusAttr' on Mesh prim"));

    // Unsupported xformOp (matrix op) on the mesh prim.
    let matrix_op = TRIANGLE_USDA.replace(
        "float3[] points",
        "matrix4d xformOp:transform = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]\n    float3[] points",
    );
    assert_invalid_usd(&matrix_op, Some("unsupported xformOp 'xformOp:transform'"));
}

#[test]
fn unsupported_constructs_are_errors_in_xform_and_mesh() {
    // References inside an Xform prim.
    let refs = "def Xform \"W\" { prepend references = @./other.usda@</Other> }\n";
    assert_invalid_usd(refs, Some("unsupported USD construct 'prepend'"));

    // Payloads inside a Mesh prim.
    let payload = TRIANGLE_USDA.replace(
        "int[] faceVertexCounts = [3]",
        "payload = @./heavy.usda@\n    int[] faceVertexCounts = [3]",
    );
    assert_invalid_usd(&payload, Some("unsupported USD construct 'payload'"));

    // A relationship other than material:binding.
    let rel = TRIANGLE_USDA.replace(
        "int[] faceVertexCounts = [3]",
        "rel someOtherRel = </Elsewhere>\n    int[] faceVertexCounts = [3]",
    );
    assert_invalid_usd(&rel, Some("unsupported relationship 'someOtherRel'"));

    // Nested prim inside a Mesh (only GeomSubset may nest, skipped).
    let nested = TRIANGLE_USDA.replace(
        "int[] faceVertexCounts = [3]",
        "def Xform \"Inner\" { }\n    int[] faceVertexCounts = [3]",
    );
    assert_invalid_usd(&nested, Some("nested prims inside a Mesh"));
}

#[test]
fn nul_byte_in_text_is_a_typed_error() {
    let with_nul = "#usda 1.0\ndef Mesh \"M\u{0}\" { }\n";
    assert_invalid_usd(with_nul, Some("NUL byte"));
}

/// Fuzz-lite: every truncation of the cube fixture (and assorted
/// garbage) must return Ok or Err — never panic.
#[test]
fn truncated_and_garbage_inputs_never_panic() {
    for cut in (0..CUBE_USDA.len()).step_by(7) {
        if !CUBE_USDA.is_char_boundary(cut) {
            continue;
        }
        let _ = import_usda(&CUBE_USDA[..cut]);
        let _ = import_usda(&CUBE_USDA[cut..]);
    }
    for garbage in [
        "",
        " ",
        "#usda",
        "#usda 1.0\ndef",
        "...",
        "{{{{",
        "def Mesh \"",
        "((((",
        "[]]]]",
        "def Mesh \"X\" { float3[] points = [",
        "def Xform \"A\" { def Xform ",
        "\u{1f600} emoji garbage \u{1f600}",
        "def Mesh \"M\" { float3[] points = [(0, 0, 0)] int[] faceVertexCounts = [999999999999999999999] }",
    ] {
        let _ = import_usda(garbage);
    }
    for bytes in [
        &b""[..],
        b"PXR-USDC",
        b"\xff\xfe",
        b"#usda garbage \xff",
        b"#usda 1.0\ndef Mesh \"M\" { float3[] points = [(\x00)] }",
    ] {
        let _ = import_usd(bytes);
    }
    // Byte-level mutations of the cube at a few positions.
    let cube_bytes = CUBE_USDA.as_bytes();
    for at in (0..cube_bytes.len()).step_by(101) {
        let mut mutated = cube_bytes.to_vec();
        if let Some(byte) = mutated.get_mut(at) {
            *byte = b'\x00';
        }
        let _ = import_usd(&mutated);
    }
}
