//! Integration tests for the plain-text XYZ point-cloud importer.
//!
//! All inputs are inline fixtures parsed exclusively through
//! `dabi_import::import_xyz`.

use dabi_import::{ImportError, XYZ_SCENE_NAME, import_xyz};

fn has_diagnostic(diagnostics: &[String], needle: &str) -> bool {
    diagnostics.iter().any(|entry| entry.contains(needle))
}

#[test]
fn xyz_points_exact_positions_bounds_and_shape() {
    // Comments (leading and trailing), blank lines, and CRLF mixed in.
    let text = "# a point cloud\r\n\
                \r\n\
                0 0 0\r\n\
                1.5 -2 0.25 # trailing comment\r\n\
                \t3\t0\t-4\n\
                # another comment\n\
                -1 2 5\n";
    let outcome = import_xyz(text).expect("valid XYZ imports");
    assert_eq!(outcome.scene.name, XYZ_SCENE_NAME);
    assert_eq!(XYZ_SCENE_NAME, "xyz_import");
    assert_eq!(outcome.scene.meshes.len(), 1);
    assert_eq!(outcome.scene.nodes.len(), 1);
    assert_eq!(outcome.scene.nodes[0].mesh, Some(0));
    assert_eq!(outcome.scene.nodes[0].name, "points");
    assert_eq!(outcome.scene.materials.len(), 0);
    assert_eq!(outcome.scene.textures.len(), 0);

    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.name, "points");
    assert_eq!(
        mesh.positions,
        vec![
            [0.0, 0.0, 0.0],
            [1.5, -2.0, 0.25],
            [3.0, 0.0, -4.0],
            [-1.0, 2.0, 5.0],
        ]
    );
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 4]);
    assert_eq!(mesh.indices, Vec::<u32>::new());
    assert_eq!(mesh.triangle_count(), 0);
    assert_eq!(mesh.bounds_min, [-1.0, -2.0, -4.0]);
    assert_eq!(mesh.bounds_max, [3.0, 2.0, 5.0]);
    assert_eq!(mesh.uvs, Vec::<[f32; 2]>::new());
    assert_eq!(mesh.material, None);

    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 1);
    assert_eq!(outcome.report.triangle_count, 0);
    assert_eq!(outcome.report.vertex_count, 4);
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "missing vertex normals; zero normals substituted"
    ));
    assert!(has_diagnostic(
        &outcome.report.diagnostics,
        "no faces found"
    ));
    assert_eq!(outcome.report.diagnostics.len(), 2);
}

#[test]
fn xyz_single_point_degenerate_bounds() {
    let outcome = import_xyz("1 2 3\n").expect("single point imports");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.positions, vec![[1.0, 2.0, 3.0]]);
    assert_eq!(mesh.bounds_min, [1.0, 2.0, 3.0]);
    assert_eq!(mesh.bounds_max, [1.0, 2.0, 3.0]);
    assert_eq!(outcome.report.vertex_count, 1);
    assert_eq!(outcome.report.triangle_count, 0);
}

#[test]
fn xyz_extra_columns_ignored_with_one_diagnostic() {
    // Decision (PLY precedent): >= 3 columns accepted; extras ignored
    // with one aggregate diagnostic. Extra values are not parsed, so
    // the non-numeric token on line 2 does not error.
    let text = "0 0 0 255 0 0\n1 0 0 some-intensity\n0 1 0\n";
    let outcome = import_xyz(text).expect("XYZ with extra columns imports");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(
        mesh.positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    let extras: Vec<&String> = outcome
        .report
        .diagnostics
        .iter()
        .filter(|entry| entry.contains("extra columns ignored"))
        .collect();
    assert_eq!(
        extras.len(),
        1,
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        extras[0].contains("2 line(s)"),
        "aggregate count: {}",
        extras[0]
    );
    assert_eq!(outcome.report.diagnostics.len(), 3);
}

#[test]
fn xyz_too_few_columns_errors_with_line_number() {
    let text = "# comment\n0 0 0\n1 2\n";
    let error = import_xyz(text).expect_err("two-column line must err");
    assert!(
        matches!(&error, ImportError::InvalidXyz(msg) if msg.contains("line 3:") && msg.contains("expected 3 coordinates (x y z), got 2")),
        "error: {error:?}"
    );
}

#[test]
fn xyz_non_finite_and_garbage_tokens_error() {
    for (text, line) in [
        ("0 0 0\nNaN 0 0\n", 2),
        ("0 0 0\n1 inf 0\n", 2),
        ("-Infinity 0 0\n", 1),
        ("hello world foo\n", 1),
        ("0 0 abc\n", 1),
    ] {
        let error = import_xyz(text).expect_err("bad XYZ must err");
        assert!(
            matches!(&error, ImportError::InvalidXyz(msg) if msg.contains(&format!("line {line}:"))),
            "text {text:?}: {error:?}"
        );
    }
}

#[test]
fn xyz_empty_and_comment_only_error() {
    for text in ["", "\n\n   \n", "# only a comment\n# another\n"] {
        let error = import_xyz(text).expect_err("pointless import must err");
        assert!(
            matches!(&error, ImportError::InvalidXyz(msg) if msg.contains("no points found")),
            "text {text:?}: {error:?}"
        );
    }
}
