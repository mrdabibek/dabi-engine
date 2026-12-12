//! XYZ point-cloud import into canonical scene data.
//!
//! Std-only parser (no external XYZ crate, no filesystem access): the
//! caller supplies the text. See [`import_xyz`] for the supported
//! subset and the v1 render limit (index-less point clouds are
//! importable/inspectable but draw nothing in the triangle renderer).
//!
//! [`import_xyz`]: crate::import_xyz

use dabi_asset_types::{CanonicalScene, MeshData, NodeData, compute_bounds};

use crate::{ImportError, ImportOutcome, ImportReport};

/// Scene name assigned to every XYZ import.
pub const XYZ_SCENE_NAME: &str = "xyz_import";

/// Imports a plain-text XYZ point cloud into canonical Dabi scene data.
///
/// # Supported subset (v1)
///
/// * Lines: a trailing `\r` is stripped by line splitting (CRLF-safe),
///   blank lines are ignored, and `#` comments are ignored — a comment
///   line (first token starting with `#`) and any tokens from the first
///   `#`-prefixed token on a data line onward (the OBJ policy), so
///   leading comments and trailing comments both work. Tokens are
///   whitespace-split and may be separated by any whitespace run.
/// * Data lines: at least three whitespace-separated finite `f32`
///   coordinates `x y z`, copied verbatim in file order (XYZ carries no
///   axis convention; the Dabi RH/Y-up convention applies as for OBJ).
///   Fewer than three columns is a typed error. Extra columns beyond
///   the first three — common XYZ variants append rgb, intensity, or
///   normal columns — are **ignored** (only `x y z` are imported) with
///   one aggregate `"extra columns ignored"` diagnostic, mirroring the
///   PLY importer's policy for vertex colors (a known extra is parsed
///   and ignored with a diagnostic, never silently dropped); importing
///   those extra channels is a follow-up. Their values are not parsed,
///   so non-numeric extras do not error.
/// * Non-finite points are rejected: `f32` parsing accepts `inf` /
///   `infinity` / `NaN` spellings, so every coordinate is checked with
///   `is_finite` and a non-finite token is a typed error naming the
///   line. Unparseable tokens are likewise typed errors.
/// * Empty input — or input with only blank/comment lines — is an
///   error: there are no points to import (a pointless import).
/// * Output shape: one mesh named `points` plus one root node
///   (identity transform, `mesh: Some(0)`, also named `points`), empty
///   materials/textures, and bounds from [`compute_bounds`] over the
///   points (a single point yields degenerate min == max bounds).
///   Normals are zero-filled with the OBJ-policy
///   `"missing vertex normals; zero normals substituted"` diagnostic
///   (XYZ carries no normals in this subset), `uvs` is empty, and
///   `indices` is empty — so the summary reports `triangles = 0` and
///   `vertices = N`.
///
/// # Render limit (v1)
///
/// The canonical mesh is a triangle mesh: with empty `indices` the v1
/// renderer (which draws indexed triangles only, no point-list
/// pipeline) draws nothing for this mesh. XYZ point clouds are
/// therefore **importable and inspectable** (positions and bounds are
/// preserved exactly) but **not renderable as points in v1**; a
/// `"no faces found"` diagnostic stating this limit is emitted with
/// every XYZ import (mirroring the OBJ/vertex-only-PLY wording).
///
/// # Errors
///
/// Every failure (too few columns, an unparseable or non-finite
/// coordinate, empty/comment-only input, a NUL byte) is
/// [`ImportError::InvalidXyz`] with a `line N:` prefix where a line is
/// implicated. Malformed input never panics.
pub fn import_xyz(text: &str) -> Result<ImportOutcome, ImportError> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    if text.contains('\0') {
        let line = text
            .find('\0')
            .map_or(1, |pos| text[..pos].matches('\n').count() + 1);
        return Err(line_err(
            line,
            "text contains a NUL byte (binary input is not XYZ text)",
        ));
    }
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut extra_column_lines = 0_usize;
    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let mut tokens: Vec<&str> = raw_line.split_whitespace().collect();
        // `#` comments (mirroring OBJ): tokens from the first
        // `#`-prefixed token onward are a comment, so leading comment
        // lines collapse to empty here.
        if let Some(comment_at) = tokens.iter().position(|token| token.starts_with('#')) {
            tokens.truncate(comment_at);
        }
        if tokens.is_empty() {
            continue;
        }
        if tokens.len() < 3 {
            return Err(line_err(
                line_no,
                format!("expected 3 coordinates (x y z), got {}", tokens.len()),
            ));
        }
        if tokens.len() > 3 {
            extra_column_lines += 1;
        }
        positions.push([
            parse_finite(tokens[0], line_no)?,
            parse_finite(tokens[1], line_no)?,
            parse_finite(tokens[2], line_no)?,
        ]);
    }
    if positions.is_empty() {
        return Err(err("no points found (empty XYZ input)"));
    }

    let mut diagnostics = vec!["missing vertex normals; zero normals substituted".to_owned()];
    if extra_column_lines > 0 {
        diagnostics.push(format!(
            "extra columns ignored: {extra_column_lines} line(s) had more than 3 columns; \
             values beyond x y z (rgb/intensity/normal) are not imported"
        ));
    }
    diagnostics.push(
        "no faces found; point cloud is not rendered as points in v1 \
         (no point-list renderer; vertices are importable/inspectable only)"
            .to_owned(),
    );

    let (bounds_min, bounds_max) = compute_bounds(&positions);
    let normals = vec![[0.0, 0.0, 0.0]; positions.len()];
    let mesh = MeshData {
        name: "points".to_owned(),
        positions,
        normals,
        indices: Vec::new(),
        bounds_min,
        bounds_max,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    };
    let scene = CanonicalScene {
        prefabs: Vec::new(),
        name: XYZ_SCENE_NAME.to_owned(),
        nodes: vec![NodeData {
            name: "points".to_owned(),
            mesh: Some(0),
            ..NodeData::default()
        }],
        meshes: vec![mesh],
        materials: Vec::new(),
        textures: Vec::new(),
        animations: Vec::new(),
        skins: Vec::new(),
        audios: Vec::new(),
        bodies: Vec::new(),
    };
    let report = ImportReport {
        mesh_count: scene.mesh_count(),
        node_count: scene.node_count(),
        triangle_count: scene.triangle_count(),
        vertex_count: scene.meshes.iter().map(MeshData::vertex_count).sum(),
        diagnostics,
    };
    Ok(ImportOutcome { scene, report })
}

/// Builds the [`ImportError::InvalidXyz`] for a detail message.
fn err(message: impl Into<String>) -> ImportError {
    ImportError::InvalidXyz(message.into())
}

/// Builds the `line N:`-prefixed [`ImportError::InvalidXyz`].
fn line_err(line: usize, message: impl Into<String>) -> ImportError {
    ImportError::InvalidXyz(format!("line {line}: {}", message.into()))
}

/// Parses one finite `f32` token on a data line. `f32` parsing accepts
/// `inf`/`infinity`/`NaN` spellings, so finiteness is checked
/// explicitly (a non-finite point is a typed error, never imported).
fn parse_finite(token: &str, line: usize) -> Result<f32, ImportError> {
    let value = token
        .parse::<f32>()
        .map_err(|_| line_err(line, format!("invalid number '{token}'")))?;
    if !value.is_finite() {
        return Err(line_err(line, format!("non-finite number '{token}'")));
    }
    Ok(value)
}
