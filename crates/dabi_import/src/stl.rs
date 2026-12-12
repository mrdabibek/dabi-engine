//! STL (ASCII + binary) import into canonical scene data.
//!
//! Std-only parser (no external STL crate, no filesystem access): the
//! caller supplies the raw bytes and [`import_stl`] sniffs ASCII vs
//! binary. See [`import_stl`] for the supported subset, the sniffing
//! precedence rule, and the limitations.

use dabi_asset_types::{CanonicalScene, MeshData, NodeData, compute_bounds};

use crate::{ImportError, ImportOutcome, ImportReport};

/// Scene name assigned to every STL import.
pub const STL_SCENE_NAME: &str = "stl_import";

/// Binary STL layout: 80-byte header + `u32` LE triangle count + records.
const BINARY_PREFIX_LEN: usize = 84;
/// One binary triangle record: normal (3×`f32`) + vertices (9×`f32`) +
/// attribute byte count (`u16`), all little-endian.
const BINARY_RECORD_LEN: usize = 50;

/// Imports STL bytes (ASCII or binary) into canonical Dabi scene data.
///
/// # ASCII vs binary sniffing (precedence rule)
///
/// Binary detection wins first: when the input is at least
/// 84 bytes and the size equation
/// `84 + 50 * count == len` holds for the little-endian `u32` count at
/// offset 80, the input is parsed as **binary** — even when the 80-byte
/// header happens to start with `"solid"`. This is the documented
/// resolution of the well-known STL ambiguity (binary headers may start
/// with `solid`); a binary-size match is unambiguous, an ASCII `solid`
/// prefix is not. Only when the size equation fails does the importer
/// fall back to ASCII, which requires the text (after an optional UTF-8
/// BOM and leading ASCII whitespace) to start with `solid`. Anything
/// else — including a truncated binary file whose size equation fails
/// and which does not start with `solid` — is
/// [`ImportError::InvalidStl`].
///
/// # Supported subset
///
/// * ASCII: `solid [name]` ... `endsolid`, with exactly the loop
///   `facet normal ni nj nk` / `outer loop` / three `vertex x y z` lines
///   / `endloop` / `endfacet`. Blank lines are ignored; a trailing `\r`
///   is stripped (CRLF-safe). All numbers must be finite `f32`s.
/// * Binary: 80-byte header (ignored), `u32` LE count, then 50-byte
///   records (`normal` 3×`f32`, vertices 9×`f32`, attribute `u16`
///   ignored). All floats must be finite.
/// * Output shape mirrors the OBJ policy: one mesh plus one root node
///   (identity transform, `mesh: Some(0)`). STL is triangle soup, so the
///   mesh is non-indexed-with-duplication in canonical terms: positions
///   are duplicated per facet, indices are the sequential
///   `0..3*facets`, and each vertex's normal is its facet normal (STL
///   always carries facet normals, so the zero-fill diagnostic never
///   applies here). `uvs` is empty and `material` is `None`. Bounds come
///   from [`compute_bounds`]. The mesh is named after the ASCII `solid`
///   name when non-empty, else `mesh0` (the OBJ unnamed-mesh convention);
///   binary imports are always named `mesh0` (the 80-byte header is
///   arbitrary bytes, not a reliable name).
/// * A solid with no facets is not an error: it yields the one empty
///   mesh plus a `"no facets found"` diagnostic (mirroring OBJ's
///   `"no faces found"`).
///
/// # Errors
///
/// Every failure (empty/garbage input, truncated binary records,
/// malformed ASCII lines, non-finite numbers, a facet without exactly
/// three vertices, missing `endsolid`) is [`ImportError::InvalidStl`]
/// with a `line N:` prefix for ASCII input. Malformed input never
/// panics.
pub fn import_stl(bytes: &[u8]) -> Result<ImportOutcome, ImportError> {
    if let Some(count) = binary_triangle_count(bytes) {
        return parse_binary(bytes, count);
    }
    let after_bom = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    let skip = after_bom
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(after_bom.len());
    let trimmed = &after_bom[skip..];
    if !trimmed.starts_with(b"solid") {
        return Err(err(format!(
            "unrecognized STL input: not binary (size equation \
             84 + 50*count == len fails) and not ASCII (missing 'solid' prefix); \
             got {} bytes",
            bytes.len()
        )));
    }
    let text = std::str::from_utf8(trimmed)
        .map_err(|error| err(format!("ASCII STL is not valid UTF-8 ({error})")))?;
    parse_ascii(text)
}

/// Builds the [`ImportError::InvalidStl`] for a detail message.
fn err(message: impl Into<String>) -> ImportError {
    ImportError::InvalidStl(message.into())
}

/// Builds the `line N:`-prefixed [`ImportError::InvalidStl`].
fn line_err(line: usize, message: impl Into<String>) -> ImportError {
    ImportError::InvalidStl(format!("line {line}: {}", message.into()))
}

/// Returns the binary triangle count when `bytes` satisfies the binary
/// size equation exactly (`84 + 50 * count == len`); see [`import_stl`]
/// for the precedence rule this implements.
fn binary_triangle_count(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < BINARY_PREFIX_LEN {
        return None;
    }
    let count_bytes: [u8; 4] = bytes.get(80..84)?.try_into().ok()?;
    let count = u32::from_le_bytes(count_bytes);
    let expected = (u64::from(count))
        .checked_mul(50)
        .and_then(|records| records.checked_add(84))?;
    if expected == bytes.len() as u64 {
        Some(count)
    } else {
        None
    }
}

/// One parsed STL facet before soup expansion.
struct Facet {
    normal: [f32; 3],
    vertices: [[f32; 3]; 3],
}

/// Parses binary STL records. The caller has already verified the size
/// equation, so every record extent is in range by construction; the
/// reads below still go through checked slicing (never indexing) so a
/// future caller change cannot turn this into a panic.
fn parse_binary(bytes: &[u8], count: u32) -> Result<ImportOutcome, ImportError> {
    let mut facets: Vec<Facet> = Vec::with_capacity(count as usize);
    for index in 0..count {
        let base = BINARY_PREFIX_LEN + index as usize * BINARY_RECORD_LEN;
        let mut floats = [0.0_f32; 12];
        for (slot, chunk) in floats.iter_mut().enumerate() {
            let offset = base + slot * 4;
            let raw: [u8; 4] = bytes
                .get(offset..offset + 4)
                .and_then(|slice| slice.try_into().ok())
                .ok_or_else(|| {
                    err(format!(
                        "truncated binary STL record {index} at byte {offset}"
                    ))
                })?;
            *chunk = f32::from_le_bytes(raw);
        }
        if floats.iter().any(|value| !value.is_finite()) {
            return Err(err(format!(
                "binary STL facet {index} has a non-finite normal or vertex coordinate"
            )));
        }
        // The trailing u16 attribute byte count (offset base+48) is
        // ignored, per the binary STL layout.
        facets.push(Facet {
            normal: [floats[0], floats[1], floats[2]],
            vertices: [
                [floats[3], floats[4], floats[5]],
                [floats[6], floats[7], floats[8]],
                [floats[9], floats[10], floats[11]],
            ],
        });
    }
    finish(&facets, None)
}

/// Parses one finite `f32` token on an ASCII line.
fn parse_finite(token: &str, line: usize, what: &str) -> Result<f32, ImportError> {
    let value = token
        .parse::<f32>()
        .map_err(|_| line_err(line, format!("{what}: invalid number '{token}'")))?;
    if !value.is_finite() {
        return Err(line_err(
            line,
            format!("{what}: non-finite number '{token}'"),
        ));
    }
    Ok(value)
}

/// Parses exactly three finite coordinates from `tokens[start..]`.
fn parse_vec3(
    tokens: &[&str],
    start: usize,
    line: usize,
    what: &str,
) -> Result<[f32; 3], ImportError> {
    if tokens.len() != start + 3 {
        return Err(line_err(
            line,
            format!(
                "{what}: expected 3 coordinates, got {}",
                tokens.len() - start
            ),
        ));
    }
    Ok([
        parse_finite(tokens[start], line, what)?,
        parse_finite(tokens[start + 1], line, what)?,
        parse_finite(tokens[start + 2], line, what)?,
    ])
}

/// One tokenized, non-blank ASCII line with its 1-based line number.
struct AsciiLine<'a> {
    number: usize,
    /// Whitespace-split tokens of the line.
    tokens: Vec<&'a str>,
}

/// Parses ASCII STL text (the `solid` prefix and any BOM/leading
/// whitespace have already been verified/stripped by [`import_stl`]).
fn parse_ascii(text: &str) -> Result<ImportOutcome, ImportError> {
    let mut lines: Vec<AsciiLine<'_>> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.trim().is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        lines.push(AsciiLine {
            number: index + 1,
            tokens,
        });
    }
    let (first, rest_lines) = lines
        .split_first()
        .ok_or_else(|| err("empty ASCII STL (no 'solid' line)"))?;
    if first.tokens.first() != Some(&"solid") {
        return Err(line_err(
            first.number,
            "expected the ASCII STL 'solid' line",
        ));
    }
    // Solid name: everything after the `solid` keyword on its line.
    let solid_name = {
        let raw = text.lines().nth(first.number - 1).unwrap_or("");
        raw.trim()
            .strip_prefix("solid")
            .map_or("", str::trim)
            .to_owned()
    };

    let mut facets: Vec<Facet> = Vec::new();
    let mut cursor = 0_usize; // index into rest_lines
    let eof_line = text.matches('\n').count() + 1;
    let mut ended = false;
    while cursor < rest_lines.len() {
        let line = &rest_lines[cursor];
        cursor += 1;
        match line.tokens.first().copied() {
            Some("endsolid") => {
                ended = true;
                break;
            }
            Some("facet") => {
                let normal_line = line.number;
                if line.tokens.len() != 5 || line.tokens.get(1) != Some(&"normal") {
                    return Err(line_err(normal_line, "expected 'facet normal ni nj nk'"));
                }
                let normal = parse_vec3(&line.tokens, 2, normal_line, "facet normal")?;

                let outer = next_line(rest_lines, &mut cursor, eof_line, "'outer loop'")?;
                if outer.tokens.len() != 2
                    || outer.tokens.first() != Some(&"outer")
                    || outer.tokens.get(1) != Some(&"loop")
                {
                    return Err(line_err(outer.number, "expected 'outer loop'"));
                }

                let mut vertices = [[0.0_f32; 3]; 3];
                for slot in &mut vertices {
                    let vertex = next_line(rest_lines, &mut cursor, eof_line, "'vertex x y z'")?;
                    if vertex.tokens.first() != Some(&"vertex") {
                        return Err(line_err(
                            vertex.number,
                            "expected 'vertex x y z' (each facet has exactly 3 vertices)",
                        ));
                    }
                    *slot = parse_vec3(&vertex.tokens, 1, vertex.number, "vertex")?;
                }

                let endloop = next_line(rest_lines, &mut cursor, eof_line, "'endloop'")?;
                if endloop.tokens.len() != 1 || endloop.tokens.first() != Some(&"endloop") {
                    return Err(line_err(endloop.number, "expected 'endloop'"));
                }
                let endfacet = next_line(rest_lines, &mut cursor, eof_line, "'endfacet'")?;
                if endfacet.tokens.len() != 1 || endfacet.tokens.first() != Some(&"endfacet") {
                    return Err(line_err(endfacet.number, "expected 'endfacet'"));
                }
                facets.push(Facet { normal, vertices });
            }
            _ => {
                return Err(line_err(
                    line.number,
                    "expected 'facet normal ...' or 'endsolid'",
                ));
            }
        }
    }
    if !ended {
        return Err(line_err(
            eof_line,
            "unexpected end of input (missing 'endsolid')",
        ));
    }
    if cursor < rest_lines.len() {
        let extra = &rest_lines[cursor];
        return Err(line_err(
            extra.number,
            "unexpected content after 'endsolid'",
        ));
    }
    finish(&facets, Some(solid_name))
}

/// Returns the next non-blank line, or a truncated-input error naming
/// what was expected.
fn next_line<'a>(
    lines: &'a [AsciiLine<'_>],
    cursor: &mut usize,
    eof_line: usize,
    expected: &str,
) -> Result<&'a AsciiLine<'a>, ImportError> {
    let line = lines.get(*cursor).ok_or_else(|| {
        line_err(
            eof_line,
            format!("unexpected end of input (expected {expected})"),
        )
    })?;
    *cursor += 1;
    Ok(line)
}

/// Expands facets into the canonical soup mesh and assembles the scene:
/// one mesh, one root node, no materials/textures, empty UVs.
fn finish(facets: &[Facet], solid_name: Option<String>) -> Result<ImportOutcome, ImportError> {
    let mut diagnostics = Vec::new();
    if facets.is_empty() {
        diagnostics.push("no facets found".to_owned());
    }
    let mesh_name = match solid_name {
        Some(name) if !name.is_empty() => name,
        _ => "mesh0".to_owned(),
    };
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(facets.len() * 3);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(facets.len() * 3);
    let mut indices: Vec<u32> = Vec::with_capacity(facets.len() * 3);
    for facet in facets {
        for vertex in &facet.vertices {
            let index =
                u32::try_from(positions.len()).map_err(|_| err("vertex count exceeds u32"))?;
            positions.push(*vertex);
            normals.push(facet.normal);
            indices.push(index);
        }
    }
    let (bounds_min, bounds_max) = compute_bounds(&positions);
    let mesh = MeshData {
        name: mesh_name.clone(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    };
    let scene = CanonicalScene {
        prefabs: Vec::new(),
        name: STL_SCENE_NAME.to_owned(),
        nodes: vec![NodeData {
            name: mesh_name,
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
