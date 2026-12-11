//! Wavefront OBJ (+ MTL subset) import into canonical scene data.
//!
//! Std-only streaming parser (no external OBJ crate, no filesystem access):
//! the caller supplies both texts, so an OBJ `mtllib` reference is never
//! fetched. See [`import_obj`] for the supported subset and limitations.

use std::collections::HashMap;

use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, compute_bounds};

use crate::{ImportError, ImportOutcome, ImportReport};

/// Scene name assigned to every OBJ import.
pub const OBJ_SCENE_NAME: &str = "obj_import";

/// Imports Wavefront OBJ text into canonical Dabi scene data.
///
/// `mtl_text` is the caller-supplied MTL content (if any); the parser itself
/// performs no I/O, so paths inside the OBJ (`mtllib …`) are never opened.
///
/// # Supported subset
///
/// * Lines: a trailing `\r` is stripped (CRLF-safe), blank lines and `#`
///   comments are ignored, tokens are whitespace-split. Tokens from the
///   first `#`-prefixed token on a line onward are treated as a comment.
/// * `v x y z` / `vn x y z`: exactly three finite `f32` coordinates, else
///   [`ImportError::InvalidObjLine`]. `vt u v`: exactly two finite
///   coordinates; UVs are parsed, validated, and counted, but **not stored**
///   (there is no canonical UV field yet) — one diagnostic is emitted when
///   any `vt` is present.
/// * `f` faces with 3+ corners are fan-triangulated `(0, i, i+1)`. Corner
///   forms `v`, `v/vt`, `v//vn`, `v/vt/vn` are supported. Indices are
///   1-based; negative indices are relative to the most recently defined
///   attribute (`-1` is the last one defined so far). `0`, unparseable, and
///   out-of-range indices (checked against the attribute counts defined so
///   far, including `vt`) are errors. **Strictness:** all corners of one
///   face must use the same form; mixed forms in one face are an error.
/// * Vertices are deduplicated per mesh into an indexed canonical mesh,
///   keyed by `(position index, normal index or none)` in first-use order
///   (`vt` does not participate in the key). A corner without a normal gets
///   a zero normal and one summary diagnostic.
/// * `o name` / `g name` starts a new mesh **only when followed by faces**:
///   a group with no faces before the next group (or EOF) creates no mesh.
///   Faces before any group form an unnamed mesh. Unnamed meshes are named
///   `mesh{n}` by creation order.
/// * `usemtl name` collects the material (deduplicated by name, default
///   white unless the MTL supplied a `Kd` for it) into `scene.materials`.
///   The mesh↔material binding itself is not representable in `MeshData`
///   (the same known limitation as the GLB importer), so one diagnostic is
///   emitted when `usemtl` is used. A bare `usemtl` with no name is ignored.
/// * MTL (`mtl_text`): `newmtl name` defines/reuses a material by name;
///   `Kd r g b` sets its base-color factor `[r, g, b, 1]`. A malformed `Kd`
///   (wrong token count, non-finite, or outside `0.0..=1.0`) leaves the
///   material white with a diagnostic (mirroring the GLB importer policy).
///   Every other MTL directive is counted into one summary diagnostic.
/// * `mtllib …` is never loaded: one diagnostic tells the caller to pass the
///   MTL as `mtl_text`. `s` smoothing lines are ignored silently (they do
///   not affect the imported geometry in this slice). Every other directive
///   (`l`, `p`, `curv`, …) is counted into one aggregated diagnostic.
/// * Empty input (or input with no faces) is **not** an error: it yields an
///   empty scene (0 meshes) plus a `"no faces found"` diagnostic.
///
/// Bounds are computed with [`compute_bounds`]. The returned scene has no
/// nodes (OBJ groups become meshes directly; nothing is parented).
///
/// # Errors
///
/// Malformed OBJ lines return [`ImportError::InvalidObjLine`] with the
/// 1-based line number. MTL problems are diagnostics, never errors.
pub fn import_obj(obj_text: &str, mtl_text: Option<&str>) -> Result<ImportOutcome, ImportError> {
    let mut diagnostics = Vec::new();
    let (materials, material_by_name) = match mtl_text {
        Some(text) => parse_mtl(text, &mut diagnostics),
        None => (Vec::new(), HashMap::new()),
    };
    let mut state = ObjParseState::new(materials, material_by_name, diagnostics);

    for (index, raw_line) in obj_text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let mut tokens: Vec<&str> = line.split_whitespace().collect();
        if let Some(comment_at) = tokens.iter().position(|token| token.starts_with('#')) {
            tokens.truncate(comment_at);
        }
        if tokens.is_empty() {
            continue;
        }
        state.process_line(&tokens, line_no)?;
    }
    state.finish_current();
    state.push_summary_diagnostics();

    let scene = CanonicalScene {
        name: OBJ_SCENE_NAME.to_owned(),
        nodes: Vec::new(),
        meshes: state.meshes,
        materials: state.materials,
        textures: Vec::new(),
        animations: Vec::new(),
        skins: Vec::new(),
    };
    let report = ImportReport {
        mesh_count: scene.mesh_count(),
        node_count: scene.node_count(),
        triangle_count: scene.triangle_count(),
        vertex_count: scene.meshes.iter().map(MeshData::vertex_count).sum(),
        diagnostics: state.diagnostics,
    };
    Ok(ImportOutcome { scene, report })
}

fn invalid_obj_line(line: usize, message: &'static str) -> ImportError {
    ImportError::InvalidObjLine { line, message }
}

/// Parses one finite `f32` token.
fn parse_finite_f32(token: &str, line: usize, message: &'static str) -> Result<f32, ImportError> {
    let value = token
        .parse::<f32>()
        .map_err(|_| invalid_obj_line(line, message))?;
    if !value.is_finite() {
        return Err(invalid_obj_line(line, message));
    }
    Ok(value)
}

/// Parses a `v`/`vn` payload: exactly three finite coordinates.
fn parse_vec3_line(
    tokens: &[&str],
    line: usize,
    message: &'static str,
) -> Result<[f32; 3], ImportError> {
    if tokens.len() != 4 {
        return Err(invalid_obj_line(line, message));
    }
    Ok([
        parse_finite_f32(tokens[1], line, message)?,
        parse_finite_f32(tokens[2], line, message)?,
        parse_finite_f32(tokens[3], line, message)?,
    ])
}

/// Parses a `vt` payload: exactly two finite coordinates (values discarded,
/// the caller only counts the line).
fn parse_vec2_line(tokens: &[&str], line: usize) -> Result<[f32; 2], ImportError> {
    const MESSAGE: &str = "expected 2 finite uv coordinates";
    if tokens.len() != 3 {
        return Err(invalid_obj_line(line, MESSAGE));
    }
    Ok([
        parse_finite_f32(tokens[1], line, MESSAGE)?,
        parse_finite_f32(tokens[2], line, MESSAGE)?,
    ])
}

/// Resolves a raw OBJ face index against the number of attributes of its
/// kind defined so far: positive is 1-based absolute, negative is relative
/// (`-1` is the last defined). Zero and out-of-range are errors.
fn resolve_face_index(raw: i64, count: usize, line: usize) -> Result<usize, ImportError> {
    if raw == 0 {
        return Err(invalid_obj_line(line, "face index must not be zero"));
    }
    if raw > 0 {
        let one_based =
            usize::try_from(raw).map_err(|_| invalid_obj_line(line, "face index out of range"))?;
        let zero_based = one_based
            .checked_sub(1)
            .ok_or_else(|| invalid_obj_line(line, "face index must not be zero"))?;
        if zero_based >= count {
            return Err(invalid_obj_line(line, "face index out of range"));
        }
        Ok(zero_based)
    } else {
        let back = usize::try_from(raw.unsigned_abs())
            .map_err(|_| invalid_obj_line(line, "face index out of range"))?;
        if back > count {
            return Err(invalid_obj_line(line, "face index out of range"));
        }
        Ok(count - back)
    }
}

fn parse_index_token(token: &str, line: usize) -> Result<i64, ImportError> {
    token
        .parse::<i64>()
        .map_err(|_| invalid_obj_line(line, "face index is not a valid integer"))
}

/// One resolved face corner. The `vt` index itself is validated during
/// parsing but not retained (UVs are not stored); only its presence matters
/// for the corner-form (strictness) check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObjCorner {
    position: usize,
    normal: Option<usize>,
    has_uv: bool,
}

impl ObjCorner {
    /// Corner form identity for the mixed-form strictness check:
    /// `(has_uv, has_normal)`.
    const fn form(self) -> (bool, bool) {
        (self.has_uv, self.normal.is_some())
    }
}

/// Parses one face corner token (`v`, `v/vt`, `v//vn`, or `v/vt/vn`)
/// against the attribute counts defined so far.
fn parse_corner(
    token: &str,
    position_count: usize,
    uv_count: usize,
    normal_count: usize,
    line: usize,
) -> Result<ObjCorner, ImportError> {
    let parts: Vec<&str> = token.split('/').collect();
    if parts.len() > 3 || parts[0].is_empty() {
        return Err(invalid_obj_line(line, "invalid face corner format"));
    }
    let position = resolve_face_index(parse_index_token(parts[0], line)?, position_count, line)?;
    match parts.len() {
        1 => Ok(ObjCorner {
            position,
            normal: None,
            has_uv: false,
        }),
        2 => {
            if parts[1].is_empty() {
                return Err(invalid_obj_line(line, "invalid face corner format"));
            }
            resolve_face_index(parse_index_token(parts[1], line)?, uv_count, line)?;
            Ok(ObjCorner {
                position,
                normal: None,
                has_uv: true,
            })
        }
        _ => {
            if parts[2].is_empty() {
                return Err(invalid_obj_line(line, "invalid face corner format"));
            }
            let normal =
                resolve_face_index(parse_index_token(parts[2], line)?, normal_count, line)?;
            let has_uv = if parts[1].is_empty() {
                false
            } else {
                resolve_face_index(parse_index_token(parts[1], line)?, uv_count, line)?;
                true
            };
            Ok(ObjCorner {
                position,
                normal: Some(normal),
                has_uv,
            })
        }
    }
}

/// Parses an MTL `Kd` line payload into `[r, g, b, 1]`, requiring exactly
/// three finite components in `0.0..=1.0`.
fn parse_kd(tokens: &[&str]) -> Option<[f32; 4]> {
    if tokens.len() != 4 {
        return None;
    }
    let mut rgb = [0.0_f32; 3];
    for (slot, token) in rgb.iter_mut().zip(&tokens[1..]) {
        let value = token.parse::<f32>().ok()?;
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return None;
        }
        *slot = value;
    }
    Some([rgb[0], rgb[1], rgb[2], 1.0])
}

/// Parses MTL text into materials (insertion order, deduplicated by name).
/// Diagnostics: one per malformed/outside-material `Kd`, plus one summary
/// when any non-`Kd` property lines are present.
fn parse_mtl(
    mtl_text: &str,
    diagnostics: &mut Vec<String>,
) -> (Vec<MaterialData>, HashMap<String, usize>) {
    let white = MaterialData::default().base_color_factor;
    let mut materials: Vec<MaterialData> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();
    let mut current: Option<usize> = None;
    let mut beyond_kd_lines = 0_usize;

    for (index, raw_line) in mtl_text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let mut tokens: Vec<&str> = line.split_whitespace().collect();
        if let Some(comment_at) = tokens.iter().position(|token| token.starts_with('#')) {
            tokens.truncate(comment_at);
        }
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "newmtl" => {
                let name = tokens[1..].join(" ");
                current = if let Some(&existing) = by_name.get(&name) {
                    Some(existing)
                } else {
                    let material_index = materials.len();
                    materials.push(MaterialData {
                        name: name.clone(),
                        base_color_factor: white,
                        base_color_texture: None,
                    });
                    by_name.insert(name, material_index);
                    Some(material_index)
                };
            }
            "Kd" => match current {
                Some(material_index) => {
                    if let Some(factor) = parse_kd(&tokens) {
                        materials[material_index].base_color_factor = factor;
                    } else {
                        materials[material_index].base_color_factor = white;
                        diagnostics.push(format!(
                            "mtl line {line_no}: material '{}' Kd is malformed; using default white",
                            materials[material_index].name
                        ));
                    }
                }
                None => diagnostics.push(format!(
                    "mtl line {line_no}: Kd outside a material; ignored"
                )),
            },
            _ => beyond_kd_lines += 1,
        }
    }
    if beyond_kd_lines > 0 {
        diagnostics.push(format!(
            "mtl properties beyond Kd are not imported ({beyond_kd_lines} lines)"
        ));
    }
    (materials, by_name)
}

/// A mesh under construction: deduplicated canonical vertices in first-use
/// order plus triangle indices.
struct ObjMeshBuilder {
    name: String,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    dedup: HashMap<(usize, Option<usize>), u32>,
}

impl ObjMeshBuilder {
    /// Returns the canonical index for `corner`, appending a new vertex on
    /// first use. A corner without a normal appends a zero normal and sets
    /// `missing_normal`.
    fn add_corner(
        &mut self,
        corner: ObjCorner,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        line: usize,
        missing_normal: &mut bool,
    ) -> Result<u32, ImportError> {
        let key = (corner.position, corner.normal);
        if let Some(&existing) = self.dedup.get(&key) {
            return Ok(existing);
        }
        let position = positions
            .get(corner.position)
            .copied()
            .ok_or_else(|| invalid_obj_line(line, "face index out of range"))?;
        let normal = if let Some(normal_index) = corner.normal {
            normals
                .get(normal_index)
                .copied()
                .ok_or_else(|| invalid_obj_line(line, "face index out of range"))?
        } else {
            *missing_normal = true;
            [0.0, 0.0, 0.0]
        };
        let index = u32::try_from(self.positions.len())
            .map_err(|_| invalid_obj_line(line, "vertex count exceeds u32"))?;
        self.positions.push(position);
        self.normals.push(normal);
        self.dedup.insert(key, index);
        Ok(index)
    }
}

/// Mutable OBJ parse state.
struct ObjParseState {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uv_count: usize,
    meshes: Vec<MeshData>,
    materials: Vec<MaterialData>,
    material_by_name: HashMap<String, usize>,
    diagnostics: Vec<String>,
    current: Option<ObjMeshBuilder>,
    pending_group_name: Option<String>,
    next_builder_index: usize,
    unknown_directive_count: usize,
    face_count: usize,
    missing_normal: bool,
    saw_mtllib: bool,
    saw_usemtl_binding: bool,
}

impl ObjParseState {
    fn new(
        materials: Vec<MaterialData>,
        material_by_name: HashMap<String, usize>,
        diagnostics: Vec<String>,
    ) -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uv_count: 0,
            meshes: Vec::new(),
            materials,
            material_by_name,
            diagnostics,
            current: None,
            pending_group_name: None,
            next_builder_index: 0,
            unknown_directive_count: 0,
            face_count: 0,
            missing_normal: false,
            saw_mtllib: false,
            saw_usemtl_binding: false,
        }
    }

    fn process_line(&mut self, tokens: &[&str], line: usize) -> Result<(), ImportError> {
        match tokens[0] {
            "v" => {
                let point = parse_vec3_line(tokens, line, "expected 3 finite vertex coordinates")?;
                self.positions.push(point);
            }
            "vn" => {
                let normal = parse_vec3_line(tokens, line, "expected 3 finite normal coordinates")?;
                self.normals.push(normal);
            }
            "vt" => {
                parse_vec2_line(tokens, line)?;
                self.uv_count += 1;
            }
            "f" => self.add_face(tokens, line)?,
            "o" | "g" => {
                let name = tokens[1..].join(" ");
                self.start_group(name);
            }
            "usemtl" => self.handle_usemtl(&tokens[1..]),
            "mtllib" => self.handle_mtllib(),
            // Smoothing groups do not affect this slice's geometry.
            "s" => {}
            _ => self.unknown_directive_count += 1,
        }
        Ok(())
    }

    /// Starts a pending group; the previous mesh (if it received faces) is
    /// finalized. A group that never receives faces creates no mesh.
    fn start_group(&mut self, name: String) {
        self.finish_current();
        self.pending_group_name = Some(name);
    }

    fn finish_current(&mut self) {
        if let Some(builder) = self.current.take() {
            let (bounds_min, bounds_max) = compute_bounds(&builder.positions);
            self.meshes.push(MeshData {
                name: builder.name,
                positions: builder.positions,
                normals: builder.normals,
                indices: builder.indices,
                bounds_min,
                bounds_max,
                uvs: Vec::new(),
                material: None,
            });
        }
    }

    fn make_builder(&mut self) -> ObjMeshBuilder {
        let builder_index = self.next_builder_index;
        self.next_builder_index += 1;
        let name = match self.pending_group_name.take() {
            Some(name) if !name.is_empty() => name,
            _ => format!("mesh{builder_index}"),
        };
        ObjMeshBuilder {
            name,
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            dedup: HashMap::new(),
        }
    }

    fn handle_usemtl(&mut self, name_tokens: &[&str]) {
        if name_tokens.is_empty() {
            return;
        }
        let name = name_tokens.join(" ");
        if name.is_empty() {
            return;
        }
        if !self.saw_usemtl_binding {
            self.diagnostics.push(
                "material assignment not bound to mesh in canonical data (Phase 2)".to_owned(),
            );
            self.saw_usemtl_binding = true;
        }
        if !self.material_by_name.contains_key(&name) {
            let material_index = self.materials.len();
            self.materials.push(MaterialData {
                name: name.clone(),
                base_color_factor: MaterialData::default().base_color_factor,
                base_color_texture: None,
            });
            self.material_by_name.insert(name, material_index);
        }
    }

    fn handle_mtllib(&mut self) {
        if !self.saw_mtllib {
            self.diagnostics
                .push("external mtllib not loaded by import_obj (pass mtl_text)".to_owned());
            self.saw_mtllib = true;
        }
    }

    fn add_face(&mut self, tokens: &[&str], line: usize) -> Result<(), ImportError> {
        if tokens.len() < 4 {
            return Err(invalid_obj_line(line, "face needs at least 3 vertices"));
        }
        let mut corners = Vec::with_capacity(tokens.len() - 1);
        for token in &tokens[1..] {
            corners.push(parse_corner(
                token,
                self.positions.len(),
                self.uv_count,
                self.normals.len(),
                line,
            )?);
        }
        let first_form = corners[0].form();
        if corners.iter().any(|corner| corner.form() != first_form) {
            return Err(invalid_obj_line(
                line,
                "mixed face corner forms in one face are not supported",
            ));
        }

        let mut builder = match self.current.take() {
            Some(builder) => builder,
            None => self.make_builder(),
        };
        let mut corner_missing_normal = false;
        let mut canonical_indices = Vec::with_capacity(corners.len());
        for corner in &corners {
            let canonical = builder.add_corner(
                *corner,
                &self.positions,
                &self.normals,
                line,
                &mut corner_missing_normal,
            )?;
            canonical_indices.push(canonical);
        }
        // Fan triangulation of the polygon: (0, i, i+1) for i in 1..n-1.
        let first_index = canonical_indices[0];
        for i in 1..canonical_indices.len() - 1 {
            builder.indices.push(first_index);
            builder.indices.push(canonical_indices[i]);
            builder.indices.push(canonical_indices[i + 1]);
        }
        if corner_missing_normal {
            self.missing_normal = true;
        }
        self.face_count += 1;
        self.current = Some(builder);
        Ok(())
    }

    /// Appends the deferred one-shot diagnostics in a fixed order: unknown
    /// directives, UVs, missing normals, then "no faces found".
    fn push_summary_diagnostics(&mut self) {
        if self.unknown_directive_count > 0 {
            self.diagnostics.push(format!(
                "unsupported OBJ directives ignored ({} lines)",
                self.unknown_directive_count
            ));
        }
        if self.uv_count > 0 {
            self.diagnostics.push(
                "uv coordinates present but not imported (no canonical UV field yet)".to_owned(),
            );
        }
        if self.missing_normal {
            self.diagnostics
                .push("missing vertex normals; zero normals substituted".to_owned());
        }
        if self.face_count == 0 {
            self.diagnostics.push("no faces found".to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_face_index_absolute_and_relative() {
        assert_eq!(resolve_face_index(1, 3, 1).ok(), Some(0));
        assert_eq!(resolve_face_index(3, 3, 1).ok(), Some(2));
        assert_eq!(resolve_face_index(-1, 3, 1).ok(), Some(2));
        assert_eq!(resolve_face_index(-3, 3, 1).ok(), Some(0));
    }

    #[test]
    fn resolve_face_index_rejects_zero_and_out_of_range() {
        assert_eq!(
            resolve_face_index(0, 3, 7),
            Err(invalid_obj_line(7, "face index must not be zero"))
        );
        assert_eq!(
            resolve_face_index(4, 3, 7),
            Err(invalid_obj_line(7, "face index out of range"))
        );
        assert_eq!(
            resolve_face_index(-4, 3, 7),
            Err(invalid_obj_line(7, "face index out of range"))
        );
        assert_eq!(
            resolve_face_index(1, 0, 7),
            Err(invalid_obj_line(7, "face index out of range"))
        );
    }

    #[test]
    fn parse_corner_all_four_forms() {
        assert_eq!(
            parse_corner("2", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: None,
                has_uv: false
            })
        );
        assert_eq!(
            parse_corner("2/3", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: None,
                has_uv: true
            })
        );
        assert_eq!(
            parse_corner("2//3", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: Some(2),
                has_uv: false
            })
        );
        assert_eq!(
            parse_corner("2/3/1", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: Some(0),
                has_uv: true
            })
        );
        assert_eq!(
            parse_corner("-1//-1", 3, 3, 3, 1).ok().map(|c| c.position),
            Some(2)
        );
    }

    #[test]
    fn parse_corner_rejects_malformed_forms() {
        for token in ["1/", "1//", "1/2/", "/1", "1/2/3/4", "1//x", "x"] {
            assert!(
                parse_corner(token, 3, 3, 3, 5).is_err(),
                "token {token} must be rejected"
            );
        }
        // vt index is validated even though UVs are not stored.
        assert!(parse_corner("1/9", 3, 3, 3, 5).is_err());
        assert!(parse_corner("1//9", 3, 3, 3, 5).is_err());
    }

    #[test]
    fn parse_kd_requires_three_in_range_components() {
        assert_eq!(
            parse_kd(&["Kd", "1", "0.5", "0"]),
            Some([1.0, 0.5, 0.0, 1.0])
        );
        assert_eq!(parse_kd(&["Kd", "2", "0", "0"]), None);
        assert_eq!(parse_kd(&["Kd", "inf", "0", "0"]), None);
        assert_eq!(parse_kd(&["Kd", "0.5", "0.5"]), None);
    }

    #[test]
    fn parse_finite_f32_rejects_non_finite() {
        assert_eq!(parse_finite_f32("1.5", 3, "m").ok(), Some(1.5));
        assert!(parse_finite_f32("inf", 3, "m").is_err());
        assert!(parse_finite_f32("NaN", 3, "m").is_err());
        assert!(parse_finite_f32("abc", 3, "m").is_err());
    }
}
