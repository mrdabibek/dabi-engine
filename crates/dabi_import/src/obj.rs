//! Wavefront OBJ (+ MTL subset) import into canonical scene data.
//!
//! Std-only streaming parser (no external OBJ crate, no filesystem access):
//! the caller supplies both texts, so an OBJ `mtllib` reference is never
//! fetched. See [`import_obj`] for the supported subset and limitations.

use std::collections::HashMap;

use dabi_asset_types::{
    CanonicalScene, ColorSpace, MaterialData, MeshData, TextureData, TextureSource, compute_bounds,
};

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
///   coordinates; values are stored into `MeshData::uvs` (ADR-0005).
/// * `f` faces with 3+ corners are fan-triangulated `(0, i, i+1)`. Corner
///   forms `v`, `v/vt`, `v//vn`, `v/vt/vn` are supported. Indices are
///   1-based; negative indices are relative to the most recently defined
///   attribute (`-1` is the last one defined so far). `0`, unparseable, and
///   out-of-range indices (checked against the attribute counts defined so
///   far, including `vt`) are errors. **Strictness:** all corners of one
///   face must use the same form; mixed forms in one face are an error.
/// * Vertices are deduplicated per mesh into an indexed canonical mesh,
///   keyed by `(position index, normal index or none, uv index or none)`
///   in first-use order — the resolved `vt` index participates in the key
///   (ADR-0005), so corners sharing position/normal but differing in `vt`
///   become distinct canonical vertices. A corner without a normal gets a
///   zero normal and one summary diagnostic. UV invariant per mesh: if no
///   corner has `vt`, `uvs` is empty; otherwise `uvs` is parallel to
///   `positions` and corners lacking `vt` (in a mesh where other faces have
///   it) get `[0.0, 0.0]`, with one summary diagnostic for the import.
/// * `o name` / `g name` starts a new mesh **only when followed by faces**:
///   a group with no faces before the next group (or EOF) creates no mesh.
///   Faces before any group form an unnamed mesh. Unnamed meshes are named
///   `mesh{n}` by creation order.
/// * `usemtl name` collects the material (deduplicated by name, default
///   white unless the MTL supplied a `Kd` for it) into `scene.materials`
///   and binds it via `MeshData::material`. Binding rule (chosen): the
///   **first** material seen for a mesh wins — the active material when the
///   mesh's first face creates its builder, or the first `usemtl` encountered
///   while that builder is active. A later differing `usemtl` within the
///   same mesh retains the first material and yields one summary diagnostic.
///   The active material is OBJ-global state: it persists across `o`/`g`
///   group boundaries until changed. A bare `usemtl` with no name is ignored.
/// * MTL (`mtl_text`): `newmtl name` defines/reuses a material by name;
///   `Kd r g b` sets its base-color factor `[r, g, b, 1]`. A malformed `Kd`
///   (wrong token count, non-finite, or outside `0.0..=1.0`) leaves the
///   material white with a diagnostic (mirroring the GLB importer policy).
///   `map_Kd [options...] filename` (filename = last token; options are not
///   recorded in this slice) records an external texture bound to that
///   material's `base_color_texture`; unsafe paths (see `parse_mtl`) are
///   rejected with a diagnostic, and a second `map_Kd` for the same material
///   is ignored (first wins) with a diagnostic. Every other MTL directive is
///   counted into one summary diagnostic.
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
    let (materials, material_by_name, textures) = match mtl_text {
        Some(text) => parse_mtl(text, &mut diagnostics),
        None => (Vec::new(), HashMap::new(), Vec::new()),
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
        prefabs: Vec::new(),
        name: OBJ_SCENE_NAME.to_owned(),
        nodes: Vec::new(),
        meshes: state.meshes,
        materials: state.materials,
        textures,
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

/// Parses a `vt` payload: exactly two finite coordinates (stored).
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

/// One resolved face corner, including the resolved `vt` index (if any),
/// which participates in vertex deduplication (key `(v, vn, vt)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObjCorner {
    position: usize,
    normal: Option<usize>,
    uv: Option<usize>,
}

impl ObjCorner {
    /// Corner form identity for the mixed-form strictness check:
    /// `(has_uv, has_normal)`.
    const fn form(self) -> (bool, bool) {
        (self.uv.is_some(), self.normal.is_some())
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
            uv: None,
        }),
        2 => {
            if parts[1].is_empty() {
                return Err(invalid_obj_line(line, "invalid face corner format"));
            }
            let uv = resolve_face_index(parse_index_token(parts[1], line)?, uv_count, line)?;
            Ok(ObjCorner {
                position,
                normal: None,
                uv: Some(uv),
            })
        }
        _ => {
            if parts[2].is_empty() {
                return Err(invalid_obj_line(line, "invalid face corner format"));
            }
            let normal =
                resolve_face_index(parse_index_token(parts[2], line)?, normal_count, line)?;
            let uv = if parts[1].is_empty() {
                None
            } else {
                Some(resolve_face_index(
                    parse_index_token(parts[1], line)?,
                    uv_count,
                    line,
                )?)
            };
            Ok(ObjCorner {
                position,
                normal: Some(normal),
                uv,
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

/// Returns true when a `map_Kd` filename is safe to record verbatim as a
/// relative path: non-empty, no `..` component, not absolute (no leading
/// `/` and no drive prefix such as `C:`), and containing no backslash,
/// `%`, or `://` scheme marker. Shared with the USD importer, which
/// applies the same policy to `inputs:diffuseColorTexture` assets.
pub(crate) fn map_kd_path_is_safe(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains('%') {
        return false;
    }
    if path.contains("://") {
        return false;
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    !path.split('/').any(|component| component == "..")
}

/// Parses MTL text into materials (insertion order, deduplicated by name)
/// and the external textures recorded from `map_Kd` lines. Diagnostics: one
/// per malformed/outside-material `Kd`, one per rejected/duplicate/outside
/// `map_Kd`, plus one summary when any other property lines are present.
fn parse_mtl(
    mtl_text: &str,
    diagnostics: &mut Vec<String>,
) -> (Vec<MaterialData>, HashMap<String, usize>, Vec<TextureData>) {
    let white = MaterialData::default().base_color_factor;
    let mut materials: Vec<MaterialData> = Vec::new();
    let mut textures: Vec<TextureData> = Vec::new();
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
                        // Canonical defaults (OBJ/MTL has no metallic
                        // concept in this slice): dielectric + rough,
                        // matching MaterialData::default().
                        metallic_factor: 0.0,
                        roughness_factor: 1.0,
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
            // `map_Kd [options...] filename`: filename is the last token;
            // options are not recorded in this slice. First valid `map_Kd`
            // per material wins; rejected paths bind nothing.
            "map_Kd" => match current {
                Some(material_index) => {
                    if materials[material_index].base_color_texture.is_some() {
                        diagnostics.push(format!(
                            "mtl line {line_no}: multiple map_Kd for material '{}'; first map_Kd retained",
                            materials[material_index].name
                        ));
                    } else {
                        let filename = if tokens.len() >= 2 {
                            tokens[tokens.len() - 1]
                        } else {
                            ""
                        };
                        if map_kd_path_is_safe(filename) {
                            let texture_index = textures.len();
                            textures.push(TextureData {
                                name: filename.to_owned(),
                                source: TextureSource::External {
                                    relative_path: filename.to_owned(),
                                },
                                width: None,
                                height: None,
                                color_space: ColorSpace::Unknown,
                            });
                            materials[material_index].base_color_texture = Some(texture_index);
                        } else {
                            diagnostics.push(format!(
                                "mtl line {line_no}: map_Kd path rejected for material '{}': '{filename}'",
                                materials[material_index].name
                            ));
                        }
                    }
                }
                None => diagnostics.push(format!(
                    "mtl line {line_no}: map_Kd outside a material; ignored"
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
    (materials, by_name, textures)
}

/// A mesh under construction: deduplicated canonical vertices in first-use
/// order plus triangle indices. `uvs` is built parallel to `positions`
/// (placeholder `[0.0, 0.0]` for corners without `vt`); it is discarded at
/// finish when no corner of this mesh ever had a `vt`.
struct ObjMeshBuilder {
    name: String,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    dedup: HashMap<(usize, Option<usize>, Option<usize>), u32>,
    has_any_uv: bool,
    has_any_no_uv: bool,
    material: Option<usize>,
    spans_multiple_materials: bool,
}

impl ObjMeshBuilder {
    /// Records a `usemtl` seen while this builder is active: the first
    /// material wins; a later differing material only flags the span.
    fn note_usemtl(&mut self, material_index: usize) {
        match self.material {
            None => self.material = Some(material_index),
            Some(existing) if existing != material_index => {
                self.spans_multiple_materials = true;
            }
            Some(_) => {}
        }
    }

    /// Returns the canonical index for `corner`, appending a new vertex on
    /// first use. A corner without a normal appends a zero normal and sets
    /// `missing_normal`; a corner without a `vt` appends `[0.0, 0.0]`.
    fn add_corner(
        &mut self,
        corner: ObjCorner,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        line: usize,
        missing_normal: &mut bool,
    ) -> Result<u32, ImportError> {
        if corner.uv.is_some() {
            self.has_any_uv = true;
        } else {
            self.has_any_no_uv = true;
        }
        let key = (corner.position, corner.normal, corner.uv);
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
        let uv = if let Some(uv_index) = corner.uv {
            uvs.get(uv_index)
                .copied()
                .ok_or_else(|| invalid_obj_line(line, "face index out of range"))?
        } else {
            [0.0, 0.0]
        };
        let index = u32::try_from(self.positions.len())
            .map_err(|_| invalid_obj_line(line, "vertex count exceeds u32"))?;
        self.positions.push(position);
        self.normals.push(normal);
        self.uvs.push(uv);
        self.dedup.insert(key, index);
        Ok(index)
    }
}

/// One-shot summary-diagnostic flags, deferred to `push_summary_diagnostics`.
#[derive(Default)]
struct SummaryFlags {
    missing_normal: bool,
    missing_uv_fill: bool,
    multi_material_mesh: bool,
}

/// Mutable OBJ parse state.
struct ObjParseState {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    meshes: Vec<MeshData>,
    materials: Vec<MaterialData>,
    material_by_name: HashMap<String, usize>,
    diagnostics: Vec<String>,
    current: Option<ObjMeshBuilder>,
    pending_group_name: Option<String>,
    active_material: Option<usize>,
    next_builder_index: usize,
    unknown_directive_count: usize,
    face_count: usize,
    summary_flags: SummaryFlags,
    saw_mtllib: bool,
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
            uvs: Vec::new(),
            meshes: Vec::new(),
            materials,
            material_by_name,
            diagnostics,
            current: None,
            pending_group_name: None,
            active_material: None,
            next_builder_index: 0,
            unknown_directive_count: 0,
            face_count: 0,
            summary_flags: SummaryFlags::default(),
            saw_mtllib: false,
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
                let uv = parse_vec2_line(tokens, line)?;
                self.uvs.push(uv);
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
            if builder.has_any_uv && builder.has_any_no_uv {
                self.summary_flags.missing_uv_fill = true;
            }
            if builder.spans_multiple_materials {
                self.summary_flags.multi_material_mesh = true;
            }
            let (bounds_min, bounds_max) = compute_bounds(&builder.positions);
            self.meshes.push(MeshData {
                name: builder.name,
                positions: builder.positions,
                normals: builder.normals,
                indices: builder.indices,
                bounds_min,
                bounds_max,
                // Invariant: empty when this mesh never had a `vt`;
                // otherwise parallel to `positions` (builder filled gaps).
                uvs: if builder.has_any_uv {
                    builder.uvs
                } else {
                    Vec::new()
                },
                material: builder.material,
                joint_indices: Vec::new(),
                joint_weights: Vec::new(),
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
            uvs: Vec::new(),
            indices: Vec::new(),
            dedup: HashMap::new(),
            has_any_uv: false,
            has_any_no_uv: false,
            // Material active at the first face counts as this mesh's first.
            material: self.active_material,
            spans_multiple_materials: false,
        }
    }

    /// Ensures a material exists for `name` (white default) and returns its index.
    fn ensure_material(&mut self, name: &str) -> usize {
        if let Some(&existing) = self.material_by_name.get(name) {
            return existing;
        }
        let material_index = self.materials.len();
        self.materials.push(MaterialData {
            name: name.to_owned(),
            base_color_factor: MaterialData::default().base_color_factor,
            base_color_texture: None,
            metallic_factor: 0.0,
            roughness_factor: 1.0,
        });
        self.material_by_name
            .insert(name.to_owned(), material_index);
        material_index
    }

    fn handle_usemtl(&mut self, name_tokens: &[&str]) {
        if name_tokens.is_empty() {
            return;
        }
        let name = name_tokens.join(" ");
        if name.is_empty() {
            return;
        }
        let material_index = self.ensure_material(&name);
        self.active_material = Some(material_index);
        if let Some(builder) = &mut self.current {
            builder.note_usemtl(material_index);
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
                self.uvs.len(),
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
                &self.uvs,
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
            self.summary_flags.missing_normal = true;
        }
        self.face_count += 1;
        self.current = Some(builder);
        Ok(())
    }

    /// Appends the deferred one-shot diagnostics in a fixed order: unknown
    /// directives, UV fill, missing normals, multi-material meshes, then
    /// "no faces found".
    fn push_summary_diagnostics(&mut self) {
        if self.unknown_directive_count > 0 {
            self.diagnostics.push(format!(
                "unsupported OBJ directives ignored ({} lines)",
                self.unknown_directive_count
            ));
        }
        if self.summary_flags.missing_uv_fill {
            self.diagnostics
                .push("uv coordinates missing for some corners; [0, 0] substituted".to_owned());
        }
        if self.summary_flags.missing_normal {
            self.diagnostics
                .push("missing vertex normals; zero normals substituted".to_owned());
        }
        if self.summary_flags.multi_material_mesh {
            self.diagnostics
                .push("mesh spans multiple usemtl materials; first material bound".to_owned());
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
                uv: None
            })
        );
        assert_eq!(
            parse_corner("2/3", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: None,
                uv: Some(2)
            })
        );
        assert_eq!(
            parse_corner("2//3", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: Some(2),
                uv: None
            })
        );
        assert_eq!(
            parse_corner("2/3/1", 3, 3, 3, 1).ok(),
            Some(ObjCorner {
                position: 1,
                normal: Some(0),
                uv: Some(2)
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
        // vt index is validated (and retained for dedup/UV storage).
        assert!(parse_corner("1/9", 3, 3, 3, 5).is_err());
        assert!(parse_corner("1//9", 3, 3, 3, 5).is_err());
    }

    #[test]
    fn map_kd_path_safety_rules() {
        assert!(map_kd_path_is_safe("textures/red.png"));
        assert!(map_kd_path_is_safe("tex.png"));
        assert!(!map_kd_path_is_safe(""));
        assert!(!map_kd_path_is_safe("../escape.png"));
        assert!(!map_kd_path_is_safe("a/../b.png"));
        assert!(!map_kd_path_is_safe("/abs.png"));
        assert!(!map_kd_path_is_safe("C:/tex.png"));
        assert!(!map_kd_path_is_safe("a\\b.png"));
        assert!(!map_kd_path_is_safe("%2e%2e/escape.png"));
        assert!(!map_kd_path_is_safe("https://example.com/tex.png"));
        // `..` only rejected as a whole path component.
        assert!(map_kd_path_is_safe("a/..hidden/tex.png"));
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
