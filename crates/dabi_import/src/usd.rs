//! Text USD (`.usda` subset) import into canonical scene data.
//!
//! Hand-written tokenizer + recursive-descent parser (std only, no new
//! dependencies, no filesystem access): the caller supplies the text (or,
//! for [`import_usd`], the raw bytes to sniff). See [`import_usda`] for the
//! supported subset and the explicit v1 non-goals (binary USD, shading
//! networks beyond one `UsdPreviewSurface` per material,
//! references/variants/payloads, skinning, animation).

use dabi_asset_types::{
    CanonicalScene, ColorSpace, MaterialData, MeshData, NodeData, TextureData, TextureSource,
    compute_bounds,
};

use crate::obj::map_kd_path_is_safe;
use crate::{ImportError, ImportOutcome, ImportReport};

/// Scene name assigned to every USD import.
pub const USD_SCENE_NAME: &str = "usd_import";

/// Imports text USD (`.usda`) into canonical Dabi scene data.
///
/// # Supported subset (v1)
///
/// * Header: a leading `#usda 1.0` line is a comment and is skipped like
///   every other `#` comment; the header is **optional** — headerless text
///   in the subset below parses too. The version token is not validated.
///   An optional layer-metadata block `( ... )` before the first prim is
///   skipped. Empty text (no prims at all) is an error.
/// * Prims: only the `def` specifier, with a type name and a quoted name
///   (`def Xform "Name" { ... }`); prim metadata in `( ... )` after the
///   name is skipped. `Xform` prims nest arbitrarily and each becomes one
///   [`NodeData`] whose `children` mirror the USD nesting; `Scope` prims
///   are grouping nodes with an identity transform. Node/mesh name order
///   is source (pre-order) order, matching the other importers.
/// * Transforms: per-prim `xformOp:translate` (any 3-vector type, usually
///   `double3`), `xformOp:rotateXYZ` (`float3`, **degrees**, composed as
///   `Rz * Ry * Rx`), and `xformOp:scale` (`float3`), in any order or
///   presence, on `Xform`, `Scope`, and `Mesh` prims alike. They fill
///   [`NodeData`]'s `translation` / `rotation_xyzw` / `scale` directly,
///   i.e. the canonical `T * R * S` composition the other importers
///   produce. `xformOpOrder` is parsed and ignored (the ops are read
///   individually; a non-canonical op order therefore still yields the
///   canonical `T * R * S` reading — a documented v1 simplification).
///   Any other `xformOp:*` (e.g. `rotateX`, a matrix `transform` op) is a
///   hard error. USD is Y-up right-handed with `-Z` forward — the Dabi
///   convention — so positions and transforms are copied without axis
///   conversion, exactly as for OBJ.
/// * Meshes: each `def Mesh` prim becomes one [`MeshData`] plus its node.
///   Required: `points` (`float3[]`), `faceVertexCounts` (`int[]`), and
///   `faceVertexIndices` (`int[]`). Optional: `normals` (`normal3f[]` or
///   any 3-vector array; a `(interpolation = "vertex")` metadata block,
///   or a standalone `interpolation` attribute, is accepted — any other
///   interpolation is a hard error) and `primvars:st` (`float2[]`, same
///   interpolation rule), including the indexed form
///   `primvars:st:indices` (expanded against `primvars:st`). Arrays are
///   parallel to `points`: a length mismatch is a hard error. Polygon
///   faces are fan-triangulated `(0, i, i+1)` (convex faces assumed),
///   mirroring the OBJ importer; face indices address `points` directly
///   (no vertex deduplication — USD arrays are already per-vertex).
///   `extent`, `subdivisionScheme`, and `doubleSided` are parsed and
///   ignored. Missing `normals` substitutes zero normals plus a
///   diagnostic (the OBJ/GLB policy — canonical `normals` is a parallel
///   `Vec`, never optional); missing `primvars:st` leaves
///   [`MeshData::uvs`] empty (the OBJ policy). A nested `GeomSubset` prim
///   inside a `Mesh` is skipped with the other unsupported-prim
///   diagnostic.
/// * Materials: each `def Material` containing a `Shader` whose
///   `info:id` is `"UsdPreviewSurface"` becomes one [`MaterialData`]
///   named after the material prim, in document order — whether or
///   not any mesh binds it (mirroring the GLB importer, which imports
///   its whole `materials` array). The **first** such shader in the
///   material wins when there are several. Field mapping mirrors the
///   GLB importer over [`MaterialData`]'s fields: `inputs:diffuseColor`
///   (float3) -> `base_color_factor` RGB (opaque white when absent),
///   `inputs:opacity` -> its A (default `1.0`), `inputs:metallic` ->
///   `metallic_factor` (default `0.0`), `inputs:roughness` ->
///   `roughness_factor` (default `1.0`) — the `UsdPreviewSurface`
///   defaults, which coincide with the canonical `MaterialData`
///   defaults. An inline asset `inputs:diffuseColorTexture =
///   @path@` maps to `base_color_texture`, creating (on first
///   reference, in material document order) one [`TextureData`] entry
///   mirroring the OBJ `map_Kd` construction: `name` and
///   `TextureSource::External`'s `relative_path` are the asset text
///   verbatim for *safe* paths (including any `./` segment or
///   subdirectories; `.` components are allowed, `..` components are
///   not), `width`/`height` are `None`, and `color_space` is
///   `Unknown`. Path safety mirrors the OBJ `map_Kd` policy
///   (`map_kd_path_is_safe` in `obj.rs`, the shared source of truth):
///   a path is unsafe when it has a `..` component, is absolute (a
///   leading `/` or a drive prefix such as `C:`), or contains a
///   backslash, `%`, or `://` scheme marker. An unsafe (non-empty)
///   path is rejected like an OBJ `map_Kd`: no texture entry is
///   created, `base_color_texture` stays `None`, and one diagnostic
///   per referencing material is emitted (unsafe paths never enter
///   the dedupe table, so two materials referencing the same unsafe
///   path each diagnose). Entries for safe paths are deduplicated by
///   that exact path string, so materials sharing a texture share
///   one index; unbound materials still create their texture entry,
///   like every other `MaterialData` (above). Other
///   texture inputs (`inputs:metallicRoughnessTexture`, normal and
///   emissive maps, ...) and every other shader input (the numerous
///   `inputs:*` of real USD files, `*.connect` lines — including a
///   connected `inputs:diffuseColorTexture.connect` to another
///   shader, which stays unimported in v1 — output declarations) are
///   parsed and silently ignored. External textures are recorded,
///   never loaded or validated here: this importer performs no
///   filesystem access (the `import_usda`/`import_usd` entry points
///   take no base path), so the referenced file may not exist;
///   resolving/loading `External` textures is a downstream concern.
///   A `Material` with **no** `UsdPreviewSurface` shader
///   creates no entry, is counted in the skipped-prims diagnostic,
///   and bindings to it resolve to `None` (see below). `outputs:*.connect`
///   attribute lines on the `Material` prim itself are likewise ignored.
/// * Binding: `rel material:binding = </Path>` on a `Mesh` or any
///   ancestor `Xform`/`Scope` applies to the mesh, inherited down the
///   prim tree until overridden — the nearest binding opinion wins,
///   a mesh's own binding beating its ancestors'. Resolution is
///   deferred until the whole layer is parsed, so textual order
///   within a prim body (binding before/after nested prims) and
///   forward references (binding before the material's `def`) do not
///   matter. Multiple targets (`</A>, </B>`): the first wins.
///   Purpose variants (`material:binding:preview`, etc.) are accepted:
///   a plain `material:binding` on the same prim is preferred when
///   present, otherwise the first suffixed binding found wins.
///   Targets resolve by exact prim path first, then by material prim
///   name (the target's last path component). An unresolved or
///   non-`UsdPreviewSurface` target leaves `material: None` plus one
///   diagnostic per distinct target path naming that path. A
///   malformed target (not a `<path>`, or an empty `<>`) is a hard
///   error, like other malformed known constructs. `Material` prims
///   create no scene node (like GLB materials, they are not nodes).
/// * Skipped prims: `Camera`, lights, non-`UsdPreviewSurface`
///   `Material` prims (above), top-level `Shader` prims, and every
///   other prim type are skipped as whole subtrees, counted into one
///   aggregate diagnostic naming the types. A mesh with no surviving
///   binding gets `material: None` — the same fallback the GLB/OBJ
///   importers use for a mesh with no material association.
/// * Ignorable attributes: `visibility` and `purpose` (any value) on
///   `Xform`/`Scope`/`Mesh` prims are parsed and ignored.
///
/// # Explicit non-goals (v1)
///
/// Binary USD (`.usd`/`.usdc` crates — see [`import_usd`] for the honest
/// typed error), shading networks beyond a single `UsdPreviewSurface`
/// shader per material (connected/network textures, graph
/// connections, non-preview shader types), references, payloads,
/// variants, inherits/specializes, `over`/`class` prim specifiers,
/// animation, skinning, and subdivision surfaces. Unknown constructs
/// inside an `Xform`/`Scope`/`Mesh` prim (unknown attributes,
/// relationships other than `material:binding`/`material:binding:<purpose>`,
/// the construct keywords `references`/`payload`/`variantSets`/…,
/// nested prims inside a `Mesh` other than `GeomSubset`) are hard
/// [`ImportError::InvalidUsd`] errors carrying the 1-based line
/// number — they are never silently dropped. Inside a `Shader` prim
/// the policy is deliberately the opposite for `inputs:*`: unknown
/// shader inputs are parsed and ignored (real USD carries dozens),
/// while known consumed inputs (`diffuseColor`/`metallic`/
/// `roughness`/`opacity`/`diffuseColorTexture`/`info:id`) with
/// malformed values (including an empty `@@` asset path) are hard
/// errors.
/// Numbers may be int/float, negative, or exponent forms; arrays and
/// tuples may span multiple lines.
///
/// # Errors
///
/// Every failure (garbage, truncated arrays/prims/strings, out-of-range
/// face or primvar indices, `faceVertexCounts`/`faceVertexIndices`
/// length mismatch, non-finite or overflowing numbers, NUL bytes) is
/// [`ImportError::InvalidUsd`] with a `line N: ...` message. Malformed
/// input never panics.
pub fn import_usda(text: &str) -> Result<ImportOutcome, ImportError> {
    if let Some(nul) = text.find('\0') {
        let line = text[..nul].matches('\n').count() + 1;
        return Err(err(
            line,
            "text contains a NUL byte (binary input is not text USD)",
        ));
    }
    let tokens = tokenize(text)?;
    let eof_line = text.matches('\n').count() + 1;
    let mut parser = Parser::new(tokens, eof_line);
    parser.parse_layer()?;
    parser.resolve_material_bindings();
    parser.finish_diagnostics();

    let scene = CanonicalScene {
        prefabs: Vec::new(),
        name: USD_SCENE_NAME.to_owned(),
        nodes: parser.nodes,
        meshes: parser.meshes,
        materials: parser.materials,
        textures: parser.textures,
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
        diagnostics: parser.diagnostics,
    };
    Ok(ImportOutcome { scene, report })
}

/// Imports USD from raw bytes, sniffing the text header.
///
/// Only text USD is supported in v1: the bytes (after an optional UTF-8
/// BOM) must start with the `#usda` header line, in which case they are
/// decoded as UTF-8 and handed to [`import_usda`]. Anything else —
/// including the `PXR-USDC` binary crate magic — is rejected with
/// [`ImportError::InvalidUsd`] saying the binary USD is unsupported.
/// Headerless text is *leniently* accepted by [`import_usda`] (str
/// input) but not by this sniffing byte entry point, which requires the
/// `#usda` magic to tell text USD from a binary crate.
pub fn import_usd(bytes: &[u8]) -> Result<ImportOutcome, ImportError> {
    let text_bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    if text_bytes.starts_with(b"PXR-USDC") {
        return Err(ImportError::InvalidUsd(
            "unsupported binary USD (USDC crate): only text (#usda) USD is imported in v1"
                .to_owned(),
        ));
    }
    if !text_bytes.starts_with(b"#usda") {
        return Err(ImportError::InvalidUsd(
            "unsupported binary USD: expected text USD starting with '#usda' \
             (binary .usd/.usdc is not imported in v1)"
                .to_owned(),
        ));
    }
    let text = std::str::from_utf8(bytes).map_err(|error| {
        ImportError::InvalidUsd(format!("line 1: text USD is not valid UTF-8 ({error})"))
    })?;
    import_usda(text)
}

/// Builds the [`ImportError::InvalidUsd`] for a `line N: ...` message.
fn err(line: usize, message: impl Into<String>) -> ImportError {
    ImportError::InvalidUsd(format!("line {line}: {}", message.into()))
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// One lexical token of the `.usda` subset.
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    /// Identifier: type names, attribute names (`xformOp:translate`,
    /// `primvars:st:indices`), and bare keyword values.
    Ident(String),
    /// Double-quoted string, escapes resolved.
    Str(String),
    /// Number literal, kept verbatim for exact int/float parsing.
    Num(String),
    /// Asset path `@...@`, content without the `@` delimiters.
    Asset(String),
    /// Single punctuation character: `{ } [ ] ( ) = , ; < > /` etc.
    Sym(char),
}

/// A token with its 1-based source line.
#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    line: usize,
}

/// Splits `text` into tokens. `#` comments (including the `#usda`
/// header) run to end-of-line and are dropped. Unterminated strings and
/// asset paths are [`ImportError::InvalidUsd`]s at their starting line.
fn tokenize(text: &str) -> Result<Vec<Token>, ImportError> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut index = 0_usize;
    let mut line = 1_usize;
    if chars.first() == Some(&'\u{FEFF}') {
        index = 1;
    }
    while index < chars.len() {
        let c = chars[index];
        match c {
            '\n' => {
                line += 1;
                index += 1;
            }
            c if c.is_whitespace() => {
                index += 1;
            }
            '#' => {
                while index < chars.len() && chars[index] != '\n' {
                    index += 1;
                }
            }
            '"' => {
                let value = scan_quoted_string(&chars, &mut index, line)?;
                tokens.push(Token {
                    tok: Tok::Str(value),
                    line,
                });
            }
            '@' => {
                let value = scan_asset_path(&chars, &mut index, line)?;
                tokens.push(Token {
                    tok: Tok::Asset(value),
                    line,
                });
            }
            c if c.is_ascii_digit()
                || ((c == '-' || c == '+' || c == '.')
                    && chars.get(index + 1).is_some_and(char::is_ascii_digit)) =>
            {
                let text = scan_number(&chars, &mut index);
                tokens.push(Token {
                    tok: Tok::Num(text),
                    line,
                });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let text = scan_ident(&chars, &mut index);
                tokens.push(Token {
                    tok: Tok::Ident(text),
                    line,
                });
            }
            other => {
                tokens.push(Token {
                    tok: Tok::Sym(other),
                    line,
                });
                index += 1;
            }
        }
    }
    Ok(tokens)
}

/// Scans a quoted string; `chars[*index]` is the opening `"`.
/// Escapes: `\n`/`\t`/`\r` are translated, any other escaped char is
/// kept verbatim. A raw newline or EOF before the closing quote is an
/// [`ImportError::InvalidUsd`] at `start_line`.
fn scan_quoted_string(
    chars: &[char],
    index: &mut usize,
    start_line: usize,
) -> Result<String, ImportError> {
    *index += 1;
    let mut value = String::new();
    let mut closed = false;
    while *index < chars.len() {
        let ch = chars[*index];
        *index += 1;
        match ch {
            '"' => {
                closed = true;
                break;
            }
            '\\' => {
                if *index >= chars.len() {
                    break;
                }
                let escaped = chars[*index];
                *index += 1;
                value.push(match escaped {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    other => other,
                });
            }
            '\n' => return Err(err(start_line, "unterminated string literal")),
            other => value.push(other),
        }
    }
    if !closed {
        return Err(err(start_line, "unterminated string literal"));
    }
    Ok(value)
}

/// Scans an asset path `@...@`; `chars[*index]` is the opening `@`.
fn scan_asset_path(
    chars: &[char],
    index: &mut usize,
    start_line: usize,
) -> Result<String, ImportError> {
    *index += 1;
    let mut value = String::new();
    let mut closed = false;
    while *index < chars.len() {
        let ch = chars[*index];
        *index += 1;
        match ch {
            '@' => {
                closed = true;
                break;
            }
            '\n' => break,
            other => value.push(other),
        }
    }
    if !closed {
        return Err(err(start_line, "unterminated asset path '@...@'"));
    }
    Ok(value)
}

/// Scans a number literal (sign, digits, fraction, exponent) starting
/// at `chars[*index]` and returns it verbatim.
fn scan_number(chars: &[char], index: &mut usize) -> String {
    let start = *index;
    if chars[*index] == '-' || chars[*index] == '+' {
        *index += 1;
    }
    while *index < chars.len() && chars[*index].is_ascii_digit() {
        *index += 1;
    }
    if *index < chars.len() && chars[*index] == '.' {
        *index += 1;
        while *index < chars.len() && chars[*index].is_ascii_digit() {
            *index += 1;
        }
    }
    if *index < chars.len() && (chars[*index] == 'e' || chars[*index] == 'E') {
        *index += 1;
        if *index < chars.len() && (chars[*index] == '-' || chars[*index] == '+') {
            *index += 1;
        }
        while *index < chars.len() && chars[*index].is_ascii_digit() {
            *index += 1;
        }
    }
    chars[start..*index].iter().collect()
}

/// Scans an identifier (alphanumerics plus `_ . : -`) starting at
/// `chars[*index]` and returns it verbatim.
fn scan_ident(chars: &[char], index: &mut usize) -> String {
    let start = *index;
    while *index < chars.len() {
        let ch = chars[*index];
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | ':' | '-') {
            *index += 1;
        } else {
            break;
        }
    }
    chars[start..*index].iter().collect()
}

// ---------------------------------------------------------------------------
// Generic attribute values
// ---------------------------------------------------------------------------

/// A parsed attribute value (the subset of USDA value forms this
/// importer needs to *span* correctly, even when it then ignores them).
#[derive(Debug, Clone, PartialEq)]
enum Value {
    Num(String),
    Str(String),
    Ident(String),
    Asset(String),
    /// A `<...>` path, reassembled from its inner tokens.
    Path(String),
    /// `(a, b, c)` tuple.
    Tuple(Vec<Value>),
    /// `[a, b, ...]` array; elements are scalars or tuples.
    Array(Vec<Value>),
}

/// One parsed attribute: `[uniform] type name [= value] [(metadata)]`.
#[derive(Debug, Clone)]
struct Attribute {
    name: String,
    line: usize,
    value: Option<Value>,
    /// The `interpolation = "..."` entry of a `(...)` metadata block
    /// after the value, when present.
    interpolation: Option<String>,
}

impl Attribute {
    /// The attribute value, or an error when the attribute was declared
    /// without one.
    fn require_value(&self) -> Result<&Value, ImportError> {
        self.value.as_ref().ok_or_else(|| {
            err(
                self.line,
                format!("attribute '{}' requires a value", self.name),
            )
        })
    }
}

/// Parses a number token as finite `f64`, then narrows to `f32`,
/// rejecting overflow past the `f32` range instead of saturating.
#[allow(clippy::cast_possible_truncation)]
fn num_to_f32(text: &str, line: usize, what: &str) -> Result<f32, ImportError> {
    let value: f64 = text
        .parse()
        .map_err(|_| err(line, format!("{what}: invalid number '{text}'")))?;
    if !value.is_finite() {
        return Err(err(line, format!("{what}: non-finite number '{text}'")));
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(err(line, format!("{what}: number '{text}' overflows f32")));
    }
    Ok(narrowed)
}

/// Narrows a finite `f64` rotation component to `f32` (see
/// [`num_to_f32`] for the overflow policy).
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64, line: usize, what: &str) -> Result<f32, ImportError> {
    if !value.is_finite() {
        return Err(err(line, format!("{what}: non-finite value")));
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(err(line, format!("{what}: value overflows f32")));
    }
    Ok(narrowed)
}

/// Reads one `(x, y, z)` tuple / two-component tuple element.
fn tuple_items<'a>(
    value: &'a Value,
    expected: usize,
    line: usize,
    what: &str,
) -> Result<&'a [Value], ImportError> {
    match value {
        Value::Tuple(items) if items.len() == expected => Ok(items),
        Value::Tuple(items) => Err(err(
            line,
            format!(
                "{what}: expected {expected} components, got {}",
                items.len()
            ),
        )),
        _ => Err(err(line, format!("{what}: expected a parenthesized tuple"))),
    }
}

/// Reads a 3-vector value `(x, y, z)`.
fn vec3_value(value: &Value, line: usize, what: &str) -> Result<[f32; 3], ImportError> {
    let items = tuple_items(value, 3, line, what)?;
    let mut out = [0.0_f32; 3];
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        match item {
            Value::Num(text) => *slot = num_to_f32(text, line, what)?,
            _ => return Err(err(line, format!("{what}: expected numeric components"))),
        }
    }
    Ok(out)
}

/// Reads a 2-vector value `(u, v)`.
fn vec2_value(value: &Value, line: usize, what: &str) -> Result<[f32; 2], ImportError> {
    let items = tuple_items(value, 2, line, what)?;
    let mut out = [0.0_f32; 2];
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        match item {
            Value::Num(text) => *slot = num_to_f32(text, line, what)?,
            _ => return Err(err(line, format!("{what}: expected numeric components"))),
        }
    }
    Ok(out)
}

/// Reads one scalar numeric value (`float inputs:metallic = 0.5`).
fn scalar_value(value: &Value, line: usize, what: &str) -> Result<f32, ImportError> {
    match value {
        Value::Num(text) => num_to_f32(text, line, what),
        _ => Err(err(line, format!("{what}: expected a numeric value"))),
    }
}

/// Reads a `[(x, y, z), ...]` array of 3-vectors.
fn vec3_array_value(value: &Value, line: usize, what: &str) -> Result<Vec<[f32; 3]>, ImportError> {
    match value {
        Value::Array(items) => items
            .iter()
            .map(|item| vec3_value(item, line, what))
            .collect(),
        _ => Err(err(line, format!("{what}: expected an array"))),
    }
}

/// Reads a `[(u, v), ...]` array of 2-vectors.
fn vec2_array_value(value: &Value, line: usize, what: &str) -> Result<Vec<[f32; 2]>, ImportError> {
    match value {
        Value::Array(items) => items
            .iter()
            .map(|item| vec2_value(item, line, what))
            .collect(),
        _ => Err(err(line, format!("{what}: expected an array"))),
    }
}

/// Parses one integer token: exact `i64` first, then an integral `f64`
/// (`4.0`, `1e2`) — anything fractional or out of `i64` range is an
/// error, never a truncation.
#[allow(clippy::float_cmp, clippy::cast_possible_truncation)]
fn parse_int(text: &str, line: usize, what: &str) -> Result<i64, ImportError> {
    if let Ok(value) = text.parse::<i64>() {
        return Ok(value);
    }
    let value: f64 = text
        .parse()
        .map_err(|_| err(line, format!("{what}: invalid integer '{text}'")))?;
    // Exactness is the whole point of this check: a float index/count
    // is only accepted when it denotes an integer exactly.
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(err(line, format!("{what}: non-integer value '{text}'")));
    }
    i64::try_from(value as i128)
        .map_err(|_| err(line, format!("{what}: integer '{text}' out of range")))
}

/// Reads an `[n, n, ...]` integer array.
fn int_array_value(value: &Value, line: usize, what: &str) -> Result<Vec<i64>, ImportError> {
    match value {
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::Num(text) => parse_int(text, line, what),
                _ => Err(err(line, format!("{what}: expected integer elements"))),
            })
            .collect(),
        _ => Err(err(line, format!("{what}: expected an array"))),
    }
}

// ---------------------------------------------------------------------------
// Transform parts (xformOps -> canonical TRS)
// ---------------------------------------------------------------------------

/// The transform pieces collected from one prim's `xformOp:*`
/// attributes, before conversion to canonical [`NodeData`] fields.
#[derive(Default)]
struct TrsParts {
    translation: Option<[f32; 3]>,
    rotation_deg: Option<[f32; 3]>,
    rotation_line: usize,
    scale: Option<[f32; 3]>,
}

/// Canonical `(translation, rotation_xyzw, scale)` triple produced
/// from one prim's transform ops.
type TrsTuple = ([f32; 3], [f32; 4], [f32; 3]);

impl TrsParts {
    /// Converts the collected ops to canonical `T * R * S` fields:
    /// absent translate is zero, absent rotate is identity, absent
    /// scale is one.
    fn finish(&self) -> Result<TrsTuple, ImportError> {
        let translation = self.translation.unwrap_or([0.0, 0.0, 0.0]);
        let rotation = match self.rotation_deg {
            Some(deg) => euler_xyz_degrees_to_quat(deg, self.rotation_line)?,
            None => [0.0, 0.0, 0.0, 1.0],
        };
        let scale = self.scale.unwrap_or([1.0, 1.0, 1.0]);
        Ok((translation, rotation, scale))
    }

    /// Applies collected ops to a node under construction.
    fn apply_to(&self, node: &mut NodeData) -> Result<(), ImportError> {
        let (translation, rotation, scale) = self.finish()?;
        node.translation = translation;
        node.rotation_xyzw = rotation;
        node.scale = scale;
        Ok(())
    }
}

/// Quaternion `(x, y, z, w)` for `Rz * Ry * Rx` from Euler angles in
/// degrees (USD `rotateXYZ` semantics), renormalized.
fn euler_xyz_degrees_to_quat(deg: [f32; 3], line: usize) -> Result<[f32; 4], ImportError> {
    fn axis_quat(axis: usize, degrees: f32, line: usize) -> Result<[f64; 4], ImportError> {
        let half = f64::from(degrees) * std::f64::consts::PI / 360.0;
        if !half.is_finite() {
            return Err(err(line, "xformOp:rotateXYZ angle overflows"));
        }
        let (sin, cos) = half.sin_cos();
        Ok(match axis {
            0 => [sin, 0.0, 0.0, cos],
            1 => [0.0, sin, 0.0, cos],
            _ => [0.0, 0.0, sin, cos],
        })
    }
    fn multiply(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        // Hamilton product a ⊗ b (apply b first, then a), xyzw order.
        [
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
        ]
    }
    let qx = axis_quat(0, deg[0], line)?;
    let qy = axis_quat(1, deg[1], line)?;
    let qz = axis_quat(2, deg[2], line)?;
    let combined = multiply(multiply(qz, qy), qx);
    let len = (combined[0] * combined[0]
        + combined[1] * combined[1]
        + combined[2] * combined[2]
        + combined[3] * combined[3])
        .sqrt();
    if !len.is_finite() || len == 0.0 {
        return Err(err(
            line,
            "xformOp:rotateXYZ produced a degenerate rotation",
        ));
    }
    let mut out = [0.0_f32; 4];
    for (slot, component) in out.iter_mut().zip(combined.iter()) {
        *slot = f64_to_f32(component / len, line, "xformOp:rotateXYZ")?;
    }
    Ok(out)
}

/// Routes one attribute into the transform parts: the three supported
/// `xformOp:*` ops are converted, `xformOpOrder`/`visibility`/`purpose`
/// are ignored, any other `xformOp:*` is a hard error, and anything else
/// is an unknown-attribute error for this prim kind.
fn note_xform_attr(parts: &mut TrsParts, attr: &Attribute) -> Result<(), ImportError> {
    match attr.name.as_str() {
        "xformOp:translate" => {
            if parts.translation.is_some() {
                return Err(err(attr.line, "duplicate xformOp:translate"));
            }
            parts.translation = Some(vec3_value(
                attr.require_value()?,
                attr.line,
                "xformOp:translate",
            )?);
        }
        "xformOp:rotateXYZ" => {
            if parts.rotation_deg.is_some() {
                return Err(err(attr.line, "duplicate xformOp:rotateXYZ"));
            }
            parts.rotation_deg = Some(vec3_value(
                attr.require_value()?,
                attr.line,
                "xformOp:rotateXYZ",
            )?);
            parts.rotation_line = attr.line;
        }
        "xformOp:scale" => {
            if parts.scale.is_some() {
                return Err(err(attr.line, "duplicate xformOp:scale"));
            }
            parts.scale = Some(vec3_value(
                attr.require_value()?,
                attr.line,
                "xformOp:scale",
            )?);
        }
        "xformOpOrder" | "visibility" | "purpose" => {}
        other if other.starts_with("xformOp:") => {
            return Err(err(
                attr.line,
                format!(
                    "unsupported xformOp '{other}' (only xformOp:translate, \
                     xformOp:rotateXYZ, and xformOp:scale are imported)"
                ),
            ));
        }
        other => {
            return Err(err(
                attr.line,
                format!("unknown attribute '{other}' on Xform/Scope prim"),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Mesh prims
// ---------------------------------------------------------------------------

/// The mesh attributes collected from one `Mesh` prim, before
/// validation/conversion to [`MeshData`].
#[derive(Default)]
struct MeshParts {
    points: Option<Vec<[f32; 3]>>,
    points_line: usize,
    counts: Option<Vec<i64>>,
    counts_line: usize,
    indices: Option<Vec<i64>>,
    indices_line: usize,
    normals: Option<Vec<[f32; 3]>>,
    normals_line: usize,
    normals_interp: Option<String>,
    st: Option<Vec<[f32; 2]>>,
    st_line: usize,
    st_interp: Option<String>,
    st_indices: Option<Vec<i64>>,
    st_indices_line: usize,
    standalone_interp: Option<String>,
}

/// Routes one attribute of a `Mesh` prim: transform ops delegate to
/// [`note_xform_attr`]; the mesh arrays are converted; `extent`,
/// `subdivisionScheme`, and `doubleSided` are parsed and ignored;
/// anything else is a hard error.
fn note_mesh_attr(
    parts: &mut MeshParts,
    trs: &mut TrsParts,
    attr: &Attribute,
) -> Result<(), ImportError> {
    if attr.name.starts_with("xformOp:")
        || matches!(
            attr.name.as_str(),
            "xformOpOrder" | "visibility" | "purpose"
        )
    {
        return note_xform_attr(trs, attr);
    }
    match attr.name.as_str() {
        "points" => {
            if parts.points.is_some() {
                return Err(err(attr.line, "duplicate 'points' attribute"));
            }
            parts.points = Some(vec3_array_value(
                attr.require_value()?,
                attr.line,
                "points",
            )?);
            parts.points_line = attr.line;
        }
        "faceVertexCounts" => {
            if parts.counts.is_some() {
                return Err(err(attr.line, "duplicate 'faceVertexCounts' attribute"));
            }
            parts.counts = Some(int_array_value(
                attr.require_value()?,
                attr.line,
                "faceVertexCounts",
            )?);
            parts.counts_line = attr.line;
        }
        "faceVertexIndices" => {
            if parts.indices.is_some() {
                return Err(err(attr.line, "duplicate 'faceVertexIndices' attribute"));
            }
            parts.indices = Some(int_array_value(
                attr.require_value()?,
                attr.line,
                "faceVertexIndices",
            )?);
            parts.indices_line = attr.line;
        }
        "normals" => {
            if parts.normals.is_some() {
                return Err(err(attr.line, "duplicate 'normals' attribute"));
            }
            parts.normals = Some(vec3_array_value(
                attr.require_value()?,
                attr.line,
                "normals",
            )?);
            parts.normals_line = attr.line;
            parts.normals_interp.clone_from(&attr.interpolation);
        }
        "primvars:st" => {
            if parts.st.is_some() {
                return Err(err(attr.line, "duplicate 'primvars:st' attribute"));
            }
            parts.st = Some(vec2_array_value(
                attr.require_value()?,
                attr.line,
                "primvars:st",
            )?);
            parts.st_line = attr.line;
            parts.st_interp.clone_from(&attr.interpolation);
        }
        "primvars:st:indices" => {
            if parts.st_indices.is_some() {
                return Err(err(attr.line, "duplicate 'primvars:st:indices' attribute"));
            }
            parts.st_indices = Some(int_array_value(
                attr.require_value()?,
                attr.line,
                "primvars:st:indices",
            )?);
            parts.st_indices_line = attr.line;
        }
        "interpolation" => {
            if parts.standalone_interp.is_some() {
                return Err(err(attr.line, "duplicate 'interpolation' attribute"));
            }
            parts.standalone_interp = Some(match attr.require_value()? {
                Value::Str(text) | Value::Ident(text) => text.clone(),
                _ => {
                    return Err(err(
                        attr.line,
                        "interpolation: expected a string token like \"vertex\"",
                    ));
                }
            });
        }
        "extent" | "subdivisionScheme" | "doubleSided" => {}
        other => {
            return Err(err(
                attr.line,
                format!("unknown attribute '{other}' on Mesh prim"),
            ));
        }
    }
    Ok(())
}

/// Validates collected mesh attributes and builds the canonical mesh:
/// required arrays, per-face counts `>= 3`, counts summing to the
/// flat index count, every index in range, parallel normals/UVs
/// (vertex interpolation only), then fan triangulation. Bounds come
/// from [`compute_bounds`], as in the OBJ/FBX importers.
fn build_mesh(
    name: &str,
    def_line: usize,
    parts: MeshParts,
    diagnostics: &mut Vec<String>,
) -> Result<MeshData, ImportError> {
    let points = parts.points.ok_or_else(|| {
        err(
            def_line,
            format!("Mesh prim '{name}' is missing required 'points'"),
        )
    })?;
    let counts = parts.counts.ok_or_else(|| {
        err(
            def_line,
            format!("Mesh prim '{name}' is missing required 'faceVertexCounts'"),
        )
    })?;
    let flat_indices = parts.indices.ok_or_else(|| {
        err(
            def_line,
            format!("Mesh prim '{name}' is missing required 'faceVertexIndices'"),
        )
    })?;
    let point_count = points.len();
    validate_faces(
        name,
        &counts,
        &flat_indices,
        point_count,
        parts.counts_line,
        parts.indices_line,
    )?;
    let triangles = fan_triangulate(
        name,
        &counts,
        &flat_indices,
        parts.counts_line,
        parts.indices_line,
    )?;
    // UVs are built from the still-borrowable `st` fields before
    // `normals` is moved out of `parts`.
    let uvs = build_uvs(
        name,
        parts.st.as_ref(),
        parts.st_interp.as_deref(),
        parts.st_line,
        parts.st_indices.as_ref(),
        parts.st_indices_line,
        point_count,
    )?;
    let normals_interp = parts
        .normals_interp
        .clone()
        .or_else(|| parts.standalone_interp.clone());
    let normals = build_normals(
        name,
        parts.normals,
        normals_interp.as_deref(),
        parts.normals_line,
        point_count,
        diagnostics,
    )?;
    let (bounds_min, bounds_max) = compute_bounds(&points);
    Ok(MeshData {
        name: name.to_owned(),
        positions: points,
        normals,
        indices: triangles,
        bounds_min,
        bounds_max,
        uvs,
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    })
}

/// Cross-validates `faceVertexCounts` against `faceVertexIndices`:
/// every count is at least 3, the counts sum (checked) to the flat
/// index count, and every flat index addresses a point.
fn validate_faces(
    name: &str,
    counts: &[i64],
    flat_indices: &[i64],
    point_count: usize,
    counts_line: usize,
    indices_line: usize,
) -> Result<(), ImportError> {
    for &count in counts {
        if count < 3 {
            return Err(err(
                counts_line,
                format!("Mesh '{name}': faceVertexCounts entry {count} is less than 3"),
            ));
        }
    }
    let total = counts.iter().try_fold(0_i64, |acc, &count| {
        acc.checked_add(count).ok_or_else(|| {
            err(
                counts_line,
                format!("Mesh '{name}': faceVertexCounts sum overflows"),
            )
        })
    })?;
    let total = usize::try_from(total).map_err(|_| {
        err(
            counts_line,
            format!("Mesh '{name}': faceVertexCounts sum is out of range"),
        )
    })?;
    if total != flat_indices.len() {
        return Err(err(
            counts_line,
            format!(
                "Mesh '{name}': faceVertexCounts sum to {total} but \
                 faceVertexIndices has {} entries",
                flat_indices.len()
            ),
        ));
    }
    for &raw in flat_indices {
        match usize::try_from(raw) {
            Ok(vertex) if vertex < point_count => {}
            _ => {
                return Err(err(
                    indices_line,
                    format!(
                        "Mesh '{name}': faceVertexIndices value {raw} out of range \
                         for {point_count} points"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Fan-triangulates validated faces: each polygon `(0, i, i+1)` for
/// `i` in `1..n-1`, addressing `flat_indices` directly. Counts and the
/// flat array have already been cross-validated by [`build_mesh`];
/// every remaining failure here is still a typed error, never a panic.
fn fan_triangulate(
    name: &str,
    counts: &[i64],
    flat_indices: &[i64],
    counts_line: usize,
    indices_line: usize,
) -> Result<Vec<u32>, ImportError> {
    let mut triangles: Vec<u32> = Vec::new();
    let mut cursor = 0_usize;
    for &count in counts {
        let face_len = usize::try_from(count).map_err(|_| {
            err(
                counts_line,
                format!("Mesh '{name}': faceVertexCounts entry {count} is out of range"),
            )
        })?;
        let end = cursor.checked_add(face_len).ok_or_else(|| {
            err(
                counts_line,
                format!("Mesh '{name}': faceVertexCounts sum overflows"),
            )
        })?;
        let face = flat_indices.get(cursor..end).ok_or_else(|| {
            err(
                indices_line,
                format!("Mesh '{name}': faceVertexIndices is truncated"),
            )
        })?;
        let first = face
            .first()
            .copied()
            .ok_or_else(|| err(indices_line, format!("Mesh '{name}': face has no vertices")))?;
        for i in 1..face_len.saturating_sub(1) {
            for raw in [
                first,
                *face.get(i).ok_or_else(|| {
                    err(indices_line, format!("Mesh '{name}': face is truncated"))
                })?,
                *face.get(i + 1).ok_or_else(|| {
                    err(indices_line, format!("Mesh '{name}': face is truncated"))
                })?,
            ] {
                triangles.push(u32::try_from(raw).map_err(|_| {
                    err(
                        indices_line,
                        format!("Mesh '{name}': vertex index {raw} overflows u32"),
                    )
                })?);
            }
        }
        cursor = end;
    }
    Ok(triangles)
}

/// Returns the validated `normals` array, or substitutes zero normals
/// (with a diagnostic — the OBJ/GLB policy) when the mesh carries
/// none. A present array must use vertex interpolation and be
/// parallel to `points`.
fn build_normals(
    name: &str,
    normals: Option<Vec<[f32; 3]>>,
    interp: Option<&str>,
    normals_line: usize,
    point_count: usize,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<[f32; 3]>, ImportError> {
    if let Some(list) = normals {
        check_vertex_interp(interp, normals_line, name, "normals")?;
        if list.len() != point_count {
            return Err(err(
                normals_line,
                format!(
                    "Mesh '{name}': normals has {} entries but points has {point_count}",
                    list.len()
                ),
            ));
        }
        Ok(list)
    } else {
        diagnostics.push(format!(
            "mesh '{name}': missing normals; zero normals substituted"
        ));
        Ok(vec![[0.0, 0.0, 0.0]; point_count])
    }
}

/// Rejects a non-`vertex` interpolation for a per-vertex array.
fn check_vertex_interp(
    interp: Option<&str>,
    line: usize,
    mesh_name: &str,
    what: &str,
) -> Result<(), ImportError> {
    match interp {
        Some(kind) if kind != "vertex" => Err(err(
            line,
            format!(
                "Mesh '{mesh_name}': {what} interpolation '{kind}' is not supported \
                 (only \"vertex\")"
            ),
        )),
        _ => Ok(()),
    }
}

/// Builds the parallel UV array from `primvars:st` (direct or indexed
/// via `primvars:st:indices`); empty when no `st` primvar is present.
/// Fields are passed individually because `parts` has already been
/// partially moved (points/counts/indices) by the caller.
#[allow(clippy::too_many_arguments)]
fn build_uvs(
    name: &str,
    st: Option<&Vec<[f32; 2]>>,
    st_interp: Option<&str>,
    st_line: usize,
    st_indices: Option<&Vec<i64>>,
    st_indices_line: usize,
    point_count: usize,
) -> Result<Vec<[f32; 2]>, ImportError> {
    match (st, st_indices) {
        (None, None) => Ok(Vec::new()),
        (None, Some(_)) => Err(err(
            st_indices_line,
            format!("Mesh '{name}': primvars:st:indices without primvars:st"),
        )),
        (Some(st), None) => {
            check_vertex_interp(st_interp, st_line, name, "primvars:st")?;
            if st.len() != point_count {
                return Err(err(
                    st_line,
                    format!(
                        "Mesh '{name}': primvars:st has {} entries but points has {point_count}",
                        st.len()
                    ),
                ));
            }
            Ok(st.clone())
        }
        (Some(st), Some(st_indices)) => {
            check_vertex_interp(st_interp, st_line, name, "primvars:st")?;
            if st_indices.len() != point_count {
                return Err(err(
                    st_indices_line,
                    format!(
                        "Mesh '{name}': primvars:st:indices has {} entries but \
                         points has {point_count}",
                        st_indices.len()
                    ),
                ));
            }
            let mut uvs = Vec::with_capacity(st_indices.len());
            for &raw in st_indices {
                let uv = usize::try_from(raw)
                    .ok()
                    .and_then(|index| st.get(index).copied())
                    .ok_or_else(|| {
                        err(
                            st_indices_line,
                            format!(
                                "Mesh '{name}': primvars:st:indices value {raw} is out of \
                                 range for {} primvars:st entries",
                                st.len()
                            ),
                        )
                    })?;
                uvs.push(uv);
            }
            Ok(uvs)
        }
    }
}

// ---------------------------------------------------------------------------
// Material prims (`UsdPreviewSurface`) and `material:binding`
// ---------------------------------------------------------------------------

/// One parsed `def Material`, in document order: where it lives, what
/// it is named, and its [`MaterialData`] index when it contained a
/// `UsdPreviewSurface` shader (`None` otherwise).
struct MaterialRecord {
    path: String,
    name: String,
    index: Option<usize>,
}

/// The `UsdPreviewSurface` inputs collected from one `Shader` prim.
/// Unknown inputs are not stored at all (see the v1 policy on
/// [`import_usda`]).
#[derive(Default)]
struct ShaderParts {
    info_id: Option<String>,
    diffuse: Option<[f32; 3]>,
    diffuse_texture: Option<String>,
    metallic: Option<f32>,
    roughness: Option<f32>,
    opacity: Option<f32>,
}

/// One parsed `rel name = value[, value...]` statement.
struct ParsedRel {
    name: String,
    line: usize,
    values: Vec<Value>,
}

/// The binding opinions collected from one prim body: a plain
/// `material:binding` target and the first purpose-suffixed
/// (`material:binding:<purpose>`) target, when present.
#[derive(Default)]
struct BindingParts {
    plain: Option<String>,
    purpose: Option<String>,
}

impl BindingParts {
    /// The opinion that applies for this prim: plain wins over any
    /// purpose-suffixed variant, regardless of textual order.
    fn effective(&self) -> Option<String> {
        self.plain.clone().or_else(|| self.purpose.clone())
    }
}

/// Routes one parsed relationship into a prim's binding opinions.
/// `material:binding` targets must be non-empty `<path>` values
/// (the first of a multi-target list wins); any other relationship
/// is a hard error, as before.
fn note_binding_rel(parts: &mut BindingParts, rel: &ParsedRel) -> Result<(), ImportError> {
    let is_plain = rel.name == "material:binding";
    let is_purpose = rel.name.starts_with("material:binding:");
    if !is_plain && !is_purpose {
        return Err(err(
            rel.line,
            format!(
                "unsupported relationship '{}' (only material:binding is imported)",
                rel.name
            ),
        ));
    }
    let mut first: Option<String> = None;
    for value in &rel.values {
        match value {
            Value::Path(path) if !path.is_empty() => {
                if first.is_none() {
                    first = Some(path.clone());
                }
            }
            Value::Path(_) => {
                return Err(err(
                    rel.line,
                    format!("{}: empty '<>' binding target", rel.name),
                ));
            }
            _ => {
                return Err(err(
                    rel.line,
                    format!("{}: expected a '<path>' binding target", rel.name),
                ));
            }
        }
    }
    let target = first.ok_or_else(|| {
        err(
            rel.line,
            format!("{}: expected a '<path>' binding target", rel.name),
        )
    })?;
    if is_plain {
        if parts.plain.is_some() {
            return Err(err(rel.line, "duplicate 'material:binding' relationship"));
        }
        parts.plain = Some(target);
    } else if parts.purpose.is_none() {
        parts.purpose = Some(target);
    }
    Ok(())
}

/// Routes one inline `inputs:diffuseColorTexture` attribute: the
/// value must be a non-empty `@...@` asset (a connected
/// `inputs:diffuseColorTexture.connect` is a different attribute
/// name and stays ignored in the caller).
fn note_diffuse_texture_input(
    shader: &mut ShaderParts,
    attr: &Attribute,
) -> Result<(), ImportError> {
    if shader.diffuse_texture.is_some() {
        return Err(err(
            attr.line,
            "duplicate 'inputs:diffuseColorTexture' attribute",
        ));
    }
    shader.diffuse_texture = Some(match attr.require_value()? {
        Value::Asset(path) if !path.is_empty() => path.clone(),
        Value::Asset(_) => {
            return Err(err(
                attr.line,
                "inputs:diffuseColorTexture: empty asset path '@@'",
            ));
        }
        _ => {
            return Err(err(
                attr.line,
                "inputs:diffuseColorTexture: expected an asset path '@...@'",
            ));
        }
    });
    Ok(())
}

/// Returns the index of the external texture for `path`, appending a
/// new [`TextureData`] on first reference. Mirrors the OBJ `map_Kd`
/// construction (verbatim path as both `name` and
/// `relative_path`, unknown color space, no dimensions); USD
/// textures are additionally deduplicated by exact path string.
/// Callers must apply the shared path-safety predicate
/// (`map_kd_path_is_safe`) first: unsafe paths are rejected with a
/// diagnostic and never reach this dedupe/insert, so they cannot
/// smuggle traversal/absolute/URL paths into `relative_path`.
fn texture_index_for(textures: &mut Vec<TextureData>, path: &str) -> usize {
    for (index, texture) in textures.iter().enumerate() {
        if let TextureSource::External { relative_path } = &texture.source
            && relative_path == path
        {
            return index;
        }
    }
    let index = textures.len();
    textures.push(TextureData {
        name: path.to_owned(),
        source: TextureSource::External {
            relative_path: path.to_owned(),
        },
        width: None,
        height: None,
        color_space: ColorSpace::Unknown,
    });
    index
}

// ---------------------------------------------------------------------------
// Recursive-descent parser
// ---------------------------------------------------------------------------

/// Human-readable token description for error messages.
fn describe(tok: &Tok) -> String {
    match tok {
        Tok::Ident(text) => format!("identifier '{text}'"),
        Tok::Str(text) => format!("string \"{text}\""),
        Tok::Num(text) => format!("number '{text}'"),
        Tok::Asset(text) => format!("asset path '@{text}@'"),
        Tok::Sym(c) => format!("'{c}'"),
    }
}

/// USD constructs that are out of scope for v1 wherever they appear as
/// a body item: a hard error, never a silent skip.
const UNSUPPORTED_CONSTRUCTS: [&str; 9] = [
    "references",
    "payload",
    "variantSets",
    "inherits",
    "specializes",
    "prepend",
    "append",
    "add",
    "delete",
];

/// Recursive-descent parser state over the token stream, accumulating
/// canonical nodes/meshes in source order.
struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    eof_line: usize,
    nodes: Vec<NodeData>,
    meshes: Vec<MeshData>,
    /// Imported `UsdPreviewSurface` materials, in document order.
    materials: Vec<MaterialData>,
    /// External diffuse textures referenced by those materials, in
    /// first-reference (material document) order, deduplicated by
    /// path string.
    textures: Vec<TextureData>,
    /// Every `def Material` seen (preview or not), in document order.
    material_records: Vec<MaterialRecord>,
    /// Effective `material:binding` opinion per node index, parallel
    /// to `nodes`; resolved against ancestors after the parse.
    node_bindings: Vec<Option<String>>,
    diagnostics: Vec<String>,
    /// Skipped prim types with counts, in first-seen order.
    skipped: Vec<(String, usize)>,
    saw_prim: bool,
}

impl Parser {
    fn new(tokens: Vec<Token>, eof_line: usize) -> Self {
        Self {
            tokens,
            pos: 0,
            eof_line,
            nodes: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
            material_records: Vec::new(),
            node_bindings: Vec::new(),
            diagnostics: Vec::new(),
            skipped: Vec::new(),
            saw_prim: false,
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos).map(|token| &token.tok)
    }

    fn peek_line(&self) -> usize {
        self.tokens
            .get(self.pos)
            .map_or(self.eof_line, |token| token.line)
    }

    fn bump(&mut self) -> Option<Token> {
        let token = self.tokens.get(self.pos).cloned();
        if token.is_some() {
            self.pos += 1;
        }
        token
    }

    fn at_sym(&self, c: char) -> bool {
        matches!(self.peek(), Some(Tok::Sym(found)) if *found == c)
    }

    fn at_ident(&self, text: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(found)) if found == text)
    }

    fn at_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn expect_sym(&mut self, c: char, what: &str) -> Result<Token, ImportError> {
        match self.bump() {
            Some(token) if token.tok == Tok::Sym(c) => Ok(token),
            Some(token) => Err(err(
                token.line,
                format!("expected {what}, found {}", describe(&token.tok)),
            )),
            None => Err(err(
                self.eof_line,
                format!("expected {what}, found end of file"),
            )),
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, usize), ImportError> {
        match self.bump() {
            Some(Token {
                tok: Tok::Ident(text),
                line,
            }) => Ok((text, line)),
            Some(token) => Err(err(
                token.line,
                format!("expected {what}, found {}", describe(&token.tok)),
            )),
            None => Err(err(
                self.eof_line,
                format!("expected {what}, found end of file"),
            )),
        }
    }

    fn expect_string(&mut self, what: &str) -> Result<(String, usize), ImportError> {
        match self.bump() {
            Some(Token {
                tok: Tok::Str(text),
                line,
            }) => Ok((text, line)),
            Some(token) => Err(err(
                token.line,
                format!("expected {what}, found {}", describe(&token.tok)),
            )),
            None => Err(err(
                self.eof_line,
                format!("expected {what}, found end of file"),
            )),
        }
    }

    /// Parses the layer: an optional `(...)` metadata block, then prim
    /// definitions to end of file.
    fn parse_layer(&mut self) -> Result<(), ImportError> {
        if self.at_sym('(') {
            self.skip_paren_metadata()?;
        }
        while !self.at_eof() {
            if self.at_ident("def") {
                self.parse_prim(None, "")?;
            } else {
                let found = self
                    .peek()
                    .map_or_else(|| "end of file".to_owned(), describe);
                return Err(err(
                    self.peek_line(),
                    format!("expected a 'def' prim definition, found {found}"),
                ));
            }
        }
        if !self.saw_prim {
            return Err(err(1, "empty USD text: expected a prim definition"));
        }
        Ok(())
    }

    /// Parses one prim (`def Type "Name" [(metadata)] { body }`) and,
    /// for `Xform`/`Scope`/`Mesh`, registers its node under `parent`
    /// (when given). `parent_path` is the enclosing prim's USD path
    /// (empty at the root) so `Material` prims record their full path
    /// for binding resolution. `Material` prims create no node; other
    /// prim types are skipped as whole subtrees. Returns the new node
    /// index, or `None` for a material/skipped prim.
    fn parse_prim(
        &mut self,
        parent: Option<usize>,
        parent_path: &str,
    ) -> Result<Option<usize>, ImportError> {
        let (keyword, def_line) = self.expect_ident("prim specifier 'def'")?;
        if keyword != "def" {
            return Err(err(def_line, format!("expected 'def', found '{keyword}'")));
        }
        let (ty, _ty_line) = self.expect_ident("prim type after 'def'")?;
        let (name, _name_line) = self.expect_string("prim name after its type")?;
        if self.at_sym('(') {
            self.skip_paren_metadata()?;
        }
        self.expect_sym('{', &format!("'{{' opening prim '{name}' body"))?;
        self.saw_prim = true;
        let prim_path = if parent_path.is_empty() {
            format!("/{name}")
        } else {
            format!("{parent_path}/{name}")
        };
        match ty.as_str() {
            "Xform" | "Scope" => Ok(Some(self.parse_group_prim(&name, &prim_path, parent)?)),
            "Mesh" => Ok(Some(
                self.parse_mesh_prim(&name, def_line, &prim_path, parent)?,
            )),
            "Material" => {
                self.parse_material_prim(&name, &prim_path)?;
                Ok(None)
            }
            _ => {
                self.skip_brace_body()?;
                self.note_skipped(&ty);
                Ok(None)
            }
        }
    }

    /// Parses an `Xform`/`Scope` body (attributes plus nested prims)
    /// up to and including the closing `}`; the opening `{` is already
    /// consumed. Returns the new node's index.
    fn parse_group_prim(
        &mut self,
        name: &str,
        prim_path: &str,
        parent: Option<usize>,
    ) -> Result<usize, ImportError> {
        let node_index = self.nodes.len();
        self.nodes.push(NodeData {
            name: name.to_owned(),
            ..NodeData::default()
        });
        self.node_bindings.push(None);
        if let Some(parent_index) = parent {
            self.nodes[parent_index].children.push(node_index);
        }
        let mut parts = TrsParts::default();
        let mut binding = BindingParts::default();
        loop {
            if self.at_sym('}') {
                self.bump();
                break;
            }
            if self.at_eof() {
                return Err(err(
                    self.eof_line,
                    format!("truncated USD: prim '{name}' body is not closed"),
                ));
            }
            if self.at_ident("def") {
                self.parse_prim(Some(node_index), prim_path)?;
                continue;
            }
            if self.at_ident("rel") {
                let rel = self.parse_relationship()?;
                note_binding_rel(&mut binding, &rel)?;
                continue;
            }
            self.reject_unsupported_construct()?;
            let attr = self.parse_attribute()?;
            note_xform_attr(&mut parts, &attr)?;
        }
        self.node_bindings[node_index] = binding.effective();
        parts.apply_to(&mut self.nodes[node_index])?;
        Ok(node_index)
    }

    /// Parses a `Mesh` body up to and including the closing `}`; the
    /// opening `{` is already consumed. Returns the new node's index.
    fn parse_mesh_prim(
        &mut self,
        name: &str,
        def_line: usize,
        prim_path: &str,
        parent: Option<usize>,
    ) -> Result<usize, ImportError> {
        let node_index = self.nodes.len();
        self.nodes.push(NodeData {
            name: name.to_owned(),
            ..NodeData::default()
        });
        self.node_bindings.push(None);
        if let Some(parent_index) = parent {
            self.nodes[parent_index].children.push(node_index);
        }
        let mut parts = MeshParts::default();
        let mut trs = TrsParts::default();
        let mut binding = BindingParts::default();
        loop {
            if self.at_sym('}') {
                self.bump();
                break;
            }
            if self.at_eof() {
                return Err(err(
                    self.eof_line,
                    format!("truncated USD: Mesh prim '{name}' body is not closed"),
                ));
            }
            if self.at_ident("def") {
                // Only GeomSubset may nest inside a Mesh (skipped whole).
                let nested_ty = self
                    .tokens
                    .get(self.pos + 1)
                    .and_then(|token| match &token.tok {
                        Tok::Ident(text) => Some(text.clone()),
                        _ => None,
                    });
                if nested_ty.as_deref() == Some("GeomSubset") {
                    self.parse_prim(Some(node_index), prim_path)?;
                    continue;
                }
                return Err(err(
                    self.peek_line(),
                    "nested prims inside a Mesh prim are not supported \
                     (except GeomSubset, which is skipped)",
                ));
            }
            if self.at_ident("rel") {
                let rel = self.parse_relationship()?;
                note_binding_rel(&mut binding, &rel)?;
                continue;
            }
            self.reject_unsupported_construct()?;
            let attr = self.parse_attribute()?;
            note_mesh_attr(&mut parts, &mut trs, &attr)?;
        }
        self.node_bindings[node_index] = binding.effective();
        let mesh = build_mesh(name, def_line, parts, &mut self.diagnostics)?;
        let mesh_index = self.meshes.len();
        self.meshes.push(mesh);
        self.nodes[node_index].mesh = Some(mesh_index);
        trs.apply_to(&mut self.nodes[node_index])?;
        Ok(node_index)
    }

    /// Parses a `Material` body up to and including the closing `}`;
    /// the opening `{` is already consumed. Creates one
    /// [`MaterialData`] (in document order, bound or not) when the
    /// material contains a `UsdPreviewSurface` shader; otherwise
    /// records the material as skipped/non-preview. Creates no node.
    fn parse_material_prim(&mut self, name: &str, prim_path: &str) -> Result<(), ImportError> {
        let mut preview: Option<ShaderParts> = None;
        loop {
            if self.at_sym('}') {
                self.bump();
                break;
            }
            if self.at_eof() {
                return Err(err(
                    self.eof_line,
                    format!("truncated USD: Material prim '{name}' body is not closed"),
                ));
            }
            if self.at_ident("def") {
                let nested_ty = self
                    .tokens
                    .get(self.pos + 1)
                    .and_then(|token| match &token.tok {
                        Tok::Ident(text) => Some(text.clone()),
                        _ => None,
                    });
                if nested_ty.as_deref() == Some("Shader") {
                    let shader = self.parse_shader_prim()?;
                    let is_preview = shader.info_id.as_deref() == Some("UsdPreviewSurface");
                    if is_preview && preview.is_none() {
                        preview = Some(shader);
                    }
                } else {
                    self.skip_def_prim()?;
                }
                continue;
            }
            if self.at_ident("rel") {
                // Relationships inside a Material are shading-network
                // wiring in v1: parsed and ignored.
                self.parse_relationship()?;
                continue;
            }
            self.reject_unsupported_construct()?;
            // Material-level attributes (`outputs:surface.connect = ...`)
            // are parsed and ignored in v1.
            self.parse_attribute()?;
        }
        if let Some(shader) = preview {
            let rgb = shader.diffuse.unwrap_or([1.0, 1.0, 1.0]);
            // Path safety mirrors OBJ `map_Kd` (shared predicate): an
            // unsafe path binds nothing and is diagnosed once here,
            // per referencing material; it never enters the texture
            // dedupe table. (An empty `@@` path already hard-errored
            // in `note_diffuse_texture_input`, before this point.)
            let base_color_texture = match shader.diffuse_texture.as_deref() {
                Some(path) if map_kd_path_is_safe(path) => {
                    Some(texture_index_for(&mut self.textures, path))
                }
                Some(path) => {
                    self.diagnostics.push(format!(
                        "material '{name}': diffuseColorTexture path rejected: '{path}'"
                    ));
                    None
                }
                None => None,
            };
            let index = self.materials.len();
            self.materials.push(MaterialData {
                name: name.to_owned(),
                base_color_factor: [rgb[0], rgb[1], rgb[2], shader.opacity.unwrap_or(1.0)],
                base_color_texture,
                metallic_factor: shader.metallic.unwrap_or(0.0),
                roughness_factor: shader.roughness.unwrap_or(1.0),
            });
            self.material_records.push(MaterialRecord {
                path: prim_path.to_owned(),
                name: name.to_owned(),
                index: Some(index),
            });
        } else {
            self.note_skipped("Material");
            self.material_records.push(MaterialRecord {
                path: prim_path.to_owned(),
                name: name.to_owned(),
                index: None,
            });
        }
        Ok(())
    }

    /// Parses a `Shader` body (the current token is `def`) and returns
    /// its collected `UsdPreviewSurface` inputs. Unknown `inputs:*`
    /// and other attributes are parsed and ignored (documented v1
    /// shading policy); known consumed inputs with malformed values
    /// and duplicates are hard errors.
    fn parse_shader_prim(&mut self) -> Result<ShaderParts, ImportError> {
        let (_keyword, _def_line) = self.expect_ident("prim specifier 'def'")?;
        let (_ty, _ty_line) = self.expect_ident("prim type after 'def'")?;
        let (name, _name_line) = self.expect_string("prim name after its type")?;
        if self.at_sym('(') {
            self.skip_paren_metadata()?;
        }
        self.expect_sym('{', &format!("'{{' opening prim '{name}' body"))?;
        let mut shader = ShaderParts::default();
        loop {
            if self.at_sym('}') {
                self.bump();
                break;
            }
            if self.at_eof() {
                return Err(err(
                    self.eof_line,
                    format!("truncated USD: Shader prim '{name}' body is not closed"),
                ));
            }
            if self.at_ident("def") {
                self.skip_def_prim()?;
                continue;
            }
            if self.at_ident("rel") {
                self.parse_relationship()?;
                continue;
            }
            self.reject_unsupported_construct()?;
            let attr = self.parse_attribute()?;
            match attr.name.as_str() {
                "info:id" => {
                    if shader.info_id.is_some() {
                        return Err(err(attr.line, "duplicate 'info:id' attribute"));
                    }
                    shader.info_id = Some(match attr.require_value()? {
                        Value::Str(text) | Value::Ident(text) => text.clone(),
                        _ => {
                            return Err(err(
                                attr.line,
                                "info:id: expected a string token like \
                                 \"UsdPreviewSurface\"",
                            ));
                        }
                    });
                }
                "inputs:diffuseColor" => {
                    if shader.diffuse.is_some() {
                        return Err(err(attr.line, "duplicate 'inputs:diffuseColor' attribute"));
                    }
                    shader.diffuse = Some(vec3_value(
                        attr.require_value()?,
                        attr.line,
                        "inputs:diffuseColor",
                    )?);
                }
                "inputs:diffuseColorTexture" => {
                    note_diffuse_texture_input(&mut shader, &attr)?;
                }
                "inputs:metallic" => {
                    if shader.metallic.is_some() {
                        return Err(err(attr.line, "duplicate 'inputs:metallic' attribute"));
                    }
                    shader.metallic = Some(scalar_value(
                        attr.require_value()?,
                        attr.line,
                        "inputs:metallic",
                    )?);
                }
                "inputs:roughness" => {
                    if shader.roughness.is_some() {
                        return Err(err(attr.line, "duplicate 'inputs:roughness' attribute"));
                    }
                    shader.roughness = Some(scalar_value(
                        attr.require_value()?,
                        attr.line,
                        "inputs:roughness",
                    )?);
                }
                "inputs:opacity" => {
                    if shader.opacity.is_some() {
                        return Err(err(attr.line, "duplicate 'inputs:opacity' attribute"));
                    }
                    shader.opacity = Some(scalar_value(
                        attr.require_value()?,
                        attr.line,
                        "inputs:opacity",
                    )?);
                }
                // Every other `inputs:*` (non-diffuse textures,
                // emissive, normal maps, ...), `*.connect` lines
                // (including a connected diffuse texture), and output
                // declarations: parsed and ignored in v1.
                _ => {}
            }
        }
        Ok(shader)
    }

    /// Parses and skips one nested `def` prim (header plus whole
    /// `{...}` body), counting its type in the skipped diagnostic.
    fn skip_def_prim(&mut self) -> Result<(), ImportError> {
        let (_keyword, _def_line) = self.expect_ident("prim specifier 'def'")?;
        let (ty, _ty_line) = self.expect_ident("prim type after 'def'")?;
        let (name, _name_line) = self.expect_string("prim name after its type")?;
        if self.at_sym('(') {
            self.skip_paren_metadata()?;
        }
        self.expect_sym('{', &format!("'{{' opening prim '{name}' body"))?;
        self.skip_brace_body()?;
        self.note_skipped(&ty);
        Ok(())
    }

    /// Resolves every mesh's effective binding (its own, else the
    /// nearest ancestor node's) against the collected `Material`
    /// records: exact prim path first, then material prim name.
    /// Unresolved/non-preview targets leave `material: None` with one
    /// diagnostic per distinct target path.
    fn resolve_material_bindings(&mut self) {
        let mut parents: Vec<Option<usize>> = vec![None; self.nodes.len()];
        for (index, node) in self.nodes.iter().enumerate() {
            for &child in &node.children {
                if let Some(slot) = parents.get_mut(child) {
                    *slot = Some(index);
                }
            }
        }
        let mut mesh_node: Vec<Option<usize>> = vec![None; self.meshes.len()];
        for (index, node) in self.nodes.iter().enumerate() {
            if let Some(mesh_index) = node.mesh
                && let Some(slot) = mesh_node.get_mut(mesh_index)
            {
                *slot = Some(index);
            }
        }
        let mut reported: Vec<String> = Vec::new();
        for mesh_index in 0..self.meshes.len() {
            let Some(mut cursor) = mesh_node.get(mesh_index).copied().flatten() else {
                continue;
            };
            let mut chosen: Option<String> = None;
            loop {
                if let Some(Some(path)) = self.node_bindings.get(cursor) {
                    chosen = Some(path.clone());
                    break;
                }
                match parents.get(cursor).copied().flatten() {
                    Some(parent) => cursor = parent,
                    None => break,
                }
            }
            let Some(path) = chosen else {
                continue;
            };
            let normalized = if path.starts_with('/') {
                path
            } else {
                format!("/{path}")
            };
            // Exact prim-path match first, then name (last component).
            let mut resolved: Option<Option<usize>> = None;
            if let Some(record) = self
                .material_records
                .iter()
                .find(|record| record.path == normalized)
            {
                resolved = Some(record.index);
            } else {
                let last = normalized.rsplit('/').next().unwrap_or(&normalized);
                if let Some(record) = self
                    .material_records
                    .iter()
                    .find(|record| record.name == last)
                {
                    resolved = Some(record.index);
                }
            }
            let mesh_name = self.meshes[mesh_index].name.clone();
            match resolved {
                Some(Some(material_index)) => {
                    self.meshes[mesh_index].material = Some(material_index);
                }
                Some(None) => {
                    if !reported.contains(&normalized) {
                        reported.push(normalized.clone());
                        self.diagnostics.push(format!(
                            "mesh '{mesh_name}': material binding '<{normalized}>' \
                             refers to a Material with no UsdPreviewSurface shader; \
                             material left unset"
                        ));
                    }
                }
                None => {
                    if !reported.contains(&normalized) {
                        reported.push(normalized.clone());
                        self.diagnostics.push(format!(
                            "mesh '{mesh_name}': material binding '<{normalized}>' \
                             does not resolve to a defined Material prim \
                             (undefined binding); material left unset"
                        ));
                    }
                }
            }
        }
    }

    /// Parses `rel name = value[, value...]` and returns it for the
    /// caller to route (binding opinions on groups/meshes, ignored
    /// wiring inside materials/shaders).
    fn parse_relationship(&mut self) -> Result<ParsedRel, ImportError> {
        self.bump();
        let (name, name_line) = self.expect_ident("relationship name after 'rel'")?;
        self.expect_sym('=', &format!("'=' after relationship '{name}'"))?;
        let mut values = vec![self.parse_value()?];
        while self.at_sym(',') {
            self.bump();
            values.push(self.parse_value()?);
        }
        Ok(ParsedRel {
            name,
            line: name_line,
            values,
        })
    }

    /// Errors when the next body item starts with an out-of-scope
    /// construct keyword (references/payloads/variants/...).
    fn reject_unsupported_construct(&self) -> Result<(), ImportError> {
        if let Some(Tok::Ident(text)) = self.peek()
            && UNSUPPORTED_CONSTRUCTS.contains(&text.as_str())
        {
            return Err(err(
                self.peek_line(),
                format!(
                    "unsupported USD construct '{text}' (references, variants, and \
                     payloads are not imported in v1)"
                ),
            ));
        }
        Ok(())
    }

    /// Parses `[uniform|varying] type name [= value] [(metadata)]`.
    /// The metadata block, when present, is skipped except for a
    /// top-level `interpolation = "..."` entry, which is returned.
    fn parse_attribute(&mut self) -> Result<Attribute, ImportError> {
        if self.at_ident("uniform") || self.at_ident("varying") {
            self.bump();
        }
        let (_ty, _ty_line) = self.expect_ident("attribute type")?;
        if self.at_sym('[') {
            self.bump();
            self.expect_sym(']', "']' after array attribute type")?;
        }
        let (name, line) = self.expect_ident("attribute name")?;
        let mut value = None;
        if self.at_sym('=') {
            self.bump();
            value = Some(self.parse_value()?);
        }
        let mut interpolation = None;
        if self.at_sym('(') {
            interpolation = self.skip_paren_metadata()?;
        }
        Ok(Attribute {
            name,
            line,
            value,
            interpolation,
        })
    }

    /// Parses one attribute value: number, string, identifier, asset
    /// path, `<path>`, tuple, or array.
    fn parse_value(&mut self) -> Result<Value, ImportError> {
        let Some(token) = self.bump() else {
            return Err(err(self.eof_line, "expected a value, found end of file"));
        };
        match token.tok {
            Tok::Sym('(') => Ok(Value::Tuple(self.parse_sequence(')', "tuple")?)),
            Tok::Sym('[') => Ok(Value::Array(self.parse_sequence(']', "array")?)),
            Tok::Sym('<') => {
                let mut path = String::new();
                loop {
                    let Some(inner) = self.bump() else {
                        return Err(err(self.eof_line, "unterminated '<...>' path"));
                    };
                    match &inner.tok {
                        Tok::Sym('>') => break,
                        Tok::Ident(text) | Tok::Num(text) | Tok::Str(text) | Tok::Asset(text) => {
                            path.push_str(text);
                        }
                        Tok::Sym(c) => path.push(*c),
                    }
                }
                Ok(Value::Path(path))
            }
            Tok::Str(text) => Ok(Value::Str(text)),
            Tok::Num(text) => Ok(Value::Num(text)),
            Tok::Ident(text) => Ok(Value::Ident(text)),
            Tok::Asset(text) => Ok(Value::Asset(text)),
            Tok::Sym(other) => Err(err(
                token.line,
                format!("expected a value, found '{other}'"),
            )),
        }
    }

    /// Parses comma-separated values up to (and consuming) `close`;
    /// the opening symbol is already consumed.
    fn parse_sequence(&mut self, close: char, what: &str) -> Result<Vec<Value>, ImportError> {
        let mut items = Vec::new();
        loop {
            if self.at_sym(close) {
                self.bump();
                return Ok(items);
            }
            if self.at_eof() {
                return Err(err(
                    self.eof_line,
                    format!("truncated USD: unterminated {what}, expected '{close}'"),
                ));
            }
            items.push(self.parse_value()?);
            if self.at_sym(',') {
                self.bump();
            }
        }
    }

    /// Skips a `(...)` metadata block (the opening `(` is current),
    /// returning a top-level `interpolation = "..."` entry when one is
    /// present.
    fn skip_paren_metadata(&mut self) -> Result<Option<String>, ImportError> {
        self.bump();
        let mut depth = 1_usize;
        let mut interpolation: Option<String> = None;
        while depth > 0 {
            let Some(token) = self.bump() else {
                return Err(err(
                    self.eof_line,
                    "truncated USD: unterminated '(' metadata block",
                ));
            };
            match &token.tok {
                Tok::Sym('(') => depth += 1,
                Tok::Sym(')') => depth -= 1,
                Tok::Ident(text)
                    if text == "interpolation"
                        && depth == 1
                        && interpolation.is_none()
                        && self.at_sym('=') =>
                {
                    self.bump();
                    if let Some(Tok::Str(value)) = self.peek().cloned() {
                        interpolation = Some(value);
                        self.bump();
                    }
                }
                _ => {}
            }
        }
        Ok(interpolation)
    }

    /// Skips a prim body (the opening `{` is already consumed) up to
    /// and including its matching `}`.
    fn skip_brace_body(&mut self) -> Result<(), ImportError> {
        let mut depth = 1_usize;
        while depth > 0 {
            let Some(token) = self.bump() else {
                return Err(err(self.eof_line, "truncated USD: unterminated prim body"));
            };
            match &token.tok {
                Tok::Sym('{') => depth += 1,
                Tok::Sym('}') => depth -= 1,
                _ => {}
            }
        }
        Ok(())
    }

    fn note_skipped(&mut self, ty: &str) {
        if let Some((_, count)) = self.skipped.iter_mut().find(|(t, _)| t.as_str() == ty) {
            *count += 1;
        } else {
            self.skipped.push((ty.to_owned(), 1));
        }
    }

    /// Appends the aggregate skipped-prim-types diagnostic after the
    /// per-mesh diagnostics (unresolved-binding diagnostics are
    /// emitted by [`Parser::resolve_material_bindings`]).
    fn finish_diagnostics(&mut self) {
        if !self.skipped.is_empty() {
            let parts: Vec<String> = self
                .skipped
                .iter()
                .map(|(ty, count)| format!("{ty}: {count}"))
                .collect();
            self.diagnostics.push(format!(
                "USD prim types skipped in v1 ({})",
                parts.join(", ")
            ));
        }
    }
}
