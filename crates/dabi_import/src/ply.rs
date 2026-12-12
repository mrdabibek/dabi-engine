//! PLY (Polygon File Format) import into canonical scene data.
//!
//! Std-only parser (no external PLY crate, no filesystem access): the
//! caller supplies the text ([`import_ply`]) or the raw bytes
//! ([`import_ply_bytes`], which sniffs the header `format` line). See
//! those functions for the supported subset and limitations.

use dabi_asset_types::{CanonicalScene, MeshData, NodeData, compute_bounds};

use crate::{ImportError, ImportOutcome, ImportReport};

/// Scene name assigned to every PLY import.
pub const PLY_SCENE_NAME: &str = "ply_import";

/// Imports an ASCII PLY 1.0 text into canonical Dabi scene data.
///
/// # Supported subset
///
/// * Header: first line `ply`, a `format ascii 1.0` line, then
///   `element <name> <count>` / `property` declarations terminated by
///   `end_header`. `comment` and `obj_info` lines are ignored. A
///   `binary_*` format line here is rejected (use [`import_ply_bytes`]
///   for binary input); an unknown format token or version is a typed
///   error.
/// * Property types: the common scalar names `char`/`int8`, `uchar`/
///   `uint8`, `short`/`int16`, `ushort`/`uint16`, `int`/`int32`,
///   `uint`/`uint32`, `float`/`float32`, `double`/`float64`. Unknown
///   type names are typed errors. The one list property allowed is the
///   face element's index list (`vertex_indices`, alias
///   `vertex_index`); a list property on the `vertex` element is a
///   typed error.
/// * `element vertex` is required, with scalar `x`/`y`/`z` (any numeric
///   type; values are narrowed to finite `f32`). Missing any of them is
///   a typed error. Optional scalar `nx`/`ny`/`nz` fill normals;
///   when absent entirely, zero normals plus a
///   `"missing vertex normals; zero normals substituted"` diagnostic
///   are produced (the OBJ/GLB policy); a partial normal triple is a
///   typed error. Optional scalar UVs come from `u`+`v` (preferred) or
///   `s`+`t`; absent means `MeshData::uvs` stays empty (the OBJ
///   policy), a half-pair is a typed error. Vertex colors
///   (`red`/`green`/`blue`, incl. `diffuse_*` spellings, and `alpha`)
///   are parsed and ignored — [`MeshData`] has no vertex-color field —
///   with one diagnostic when present. Every other vertex property is
///   parsed and ignored.
/// * `element face` (optional): its `vertex_indices` list addresses
///   vertices in file order; polygons with more than 3 vertices are
///   fan-triangulated `(0, i, i+1)` like OBJ/USD, and a face with fewer
///   than 3 vertices or an out-of-range index is a typed error. Other
///   face properties (colors, `texcoord` lists, …) are consumed and
///   ignored. With no face element, the mesh has no indices plus a
///   `"no faces found"` diagnostic (mirroring OBJ).
/// * Other elements are consumed (their counts and properties drive
///   the body walk) and ignored. Body tokens may span lines freely in
///   ASCII; running out of tokens is a truncation error.
/// * Output shape: one mesh named `mesh0` plus one root node (identity
///   transform, `mesh: Some(0)`), empty materials/textures, bounds from
///   [`compute_bounds`]. Coordinates are copied verbatim (PLY carries
///   no axis convention; the Dabi RH/Y-up convention applies as for
///   OBJ).
///
/// # Errors
///
/// Every failure (bad magic, missing/unknown `format`, unknown property
/// type, missing `x`/`y`/`z`, list on `vertex`, partial normals/UVs,
/// out-of-range face index, truncated body, non-finite numbers) is
/// [`ImportError::InvalidPly`] with a `line N:` prefix. Malformed input
/// never panics.
pub fn import_ply(text: &str) -> Result<ImportOutcome, ImportError> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    if text.contains('\0') {
        let line = text
            .find('\0')
            .map_or(1, |pos| text[..pos].matches('\n').count() + 1);
        return Err(line_err(
            line,
            "text contains a NUL byte (binary PLY is not ASCII text)",
        ));
    }
    let mut lines = text.lines();
    let header = parse_header(&mut lines)?;
    match header.format {
        PlyFormat::Ascii => {}
        PlyFormat::BinaryLittleEndian | PlyFormat::BinaryBigEndian => {
            return Err(err(
                "binary PLY passed to import_ply (ASCII entry point); use import_ply_bytes",
            ));
        }
    }
    let mut tokens: Vec<(usize, &str)> = Vec::new();
    // `lines` was consumed only up to end_header; the remaining line
    // numbers resume from there. Recompute the consumed count by
    // tracking the header's end line.
    let start_line = header.end_line + 1;
    for (offset, raw) in lines.enumerate() {
        let line_no = start_line + offset;
        for token in raw.split_whitespace() {
            tokens.push((line_no, token));
        }
    }
    let body = Body::Ascii {
        tokens: &tokens,
        cursor: 0,
    };
    let mut parser = BodyParser {
        header: &header,
        diagnostics: Vec::new(),
    };
    parser.parse(body)
}

/// Imports PLY from raw bytes, sniffing the header `format` line.
///
/// * `format ascii 1.0`: the bytes are decoded as UTF-8 and handed to
///   [`import_ply`].
/// * `format binary_little_endian 1.0`: the body after `end_header` is
///   read with little-endian scalar decoding using the same
///   element/property model as the ASCII path (every declared element
///   is walked; only `vertex`/`face` data is retained). This is cheap
///   because the property-type table is shared — only the scalar
///   reader differs.
/// * `format binary_big_endian 1.0`: rejected with
///   [`ImportError::InvalidPly`] (`unsupported PLY format`) — the
///   documented limit of this importer; convert or re-export the file
///   as little-endian/ascii.
/// * Anything whose header does not start with `ply` is rejected.
///
/// Truncated headers/bodies, unknown property types, and non-finite
/// floats are typed errors; malformed input never panics.
pub fn import_ply_bytes(bytes: &[u8]) -> Result<ImportOutcome, ImportError> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    // Find the end of the header: lines up to and including end_header.
    let mut header_end: Option<usize> = None; // byte offset just past the end_header line
    let mut offset = 0_usize;
    while offset < bytes.len() {
        let line_end = bytes[offset..]
            .iter()
            .position(|&byte| byte == b'\n')
            .map_or(bytes.len(), |rel| offset + rel);
        let line = &bytes[offset..line_end];
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let next = if line_end < bytes.len() {
            line_end + 1
        } else {
            line_end
        };
        if line == b"end_header" {
            header_end = Some(next);
            break;
        }
        offset = next;
        if line_end >= bytes.len() {
            break;
        }
    }
    let Some(body_start) = header_end else {
        return Err(err("missing 'end_header' (truncated or non-PLY input)"));
    };
    let header_text = std::str::from_utf8(&bytes[..body_start])
        .map_err(|error| err(format!("PLY header is not valid UTF-8 ({error})")))?;
    let mut header_lines = header_text.lines();
    let header = parse_header(&mut header_lines)?;
    match header.format {
        PlyFormat::Ascii => {
            let text = std::str::from_utf8(bytes)
                .map_err(|error| err(format!("ASCII PLY body is not valid UTF-8 ({error})")))?;
            import_ply(text)
        }
        PlyFormat::BinaryLittleEndian => {
            let body = Body::Binary {
                bytes: &bytes[body_start..],
                cursor: 0,
            };
            let mut parser = BodyParser {
                header: &header,
                diagnostics: Vec::new(),
            };
            parser.parse(body)
        }
        PlyFormat::BinaryBigEndian => Err(err(
            "unsupported PLY format 'binary_big_endian 1.0' (only ascii and \
             binary_little_endian are imported)",
        )),
    }
}

/// Builds the [`ImportError::InvalidPly`] for a detail message.
fn err(message: impl Into<String>) -> ImportError {
    ImportError::InvalidPly(message.into())
}

/// Builds the `line N:`-prefixed [`ImportError::InvalidPly`].
fn line_err(line: usize, message: impl Into<String>) -> ImportError {
    ImportError::InvalidPly(format!("line {line}: {}", message.into()))
}

// ---------------------------------------------------------------------------
// Header model
// ---------------------------------------------------------------------------

/// The three PLY encodings. Big-endian is parsed (so the error can name
/// it) but never imported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
}

/// One supported PLY scalar type, with its binary size in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Float32,
    Float64,
}

impl ScalarType {
    /// Maps a PLY type name (classic or fixed-width alias) to its type.
    fn from_name(name: &str) -> Option<ScalarType> {
        Some(match name {
            "char" | "int8" => ScalarType::Int8,
            "uchar" | "uint8" => ScalarType::UInt8,
            "short" | "int16" => ScalarType::Int16,
            "ushort" | "uint16" => ScalarType::UInt16,
            "int" | "int32" => ScalarType::Int32,
            "uint" | "uint32" => ScalarType::UInt32,
            "float" | "float32" => ScalarType::Float32,
            "double" | "float64" => ScalarType::Float64,
            _ => return None,
        })
    }

    /// Binary size in bytes.
    const fn size(self) -> usize {
        match self {
            ScalarType::Int8 | ScalarType::UInt8 => 1,
            ScalarType::Int16 | ScalarType::UInt16 => 2,
            ScalarType::Int32 | ScalarType::UInt32 | ScalarType::Float32 => 4,
            ScalarType::Float64 => 8,
        }
    }

    /// Whether this type is an integer type (usable as a list count).
    const fn is_integer(self) -> bool {
        !matches!(self, ScalarType::Float32 | ScalarType::Float64)
    }
}

/// One declared `property` of an element.
#[derive(Debug, Clone)]
struct Property {
    name: String,
    kind: PropertyKind,
    /// 1-based header line (for error messages).
    line: usize,
}

#[derive(Debug, Clone, Copy)]
enum PropertyKind {
    Scalar(ScalarType),
    List { count: ScalarType, item: ScalarType },
}

/// One declared `element` with its properties, in declaration order.
#[derive(Debug, Clone)]
struct ElementDecl {
    name: String,
    count: usize,
    /// 1-based header line.
    line: usize,
    properties: Vec<Property>,
}

/// The parsed PLY header.
struct Header {
    format: PlyFormat,
    elements: Vec<ElementDecl>,
    /// 1-based line number of `end_header`.
    end_line: usize,
}

/// Parses header lines from `lines`, consuming through `end_header`.
/// Shared by the ASCII and binary entry points so both enforce exactly
/// the same header rules.
#[allow(elided_lifetimes_in_paths)]
fn parse_header<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Result<Header, ImportError> {
    let mut format: Option<PlyFormat> = None;
    let mut elements: Vec<ElementDecl> = Vec::new();
    let mut saw_magic = false;
    let mut line_no = 0_usize;
    for raw in lines {
        line_no += 1;
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if !saw_magic {
            saw_magic = true;
            if line.trim() != "ply" {
                return Err(line_err(line_no, "missing 'ply' magic on the first line"));
            }
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "end_header" => {
                let format = format.ok_or_else(|| {
                    line_err(line_no, "missing 'format' line before 'end_header'")
                })?;
                return Ok(Header {
                    format,
                    elements,
                    end_line: line_no,
                });
            }
            "format" => {
                if format.is_some() {
                    return Err(line_err(line_no, "duplicate 'format' line"));
                }
                if tokens.len() != 3 {
                    return Err(line_err(
                        line_no,
                        "malformed 'format' line (expected 'format <encoding> 1.0')",
                    ));
                }
                if tokens[2] != "1.0" {
                    return Err(line_err(
                        line_no,
                        format!(
                            "unsupported PLY format version '{}' (expected 1.0)",
                            tokens[2]
                        ),
                    ));
                }
                format = Some(match tokens[1] {
                    "ascii" => PlyFormat::Ascii,
                    "binary_little_endian" => PlyFormat::BinaryLittleEndian,
                    "binary_big_endian" => PlyFormat::BinaryBigEndian,
                    other => {
                        return Err(line_err(
                            line_no,
                            format!("unsupported PLY format '{other} 1.0'"),
                        ));
                    }
                });
            }
            "comment" | "obj_info" => {}
            "element" => {
                if tokens.len() != 3 {
                    return Err(line_err(
                        line_no,
                        "malformed 'element' line (expected 'element <name> <count>')",
                    ));
                }
                let count: usize = tokens[2].parse().map_err(|_| {
                    line_err(
                        line_no,
                        format!("element '{}': invalid count '{}'", tokens[1], tokens[2]),
                    )
                })?;
                elements.push(ElementDecl {
                    name: tokens[1].to_owned(),
                    count,
                    line: line_no,
                    properties: Vec::new(),
                });
            }
            "property" => {
                let element = elements.last_mut().ok_or_else(|| {
                    line_err(line_no, "'property' line before any 'element' line")
                })?;
                let property = parse_property(&tokens, line_no)?;
                element.properties.push(property);
            }
            other => {
                return Err(line_err(
                    line_no,
                    format!("unknown PLY header line '{other}'"),
                ));
            }
        }
    }
    Err(err(
        "unexpected end of input inside PLY header (missing 'end_header')",
    ))
}

/// Parses one `property` line's tokens (scalar or list form).
fn parse_property(tokens: &[&str], line: usize) -> Result<Property, ImportError> {
    match tokens.get(1) {
        Some(&"list") => {
            if tokens.len() != 5 {
                return Err(line_err(
                    line,
                    "malformed list 'property' line (expected 'property list <count-type> <item-type> <name>')",
                ));
            }
            let count = ScalarType::from_name(tokens[2]).ok_or_else(|| {
                line_err(line, format!("unknown PLY list count type '{}'", tokens[2]))
            })?;
            let item = ScalarType::from_name(tokens[3]).ok_or_else(|| {
                line_err(line, format!("unknown PLY list item type '{}'", tokens[3]))
            })?;
            if !count.is_integer() {
                return Err(line_err(
                    line,
                    format!("PLY list count type '{}' is not an integer type", tokens[2]),
                ));
            }
            Ok(Property {
                name: tokens[4].to_owned(),
                kind: PropertyKind::List { count, item },
                line,
            })
        }
        Some(type_name) => {
            if tokens.len() != 3 {
                return Err(line_err(
                    line,
                    "malformed 'property' line (expected 'property <type> <name>')",
                ));
            }
            let scalar = ScalarType::from_name(type_name).ok_or_else(|| {
                line_err(line, format!("unknown PLY property type '{type_name}'"))
            })?;
            Ok(Property {
                name: tokens[2].to_owned(),
                kind: PropertyKind::Scalar(scalar),
                line,
            })
        }
        None => Err(line_err(line, "malformed 'property' line")),
    }
}

// ---------------------------------------------------------------------------
// Body walk
// ---------------------------------------------------------------------------

/// One decoded scalar value (integers widened losslessly; floats kept
/// as `f64` until the `f32` narrowing in the vertex/face extraction).
#[derive(Debug, Clone, Copy, PartialEq)]
enum ScalarValue {
    Int(i64),
    UInt(u64),
    Float(f64),
}

impl ScalarValue {
    /// Narrows to a finite `f32` for a vertex attribute.
    // PLY integer types are at most 32-bit, exactly representable in
    // f64, so the widening casts below lose nothing.
    #[allow(clippy::cast_precision_loss)]
    fn to_f32(self, line: usize, what: &str) -> Result<f32, ImportError> {
        let value = match self {
            ScalarValue::Int(v) => v as f64,
            ScalarValue::UInt(v) => v as f64,
            ScalarValue::Float(v) => v,
        };
        if !value.is_finite() {
            return Err(line_err(line, format!("{what}: non-finite value")));
        }
        #[allow(clippy::cast_possible_truncation)]
        let narrowed = value as f32;
        if !narrowed.is_finite() {
            return Err(line_err(line, format!("{what}: value overflows f32")));
        }
        Ok(narrowed)
    }

    /// Reads the value as a non-negative `usize` (face indices).
    fn to_usize(self, line: usize, what: &str) -> Result<usize, ImportError> {
        match self {
            ScalarValue::Int(v) => usize::try_from(v)
                .map_err(|_| line_err(line, format!("{what}: negative value {v}"))),
            ScalarValue::UInt(v) => usize::try_from(v)
                .map_err(|_| line_err(line, format!("{what}: value {v} out of range"))),
            ScalarValue::Float(_) => {
                Err(line_err(line, format!("{what}: expected an integer value")))
            }
        }
    }
}

/// The two body readers behind one walk: whitespace tokens (ASCII) or a
/// little-endian byte cursor (binary).
enum Body<'a> {
    Ascii {
        tokens: &'a [(usize, &'a str)],
        cursor: usize,
    },
    Binary {
        bytes: &'a [u8],
        cursor: usize,
    },
}

impl Body<'_> {
    /// Reads one scalar of `ty`. `line` is the ASCII line / header line
    /// used in error messages.
    fn read_scalar(
        &mut self,
        ty: ScalarType,
        line: usize,
        what: &str,
    ) -> Result<ScalarValue, ImportError> {
        match self {
            Body::Ascii { tokens, cursor } => {
                let (token_line, token) = tokens.get(*cursor).ok_or_else(|| {
                    line_err(
                        line,
                        format!("truncated PLY body: expected a value for {what}"),
                    )
                })?;
                *cursor += 1;
                parse_ascii_scalar(token, ty, *token_line, what)
            }
            Body::Binary { bytes, cursor } => {
                let end = cursor.checked_add(ty.size()).ok_or_else(|| {
                    err(format!("truncated binary PLY body while reading {what}"))
                })?;
                let chunk = bytes.get(*cursor..end).ok_or_else(|| {
                    ImportError::InvalidPly(format!(
                        "truncated binary PLY body: need {} bytes at offset {cursor}, have {}",
                        ty.size(),
                        bytes.len()
                    ))
                })?;
                *cursor = end;
                Ok(decode_le(chunk, ty))
            }
        }
    }

    /// Reads `count` list items of `item_ty`.
    fn read_items(
        &mut self,
        item_ty: ScalarType,
        count: usize,
        item_line: usize,
        what: &str,
    ) -> Result<Vec<ScalarValue>, ImportError> {
        let mut values = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            values.push(self.read_scalar(item_ty, item_line, what)?);
        }
        Ok(values)
    }

    /// Whether any body input remains unconsumed (for the extra-data
    /// diagnostic).
    fn has_more(&self) -> bool {
        match self {
            Body::Ascii { tokens, cursor } => *cursor < tokens.len(),
            Body::Binary { bytes, cursor } => *cursor < bytes.len(),
        }
    }
}

/// Decodes one little-endian binary scalar.
fn decode_le(chunk: &[u8], ty: ScalarType) -> ScalarValue {
    match ty {
        ScalarType::Int8 => ScalarValue::Int(i64::from(i8::from_le_bytes([chunk[0]]))),
        ScalarType::UInt8 => ScalarValue::UInt(u64::from(chunk[0])),
        ScalarType::Int16 => ScalarValue::Int(i64::from(i16::from_le_bytes([chunk[0], chunk[1]]))),
        ScalarType::UInt16 => {
            ScalarValue::UInt(u64::from(u16::from_le_bytes([chunk[0], chunk[1]])))
        }
        ScalarType::Int32 => ScalarValue::Int(i64::from(i32::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
        ]))),
        ScalarType::UInt32 => ScalarValue::UInt(u64::from(u32::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
        ]))),
        ScalarType::Float32 => ScalarValue::Float(f64::from(f32::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
        ]))),
        ScalarType::Float64 => ScalarValue::Float(f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ])),
    }
}

/// Parses one ASCII token as a scalar of `ty`, with range checks for
/// integer types and a finiteness check for floats.
fn parse_ascii_scalar(
    token: &str,
    ty: ScalarType,
    line: usize,
    what: &str,
) -> Result<ScalarValue, ImportError> {
    match ty {
        ScalarType::Float32 | ScalarType::Float64 => {
            let value: f64 = token
                .parse()
                .map_err(|_| line_err(line, format!("{what}: invalid number '{token}'")))?;
            if !value.is_finite() {
                return Err(line_err(
                    line,
                    format!("{what}: non-finite number '{token}'"),
                ));
            }
            Ok(ScalarValue::Float(value))
        }
        ScalarType::UInt8 | ScalarType::UInt16 | ScalarType::UInt32 => {
            let wide: u64 = token
                .parse()
                .map_err(|_| line_err(line, format!("{what}: invalid integer '{token}'")))?;
            let max = match ty {
                ScalarType::UInt8 => u64::from(u8::MAX),
                ScalarType::UInt16 => u64::from(u16::MAX),
                _ => u64::from(u32::MAX),
            };
            if wide > max {
                return Err(line_err(
                    line,
                    format!("{what}: integer '{token}' out of range"),
                ));
            }
            Ok(ScalarValue::UInt(wide))
        }
        _ => {
            let value: i64 = token
                .parse()
                .map_err(|_| line_err(line, format!("{what}: invalid integer '{token}'")))?;
            let (min, max) = match ty {
                ScalarType::Int8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
                ScalarType::Int16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
                _ => (i64::from(i32::MIN), i64::from(i32::MAX)),
            };
            if value < min || value > max {
                return Err(line_err(
                    line,
                    format!("{what}: integer '{token}' out of range"),
                ));
            }
            Ok(ScalarValue::Int(value))
        }
    }
}

/// One retained body row: the scalar values keyed by property name plus
/// list values keyed by property name, for `vertex`/`face` elements.
#[derive(Default)]
struct Row {
    scalars: Vec<(String, ScalarValue)>,
    lists: Vec<(String, Vec<ScalarValue>)>,
}

impl Row {
    fn scalar(&self, name: &str) -> Option<ScalarValue> {
        self.scalars
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
    }

    fn list(&self, name: &str) -> Option<&[ScalarValue]> {
        self.lists
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }
}

/// Walks a parsed body against the header declarations, retaining only
/// `vertex` and `face` rows, then builds the canonical scene.
struct BodyParser<'a> {
    header: &'a Header,
    diagnostics: Vec<String>,
}

impl BodyParser<'_> {
    fn parse(&mut self, mut body: Body<'_>) -> Result<ImportOutcome, ImportError> {
        // Vertex list properties are rejected up front (the face index
        // list is the only list this importer accepts), regardless of
        // whether any vertex rows exist.
        for element in &self.header.elements {
            if element.name == "vertex" {
                for property in &element.properties {
                    if matches!(property.kind, PropertyKind::List { .. }) {
                        return Err(line_err(
                            property.line,
                            format!(
                                "vertex element: list property '{}' is not supported \
                                 (only the face vertex_indices list is imported)",
                                property.name
                            ),
                        ));
                    }
                }
            }
        }

        let mut vertices: Vec<Row> = Vec::new();
        let mut faces: Vec<Row> = Vec::new();
        let mut saw_vertex_element = false;
        let mut saw_face_element = false;
        for element in &self.header.elements {
            let keep_vertex = element.name == "vertex" && !saw_vertex_element;
            let keep_face = element.name == "face" && !saw_face_element;
            saw_vertex_element |= element.name == "vertex";
            saw_face_element |= element.name == "face";
            for _ in 0..element.count {
                let mut row = Row::default();
                for property in &element.properties {
                    match property.kind {
                        PropertyKind::Scalar(ty) => {
                            let value = body.read_scalar(
                                ty,
                                property.line,
                                &format!("{} property '{}'", element.name, property.name),
                            )?;
                            if keep_vertex || keep_face {
                                row.scalars.push((property.name.clone(), value));
                            }
                        }
                        PropertyKind::List {
                            count: count_ty,
                            item: item_ty,
                        } => {
                            let count_value = body.read_scalar(
                                count_ty,
                                property.line,
                                &format!("{} list '{}' count", element.name, property.name),
                            )?;
                            let count = count_value.to_usize(
                                property.line,
                                &format!("{} list '{}' count", element.name, property.name),
                            )?;
                            let items = body.read_items(
                                item_ty,
                                count,
                                property.line,
                                &format!("{} list '{}'", element.name, property.name),
                            )?;
                            if keep_face {
                                row.lists.push((property.name.clone(), items));
                            }
                        }
                    }
                }
                if keep_vertex {
                    vertices.push(row);
                } else if keep_face {
                    faces.push(row);
                }
            }
        }
        if body.has_more() {
            self.diagnostics
                .push("extra PLY body data after the declared elements; ignored".to_owned());
        }
        self.finish(&vertices, &faces, saw_face_element)
    }

    /// Builds the canonical mesh/outcome from the retained rows.
    fn finish(
        &mut self,
        vertices: &[Row],
        faces: &[Row],
        saw_face_element: bool,
    ) -> Result<ImportOutcome, ImportError> {
        let vertex_decl = self.header.elements.iter().find(|e| e.name == "vertex");
        let Some(vertex_decl) = vertex_decl else {
            return Err(err("missing required 'vertex' element"));
        };
        for axis in ["x", "y", "z"] {
            if !vertex_decl
                .properties
                .iter()
                .any(|p| p.name == axis && matches!(p.kind, PropertyKind::Scalar(_)))
            {
                return Err(line_err(
                    vertex_decl.line,
                    format!("vertex element is missing required scalar property '{axis}'"),
                ));
            }
        }
        let has_color = vertex_decl.properties.iter().any(|p| {
            matches!(
                p.name.as_str(),
                "red"
                    | "green"
                    | "blue"
                    | "alpha"
                    | "diffuse_red"
                    | "diffuse_green"
                    | "diffuse_blue"
                    | "diffuse_alpha"
            )
        });

        let positions = vertex_positions(vertices, vertex_decl.line)?;
        let normal_rows = vertex_normal_rows(vertices, vertex_decl.line)?;
        let uv_pairs = vertex_uv_rows(vertices, vertex_decl.line)?;
        let (normals, uvs, missing_normals) =
            assemble_normals_uvs(normal_rows, uv_pairs, positions.len());
        if missing_normals && !positions.is_empty() {
            self.diagnostics
                .push("missing vertex normals; zero normals substituted".to_owned());
        }
        if has_color {
            self.diagnostics.push(
                "vertex colors are not imported (MeshData has no vertex-color field); parsed and ignored"
                    .to_owned(),
            );
        }

        let indices = if saw_face_element {
            face_indices(faces, self.header, positions.len())?
        } else {
            self.diagnostics.push("no faces found".to_owned());
            Vec::new()
        };

        let (bounds_min, bounds_max) = compute_bounds(&positions);
        let mesh = MeshData {
            name: "mesh0".to_owned(),
            positions,
            normals,
            indices,
            bounds_min,
            bounds_max,
            uvs,
            material: None,
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
        };
        let scene = CanonicalScene {
            prefabs: Vec::new(),
            name: PLY_SCENE_NAME.to_owned(),
            nodes: vec![NodeData {
                name: "mesh0".to_owned(),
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
            diagnostics: std::mem::take(&mut self.diagnostics),
        };
        Ok(ImportOutcome { scene, report })
    }
}

/// Finalizes the parallel normals/UVs vectors from the per-row
/// optionals: present rows keep their values (absent rows in a mixed
/// file get zeros), an all-absent normals column becomes zero normals
/// (flagged via `missing_normals` so the caller can diagnose; the OBJ/
/// GLB zero-fill policy), and an all-absent UV column stays empty (the
/// [`MeshData::uvs`] absent invariant).
fn assemble_normals_uvs(
    normal_rows: Vec<Option<[f32; 3]>>,
    uv_pairs: Vec<Option<[f32; 2]>>,
    vertex_count: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, bool) {
    let has_any_normal = normal_rows.iter().any(Option::is_some);
    let normals = if has_any_normal {
        normal_rows
            .into_iter()
            .map(|normal| normal.unwrap_or([0.0, 0.0, 0.0]))
            .collect()
    } else {
        vec![[0.0, 0.0, 0.0]; vertex_count]
    };
    let has_any_uv = uv_pairs.iter().any(Option::is_some);
    let uvs = if has_any_uv {
        uv_pairs
            .into_iter()
            .map(|pair| pair.unwrap_or([0.0, 0.0]))
            .collect()
    } else {
        Vec::new()
    };
    (normals, uvs, !has_any_normal)
}

/// Reads one required vertex scalar as a finite `f32`.
fn required_vertex_scalar(row: &Row, name: &str, decl_line: usize) -> Result<f32, ImportError> {
    row.scalar(name)
        .ok_or_else(|| err(format!("internal: vertex row missing '{name}'")))?
        .to_f32(decl_line, &format!("vertex {name}"))
}

/// Extracts vertex positions from `x`/`y`/`z` in file order.
fn vertex_positions(rows: &[Row], decl_line: usize) -> Result<Vec<[f32; 3]>, ImportError> {
    rows.iter()
        .map(|row| {
            Ok([
                required_vertex_scalar(row, "x", decl_line)?,
                required_vertex_scalar(row, "y", decl_line)?,
                required_vertex_scalar(row, "z", decl_line)?,
            ])
        })
        .collect()
}

/// Extracts per-row normals: all of `nx`/`ny`/`nz`, or none; a partial
/// triple is a typed error.
fn vertex_normal_rows(
    rows: &[Row],
    decl_line: usize,
) -> Result<Vec<Option<[f32; 3]>>, ImportError> {
    rows.iter()
        .map(|row| {
            let triple = (row.scalar("nx"), row.scalar("ny"), row.scalar("nz"));
            Ok(match triple {
                (Some(comp_x), Some(comp_y), Some(comp_z)) => Some([
                    comp_x.to_f32(decl_line, "vertex nx")?,
                    comp_y.to_f32(decl_line, "vertex ny")?,
                    comp_z.to_f32(decl_line, "vertex nz")?,
                ]),
                (None, None, None) => None,
                _ => {
                    return Err(line_err(
                        decl_line,
                        "vertex element has a partial normal triple \
                         (expected all of nx, ny, nz or none)",
                    ));
                }
            })
        })
        .collect()
}

/// Extracts one UV pair (`first`/`second`) from a row: both, neither,
/// or a typed error on a half-pair.
fn uv_pair(
    row: &Row,
    first: &str,
    second: &str,
    decl_line: usize,
) -> Result<Option<[f32; 2]>, ImportError> {
    match (row.scalar(first), row.scalar(second)) {
        (Some(comp_first), Some(comp_second)) => Ok(Some([
            comp_first.to_f32(decl_line, &format!("vertex {first}"))?,
            comp_second.to_f32(decl_line, &format!("vertex {second}"))?,
        ])),
        (Some(_), None) | (None, Some(_)) => Err(line_err(
            decl_line,
            format!(
                "vertex element has '{first}' without '{second}' (or vice versa); \
                 expected both or neither"
            ),
        )),
        (None, None) => Ok(None),
    }
}

/// Extracts per-row UVs: `u`/`v` preferred, `s`/`t` as the fallback.
fn vertex_uv_rows(rows: &[Row], decl_line: usize) -> Result<Vec<Option<[f32; 2]>>, ImportError> {
    rows.iter()
        .map(|row| match uv_pair(row, "u", "v", decl_line)? {
            Some(pair) => Ok(Some(pair)),
            None => uv_pair(row, "s", "t", decl_line),
        })
        .collect()
}

/// Validates the `face` element's index list and fan-triangulates it
/// `(0, i, i+1)` against `vertex_count` vertices.
fn face_indices(
    faces: &[Row],
    header: &Header,
    vertex_count: usize,
) -> Result<Vec<u32>, ImportError> {
    let face_decl = header
        .elements
        .iter()
        .find(|decl| decl.name == "face")
        .expect("caller guarantees a face declaration exists");
    let index_prop = face_decl
        .properties
        .iter()
        .find(|prop| prop.name == "vertex_indices" || prop.name == "vertex_index")
        .ok_or_else(|| {
            line_err(
                face_decl.line,
                "face element has no 'vertex_indices' list property",
            )
        })?;
    if !matches!(index_prop.kind, PropertyKind::List { .. }) {
        return Err(line_err(
            index_prop.line,
            format!("face property '{}' must be a list", index_prop.name),
        ));
    }
    let mut indices: Vec<u32> = Vec::new();
    for row in faces {
        let face = row
            .list(&index_prop.name)
            .ok_or_else(|| line_err(face_decl.line, "internal: face row missing its index list"))?;
        if face.len() < 3 {
            return Err(line_err(
                face_decl.line,
                format!("face has {} vertices (expected at least 3)", face.len()),
            ));
        }
        let mut corners: Vec<u32> = Vec::with_capacity(face.len());
        for value in face {
            let vertex = value.to_usize(face_decl.line, "face vertex index")?;
            if vertex >= vertex_count {
                return Err(line_err(
                    face_decl.line,
                    format!("face vertex index {vertex} out of range for {vertex_count} vertices"),
                ));
            }
            corners.push(
                u32::try_from(vertex)
                    .map_err(|_| line_err(face_decl.line, "face vertex index overflows u32"))?,
            );
        }
        let first = corners[0];
        for slot in 1..corners.len() - 1 {
            indices.push(first);
            indices.push(corners[slot]);
            indices.push(corners[slot + 1]);
        }
    }
    Ok(indices)
}
