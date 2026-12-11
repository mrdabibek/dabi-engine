//! Dabi Engine asset import (Tier 3). Phase 1 slice: validated GLB import.
//!
//! [`import_glb`] parses a binary glTF 2.0 (GLB) container and produces a
//! [`CanonicalScene`] from `dabi_asset_types` plus an [`ImportReport`]
//! (counts and human-readable diagnostics). Untrusted input is bounds-checked
//! with checked arithmetic throughout; no input path panics or unwraps.
//!
//! # Supported subset (Phase 1)
//!
//! * Container: `glTF` magic, version 2, header length must equal the input
//!   length exactly. First chunk must be JSON; one BIN chunk is used as
//!   buffer 0 (a second BIN chunk, if present, is ignored; unknown chunk
//!   types are ignored per the GLB spec).
//! * `extensionsRequired` non-empty is rejected with
//!   [`ImportError::UnsupportedRequiredExtension`] naming the first entry
//!   (spec §6.2: reject unsupported required extensions with a clear report).
//!   `extensionsUsed` entries are noted in diagnostics; no extension
//!   importers exist yet.
//! * Accessors (for GLB: only buffer 0 / the BIN chunk; other buffers are
//!   an error. The shared machinery behind [`import_glb`] and
//!   [`import_gltf`] resolves each `bufferView` against the actual buffer
//!   slices it is handed, so external glTF buffers are indexed the same
//!   way):
//!
//!   | `componentType` | meaning     | supported use            |
//!   |-----------------|-------------|--------------------------|
//!   | 5126 (`f32`)    | float       | `VEC3` positions/normals |
//!   | 5125 (`u32`)    | unsigned int| `SCALAR` indices         |
//!   | 5123 (`u16`)    | unsigned short| `SCALAR` indices (widened) |
//!   | anything else   | —           | `UnsupportedComponentType` |
//!
//!   `byteStride` of `0` or absent means tightly packed. Sparse accessors
//!   used by an imported attribute are rejected. Accessor extents are
//!   validated against their `bufferView` and the BIN chunk before reading.
//! * Primitives: triangle mode only (`mode` absent or `4`). Unsupported
//!   modes are skipped with a diagnostic; a mesh with no usable primitives
//!   is omitted with a diagnostic (nodes referencing it get `mesh: None`
//!   plus a diagnostic). Missing `NORMAL` yields zero normals plus a
//!   `missing normals` diagnostic. Multiple usable primitives of one mesh
//!   are merged into a single canonical mesh (vertex indices re-based),
//!   with a diagnostic; submesh/material boundaries are therefore lost.
//!   Non-indexed primitives (no `indices`) are rejected in Phase 1.
//!   Primitive `material` indices are validated (diagnostic when malformed
//!   or out of bounds) but the association itself is not represented
//!   in `MeshData` yet — materials are imported as the scene material list.
//! * Nodes: name, TRS (with glTF defaults), mesh, children. A node `matrix`
//!   is not imported (diagnostic; TRS fields are used instead).
//! * Materials: name and `pbrMetallicRoughness.baseColorFactor`; a present
//!   but malformed factor falls back to opaque white with a diagnostic.
//! * `animations`, `skins`, `cameras`, `textures`, `images`, and primitive
//!   morph `targets`, when present, are reported as diagnostics and not
//!   imported in Phase 1 (never silently dropped; spec §6.3).
//!
//! # External glTF import (Phase 2 slice)
//!
//! [`import_gltf`] reads a text glTF 2.0 (`.gltf`) JSON file plus the
//! external buffer files it declares, then feeds both through the same
//! `import_from_json` machinery as GLB (buffer 0 = BIN chunk for GLB;
//! buffer *i* = the file named by `buffers[i].uri` for external glTF).
//! Rules, per spec §6.6 (paths, URI schemes, bounded reads):
//!
//! * The JSON file is capped at [`MAX_GLTF_JSON_BYTES`] (16 MiB); larger
//!   input is [`ImportError::InputTooLarge`].
//! * Every declared buffer must carry a `uri`; a missing one is
//!   [`ImportError::ExternalBufferRequired`].
//! * Buffer URIs are treated as plain relative filesystem paths, never
//!   fetched and never percent-decoded. Any URI containing `%`, a
//!   backslash, a `://` scheme, a `data:` URI, a Windows drive prefix
//!   (`C:`), any URI scheme (a `:` before the first `/`), an absolute
//!   path (leading `/`), or a `..` component is a hard error
//!   ([`ImportError::UnsupportedBufferUri`]). The normalized target must
//!   stay inside the `.gltf` file's directory (checked lexically and,
//!   when the target exists, after canonicalization so symlinks that
//!   escape the directory are rejected too).
//! * Buffer reads are bounded by the declared `byteLength`: at most that
//!   many bytes are read from each file and only those bytes are used.
//!   A file shorter than `byteLength` is [`ImportError::Truncated`]
//!   (`expected` = declared length, `actual` = bytes read); a longer
//!   file is silently cut to the declared length.
//! * Declared buffers are loaded (and their URIs validated) even when no
//!   accessor references them — the `buffers` array is authoritative.
//! * `images` (and their files) are never read in this slice: a present
//!   `images` array yields one `images not imported` diagnostic and the
//!   meshes still import. `data:`-URI buffers and percent-encoded URIs
//!   are unsupported (hard errors above), and a resolver abstraction for
//!   non-filesystem buffer sources is future work — only filesystem
//!   paths are accepted here.
//! * A GLB whose JSON chunk declares a `uri` for buffer 0 (invalid per
//!   the glTF spec) keeps the Phase 1 behavior — the BIN chunk is used —
//!   plus a diagnostic noting the ignored `uri`.
//!
//! # OBJ import (Phase 2 slice)
//!
//! [`import_obj`] parses a Wavefront OBJ text (plus an optional, caller-
//! supplied MTL text) into the same [`CanonicalScene`] / [`ImportReport`]
//! shapes. The parser is std-only and never reads the filesystem: an OBJ
//! `mtllib` line is reported as a diagnostic, and the caller passes the MTL
//! content as `mtl_text`. See the [`import_obj`] documentation for the exact
//! supported subset (fan triangulation, relative indices, groups, normals,
//! MTL `Kd`) and its honest limitations (no canonical UV field, no
//! mesh/material binding, no smoothing groups, external textures untouched).
//!
//! # FBX import (Phase 2 slice)
//!
//! [`import_fbx`] loads an in-memory FBX (binary or ASCII) through the
//! official `ufbx` crate pinned at `=0.11.7` (bundling ufbx C 0.24.0; see
//! `docs/research/fbx-ufbx-probe.md`), calling only its safe wrappers
//! (`load_memory` and friends — never the `*_raw` unsafe functions, so this
//! crate's `#![forbid(unsafe_code)]` holds) and copying all data out of the
//! loaded scene before it is dropped. Space conversion targets the Dabi
//! convention (RH, Y-up, `-Z` forward, meters) via `target_axes` /
//! `target_unit_meters = 1.0` with `SpaceConversion::AdjustTransforms`;
//! see the [`import_fbx`] documentation for the measured mechanism and the
//! current limitations (no textures/UVs, skins, animation, pivots beyond
//! what `local_transform` already bakes, or blend shapes yet — all reported
//! as diagnostics).

//! # Coordinate convention
//!
//! Output follows the Dabi convention (RH, Y-up, `-Z` forward, meters).
//! glTF uses the same convention, so positions/transforms are copied without
//! axis conversion in this slice. OBJ coordinates are likewise copied as-is.
//! FBX coordinates/units are converted by the loader options described in
//! the FBX section above.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::{Component, Path, PathBuf};

use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use serde_json::{Map, Value};
use thiserror::Error;

mod fbx;
mod obj;

pub use fbx::{FBX_SCENE_NAME, import_fbx};
pub use obj::{OBJ_SCENE_NAME, import_obj};

/// Scene name assigned to every GLB import in this Phase 1 slice.
pub const IMPORTED_SCENE_NAME: &str = "glb_import";

/// Scene name assigned to every external glTF (`.gltf`) import.
pub const GLTF_IMPORTED_SCENE_NAME: &str = "gltf_import";

/// Maximum accepted size of an external glTF JSON file (16 MiB).
///
/// Larger files are rejected with [`ImportError::InputTooLarge`] before
/// their content is parsed. GLB inputs are in-memory slices and are not
/// subject to this cap (the caller already holds them in memory).
pub const MAX_GLTF_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// GLB header magic: ASCII `glTF` as a little-endian `u32`.
const GLB_MAGIC: u32 = 0x4654_6C67;
/// The only supported GLB container version.
const GLB_VERSION: u32 = 2;
/// GLB JSON chunk type (`JSON`).
const CHUNK_JSON: u32 = 0x4E4F_534A;
/// GLB binary chunk type (`BIN\0`).
const CHUNK_BIN: u32 = 0x004E_4942;
const HEADER_LEN: usize = 12;
const CHUNK_HEADER_LEN: usize = 8;

const COMPONENT_U16: u32 = 5123;
const COMPONENT_U32: u32 = 5125;
const COMPONENT_F32: u32 = 5126;

const MODE_TRIANGLES: u64 = 4;

/// Errors returned by [`import_glb`], [`import_gltf`], [`import_obj`] and
/// [`import_fbx`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImportError {
    /// The first four bytes are not the GLB magic `glTF`.
    #[error("invalid GLB magic (expected 'glTF')")]
    BadMagic,
    /// The GLB container version is not 2.
    #[error("unsupported GLB version {0} (expected 2)")]
    UnsupportedVersion(u32),
    /// The input (or a chunk within it) ends before the declared length.
    ///
    /// For the header-length mismatch, `expected` is the total length stored
    /// in the GLB header and `actual` is the input length. For an external
    /// glTF buffer file, `expected` is the buffer's declared `byteLength`
    /// and `actual` is the number of bytes the file actually yielded
    /// (the file was shorter than declared). The display wording is
    /// deliberately container-neutral (`truncated input`) because this
    /// variant now covers both GLB containers and external buffer files.
    #[error("truncated input: expected {expected} bytes, got {actual} bytes")]
    Truncated {
        /// Required byte count (see the variant docs for the header case).
        expected: usize,
        /// Byte count actually available.
        actual: usize,
    },
    /// A required chunk (`"JSON"` or `"BIN"`) is absent.
    #[error("missing required GLB chunk: {0}")]
    MissingChunk(&'static str),
    /// The JSON chunk is not valid glTF JSON (parse failure or malformed
    /// structure in a field this importer reads strictly).
    #[error("invalid glTF JSON: {0}")]
    InvalidJson(String),
    /// `extensionsRequired` names an extension this importer does not
    /// support; the payload is the first required extension name.
    #[error("unsupported required glTF extension: {0}")]
    UnsupportedRequiredExtension(String),
    /// An accessor (or its `bufferView`) extends past the container that
    /// holds it. `offset` is the start within the exceeded container,
    /// `needed` is the byte extent required from `offset`, and `available`
    /// is the number of bytes remaining in that container from `offset`.
    #[error(
        "accessor {accessor} out of bounds: offset {offset} needs {needed} bytes, {available} available"
    )]
    AccessorOutOfBounds {
        /// Index of the accessor that is out of bounds.
        accessor: usize,
        /// Start offset within the exceeded container (bufferView within the
        /// BIN chunk, or accessor within its bufferView).
        offset: usize,
        /// Byte extent required from `offset`.
        needed: usize,
        /// Bytes remaining in the container from `offset`.
        available: usize,
    },
    /// An accessor `componentType` outside the supported set
    /// (5123 `u16`, 5125 `u32`, 5126 `f32`).
    #[error("unsupported accessor componentType {0}")]
    UnsupportedComponentType(u32),
    /// An accessor is well-formed JSON but unusable for this import
    /// (wrong type/component for the attribute, missing data, non-finite
    /// positions or normals, index out of range, sparse, …). The payload is
    /// a static explanation.
    #[error("invalid accessor: {0}")]
    InvalidAccessor(&'static str),
    /// An OBJ line is malformed (wrong token count, non-finite or
    /// unparseable numbers, a `0` or out-of-range face index, mixed corner
    /// forms within one face, …). `line` is the 1-based line number within
    /// the OBJ text passed to [`import_obj`].
    ///
    /// MTL problems are never hard errors: a malformed MTL `Kd` falls back
    /// to the default white factor with a diagnostic instead (mirroring the
    /// GLB material policy), so this variant is only produced for OBJ text.
    #[error("invalid OBJ line {line}: {message}")]
    InvalidObjLine {
        /// 1-based line number of the offending OBJ line.
        line: usize,
        /// Static explanation of why the line is invalid.
        message: &'static str,
    },
    /// An external glTF JSON file exceeds [`MAX_GLTF_JSON_BYTES`].
    #[error("input too large: {kind} is {size} bytes (max {max} bytes)")]
    InputTooLarge {
        /// What was too large (e.g. `"glTF JSON"`).
        kind: &'static str,
        /// Observed size in bytes.
        size: u64,
        /// Maximum accepted size in bytes.
        max: u64,
    },
    /// An external glTF buffer declares no `uri`, so there is no file to
    /// load it from (in a `.gltf` file every buffer must be external; the
    /// embedded BIN chunk exists only in GLB containers).
    #[error("external glTF buffer {buffer} has no uri")]
    ExternalBufferRequired {
        /// Index of the buffer missing its `uri`.
        buffer: usize,
    },
    /// An external glTF buffer `uri` violates the path/URI safety rules
    /// (see the [`import_gltf`] documentation): percent-encoding,
    /// backslash separators, URI schemes (including `data:` and remote
    /// `://` URIs), Windows drive prefixes, absolute paths, `..`
    /// components, or a target resolving outside the `.gltf` directory.
    /// This is always a hard error — the importer never fetches,
    /// decodes, or escapes to such a URI.
    #[error("unsupported buffer uri for buffer {buffer}: {uri} ({reason})")]
    UnsupportedBufferUri {
        /// Index of the buffer whose `uri` was rejected.
        buffer: usize,
        /// The rejected `uri`, verbatim.
        uri: String,
        /// Static explanation of which rule rejected it.
        reason: &'static str,
    },
    /// Reading a file failed (the `.gltf` file itself, a buffer file it
    /// declares, or resolving the `.gltf` parent directory). Carries the
    /// path and the OS error message as strings so this error type can
    /// stay `Eq` (an `io::Error` payload could not).
    #[error("I/O error reading {path}: {message}")]
    Io {
        /// Path that could not be read, as displayed.
        path: String,
        /// The underlying OS error message.
        message: String,
    },
    /// The `ufbx` loader rejected the input (unrecognized format, truncated
    /// or empty file, unsupported version, …). The payload is the loader's
    /// error description. Produced by [`import_fbx`] for every load failure,
    /// including empty input.
    #[error("FBX load failed: {0}")]
    FbxLoadFailed(String),
    /// Data copied out of a successfully loaded FBX scene failed validation
    /// in this importer (non-finite vertex positions/normals or node
    /// translations/scales, an out-of-bounds vertex or face index, or a
    /// vertex count that overflows `u32`). The payload names the mesh/node
    /// and the problem. Validation is applied regardless of any sanitizing
    /// the loader already performed.
    #[error("invalid FBX mesh data: {0}")]
    InvalidFbxMesh(String),
}

/// Summary of a successful import: final canonical counts plus diagnostics.
///
/// Diagnostics collect every lossy or unsupported-but-tolerated decision
/// (missing normals, skipped primitives, omitted meshes, malformed material
/// factors, unimported animations/skins/textures/…). They are never used
/// for hard errors — those are [`ImportError`]s instead.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportReport {
    /// Number of canonical meshes in the scene (`scene.meshes.len()`).
    pub mesh_count: usize,
    /// Number of canonical nodes in the scene (`scene.nodes.len()`).
    pub node_count: usize,
    /// Total complete triangles across all canonical meshes.
    pub triangle_count: usize,
    /// Total vertices across all canonical meshes.
    pub vertex_count: usize,
    /// Lossy/unsupported-feature notes, in deterministic parse order.
    pub diagnostics: Vec<String>,
}

/// Successful import result: the canonical scene plus its report.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportOutcome {
    /// The normalized canonical scene (scene name `"glb_import"` for GLB
    /// imports, [`GLTF_IMPORTED_SCENE_NAME`] for external glTF imports,
    /// [`OBJ_SCENE_NAME`] for OBJ imports, [`FBX_SCENE_NAME`] for FBX
    /// imports).
    pub scene: CanonicalScene,
    /// Counts and diagnostics describing the import.
    pub report: ImportReport,
}

/// Imports a binary glTF 2.0 (GLB) buffer into canonical Dabi scene data.
///
/// See the crate documentation for the exact supported subset, the
/// decisions made for unsupported primitive modes / missing attributes, and
/// the current limitations. The scene name is [`IMPORTED_SCENE_NAME`]
/// (`"glb_import"`); mesh names come from `meshes[].name`, defaulting to
/// `mesh{i}` by source mesh index.
pub fn import_glb(bytes: &[u8]) -> Result<ImportOutcome, ImportError> {
    let (json_bytes, bin) = parse_glb_container(bytes)?;
    let json: Value = serde_json::from_slice(json_bytes)
        .map_err(|error| ImportError::InvalidJson(error.to_string()))?;
    // Buffer 0 is the BIN chunk; no BIN chunk means an empty buffer set,
    // which the shared machinery reports as `MissingChunk("BIN")` when an
    // accessor actually needs buffer 0 (preserving the Phase 1 error).
    let buffers: Vec<&[u8]> = match bin {
        Some(data) => vec![data],
        None => Vec::new(),
    };
    import_from_json(&json, &buffers, JsonSource::Glb, IMPORTED_SCENE_NAME)
}

/// Imports an external glTF 2.0 (`.gltf` JSON plus separate buffer files)
/// from the filesystem into canonical Dabi scene data.
///
/// The JSON file is bounded by [`MAX_GLTF_JSON_BYTES`]. Each declared
/// buffer's `uri` is validated as a plain relative path (see the crate
/// documentation for the full rule list — percent-encoded, absolute,
/// `..`-containing, backslash, drive-letter, scheme and `data:` URIs are
/// all hard [`ImportError::UnsupportedBufferUri`] errors), resolved
/// against the `.gltf` file's parent directory, and read with a bound of
/// its declared `byteLength`. Mesh geometry is then imported through
/// exactly the same accessor machinery as [`import_glb`]; `images` are
/// reported (`images not imported`) and never read. The scene name is
/// [`GLTF_IMPORTED_SCENE_NAME`] (`"gltf_import"`).
pub fn import_gltf(gltf_path: &Path) -> Result<ImportOutcome, ImportError> {
    let json_bytes = read_gltf_json(gltf_path)?;
    let json: Value = serde_json::from_slice(&json_bytes)
        .map_err(|error| ImportError::InvalidJson(error.to_string()))?;
    let base_dir = match gltf_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    // Validate required extensions and load every declared buffer before
    // handing the JSON to the shared machinery (which re-checks the
    // extensions; that check is cheap and keeps one code path).
    let buffers_owned = {
        let Some(root) = json.as_object() else {
            return Err(ImportError::InvalidJson(
                "top-level JSON must be an object".to_owned(),
            ));
        };
        reject_required_extensions(root)?;
        load_external_buffers(root, &base_dir)?
    };
    let buffers: Vec<&[u8]> = buffers_owned.iter().map(Vec::as_slice).collect();
    import_from_json(
        &json,
        &buffers,
        JsonSource::ExternalGltf,
        GLTF_IMPORTED_SCENE_NAME,
    )
}

/// Which container a [`Value`] being imported came from. The shared
/// machinery differs between sources only where the formats themselves
/// differ: GLB buffer 0 is the embedded BIN chunk, and external glTF
/// buffers were already loaded from files (with Phase 2 image handling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonSource {
    Glb,
    ExternalGltf,
}

/// Shared glTF-JSON import used by both [`import_glb`] (buffers = the BIN
/// chunk, or empty when absent) and [`import_gltf`] (buffers = the loaded
/// external files, in declaration order). Inputs are borrowed: the
/// outcome owns its scene/material data outright, so nothing here needs
/// to consume the JSON or the buffer list.
fn import_from_json(
    json: &Value,
    buffers: &[&[u8]],
    source: JsonSource,
    scene_name: &str,
) -> Result<ImportOutcome, ImportError> {
    let Some(root) = json.as_object() else {
        return Err(ImportError::InvalidJson(
            "top-level JSON must be an object".to_owned(),
        ));
    };

    reject_required_extensions(root)?;
    let mut diagnostics = Vec::new();
    note_extensions_used(root, &mut diagnostics);
    note_unsupported_top_level(root, &mut diagnostics, source);
    if source == JsonSource::Glb {
        note_glb_buffer_uri(root, &mut diagnostics);
    }

    let materials = parse_materials(root, &mut diagnostics)?;
    let buffer_set = BufferSet {
        slices: buffers,
        glb_single_bin: source == JsonSource::Glb,
    };
    let (meshes, mesh_map) = parse_meshes(root, &buffer_set, materials.len(), &mut diagnostics)?;
    let nodes = parse_nodes(root, &mesh_map, &mut diagnostics)?;

    let triangle_count: usize = meshes.iter().map(MeshData::triangle_count).sum();
    let vertex_count: usize = meshes.iter().map(MeshData::vertex_count).sum();
    let scene = CanonicalScene {
        name: scene_name.to_owned(),
        nodes,
        meshes,
        materials,
        textures: Vec::new(),
        animations: Vec::new(),
        skins: Vec::new(),
    };
    let report = ImportReport {
        mesh_count: scene.mesh_count(),
        node_count: scene.node_count(),
        triangle_count,
        vertex_count,
        diagnostics,
    };
    Ok(ImportOutcome { scene, report })
}

/// Maps an `io::Error` at `path` to [`ImportError::Io`].
fn io_import_error(path: &Path, error: &std::io::Error) -> ImportError {
    ImportError::Io {
        path: path.display().to_string(),
        message: error.to_string(),
    }
}

/// Reads a `.gltf` JSON file, rejecting anything over
/// [`MAX_GLTF_JSON_BYTES`] before parsing. The size check uses file
/// metadata first (so an oversized file is rejected without reading it),
/// then re-checks the bytes actually read (bounded at max + 1) in case
/// the file changed between the two.
fn read_gltf_json(path: &Path) -> Result<Vec<u8>, ImportError> {
    let metadata = std::fs::metadata(path).map_err(|error| io_import_error(path, &error))?;
    if metadata.len() > MAX_GLTF_JSON_BYTES {
        return Err(ImportError::InputTooLarge {
            kind: "glTF JSON",
            size: metadata.len(),
            max: MAX_GLTF_JSON_BYTES,
        });
    }
    let file = std::fs::File::open(path).map_err(|error| io_import_error(path, &error))?;
    let mut limited = file.take(MAX_GLTF_JSON_BYTES + 1);
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .map_err(|error| io_import_error(path, &error))?;
    if bytes.len() as u64 > MAX_GLTF_JSON_BYTES {
        return Err(ImportError::InputTooLarge {
            kind: "glTF JSON",
            size: metadata.len(),
            max: MAX_GLTF_JSON_BYTES,
        });
    }
    Ok(bytes)
}

/// Loads every buffer declared in an external glTF document.
///
/// Declaration order is preserved (buffer *i* of the result is
/// `buffers[i]`). Each entry must be an object with a `uri` and a
/// `byteLength`; the URI is validated by [`validate_buffer_uri`],
/// resolved under `base_dir`, containment-checked, and read bounded by
/// the declared length (see the crate documentation). A file shorter
/// than `byteLength` accumulates as many bytes as it has and is then
/// reported as [`ImportError::Truncated`].
fn load_external_buffers(
    root: &Map<String, Value>,
    base_dir: &Path,
) -> Result<Vec<Vec<u8>>, ImportError> {
    let Some(buffers_value) = root.get("buffers") else {
        return Ok(Vec::new());
    };
    let Some(buffers) = buffers_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "buffers must be an array".to_owned(),
        ));
    };
    if buffers.is_empty() {
        return Ok(Vec::new());
    }
    let canonical_base = base_dir
        .canonicalize()
        .map_err(|error| io_import_error(base_dir, &error))?;
    let mut out = Vec::with_capacity(buffers.len());
    for (buffer, entry) in buffers.iter().enumerate() {
        let Some(buffer_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "buffer {buffer} must be an object"
            )));
        };
        let uri = match buffer_obj.get("uri") {
            None => return Err(ImportError::ExternalBufferRequired { buffer }),
            Some(Value::String(text)) => text,
            Some(_) => {
                return Err(ImportError::InvalidJson(format!(
                    "buffer {buffer} uri must be a string"
                )));
            }
        };
        let byte_length = buffer_obj
            .get("byteLength")
            .and_then(json_usize)
            .ok_or_else(|| {
                ImportError::InvalidJson(format!("buffer {buffer} missing byteLength"))
            })?;
        let relative = validate_buffer_uri(uri, buffer)?;
        let resolved = base_dir.join(&relative);
        // Containment, defense in depth: the lexical join under the
        // canonicalized base must stay under it (trivially true for the
        // normal components validate_buffer_uri returns, but kept as the
        // explicit invariant), and — when the target exists — its
        // canonical form must too, which rejects escaping symlinks.
        let outside = |uri: &str| ImportError::UnsupportedBufferUri {
            buffer,
            uri: uri.to_owned(),
            reason: "buffer uri resolves outside the glTF directory",
        };
        if !canonical_base.join(&relative).starts_with(&canonical_base) {
            return Err(outside(uri));
        }
        if let Ok(canonical_resolved) = resolved.canonicalize()
            && !canonical_resolved.starts_with(&canonical_base)
        {
            return Err(outside(uri));
        }
        let data = read_external_buffer(&resolved, byte_length)?;
        if data.len() < byte_length {
            return Err(ImportError::Truncated {
                expected: byte_length,
                actual: data.len(),
            });
        }
        out.push(data);
    }
    Ok(out)
}

/// Reads at most `byte_length` bytes from `path`. Allocation grows with
/// the bytes actually read (bounded by both the file and the declared
/// length), never with the declared length alone, so a JSON claim of a
/// huge `byteLength` against a small file fails cheaply as
/// [`ImportError::Truncated`] in the caller.
fn read_external_buffer(path: &Path, byte_length: usize) -> Result<Vec<u8>, ImportError> {
    let file = std::fs::File::open(path).map_err(|error| io_import_error(path, &error))?;
    let limit = u64::try_from(byte_length).unwrap_or(u64::MAX);
    let mut limited = file.take(limit);
    let mut data = Vec::new();
    limited
        .read_to_end(&mut data)
        .map_err(|error| io_import_error(path, &error))?;
    Ok(data)
}

/// Validates one external buffer `uri` and returns it as a normalized
/// relative path (normal components only, `.` segments dropped).
///
/// Rejected (always [`ImportError::UnsupportedBufferUri`]): empty URIs,
/// NUL bytes, any `%` (percent-encoded traversal tricks; URIs are never
/// decoded), backslashes, `data:` URIs (case-insensitive), Windows drive
/// prefixes (`C:`), any `scheme://`, any other scheme (a `:` before the
/// first `/`), absolute paths (leading `/`, root or prefix components),
/// and `..` components. The scheme rule only fires on a `:` that
/// precedes the first `/`, so `meshes/a:b.bin` is accepted while
/// `a:b.bin` is not — an accepted slice limitation, since such names
/// are invalid on Windows anyway.
fn validate_buffer_uri(uri: &str, buffer: usize) -> Result<PathBuf, ImportError> {
    let reject = |reason: &'static str| ImportError::UnsupportedBufferUri {
        buffer,
        uri: uri.to_owned(),
        reason,
    };
    if uri.is_empty() {
        return Err(reject("empty buffer uri"));
    }
    if uri.contains('\0') {
        return Err(reject("buffer uri contains a NUL byte"));
    }
    if uri.contains('%') {
        return Err(reject("percent-encoded buffer uris are not supported"));
    }
    if uri.contains('\\') {
        return Err(reject(
            "backslash separators in buffer uris are not supported",
        ));
    }
    if uri
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
    {
        return Err(reject("data uris are not supported in this slice"));
    }
    let bytes = uri.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(reject(
            "windows drive paths in buffer uris are not supported",
        ));
    }
    if uri.contains("://") {
        return Err(reject("remote buffer uris are not supported"));
    }
    if let Some(colon) = uri.find(':')
        && !uri[..colon].contains('/')
    {
        return Err(reject("uri schemes in buffer uris are not supported"));
    }
    if uri.starts_with('/') {
        return Err(reject("absolute buffer paths are not supported"));
    }
    let parent_message = "parent-directory components in buffer uris are not supported";
    let mut relative = PathBuf::new();
    for component in Path::new(uri).components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => {
                if part.to_str() == Some("..") {
                    return Err(reject(parent_message));
                }
                relative.push(part);
            }
            Component::ParentDir => return Err(reject(parent_message)),
            Component::RootDir | Component::Prefix(_) => {
                return Err(reject("absolute buffer paths are not supported"));
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Err(reject("buffer uri does not name a file"));
    }
    Ok(relative)
}

/// Notes a `uri` declared on buffer 0 inside a GLB JSON chunk. Per the
/// glTF specification a GLB buffer 0 must not have a `uri` (its data is
/// the BIN chunk); Phase 1 behavior is preserved (the BIN chunk wins)
/// and the ignored `uri` is now reported instead of silently dropped.
fn note_glb_buffer_uri(root: &Map<String, Value>, diagnostics: &mut Vec<String>) {
    let Some(buffers) = root.get("buffers").and_then(Value::as_array) else {
        return;
    };
    let Some(first) = buffers.first().and_then(Value::as_object) else {
        return;
    };
    if let Some(uri) = first.get("uri").and_then(Value::as_str) {
        diagnostics.push(format!(
            "buffer 0 declares uri \"{uri}\" inside a GLB container; uri ignored and BIN chunk used"
        ));
    }
}

/// Reads a little-endian `u32` at `offset`, or `None` when out of range.
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let chunk = bytes.get(offset..end)?;
    let array: [u8; 4] = chunk.try_into().ok()?;
    Some(u32::from_le_bytes(array))
}

/// Reads an `f32` from an accessor element slice at `offset`.
fn f32_at(bytes: &[u8], offset: usize) -> Result<f32, ImportError> {
    let end = offset
        .checked_add(4)
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))?;
    let chunk = bytes
        .get(offset..end)
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))?;
    let array: [u8; 4] = chunk
        .try_into()
        .map_err(|_| ImportError::InvalidAccessor("accessor element too small"))?;
    Ok(f32::from_le_bytes(array))
}

/// Reads a `u16` from an accessor element slice at `offset`.
fn u16_at(bytes: &[u8], offset: usize) -> Result<u16, ImportError> {
    let end = offset
        .checked_add(2)
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))?;
    let chunk = bytes
        .get(offset..end)
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))?;
    let array: [u8; 2] = chunk
        .try_into()
        .map_err(|_| ImportError::InvalidAccessor("accessor element too small"))?;
    Ok(u16::from_le_bytes(array))
}

/// Reads a `u32` from an accessor element slice at `offset`.
fn u32_at(bytes: &[u8], offset: usize) -> Result<u32, ImportError> {
    let end = offset
        .checked_add(4)
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))?;
    let chunk = bytes
        .get(offset..end)
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))?;
    let array: [u8; 4] = chunk
        .try_into()
        .map_err(|_| ImportError::InvalidAccessor("accessor element too small"))?;
    Ok(u32::from_le_bytes(array))
}

/// Splits a GLB buffer into its JSON chunk bytes and optional BIN chunk.
///
/// The header's total length must equal `bytes.len()` exactly. Chunk extents
/// are checked and must lie within the input.
fn parse_glb_container(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>), ImportError> {
    if bytes.len() < HEADER_LEN {
        return Err(ImportError::Truncated {
            expected: HEADER_LEN,
            actual: bytes.len(),
        });
    }
    let truncated_header = || ImportError::Truncated {
        expected: HEADER_LEN,
        actual: bytes.len(),
    };
    let magic = read_u32_le(bytes, 0).ok_or_else(truncated_header)?;
    if magic != GLB_MAGIC {
        return Err(ImportError::BadMagic);
    }
    let version = read_u32_le(bytes, 4).ok_or_else(truncated_header)?;
    if version != GLB_VERSION {
        return Err(ImportError::UnsupportedVersion(version));
    }
    let total_length = usize::try_from(read_u32_le(bytes, 8).ok_or_else(truncated_header)?)
        .map_err(|_| truncated_header())?;
    if total_length != bytes.len() {
        return Err(ImportError::Truncated {
            expected: total_length,
            actual: bytes.len(),
        });
    }

    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    let mut offset = HEADER_LEN;
    let mut first_chunk = true;
    while offset < bytes.len() {
        let header_end = offset
            .checked_add(CHUNK_HEADER_LEN)
            .ok_or(ImportError::Truncated {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
        if header_end > bytes.len() {
            return Err(ImportError::Truncated {
                expected: header_end,
                actual: bytes.len(),
            });
        }
        let chunk_length_word = read_u32_le(bytes, offset).ok_or(ImportError::Truncated {
            expected: header_end,
            actual: bytes.len(),
        })?;
        let chunk_length =
            usize::try_from(chunk_length_word).map_err(|_| ImportError::Truncated {
                expected: header_end,
                actual: bytes.len(),
            })?;
        let chunk_type = read_u32_le(bytes, offset + 4).ok_or(ImportError::Truncated {
            expected: header_end,
            actual: bytes.len(),
        })?;
        let data_start = header_end;
        let data_end = data_start
            .checked_add(chunk_length)
            .ok_or(ImportError::Truncated {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
        if data_end > bytes.len() {
            return Err(ImportError::Truncated {
                expected: data_end,
                actual: bytes.len(),
            });
        }
        let data = bytes
            .get(data_start..data_end)
            .ok_or(ImportError::Truncated {
                expected: data_end,
                actual: bytes.len(),
            })?;
        if first_chunk && chunk_type != CHUNK_JSON {
            return Err(ImportError::MissingChunk("JSON"));
        }
        match chunk_type {
            CHUNK_JSON => {
                if json_chunk.is_some() {
                    return Err(ImportError::InvalidJson("duplicate JSON chunk".to_owned()));
                }
                json_chunk = Some(data);
            }
            CHUNK_BIN => {
                // At most one BIN chunk is meaningful; the first one wins.
                if bin_chunk.is_none() {
                    bin_chunk = Some(data);
                }
            }
            _ => {
                // Unknown chunks are ignored, per the GLB specification.
            }
        }
        first_chunk = false;
        offset = data_end;
    }

    let json_bytes = json_chunk.ok_or(ImportError::MissingChunk("JSON"))?;
    Ok((json_bytes, bin_chunk))
}

/// Rejects files whose `extensionsRequired` lists any extension (Phase 1
/// has no extension importers), naming the first required extension.
fn reject_required_extensions(root: &Map<String, Value>) -> Result<(), ImportError> {
    let Some(required) = root.get("extensionsRequired") else {
        return Ok(());
    };
    let Some(list) = required.as_array() else {
        return Err(ImportError::InvalidJson(
            "extensionsRequired must be an array".to_owned(),
        ));
    };
    if let Some(first) = list.first() {
        let Some(name) = first.as_str() else {
            return Err(ImportError::InvalidJson(
                "extensionsRequired[0] must be a string".to_owned(),
            ));
        };
        return Err(ImportError::UnsupportedRequiredExtension(name.to_owned()));
    }
    Ok(())
}

/// Notes `extensionsUsed` (valid only as a diagnostic in Phase 1, since no
/// extension data is interpreted yet).
fn note_extensions_used(root: &Map<String, Value>, diagnostics: &mut Vec<String>) {
    let Some(used) = root.get("extensionsUsed") else {
        return;
    };
    match used.as_array() {
        Some(list) if !list.is_empty() => {
            let names: Vec<&str> = list.iter().filter_map(Value::as_str).collect();
            if names.is_empty() {
                diagnostics.push(
                    "extensionsUsed is present but lists no string names; ignored in Phase 1"
                        .to_owned(),
                );
            } else {
                diagnostics.push(format!(
                    "extensionsUsed ignored in Phase 1 (no extension importers yet): {}",
                    names.join(", ")
                ));
            }
        }
        Some(_) => {}
        None => diagnostics.push("extensionsUsed is not an array; ignored in Phase 1".to_owned()),
    }
}

/// Notes top-level feature arrays that Phase 1 does not import.
///
/// `images` is handled per source: GLB keeps the Phase 1 wording, while
/// external glTF gets the Phase 2 diagnostic (and its files are never
/// read — this function only ever looks at the JSON value).
fn note_unsupported_top_level(
    root: &Map<String, Value>,
    diagnostics: &mut Vec<String>,
    source: JsonSource,
) {
    for (key, label) in [
        ("animations", "animations"),
        ("skins", "skins"),
        ("cameras", "cameras"),
        ("textures", "textures"),
    ] {
        if let Some(items) = root.get(key).and_then(Value::as_array)
            && !items.is_empty()
        {
            diagnostics.push(format!(
                "{label} are not imported in Phase 1 ({} present)",
                items.len()
            ));
        }
    }
    match source {
        JsonSource::Glb => {
            if let Some(items) = root.get("images").and_then(Value::as_array)
                && !items.is_empty()
            {
                diagnostics.push(format!(
                    "images are not imported in Phase 1 ({} present)",
                    items.len()
                ));
            }
        }
        JsonSource::ExternalGltf => {
            if root.contains_key("images") {
                let count = root
                    .get("images")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                diagnostics.push(format!(
                    "external images not imported in Phase 2 slice ({count} present); image files were not read"
                ));
            }
        }
    }
}

/// `usize` value of a JSON non-negative integer, if it is one and fits.
fn json_usize(value: &Value) -> Option<usize> {
    let raw = value.as_u64()?;
    usize::try_from(raw).ok()
}

/// `u32` value of a JSON non-negative integer, if it is one and fits.
fn json_u32(value: &Value) -> Option<u32> {
    let raw = value.as_u64()?;
    u32::try_from(raw).ok()
}

/// Parses a fixed-size array of finite JSON numbers into `[f32; N]`.
#[allow(clippy::cast_possible_truncation)]
fn json_f32_array<const N: usize>(value: &Value) -> Option<[f32; N]> {
    let items = value.as_array()?;
    if items.len() != N {
        return None;
    }
    let mut out = [0.0_f32; N];
    for (slot, item) in out.iter_mut().zip(items) {
        let narrowed = item.as_f64()? as f32;
        if !narrowed.is_finite() {
            return None;
        }
        *slot = narrowed;
    }
    Some(out)
}

/// A parsed `bufferViews[i]` definition.
struct BufferViewDef {
    buffer: usize,
    offset: usize,
    length: usize,
    stride: Option<usize>,
}

/// The buffer slices available to the shared JSON importer, plus whether
/// they come from a GLB container. GLB passes at most one slice (the BIN
/// chunk as buffer 0, or none when the chunk is absent) and keeps its
/// Phase 1 errors; external glTF passes one slice per declared buffer.
struct BufferSet<'a> {
    slices: &'a [&'a [u8]],
    glb_single_bin: bool,
}

impl<'a> BufferSet<'a> {
    /// Resolves a `bufferViews[i].buffer` index to its bytes.
    ///
    /// GLB semantics are preserved exactly: a missing BIN chunk accessed
    /// as buffer 0 is `MissingChunk("BIN")`, and any other buffer index
    /// in a GLB is the Phase 1 `InvalidAccessor`("only buffer 0 …").
    /// External glTF instead reports an out-of-range index generically.
    fn slice_for(&self, buffer: usize) -> Result<&'a [u8], ImportError> {
        match self.slices.get(buffer) {
            Some(data) => Ok(data),
            None if self.glb_single_bin && buffer == 0 => Err(ImportError::MissingChunk("BIN")),
            None if self.glb_single_bin => Err(ImportError::InvalidAccessor(
                "only buffer 0 (the GLB BIN chunk) is supported",
            )),
            None => Err(ImportError::InvalidAccessor(
                "bufferView buffer index out of bounds",
            )),
        }
    }
}

/// A parsed `accessors[i]` definition.
struct AccessorDef {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    ty: String,
}

/// Validated layout of an accessor's elements inside the BIN chunk.
struct AccessorLayout {
    view_offset: usize,
    accessor_offset: usize,
    stride: usize,
    element_size: usize,
    count: usize,
}

/// Byte size of one component for a supported `componentType`.
fn component_size(component_type: u32) -> Result<usize, ImportError> {
    match component_type {
        COMPONENT_U16 => Ok(2),
        COMPONENT_U32 | COMPONENT_F32 => Ok(4),
        other => Err(ImportError::UnsupportedComponentType(other)),
    }
}

/// Component count for an accessor `type` string supported in Phase 1.
fn components_for_type(ty: &str) -> Result<usize, ImportError> {
    match ty {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        _ => Err(ImportError::InvalidAccessor("unsupported accessor type")),
    }
}

/// Static explanation for an accessor-type mismatch against an expectation.
fn expected_type_message(expected: &'static str) -> &'static str {
    match expected {
        "VEC3" => "expected VEC3 accessor",
        "SCALAR" => "expected SCALAR accessor",
        _ => "unexpected accessor type",
    }
}

fn get_buffer_view(
    root: &Map<String, Value>,
    buffer_view_index: usize,
) -> Result<BufferViewDef, ImportError> {
    let views =
        root.get("bufferViews")
            .and_then(Value::as_array)
            .ok_or(ImportError::InvalidAccessor(
                "bufferView index out of bounds",
            ))?;
    let view = views
        .get(buffer_view_index)
        .ok_or(ImportError::InvalidAccessor(
            "bufferView index out of bounds",
        ))?;
    let Some(view_obj) = view.as_object() else {
        return Err(ImportError::InvalidAccessor("bufferView must be an object"));
    };
    let buffer = match view_obj.get("buffer") {
        None => 0,
        Some(value) => json_usize(value).ok_or(ImportError::InvalidAccessor(
            "bufferView buffer must be a non-negative integer",
        ))?,
    };
    // The buffer index itself is resolved by BufferSet::slice_for, which
    // owns the GLB-vs-external error policy for unsupported indices.
    let byte_offset = match view_obj.get("byteOffset") {
        None => 0,
        Some(value) => json_usize(value).ok_or(ImportError::InvalidAccessor(
            "bufferView byteOffset must be a non-negative integer",
        ))?,
    };
    let byte_length =
        view_obj
            .get("byteLength")
            .and_then(json_usize)
            .ok_or(ImportError::InvalidAccessor(
                "bufferView missing byteLength",
            ))?;
    let byte_stride = match view_obj.get("byteStride") {
        None => None,
        Some(value) => Some(json_usize(value).ok_or(ImportError::InvalidAccessor(
            "bufferView byteStride must be a non-negative integer",
        ))?),
    };
    Ok(BufferViewDef {
        buffer,
        offset: byte_offset,
        length: byte_length,
        stride: byte_stride,
    })
}

fn get_accessor(root: &Map<String, Value>, index: usize) -> Result<AccessorDef, ImportError> {
    let accessors = root
        .get("accessors")
        .and_then(Value::as_array)
        .ok_or(ImportError::InvalidAccessor("accessor index out of bounds"))?;
    let accessor = accessors
        .get(index)
        .ok_or(ImportError::InvalidAccessor("accessor index out of bounds"))?;
    let Some(accessor_obj) = accessor.as_object() else {
        return Err(ImportError::InvalidAccessor("accessor must be an object"));
    };
    if accessor_obj.contains_key("sparse") {
        return Err(ImportError::InvalidAccessor(
            "sparse accessors are unsupported",
        ));
    }
    let buffer_view = match accessor_obj.get("bufferView") {
        None => None,
        Some(value) => Some(json_usize(value).ok_or(ImportError::InvalidAccessor(
            "accessor bufferView must be a non-negative integer",
        ))?),
    };
    let byte_offset = match accessor_obj.get("byteOffset") {
        None => 0,
        Some(value) => json_usize(value).ok_or(ImportError::InvalidAccessor(
            "accessor byteOffset must be a non-negative integer",
        ))?,
    };
    let component_type = accessor_obj.get("componentType").and_then(json_u32).ok_or(
        ImportError::InvalidAccessor("accessor missing componentType"),
    )?;
    let count = accessor_obj
        .get("count")
        .and_then(json_usize)
        .ok_or(ImportError::InvalidAccessor("accessor missing count"))?;
    let ty = accessor_obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or(ImportError::InvalidAccessor("accessor missing type"))?
        .to_owned();
    Ok(AccessorDef {
        buffer_view,
        byte_offset,
        component_type,
        count,
        ty,
    })
}

/// Parses and fully bounds-checks an accessor against its bufferView and
/// the buffer it references, returning everything needed to read its
/// elements (including the buffer bytes themselves).
fn resolve_accessor<'a>(
    root: &Map<String, Value>,
    buffers: &BufferSet<'a>,
    accessor_index: usize,
    expected_type: &'static str,
) -> Result<(AccessorDef, AccessorLayout, &'a [u8]), ImportError> {
    let accessor = get_accessor(root, accessor_index)?;
    let components = components_for_type(&accessor.ty)?;
    if accessor.ty != expected_type {
        return Err(ImportError::InvalidAccessor(expected_type_message(
            expected_type,
        )));
    }
    let element_size = component_size(accessor.component_type)?
        .checked_mul(components)
        .ok_or(ImportError::InvalidAccessor(
            "accessor element size overflow",
        ))?;
    let buffer_view_index = accessor
        .buffer_view
        .ok_or(ImportError::InvalidAccessor("accessor missing bufferView"))?;
    let view = get_buffer_view(root, buffer_view_index)?;
    let bin_data = buffers.slice_for(view.buffer)?;

    // bufferView extent within its buffer.
    let view_end = view
        .offset
        .checked_add(view.length)
        .ok_or(ImportError::InvalidAccessor("bufferView extent overflow"))?;
    if view_end > bin_data.len() {
        return Err(ImportError::AccessorOutOfBounds {
            accessor: accessor_index,
            offset: view.offset,
            needed: view.length,
            available: bin_data.len().saturating_sub(view.offset),
        });
    }

    let stride = match view.stride {
        None | Some(0) => element_size,
        Some(raw) if raw < element_size => {
            return Err(ImportError::InvalidAccessor(
                "bufferView byteStride is smaller than the accessor element size",
            ));
        }
        Some(raw) => raw,
    };

    // Accessor extent (from its own byteOffset) within the bufferView.
    let extent_from_accessor = if accessor.count == 0 {
        0
    } else {
        let last_start = (accessor.count - 1)
            .checked_mul(stride)
            .ok_or(ImportError::InvalidAccessor("accessor extent overflow"))?;
        last_start
            .checked_add(element_size)
            .ok_or(ImportError::InvalidAccessor("accessor extent overflow"))?
    };
    let extent_in_view = accessor
        .byte_offset
        .checked_add(extent_from_accessor)
        .ok_or(ImportError::InvalidAccessor("accessor extent overflow"))?;
    if extent_in_view > view.length {
        return Err(ImportError::AccessorOutOfBounds {
            accessor: accessor_index,
            offset: accessor.byte_offset,
            needed: extent_from_accessor,
            available: view.length.saturating_sub(accessor.byte_offset),
        });
    }

    let layout = AccessorLayout {
        view_offset: view.offset,
        accessor_offset: accessor.byte_offset,
        stride,
        element_size,
        count: accessor.count,
    };
    Ok((accessor, layout, bin_data))
}

/// Returns the raw bytes of one accessor element.
fn element_slice<'a>(
    data: &'a [u8],
    layout: &AccessorLayout,
    element: usize,
    accessor_index: usize,
) -> Result<&'a [u8], ImportError> {
    let overflow = || ImportError::InvalidAccessor("accessor extent overflow");
    let start_in_view = layout
        .accessor_offset
        .checked_add(element.checked_mul(layout.stride).ok_or_else(overflow)?)
        .ok_or_else(overflow)?;
    let abs_start = layout
        .view_offset
        .checked_add(start_in_view)
        .ok_or_else(overflow)?;
    let abs_end = abs_start
        .checked_add(layout.element_size)
        .ok_or_else(overflow)?;
    data.get(abs_start..abs_end)
        .ok_or(ImportError::AccessorOutOfBounds {
            accessor: accessor_index,
            offset: abs_start,
            needed: layout.element_size,
            available: data.len().saturating_sub(abs_start),
        })
}

/// Reads a `VEC3`/`f32` accessor (positions or normals), requiring every
/// component to be finite.
fn read_vec3_f32(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
    non_finite_message: &'static str,
) -> Result<Vec<[f32; 3]>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "VEC3")?;
    if accessor.component_type != COMPONENT_F32 {
        return Err(ImportError::InvalidAccessor(
            "expected componentType 5126 (f32) for vec3 accessor",
        ));
    }
    let mut out = Vec::with_capacity(layout.count);
    for element in 0..layout.count {
        let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
        let point = [f32_at(bytes, 0)?, f32_at(bytes, 4)?, f32_at(bytes, 8)?];
        if !point.iter().all(|component| component.is_finite()) {
            return Err(ImportError::InvalidAccessor(non_finite_message));
        }
        out.push(point);
    }
    Ok(out)
}

/// Reads a `SCALAR` index accessor (`u16` widened to `u32`, or `u32`).
fn read_indices(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
) -> Result<Vec<u32>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "SCALAR")?;
    let mut out = Vec::with_capacity(layout.count);
    match accessor.component_type {
        COMPONENT_U16 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push(u32::from(u16_at(bytes, 0)?));
            }
        }
        COMPONENT_U32 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push(u32_at(bytes, 0)?);
            }
        }
        _ => {
            // 5126 reaches here; all other types already failed in
            // resolve_accessor via component_size.
            return Err(ImportError::InvalidAccessor(
                "expected integer componentType for indices",
            ));
        }
    }
    Ok(out)
}

fn parse_materials(
    root: &Map<String, Value>,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<MaterialData>, ImportError> {
    let Some(materials_value) = root.get("materials") else {
        return Ok(Vec::new());
    };
    let Some(materials) = materials_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "materials must be an array".to_owned(),
        ));
    };
    let mut out = Vec::with_capacity(materials.len());
    for (index, entry) in materials.iter().enumerate() {
        let Some(material_obj) = entry.as_object() else {
            diagnostics.push(format!(
                "material {index} is not an object; using default material"
            ));
            out.push(MaterialData::default());
            continue;
        };
        let name = match material_obj.get("name") {
            None => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(_) => {
                diagnostics.push(format!(
                    "material {index} name is not a string; using empty name"
                ));
                String::new()
            }
        };
        let mut base_color_factor = MaterialData::default().base_color_factor;
        if let Some(pbr_value) = material_obj.get("pbrMetallicRoughness") {
            match pbr_value.as_object() {
                Some(pbr) => {
                    if let Some(factor_value) = pbr.get("baseColorFactor") {
                        let parsed = json_f32_array::<4>(factor_value).filter(|factor| {
                            factor
                                .iter()
                                .all(|component| (0.0..=1.0).contains(component))
                        });
                        match parsed {
                            Some(factor) => base_color_factor = factor,
                            None => diagnostics.push(format!(
                                "material {index} baseColorFactor is malformed; using default white"
                            )),
                        }
                    }
                }
                None => diagnostics.push(format!(
                    "material {index} pbrMetallicRoughness is not an object; using default white"
                )),
            }
        }
        out.push(MaterialData {
            name,
            base_color_factor,
            base_color_texture: None,
        });
    }
    Ok(out)
}

/// Notes morph targets, unsupported mode, and material-index problems for
/// one primitive. Returns `false` when the primitive must be skipped
/// (unsupported mode); morph/material problems are diagnostics only.
fn primitive_is_usable_triangle(
    primitive: &Map<String, Value>,
    material_count: usize,
    mesh_index: usize,
    primitive_index: usize,
    diagnostics: &mut Vec<String>,
) -> Result<bool, ImportError> {
    if let Some(targets) = primitive.get("targets").and_then(Value::as_array)
        && !targets.is_empty()
    {
        diagnostics.push(format!(
            "mesh {mesh_index} primitive {primitive_index}: morph targets are not imported in Phase 1"
        ));
    }
    let mode = match primitive.get("mode") {
        None => MODE_TRIANGLES,
        Some(value) => value.as_u64().ok_or_else(|| {
            ImportError::InvalidJson(format!(
                "mesh {mesh_index} primitive {primitive_index} mode must be a non-negative integer"
            ))
        })?,
    };
    if mode != MODE_TRIANGLES {
        diagnostics.push(format!(
            "mesh {mesh_index} primitive {primitive_index}: unsupported mode {mode} skipped; only triangles (mode 4) are imported in Phase 1"
        ));
        return Ok(false);
    }
    if let Some(material_value) = primitive.get("material") {
        match json_usize(material_value) {
            Some(material_index) if material_index >= material_count => {
                diagnostics.push(format!(
                    "mesh {mesh_index} primitive {primitive_index}: material index {material_index} out of bounds; material association ignored"
                ));
            }
            Some(_) => {}
            None => diagnostics.push(format!(
                "mesh {mesh_index} primitive {primitive_index}: material must be a non-negative integer; material association ignored"
            )),
        }
    }
    Ok(true)
}

/// Reads the NORMAL attribute of a primitive, substituting zero normals
/// (with a `missing normals` diagnostic) when it is absent.
fn read_primitive_normals(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    attributes: &Map<String, Value>,
    position_count: usize,
    mesh_index: usize,
    primitive_index: usize,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<[f32; 3]>, ImportError> {
    match attributes.get("NORMAL") {
        None => {
            diagnostics.push(format!(
                "mesh {mesh_index} primitive {primitive_index}: missing normals; using zero normals"
            ));
            Ok(vec![[0.0, 0.0, 0.0]; position_count])
        }
        Some(normal_value) => {
            let normal_accessor = json_usize(normal_value).ok_or_else(|| {
                ImportError::InvalidJson(format!(
                    "mesh {mesh_index} primitive {primitive_index} NORMAL must be a non-negative integer"
                ))
            })?;
            let read = read_vec3_f32(root, buffers, normal_accessor, "non-finite normal")?;
            if read.len() != position_count {
                return Err(ImportError::InvalidAccessor(
                    "normal count does not match position count",
                ));
            }
            Ok(read)
        }
    }
}

/// Geometry read from one triangle primitive.
struct PrimitiveGeometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

/// Reads and validates one triangle primitive's positions, normals, and
/// indices. Returns `None` for an empty primitive (already diagnosed).
fn read_primitive_geometry(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    primitive: &Map<String, Value>,
    mesh_index: usize,
    primitive_index: usize,
    diagnostics: &mut Vec<String>,
) -> Result<Option<PrimitiveGeometry>, ImportError> {
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or(ImportError::InvalidAccessor("primitive missing attributes"))?;
    let position_value = attributes
        .get("POSITION")
        .ok_or(ImportError::InvalidAccessor("missing POSITION attribute"))?;
    let position_accessor = json_usize(position_value).ok_or_else(|| {
        ImportError::InvalidJson(format!(
            "mesh {mesh_index} primitive {primitive_index} POSITION must be a non-negative integer"
        ))
    })?;
    let positions = read_vec3_f32(root, buffers, position_accessor, "non-finite position")?;
    let normals = read_primitive_normals(
        root,
        buffers,
        attributes,
        positions.len(),
        mesh_index,
        primitive_index,
        diagnostics,
    )?;
    let indices_value = primitive
        .get("indices")
        .ok_or(ImportError::InvalidAccessor(
            "missing indices for triangle primitive",
        ))?;
    let indices_accessor = json_usize(indices_value).ok_or_else(|| {
        ImportError::InvalidJson(format!(
            "mesh {mesh_index} primitive {primitive_index} indices must be a non-negative integer"
        ))
    })?;
    let primitive_indices = read_indices(root, buffers, indices_accessor)?;
    if primitive_indices.len() % 3 != 0 {
        return Err(ImportError::InvalidAccessor(
            "index count is not a multiple of 3",
        ));
    }
    // Compare in u32 space: a position count above u32::MAX cannot be
    // exceeded by any u32 index, so nothing is out of range then.
    let index_out_of_range = match u32::try_from(positions.len()) {
        Ok(limit) => primitive_indices.iter().any(|&index| index >= limit),
        Err(_) => false,
    };
    if index_out_of_range {
        return Err(ImportError::InvalidAccessor(
            "index out of range for position count",
        ));
    }
    if positions.is_empty() {
        diagnostics.push(format!(
            "mesh {mesh_index} primitive {primitive_index}: empty primitive skipped"
        ));
        return Ok(None);
    }
    Ok(Some(PrimitiveGeometry {
        positions,
        normals,
        indices: primitive_indices,
    }))
}

/// Parses meshes, merging each mesh's usable triangle primitives, and
/// returns the canonical meshes plus a source-index → canonical-index map
/// (`None` for omitted meshes).
fn parse_meshes(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    material_count: usize,
    diagnostics: &mut Vec<String>,
) -> Result<(Vec<MeshData>, Vec<Option<usize>>), ImportError> {
    let Some(meshes_value) = root.get("meshes") else {
        return Ok((Vec::new(), Vec::new()));
    };
    let Some(meshes) = meshes_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "meshes must be an array".to_owned(),
        ));
    };
    let mut canonical: Vec<MeshData> = Vec::new();
    let mut mesh_map: Vec<Option<usize>> = Vec::with_capacity(meshes.len());

    for (mesh_index, entry) in meshes.iter().enumerate() {
        let Some(mesh_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "mesh {mesh_index} must be an object"
            )));
        };
        match parse_one_mesh(
            root,
            buffers,
            material_count,
            mesh_index,
            mesh_obj,
            diagnostics,
        )? {
            Some(mesh) => {
                mesh_map.push(Some(canonical.len()));
                canonical.push(mesh);
            }
            None => mesh_map.push(None),
        }
    }

    Ok((canonical, mesh_map))
}

/// Parses one source mesh into a canonical mesh, or `None` when the mesh
/// is omitted because it has no usable triangle primitives.
fn parse_one_mesh(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    material_count: usize,
    mesh_index: usize,
    mesh_obj: &Map<String, Value>,
    diagnostics: &mut Vec<String>,
) -> Result<Option<MeshData>, ImportError> {
    let name = match mesh_obj.get("name") {
        None => format!("mesh{mesh_index}"),
        Some(Value::String(text)) => text.clone(),
        Some(_) => {
            diagnostics.push(format!(
                "mesh {mesh_index} name is not a string; using default name"
            ));
            format!("mesh{mesh_index}")
        }
    };
    let Some(primitives_value) = mesh_obj.get("primitives") else {
        diagnostics.push(format!(
            "mesh {mesh_index} omitted: no usable primitives (no primitives array)"
        ));
        return Ok(None);
    };
    let Some(primitives) = primitives_value.as_array() else {
        return Err(ImportError::InvalidJson(format!(
            "mesh {mesh_index} primitives must be an array"
        )));
    };
    if primitives.is_empty() {
        diagnostics.push(format!(
            "mesh {mesh_index} omitted: no usable primitives (empty primitives array)"
        ));
        return Ok(None);
    }

    let mut merged_positions: Vec<[f32; 3]> = Vec::new();
    let mut merged_normals: Vec<[f32; 3]> = Vec::new();
    let mut merged_indices: Vec<u32> = Vec::new();
    let mut usable_primitives = 0_usize;

    for (primitive_index, primitive_value) in primitives.iter().enumerate() {
        let Some(primitive) = primitive_value.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "mesh {mesh_index} primitive {primitive_index} must be an object"
            )));
        };
        let usable = primitive_is_usable_triangle(
            primitive,
            material_count,
            mesh_index,
            primitive_index,
            diagnostics,
        )?;
        if !usable {
            continue;
        }

        let Some(PrimitiveGeometry {
            positions,
            normals,
            indices: primitive_indices,
        }) = read_primitive_geometry(
            root,
            buffers,
            primitive,
            mesh_index,
            primitive_index,
            diagnostics,
        )?
        else {
            continue;
        };

        let base = u32::try_from(merged_positions.len())
            .map_err(|_| ImportError::InvalidAccessor("merged vertex count exceeds u32"))?;
        merged_positions.extend_from_slice(&positions);
        merged_normals.extend_from_slice(&normals);
        for local_index in primitive_indices {
            let rebased = base
                .checked_add(local_index)
                .ok_or(ImportError::InvalidAccessor(
                    "merged vertex count exceeds u32",
                ))?;
            merged_indices.push(rebased);
        }
        usable_primitives += 1;
    }

    if usable_primitives == 0 {
        diagnostics.push(format!("mesh {mesh_index} omitted: no usable primitives"));
        return Ok(None);
    }
    if usable_primitives > 1 {
        diagnostics.push(format!(
                "mesh {mesh_index}: {usable_primitives} usable primitives merged into a single canonical mesh"
            ));
    }
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&merged_positions);
    Ok(Some(MeshData {
        name,
        positions: merged_positions,
        normals: merged_normals,
        indices: merged_indices,
        bounds_min,
        bounds_max,
        uvs: Vec::new(),
        material: None,
    }))
}

fn parse_nodes(
    root: &Map<String, Value>,
    mesh_map: &[Option<usize>],
    diagnostics: &mut Vec<String>,
) -> Result<Vec<NodeData>, ImportError> {
    let Some(nodes_value) = root.get("nodes") else {
        return Ok(Vec::new());
    };
    let Some(nodes) = nodes_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "nodes must be an array".to_owned(),
        ));
    };
    let node_count = nodes.len();
    let mut out = Vec::with_capacity(node_count);

    for (node_index, entry) in nodes.iter().enumerate() {
        let Some(node_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "node {node_index} must be an object"
            )));
        };
        let name = match node_obj.get("name") {
            None => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(_) => {
                diagnostics.push(format!(
                    "node {node_index} name is not a string; using empty name"
                ));
                String::new()
            }
        };
        if node_obj.contains_key("matrix") {
            diagnostics.push(format!(
                "node {node_index}: matrix transform is not imported in Phase 1; using TRS fields"
            ));
        }
        let translation = parse_node_vec3(node_obj, "translation", [0.0, 0.0, 0.0], node_index)?;
        let rotation_xyzw =
            parse_node_vec4(node_obj, "rotation", [0.0, 0.0, 0.0, 1.0], node_index)?;
        let scale = parse_node_vec3(node_obj, "scale", [1.0, 1.0, 1.0], node_index)?;

        let mesh = match node_obj.get("mesh") {
            None => None,
            Some(value) => {
                let source_index = json_usize(value).ok_or_else(|| {
                    ImportError::InvalidJson(format!(
                        "node {node_index} mesh must be a non-negative integer"
                    ))
                })?;
                match mesh_map.get(source_index).copied() {
                    Some(Some(canonical_index)) => Some(canonical_index),
                    Some(None) => {
                        diagnostics.push(format!(
                            "node {node_index} references omitted mesh {source_index}; mesh set to none"
                        ));
                        None
                    }
                    None => {
                        return Err(ImportError::InvalidJson(format!(
                            "node {node_index} mesh index {source_index} out of bounds"
                        )));
                    }
                }
            }
        };

        let children = match node_obj.get("children") {
            None => Vec::new(),
            Some(value) => {
                let Some(child_values) = value.as_array() else {
                    return Err(ImportError::InvalidJson(format!(
                        "node {node_index} children must be an array"
                    )));
                };
                let mut parsed = Vec::with_capacity(child_values.len());
                for child_value in child_values {
                    let child = json_usize(child_value).ok_or_else(|| {
                        ImportError::InvalidJson(format!(
                            "node {node_index} child must be a non-negative integer"
                        ))
                    })?;
                    if child >= node_count {
                        return Err(ImportError::InvalidJson(format!(
                            "node {node_index} child index {child} out of bounds"
                        )));
                    }
                    parsed.push(child);
                }
                parsed
            }
        };

        out.push(NodeData {
            name,
            translation,
            rotation_xyzw,
            scale,
            mesh,
            children,
        });
    }
    Ok(out)
}

fn parse_node_vec3(
    node: &Map<String, Value>,
    key: &str,
    default: [f32; 3],
    node_index: usize,
) -> Result<[f32; 3], ImportError> {
    match node.get(key) {
        None => Ok(default),
        Some(value) => json_f32_array::<3>(value).ok_or_else(|| {
            ImportError::InvalidJson(format!(
                "node {node_index} {key} must be an array of 3 finite numbers"
            ))
        }),
    }
}

fn parse_node_vec4(
    node: &Map<String, Value>,
    key: &str,
    default: [f32; 4],
    node_index: usize,
) -> Result<[f32; 4], ImportError> {
    match node.get(key) {
        None => Ok(default),
        Some(value) => json_f32_array::<4>(value).ok_or_else(|| {
            ImportError::InvalidJson(format!(
                "node {node_index} {key} must be an array of 4 finite numbers"
            ))
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_u32_le_bounds() {
        let bytes = [0x67, 0x6C, 0x54, 0x46, 1, 0, 0, 0];
        assert_eq!(read_u32_le(&bytes, 0), Some(0x4654_6C67));
        assert_eq!(read_u32_le(&bytes, 4), Some(1));
        assert_eq!(read_u32_le(&bytes, 5), None);
        assert_eq!(read_u32_le(&bytes, 100), None);
        assert_eq!(read_u32_le(&[], 0), None);
    }

    #[test]
    fn component_size_support_matrix() {
        assert_eq!(component_size(5126).ok(), Some(4));
        assert_eq!(component_size(5125).ok(), Some(4));
        assert_eq!(component_size(5123).ok(), Some(2));
        assert_eq!(
            component_size(5121),
            Err(ImportError::UnsupportedComponentType(5121))
        );
        assert_eq!(
            component_size(5120),
            Err(ImportError::UnsupportedComponentType(5120))
        );
    }

    #[test]
    fn components_for_supported_types() {
        assert_eq!(components_for_type("SCALAR").ok(), Some(1));
        assert_eq!(components_for_type("VEC3").ok(), Some(3));
        assert_eq!(
            components_for_type("MAT4"),
            Err(ImportError::InvalidAccessor("unsupported accessor type"))
        );
    }

    #[test]
    fn element_readers_reject_short_slices() {
        assert_eq!(
            f32_at(&[0, 0], 0),
            Err(ImportError::InvalidAccessor("accessor element too small"))
        );
        assert_eq!(u16_at(&[1, 0], 0).ok(), Some(1));
        assert_eq!(u32_at(&[2, 0, 0, 0], 0).ok(), Some(2));
    }
}
