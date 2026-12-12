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
//!   | 5126 (`f32`)    | float       | `VEC3` positions/normals, `VEC2` `TEXCOORD_0`, `VEC4` `WEIGHTS_0`, `MAT4` inverse bind matrices, animation times (`SCALAR`), translation/scale (`VEC3`), rotation (`VEC4`), weights (`SCALAR`) |
//!   | 5125 (`u32`)    | unsigned int| `SCALAR` indices         |
//!   | 5123 (`u16`)    | unsigned short| `SCALAR` indices (widened); `VEC4` `JOINTS_0` (widened, non-normalized); normalized `VEC2` `TEXCOORD_0` / `VEC4` `WEIGHTS_0` (÷65535) |
//!   | 5121 (`u8`)     | unsigned byte | `VEC4` `JOINTS_0` (widened, non-normalized); normalized `VEC2` `TEXCOORD_0` / `VEC4` `WEIGHTS_0` (÷255) |
//!   | anything else   | —           | `UnsupportedComponentType` |
//!
//! glTF defines integer `TEXCOORD_0` accessors (`5121`/`5123`) as
//! normalized: the stored integer is divided by the component maximum
//! (255 / 65535) to yield the float UV, matching the glTF accessor
//! normalization rules. This importer applies that conversion for
//! `TEXCOORD_0` regardless of the accessor's `normalized` flag and
//! rejects any other component type for UVs with
//! [`ImportError::UnsupportedComponentType`].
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
//!   `TEXCOORD_0` (when present) fills `MeshData::uvs` (ADR-0005), with the
//!   same re-basing as positions/normals when primitives merge; a merged
//!   primitive without `TEXCOORD_0` contributes `[0.0, 0.0]` UVs plus one
//!   aggregate diagnostic per mesh, and `uvs` stays empty when no usable
//!   primitive has `TEXCOORD_0`. Primitive `material` indices are validated
//!   (diagnostic when malformed or out of bounds) and bound as
//!   `MeshData::material`: for merged primitives the FIRST usable
//!   primitive's validated material wins, and a later usable primitive
//!   carrying a different validated material adds a diagnostic.
//!   `JOINTS_0`/`WEIGHTS_0` must both be present or both absent per
//!   primitive (exactly one is a hard [`ImportError::InvalidAccessor`]);
//!   together they fill `MeshData::joint_indices`/`joint_weights` with the
//!   same merge re-basing as UVs (a merged primitive without them fills
//!   `[0, 0, 0, 0]` indices/weights plus one aggregate diagnostic, and both
//!   arrays stay empty when no usable primitive has `JOINTS_0`). See
//!   `read_primitive_skinning` for component/normalization rules.
//! * Nodes: name, TRS (with glTF defaults), mesh, skin, children. A node
//!   `matrix` is not imported (diagnostic; TRS fields are used instead).
//!   Node `skin` indices are validated against the parsed skin table
//!   (out of bounds is a hard error at node parse) and stored in
//!   `NodeData::skin`; the post-parse joint-range validation below reads
//!   that same field.
//! * Materials: name, `pbrMetallicRoughness.baseColorFactor`,
//!   `pbrMetallicRoughness.metallicFactor` / `roughnessFactor` (stored
//!   verbatim `f64`→`f32` when present and valid), and
//!   `pbrMetallicRoughness.baseColorTexture` (bound into
//!   `MaterialData::base_color_texture`); a present but malformed factor
//!   falls back to opaque white with a diagnostic. Metallic/roughness
//!   fill rule (PBR wiring slice): absent fields — and malformed fields
//!   (non-number, non-finite, or outside `0..=1`), each with a
//!   diagnostic — take the **glTF spec defaults `(1.0, 1.0)`**, *not*
//!   `MaterialData`'s canonical serde defaults `(0.0, 1.0)`: imported
//!   content keeps its glTF meaning, while hand-authored legacy
//!   `.dabiscene` JSON (which never passes through this importer) keeps
//!   the canonical dielectric-rough defaults via serde. See
//!   [`MaterialData`] docs in `dabi_asset_types`. A `baseColorTexture`
//!   index out of bounds is a diagnostic plus `None`; `texCoord != 0` is a
//!   diagnostic but the texture is still bound (only `TEXCOORD_0` UVs are
//!   imported in Phase 2).
//! * Textures (ADR-0005): `images`/`textures` are parsed before materials.
//!   A `bufferView` image's bytes are copied out of the referenced buffer
//!   (GLB BIN or an external buffer) as `Embedded`, using the JSON
//!   `mimeType` when present, else sniffing PNG (`89 50 4E 47`) / JPEG
//!   (`FF D8`) magic, else `None` plus a diagnostic. A `uri` image is
//!   recorded as `External` (never fetched or read) after the same URI
//!   safety validation as buffers ([`ImportError::UnsupportedImageUri`]
//!   on violation). `textures[i].source` selects the image;
//!   `color_space` is always `SRgb` for these glTF-sourced textures (see
//!   `parse_textures`). Sampler state is dropped with ONE aggregate
//!   diagnostic when any `textures[].sampler` is present.
//! * Animations (ADR-0005): `animations[]` are parsed into
//!   `CanonicalScene::animations` (glTF-shaped channels/samplers) after
//!   nodes, validating channel target nodes against the node table.
//!   Sampler times must be non-empty, finite, non-decreasing `f32`
//!   `SCALAR`s; outputs must be `f32` accessors matching the consuming
//!   channel path (`VEC3` translation/scale, `VEC4` rotation, `SCALAR`
//!   weights) with counts equal to the time count (`3×` for
//!   `CUBICSPLINE`, stored verbatim as in/value/out triples and not
//!   evaluated). All declared samplers are stored, even unreferenced
//!   ones (see `parse_animations` for the output-typing rules).
//!   Unknown interpolation/path strings, sampler or node indices out of
//!   bounds, count mismatches, non-finite values, and zero-length
//!   rotation keyframes are hard [`ImportError::InvalidAccessor`]
//!   errors. Channels with no target node, `weights` channels (morph
//!   targets are not imported), and duplicate `(node, path)` channels
//!   (first wins) are skipped with diagnostics. Non-unit (but non-zero)
//!   rotation keyframes are kept as-is with a diagnostic — never
//!   silently normalized.
//! * Skins (ADR-0005): `skins[]` are parsed into
//!   `CanonicalScene::skins` before nodes (joint/skeleton node indices
//!   validated against the JSON `nodes` array length), and after nodes
//!   every node carrying both `skin` and a canonical `mesh` is checked —
//!   in node order, first violation errors — for joint indices below the
//!   referencing skin's joint count. Inverse bind matrices are stored
//!   verbatim in glTF `MAT4` accessor order (column-major; absent accessor
//!   yields an identity matrix per joint, per glTF §5.28.1). Skinning is
//!   recorded, not executed. See `parse_skins` for the full rules.
//! * `cameras`, `lights`, and primitive morph `targets`, when present,
//!   are reported as diagnostics and not imported in Phase 1/2 (never
//!   silently dropped; spec §6.3).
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
//! * `images` are imported without ever reading image files: a `uri`
//!   image is recorded as `External` (validated with the same URI-safety
//!   rules as buffers; violations are hard
//!   [`ImportError::UnsupportedImageUri`] errors), while a `bufferView`
//!   image copies its bytes from an already-loaded external buffer exactly
//!   as from the GLB BIN chunk. `data:`-URI buffers and percent-encoded
//!   URIs (buffers and images alike) are unsupported hard errors, and a
//!   resolver abstraction for non-filesystem sources is future work —
//!   only filesystem paths are accepted here.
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
//! (wasm targets: the C sysroot is absent, so `import_fbx` returns
//! [`ImportError::InvalidAccessor`]`("fbx unsupported on wasm target")`
//! and cooked GLB/`.dabipak` content is the web path — ADR-0013.)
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
//!
//! # USD import (`.usda` subset slice)
//!
//! [`import_usda`] parses text USD (`.usda`) with a hand-written
//! tokenizer/recursive-descent parser (std only, no filesystem access)
//! into the same [`CanonicalScene`] / [`ImportReport`] shapes, and
//! [`import_usd`] is the sniffing byte entry point requiring the
//! `#usda` text header. Supported: nested `Xform`/`Scope`/`Mesh` prims
//! with `xformOp:translate`/`rotateXYZ`/`scale` transforms and mesh
//! `points`/`faceVertexCounts`/`faceVertexIndices` (+ optional vertex
//! `normals` and `primvars:st`), fan-triangulated like OBJ. Binary USD
//! (`.usd`/`.usdc` crates), materials/bindings, references, variants,
//! payloads, skinning, and animation are explicit v1 non-goals (typed
//! errors or aggregate diagnostics, never silent drops).
//! `UsdPreviewSurface` materials bound via inherited `material:binding`
//! are imported as canonical materials; other shading networks are not.
//! See the [`import_usda`] documentation for the exact rules; failures are
//! [`ImportError::InvalidUsd`].
//!
//! # STL import (ASCII + binary slice)
//!
//! [`import_stl`] parses ASCII and binary STL from raw bytes (std only,
//! no filesystem access) into the same [`CanonicalScene`] /
//! [`ImportReport`] shapes: one mesh (triangle soup — positions
//! duplicated per facet, facet normals per vertex, sequential indices)
//! plus one root node. Binary-vs-ASCII sniffing uses the binary size
//! equation (`84 + 50 * count == len`) first — a size match wins even
//! when the 80-byte header starts with `solid` — with an ASCII `solid`
//! parse as fallback. See the [`import_stl`] documentation for the
//! exact rules; failures are [`ImportError::InvalidStl`].
//!
//! # PLY import (ASCII + binary-little-endian slice)
//!
//! [`import_ply`] parses ASCII PLY 1.0 text, and [`import_ply_bytes`]
//! sniffs the header `format` line to also accept
//! `binary_little_endian` bodies (std only, no filesystem access).
//! Supported: the `vertex` element (`x`/`y`/`z`, optional `nx`/`ny`/`nz`,
//! optional `u`/`v` or `s`/`t`) and the `face` element's
//! `vertex_indices` list (fan-triangulated like OBJ), producing one
//! mesh plus one root node. Vertex colors are parsed and ignored
//! ([`MeshData`] has no vertex-color field); `binary_big_endian` is a
//! typed unsupported-format error. See the [`import_ply`]
//! documentation for the exact rules; failures are
//! [`ImportError::InvalidPly`].
//!
//! # XYZ point-cloud import (plain-text slice)
//!
//! [`import_xyz`] parses plain-text XYZ (one `x y z` point per line,
//! `#` comments and blank lines skipped; std only, no filesystem
//! access) into one index-less mesh named `points` plus one root
//! node: positions in file order, zero normals with the OBJ-policy
//! missing-normals diagnostic, empty UVs/indices, and bounds from
//! `compute_bounds`. Extra columns beyond `x y z` (rgb/intensity/…)
//! are ignored with one aggregate diagnostic (the PLY vertex-color
//! policy). The v1 renderer draws indexed triangles only, so an XYZ
//! cloud is importable/inspectable but not rendered as points in v1
//! (a `no faces found` diagnostic states this). See the [`import_xyz`]
//! documentation for the exact rules; failures are
//! [`ImportError::InvalidXyz`].
//!
//! # WAV import (audio slice, ADR-0011)
//!
//! [`import_wav`] parses a WAV (RIFF/WAVE) buffer's header with a
//! hand-rolled bounded chunk walk and returns a single canonical
//! [`dabi_asset_types::AudioData`] (encoded source bytes stored
//! verbatim, mime `"audio/wav"`, plus sample rate / channels /
//! duration derived from the `fmt `/`data` chunks). It is
//! header-only validation: samples are never decoded here (ADR-0011
//! Decision 5 — decode happens at runtime in `dabi_audio`), and
//! assembling a scene from the clip is the caller's job. See the
//! [`import_wav`] documentation for the exact rules; failures are
//! [`ImportError::InvalidWav`].
//!
//! # Coordinate convention
//!
//! Output follows the Dabi convention (RH, Y-up, `-Z` forward, meters).
//! glTF uses the same convention, so positions/transforms are copied without
//! axis conversion in this slice. OBJ coordinates are likewise copied as-is,
//! as are text-USD coordinates/transforms (USD is Y-up right-handed).
//! FBX coordinates/units are converted by the loader options described in
//! the FBX section above.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::{Component, Path, PathBuf};

use dabi_asset_types::{
    AnimChannel, AnimClip, AnimOutputs, AnimPath, AnimSampler, CanonicalScene, ColorSpace,
    Interpolation, MaterialData, MeshData, NodeData, SkinData, TextureData, TextureSource,
};
use serde_json::{Map, Value};
use thiserror::Error;

mod audio;
#[cfg(not(target_family = "wasm"))]
mod fbx;
mod obj;
mod ply;
mod stl;
mod usd;
mod xyz;

/// FBX importer stub for the wasm target (ADR-0013 cooked-content
/// slice): the `ufbx` C sources need a wasm C sysroot this toolchain
/// does not have, so on wasm `import_fbx` is a documented hard error
/// rather than a missing symbol. The web runtime loads cooked
/// `.dabipak`/GLB bytes (byte-based paths are unaffected); desktop
/// keeps the real `ufbx` implementation in `fbx.rs`.
#[cfg(target_family = "wasm")]
mod fbx {
    use crate::{ImportError, ImportOutcome};

    /// Scene name assigned to every FBX import (kept identical to
    /// the desktop `fbx` module so public paths do not move).
    pub const FBX_SCENE_NAME: &str = "fbx_import";

    /// Wasm stub: FBX import is unsupported on this target (no
    /// `ufbx` C sysroot — see the module docs above). Load cooked
    /// content instead.
    pub fn import_fbx(_bytes: &[u8]) -> Result<ImportOutcome, ImportError> {
        Err(ImportError::InvalidAccessor(
            "fbx unsupported on wasm target",
        ))
    }
}

pub use audio::import_wav;
pub use fbx::{FBX_SCENE_NAME, import_fbx};
pub use obj::{OBJ_SCENE_NAME, import_obj};
pub use ply::{PLY_SCENE_NAME, import_ply, import_ply_bytes};
pub use stl::{STL_SCENE_NAME, import_stl};
pub use usd::{USD_SCENE_NAME, import_usd, import_usda};
pub use xyz::{XYZ_SCENE_NAME, import_xyz};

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

const COMPONENT_U8: u32 = 5121;
const COMPONENT_U16: u32 = 5123;
const COMPONENT_U32: u32 = 5125;
const COMPONENT_F32: u32 = 5126;

const MODE_TRIANGLES: u64 = 4;

/// 4×4 identity matrix in glTF `MAT4` accessor order (column-major);
/// the default inverse bind matrix per joint when a skin declares no
/// `inverseBindMatrices` accessor (glTF §5.28.1).
const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Errors returned by [`import_glb`], [`import_gltf`], [`import_obj`],
/// [`import_fbx`], [`import_usda`]/[`import_usd`], [`import_wav`],
/// [`import_stl`], [`import_ply`]/[`import_ply_bytes`], and
/// [`import_xyz`].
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
    /// (5121 `u8` for normalized UVs only, 5123 `u16`, 5125 `u32`,
    /// 5126 `f32`).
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
    /// An external glTF image `uri` violates the same path/URI safety
    /// rules as buffer URIs (see [`ImportError::UnsupportedBufferUri`]):
    /// percent-encoding, backslashes, URI schemes (including `data:` and
    /// remote `://` URIs), Windows drive prefixes, absolute paths, or
    /// `..` components. Image URIs are only ever recorded, never fetched,
    /// but an unsafe one is still a hard error rather than a recorded
    /// escape path. This is the image analogue of
    /// [`ImportError::UnsupportedBufferUri`], with `image` being the
    /// `images[]` index (not a buffer index).
    #[error("unsupported image uri for image {image}: {uri} ({reason})")]
    UnsupportedImageUri {
        /// Index of the image whose `uri` was rejected.
        image: usize,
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
    /// A WAV (RIFF/WAVE) input failed header validation in
    /// [`import_wav`]: bad magic, a truncated chunk, a missing
    /// `fmt `/`data` chunk, an unsupported encoding (not PCM/float),
    /// a channel count outside `1..=8`, a zero sample rate, an
    /// unsupported bit depth, or inconsistent `block_align`/`byte_rate`.
    /// The payload is a dynamic detail string (it carries counts and
    /// extents such as the offending channel count, which a
    /// `&'static str` cannot), mirroring [`InvalidJson`](Self::InvalidJson).
    #[error("invalid WAV file: {0}")]
    InvalidWav(String),
    /// A text USD (`.usda`) input failed to parse in [`import_usda`] or
    /// [`import_usd`]: malformed/truncated constructs, out-of-range
    /// face or primvar indices, count mismatches, unsupported
    /// constructs (references/variants/payloads, unknown attributes,
    /// non-`vertex` interpolation, unsupported `xformOp:*`), or binary
    /// (non-`#usda`) bytes. Parse errors carry a `line N:` prefix in
    /// the payload; the binary-sniffing messages from [`import_usd`]
    /// say `unsupported binary USD`. The payload is a dynamic detail
    /// string (it carries line numbers and offending values, which a
    /// `&'static str` cannot), mirroring
    /// [`InvalidJson`](Self::InvalidJson).
    #[error("invalid USD: {0}")]
    InvalidUsd(String),
    /// An STL input failed to parse in [`import_stl`]: unrecognized
    /// (non-binary, non-ASCII) bytes, a truncated binary record,
    /// malformed ASCII lines, non-finite numbers, or a facet without
    /// exactly three vertices. The payload is a dynamic detail string
    /// (it carries line numbers and counts, which a `&'static str`
    /// cannot), mirroring [`InvalidUsd`](Self::InvalidUsd).
    #[error("invalid STL: {0}")]
    InvalidStl(String),
    /// A PLY input failed to parse in [`import_ply`] or
    /// [`import_ply_bytes`]: bad magic, an unknown/unsupported `format`
    /// line (including `binary_big_endian`, the documented limit),
    /// unknown property types, a missing `vertex` element or `x`/`y`/`z`
    /// property, a list property on `vertex`, partial normals/UVs,
    /// out-of-range face indices, or a truncated body. The payload is
    /// a dynamic detail string, mirroring
    /// [`InvalidUsd`](Self::InvalidUsd).
    #[error("invalid PLY: {0}")]
    InvalidPly(String),
    /// A plain-text XYZ point-cloud input failed to parse in
    /// [`import_xyz`]: a data line with fewer than three columns, an
    /// unparseable or non-finite coordinate (`NaN`/`inf` spellings
    /// included), or an empty/comment-only file with no points. The
    /// payload is a dynamic detail string carrying a `line N:` prefix
    /// where a line is implicated, mirroring
    /// [`InvalidPly`](Self::InvalidPly).
    #[error("invalid XYZ: {0}")]
    InvalidXyz(String),
}

/// Summary of a successful import: final canonical counts plus diagnostics.
///
/// Diagnostics collect every lossy or unsupported-but-tolerated decision
/// (missing normals, skipped primitives, omitted meshes, malformed material
/// factors, dropped sampler state, unsupported features/…). They
/// are never used for hard errors — those are [`ImportError`]s instead.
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
    /// imports, [`USD_SCENE_NAME`] for USD imports,
    /// [`STL_SCENE_NAME`] for STL imports, [`PLY_SCENE_NAME`] for PLY
    /// imports, [`XYZ_SCENE_NAME`] for XYZ imports).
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
/// exactly the same accessor machinery as [`import_glb`]; `uri` images
/// are recorded as external textures and never read, while
/// `bufferView` images copy bytes from the already-loaded buffers. The
/// scene name is [`GLTF_IMPORTED_SCENE_NAME`] (`"gltf_import"`).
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
    note_unsupported_top_level(root, &mut diagnostics);
    if source == JsonSource::Glb {
        note_glb_buffer_uri(root, &mut diagnostics);
    }

    let buffer_set = BufferSet {
        slices: buffers,
        glb_single_bin: source == JsonSource::Glb,
    };
    // Textures must be parsed before materials: material
    // `baseColorTexture` indices are validated against the texture table.
    let textures = parse_textures(root, &buffer_set, &mut diagnostics)?;
    let materials = parse_materials(root, textures.len(), &mut diagnostics)?;
    let (meshes, mesh_map) = parse_meshes(root, &buffer_set, materials.len(), &mut diagnostics)?;
    // Skins are parsed before nodes so `node.skin` indices can be
    // validated at node parse; skin joint/skeleton indices are validated
    // against the JSON `nodes` array length (pre-parse).
    let skins = parse_skins(root, &buffer_set, json_node_count(root)?, &mut diagnostics)?;
    let nodes = parse_nodes(root, &mesh_map, skins.len(), &mut diagnostics)?;
    validate_skinned_mesh_joints(&nodes, &meshes, &skins)?;
    // Animations are parsed after nodes so channel target nodes can be
    // validated against the canonical node table.
    let animations = parse_animations(root, &buffer_set, nodes.len(), &mut diagnostics)?;

    let triangle_count: usize = meshes.iter().map(MeshData::triangle_count).sum();
    let vertex_count: usize = meshes.iter().map(MeshData::vertex_count).sum();
    let scene = CanonicalScene {
        prefabs: Vec::new(),
        name: scene_name.to_owned(),
        nodes,
        meshes,
        materials,
        textures,
        animations,
        skins,
        audios: Vec::new(),
        bodies: Vec::new(),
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
/// Delegates to [`validate_relative_uri`], the shared URI-safety rules
/// also applied to image URIs; see its documentation for the full rule
/// list. Errors are [`ImportError::UnsupportedBufferUri`].
fn validate_buffer_uri(uri: &str, buffer: usize) -> Result<PathBuf, ImportError> {
    validate_relative_uri(uri).map_err(|reason| ImportError::UnsupportedBufferUri {
        buffer,
        uri: uri.to_owned(),
        reason,
    })
}

/// Validates a relative-path `uri` (buffer or image) and returns it as a
/// normalized relative path (normal components only, `.` segments
/// dropped). On rejection the `Err` payload is the static reason string
/// shared by [`ImportError::UnsupportedBufferUri`] and
/// [`ImportError::UnsupportedImageUri`], so both callers explain the same
/// rule identically.
///
/// Rejected: empty URIs, NUL bytes, any `%` (percent-encoded traversal
/// tricks; URIs are never decoded), backslashes, `data:` URIs
/// (case-insensitive), Windows drive prefixes (`C:`), any `scheme://`,
/// any other scheme (a `:` before the first `/`), absolute paths
/// (leading `/`, root or prefix components), and `..` components. The
/// scheme rule only fires on a `:` that precedes the first `/`, so
/// `meshes/a:b.bin` is accepted while `a:b.bin` is not — an accepted
/// slice limitation, since such names are invalid on Windows anyway.
fn validate_relative_uri(uri: &str) -> Result<PathBuf, &'static str> {
    if uri.is_empty() {
        return Err("empty uri");
    }
    if uri.contains('\0') {
        return Err("uri contains a NUL byte");
    }
    if uri.contains('%') {
        return Err("percent-encoded uris are not supported");
    }
    if uri.contains('\\') {
        return Err("backslash separators in uris are not supported");
    }
    if uri
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
    {
        return Err("data uris are not supported in this slice");
    }
    let bytes = uri.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err("windows drive paths in uris are not supported");
    }
    if uri.contains("://") {
        return Err("remote uris are not supported");
    }
    if let Some(colon) = uri.find(':')
        && !uri[..colon].contains('/')
    {
        return Err("uri schemes in uris are not supported");
    }
    if uri.starts_with('/') {
        return Err("absolute paths are not supported");
    }
    let parent_message = "parent-directory components in uris are not supported";
    let mut relative = PathBuf::new();
    for component in Path::new(uri).components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => {
                if part.to_str() == Some("..") {
                    return Err(parent_message);
                }
                relative.push(part);
            }
            Component::ParentDir => return Err(parent_message),
            Component::RootDir | Component::Prefix(_) => {
                return Err("absolute paths are not supported");
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Err("uri does not name a file");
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

/// Reads a `u8` from an accessor element slice at `offset`.
fn u8_at(bytes: &[u8], offset: usize) -> Result<u8, ImportError> {
    bytes
        .get(offset)
        .copied()
        .ok_or(ImportError::InvalidAccessor("accessor element too small"))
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

/// Notes top-level feature arrays that Phase 1/2 does not import:
/// `cameras` and `lights`.
///
/// `skins` is NOT noted here anymore: since the Phase 2 skin slice it is
/// imported by `parse_skins` (the former `skins are not imported in
/// Phase 1` diagnostic is gone; skin problems are now reported
/// specifically there — hard errors for malformed data, and node/mesh
/// joint-range validation in [`validate_skinned_mesh_joints`]).
/// `animations` is NOT noted here anymore: since the Phase 2 animation
/// slice it is imported by `parse_animations` (the former
/// `animations are not imported in Phase 1` diagnostic is gone;
/// animation problems are now reported specifically there — hard
/// errors for malformed data, diagnostics for skipped channels).
/// `textures`/`images` are NOT noted here either: since the Phase 2
/// texture slice they are imported by `parse_textures` (diagnostic
/// changes vs. Phase 1: the former per-source `images are not imported`
/// / `external images not imported` diagnostics and the `textures are
/// not imported in Phase 1` diagnostic are gone; texture problems are
/// now reported by `parse_textures`/`parse_materials` specifically, and
/// sampler state gets its own aggregate diagnostic there).
fn note_unsupported_top_level(root: &Map<String, Value>, diagnostics: &mut Vec<String>) {
    for (key, label) in [("cameras", "cameras"), ("lights", "lights")] {
        if let Some(items) = root.get(key).and_then(Value::as_array)
            && !items.is_empty()
        {
            diagnostics.push(format!(
                "{label} are not imported in Phase 1 ({} present)",
                items.len()
            ));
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
///
/// `5121` (`u8`) is supported at this level only so normalized
/// `TEXCOORD_0` accessors resolve; readers for other attributes still
/// reject it (`InvalidAccessor` for positions/normals, whose component
/// type must be `5126`).
fn component_size(component_type: u32) -> Result<usize, ImportError> {
    match component_type {
        COMPONENT_U8 => Ok(1),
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
        "MAT4" => Ok(16),
        _ => Err(ImportError::InvalidAccessor("unsupported accessor type")),
    }
}

/// Static explanation for an accessor-type mismatch against an expectation.
fn expected_type_message(expected: &'static str) -> &'static str {
    match expected {
        "VEC3" => "expected VEC3 accessor",
        "VEC2" => "expected VEC2 accessor",
        "VEC4" => "expected VEC4 accessor",
        "MAT4" => "expected MAT4 accessor",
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

/// Reads a `SCALAR`/`f32` accessor (animation times or morph weights),
/// requiring every component to be finite.
fn read_scalar_f32(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
    non_finite_message: &'static str,
) -> Result<Vec<f32>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "SCALAR")?;
    if accessor.component_type != COMPONENT_F32 {
        return Err(ImportError::InvalidAccessor(
            "expected componentType 5126 (f32) for scalar accessor",
        ));
    }
    let mut out = Vec::with_capacity(layout.count);
    for element in 0..layout.count {
        let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
        let value = f32_at(bytes, 0)?;
        if !value.is_finite() {
            return Err(ImportError::InvalidAccessor(non_finite_message));
        }
        out.push(value);
    }
    Ok(out)
}

/// Reads a `VEC4`/`f32` accessor (animation rotation quaternions),
/// requiring every component to be finite (`zero-length` and non-unit
/// validation is the caller's job; see [`validate_rotation_keyframes`]).
fn read_vec4_f32(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
    non_finite_message: &'static str,
) -> Result<Vec<[f32; 4]>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "VEC4")?;
    if accessor.component_type != COMPONENT_F32 {
        return Err(ImportError::InvalidAccessor(
            "expected componentType 5126 (f32) for vec4 accessor",
        ));
    }
    let mut out = Vec::with_capacity(layout.count);
    for element in 0..layout.count {
        let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
        let quat = [
            f32_at(bytes, 0)?,
            f32_at(bytes, 4)?,
            f32_at(bytes, 8)?,
            f32_at(bytes, 12)?,
        ];
        if !quat.iter().all(|component| component.is_finite()) {
            return Err(ImportError::InvalidAccessor(non_finite_message));
        }
        out.push(quat);
    }
    Ok(out)
}

/// Reads a `VEC2` `TEXCOORD_0` accessor.
///
/// Supported component types: `5126` (`f32`, tightly packed or strided
/// via the shared accessor machinery; every component must be finite),
/// and the glTF normalized integer forms `5123` (`u16`, divided by
/// 65535) and `5121` (`u8`, divided by 255) — glTF defines integer
/// `TEXCOORD_0` accessors as normalized, so the conversion is applied
/// unconditionally for those component types. Any other component type
/// is [`ImportError::UnsupportedComponentType`], mirroring how
/// positions reject unsupported component types.
fn read_vec2_uv(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
) -> Result<Vec<[f32; 2]>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "VEC2")?;
    let mut out = Vec::with_capacity(layout.count);
    match accessor.component_type {
        COMPONENT_F32 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                let uv = [f32_at(bytes, 0)?, f32_at(bytes, 4)?];
                if !uv.iter().all(|component| component.is_finite()) {
                    return Err(ImportError::InvalidAccessor("non-finite uv"));
                }
                out.push(uv);
            }
        }
        COMPONENT_U16 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push([
                    f32::from(u16_at(bytes, 0)?) / 65535.0,
                    f32::from(u16_at(bytes, 2)?) / 65535.0,
                ]);
            }
        }
        COMPONENT_U8 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push([
                    f32::from(u8_at(bytes, 0)?) / 255.0,
                    f32::from(u8_at(bytes, 1)?) / 255.0,
                ]);
            }
        }
        other => return Err(ImportError::UnsupportedComponentType(other)),
    }
    Ok(out)
}

/// Reads a `MAT4`/`f32` accessor (skin inverse bind matrices), requiring
/// every component to be finite. Values are returned verbatim in glTF
/// accessor order (column-major: the 16 floats as stored, so element
/// `[1]` is the second column's first component); no transposition.
/// Tight and `byteStride`-strided layouts both go through the shared
/// accessor machinery.
fn read_mat4_f32(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
    non_finite_message: &'static str,
) -> Result<Vec<[f32; 16]>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "MAT4")?;
    if accessor.component_type != COMPONENT_F32 {
        return Err(ImportError::InvalidAccessor(
            "expected componentType 5126 (f32) for mat4 accessor",
        ));
    }
    let mut out = Vec::with_capacity(layout.count);
    for element in 0..layout.count {
        let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
        let mut matrix = [0.0_f32; 16];
        for (slot, value) in matrix.iter_mut().enumerate() {
            *value = f32_at(bytes, slot * 4)?;
        }
        if !matrix.iter().all(|component| component.is_finite()) {
            return Err(ImportError::InvalidAccessor(non_finite_message));
        }
        out.push(matrix);
    }
    Ok(out)
}

/// Reads a `VEC4` `JOINTS_0` accessor (`5121` `u8` or `5123` `u16`),
/// widening every index to `u16`. Joint indices are NOT normalized: the
/// stored integer is the index verbatim. Any other component type is
/// [`ImportError::InvalidAccessor`].
fn read_joint_indices(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
) -> Result<Vec<[u16; 4]>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "VEC4")?;
    let mut out = Vec::with_capacity(layout.count);
    match accessor.component_type {
        COMPONENT_U8 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push([
                    u16::from(u8_at(bytes, 0)?),
                    u16::from(u8_at(bytes, 1)?),
                    u16::from(u8_at(bytes, 2)?),
                    u16::from(u8_at(bytes, 3)?),
                ]);
            }
        }
        COMPONENT_U16 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push([
                    u16_at(bytes, 0)?,
                    u16_at(bytes, 2)?,
                    u16_at(bytes, 4)?,
                    u16_at(bytes, 6)?,
                ]);
            }
        }
        _ => {
            return Err(ImportError::InvalidAccessor(
                "expected componentType 5121 or 5123 for JOINTS_0",
            ));
        }
    }
    Ok(out)
}

/// Reads a `VEC4` `WEIGHTS_0` accessor.
///
/// Supported component types: `5126` (`f32`, stored verbatim; every
/// component must be finite and non-negative — a negative `f32` weight
/// is [`ImportError::InvalidAccessor`]), and the glTF normalized
/// integer forms `5123` (`u16`, divided by 65535) and `5121` (`u8`,
/// divided by 255), applied unconditionally for those component types
/// (mirroring `TEXCOORD_0`). Sums are NOT renormalized here; a sum
/// deviating from `1.0` is diagnosed once per merged mesh by the
/// accumulator (see [`MeshAccumulator`]).
fn read_joint_weights(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
) -> Result<Vec<[f32; 4]>, ImportError> {
    let (accessor, layout, bin_data) = resolve_accessor(root, buffers, accessor_index, "VEC4")?;
    let mut out = Vec::with_capacity(layout.count);
    match accessor.component_type {
        COMPONENT_F32 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                let weights = [
                    f32_at(bytes, 0)?,
                    f32_at(bytes, 4)?,
                    f32_at(bytes, 8)?,
                    f32_at(bytes, 12)?,
                ];
                if !weights.iter().all(|component| component.is_finite()) {
                    return Err(ImportError::InvalidAccessor("non-finite joint weight"));
                }
                if weights.iter().any(|component| *component < 0.0) {
                    return Err(ImportError::InvalidAccessor("negative joint weight"));
                }
                out.push(weights);
            }
        }
        COMPONENT_U16 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push([
                    f32::from(u16_at(bytes, 0)?) / 65535.0,
                    f32::from(u16_at(bytes, 2)?) / 65535.0,
                    f32::from(u16_at(bytes, 4)?) / 65535.0,
                    f32::from(u16_at(bytes, 6)?) / 65535.0,
                ]);
            }
        }
        COMPONENT_U8 => {
            for element in 0..layout.count {
                let bytes = element_slice(bin_data, &layout, element, accessor_index)?;
                out.push([
                    f32::from(u8_at(bytes, 0)?) / 255.0,
                    f32::from(u8_at(bytes, 1)?) / 255.0,
                    f32::from(u8_at(bytes, 2)?) / 255.0,
                    f32::from(u8_at(bytes, 3)?) / 255.0,
                ]);
            }
        }
        _ => {
            return Err(ImportError::InvalidAccessor(
                "expected componentType 5126, 5123, or 5121 for WEIGHTS_0",
            ));
        }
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

/// One resolved `images[i]` entry before `textures[]` selection.
struct ResolvedImage {
    name: String,
    source: TextureSource,
}

/// Sniffs a PNG/JPEG MIME type from the leading magic bytes: PNG
/// (`89 50 4E 47`) or JPEG (`FF D8`). Used only when an embedded image
/// carries no usable `mimeType`.
fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        Some("image/jpeg")
    } else {
        None
    }
}

/// Whether `bytes` start with the KTX2 container magic
/// (`AB 4B 54 58 20 32 30 BB`). Core glTF 2.0 images are PNG/JPEG only;
/// KTX2 appears via `KHR_texture_basisu`, whose spec this slice has not
/// read — such bytes are recorded verbatim with a diagnostic and never
/// decoded (see [`parse_images`]).
fn starts_with_ktx2_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xAB, b'K', b'T', b'X', b' ', b'2', b'0', 0xBB])
}

/// Resolves every `images[i]` entry to its canonical [`TextureSource`].
///
/// * `bufferView` images (preferred when both fields are present, with a
///   diagnostic): the referenced bufferView is bounds-checked against
///   its buffer exactly like accessor storage, and its bytes are copied
///   out as `Embedded`. `mimeType` comes from the JSON when it is a
///   non-empty string, else from PNG/JPEG magic sniffing, else `None`
///   plus a diagnostic. A KTX2 image (by MIME type or magic) is recorded
///   verbatim plus a "not decoded" diagnostic.
/// * `uri` images: validated with the same rules as buffer URIs
///   ([`validate_relative_uri`]; violations are the hard error
///   [`ImportError::UnsupportedImageUri`]) and recorded as `External`
///   with the URI verbatim — the file is NEVER read or fetched.
/// * Neither field: [`ImportError::InvalidAccessor`].
fn parse_images(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<ResolvedImage>, ImportError> {
    let Some(images_value) = root.get("images") else {
        return Ok(Vec::new());
    };
    let Some(images) = images_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "images must be an array".to_owned(),
        ));
    };
    let mut out = Vec::with_capacity(images.len());
    for (index, entry) in images.iter().enumerate() {
        let Some(image_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "image {index} must be an object"
            )));
        };
        let name = match image_obj.get("name") {
            None => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(_) => {
                diagnostics.push(format!(
                    "image {index} name is not a string; using empty name"
                ));
                String::new()
            }
        };
        let has_buffer_view = image_obj.contains_key("bufferView");
        let has_uri = image_obj.contains_key("uri");
        let source = if has_buffer_view {
            if has_uri {
                diagnostics.push(format!(
                    "image {index}: both bufferView and uri present; using bufferView bytes and ignoring uri"
                ));
            }
            embedded_image_source(root, buffers, index, image_obj, diagnostics)?
        } else if has_uri {
            let Some(Value::String(uri)) = image_obj.get("uri") else {
                return Err(ImportError::InvalidAccessor("image uri must be a string"));
            };
            validate_relative_uri(uri).map_err(|reason| ImportError::UnsupportedImageUri {
                image: index,
                uri: uri.to_owned(),
                reason,
            })?;
            // Recorded verbatim and never fetched or read (ADR-0005).
            TextureSource::External {
                relative_path: uri.to_owned(),
            }
        } else {
            return Err(ImportError::InvalidAccessor(
                "image missing bufferView and uri",
            ));
        };
        out.push(ResolvedImage { name, source });
    }
    Ok(out)
}

/// Copies one `bufferView` image's bytes out of its buffer and resolves
/// its MIME type (JSON `mimeType`, else PNG/JPEG magic sniffing, else
/// `None` plus a diagnostic). See [`parse_images`].
fn embedded_image_source(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    index: usize,
    image_obj: &Map<String, Value>,
    diagnostics: &mut Vec<String>,
) -> Result<TextureSource, ImportError> {
    let buffer_view_index =
        image_obj
            .get("bufferView")
            .and_then(json_usize)
            .ok_or(ImportError::InvalidAccessor(
                "image bufferView must be a non-negative integer",
            ))?;
    let view = get_buffer_view(root, buffer_view_index)?;
    let buffer_data = buffers.slice_for(view.buffer)?;
    let oob = || ImportError::InvalidAccessor("image bufferView out of bounds");
    let view_end = view.offset.checked_add(view.length).ok_or_else(oob)?;
    if view_end > buffer_data.len() {
        return Err(oob());
    }
    let bytes = buffer_data
        .get(view.offset..view_end)
        .ok_or_else(oob)?
        .to_vec();
    let json_mime = match image_obj.get("mimeType") {
        Some(Value::String(text)) if !text.is_empty() => Some(text.clone()),
        Some(Value::String(_)) | None => None,
        Some(_) => {
            diagnostics.push(format!(
                "image {index} mimeType is not a string; sniffing magic bytes"
            ));
            None
        }
    };
    let mime = if let Some(mime) = json_mime {
        Some(mime)
    } else if let Some(sniffed) = sniff_image_mime(&bytes) {
        Some(sniffed.to_owned())
    } else {
        diagnostics.push(format!(
            "image {index}: no mimeType and unrecognized image magic bytes; mime recorded as none"
        ));
        None
    };
    if mime.as_deref() == Some("image/ktx2") || starts_with_ktx2_magic(&bytes) {
        diagnostics.push(format!(
            "image {index}: KTX2 image data is recorded verbatim but not decoded in Phase 2"
        ));
    }
    Ok(TextureSource::Embedded { bytes, mime })
}

/// Parses the canonical texture table from `images[]` + `textures[]`
/// (ADR-0005). Must run before [`parse_materials`], whose
/// `baseColorTexture` indices are validated against the result.
///
/// `TextureData.name` is the referenced image's `name` (empty when the
/// source provides none); `width`/`height` stay `None` (glTF core image
/// objects carry no dimensions — a future decoder slice may fill them).
/// `color_space` is `SRgb` for every texture: the canonical field is
/// texture-level, glTF textures reached through a material slot are
/// base-color (sRGB by spec) in this slice, and per-slot color-space
/// rules have no other representation yet — recorded here as an
/// ADR-0005 decision rather than guessed per entry. Sampler references
/// are dropped with ONE aggregate diagnostic (sampler state recording
/// is deferred until the renderer sampling slice).
fn parse_textures(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<TextureData>, ImportError> {
    let images = parse_images(root, buffers, diagnostics)?;
    let Some(textures_value) = root.get("textures") else {
        return Ok(Vec::new());
    };
    let Some(textures) = textures_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "textures must be an array".to_owned(),
        ));
    };
    let mut out = Vec::with_capacity(textures.len());
    let mut sampler_references = 0_usize;
    for (index, entry) in textures.iter().enumerate() {
        let Some(texture_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "texture {index} must be an object"
            )));
        };
        if texture_obj.contains_key("sampler") {
            sampler_references += 1;
        }
        let source_index = match texture_obj.get("source") {
            Some(value) => json_usize(value).ok_or(ImportError::InvalidAccessor(
                "texture source must be a non-negative integer",
            ))?,
            None => return Err(ImportError::InvalidAccessor("texture missing source")),
        };
        let image = images
            .get(source_index)
            .ok_or(ImportError::InvalidAccessor(
                "texture source image index out of bounds",
            ))?;
        out.push(TextureData {
            name: image.name.clone(),
            source: image.source.clone(),
            width: None,
            height: None,
            color_space: ColorSpace::SRgb,
        });
    }
    if sampler_references > 0 {
        diagnostics.push(format!(
            "texture samplers not imported (Phase 2): {sampler_references} texture(s) reference a sampler; sampler state dropped"
        ));
    }
    Ok(out)
}

/// Resolves one `pbrMetallicRoughness.baseColorTexture` value to a
/// texture-table index (ADR-0005).
///
/// Policy: a malformed value or a missing/non-integer `index` is a
/// diagnostic plus `None`; an out-of-bounds `index` is a diagnostic plus
/// `None`. A `texCoord` other than 0 (or a malformed one) is a
/// diagnostic but the texture is still bound, because only `TEXCOORD_0`
/// UVs are imported in Phase 2 — the canonical model has a single UV
/// set, so the binding is usable but may not sample as intended for
/// `texCoord > 0` sources. Never a hard error.
fn parse_base_color_texture(
    texture_value: &Value,
    material_index: usize,
    texture_count: usize,
    diagnostics: &mut Vec<String>,
) -> Option<usize> {
    let Some(texture_obj) = texture_value.as_object() else {
        diagnostics.push(format!(
            "material {material_index} baseColorTexture is not an object; no base-color texture bound"
        ));
        return None;
    };
    let Some(index_value) = texture_obj.get("index") else {
        diagnostics.push(format!(
            "material {material_index} baseColorTexture has no index; no base-color texture bound"
        ));
        return None;
    };
    let Some(texture_index) = json_usize(index_value) else {
        diagnostics.push(format!(
            "material {material_index} baseColorTexture index must be a non-negative integer; no base-color texture bound"
        ));
        return None;
    };
    if texture_index >= texture_count {
        diagnostics.push(format!(
            "material {material_index} baseColorTexture index {texture_index} out of bounds; no base-color texture bound"
        ));
        return None;
    }
    if let Some(tex_coord_value) = texture_obj.get("texCoord") {
        match json_usize(tex_coord_value) {
            Some(0) => {}
            Some(tex_coord) => diagnostics.push(format!(
                "material {material_index} baseColorTexture texCoord {tex_coord} is not 0; texture {texture_index} bound with TEXCOORD_0 UVs (texCoord > 0 is not imported in Phase 2)"
            )),
            None => diagnostics.push(format!(
                "material {material_index} baseColorTexture texCoord must be a non-negative integer; texture {texture_index} bound with TEXCOORD_0 UVs"
            )),
        }
    }
    Some(texture_index)
}

/// Reads one glTF metallic/roughness factor field (`metallicFactor` /
/// `roughnessFactor`) from a `pbrMetallicRoughness` object.
///
/// Fill rule (see the crate-level Materials bullet): absent → the glTF
/// spec default `1.0` (both fields default to `1.0` in glTF) with **no**
/// diagnostic; present and valid (a finite number in `0..=1`) → stored
/// verbatim as `f64`→`f32`; present but malformed (non-number,
/// non-finite, or outside `0..=1`) → diagnostic plus the glTF default
/// `1.0` for that field, mirroring the `baseColorFactor` malformed
/// policy. Never the `MaterialData` canonical serde defaults
/// (`metallic 0.0`) — those exist only for hand-authored legacy JSON.
// The f64 -> f32 narrowing is the documented store (validated finite
// and in `0..=1` above, so no range information is lost beyond the
// type's own precision — same precedent as `json_f32_array`).
#[allow(clippy::cast_possible_truncation)]
fn parse_pbr_factor_field(
    pbr: &Map<String, Value>,
    field_name: &'static str,
    material_index: usize,
    diagnostics: &mut Vec<String>,
) -> f32 {
    let Some(value) = pbr.get(field_name) else {
        return 1.0;
    };
    if let Some(raw) = value
        .as_f64()
        .filter(|raw| raw.is_finite() && (0.0..=1.0).contains(raw))
    {
        raw as f32
    } else {
        diagnostics.push(format!(
            "material {material_index} {field_name} is malformed; using glTF default 1"
        ));
        1.0
    }
}

fn parse_materials(
    root: &Map<String, Value>,
    texture_count: usize,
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
            // Imported-material defaults are the glTF spec defaults
            // (metallic/roughness 1.0/1.0), not MaterialData's canonical
            // serde defaults — see parse_pbr_factor_field.
            out.push(MaterialData {
                metallic_factor: 1.0,
                roughness_factor: 1.0,
                ..MaterialData::default()
            });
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
        let mut base_color_texture: Option<usize> = None;
        // glTF spec defaults for absent fields (see the helper docs):
        // imported materials NEVER take MaterialData's canonical serde
        // defaults (metallic 0.0) — those are for hand-authored legacy
        // JSON only.
        let mut metallic_factor: f32 = 1.0;
        let mut roughness_factor: f32 = 1.0;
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
                    metallic_factor =
                        parse_pbr_factor_field(pbr, "metallicFactor", index, diagnostics);
                    roughness_factor =
                        parse_pbr_factor_field(pbr, "roughnessFactor", index, diagnostics);
                    if let Some(texture_value) = pbr.get("baseColorTexture") {
                        base_color_texture = parse_base_color_texture(
                            texture_value,
                            index,
                            texture_count,
                            diagnostics,
                        );
                    }
                }
                None => diagnostics.push(format!(
                    "material {index} pbrMetallicRoughness is not an object; using default white; metallic/roughness use glTF defaults (1, 1)"
                )),
            }
        }
        out.push(MaterialData {
            name,
            base_color_factor,
            base_color_texture,
            metallic_factor,
            roughness_factor,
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

/// Reads the `TEXCOORD_0` attribute of a primitive, or `None` when the
/// primitive carries no UVs. A present accessor must match the position
/// count exactly (never truncated); see [`read_vec2_uv`] for the
/// supported component types and normalization.
fn read_primitive_uvs(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    attributes: &Map<String, Value>,
    position_count: usize,
    mesh_index: usize,
    primitive_index: usize,
) -> Result<Option<Vec<[f32; 2]>>, ImportError> {
    let Some(uv_value) = attributes.get("TEXCOORD_0") else {
        return Ok(None);
    };
    let uv_accessor = json_usize(uv_value).ok_or_else(|| {
        ImportError::InvalidJson(format!(
            "mesh {mesh_index} primitive {primitive_index} TEXCOORD_0 must be a non-negative integer"
        ))
    })?;
    let read = read_vec2_uv(root, buffers, uv_accessor)?;
    if read.len() != position_count {
        return Err(ImportError::InvalidAccessor(
            "uv count does not match position count",
        ));
    }
    Ok(Some(read))
}

/// The paired `JOINTS_0`/`WEIGHTS_0` values of one primitive, both
/// parallel to its positions (see `read_primitive_skinning`).
struct PrimitiveSkinning {
    joint_indices: Vec<[u16; 4]>,
    joint_weights: Vec<[f32; 4]>,
}

/// Reads the `JOINTS_0`/`WEIGHTS_0` attributes of a primitive (ADR-0005).
///
/// Pairing rule: both attributes present or both absent — exactly one
/// present is [`ImportError::InvalidAccessor`]. When present, each
/// accessor's count must equal the position count exactly (never
/// truncated); see [`read_joint_indices`] / [`read_joint_weights`] for
/// the supported component types, normalization, and validation.
/// Returns `None` when the primitive carries no skinning attributes.
fn read_primitive_skinning(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    attributes: &Map<String, Value>,
    position_count: usize,
    mesh_index: usize,
    primitive_index: usize,
) -> Result<Option<PrimitiveSkinning>, ImportError> {
    match (attributes.get("JOINTS_0"), attributes.get("WEIGHTS_0")) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(ImportError::InvalidAccessor(
            "JOINTS_0 and WEIGHTS_0 must both be present or both absent",
        )),
        (Some(joints_value), Some(weights_value)) => {
            let joints_accessor = json_usize(joints_value).ok_or_else(|| {
                ImportError::InvalidJson(format!(
                    "mesh {mesh_index} primitive {primitive_index} JOINTS_0 must be a non-negative integer"
                ))
            })?;
            let weights_accessor = json_usize(weights_value).ok_or_else(|| {
                ImportError::InvalidJson(format!(
                    "mesh {mesh_index} primitive {primitive_index} WEIGHTS_0 must be a non-negative integer"
                ))
            })?;
            let joints = read_joint_indices(root, buffers, joints_accessor)?;
            if joints.len() != position_count {
                return Err(ImportError::InvalidAccessor(
                    "joint indices count does not match position count",
                ));
            }
            let weights = read_joint_weights(root, buffers, weights_accessor)?;
            if weights.len() != position_count {
                return Err(ImportError::InvalidAccessor(
                    "joint weights count does not match position count",
                ));
            }
            Ok(Some(PrimitiveSkinning {
                joint_indices: joints,
                joint_weights: weights,
            }))
        }
    }
}

/// The validated `primitive.material` index: `Some` only when the field
/// is a non-negative integer in bounds (malformed/out-of-bounds values
/// were already diagnosed by [`primitive_is_usable_triangle`]).
fn primitive_material_index(
    primitive: &Map<String, Value>,
    material_count: usize,
) -> Option<usize> {
    let index = json_usize(primitive.get("material")?)?;
    (index < material_count).then_some(index)
}

/// Geometry read from one triangle primitive.
struct PrimitiveGeometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    /// `TEXCOORD_0` values parallel to `positions`, or `None` when the
    /// primitive has no `TEXCOORD_0` attribute.
    uvs: Option<Vec<[f32; 2]>>,
    /// `JOINTS_0` values parallel to `positions`, or `None` when the
    /// primitive has no skinning attributes (see
    /// `read_primitive_skinning`; always paired with `joint_weights`).
    joint_indices: Option<Vec<[u16; 4]>>,
    /// `WEIGHTS_0` values parallel to `positions`, or `None` together
    /// with `joint_indices`.
    joint_weights: Option<Vec<[f32; 4]>>,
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
    let uvs = read_primitive_uvs(
        root,
        buffers,
        attributes,
        positions.len(),
        mesh_index,
        primitive_index,
    )?;
    let skinning = read_primitive_skinning(
        root,
        buffers,
        attributes,
        positions.len(),
        mesh_index,
        primitive_index,
    )?;
    let (joint_indices, joint_weights) = match skinning {
        Some(skinning) => (Some(skinning.joint_indices), Some(skinning.joint_weights)),
        None => (None, None),
    };
    // Non-indexed primitives (e.g. Khronos Fox) draw vertices in order:
    // synthesize sequential indices instead of rejecting them.
    let primitive_indices = if let Some(indices_value) = primitive.get("indices") {
        let indices_accessor = json_usize(indices_value).ok_or_else(|| {
            ImportError::InvalidJson(format!(
                "mesh {mesh_index} primitive {primitive_index} indices must be a non-negative integer"
            ))
        })?;
        read_indices(root, buffers, indices_accessor)?
    } else {
        if positions.len() > u32::MAX as usize {
            return Err(ImportError::InvalidAccessor(
                "position count exceeds u32 index space",
            ));
        }
        #[allow(clippy::cast_possible_truncation)]
        let sequential: Vec<u32> = (0..positions.len()).map(|i| i as u32).collect();
        sequential
    };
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
        uvs,
        joint_indices,
        joint_weights,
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

/// Accumulates the usable primitives of one source mesh into a single
/// canonical mesh (see [`parse_one_mesh`] for the merge rules).
struct MeshAccumulator {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    joint_indices: Vec<[u16; 4]>,
    joint_weights: Vec<[f32; 4]>,
    indices: Vec<u32>,
    usable_primitives: usize,
    any_uvs: bool,
    missing_uv_primitives: usize,
    /// Usable primitives that carried `JOINTS_0`/`WEIGHTS_0`.
    skinned_primitives: usize,
    missing_skinning_primitives: usize,
    /// Number of source vertices whose weights sum deviates from `1.0`
    /// by more than `1e-3` (values are kept verbatim; see `finish`).
    weights_sum_mismatches: usize,
    /// Material of the first usable primitive (validated).
    material: Option<usize>,
    differing_material: bool,
}

impl MeshAccumulator {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: Vec::new(),
            usable_primitives: 0,
            any_uvs: false,
            missing_uv_primitives: 0,
            skinned_primitives: 0,
            missing_skinning_primitives: 0,
            weights_sum_mismatches: 0,
            material: None,
            differing_material: false,
        }
    }

    /// Absorbs one usable primitive: material binding (first usable
    /// primitive wins; a later differing validated material is flagged),
    /// UV merge (zero-fill plus count when this primitive has no
    /// `TEXCOORD_0`), skin merge (zero-fill plus count when this
    /// primitive has no `JOINTS_0`/`WEIGHTS_0`; source weight sums are
    /// checked here for the aggregate diagnostic in `finish`), and index
    /// re-basing.
    fn absorb(
        &mut self,
        geometry: PrimitiveGeometry,
        primitive_material: Option<usize>,
    ) -> Result<(), ImportError> {
        if self.usable_primitives == 0 {
            self.material = primitive_material;
        } else if primitive_material.is_some() && primitive_material != self.material {
            self.differing_material = true;
        }
        let base = u32::try_from(self.positions.len())
            .map_err(|_| ImportError::InvalidAccessor("merged vertex count exceeds u32"))?;
        if let Some(uv_values) = geometry.uvs {
            self.any_uvs = true;
            self.uvs.extend_from_slice(&uv_values);
        } else {
            self.missing_uv_primitives += 1;
            self.uvs
                .extend(std::iter::repeat_n([0.0, 0.0], geometry.positions.len()));
        }
        // Skin merge mirrors the UV rule (fill is discarded at finish
        // when no usable primitive is skinned). The weight-sum check
        // runs on SOURCE weights only, never on the zero fill.
        if let Some(weight_values) = &geometry.joint_weights {
            self.weights_sum_mismatches += weight_values
                .iter()
                .filter(|weights| (weights.iter().sum::<f32>() - 1.0).abs() > 1e-3)
                .count();
        }
        if let Some(joint_values) = geometry.joint_indices {
            self.skinned_primitives += 1;
            self.joint_indices.extend_from_slice(&joint_values);
        } else {
            self.missing_skinning_primitives += 1;
            self.joint_indices
                .extend(std::iter::repeat_n([0, 0, 0, 0], geometry.positions.len()));
        }
        if let Some(weight_values) = geometry.joint_weights {
            self.joint_weights.extend_from_slice(&weight_values);
        } else {
            self.joint_weights.extend(std::iter::repeat_n(
                [0.0, 0.0, 0.0, 0.0],
                geometry.positions.len(),
            ));
        }
        self.positions.extend_from_slice(&geometry.positions);
        self.normals.extend_from_slice(&geometry.normals);
        for local_index in geometry.indices {
            let rebased = base
                .checked_add(local_index)
                .ok_or(ImportError::InvalidAccessor(
                    "merged vertex count exceeds u32",
                ))?;
            self.indices.push(rebased);
        }
        self.usable_primitives += 1;
        Ok(())
    }

    /// Emits the merge diagnostics and builds the canonical mesh.
    /// Precondition: at least one usable primitive was absorbed.
    fn finish(self, name: String, mesh_index: usize, diagnostics: &mut Vec<String>) -> MeshData {
        if self.usable_primitives > 1 {
            diagnostics.push(format!(
                "mesh {mesh_index}: {count} usable primitives merged into a single canonical mesh",
                count = self.usable_primitives
            ));
        }
        if self.differing_material {
            let bound = match self.material {
                Some(material) => material.to_string(),
                None => "none".to_owned(),
            };
            diagnostics.push(format!(
                "mesh {mesh_index}: usable primitives have differing materials; binding first primitive's material {bound}"
            ));
        }
        if self.any_uvs && self.missing_uv_primitives > 0 {
            diagnostics.push(format!(
                "mesh {mesh_index}: {count} usable primitive(s) without TEXCOORD_0; filled [0, 0] UVs for their vertices",
                count = self.missing_uv_primitives
            ));
        }
        if self.skinned_primitives > 0 && self.missing_skinning_primitives > 0 {
            diagnostics.push(format!(
                "mesh {mesh_index}: {count} usable primitive(s) without JOINTS_0/WEIGHTS_0; filled [0, 0, 0, 0] joint indices and weights for their vertices",
                count = self.missing_skinning_primitives
            ));
        }
        if self.weights_sum_mismatches > 0 {
            diagnostics.push(format!(
                "mesh {mesh_index}: joint weights do not sum to 1 for some vertices; stored verbatim"
            ));
        }
        // No usable primitive carried TEXCOORD_0: `uvs` stays empty (the
        // zero-fill accumulated above is discarded) so `has_uvs()` is
        // false. Same rule for joint arrays when no usable primitive
        // carried JOINTS_0: both stay empty so `has_skinning()` is false.
        let uvs = if self.any_uvs { self.uvs } else { Vec::new() };
        let joint_indices = if self.skinned_primitives > 0 {
            self.joint_indices
        } else {
            Vec::new()
        };
        let joint_weights = if self.skinned_primitives > 0 {
            self.joint_weights
        } else {
            Vec::new()
        };
        let (bounds_min, bounds_max) = MeshData::compute_bounds(&self.positions);
        MeshData {
            name,
            positions: self.positions,
            normals: self.normals,
            indices: self.indices,
            bounds_min,
            bounds_max,
            uvs,
            material: self.material,
            joint_indices,
            joint_weights,
        }
    }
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

    let mut merged = MeshAccumulator::new();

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

        let Some(geometry) = read_primitive_geometry(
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
        let primitive_material = primitive_material_index(primitive, material_count);
        merged.absorb(geometry, primitive_material)?;
    }

    if merged.usable_primitives == 0 {
        diagnostics.push(format!("mesh {mesh_index} omitted: no usable primitives"));
        return Ok(None);
    }
    Ok(Some(merged.finish(name, mesh_index, diagnostics)))
}

/// Number of entries in the JSON `nodes` array (0 when absent), used to
/// validate skin joint/skeleton indices before nodes themselves are
/// parsed.
fn json_node_count(root: &Map<String, Value>) -> Result<usize, ImportError> {
    match root.get("nodes") {
        None => Ok(0),
        Some(value) => match value.as_array() {
            Some(nodes) => Ok(nodes.len()),
            None => Err(ImportError::InvalidJson(
                "nodes must be an array".to_owned(),
            )),
        },
    }
}

/// Parses `skins[]` into canonical skins (ADR-0005), before nodes.
///
/// Rules (all decided here and pinned by the `glb_import` tests):
///
/// * `name` defaults to `""` (a non-string name diagnoses and also
///   yields `""`).
/// * `joints` is REQUIRED: absent, non-array, empty, or containing a
///   non-integer / out-of-bounds (`>= node_count`, the JSON `nodes`
///   array length) entry is a hard
///   [`ImportError::InvalidAccessor`]. Joints are stored in declaration
///   order as node indices.
/// * `inverseBindMatrices`, when present, must be a `MAT4`/`5126`
///   accessor (see [`read_mat4_f32`]: tight or strided, finite) whose
///   count EQUALS `joints.len()` — stricter than glTF's `>=` — else
///   [`ImportError::InvalidAccessor`]. Matrices are stored verbatim in
///   glTF accessor order (column-major). When the property is absent,
///   each joint gets the 4×4 identity matrix, per glTF §5.28.1, so
///   `inverse_bind_matrices.len() == joints.len()` always holds here.
/// * `skeleton`, when present, must be a non-negative node index below
///   `node_count`, else [`ImportError::InvalidAccessor`].
///
/// Skinning is recorded, not executed: no bind-pose evaluation happens
/// in this slice.
fn parse_skins(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    node_count: usize,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<SkinData>, ImportError> {
    let Some(skins_value) = root.get("skins") else {
        return Ok(Vec::new());
    };
    let Some(skins) = skins_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "skins must be an array".to_owned(),
        ));
    };
    let mut out = Vec::with_capacity(skins.len());
    for (skin_index, entry) in skins.iter().enumerate() {
        out.push(parse_one_skin(
            root,
            buffers,
            node_count,
            skin_index,
            entry,
            diagnostics,
        )?);
    }
    Ok(out)
}

/// Parses one `skins[i]` entry; see `parse_skins` for the rules.
fn parse_one_skin(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    node_count: usize,
    skin_index: usize,
    entry: &Value,
    diagnostics: &mut Vec<String>,
) -> Result<SkinData, ImportError> {
    let Some(skin_obj) = entry.as_object() else {
        return Err(ImportError::InvalidJson(format!(
            "skin {skin_index} must be an object"
        )));
    };
    let name = match skin_obj.get("name") {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => {
            diagnostics.push(format!(
                "skin {skin_index} name is not a string; using empty name"
            ));
            String::new()
        }
    };

    let joints_value = skin_obj
        .get("joints")
        .ok_or(ImportError::InvalidAccessor("skin missing joints"))?;
    let Some(joint_values) = joints_value.as_array() else {
        return Err(ImportError::InvalidAccessor("skin joints must be an array"));
    };
    if joint_values.is_empty() {
        return Err(ImportError::InvalidAccessor(
            "skin joints must not be empty",
        ));
    }
    let mut joints = Vec::with_capacity(joint_values.len());
    for joint_value in joint_values {
        let joint = json_usize(joint_value).ok_or(ImportError::InvalidAccessor(
            "skin joint must be a non-negative integer",
        ))?;
        if joint >= node_count {
            return Err(ImportError::InvalidAccessor(
                "skin joint node out of bounds",
            ));
        }
        joints.push(joint);
    }

    let skeleton = match skin_obj.get("skeleton") {
        None => None,
        Some(value) => {
            let skeleton = json_usize(value).ok_or(ImportError::InvalidAccessor(
                "skin skeleton must be a non-negative integer",
            ))?;
            if skeleton >= node_count {
                return Err(ImportError::InvalidAccessor(
                    "skin skeleton node out of bounds",
                ));
            }
            Some(skeleton)
        }
    };

    // glTF §5.28.1: when `inverseBindMatrices` is undefined, each matrix
    // is a 4×4 identity matrix.
    let inverse_bind_matrices = match skin_obj.get("inverseBindMatrices") {
        None => vec![IDENTITY_MAT4; joints.len()],
        Some(value) => {
            let accessor_index = json_usize(value).ok_or(ImportError::InvalidAccessor(
                "skin inverseBindMatrices must be a non-negative integer",
            ))?;
            let matrices = read_mat4_f32(
                root,
                buffers,
                accessor_index,
                "non-finite inverse bind matrix",
            )?;
            if matrices.len() != joints.len() {
                return Err(ImportError::InvalidAccessor(
                    "skin inverse bind matrices count does not match joints count",
                ));
            }
            matrices
        }
    };

    Ok(SkinData {
        name,
        joints,
        inverse_bind_matrices,
        skeleton,
    })
}

/// Post-parse skinning validation: for each node (in node order) that
/// carries both a `skin` and a canonical `mesh`, every joint index in
/// that mesh must be below the referencing skin's joint count, else
/// [`ImportError::InvalidAccessor`]`("joint index out of range for
/// skin")` — the first violation in node order errors. Nodes with a
/// skin but no (canonical) mesh, and meshes without skinning data, are
/// not checked. Indices are in bounds by construction (validated at
/// skin/node parse); the `get` guards keep this function panic-free
/// regardless.
fn validate_skinned_mesh_joints(
    nodes: &[NodeData],
    meshes: &[MeshData],
    skins: &[SkinData],
) -> Result<(), ImportError> {
    for node in nodes {
        let (Some(skin_index), Some(mesh_index)) = (node.skin, node.mesh) else {
            continue;
        };
        let (Some(skin), Some(mesh)) = (skins.get(skin_index), meshes.get(mesh_index)) else {
            continue;
        };
        for joint_indices in &mesh.joint_indices {
            for &joint in joint_indices {
                if usize::from(joint) >= skin.joints.len() {
                    return Err(ImportError::InvalidAccessor(
                        "joint index out of range for skin",
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Parses nodes, storing each node's validated `skin` index in
/// `NodeData::skin` (`skin_count` is the already-parsed skins table
/// length, so a `node.skin` out of bounds — or a non-integer `skin` —
/// is a hard [`ImportError::InvalidJson`] here, mirroring the
/// `node.mesh` policy; previously the `skin` field was validated then
/// dropped). [`validate_skinned_mesh_joints`] reads the stored field.
fn parse_nodes(
    root: &Map<String, Value>,
    mesh_map: &[Option<usize>],
    skin_count: usize,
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

        let skin = parse_node_skin(node_obj, node_index, skin_count)?;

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
            prefab_source: None,
            prefab_overrides: Vec::new(),
            name,
            translation,
            rotation_xyzw,
            scale,
            mesh,
            skin,
            children,
        });
    }
    Ok(out)
}

/// Parses one node's `skin` index: absent ⇒ `None`; a non-integer or
/// out-of-bounds (`>= skin_count`) value is a hard
/// [`ImportError::InvalidJson`], mirroring the `node.mesh` policy.
fn parse_node_skin(
    node_obj: &Map<String, Value>,
    node_index: usize,
    skin_count: usize,
) -> Result<Option<usize>, ImportError> {
    match node_obj.get("skin") {
        None => Ok(None),
        Some(value) => {
            let skin_index = json_usize(value).ok_or_else(|| {
                ImportError::InvalidJson(format!(
                    "node {node_index} skin must be a non-negative integer"
                ))
            })?;
            if skin_index >= skin_count {
                return Err(ImportError::InvalidJson(format!(
                    "node {node_index} skin index {skin_index} out of bounds"
                )));
            }
            Ok(Some(skin_index))
        }
    }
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

/// One declared `animations[i].samplers[j]` before its output accessor
/// is typed by a consuming channel path.
struct RawAnimSampler {
    input: usize,
    output: usize,
    interpolation: Interpolation,
}

/// One declared `animations[i].channels[j]` before skip/duplicate
/// filtering. `path` is `None` only when the channel had no `target`
/// object at all (there is then no path to type its sampler by);
/// `target_node` is `None` when the target or its `node` was absent
/// (the channel is skipped with a diagnostic in both cases).
struct RawAnimChannel {
    sampler: usize,
    path: Option<AnimPath>,
    target_node: Option<usize>,
}

/// Parses `animations[]` into canonical clips (ADR-0005), after nodes
/// so channel target nodes validate against `node_count`.
///
/// Rules (all decided here and pinned by the `glb_import` tests):
///
/// * Clip `name` defaults to `""` (a non-string name diagnoses and
///   also yields `""`). Absent `channels`/`samplers` arrays parse as
///   empty; a channel referencing a sampler is then out of bounds.
/// * Samplers: `input`/`output` must be non-negative accessor indices
///   and `interpolation` must be `STEP`, `LINEAR`, or `CUBICSPLINE`
///   (absent defaults to `LINEAR`); any other interpolation string or
///   a non-string value is
///   `Err(InvalidAccessor("unsupported animation interpolation"))`.
///   Every declared sampler is read and stored (`clip.samplers` keeps
///   declaration order), including samplers no kept channel uses.
/// * Times: the `input` accessor must be `SCALAR`/`f32` (`5126`) with
///   `count >= 1`; every time must be finite and the sequence
///   non-decreasing (glTF calls for ascending times; equal neighbours
///   are tolerated). Empty, non-finite, and decreasing inputs all
///   fail with
///   `Err(InvalidAccessor("animation times must be finite and non-decreasing"))`.
/// * Output typing: a glTF sampler carries no type of its own, so the
///   output variant comes from the consuming channel's `path`
///   (`translation`→`VEC3`→[`AnimOutputs::Translation`],
///   `rotation`→`VEC4`→[`AnimOutputs::Rotation`],
///   `scale`→`VEC3`→[`AnimOutputs::Scale`],
///   `weights`→`SCALAR`→[`AnimOutputs::Weights`]). All channels
///   referencing one sampler must agree on the path, otherwise
///   `Err(InvalidAccessor(..))` (one sampler can hold only one typed
///   output list). A sampler referenced by no channel with a path
///   (unreferenced, or referenced only by a target-less channel) is
///   typed by its output accessor instead: `SCALAR`→`Weights`,
///   `VEC4`→`Rotation`, `VEC3`→`Translation` (the documented default
///   for the ambiguous `VEC3` case). Channels later skipped for a
///   missing node / `weights` / duplication still type their sampler.
/// * Counts: for `translation`/`rotation`/`scale`, the output count
///   must equal the time count for `STEP`/`LINEAR` and `3×` the time
///   count for `CUBICSPLINE` (in-tangent/value/out-tangent triples
///   stored verbatim in declaration order; cubic curves are recorded,
///   not evaluated), else
///   `Err(InvalidAccessor("animation sampler output count does not match input count"))`.
///   `weights` outputs skip this check entirely: the expected count
///   is `times × morph targets`, morph targets are not imported, and
///   the morph count is therefore unknown — the flattened values are
///   stored as-is (see the channel rule below).
/// * Channels: `sampler` must be a non-negative index into this
///   clip's samplers (out of bounds is an error). A present `target`
///   must be an object with a `path` of `translation`, `rotation`,
///   `scale`, or `weights` (missing/non-string/unknown paths are
///   `Err(InvalidAccessor("unknown animation channel path"))` or the
///   missing-path analogue). `target.node`, when present, must be a
///   non-negative node index below `node_count` (out of bounds is
///   `Err(InvalidAccessor(..))`). When the whole `target` or its
///   `node` is absent the channel cannot bind to any node, so it is
///   skipped with a diagnostic (glTF makes `target.node` optional;
///   the canonical channel type has no whole-scene target). A present
///   but non-object `target` is a hard error instead.
/// * `weights` channels are skipped (morph targets are not imported
///   in Phase 2) under ONE aggregate diagnostic per clip; their
///   samplers are still stored (typed `Weights`). Skipping never
///   fails the clip.
/// * Duplicate `(node, path)` channels within one clip keep the
///   FIRST channel; later duplicates are skipped with a diagnostic
///   (glTF forbids repeats; the importer tolerates them lossily
///   rather than rejecting an otherwise usable clip).
/// * Rotation keyframes must be finite (reader-enforced) and
///   non-zero: a zero-length value quaternion is
///   `Err(InvalidAccessor("animation rotation keyframe is zero-length"))`.
///   Non-unit but non-zero quaternions are kept verbatim — never
///   silently normalized — with one `non-unit rotation keyframes`
///   diagnostic per sampler (length deviating from `1.0` by more
///   than `1e-6`). For `CUBICSPLINE` only the value entry of each
///   triple is checked; tangents are derivatives and may be zero.
fn parse_animations(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    node_count: usize,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<AnimClip>, ImportError> {
    let Some(animations_value) = root.get("animations") else {
        return Ok(Vec::new());
    };
    let Some(animations) = animations_value.as_array() else {
        return Err(ImportError::InvalidJson(
            "animations must be an array".to_owned(),
        ));
    };
    let mut out = Vec::with_capacity(animations.len());
    for (clip_index, entry) in animations.iter().enumerate() {
        out.push(parse_one_animation(
            root,
            buffers,
            node_count,
            clip_index,
            entry,
            diagnostics,
        )?);
    }
    Ok(out)
}

/// Parses one `animations[i]` entry; see `parse_animations` for rules.
fn parse_one_animation(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    node_count: usize,
    clip_index: usize,
    entry: &Value,
    diagnostics: &mut Vec<String>,
) -> Result<AnimClip, ImportError> {
    let Some(clip_obj) = entry.as_object() else {
        return Err(ImportError::InvalidJson(format!(
            "animation {clip_index} must be an object"
        )));
    };
    let name = match clip_obj.get("name") {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => {
            diagnostics.push(format!(
                "animation {clip_index} name is not a string; using empty name"
            ));
            String::new()
        }
    };
    let raw_samplers = parse_raw_anim_samplers(clip_obj, clip_index)?;
    let raw_channels = parse_raw_anim_channels(
        clip_obj,
        clip_index,
        raw_samplers.len(),
        node_count,
        diagnostics,
    )?;

    // Type each sampler by the (agreeing) path of its referencing
    // channels; skipped channels still count (see parse_animations).
    let mut sampler_paths: Vec<Option<AnimPath>> = vec![None; raw_samplers.len()];
    for channel in &raw_channels {
        let Some(path) = channel.path else {
            continue;
        };
        let Some(slot) = sampler_paths.get_mut(channel.sampler) else {
            continue;
        };
        match *slot {
            None => *slot = Some(path),
            Some(existing) if existing == path => {}
            Some(_) => {
                return Err(ImportError::InvalidAccessor(
                    "animation sampler referenced by channels with incompatible paths",
                ));
            }
        }
    }

    // Kept channels: node-bound, non-weights, first per (node, path).
    let mut channels: Vec<AnimChannel> = Vec::new();
    let mut seen: Vec<(usize, AnimPath)> = Vec::new();
    let mut weights_skipped = 0_usize;
    for (channel_index, raw) in raw_channels.iter().enumerate() {
        let (Some(path), Some(target_node)) = (raw.path, raw.target_node) else {
            continue;
        };
        if path == AnimPath::Weights {
            weights_skipped += 1;
            continue;
        }
        if seen.contains(&(target_node, path)) {
            diagnostics.push(format!(
                "animation {clip_index} channel {channel_index}: duplicate (node {target_node}, {}) channel skipped; keeping first channel",
                anim_path_name(path)
            ));
            continue;
        }
        seen.push((target_node, path));
        channels.push(AnimChannel {
            target_node,
            path,
            sampler: raw.sampler,
        });
    }
    if weights_skipped > 0 {
        diagnostics.push(format!(
            "animation {clip_index}: {weights_skipped} weights channel(s) skipped; morph targets are not imported in Phase 2"
        ));
    }

    let mut samplers: Vec<AnimSampler> = Vec::with_capacity(raw_samplers.len());
    for (sampler_index, raw) in raw_samplers.iter().enumerate() {
        let declared_path = sampler_paths.get(sampler_index).copied().flatten();
        samplers.push(read_anim_sampler(
            root,
            buffers,
            raw,
            declared_path,
            clip_index,
            sampler_index,
            diagnostics,
        )?);
    }

    Ok(AnimClip {
        name,
        channels,
        samplers,
    })
}

/// Parses the raw `samplers[]` of one clip (indices not yet resolved).
fn parse_raw_anim_samplers(
    clip_obj: &Map<String, Value>,
    clip_index: usize,
) -> Result<Vec<RawAnimSampler>, ImportError> {
    let Some(samplers_value) = clip_obj.get("samplers") else {
        return Ok(Vec::new());
    };
    let Some(samplers) = samplers_value.as_array() else {
        return Err(ImportError::InvalidJson(format!(
            "animation {clip_index} samplers must be an array"
        )));
    };
    let mut out = Vec::with_capacity(samplers.len());
    for (sampler_index, entry) in samplers.iter().enumerate() {
        let Some(sampler_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "animation {clip_index} sampler {sampler_index} must be an object"
            )));
        };
        let input =
            sampler_obj
                .get("input")
                .and_then(json_usize)
                .ok_or(ImportError::InvalidAccessor(
                    "animation sampler input must be a non-negative integer",
                ))?;
        let output =
            sampler_obj
                .get("output")
                .and_then(json_usize)
                .ok_or(ImportError::InvalidAccessor(
                    "animation sampler output must be a non-negative integer",
                ))?;
        let interpolation = parse_anim_interpolation(sampler_obj.get("interpolation"))?;
        out.push(RawAnimSampler {
            input,
            output,
            interpolation,
        });
    }
    Ok(out)
}

/// Parses one sampler `interpolation` value (absent ⇒ `LINEAR`).
fn parse_anim_interpolation(value: Option<&Value>) -> Result<Interpolation, ImportError> {
    match value {
        None => Ok(Interpolation::Linear),
        Some(Value::String(text)) => match text.as_str() {
            "STEP" => Ok(Interpolation::Step),
            "LINEAR" => Ok(Interpolation::Linear),
            "CUBICSPLINE" => Ok(Interpolation::CubicSpline),
            _ => Err(ImportError::InvalidAccessor(
                "unsupported animation interpolation",
            )),
        },
        Some(_) => Err(ImportError::InvalidAccessor(
            "unsupported animation interpolation",
        )),
    }
}

/// Parses the raw `channels[]` of one clip, emitting the
/// missing-target/node skip diagnostics (see `parse_animations`).
fn parse_raw_anim_channels(
    clip_obj: &Map<String, Value>,
    clip_index: usize,
    sampler_count: usize,
    node_count: usize,
    diagnostics: &mut Vec<String>,
) -> Result<Vec<RawAnimChannel>, ImportError> {
    let Some(channels_value) = clip_obj.get("channels") else {
        return Ok(Vec::new());
    };
    let Some(channels) = channels_value.as_array() else {
        return Err(ImportError::InvalidJson(format!(
            "animation {clip_index} channels must be an array"
        )));
    };
    let mut out = Vec::with_capacity(channels.len());
    for (channel_index, entry) in channels.iter().enumerate() {
        let Some(channel_obj) = entry.as_object() else {
            return Err(ImportError::InvalidJson(format!(
                "animation {clip_index} channel {channel_index} must be an object"
            )));
        };
        let sampler =
            channel_obj
                .get("sampler")
                .and_then(json_usize)
                .ok_or(ImportError::InvalidAccessor(
                    "animation channel sampler must be a non-negative integer",
                ))?;
        if sampler >= sampler_count {
            return Err(ImportError::InvalidAccessor(
                "animation channel sampler index out of bounds",
            ));
        }
        let Some(target_value) = channel_obj.get("target") else {
            diagnostics.push(format!(
                "animation {clip_index} channel {channel_index}: target node missing; channel skipped"
            ));
            out.push(RawAnimChannel {
                sampler,
                path: None,
                target_node: None,
            });
            continue;
        };
        let Some(target_obj) = target_value.as_object() else {
            return Err(ImportError::InvalidAccessor(
                "animation channel target must be an object",
            ));
        };
        let path_value = target_obj.get("path").ok_or(ImportError::InvalidAccessor(
            "animation channel target missing path",
        ))?;
        let path = parse_anim_path(path_value)?;
        let target_node = match target_obj.get("node") {
            None => {
                diagnostics.push(format!(
                    "animation {clip_index} channel {channel_index}: target node missing; channel skipped"
                ));
                None
            }
            Some(node_value) => {
                let node = json_usize(node_value).ok_or(ImportError::InvalidAccessor(
                    "animation channel target node must be a non-negative integer",
                ))?;
                if node >= node_count {
                    return Err(ImportError::InvalidAccessor(
                        "animation channel target node out of bounds",
                    ));
                }
                Some(node)
            }
        };
        out.push(RawAnimChannel {
            sampler,
            path: Some(path),
            target_node,
        });
    }
    Ok(out)
}

/// Parses one channel `target.path` string.
fn parse_anim_path(value: &Value) -> Result<AnimPath, ImportError> {
    let Some(text) = value.as_str() else {
        return Err(ImportError::InvalidAccessor(
            "unknown animation channel path",
        ));
    };
    match text {
        "translation" => Ok(AnimPath::Translation),
        "rotation" => Ok(AnimPath::Rotation),
        "scale" => Ok(AnimPath::Scale),
        "weights" => Ok(AnimPath::Weights),
        _ => Err(ImportError::InvalidAccessor(
            "unknown animation channel path",
        )),
    }
}

/// The glTF spelling of an [`AnimPath`] (for diagnostics).
fn anim_path_name(path: AnimPath) -> &'static str {
    match path {
        AnimPath::Translation => "translation",
        AnimPath::Rotation => "rotation",
        AnimPath::Scale => "scale",
        AnimPath::Weights => "weights",
    }
}

/// Reads one sampler's times and outputs; see `parse_animations`
/// for the typing and counting rules.
#[allow(clippy::too_many_arguments)]
fn read_anim_sampler(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    raw: &RawAnimSampler,
    declared_path: Option<AnimPath>,
    clip_index: usize,
    sampler_index: usize,
    diagnostics: &mut Vec<String>,
) -> Result<AnimSampler, ImportError> {
    let times = read_anim_times(root, buffers, raw.input)?;
    let path = match declared_path {
        Some(path) => path,
        None => infer_anim_output_path(root, raw.output)?,
    };
    let outputs = match path {
        AnimPath::Translation => {
            let values = read_vec3_f32(root, buffers, raw.output, "non-finite animation output")?;
            check_anim_output_count(values.len(), &times, raw.interpolation)?;
            AnimOutputs::Translation(values)
        }
        AnimPath::Scale => {
            let values = read_vec3_f32(root, buffers, raw.output, "non-finite animation output")?;
            check_anim_output_count(values.len(), &times, raw.interpolation)?;
            AnimOutputs::Scale(values)
        }
        AnimPath::Rotation => {
            let values = read_vec4_f32(root, buffers, raw.output, "non-finite animation output")?;
            check_anim_output_count(values.len(), &times, raw.interpolation)?;
            validate_rotation_keyframes(
                &values,
                raw.interpolation,
                clip_index,
                sampler_index,
                diagnostics,
            )?;
            AnimOutputs::Rotation(values)
        }
        // Morph count unknown (morphs unimported): no count check.
        AnimPath::Weights => {
            let values = read_scalar_f32(root, buffers, raw.output, "non-finite animation output")?;
            AnimOutputs::Weights(values)
        }
    };
    Ok(AnimSampler {
        times,
        interpolation: raw.interpolation,
        outputs,
    })
}

/// Reads and validates sampler times (non-empty, finite, non-decreasing).
fn read_anim_times(
    root: &Map<String, Value>,
    buffers: &BufferSet<'_>,
    accessor_index: usize,
) -> Result<Vec<f32>, ImportError> {
    let invalid =
        || ImportError::InvalidAccessor("animation times must be finite and non-decreasing");
    let times = read_scalar_f32(
        root,
        buffers,
        accessor_index,
        "animation times must be finite and non-decreasing",
    )?;
    if times.is_empty() {
        return Err(invalid());
    }
    for (previous, next) in times.iter().zip(times.iter().skip(1)) {
        if next < previous {
            return Err(invalid());
        }
    }
    Ok(times)
}

/// Types an unreferenced sampler's output by accessor type (see
/// `parse_animations`): `SCALAR`→weights, `VEC4`→rotation,
/// `VEC3`→translation.
fn infer_anim_output_path(
    root: &Map<String, Value>,
    accessor_index: usize,
) -> Result<AnimPath, ImportError> {
    let accessor = get_accessor(root, accessor_index)?;
    match accessor.ty.as_str() {
        "SCALAR" => Ok(AnimPath::Weights),
        "VEC3" => Ok(AnimPath::Translation),
        "VEC4" => Ok(AnimPath::Rotation),
        other => {
            // Rejects unknown types with the shared accessor message;
            // recognized-but-unusable types (VEC2, MAT4) fall through to
            // the animation-specific error.
            components_for_type(other)?;
            Err(ImportError::InvalidAccessor(
                "unsupported animation sampler output accessor type",
            ))
        }
    }
}

/// Requires `actual` outputs for `times_len` keyframes (`3×` for
/// `CUBICSPLINE`, whose triples are stored verbatim).
fn check_anim_output_count(
    actual: usize,
    times: &[f32],
    interpolation: Interpolation,
) -> Result<(), ImportError> {
    let multiplier = if interpolation == Interpolation::CubicSpline {
        3
    } else {
        1
    };
    let expected = times
        .len()
        .checked_mul(multiplier)
        .ok_or(ImportError::InvalidAccessor(
            "animation sampler output count does not match input count",
        ))?;
    if actual != expected {
        return Err(ImportError::InvalidAccessor(
            "animation sampler output count does not match input count",
        ));
    }
    Ok(())
}

/// Validates rotation value keyframes: zero-length is an error,
/// non-unit (beyond `1e-6` in length) diagnoses once per sampler and
/// keeps the values as-is. `CUBICSPLINE` checks only each triple's
/// value entry (index `≡ 1 (mod 3)`); tangents may be zero.
fn validate_rotation_keyframes(
    values: &[[f32; 4]],
    interpolation: Interpolation,
    clip_index: usize,
    sampler_index: usize,
    diagnostics: &mut Vec<String>,
) -> Result<(), ImportError> {
    let mut non_unit = false;
    for (index, quat) in values.iter().enumerate() {
        if interpolation == Interpolation::CubicSpline && index % 3 != 1 {
            continue;
        }
        let length_squared: f32 = quat.iter().map(|component| component * component).sum();
        if length_squared <= 0.0 {
            return Err(ImportError::InvalidAccessor(
                "animation rotation keyframe is zero-length",
            ));
        }
        if (length_squared.sqrt() - 1.0).abs() > 1e-6 {
            non_unit = true;
        }
    }
    if non_unit {
        diagnostics.push(format!(
            "animation {clip_index} sampler {sampler_index}: non-unit rotation keyframes kept as-is (not normalized)"
        ));
    }
    Ok(())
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
        // 5121 resolves so normalized TEXCOORD_0 accessors can read;
        // the UV reader is what gates it to UVs only.
        assert_eq!(component_size(5121).ok(), Some(1));
        assert_eq!(
            component_size(5120),
            Err(ImportError::UnsupportedComponentType(5120))
        );
    }

    #[test]
    fn components_for_supported_types() {
        assert_eq!(components_for_type("SCALAR").ok(), Some(1));
        assert_eq!(components_for_type("VEC2").ok(), Some(2));
        assert_eq!(components_for_type("VEC3").ok(), Some(3));
        // MAT4 resolves (16 components) for skin inverse bind matrices;
        // readers for other attributes still gate it by expected type.
        assert_eq!(components_for_type("MAT4").ok(), Some(16));
        assert_eq!(
            components_for_type("MAT3"),
            Err(ImportError::InvalidAccessor("unsupported accessor type"))
        );
    }

    #[test]
    fn element_readers_reject_short_slices() {
        assert_eq!(
            f32_at(&[0, 0], 0),
            Err(ImportError::InvalidAccessor("accessor element too small"))
        );
        assert_eq!(
            u8_at(&[], 0),
            Err(ImportError::InvalidAccessor("accessor element too small"))
        );
        assert_eq!(u8_at(&[7], 0).ok(), Some(7));
        assert_eq!(u16_at(&[1, 0], 0).ok(), Some(1));
        assert_eq!(u32_at(&[2, 0, 0, 0], 0).ok(), Some(2));
    }
}
