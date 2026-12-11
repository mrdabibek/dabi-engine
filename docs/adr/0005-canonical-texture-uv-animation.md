# ADR 0005 — Canonical UV, texture, skin, and animation representation (Phase 2+)

Status: Proposed decision record (2026-12-11). Design only; no code in this
ADR. Implementation slices follow separately.
Scope/gates: spec §6.1 (texture rows, line 220), §6.2 line 233 (OBJ
normals/UVs), §6.3 line 242 (canonical fidelity) and line 244 (content-
addressed cache keys), §6.6 line 260 (textured-FBX baseline), §8 line 287
(skeletal/blend/IK — later). Source facts:
`docs/research/canonical-texture-anim-sources.md` (this change) and
`docs/research/fbx-ufbx-probe.md`.

## Context

The Phase 2 gate needs textured FBX + GLB imports represented, not merely
accepted. Today the canonical types cannot represent the data:

- `MeshData` (`crates/dabi_asset_types/src/lib.rs:48-61`) has only
  name/positions/normals/indices/bounds — no UVs, no material binding, no
  skin weights. The crate scope note (`lib.rs:19-22`) states textures,
  skins, animations, and morph targets "are not represented yet; importers
  must report such source data as diagnostics rather than silently dropping
  it (spec §6.3)".
- `MaterialData` (`lib.rs:105-110`) has only `name` +
  `base_color_factor`. `CanonicalScene` (`lib.rs:165-174`) has only
  name/nodes/meshes/materials — no textures, animations, or skins.

Every importer therefore drops this data with a diagnostic (verified in
source, 2026-12-11):

| Importer | Dropped today | Evidence |
|---|---|---|
| GLB / glTF | `animations`, `skins`, `textures`, `images` arrays diagnosed, never imported; external image files never read | `crates/dabi_import/src/lib.rs:50-52`, `:82-87`, `note_unsupported_top_level` `:911-954` |
| OBJ | `vt` parsed/validated/counted, values discarded; mesh↔material binding unrepresentable; MTL beyond `Kd` counted only | `crates/dabi_import/src/obj.rs:27-30`, `:589-593`; MTL subset `:51-55` |
| FBX (ufbx 0.11.7) | textures, UV sets, anim stacks, skin/blend deformers, lights, cameras aggregated diagnostics; mesh↔material binding unrepresentable | `crates/dabi_import/src/fbx.rs:78-80`, `:316-318`, `:611-648` |

Meanwhile the loaders already expose the data (probe-verified,
`docs/research/fbx-ufbx-probe.md` §5): ufbx reports embedded texture
content (`content_len > 0` on 3 of 7 probe files), an anim stack
(`Take 001`), and `pbr.base_color.texture` presence; glTF carries
bufferView-embedded PNG/JPEG bytes plus `mimeType` (research note §1).
The blocker is purely canonical representation. This ADR decides that
representation. GPU texture upload/sampling, KTX2 encoding, skinning
execution, and animation playback are explicitly separate later slices.

## Decision

Additive fields on the existing canonical types, all with
`#[serde(default)]` (see Migration). One coherent shape per area:

### UVs — single parallel array (Phase 2); layers deferred

```rust
pub struct MeshData {
    // ... existing fields ...
    /// Per-vertex UVs parallel to `positions`; empty = no UVs.
    /// Layer 0 only in Phase 2 (see Alternatives).
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    /// Index into `CanonicalScene::materials`, or `None`.
    /// (Needed so a texture-bearing material can attach to a mesh at all.)
    #[serde(default)]
    pub material: Option<usize>,
}
```

Invariant (enforced by importers, documented on the type): `uvs` is either
empty or `uvs.len() == positions.len()`, mirroring the existing
normals-parallel-to-positions convention (`lib.rs:42-43`). Importer vertex
deduplication keys must grow to include the UV value/index (OBJ builder key
`(position, normal)` at `obj.rs:360`; FBX key `(pos_idx, normal_idx)` at
`fbx.rs:377`) — storing UVs without this splits/merges corners wrongly.

### Textures — scene-level table + material reference

```rust
pub enum TextureSource {
    /// Bytes copied out of the source container at import time.
    Embedded { bytes: Vec<u8>, mime: Option<String> },
    /// Path relative to the scene/source root; never fetched by import.
    External { relative_path: String },
}

pub struct TextureData {
    pub name: String,
    pub source: TextureSource,
    /// Decoded dimensions when known without decoding; otherwise `None`.
    /// (Neither glTF core image objects nor ufbx `Texture` expose dims —
    /// research note §§1-2. Populated by a future decoder slice.)
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// SRgb/Linear/Unknown. glTF base-color textures are sRGB by spec
    /// (§5.22.2, research note §1); FBX/OBJ sources do not label maps, so
    /// importers write `Unknown` rather than guessing. (Spec §6.3 line 244
    /// requires recording texture color space.)
    pub color_space: ColorSpace,
}

pub struct MaterialData {
    // ... existing ...
    /// Index into `CanonicalScene::textures` (base-color map), or `None`.
    #[serde(default)]
    pub base_color_texture: Option<usize>,
}

pub struct CanonicalScene {
    // ... existing ...
    #[serde(default)]
    pub textures: Vec<TextureData>,
    #[serde(default)]
    pub animations: Vec<AnimClip>,
    #[serde(default)]
    pub skins: Vec<SkinData>,
}
```

Sampler state (filter/wrap) and texture transforms are **deferred**:
glTF `samplers` and FBX `wrap_u/wrap_v`/`uv_transform` (research note §2)
are noted as diagnostics in the texture slice and recorded when the
renderer sampling slice needs them. Recording unvalidated enum integers
now, with no consumer, would create false fidelity.

Width/height honesty: the `Option` fields above exist so a later decoder
can fill them without another schema break; importers in this slice write
`None` (glTF/FBX carry no dims in core objects). Do not sniff-decode
headers in the importer slice to fill them.

Embedded-bytes persistence warning: `Vec<u8>` serializes in `.dabiscene`
JSON as a number array (large, diff-hostile). Accepted for this slice
because (a) GLB bufferView images and FBX embedded textures have no
external file to reference — copy-out is the only self-contained option —
and (b) `.dabiscene` is an interim persistence format. Revisit trigger:
when the content-addressed `dabi_assets` cache lands, embedded bytes
should move to hashed sidecar blobs referenced by digest (Decision this
ADR does not make; see Consequences).

### Animation — glTF-shaped channels/samplers

```rust
pub enum AnimPath { Translation, Rotation, Scale, Weights }
pub enum Interpolation { Step, Linear, CubicSpline }

pub struct AnimSampler {
    pub times: Vec<f32>,              // seconds, ascending
    pub interpolation: Interpolation,
    pub outputs: AnimOutputs,         // Translation(Vec<[f32;3]>) |
}                                     // Rotation(Vec<[f32;4]>)    |
                                      // Scale(Vec<[f32;3]>) | Weights(Vec<f32>)
pub struct AnimChannel {
    pub target_node: usize,           // index into CanonicalScene::nodes
    pub path: AnimPath,
    pub sampler: usize,               // index into AnimClip::samplers
}
pub struct AnimClip {
    pub name: String,
    pub channels: Vec<AnimChannel>,
    pub samplers: Vec<AnimSampler>,
}
```

This mirrors glTF §3.11/§5.5-5.8 (channels target node+path; samplers hold
input times + output values + interpolation; valid paths are
`translation`/`rotation`/`scale`/`weights` — research note §1). FBX maps
by baking: ufbx exposes per-component `AnimCurve` keyframes with tangents
and `Interpolation`/`Extrapolation` enums (research note §2); the FBX
importer evaluates/bakes curves into sampler outputs at import (the crate
provides evaluation helpers per the probe doc §2 — exact bake semantics
NOT VERIFIED, to be pinned in the implementation slice). CUBICSPLINE
outputs store in/value/out triples per glTF Appendix C; if FBX baking
cannot supply tangents faithfully for a curve, the importer bakes LINEAR
and says so in a diagnostic — it does not silently relabel.

### Skins — representation sketch only (no implementation in Phase 2)

```rust
pub struct SkinData {
    pub name: String,
    pub joints: Vec<usize>,                 // node indices, joint order
    pub inverse_bind_matrices: Vec<[f32; 16]>, // row-major? column-major?
    pub skeleton: Option<usize>,            // common-root node, if known
}
```

Sketch rationale: glTF §3.7.3 requires `joints` + optional
`inverseBindMatrices` (MAT4 accessor, order matching `joints`) +
optional `skeleton` root (research note §1); ufbx exposes the analogous
cluster bind matrices (`geometry_to_bone`, `bind_to_world`, … — research
note §2). Per-vertex joint indices/weights (`JOINTS_0`/`WEIGHTS_0` in
glTF; `SkinVertex`/`SkinWeight` chains in ufbx) and bind-pose handling
(spec §8, line 287: "Separate bind/rest pose from gameplay transforms")
are deferred with the sketch. Matrix layout/order must be decided in the
skin slice with a nontrivial-transform fixture; this ADR deliberately
does not pin it. Importers keep emitting skin diagnostics until then.

## Migration (counted, 2026-12-11)

`.dabiscene` v1 (`crates/dabi_scene_types/src/lib.rs:20-21`): only version
1 exists; mismatch is a hard error, no migrations yet. Adding
`#[serde(default)]` fields keeps **old v1 JSON loadable** (missing fields
deserialize as empty/`None`) **without a version bump**, and old readers
ignore the new fields (no `deny_unknown_fields` — verified in the derive
at `dabi_asset_types/src/lib.rs:47,104,164`). Honest costs of staying at
v1: (1) a downgrade silently drops textures/animations (data loss on
round-trip through an old binary — acceptable pre-1.0, must be documented
in the scene-types crate docs when implemented); (2) new writes are not
byte-identical to old writes for the same logical scene (expected; the
determinism guarantee in `dabi_scene_types` is per-writer-version).

Rust struct-literal breakage (grep `MeshData\s*\{` / `CanonicalScene\s*\{`
/ `MaterialData\s*\{` over `*.rs`, workspace-wide, 2026-12-11):

| Type | Raw matches | True literals | Exhaustive (break) | `..Default` spread (immune) |
|---|---|---|---|---|
| `MeshData` | 14 | 9 | **8** | 1 (`dabi_asset_types/src/lib.rs:296`) |
| `CanonicalScene` | 8 | 5 | **4** | 1 (`dabi_scene_types/src/lib.rs:126`) |
| `MaterialData` | 7 | 5 | **5** | 0 |

Raw counts include struct definitions, `impl` blocks, and
`-> MeshData {` return-type signatures, which are not literals. The 17
exhaustive literals to update in the implementation slice (add
`uvs: Vec::new()` / `material: None` / `base_color_texture: None` /
`textures: Vec::new()` etc., or convert to `..Default::default()`):

- `MeshData` (8): `crates/dabi_import/src/fbx.rs:334`,
  `crates/dabi_import/src/lib.rs:1713`, `crates/dabi_import/src/obj.rs:468`,
  `crates/dabi_render/examples/render_probe.rs:30`,
  `crates/dabi_render/src/lib.rs:1158`,
  `crates/dabi_render/tests/offscreen_render.rs:16`,
  `crates/dabi_scene/tests/scene_roundtrip.rs:63`,
  `samples/asset_gallery/src/main.rs:300`.
- `CanonicalScene` (4): `crates/dabi_import/src/fbx.rs:123`,
  `crates/dabi_import/src/lib.rs:452`, `crates/dabi_import/src/obj.rs:93`,
  `crates/dabi_scene/tests/scene_roundtrip.rs:84`.
- `MaterialData` (5): `crates/dabi_import/src/fbx.rs:549`,
  `crates/dabi_import/src/lib.rs:1398`, `crates/dabi_import/src/obj.rs:303`,
  `crates/dabi_import/src/obj.rs:511`,
  `crates/dabi_scene/tests/scene_roundtrip.rs:80`.

This is a one-time, mechanical migration — the compiler enumerates it.

## Consequences

### Importer changes (implementation slices, not this ADR)

- **GLB / external glTF:** copy `images[].bufferView` bytes out of the BIN
  buffer (bounds-checked like accessors) into `Embedded{bytes, mime}`
  using the required `mimeType` (research note §1: bufferView images MUST
  define it; PNG/JPEG magic table given there for sniffing fallback).
  External `uri` images record `External{relative_path}` under the same
  URI-safety rules as buffers (`dabi_import/src/lib.rs:66-74`) — recorded,
  never fetched in the texture slice. KTX2 appears only via
  `KHR_texture_basisu` (core glTF 2.0.1 allows PNG/JPEG only); the
  extension spec was NOT fetched this pass, so KTX2 mime handling is
  deferred until that spec is read — importer reports it as a diagnostic
  meanwhile. `textures[]`→materials wiring: `baseColorTexture.index`
  becomes `MaterialData::base_color_texture`; `texCoord != 0` is a
  diagnostic (single-UV decision). `TEXCOORD_0` accessor (VEC2 f32) fills
  `MeshData::uvs`; missing/mismatched lengths are hard errors or
  diagnostics mirroring the normals policy — never silent truncation.
- **FBX (ufbx safe API only):** embedded textures copy out via
  `Texture.content` (`Blob` derefs to `[u8]`; probe measured
  `content_len > 0`, research note §2) while `SceneRoot` lives, matching
  the existing copy-out discipline (`fbx.rs:8-10`). External textures
  (`has_file`, `content` empty — probe §5 external case) record
  `relative_filename` as `External`. `pbr.base_color.texture` (a
  `MaterialMap.texture`) becomes `base_color_texture`; first `uv_sets`
  entry fills `uvs`, further sets diagnosed. No dims/mime from ufbx —
  `width/height = None`, mime sniffed from magic bytes or left `None`
  with a diagnostic. Still no `*_raw` calls; `#![forbid(unsafe_code)]`
  holds (probe doc §8).
- **OBJ/MTL:** store `vt` values into `uvs` (dedup key gains UV index);
  MTL `map_Kd … filename` (research note §3) records
  `External{relative_path}` on the material — recorded, never opened
  (the importer's no-filesystem rule, `obj.rs:3-5`). Texture-map options
  (`-s/-o/-mm …`) are diagnosed as unrecorded in this slice, not parsed
  into a transform. `usemtl` finally binds via `MeshData::material`
  (replacing the `obj.rs:504-507` diagnostic); merged-primitive meshes
  keep the first material with a diagnostic when sources differ (same
  honesty rule as FBX).

### Downstream

- **Cache/cook keys must include texture bytes.** Spec §6.3 line 244:
  cache key = source hash + dependency hashes + importer version +
  settings + schema + target. `Embedded` bytes and `External` paths
  (content, once resolved by the `dabi_assets` slice in flight) are
  dependencies; a texture change must invalidate the cooked scene. The
  `CanonicalScene` serde roundtrip makes the bytes hashable today; the
  `dabi_assets` slice owns the actual keying.
- **Renderer is a later slice.** Texture upload, sampling, sRGB decode,
  and UV plumbing in WGSL are not authorized by this ADR. Until then,
  textured imports render with `base_color_factor` only and tests assert
  canonical data, not pixels.
- **Diagnostics shrink, honestly:** each importer emits its
  "not imported" diagnostic only for what remains unrepresented
  (samplers, extra UV sets, skins execution, morphs), with counts.

### Explicit non-goals

KTX2 encoding/decoding; GPU upload/sampling; morph targets (glTF
`targets`, FBX blend deformers — types deferred, diagnostics stay);
skin execution/bind-pose separation; animation playback, blending,
retargeting, IK (spec §8); external texture fetching at import;
texture transforms and sampler state recording; `.dabiscene` v2.

## Alternatives considered

- **UVs as layers now** (`Vec<UvLayer{name, uvs}>`): faithful to glTF
  `TEXCOORD_n` and FBX `uv_sets`, but every consumer (dedup, renderer,
  cook) pays multi-set complexity before any fixture needs set 1.
  Rejected for Phase 2; the empty/single-array shape migrates to layers
  additively if a `texCoord > 0` fixture arrives (see Revisit).
- **Sidecar asset graph for textures** (textures live outside
  `CanonicalScene`, referenced by ID/path only): avoids `.dabiscene`
  byte bloat and matches content-addressed storage, but embedded GLB/FBX
  textures then have no home until `dabi_assets` exists, and
  `CanonicalScene` would no longer be self-contained for the save/load
  roundtrip that is VERIFIED today (`PROGRESS.md:55`). Deferred to the
  `dabi_assets` decision; inline `Embedded` is the bridge.
- **Generic keyframe-curve animation** (per-node property curves with
  free-form paths): closer to FBX's native `AnimValue`/`AnimCurve`
  scalar curves, but reinvents interpolation/extrapolation semantics and
  distances GLB import (the primary format) for no Phase 2 gain.
  glTF-shaped samplers chosen; FBX bake cost is contained in one importer.
- **Version bump to `.dabiscene` v2 for new fields:** unnecessary churn —
  additive `#[serde(default)]` keeps v1 loadable both directions (with
  the documented downgrade-loss caveat). Bump only on a breaking change
  (field removal/retype), per spec §5 later-phase policy noted in
  `dabi_scene_types/src/lib.rs:12-14`.

## Revisit triggers

- A fixture needs UV set 1+ (`texCoord > 0`, second FBX `uv_set`, lightmap
  UVs): upgrade `uvs` to named layers (breaking Rust API, serde-additive).
- `dabi_assets` content-addressed cache lands: move `Embedded` bytes to
  hashed sidecars; decide `.dabiscene` representation then.
- Renderer texture slice starts: record sampler filter/wrap + transforms;
  populate width/height via a decoder; decide KTX2 after reading
  `KHR_texture_basisu`.
- Skin slice starts: pin inverse-bind matrix layout with a
  nontrivial-transform fixture; add per-vertex joint/weight storage.
- Animation playback (spec §8) starts: validate sampler interpolation
  (STEP/LINEAR/CUBICSPLINE) against golden poses; revisit FBX bake
  fidelity diagnostics.
- Any breaking schema change (removal/retype): bump `.dabiscene` to v2
  with a migration instead of extending v1 additively.
