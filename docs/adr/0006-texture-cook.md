# ADR 0006 — Texture cook pipeline: decode → mips → KTX2 (staged)

Status: **PROPOSED** (2026-12-11). Design + evidence only; no code in
this ADR. Implementation slices follow separately.
Scope/gates: spec §6.5 line 254 (KTX2/Basis or BC desktop / ASTC-ETC2
mobile, mipmaps in correct color space, `.dabipak` later), §6.3 line
244 (cache key = source + dependency hashes + importer version +
settings + schema + target), §6.6 lines 258–260 (bounded sizes,
positive + malformed fixtures). Source facts:
`docs/research/texture-cook-ktx2.md` (this change; crates.io API +
KTX2 spec + wgpu docs fetched 2026-12-11, probes in
`/tmp/opencode/texture-probe/`), ADR-0005 (canonical texture types),
`crates/dabi_assets/src/lib.rs` (CookKey/content-addressed cache,
VERIFIED scoped, `PROGRESS.md:78`).

## Context

Canonical textures today store **source-encoded bytes verbatim**:
`TextureData::source = Embedded{bytes, mime}` are PNG/JPEG copy-outs
from GLB/FBX containers (`crates/dabi_asset_types/src/lib.rs:151-158`;
Fox.glb PNG = 26,764 B, textured_cube.fbx PNG = 630 B — research note
§4.0). Nothing decodes, resizes, or GPU-compresses them; the renderer
has no texture upload path yet (ADR-0005 consequences). Spec §6.5
requires cooked, hardware-appropriate encodings so runtime upload is a
memcpy into the right `TextureFormat`, with no blocking decode in the
frame loop.

Evidence gathered (research note, all 2026-12-11):

- `image` 0.25.10 (MIT OR Apache-2.0, MSRV 1.88) with
  `default-features = false, features = ["png","jpeg"]` **VERIFIED** by
  probe: decoded the real Fox PNG (1024×1024 RGB8), built an 11-level
  mip chain, JPEG round-trip ok, corrupt PNG → clean error
  ("Invalid PNG signature."). Pure-Rust path, no native build.
- `ktx2` 0.5.0 (Apache-2.0) is a **parser/validator only — it has no
  writer API** (README + `lib.rs` fetched). Its `Reader` **VERIFIED**
  by probe against an upstream 1024×512/11-level KTX2 sample. So
  "cook with the ktx2 crate" is not an available option; a KTX2 writer
  is new code we own, validated by this Reader.
- `basis-universal` 0.3.1 (MIT OR Apache-2.0; last release 2023-11-02)
  **VERIFIED** by probe on this Linux host: vendored C++ compiles via
  `cc` with no system-library installs; 4×4 RGBA → `.basis` blob
  (116 B, **not** KTX2 magic) → transcode to raw BC7 (16 B) and
  ASTC-4×4 (16 B) blocks succeeds. But its `Compressor::init/process`
  are `unsafe fn`, it is ~3 years without a release, and cross-host
  (Windows/macOS) builds are NOT VERIFIED.
- No crates named `astc-encode` or `bcdec` exist (crates.io 404).
  ASTC *encoding* in Rust today means `ctt-astcenc` 0.6.1 (2026-10-28,
  vendored ARM astcenc bindings under the `ctt` umbrella) — fetched
  claims only, **NOT probed, native build**. `astc-decode` 0.3.1 and
  `bcdec_rs` 0.2.1 are decode-only. `texpresso` 2.0.2 (pure Rust, MIT)
  encodes only BC1–BC5 (no BC7/ETC2/ASTC/KTX2 per its README roadmap).
  `texture-compressor` 0.2.4 (2026-11-04) advertises pure-Rust raw
  BC1/3/4/5/6H/7 blocks with a safe public API — **NOT probed**.
- KTX2 spec (fetched, v2.0.5 draft 2026-07-09): header + Index + Level
  Index + DFD + per-level data; `supercompressionScheme` 0=None,
  1=BasisLZ, 2=Zstd, 3=ZLIB (per-level independent); `*_SRGB*`
  vkFormats must carry `KHR_DF_TRANSFER_SRGB` in the DFD; mip
  generation for sRGB should follow **EOTF → scale → EOTF⁻¹**.
  Relevant vkFormats: `R8G8B8A8_SRGB (43)`, `BC7_SRGB_BLOCK (146)`,
  `ETC2_R8G8B8A8_SRGB_BLOCK (152)`, `ASTC_4x4_SRGB_BLOCK (158)`.
- wgpu 31.0.1 (docs.rs fetched): `Bc7RgbaUnormSrgb` needs
  `TEXTURE_COMPRESSION_BC`; ETC2/EAC need `TEXTURE_COMPRESSION_ETC2`;
  `Astc{block,channel}` needs `TEXTURE_COMPRESSION_ASTC` (or HDR).
  Compressed formats are therefore **opt-in per device** at runtime,
  with an uncompressed fallback — which is why cooked blobs are
  per-target.
- This host has no Android SDK/NDK or mobile device
  (`PROGRESS.md:14`), so mobile runtime claims cannot be verified here.

## Decision (staged)

Cooking is a **separate deterministic transform** from import:
canonical source bytes stay the source of truth (ADR-0005); cooked
cooked KTX2 blobs are derived, regenerable, cache-published artifacts keyed
by `CookKey`. Three stages, each independently shippable; a stage
starts only when the previous stage's exit criteria pass.

### Stage 1 — now (desktop-first, uncompressed KTX2)

Pipeline per texture: **decode (image crate, png/jpeg features only) →
mip chain → hand-written KTX2 container (`supercompressionScheme = 0`,
`vkFormat = R8G8B8A8_SRGB` for SRGB maps, `R8G8B8A8_UNORM` otherwise)
→ publish to `dabi_assets`**.

- The KTX2 writer is **our code** (no writer crate is adopted): minimal
  deterministic writer for scheme 0 + known vkFormats, DFD built per
  KTX2 spec §3.10. Exit criterion: every cooked blob round-trips
  through `ktx2::Reader` (pinned `=0.5.0`) in tests, incl. Fox PNG
  (1024²) and the 4×4 checker fixture; malformed-source fixtures
  (truncated PNG, zero-dimension header) error by texture name.
- **Fallback if DFD validation fails in the implementing slice:** cook
  output degrades to PNG-per-mip-level blobs (same CookKey/settings,
  `vkFormat` none) and the texture-cook gate item stays BLOCKED on the
  container — decision recorded in that slice, not silently shipped.
  (Rationale: decode+mips is probed-verified today; the container is
  the one unverified new-code risk.)
- Mips: halving chain to 1×1, `max_dimension` cap from settings.
  Color handling: for `ColorSpace::SRgb` maps, linearize with a
  256-entry LUT → resize (Triangle) in linear → re-encode sRGB per
  level (KTX2 §3.10.2 path). For `Linear`/`Unknown` maps, filter in
  encoded space (no guessing sRGB-ness for FBX/OBJ data — ADR-0005).
  Direct sRGB-byte filtering (what the probe did) is accepted **only**
  as the Unknown-case behavior, never for labeled sRGB maps.
  Normal-map renormalization and anisotropic filtering are deferred.
- Settings recorded (and keyed, below): `format`, `mip_mode`
  (`linear_lut_srgb` | `encoded`), `filter`, `max_dimension`,
  `color_space` as labeled at cook time.

### Stage 2 — BC7 desktop compression (bake-off, then adopt one)

Goal: `vkFormat = BC7_SRGB_BLOCK (146)` KTX2 (scheme 0) for desktop
target, blocks fed into the **same Stage-1 container writer**.
Candidates, in probe order:

1. `texture-compressor` 0.2.4 — pure-Rust raw BC7 blocks, safe public
   API (upstream claim), MSRV 1.98 ≤ toolchain 1.100. **Probe first**
   (4×4 + Fox-size smoke, determinism check); if it builds clean under
   `#![forbid(unsafe_code)]` consumers and output decodes sanely via
   `bcdec_rs` in tests, prefer it.
2. `basis-universal` =0.3.1 — already probe-verified for block
   transcode, but `.basis` output ≠ KTX2, native C++ per cook host,
   unsafe API needs a narrow wrapper crate (`// SAFETY:` + tests;
   ufbx precedent), release stale since 2023-11-02. Adopt only if (1)
   fails probe/quality, via UASTC→BC7 transcode into our container
   (never ship `.basis` blobs as "KTX2").
3. `ctt` bc7enc/BC7F/ISPC backends — strongest encoders upstream, but
   native/prebuilt-ISPC complexity; revisit only if (1)/(2) quality
   (measured on fixtures, not vibes) is insufficient.

Stage-2 exit criteria: BC7 KTX2 round-trips via `ktx2::Reader`;
wgpu upload of `Bc7RgbaUnormSrgb` with
`TEXTURE_COMPRESSION_BC` on the RTX 3070 (headless probe) samples
pixel-correct on a golden fixture; wrong-format rejection is a cook
error, not a silent fallback. **Until then the Phase-2 "texture COOK
(KTX2)" gate item remains BLOCKED for compressed desktop output**
(Stage 1 uncompressed KTX2 does not close it — it closes only the
decode+container half).

### Stage 3 — mobile ASTC/ETC2 (blocked on encoder proof + device)

- ASTC: `ctt-astcenc` 0.6.1 (ARM astcenc bindings, native) is the
  encoder candidate; basis-transcode ASTC-4×4 is a probed-but-
  quality-unverified stopgap. **Honest blocker:** neither encoder has
  been probed in this workspace, astcenc-class encoders are native
  per-cook-host builds, block-size choice (4×4…12×12) is a
  quality/size profile decision, and there is no Android SDK/device
  on this host to verify wgpu `TEXTURE_COMPRESSION_ASTC` availability
  or upload. ASTC cook stays **BLOCKED** until (a) a probed encoder
  build on a cook host, (b) KTX2 read-back, and (c) a mobile/device
  or wgpu-feature-matrix verification exist.
- ETC2: basis transcoder enum exists (fetched); etcpak via `ctt`
  exists (fetched). Same blocked status as ASTC; ETC2 is the wgpu
  fallback target where ASTC is unavailable (`TEXTURE_COMPRESSION_ETC2`).
- Mobile targets cook **additional blobs** (`target` in CookKey);
  desktop BC7 blobs are never silently submitted to a mobile runtime.

### CookKey integration (all stages)

Per-texture cook (whole-scene cook folds the per-texture keys as
dependencies via `hash_parts`, per `dabi_assets` docs):

- `source` = the texture's encoded bytes (`Embedded.bytes`, or
  external file bytes resolved by the cook crate under path-safety
  rules — importers still never fetch).
- Dependency fold (via `hash_parts` into the source input): texture
  `name`, `ColorSpace` label, and decoded dims when known — a
  relabel/rename must invalidate the cooked blob.
- `importer_id = "texture_cook"`, `importer_version` = cook-crate
  version **plus encoder backend id/version** (e.g.
  `basis-universal-0.3.1-efg` vs `texture-compressor-0.2.4` vs
  `uncompressed`) — encoder changes must re-cook.
- `settings_json` = canonical JSON of the settings above (format,
  mip_mode/filter, max_dimension, quality/effort, srgb mapping).
- `schema_version` = a cook-output schema constant owned by the cook
  slice (bump on any KTX2 writer lay-out change; starts at 1).
- `target` = target string (`"desktop-bc7"`, `"mobile-astc"`,
  `"desktop-rgba8"` for Stage 1…), matching `CookKey::compute`'s
  existing target field (`dabi_assets/src/lib.rs:149-161`).

### Failure modes (cook errors, never silent substitution)

- Corrupt/truncated PNG/JPEG → error naming the texture
  (probe evidence: `Format error decoding Png: Invalid PNG signature.`).
- Unsupported source encoding (anything beyond png/jpeg features:
  WebP/EXR/KTX2-source/hand-16-bit) → cook error + diagnostic; import
  keeps canonical bytes, runtime falls back per-scene policy later.
- Dimension/memory bombs → pre-decode header checks + settings caps
  (spec §6.6): reject zero dims, cap `max_dimension` and total decoded
  bytes before allocating the mip chain.
- Encoder unavailable on the cook host (no C++ toolchain for native
  backends) → distinct error; Stage-1 uncompressed path must remain
  available without any native encoder.
- Partial failure publishes nothing: `AssetCache::put` only after
  encode+container succeed (store's torn-entry = `Corrupt`, never
  wrong bytes). Previous valid blob remains addressable by its old key
  (fallback policy lives in the cook crate, per `dabi_assets` docs).

## Consequences

- New dependencies (when slices land): `image` (exact pin after
  re-verification, minimal features), `ktx2` (reader, tests/runtime
  validation), Stage-2 encoder TBD by bake-off. `imagequant` is
  excluded (GPL-3.0-or-later palette quantizer — wrong tool, wrong
  license for this workspace); `squish` excluded (archived).
- `dabi_asset_types` unchanged in Stage 1–2: cooked blobs are
  sidecars in `dabi_assets`, referenced by digest. Whether
  `.dabiscene` should reference cooked digests instead of inline
  `Embedded` bytes is the ADR-0005 revisit trigger — decide in the
  Stage-1 slice; do not grow JSON byte bloat as the cooked format.
- Renderer texture slice (later) owns: feature negotiation
  (`TEXTURE_COMPRESSION_BC/ETC2/ASTC`), KTX2 level→`write_texture`
  upload, NPOT-BC sizing rules. None of that is authorized here.
- `.dabipak` bundling (spec §6.5) consumes cooked KTX2 blobs later;
  nothing in this ADR pre-commits pak lay-out beyond "cooked blob =
  KTX2 bytes in the content-addressed store".

### Explicit non-goals

GPU upload/sampling; Basis `.basis` as a shipped format; ETC1S/BasisLZ
supercompression (scheme 1) and Zstd scheme 2 containers; HDR/BC6H
cook; normal-map-aware filtering beyond the sRGB/encoded split;
texture atlases; runtime transcoding (`basisu` crate) — revisit only
for preview paths.

## Alternatives considered

- **Keep PNG bytes + mip metadata (no container rewrite):** simplest,
  zero writer risk, but runtime pays PNG decode + resize per texture
  (violates §6.5's no-blocking-decode rule) and never reaches GPU
  compression. Retained only as the Stage-1 fallback if the DFD
  writer fails validation.
- **Adopt `ktx2-rw` (KTX-Software from source via CMake):** provides
  real KTX2 write + Basis, but builds C++ from source with network on
  first build, 5,037 downloads, 0.2.4 — heavy, and NOT probed.
  Revisit if hand-writer + `ktx2` Reader validation proves painful.
- **Ship `.basis` blobs + runtime transcode (`basisu`/`basis-universal`
  transcoder):** one blob for all targets is attractive, but the
  workspace would ship Binomial's container instead of standard KTX2,
  pay transcode CPU at load, and hinge on a stale binding. Rejected
  for cook v1; basis remains a Stage-2 block *encoder* candidate only.
- **BC3 via `texpresso` now:** pure Rust and simple, but BC3 is not
  the spec's desktop BC7 target and texpresso has no KTX2/ASTC/ETC2.
  Acceptable only as a temporary desktop block format if Stage 2
  stalls — recorded here so that compromise is explicit, not accidental.
- **Decode-to-linear storage (cook stores linear pixels, GPU samples
  `Unorm`):** doubles container size vs sRGB-labelled storage for
  color maps and mislabels the data; rejected — linearize only
  *inside* mip generation, store sRGB-encoded levels with honest
  `vkFormat`/DFD.

## Revisit triggers

- Stage-1 writer fails `ktx2::Reader` validation → fallback decision
  (PNG-per-level) or `ktx2-rw` re-evaluation, recorded in that slice.
- Stage-2 bake-off probe completes → pin exact encoder version +
  backend string in `importer_version`; update this ADR's status.
- A mobile target/device or Android SDK appears → unblock ASTC
  encoder probe (`ctt-astcenc` vs basis transcode) and
  `TEXTURE_COMPRESSION_ASTC` feature verification.
- Renderer texture slice starts → NPOT-BC upload sizing, per-level
  upload from KTX2 Level Index, and feature fallback matrix become
  decidable; cooked-format set may grow (e.g. BC6H for HDR).
- `.dabiscene` sidecar migration (ADR-0005 trigger) → cooked digests
  replace inline bytes; CookKey dependency folding becomes scene-level.
- Any KTX2 writer lay-out change → bump cook schema_version; old
  blobs remain addressable under old keys.
