# Research note — Texture cook: KTX2 / GPU compression encoder path (Phase 2)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: only facts actually seen on fetched pages / produced by the local
probes are stated; anything not fetched or not probed is marked
NOT VERIFIED. Scratch probes live outside the workspace:
`/tmp/opencode/texture-probe/` (`probe_image/`, `probe_basis/`,
`probe_ktx2read/`, `fox.png`, `test_tex.ktx2`, `tiny.basis`, `*_run.log`).
No workspace code, `Cargo.toml`, or lockfile was changed by this research;
no commits were made.

Spec anchors (master prompt, `/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md`):

- §6.5 line 254: "Produce KTX2/Basis or hardware-appropriate texture
  encodings: BC family desktop, ASTC/ETC2 mobile, target-dependent
  fallbacks. Distinguish source container from supported GPU compression.
  Build mipmaps in correct color space, normal-map-aware filtering, mesh
  LODs, … Use `.dabipak` versioned indexed bundles … no I/O or blocking
  decoding in hot frame loop."
- §6.3 line 244: content-addressed cache key = source hash + dependency
  hashes + importer version + settings + schema + target.
- §6.6 lines 258–260: bounded sizes/rations, positive + malformed fixtures.

Workspace anchors (read 2026-12-11):

- ADR-0005 (`docs/adr/0005-canonical-texture-uv-animation.md`): textures
  are `TextureData { name, source: Embedded{bytes,mime} | External{…},
  width: Option, height: Option, color_space }`; KTX2 encoding explicitly
  a non-goal of that ADR (lines 299–303); embedded bytes serialize as a
  JSON number array in `.dabiscene` (bloat warning, lines 127–134);
  cache/cook keys must include texture bytes (lines 282–288).
- `crates/dabi_asset_types/src/lib.rs:139-180`: `ColorSpace::{SRgb,
  Linear, Unknown=default}`; `TextureSource::Embedded` bytes are
  "raw encoded image bytes (e.g. PNG/JPEG as stored in source)".
- `crates/dabi_assets/src/lib.rs:124-161`: `CookKey::compute(source,
  importer_id, importer_version, settings_json, schema_version, target)`
  over length-prefixed SHA-256 parts; dependencies folded via
  `hash_parts` by a future cook crate (lines 138–141); no
  previous-valid fallback in the store itself (lines 60–64).
- `PROGRESS.md:84-86`: Phase 2 gate remaining includes "texture COOK
  (KTX2) not started"; `PROGRESS.md:14`: no Android SDK/NDK on this host.
- Fixture textures: Fox.glb embedded PNG is 26,764 B (bufferView 7,
  byteOffset 119904, verified locally §4); textured_cube.fbx embedded
  PNG is 630 B per the ufbx probe (`fixtures/fbx/MANIFEST.md:6`,
  `docs/research/fbx-ufbx-probe.md:155`) — not re-extracted in this pass.

Decision this note supports: ADR-0006 (`docs/adr/0006-texture-cook.md`,
PROPOSED). One-line outcome: **Stage 1 = `image`-crate decode + mip chain
+ hand-written uncompressed KTX2 (RGBA8 sRGB) validated by the `ktx2`
Reader; BC7 desktop and ASTC/ETC2 mobile compression are later stages and
remain BLOCKED until a container-writing encoder path is proven end-to-end
(encode → KTX2 read-back → wgpu upload).** The `ktx2` crate cannot write
KTX2 files (§2) — that tentative assumption is corrected by evidence.

## 1. Candidate crates — crates.io evidence (2026-12-11)

Method: `GET https://crates.io/api/v1/crates/<name>` and
`/api/v1/crates/<name>/<version>` and search
(`?q=…&per_page=10`), all with a `User-Agent: DabiEngine-research/0.1`
header. Versions below are `max_stable_version` unless noted. "Downloads"
is the crate-total counter from the same API response.

### 1.1 Named candidates from the task

| Crate | Exists? | Max stable (published) | License (version endpoint) | MSRV | Downloads (total) | Native build? | What it actually is (upstream-stated, fetched) |
|---|---|---|---|---|---|---|---|
| `image` | yes | **0.25.10** (2026-03-10) | MIT OR Apache-2.0 | 1.88.0 | 289,067,427 | No system lib for png/jpeg (pure-Rust `png`/`zune-jpeg` deps); other default formats pull more deps | Image decode/encode/process. Features include `png`, `jpeg`, …; `default` = `rayon` + `default-formats` (avif/bmp/dds/exr/gif/hdr/ico/jpeg/png/pnm/qoi/tga/tiff/webp). **Probe VERIFIED** (§4.1). |
| `ktx2` | yes | **0.5.0** (2026-04-19) | Apache-2.0 | 1.56 | 7,067,096 | No (pure Rust, `no_std` + `std` feature) | "**Parser** for the ktx2 texture container format" (crates.io description; README trunk "Features: Async reading / Parsing / Validating / DFD / Key-value"). **Reader only — no writer API exists** (§2, §4.3). |
| `basis-universal` | yes | **0.3.1** (2023-11-02) | MIT OR Apache-2.0 | — (none listed) | 713,520 | **Yes**: `-sys` crate compiles vendored Binomial C++ via `cc` (`build.rs` fetched, §1.3) | Bindings for Basis Universal supercompressed GPU texture codec. Safe-ish wrapper over C++: `Compressor::init/process` are `unsafe fn` (fetched `compressor.rs`). Output is a **`.basis` blob, not a KTX2 file** (probe §4.2: magic check false). Transcoder emits BC7/ASTC/etc. blocks. |
| `basis-universal-sys` | yes | **0.3.1** (2023-11-02) | MIT OR Apache-2.0 | — | 716,766 | Yes (same `build.rs`) | The `-sys` half; vendored C++ sources listed in §1.3. |
| `astc-encode` | **no** | — | — | — | — | — | `GET /api/v1/crates/astc-encode` → **HTTP 404** (2026-12-11). No such crate name exists. |
| `astc-decode` (actual name found) | yes | **0.3.1** (2021-06-19) | Apache-2.0 | — | 201,115 | No (pure Rust) | README (fetched): "A software ASTC decoder in rust, which supports ASTC LDR profile." **Decode-side only; not an encoder.** |
| `ctt-astcenc` (actual ASTC encoder binding found, §1.2) | yes | **0.6.1** (2026-10-28) | `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` | 1.90 | 141,510 | Yes (vendored astcenc bindings, per `ctt` README) | ARM astcenc encoder under the `ctt` unified bindings (§1.2). **NOT probed.** |
| `bcdec` | **no** | — | — | — | — | — | `GET /api/v1/crates/bcdec` → **HTTP 404**. |
| `bcdec_rs` (actual name found) | yes | **0.2.1** (2026-10-22) | MIT | — | 485,794 | No (pure Rust, `no_std`) | `lib.rs` (fetched): "A safe, no_std, pure Rust port of bcdec" — `bc1(…)…bc7(…)` **decode** functions only. |
| `texpresso` | yes | **2.0.2** (2025-05-26) | MIT | — | 207,879 | No (pure Rust; README claims `no_std`) | "A pure Rust texture compression suite". README roadmap fetched: BC1/BC2/BC3, BC4/BC5 done; **BC6H/BC7 unchecked, ETC2/EAC unchecked, ASTC unchecked, KTX/KTX2 containers unchecked**. CLI reads/writes DDS; lib = raw blocks. **NOT probed.** |
| `squish` | yes (stable) | **1.0.0** (2018-09-10); newest `2.0.0-beta1` (2021-11-15, prerelease) | MIT | — | 23,106 | No (pure Rust) | README (fetched): "Archival note … Further development has been moved to texpresso." BC1/2/3/4/5 compressor+decompressor, CLI. Superseded; do not adopt. |
| `imagequant` | yes | **4.4.1** (2025-07-13) | **GPL-3.0-or-later** | 1.65 | 1,583,476 | Yes (C libimagequant via `imagequant-sys` 4.1.0 (2025-07-07), features `capi/threads`) | 24/32-bit → 8-bit **palette** quantization for lossy PNG/GIF. Irrelevant to GPU block compression, and GPL-3.0-or-later conflicts with this workspace's MIT OR Apache-2.0 distribution terms (license text as listed by crates.io; not legal advice). **Exclude.** |

Platform support claims: crates.io descriptions for the rows above make
no per-platform matrix claims, and no upstream platform list was fetched
for `basis-universal`/`texpresso` beyond the READMEs quoted — so platform
support beyond "compiled and ran on this Linux x86_64 host in the probes
of §4" is **NOT VERIFIED** for every candidate. `basis-universal` README
(fetched) says only: "These bindings should be production-ready" and
recommends `[profile.dev.package."basis-universal-sys"] opt-level = 3`.
Maintenance signal: `basis-universal(-sys)` 0.3.1 is the last release
(2023-11-02); GitHub API for `aclysma/basis-universal-rs` shows
`pushed_at 2024-04-28`, `archived: false` — i.e. unmaintained for ~2.5
years at retrieval date, though the probe (§4.2) still builds and runs.

### 1.2 Additional candidates found by crates.io search (2026-12-11)

Searches run: `astc`, `bc7`, `bcdec`, `basis universal`, `ktx2`,
`texture compression`. Hits relevant to a cook encoder (only the first
group had READMEs fetched; the rest are search-result lines, NOT VERIFIED
beyond name/version/date/downloads):

| Crate | Max stable (published) | License | MSRV | Downloads | Fetched claim |
|---|---|---|---|---|---|
| `texture-compressor` | **0.2.4** (2026-11-04) | MIT OR Apache-2.0 | 1.98 | 79,733 | README `main` fetched: "Encode decoded pixels into GPU block-compressed BC1, BC3, BC4, BC5, BC6H and BC7 … It returns raw blocks; it does not decode image files, generate mipmaps, or write texture containers." Deterministic; native+WASM; unsafe confined to private SIMD module (upstream claim). **NOT probed.** |
| `ctt` | **0.6.1** (2026-10-28) | MIT OR Apache-2.0 OR Zlib | 1.90 | 121,279 | README `trunk` fetched: unified `Encoder` trait over bc7enc-rdo (`encoder-bc7enc`), BC7F (`encoder-bc7f`), Intel ISPC (`encoder-intel`), etcpak (`encoder-etcpak`), Compressonator (`encoder-amd`), **astcenc (`encoder-astcenc`)**. Default features include `ispc-prebuilt`. Native builds per backend. **NOT probed.** Repo `cwfitzgerald/ctt`, pushed 2026-12-10. |
| `ctt-astcenc` | **0.6.1** (2026-10-28) | `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` | 1.90 | 141,510 | ASTC encoder backend of `ctt` (above). The only crates.io ASTC *encoder* binding found. **NOT probed; native build not attempted.** |
| `basisu` | **0.1.1** (2026-12-08) | Apache-2.0 | 1.87 | 59,657 total (587 for 0.1.1) | README `master` fetched: "pure-Rust transcoder … reads a `.ktx2` or `.basis` … transcodes it, at load time" to BC7/ASTC/ETC/PVRTC/RGBA32; "The encoder is the upstream `basisu` toolchain." **Runtime decode side only — not a cook encoder.** Very young (0.1.1 published 3 days before retrieval). **NOT probed.** |
| `ktx2-rw` | **0.2.4** (2025-11-11) | MIT OR Apache-2.0 | — | 5,037 | README `master` fetched: high-level KTX2 read/write + Basis; "The library builds KTX-Software from source, so you need CMake (3.15 or later), C/C++ compiler, Internet connection (for first build to download source)"; platform table claims Windows/macOS/Linux/Android/iOS (upstream claim, NOT VERIFIED). Heaviest build of the set. **NOT probed.** |
| `mipple` | 0.9.102 (2026-11-18) | — (search line only) | — | 1,395 | Search description only: BC1/BC3/BC4/BC5/BC6H/BC7 encoder with KTX2+Zstd output. **NOT fetched, NOT probed — do not rely on this row.** |
| `bcndecode-sys` | 0.1.2 (2024-06-14) | — (not fetched) | — | 31,416 | Search line: "Rust bindings to bcdec" — decode-side C bindings. Not pursued (decode-only). |

### 1.3 `basis-universal-sys` native-build evidence (fetched)

`https://raw.githubusercontent.com/aclysma/basis-universal-rs/master/basis-universal-sys/build.rs`
(fetched 2026-12-11) starts with `cc::Build`, `--std=c++11`, and compiles
vendored sources under `vendor/basis_universal/…` including
`encoder/basisu_bc7enc.cpp`, `encoder/basisu_enc.cpp`,
`encoder/basisu_frontend.cpp`, `transcoder/basisu_transcoder.cpp`, with
`.define("BASISD_SUPPORT_KTX2_ZSTD", "0")`. So: a C++ compiler (`cc`
crate) is required on the *cook host*, no system library and no network
fetch are needed (sources vendored in the crate), and the probe in §4.2
confirmed this on this host with only the stock GCC 16.2.1 present.
Cross-compilation (Windows/macOS cook hosts) is **NOT VERIFIED**.

### 1.4 API-shape notes that affect adoption (fetched/probed)

- `image` 0.25: `FilterType` moved — probe compile error verbatim in
  §4.1 (`image::FilterType` unresolved; correct path
  `image::imageops::FilterType`). Minimal cook feature set should be
  `default-features = false, features = ["png", "jpeg"]` (probe used
  exactly this) to avoid pulling avif/exr/tiff/webp decoders into the
  cook path.
- `ktx2` 0.5 `Level` exposes `data` as a **field**, not a method
  (probe error §4.3). `Reader::new` validates header/DFD/level index
  eagerly (lib.rs fetched) — suitable as a read-back validator for a
  future hand-written writer, **not** as a writer.
- `basis-universal`: `Compressor::init` and `Compressor::process` are
  `unsafe fn` ("Passing invalid parameters may cause undefined
  behavior", fetched `compressor.rs`). Workspace policy forbids unsafe
  in high-level crates, so adoption needs a narrow wrapper crate with
  `// SAFETY:` + tests (ufbx precedent, `PROGRESS.md:76`), or a
  safe-API encoder. `texture-compressor` advertises a safe public API
  with unsafe confined upstream — **upstream claim, NOT VERIFIED by probe**.

## 2. KTX2 format facts (spec fetched 2026-12-11)

Source actually opened: **https://github.khronos.org/KTX-Specification/ktxspec.v2.html**
(KTX 2.0 specification, "version 2.0.5 (draft), 2026-07-09"; "KTX 2.0
ratified by the Khronos Board of Promoters Aug 14th, 2020"). Facts below
are from §2–§3.10 of that fetched document.

- **Container layout**: 12-byte identifier
  `AB 4B 54 58 20 32 30 BB 0D 0A 1A 0A` ("«KTX 20»"), then header fields
  `vkFormat, typeSize, pixelWidth, pixelHeight, pixelDepth, layerCount,
  faceCount, levelCount, supercompressionScheme` (all `UInt32`), an
  Index (`dfd/kvd/sgd` offset+length; sgd are `UInt64`), a Level Index
  array of `{byteOffset, byteLength, uncompressedByteLength}` (`UInt64`
  ×3) per level — index 0 is the base (largest) level, while mip level
  *data* is stored smallest-first — then DFD, optional key/value data,
  optional Supercompression Global Data, then the Mip Level Array with
  `mipPadding` aligning each level to `lcm(texel_block_size, 4)`.
- **`vkFormat`** names the GPU format (Vulkan enum); `VK_FORMAT_UNDEFINED
  (0)` is only for universal (BasisLZ/UASTC/ETC1S) data whose real format
  is in the DFD. Numeric values cross-checked against the `ktx2` crate's
  `enums.rs` (repo `BVE-Reborn/ktx2`, `trunk`, fetched 2026-12-11):
  `R8G8B8A8_SRGB = 43`, `BC7_SRGB_BLOCK = 146`,
  `ETC2_R8G8B8A8_SRGB_BLOCK = 152`, `ASTC_4x4_SRGB_BLOCK = 158`. The
  probe sample file (§4.3) parsed as `R8G8B8A8_UINT` with raw
  `vkFormat = 41`, consistent with that enum table.
- **DFD (Data Format Descriptor)** is required and describes texel-block
  dimensions, bytes-per-plane, samples, color model, primaries and
  transfer function. Normative restriction (§3.10.1): if `vkFormat` is a
  `*_SRGB*` format, `transferFunction` **must** be `KHR_DF_TRANSFER_SRGB`;
  UASTC is `colorModel = KHR_DF_MODEL_UASTC (166)` with
  `vkFormat = UNDEFINED` and "must be transcoded … before being uploaded".
- **Supercompression** (`supercompressionScheme`): `0` None, `1` BasisLZ
  (ETC1S slices + SGD codebooks; `uncompressedByteLength` must be 0),
  `2` Zstandard, `3` ZLIB. Applied **independently per mip level**
  ("to permit streaming and random access to the levels"); supercompressed
  data must be inflated before GPU sampling (BasisLZ inflation+transcode
  combined). Stage 1 below uses scheme 0, so no runtime inflation exists.
- **Mip/color-space rule** (§3.10.2, fetched verbatim essence): for EOTF
  color spaces (including sRGB), applications should decode with the EOTF
  before sampling/filtering and "**mipmap generation should use the path
  EOTF → scaling → EOTF⁻¹**". This is the spec basis for the linear-space
  mip trade-off in ADR-0006: filtering sRGB-encoded bytes directly gives
  wrong averages at high-contrast edges.
- **Block-format sizing**: level byte lengths are whole blocks
  (`num_blocks = ceil(dim / block_dim)`); the spec notes Direct3D 11
  requires BCn level-0 width/height multiples of 4 and that encoders pad
  partial blocks. How wgpu 31 wants NPOT BC mip uploads sized is
  **NOT VERIFIED** (no wgpu upload probe in this pass).

Why GPU-compressed data matters for wgpu: BC7 is fixed 8 bits/pixel and
BC1/ETC2-RGB 4 bits/pixel versus 32 bits/pixel for RGBA8 — a 4–8× saving
in GPU memory and upload bandwidth, decompressed by the texture unit with
zero CPU decode in the frame loop (spec §6.5's "no I/O or blocking
decoding in hot frame loop"). The cost is moved to cook time (offline
encode per target) and to one cooked blob per target format.

### wgpu 31.0.1 compressed formats (docs.rs fetched 2026-12-11)

Source opened: **https://docs.rs/wgpu-types/31.0.1/wgpu_types/enum.TextureFormat.html**
(`TextureFormat`, crate `wgpu-types 31.0.1`). Compressed variants that
exist, with the feature each doc entry says must be enabled:

- BC: `Bc1RgbaUnorm{,Srgb}`, `Bc2RgbaUnorm{,Srgb}`, `Bc3RgbaUnorm{,Srgb}`,
  `Bc4RUnorm`, `Bc4RSnorm`, `Bc5RgUnorm`, `Bc5RgSnorm`,
  `Bc6hRgbUfloat`, `Bc6hRgbFloat`, `Bc7RgbaUnorm`, `Bc7RgbaUnormSrgb` —
  each: "`Features::TEXTURE_COMPRESSION_BC` must be enabled"
  (`TEXTURE_COMPRESSION_BC_SLICED_3D` additionally for 3D).
- ETC2/EAC: `Etc2Rgb8Unorm{,Srgb}`, `Etc2Rgb8A1Unorm{,Srgb}`,
  `Etc2Rgba8Unorm{,Srgb}`, `EacR11Unorm/Snorm`, `EacRg11Unorm/Snorm` —
  each: "`Features::TEXTURE_COMPRESSION_ETC2` must be enabled".
- ASTC: single variant `Astc { block: AstcBlock, channel: AstcChannel }`
  (16 bytes/block) — "`TEXTURE_COMPRESSION_ASTC` or
  `TEXTURE_COMPRESSION_ASTC_HDR` must be enabled".

So: on Android/mobile, ASTC is **feature-gated in wgpu** — the runtime
must request `TEXTURE_COMPRESSION_ASTC` (or HDR) and fall back (cook a
second target blob, e.g. ETC2 or RGBA8) where the device does not expose
it. Whether any specific mobile device exposes it is **NOT VERIFIED**
(no Android SDK/device on this host, `PROGRESS.md:14`). KTX2 `vkFormat`
mapping for uploads: `VK_FORMAT_BC7_SRGB_BLOCK (146)` →
`TextureFormat::Bc7RgbaUnormSrgb`; `ASTC_4x4_SRGB_BLOCK (158)` →
`Astc{block: 4x4, channel: Srgb}` (exact `AstcBlock/AstcChannel` variant
names NOT fetched — verify in the renderer slice);
`R8G8B8A8_SRGB (43)` → `Rgba8UnormSrgb`.

## 3. What "cook" must do (pipeline definition)

Input: `TextureData` with `Embedded{bytes, mime}` (PNG/JPEG today) or a
resolved `External` file. Output: one cooked blob per *(texture, target)*
stored in `dabi_assets` under a `CookKey` (§6.3/line 244). Steps:

1. **Decode** encoded bytes → RGBA8 (or channel-appropriate) pixels.
   Failure here = cook error naming the texture (§4.1 corrupt-PNG line).
2. **Mip chain**: halve (max 1) to 1×1; filter in *linear* space for
   sRGB-labeled color maps (EOTF→scale→EOTF⁻¹, §2), in encoded space for
   Linear/Unknown maps (normal-map renormalization deferred).
3. **Encode** per target: Stage 1 RGBA8 raw rows; Stage 2 BC7 blocks
   (desktop); Stage 3 ASTC/ETC2 blocks (mobile).
4. **Container**: wrap levels in KTX2 (`supercompressionScheme = 0`),
   `vkFormat` + DFD matching the color space; validate by reading back
   with the `ktx2` Reader in tests.
5. **Publish**: `AssetCache::put(cook_key, ktx2_bytes)` only after all
   steps succeed — no partial blobs (store's `.meta` commit-point
   semantics in `dabi_assets` lib.rs).

## 4. Compile probes (all in `/tmp/opencode/texture-probe/`, 2026-12-11)

Host: Linux x86_64, `rustc/cargo 1.100.1`, GCC/G++ 16.2.1, CMake 4.5.1
(present but unused). No system packages were installed (no sudo/apt).
Probe sources are the files under the three probe dirs; commands and
outputs below are verbatim from `*_run.log` (plus the two compile errors
that were fixed during the probe — recorded, not hidden).

### 4.0 Fixture extraction (Python, read-only on workspace)

```text
$ python3 (parse fixtures/glb/Fox.glb JSON chunk + BIN chunk)
json chunk 16156 bin chunk 146668 b'BIN\x00'
bufferView {'buffer': 0, 'byteOffset': 119904, 'byteLength': 26764} png len 26764
  magic b'\x89PNG\r\n\x1a\n' sha256 61c8b109ee7f8bf262791933380fafb1465f7b51cbe6472c2d21eff0b31f83a1
bin end 162852 file len 162852
$ file /tmp/opencode/texture-probe/fox.png
PNG image data, 1024 x 1024, 8-bit/color RGB, non-interlaced
```

(The GLB JSON itself says `images: [{'mimeType': 'image/png',
'bufferView': 7}]`, `textures: [{'sampler': 0, 'source': 0}]` — parsed
locally from the fixture, same values as `fixtures/MANIFEST.md:416`.)

### 4.1 Probe A — `image` 0.25.10 decode + mip resize — **PASS**

Project: `probe_image`, dependency exactly
`image = { version = "=0.25.10", default-features = false, features = ["png", "jpeg"] }`.
Program: `load_from_memory_with_format(Png)` the extracted Fox PNG,
`resize(…, FilterType::Triangle)` mip 1, full RGBA8 halving chain to 1×1,
JPEG encode→decode round-trip on a 4×4 image, corrupt-PNG error path.

First build failed (recorded verbatim, then fixed by moving the import):

```text
error[E0432]: unresolved import `image::FilterType`
 --> src/main.rs:1:77
  | use image::{DynamicImage, … FilterType};
  |                                                                             ^^^^^^^^^^ no `FilterType` in the root
```

Fix: `use image::imageops::FilterType;` (image 0.25 API move, §1.4).
Re-run output (verbatim):

```text
input_bytes=26764 path=/tmp/opencode/texture-probe/fox.png
decoded: width=1024 height=1024 color=Rgb8 bytes_len=3145728
mip1: width=512 height=512 color=Rgb8 bytes_len=786432
chain level=0 1024x1024 bytes=4194304
chain level=1 512x512 bytes=1048576
chain level=2 256x256 bytes=262144
chain level=3 128x128 bytes=65536
chain level=4 64x64 bytes=16384
chain level=5 32x32 bytes=4096
chain level=6 16x16 bytes=1024
chain level=7 8x8 bytes=256
chain level=8 4x4 bytes=64
chain level=9 2x2 bytes=16
chain level=10 1x1 bytes=4
chain_levels=11 total_rgba_bytes=5592404
jpeg_roundtrip: encoded_bytes=631 decoded 4x4 color=Rgb8
corrupt_png_error: Format error decoding Png: Invalid PNG signature.
PROBE_IMAGE_OK
```

Caveats: (a) this chain filters in **encoded (sRGB-byte) space** because
`image::imageops::resize` operates on stored bytes — it proves mechanics,
**not** color correctness (§2/§3 step 2 still to implement);
(b) JPEG was round-tripped from an encoder-generated 4×4, not decoded
from a workspace JPEG fixture (none exists in fixtures today).

### 4.2 Probe B — `basis-universal` 0.3.1 encode 4×4 → transcode — **PASS (native C++ build)**

Project: `probe_basis`, dependency exactly `basis-universal = "=0.3.1"`.
Program: build a 4×4 RGBA8 checker, `CompressorParams` with
`UASTC4x4`, `set_generate_mipmaps(false)`, encode, print blob
size/magic, transcode level 0 to `BC7_RGBA`, `ASTC_4x4_RGBA`, `RGBA32`.
Command: `timeout 600 cargo run --quiet` (completed well inside the
timeout; no apt/sudo needed — the `-sys` crate compiles its vendored C++
with the stock `cc`/`c++`).

Verbatim output (`/tmp/opencode/texture-probe/probe_basis_run.log`):

```text
input 4x4 RGBA bytes=64
compressor_init=true
compressor_process=Ok
basis_file_len=116 first16_hex=[73, 42, 13, 00, 4d, 00, a0, 4e, 27, 00, 00, 00, ba, da, 01, 00]
basis_file_size=116 bits_per_texel=0
is_ktx2_magic=false
transcode BC7_RGBA ok len=16 first8=[60, ff, 3f, 00, 00, f8, ff, 03]
transcode ASTC_4x4_RGBA ok len=16 first8=[42, 04, 03, 00, 00, 00, 40, 00]
transcode RGBA32 ok len=64 first8=[ff, 00, 00, ff, 00, 00, ff, ff]
PROBE_BASIS_OK
```

Findings: (1) the encoder path **compiles and runs** on this Linux host —
vendored C++ via `cc`, no system library install, no network at build
time beyond crates.io downloads; (2) output is a **116-byte `.basis`
file whose first bytes are `sB\x13\x00…`, NOT KTX2 magic**
(`is_ktx2_magic=false`) — ADR-0006 must not claim "basis-universal
writes KTX2"; it writes `.basis`, and a KTX2 container (BasisLZ scheme 1
or a transcoded BC7/ASTC `vkFormat` file) still has to be produced by
code we do not yet have (hand-written container, §3 step 4, or
`ktx2-rw`'s CMake-built KTX-Software, NOT probed); (3) transcoding to
raw BC7 (16 B = one 4×4 block) and ASTC-4×4 (16 B) blocks works, which
is the block payload a BC7/ASTC KTX2 level would carry.

### 4.3 Probe C — `ktx2` 0.5.0 Reader read-back — **PASS (reader only)**

Project: `probe_ktx2read`, dependency exactly `ktx2 = "=0.5.0"`.
Input: upstream sample `test_tex.ktx2` downloaded from
`https://raw.githubusercontent.com/BVE-Reborn/ktx2/trunk/data/test_tex.ktx2`
(2,796,740 B; `file`: "Khronos KTX2 texture, 1024 x 512, 11 mipmaps,
R8G8B8A8_UINT"; header fields parsed locally: `vkFormat=41, typeSize=1,
1024×512×0, layerCount=0, faceCount=1, levelCount=11,
supercompressionScheme=0`).

First build failed (recorded, then fixed `l.data()` → `l.data`):

```text
error[E0599]: no method named `data` found for struct `Level<'a>` …
help: remove the arguments
   | … l.data.len() …
```

Verbatim run output:

```text
ktx2_reader_ok header=Header { format: Some(R8G8B8A8_UINT), type_size: 1, pixel_width: 1024, pixel_height: 512, pixel_depth: 0, layer_count: 0, face_count: 1, level_count: 11, supercompression_scheme: None, index: Index { dfd_byte_offset: 344, dfd_byte_length: 92, kvd_byte_offset: 436, kvd_byte_length: 100, sgd_byte_offset: 0, sgd_byte_length: 0 } } levels=11
 level0 len=2097152
 level1 len=524288
 level2 len=131072
 level3 len=32768
 level4 len=8192
 level5 len=2048
 level6 len=512
 level7 len=128
 level8 len=32
 level9 len=8
 level10 len=4
PROBE_KTX2READ_OK
```

This verifies the `ktx2` crate as a **read-back validator** for a future
hand-written writer (uncompressed RGBA8, scheme 0, 11 levels). It does
**not** verify any writer — none exists in the crate (§1.1). A
hand-written minimal KTX2 writer was **not** probed in this pass
(DFD construction from the spec is implementation-slice work; see
ADR-0006 Stage 1 exit criteria). **NOT VERIFIED.**

## 5. Color-space / mip-order conclusion (evidence-based)

- KTX2 spec §3.10.2 (fetched, §2): mip generation for sRGB/EOTF data
  should go EOTF-decode → scale → EOTF-encode.
- Probe A filtered encoded bytes directly — convenient, and wrong at
  high-contrast edges for sRGB color maps (averaging gamma-encoded
  values darkens transitions).
- Cost of doing it right for 8-bit sources is small: a 256-entry
  linearize LUT (and its inverse), applied per level for
  `ColorSpace::SRgb` textures only. `Linear` data (roughness/metallic)
  filters natively; `Unknown` (FBX/OBJ today) must not be silently
  treated as sRGB — ADR-0006 keeps encoded-space filtering there and
  puts the mode in the cook key/settings (§6.3) so relabeling re-cooks.
- The GPU side needs no conversion if the cooked format is sRGB:
  `Rgba8UnormSrgb` / `Bc7RgbaUnormSrgb` decode sRGB→linear at sample
  time (wgpu docs fetched, §2). Cook must therefore store **encoded**
  bytes per level and tell the truth in `vkFormat`/DFD.

## 6. Summary table — decision inputs for ADR-0006

| Stage | Path | Evidence status |
|---|---|---|
| Decode PNG/JPEG + mip chain | `image` 0.25.10, `default-features=false + ["png","jpeg"]` | **VERIFIED** by probe (§4.1) on real Fox PNG; color-correct (linear) filtering NOT yet implemented — mechanics only. |
| Uncompressed KTX2 container | hand-written writer (new code) + `ktx2` 0.5.0 Reader validation in tests | Writer **NOT VERIFIED** (does not exist yet); Reader **VERIFIED** (§4.3). Fallback: PNG-per-level blob if DFD validation fails in the implementing slice. |
| BC7 desktop blocks | (a) `basis-universal` 0.3.1 UASTC→transcode BC7; (b) `texture-compressor` 0.2.4 raw BC7; (c) `ctt` bc7enc/BC7F/ISPC backends | (a) blocks **VERIFIED** 4×4 on Linux (§4.2), but `.basis`≠KTX2, native C++, unsafe API, stale (2023). (b)(c) **NOT VERIFIED** (fetched claims only). Container write still owed for all three. |
| ASTC mobile blocks | (a) basis transcode `ASTC_4x4_RGBA`; (b) `ctt-astcenc` 0.6.1 (ARM astcenc bindings) | (a) 4×4 block **VERIFIED**, quality/scale **NOT VERIFIED**; (b) **NOT VERIFIED**, native, young. No mobile device/SDK here → runtime side **BLOCKED**. |
| ETC2 mobile blocks | basis transcode `ETC2_RGBA` (enum seen fetched); `ctt` etcpak backend | Enum existence fetched; encode **NOT probed**; runtime **BLOCKED** as above. |
| BC3-only fallback | `texpresso` 2.0.2 pure-Rust BC1–BC5 | Upstream README claim only; **NOT probed**; BC3 ≠ spec's BC7 desktop target. |
| Runtime decode helpers | `bcdec_rs` (BC decode), `astc-decode` (ASTC LDR decode), `basisu` (Basis transcode) | Decode-side only (fetched); not needed if GPU decompresses — only for CPU preview/thumbnail paths. Not part of cook v1. |
| Excluded | `imagequant` (GPL-3.0-or-later, palette), `squish` (archived/superseded), `ktx2-rw` (CMake-from-source KTX-Software build; possible later fallback, NOT probed) | §1.1/§1.2. |

## 7. Open questions carried into ADR-0006 (all NOT VERIFIED here)

1. Hand-written KTX2 DFD for `R8G8B8A8_SRGB` and `BC7_SRGB_BLOCK` —
   must round-trip through `ktx2::Reader` (it validates DFD eagerly).
2. wgpu upload sizing for NPOT BC mip levels and per-level
   `queue.write_texture` with KTX2 level lengths — renderer slice.
3. `basis-universal` build on Windows/macOS cook hosts, and the
   unsafe-wrapper crate shape under the `#![forbid(unsafe_code)]`
   policy.
4. ASTC encoder choice (`ctt-astcenc` native vs basis 4×4 transcode)
   and block-size profile — needs a device or at least a probed build;
   blocked on SDK/device availability.
5. Whether cooked blobs should live only in `dabi_assets` (referenced
   by `CookKey` digest from the canonical scene) vs inside
   `.dabiscene` — ADR-0005 revisit trigger ("when the content-addressed
   cache lands, move Embedded bytes to hashed sidecars"); the cache
   has now landed (`PROGRESS.md:78`), so the texture slice should
   decide this explicitly.
