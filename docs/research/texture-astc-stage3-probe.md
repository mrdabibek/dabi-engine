# Research note — Texture Stage-3 ASTC probe (G4)

Retrieval/probe date: **2026-12-11**. Host: Linux x86_64, `rustc/cargo
1.100.1`, CMake 4.5.1 present but **unused by both probes** (both build via
the `cc` crate). No workspace code, `Cargo.toml`, or lockfile was changed;
no commits; no system installs (no apt/pip/sudo). All scratch work is under
`/tmp/opencode/texture-astc-probe/` (`census/`, `input/`, `out/`,
`probe_basis_astc/`, `probe_ctt_astcenc/`, `probe_ktx2astc_write/`,
`probe_ktx2astc_read/`, `*_run.log`).

Inputs read first: `docs/adr/0006-texture-cook.md` (Stage 3 = ASTC/ETC2
mobile, BLOCKED on encoder proof + device), `docs/research/texture-cook-ktx2.md`
(T2: `basis-universal` 0.3.1 encode to `.basis` + transcode ASTC_4x4 16 B
PASS on 4×4; `ctt-astcenc` unprobed; wgpu ASTC needs
`TEXTURE_COMPRESSION_ASTC`), `docs/research/texture-bc7-stage2-probe.md`
(BC7 hand-KTX2 pattern + DFD cross-check method), and
`crates/dabi_cook/src/lib.rs` (Stage-1/2 writer ASTC must plug into:
`resolve_stored_encoding`, `write_ktx2(levels, vk_format, dfd, alignment)`,
44-byte BC7 DFD at `dfd_bytes_bc7`).

**Outcome in one line: GO for the cook side, BLOCKED for the runtime side.**
Both ASTC routes encode 64×64 correctly on this host and both block streams
wrap into a hand-written `ASTC_4x4_SRGB_BLOCK` KTX2 that the `ktx2` 0.5.0
Reader accepts with a byte-identical DFD (§2, §3). `ctt-astcenc` 0.6.1 is
the recommended encoder: safe public API, arbitrary block size, **2.8 dB
better PSNR than the basis route on the same fixture, and it ships its own
decoder** (used here to measure both). Mobile runtime verification
(wgpu `TEXTURE_COMPRESSION_ASTC` on a device) remains impossible on this
host — no Android SDK/device (`PROGRESS.md:14`).

Spec anchors (master prompt, as cited in T2/ADR-0006): §6.5 line 254 (BC
desktop / ASTC-ETC2 mobile), §6.3 line 244 (cache key), §6.6 lines 258–260.

## 1. Census (crates.io, 2026-12-11)

Method: `GET https://crates.io/api/v1/crates/<name>` (and version endpoint
fields) with `User-Agent: DabiEngine-research/0.1 (texture-astc-probe)`,
plus `cargo search astc` / `ctt-astcenc` and the search endpoint
`?q=astc`. Versions are `max_stable_version`; "native?" = needs a C/C++
toolchain (or CMake) on the cook host. Raw responses: `census/` logs.

| Crate | Max stable (published) | License | MSRV | Downloads | Native? | ASTC relevance |
|---|---|---|---|---|---|---|
| `ctt-astcenc` | **0.6.1** (2026-10-28) | `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` | 1.90 (edition 2024) | 142,197 | **Yes** — vendored ARM astcenc C++ (22 files under `cpp/`), built by `build.rs` via `cc` C++14; **no CMake, no prebuilt objects** (§3.1 verbatim) | **Probed PASS (§3). Recommended pin.** Safe wrappers (`config_init`/`Context::compress`/`decompress` are safe `fn`); x86_64 builds 3 ISA variants (SSE2/SSE4.1/AVX2), aarch64 builds NEON; MSVC flags present in `build.rs` but unverified. |
| `ctt` (umbrella) | 0.6.1 (2026-10-28) | MIT OR Apache-2.0 OR Zlib | 1.90 | 121,664 | Yes (per-backend; default features pull all encoders incl. `ispc-prebuilt`) | Unified `Encoder` incl. astcenc + KTX2 writing (T2 §1.2). Direct `ctt-astcenc` is the narrower dep for ASTC-only; umbrella NOT probed. |
| `astc-encode` | — | — | — | — | — | **Does not exist** (re-verified): API → `{"errors":[{"detail":"crate \`astc-encode\` does not exist"}]}`, HTTP 404. |
| `basis-universal` | 0.3.1 (2023-11-02) | MIT OR Apache-2.0 | — | 714,131 | **Yes** (vendored C++ via `cc`, T2 §1.3) | **Probed PASS at 64×64 (§2)**, ASTC transcode fixed at 4×4 only, via `.basis` intermediate; `unsafe fn init/process`; stale since 2023. Fallback only. |
| `basis-universal-sys` | 0.3.1 (2023-11-02) | MIT OR Apache-2.0 | — | 717,376 | Yes (same) | The `-sys` half (vendored Binomial C++). |
| `astc-decode` | 0.3.1 (2021-06-19) | Apache-2.0 | — | 201,811 | No (pure Rust) | Decode-only LDR ASTC decoder. Not an encoder; not needed here (`ctt-astcenc` decompresses). |
| `basisu` | 0.1.1 (2026-12-08) | Apache-2.0 | 1.87 | 59,802 | No (pure Rust transcoder) | Runtime `.basis`/KTX2→ASTC transcode only; encoder is upstream `basisu` toolchain (T2 §1.2). Not a cook encoder. |
| `imgio` | 0.2.0 (2026-11-22) | Apache-2.0 AND MIT | 1.88 | 597 | No (upstream claim: pure Rust BC/ETC/**ASTC**/PVRTC/Basis + KTX2) | Search-claim only; 597 downloads, very young. **NOT probed — do not adopt on a search-result claim.** Watchlist if a pure-Rust ASTC encoder is ever required. |
| `oxideav-dds` | 0.0.7 (2026-11-07) | MIT | 1.95 | 1,010 | No (upstream claim) | DDS-centric, ASTC LDR codecs claimed. NOT probed; wrong container shape for KTX2 cook. |
| `texpresso` | 2.0.2 (2025-05-26) | MIT | — | 208,262 | No (pure Rust) | BC1–BC5 only; README roadmap leaves ETC2/EAC and ASTC unchecked (T2 §1.1). No ASTC/ETC2 path (§4). |
| `ktx2` | 0.5.0 (2026-04-19) | Apache-2.0 | 1.56 | 7,073,448 | No | Reader/validator only; registry source (enums + DFD generator) is the cross-check oracle used in §2.3/§3.3. |

Also in the `astc` search top-10 (not encoder candidates, recorded so the
search is auditable): `cranpose-basisu` 0.1.0 (13 downloads, patched fork
of `basisu`), `atx_reader`/`atx-core` (Apple ATX container readers, ASTC
payload decode), `mipple` 0.9.102 (BC-only per BC7 probe), `rusty_dds`
0.11.6 (DDS, BC1–7). None probed.

### 1.1 `ctt-astcenc` build requirements (registry source, fetched by cargo)

After `cargo fetch` in the probe project, the crate source at
`~/.cargo/registry/src/index.crates.io-*/ctt-astcenc-0.6.1/` was read:

- `Cargo.toml`: `links = "astcenc"`, edition 2024, `rust-version = "1.90"`,
  `[build-dependencies.cc] version="1" features=["parallel"]`. **No `cmake`
  build-dependency.**
- `build.rs` (verbatim essence): compiles the 22 vendored ARM astcenc
  sources (`cpp/astcenc_*.cpp`, listed in `SOURCES`) with
  `cc::Build::cpp(true).std("c++14")`, define `ASTCENC_NO_INVARIANCE=1`,
  per-ISA symbol renaming of the 10 public API functions, and per-variant
  flags. On `x86_64` it builds **three** static libraries (`astcenc_sse2`
  `-msse2`, `astcenc_sse41` `-msse4.1 -mpopcnt`, `astcenc_avx2`
  `-mavx2 -mpopcnt -mf16c` / MSVC `/arch:AVX2`); on `aarch64` one NEON
  variant; any other arch `panic!("unsupported target architecture: …")`.
  Runtime dispatch picks AVX2 → SSE4.1 → SSE2 via
  `is_x86_feature_detected!` (`src/lib.rs`).
- So the cook-host requirement is exactly: **a C++14 compiler reachable by
  the `cc` crate** (the same class of requirement as `basis-universal-sys`
  and `ufbx`). CMake is present on this host (4.5.1) but is never invoked;
  there are no prebuilt objects for this backend (the `ctt` README's
  "prebuilt" note applies only to the ISPC backends). Windows/MSVC and
  macOS builds have flag paths in `build.rs` but are **NOT VERIFIED** here.

## 2. Probe A — basis route at 64×64 (`basis-universal =0.3.1`) — **PASS**

Project `/tmp/opencode/texture-astc-probe/probe_basis_astc/` (dep exactly
`basis-universal = "=0.3.1"`, same pin as T2 `probe_basis`). Input:
`/tmp/opencode/texture-bc7-probe/input/fox64.png` (real Fox fixture PNG
downscaled to 64×64 RGBA by the BC7 probe, Pillow) converted to raw RGBA
(`input/fox64.rgba`, 16,384 B). API copied from the T2 probe
(`/tmp/opencode/texture-probe/probe_basis/src/main.rs`):
`CompressorParams` + `UASTC4x4` + `UASTC_QUALITY_DEFAULT`, no mipmaps →
`.basis` blob → `Transcoder::transcode_image_level(…, ASTC_4x4_RGBA, …)`.

First build failed (recorded, then fixed — the 4th `init` argument is
`channel_count: u8`, not a byte length):

```text
error[E0308]: mismatched types
  --> src/main.rs:15:45
15 |         img.init(&rgba, w as u32, h as u32, rgba.len() as u32);
   |             ----                            ^^^^^^^^^^^^^^^^^ expected `u8`, found `u32`
```

Re-run output (verbatim, `probe_basis_astc_run.log`; hashes unchanged on a
second run — deterministic):

```text
input 64x64 RGBA bytes=16384
compressor_init=true
compressor_process=Ok
encode_ms=55.00
basis_file_len=4196 bits_per_texel=0
wrote /tmp/opencode/texture-astc-probe/out/fox64.basis
transcode ASTC_4x4_RGBA ok len=4096 expected=4096 match=true transcode_ms=0.04 first16=[53, 00, 91, 84, 76, 80, 32, 3e, 00, 00, fc, f6, 6d, db, b6, 6d]
wrote /tmp/opencode/texture-astc-probe/out/fox64_astc4x4.astc sha256_placeholder
transcode ETC2_RGBA ok len=4096 expected_4x4=4096 first16=[ff, 1d, 92, 49, 24, 92, 49, 24, 33, 33, 11, 6c, 00, 00, 00, 00]
transcode RGBA32 ok len=16384 mse_vs_input=12.3372 psnr=37.2187dB
PROBE_BASIS_ASTC_OK
```

- **Size**: ASTC 4×4 = `(64/4)·(64/4)·16 = 4096 B` exactly (8 bpp, 0.250×
  RGBA8). The `.basis` intermediate is 4,196 B (not shippable; §4/ADR-0006).
- First build of the vendored C++ was already warm from the T2 probe
  registry artifacts; encode itself 55.00 ms release at 64² (indicative
  only, no perf claim).
- Quality is measured properly in §3.2 (the basis ASTC blocks decoded by
  the independent `ctt-astcenc` decompressor: **37.1973 dB**, matching the
  basis RGBA32 transcode PSNR 37.2187 dB above — the UASTC intermediate is
  the quality ceiling).

### 2.1 KTX2 wrap (basis blocks) — **PASS**

Hand writer `/tmp/opencode/texture-astc-probe/probe_ktx2astc_write/`
(std-only, mirrors the BC7 probe writer and `dabi_cook::write_ktx2`):
level-0-only 64×64 KTX2, `vkFormat = 158`, 44-byte DFD, level alignment
`lcm(16,4)=16`, `typeSize=1`, `uncompressedByteLength == byteLength`.

DFD derivation from `ktx2` 0.5.0 registry source (not memory):
`enums.rs:225` `ASTC_4x4_SRGB_BLOCK = 158`; `enums.rs` ColorModel
`ASTC = 162`; `dfd/generate.rs:573`
`ASTC_4x4_SRGB_BLOCK => c(Cm::ASTC, Srgb, [4,4,1], 16, Dt::Unorm, &[ASTC_DATA])`
with `ASTC_DATA = 0` (`generate.rs:36`) — i.e. the BC7 44-byte DFD shape
with color model byte 162 instead of 134.

Writer + `file` output (verbatim):

```text
wrote /tmp/opencode/texture-astc-probe/out/fox64_astc4x4.ktx2 total=4256 dfd_offset=104 dfd_len=44 level_offset=160 level_len=4096 padding=12
first32=[ab, 4b, 54, 58, 20, 32, 30, bb, 0d, 0a, 1a, 0a, 9e, 00, 00, 00, 01, 00, 00, 00, 40, 00, 00, 00, 40, 00, 00, 00, 00, 00, 00, 00]
PROBE_KTX2ASTC_WRITE_OK
/tmp/opencode/texture-astc-probe/out/fox64_astc4x4.ktx2: Khronos KTX2 texture, 64 x 64, ASTC_4x4_SRGB_BLOCK
```

(`0x9e = 158` at offset 12; 4,256 B = 160 B header/DFD/padding + 4,096 B
blocks.) Separate validator `probe_ktx2astc_read/` (dep exactly
`ktx2 = "=0.5.0"`, the T2/BC7 pattern) output, verbatim:

```text
file_bytes=4256
header=Header { format: Some(ASTC_4x4_SRGB_BLOCK), type_size: 1, pixel_width: 64, pixel_height: 64, pixel_depth: 0, layer_count: 0, face_count: 1, level_count: 1, supercompression_scheme: None, index: Index { dfd_byte_offset: 104, dfd_byte_length: 44, kvd_byte_offset: 0, kvd_byte_length: 0, sgd_byte_offset: 0, sgd_byte_length: 0 } }
dfd: color_model=Some(ASTC) primaries=Some(BT709) transfer=Some(SRGB) flags=DataFormatFlags(0x0) texel_block_dims=[4, 4, 1, 1] bytes_planes=[16, 0, 0] samples=[SampleInformation { bit_offset: 0, bit_length: 128, channel_type: 0, channel_type_qualifiers: ChannelTypeQualifiers(0x0), sample_positions: [0, 0, 0, 0], lower: 0, upper: 4294967295 }]
crate_generated_dfd: type_size=1 len=44 matches_hand_dfd=true bytes=[2c, 00, 00, 00, 00, 00, 00, 00, 02, 00, 28, 00, a2, 01, 02, 00, 03, 03, 00, 00, 10, 00, 00, 00, 00, 00, 00, 00, 00, 7f, 00, 00, 00, 00, 00, 00, 00, 00, 00, ff, ff, ff, ff]
levels=1
 level0 len=4096 uncompressed_len=4096 prefix_match_raw=true
PROBE_KTX2ASTC_READ_OK
```

As in the BC7 probe, Reader acceptance alone is weak evidence (it does not
cross-validate DFD-vs-vkFormat); the load-bearing checks are
`matches_hand_dfd=true` against the crate's own generator and
`prefix_match_raw=true` against the encoder output.

## 3. Probe B — `ctt-astcenc =0.6.1` direct encode — **PASS**

Project `/tmp/opencode/texture-astc-probe/probe_ctt_astcenc/` (dep exactly
`ctt-astcenc = "=0.6.1"`). API from the registry `src/lib.rs` (safe
wrappers; no `unsafe` in caller code beyond constructing the bindgen
`astcenc_image` struct with a slice-pointer array):

```rust
let cfg = config_init(Profile::LdrSrgb, bx, by, 1, preset, Flags::USE_DECODE_UNORM8)?;
let mut ctx = Context::new(&cfg)?;
ctx.compress(&mut astcenc_image{dim_x, dim_y, dim_z:1, data_type:U8, data: ptrs}, Swizzle::IDENTITY, &mut out)?;
```

Clean first release build: **17.47 s** (three ISA variants of the vendored
C++), no errors, no CMake invocation, no installs. Verbatim run output
(`probe_ctt_run.log`; hashes identical on re-run — deterministic):

```text
input 64x64 bytes=16384
ctt-astcenc 4x4-medium 4x4 preset=60.0 out_len=4096 expected=4096 ms=5.58 first16=[41, 02, 8f, 84, 78, 80, 34, 3e, 00, 00, ab, ae, b6, da, 6a, ab]
ctt-astcenc 6x6-medium 6x6 preset=60.0 out_len=1936 expected=1936 ms=8.72 first16=[6f, 20, 5b, ee, 70, 01, 11, 49, 20, 99, 24, a5, a4, 94, 94, 92]
ctt-astcenc 4x4-thorough 4x4 preset=98.0 out_len=4096 expected=4096 ms=12.02 first16=[51, 02, 8f, 84, 78, 80, 34, 3e, 00, 30, b9, db, ed, 66, b7, 9b]
decode ctt4x4-medium via ctt-astcenc decompress: mse=6.4971 psnr=40.0036dB
decode ctt4x4-thorough via ctt-astcenc decompress: mse=6.0057 psnr=40.3452dB
decode ctt6x6-medium via ctt-astcenc decompress: mse=43.5926 psnr=31.7367dB
decode basis4x4 via ctt decompress: mse=12.3980 psnr=37.1973dB
divergence ctt4x4-medium vs basis4x4: differing_bytes=3139/4096 (76.64%) identical_blocks=30/256
divergence ctt4x4-medium vs ctt4x4-thorough: differing_bytes=1088/4096
PROBE_CTT_ASTCENC_OK
```

### 3.1 Reading of the numbers

- **Size math holds for every block size**: 4×4 → 4096 B; 6×6 →
  `ceil(64/6)²·16 = 11·11·16 = 1936 B` (4.25 bpp effective at 64² — the
  ceil padding dominates at small sizes; at large sizes 6×6 tends to
  256/36 ≈ 7.1 B/block-row equivalent, i.e. ~0.44× the 4×4 size).
- Contrary to the "no pure decoder handy" expectation, `ctt-astcenc`
  exposes `Context::decompress`, so real quality numbers exist (§3 output):
  **ctt 4×4 Medium 40.00 dB (MSE 6.50) vs basis-route 4×4 37.20 dB (MSE
  12.40)** on the same fixture — the direct astcenc encode is 2.81 dB
  better at identical byte size. Thorough (98.0) buys only +0.34 dB over
  Medium for ~2.2× the encode time at 64²; **Medium (preset 60.0) is the
  right default**, mirroring the BC7 probe's Balanced conclusion.
- 6×6 Medium costs **−8.27 dB** vs 4×4 Medium on this fixture for 0.47×
  the bytes. That is a profile decision (quality/size), not a defect;
  4×4 is the conservative first slice (matches the basis route and the
  one DFD proven here), 6×6+ should be a later settings choice with its
  own vkFormat (`ASTC_6x6_SRGB_BLOCK = 166`, `enums.rs:233`; same 44-byte
  DFD shape with dims `[5,5,0,0]` per `generate.rs:585` — derivation
  pattern proven, exact bytes not probed).
- Byte divergence (76.64% of bytes differ, 30/256 blocks identical) is
  recorded as **divergence, not quality** — the quality comparison is the
  PSNR pair above. The two encoders are simply different search strategies;
  the transcoder route additionally passes through the UASTC intermediate
  (its RGBA32 PSNR 37.2187 dB ≈ its ASTC PSNR 37.1973 dB confirms the
  ceiling is the intermediate, not the ASTC transcode).
- Basis sRGB caveat (registry `basis-universal-0.3.1/src/transcoding/enums.rs:357-358`,
  seen in source): the transcoder "always currently assumes sRGB is not
  enabled when outputting ASTC data… you'll get ~1 LSB of additional
  error". `ctt-astcenc` takes `Profile::LdrSrgb` explicitly. This is an
  independent reason to prefer the direct route for sRGB mobile maps.

### 3.2 KTX2 wrap (ctt blocks) — **PASS**

The same std-only writer + `ktx2 =0.5.0` validator, fed
`fox64_ctt_astc4x4.astc`: identical header output, `file` →
`Khronos KTX2 texture, 64 x 64, ASTC_4x4_SRGB_BLOCK`,
`matches_hand_dfd=true`, `prefix_match_raw=true`, `PROBE_KTX2ASTC_READ_OK`
(`probe_ktx2astc_read_ctt_run.log`). The container path is
encoder-agnostic, as designed in `dabi_cook`.

### 3.3 Determinism

Re-runs of both probes reproduced byte-identical outputs (sha256):
basis ASTC `e5e61850…186398`, ctt 4×4 `db09fa33…6232e39f`, ctt 6×6
`6726b6e8…f5cacc11e52319` (full hashes in `probe_*_run.log` companions /
`out/` listing in the session log). Cross-host (Windows/macOS/aarch64)
determinism is NOT VERIFIED — the three x86_64 ISA variants and the NEON
variant compile the same source with `ASTCENC_NO_INVARIANCE=1`, but no
cross-check was possible here.

## 4. ETC2 note (one paragraph)

`texpresso` offers no ETC2 (BC1–BC5 only, T2 README roadmap — unchanged).
The basis transcoder enum **does** include `ETC2_RGBA`
(`basis-universal-0.3.1/src/transcoding/enums.rs:88`, "ETC2_EAC_A8 block
followed by a ETC1 block"), and Probe A exercised it as a bonus:
`transcode ETC2_RGBA ok len=4096` for the 64×64 fixture — so an ETC2 RGBA
fallback blob is mechanically reachable from the same `.basis`
intermediate (16 B per 4×4 block), but it was not KTX2-wrapped, PSNR'd, or
device-checked here, and the `ctt` umbrella's etcpak backend is likewise
unprobed; ETC2 stays exactly as blocked as ASTC runtime-wise (§6), with
`ctt-astcenc` having no ETC2 encoder to recommend instead.

## 5. Integration sketch into `dabi_cook` (for the implementing slice — not done here)

Current shape (`crates/dabi_cook/src/lib.rs`): `Compression::{Uncompressed,Bc7}`,
`Bc7`+`Mobile` → documented RGBA8 fallback (`resolve_stored_encoding`),
`write_ktx2(levels, vk_format, dfd, level_alignment)` already generalized,
BC7 = 44-byte DFD + align 16 + edge-replication padding
(`pad_rgba_to_block_multiple`).

ASTC slice, minimal and contained:

1. **New stored encoding:** `Compression` gains an ASTC variant (e.g.
   `Astc4x4`) effective on `Mobile` (Desktop request → error or documented
   fallback, mirroring the BC7/Mobile rule in reverse — decide explicitly,
   never silent). vkFormat 158 (`ASTC_4x4_SRGB_BLOCK`) / 157
   (`ASTC_4x4_UNORM_BLOCK`, LINEAR transfer, same DFD shape) — DFD bytes
   per §2.1, byte-compared against the `ktx2` generator in tests exactly
   as BC7 does. Alignment 16, `typeSize` 1, multi-level layout unchanged.
2. **Encode step:** per level, pad RGBA8 to multiple-of-4 dims by edge
   replication (reuse the BC7 padding helper; NPOT ASTC encode was **not**
   probed — astcenc's own edge handling is unverified, so pad explicitly
   like BC7 does), then `ctt_astcenc::config_init(Profile::{LdrSrgb|Ldr},
   4, 4, 1, Preset::Medium, Flags::USE_DECODE_UNORM8)`,
   `Context::new`, `compress(...)`. Errors → `CookError::Encode`
   (never silent RGBA8). A fresh `Context` per level (or `compress_reset`)
   — context reuse across levels was not probed. Caller code needs **no
   `unsafe`** (safe wrappers; only the bindgen struct with a pointer array
   is built), so `#![forbid(unsafe_code)]` holds on our side, same
   rationale as the pinned `texture-compressor`.
3. **CookKey:** add `compression=astc4x4;preset=medium;profile=…` to the
   settings string and the encoder backend id to the importer version
   (e.g. `+ctt-astcenc-0.6.1-astcenc`), so ASTC blobs never collide with
   RGBA8/BC7 keys. Schema bump only if the writer layout changes (it does
   not need to — same container — but the settings string must change).
4. **Tests for the slice:** `ktx2` Reader round-trip (incl. a multi-level
   chain — only level-0 was probed here), DFD byte-compare vs the crate
   generator (both SRGB and UNORM), `ctt-astcenc` decompress PSNR floor
   on the Fox fixture (dev-dependency use of the same crate, mirroring the
   `bcdec_rs` BC7 pattern), NPOT level sizes (`ceil(w/4)·ceil(h/4)·16`).

## 6. wgpu / runtime status — still BLOCKED

`ASTC_4x4_SRGB_BLOCK (158)` maps to wgpu `TextureFormat::Astc{block: 4x4,
channel: Srgb}`, which per the wgpu-types 31.0.1 docs fetched in T2 §2
requires **`Features::TEXTURE_COMPRESSION_ASTC`** (or `…_ASTC_HDR`) to be
enabled on the device — it is opt-in per device, exactly like BC/ETC2.
No Android SDK, NDK, or mobile GPU exists on this host, so adapter
feature exposure, upload sizing, and sampling are all **NOT VERIFIED**;
the renderer slice must negotiate the feature and fall back to the
Stage-1 RGBA8 (or a future ETC2) blob per target, as ADR-0006 already
states. Nothing in this probe changes that blocker; what it removes is
the *encoder* half of ADR-0006 Stage 3's blocker list.

## 7. Verdict

**GO** for implementing ASTC 4×4 in `dabi_cook`'s Mobile path as the next
slice, cook-side only, with pin:

```toml
ctt-astcenc = "=0.6.1"
```

Route: direct `ctt-astcenc` (safe API, `LdrSrgb` profile, preset Medium,
`USE_DECODE_UNORM8`), blocks into the existing hand-written KTX2 writer
with the 44-byte ASTC DFD (§2.1). The basis route (`basis-universal
=0.3.1` UASTC→ASTC transcode) is proven working (§2) but stays the
fallback: 2.8 dB worse on the fixture, ASTC fixed at 4×4, `unsafe fn`
API, sRGB caveat in the transcoder, stale since 2023-11-02.

Blockers / unverified, unchanged by this probe:

- **Mobile runtime**: no device/SDK → `TEXTURE_COMPRESSION_ASTC`
  availability and GPU sampling NOT VERIFIED (renderer slice).
- **Cook-host portability**: Linux x86_64 only. Windows (MSVC flags exist
  in `build.rs`) and macOS builds NOT VERIFIED; aarch64/NEON variant
  exists in source but no aarch64 host was available.
- **Scale**: only 64×64 (+ T2's 4×4) probed — no full-image (1024²)
  encode time/memory claim; encode is O(pixels) search, slice tests
  should add a large-fixture smoke.
- **NPOT ASTC levels and multi-level ASTC KTX2**: not probed (padding +
  Reader patterns from BC7 apply; must be covered in the slice).
- `ctt-astcenc` is young (0.6.1, 2026-10-28) with a compound license
  `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` (the astcenc C++ portion
  is Apache-2.0 — compatible with this workspace's MIT OR Apache-2.0, as
  listed; not legal advice).
