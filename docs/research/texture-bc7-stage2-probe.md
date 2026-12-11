# Research note — Texture Stage-2 BC7 probe (G3)

Retrieval/probe date: **2026-12-11**. Host: Linux x86_64, `rustc/cargo
1.100.1`. No workspace code, `Cargo.toml`, or lockfile was changed; no
commits; no system installs (no apt/pip/sudo). All scratch work is under
`/tmp/opencode/texture-bc7-probe/` (`input/`, `probe_bc7/`,
`probe_bc7_scalar/`, `probe_ktx2bc7_write/`, `probe_ktx2bc7_read/`, `out/`,
`*_run.log`).

Inputs read first: `docs/adr/0006-texture-cook.md` (Stage 2 = BC7 desktop;
candidates in probe order: `texture-compressor`, then `basis-universal`,
then `ctt` backends), `docs/research/texture-cook-ktx2.md` (T2: `image`
decode PASS, `basis-universal` native encode PASS to `.basis` **not** KTX2,
`ktx2` = reader only, wgpu BC needs `TEXTURE_COMPRESSION_BC`), and
`crates/dabi_cook/src/lib.rs` (Stage-1 uncompressed hand-written KTX2
writer; integration target, §5 below).

**Outcome in one line: GO.** Probe A (pure-Rust BC7 encode via
`texture-compressor` 0.2.4, decoded back with the independent `bcdec_rs`
0.2.1 checker) and Probe B (hand-assembled `BC7_SRGB_BLOCK` KTX2 wrapping
those blocks, validated by the `ktx2` 0.5.0 Reader and byte-compared
against the crate's own DFD generator) both pass. Probe C was not needed;
the `basis-universal` revisit (§4) confirms it still cannot emit KTX2
through its Rust API and stays rejected for Stage 2.

Spec anchors (master prompt, as cited in T2): §6.5 line 254 (BC desktop /
ASTC-ETC2 mobile, mipmaps in correct color space), §6.3 line 244 (cache
key), §6.6 lines 258–260 (bounded sizes, malformed fixtures).

## 1. Candidate census (crates.io, 2026-12-11)

Method: `GET https://crates.io/api/v1/crates/<name>` +
`/api/v1/crates/<name>/<version>` with
`User-Agent: DabiEngine-research/0.1 (texture-bc7-probe)`, plus
`cargo search bc7` / `cargo search texture-compressor` and search
endpoints `?q=bc7|astc|texture compressor|basis-universal`. Versions are
`max_stable_version`; "native?" = needs a C/C++/ISPC toolchain or prebuilt
native objects on the cook host.

| Crate | Max stable (published) | License | MSRV | Downloads | Native? | Stage-2 relevance |
|---|---|---|---|---|---|---|
| `texture-compressor` | **0.2.4** (2026-11-04) | MIT OR Apache-2.0 | 1.98 | 79,733 | No for the lib (pure Rust; `build.rs` only generates tables via `libm`; optional `simd` feature has unsafe confined to a private SIMD module, upstream `src/bc7_simd/SAFETY.md`) | **Probed PASS (§2). Recommended pin.** Raw BC1/3/4/5/6H/7 blocks, safe public API `encode(ImageView, &Settings)`; no container/decode. `Format`/`Effort` are `#[non_exhaustive]`. |
| `basis-universal` + `-sys` | 0.3.1 (2023-11-02) | MIT OR Apache-2.0 | — | 713,520 / 716,766 | **Yes** (vendored C++ via `cc`, T2 §4.2) | Revisit in §4: Rust wrapper exposes **no KTX2 output** (`.basis` only). Stale, `unsafe fn` API. Rejected for Stage 2. |
| `bcdec_rs` | 0.2.1 (2026-10-22) | MIT | — | 485,794 | No (pure Rust, `no_std`) | Decode-only (`bc7(…)` etc.). Used here as the independent round-trip checker; recommended as **dev-dependency only** in the implementing slice. |
| `bc7enc`, `intel-ispc`, `bc7dec`, `ctt-bc7enc` | — | — | — | — | — | **Do not exist**: API returned HTTP 404, e.g. `{"errors":[{"detail":"crate \`bc7enc\` does not exist"}]}` (same shape for the others). The real names are the `ctt-*` rows below. |
| `ctt` (umbrella) | 0.6.1 (2026-10-28) | MIT OR Apache-2.0 OR Zlib | 1.90 | 121,279 | Yes (per-backend; default features include `ispc-prebuilt`) | Unified `Encoder` over bc7enc-rdo / BC7F / Intel ISPC / etcpak / Compressonator / astcenc (T2 §1.2). **NOT probed.** Quality fallback only if `texture-compressor` proves insufficient (ADR-0006 order). |
| `ctt-bc7enc-rdo` | 0.6.1 (2026-10-28) | `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` | 1.90 | 122,795 | Yes (vendored bc7enc_rdo + ISPC bc7e; `prebuilt` default feature, `build-from-source` alternative) | Strongest-upstream BC7 candidate, native/prebuilt objects. NOT probed. |
| `ctt-bc7f` | 0.6.1 (2026-10-28) | `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` | 1.90 | 61,407 | Yes (vendored BC7F) | NOT probed. |
| `ctt-intel-texture-compressor` | 0.6.1 (2026-10-28) | `(MIT OR Apache-2.0) AND MIT` | 1.90 | 132,885 | Yes (vendored Intel ISPC `intel_tex_2`; `prebuilt` default) | NOT probed. |
| `intel_tex_2` | 0.5.0 (2025-07-02) | MIT/Apache-2.0 | — | 1,023,468 | Yes (ISPC; `ispc` feature pulls `ispc_compile` + `cc`) | Standalone Intel ISPC bindings (the backend `ctt` vendors). NOT probed. Note: `texture-compressor` itself dev-depends on it for its own BC6H comparisons (registry `Cargo.toml.orig`). |
| `rustbcx` | 0.9.0 (2026-11-30) | Apache-2.0 | 1.100 | 220 | No (upstream claim: pure safe Rust ports of bc7enc_rdo, DDS/KTX output) | Watchlist only: 220 downloads, MSRV equals this toolchain exactly, default features pull `stb_image`/`zstd`/EXR IO crates. NOT probed; do not adopt on a search-result claim. |
| `mipple` | 0.9.102 (2026-11-18) | MIT-0 | 1.90 | 1,395 | Default features are `cli` + `gpu` (wgpu) | BC1/3/4/5/6H/7 + KTX2+Zstd upstream claim. NOT probed; a wgpu dep is the wrong shape for an offline cook crate. |
| `rusty_dds` | 0.11.6 (2026-11-25) | MIT | 1.73 | 6,146 | No (decode feature uses `bcdec_rs`) | DDS toolkit claiming BC1–BC7 encode. NOT probed. `texture-compressor`'s README claims BC4/BC5 quality-vs-`rusty_dds` on its sealed set and explicitly **no BC7 claim** — same caveat applies to any BC7 quality expectation here. |
| `texpresso` | 2.0.2 (2025-05-26) | MIT | — | 207,879 | No (pure Rust) | BC1–BC5 only (no BC7/ASTC/ETC2/KTX2, T2 README fetch). BC3 fallback viability is assessed in §2.2: same 16 B/block as BC7 but ~12 dB worse on our fixtures, and wgpu `Bc3*` needs the same `TEXTURE_COMPRESSION_BC` feature — so BC3 buys nothing except encoder availability. `texpresso` itself NOT probed. |
| `squish` | 1.0.0 stable (2018-09-10); `2.0.0-beta1` newest (2021) | MIT | — | 23,106 | No | Archived/superseded by `texpresso` (T2 fetched README). BC1–BC5, no BC7. Excluded per ADR-0006. |
| `ctt-astcenc` | 0.6.1 (2026-10-28) | `(MIT OR Apache-2.0 OR Zlib) AND Apache-2.0` | 1.90 | 141,510 | Yes (vendored astcenc) | Stage-3 (mobile ASTC) candidate only, per ADR-0006. Not probed here; ASTC remains BLOCKED (no encoder proof + no Android SDK/device on this host). |
| `ktx2` | 0.5.0 (2026-04-19) | Apache-2.0 | 1.56 | 7,067,096 | No | Reader/validator only for writing (T2 §1.1) — but note its registry source now also contains a public DFD *generator* used as a cross-check in §3. Workspace already pins `ktx2 = "0.5.0"` (`Cargo.toml:48`). |

## 2. Probe A — `texture-compressor` 0.2.4 BC7 encode — **PASS**

Project `/tmp/opencode/texture-bc7-probe/probe_bc7/`. Deps (exact pins):
`texture-compressor = "=0.2.4"`, `bcdec_rs = "=0.2.1"` (checker only),
`image = { version = "=0.25.10", default-features = false, features = ["png"] }`
(the Stage-1-verified decode pin, T2 §4.1).

Inputs (`/tmp/opencode/texture-bc7-probe/input/`, generated with Python
Pillow 13.0.0, no installs):

- `grad16.png` — synthetic 16×16 RGBA gradient
  (`R=x*17, G=y*17, B=(x+y)*8 mod 256, A=255`); `file`: `PNG image data,
  16 x 16, 8-bit/color RGBA`.
- `fox64.png` — the real Fox fixture PNG from T2
  (`/tmp/opencode/texture-probe/fox.png`, 1024×1024 RGB, verified present)
  downscaled to 64×64 RGBA (Lanczos); `file`: `PNG image data, 64 x 64`.

Exact API used (registry source
`~/.cargo/registry/src/index.crates.io-*/texture-compressor-0.2.4/src/lib.rs`):

```rust
use texture_compressor::{encode, encoded_len, Effort, Format, ImageView, Settings};
let view = ImageView::rgba8(&rgba, w, h, (w * 4) as usize)?;
let blocks = encode(view, &Settings::new(Format::Bc7, effort))?;
let expected = encoded_len(Format::Bc7, w, h)?; // == ceil(w/4)*ceil(h/4)*16
```

`Settings::new(format, effort)` defaults `AlphaPolicy::Opaque` (BC7 =
straight alpha, colour scored on every texel). The crate exposes **no BC7
decoder** (only `decode_bc6h` for HDR), so round-trip used the independent
`bcdec_rs::bc7(block, &mut out_block_origin, pitch_bytes)` per block
(`bcdec_rs-0.2.1/src/lib.rs:778`). PSNR/RMSE/max-abs computed in the probe
over all RGBA8 bytes vs the decoded buffer. A second build,
`probe_bc7_scalar/`, used
`texture-compressor = { version = "=0.2.4", default-features = false, features = ["std"] }`
(no `simd` ⇒ crate root is `#![forbid(unsafe_code)]` per its
`src/lib.rs:4`); its `.bc7` outputs were **byte-identical** (see hashes).

Command: `cargo run --release` (clean first build, 15.27 s, no errors).
Verbatim run output (`probe_bc7_run.log`, trimmed only of compile lines):

```text
texture-compressor probe: crate API encode(ImageView::rgba8, Settings::new(Format::Bc7, Effort))
== grad16 16x16 rgba_bytes=1024 ==
Fast: blocks=16 bytes=256 expected=256 bpp=8.0 ratio_vs_rgba=0.250 encode_ms=0.18 mse=22.2852 rmse=4.7207 psnr=34.6506dB max_abs=12 per_ch_mse=[68.477,12.250,8.414,0.000] first16=[02, 82, b0, 28, 40, d3, 00, c1, b1, 14, 80, 5f, 2a, d9, e9, 07]
Balanced: blocks=16 bytes=256 expected=256 bpp=8.0 ratio_vs_rgba=0.250 encode_ms=0.25 mse=18.4727 rmse=4.2980 psnr=35.4655dB max_abs=14 per_ch_mse=[21.535,18.488,33.867,0.000] first16=[b0, ff, 83, 13, 0a, d0, c8, c9, c9, 01, 22, 69, 24, 6b, fb]
  determinism balanced_repeat_equal=true
  wrote /tmp/opencode/texture-bc7-probe/out/grad16.bc7
Quality: blocks=16 bytes=256 expected=256 bpp=8.0 ratio_vs_rgba=0.250 encode_ms=0.26 mse=17.1348 rmse=4.1394 psnr=35.7920dB max_abs=14 per_ch_mse=[15.352,34.770,18.418,0.000] first16=[13, 06, 66, 00, 20, 62, 06, 02, 64, 82, 61, 3d, 42, 23, da, 14]
Bc3-Balanced(for fallback cmp): bytes=256 mse=104.0527 rmse=10.2006 psnr=27.9583dB max_abs=31 per_ch_mse=[200.566,196.996,18.648,0.000]
== fox64 64x64 rgba_bytes=16384 ==
Fast: blocks=256 bytes=4096 expected=4096 bpp=8.0 ratio_vs_rgba=0.250 encode_ms=0.90 mse=7.6343 rmse=2.7630 psnr=39.3031dB max_abs=49 per_ch_mse=[12.251,4.783,13.503,0.000] first16=[40, 10, e9, e3, 79, 30, fe, ff, 37, 33, 33, 33, 33, 13, 33, c1]
Balanced: blocks=256 bytes=4096 expected=4096 bpp=8.0 ratio_vs_rgba=0.250 encode_ms=3.70 mse=4.8254 rmse=2.1967 psnr=41.2954dB max_abs=31 per_ch_mse=[7.354,4.004,7.944,0.000] first16=[40, 10, e9, e3, 79, 30, fe, ff, 37, 33, 33, 33, 33, 13, 33, c1]
  determinism balanced_repeat_equal=true
  wrote /tmp/opencode/texture-bc7-probe/out/fox64.bc7
Quality: blocks=256 bytes=4096 expected=4096 bpp=8.0 ratio_vs_rgba=0.250 encode_ms=4.15 mse=4.7413 rmse=2.1775 psnr=41.3718dB max_abs=31 per_ch_mse=[7.171,3.920,7.874,0.000] first16=[40, 10, e9, e3, 79, 30, fe, ff, 37, 33, 33, 33, 33, 13, 33, c1]
Bc3-Balanced(for fallback cmp): bytes=4096 mse=77.7142 rmse=8.8156 psnr=29.2258dB max_abs=95 per_ch_mse=[149.952,41.332,119.572,0.000]
PROBE_BC7_OK
```

Scalar (`probe_bc7_scalar`, `default-features = false, features = ["std"]`)
run reproduced **every number above identically**, including
`determinism balanced_repeat_equal=true`, and the written files hash the
same under both builds:

```text
90d1c8473f833823c722a96f45e1f068569a03e90727c53410d413c93a8c9623  fox64.bc7
740fe902d51f12eebabf8721e1627d4178a6d42af45cc66919e7faf23a93c24c  grad16.bc7
```

NPOT/small sizes (`examples/npot.rs`, Balanced; dabi_cook's odd-dimension
mip sizes, e.g. its `5x3 -> 2x1 -> 1x1` chain): verbatim
(`probe_bc7_npot_run.log`):

```text
npot 5x3: bytes=32 encoded_len=32 ceil_blocks*16=32 match=true
npot 1x1: bytes=16 encoded_len=16 ceil_blocks*16=16 match=true
npot 2x1: bytes=16 encoded_len=16 ceil_blocks*16=16 match=true
npot 6x5: bytes=64 encoded_len=64 ceil_blocks*16=64 match=true
PROBE_BC7_NPOT_OK
```

### 2.1 Reading of the numbers

- **Size**: every case `bytes == blocks * 16 == encoded_len` exactly
  (8 bpp, 0.250× RGBA8). No size variance by effort.
- **Quality** (Balanced = proposed default): gradient 35.47 dB / RMSE 4.30
  (steep synthetic ramp — the hard case); Fox64 real texture 41.30 dB /
  RMSE 2.20, max abs error 31 on a few edge texels. Fast costs ~2 dB on
  Fox64 (39.30 dB) for ~4× less encode time at 64²; Quality gains only
  +0.08 dB over Balanced on Fox64 (+0.33 dB on the gradient). Balanced is
  the right default; this matches ADR-0006's "probe first" expectation
  without overstating: upstream itself makes **no BC7 quality claim** in
  its README after the straight-alpha scoring change, and neither do we
  beyond these two fixtures. The implementing slice should pin these
  fixtures (or equivalents) as golden PSNR floors in tests.
- **Determinism**: repeat-encode identical for both inputs; scalar and
  SIMD (`simd` default) builds byte-identical on both. Encode is
  documented deterministic per-input/settings by upstream; verified here.
- **Speed (local, indicative only)**: Fox64 Balanced 3.70 ms SIMD vs
  5.24 ms scalar; gradient sub-ms either way. Full 1024² Fox encode was
  **not** timed — no perf claim is made.

### 2.2 BC3 fallback viability (same crate, Balanced, decoded via `bcdec_rs::bc3`)

BC3 is also 16 B/block (identical size to BC7) but scored **29.23 dB on
Fox64 and 27.96 dB on the gradient — roughly 12 dB / 7.5 dB worse than
BC7 Balanced** at the same byte count, and wgpu `Bc3RgbaUnorm{,Srgb}`
requires the same `TEXTURE_COMPRESSION_BC` feature as BC7 (T2 §2). So a
BC3-via-`texpresso` desktop format would be strictly worse than BC7 via
`texture-compressor` on size, quality, and feature-gating; it remains
only an encoder-availability fallback (ADR-0006 already records it as
such), not a reason to delay BC7.

## 3. Probe B — hand-assembled KTX2 `BC7_SRGB_BLOCK` container — **PASS**

Writer project `/tmp/opencode/texture-bc7-probe/probe_ktx2bc7_write/`
(std-only, no deps): reads `out/grad16.bc7` (Probe A Balanced, 256 B) and
hand-writes a level-0-only 16×16 KTX2 mirroring `dabi_cook`'s
`write_ktx2` (`crates/dabi_cook/src/lib.rs:762-842`) with two BC7 changes:
44-byte DFD (below) and level alignment `lcm(16,4)=16` (KTX2 mipPadding
rule; Stage-1 RGBA8 uses 4 because its texel block is 4 B). Separate
validator `/tmp/opencode/texture-bc7-probe/probe_ktx2bc7_read/` depends
exactly on `ktx2 = "=0.5.0"` (the T2 `probe_ktx2read` pattern).

**DFD essentials for BC7**, taken from the `ktx2` 0.5.0 registry source
(not from memory):

- `src/enums.rs:213` — `BC7_SRGB_BLOCK = 146` (and `:212`
  `BC7_UNORM_BLOCK = 145`); `enums.rs:393` — color model `BC7 = 134`;
  primaries `BT709 = 1` (`:410`), transfer `SRGB = 2` (`:431`, required
  for `*_SRGB` vkFormats, T2 §2).
- `src/dfd/generate.rs:557` — builder row:
  `BC7_SRGB_BLOCK => c(Cm::BC7, Srgb, [4,4,1], 16, Dt::Unorm, &[BC_COLOR])`
  i.e. texel block 4×4×1×1, 16 bytes/block, **one** sample covering the
  whole block, channel `BC_COLOR = 0` (`generate.rs:21`).
- `generate.rs:235` — compressed `type_size = 1`; `:1062`
  `compressed_lower_upper(Unorm) = (0, 0xFFFFFFFF)`; `:1023-1033` sample
  qualifiers are 0 for Unorm/non-alpha; single-sample encoding at
  `:891-917` + `dfd/mod.rs:438+`: bitOffset 0, bitLength 128 (stored
  127), channelType 0, positions `[0,0,0,0]`, lower 0, upper `0xFFFFFFFF`.
- Total: 4 (totalSize) + 8 (block header: vendor/descriptor 0, version 2,
  `descriptorBlockSize = 40`) + 16 (fixed: model 134, primaries 1,
  transfer 2, flags 0 straight-alpha, dims−1 `[3,3,0,0]`,
  `bytesPlane0 = 16`, rest 0) + 16 (one sample) = **44 bytes**.

Writer output (verbatim):

```text
wrote /tmp/opencode/texture-bc7-probe/out/grad16_bc7.ktx2 total=416 dfd_offset=104 dfd_len=44 level_offset=160 level_len=256 padding=12
first32=[ab, 4b, 54, 58, 20, 32, 30, bb, 0d, 0a, 1a, 0a, 92, 00, 00, 00, 01, 00, 00, 00, 10, 00, 00, 00, 00, 00, 00, 00, 00, 00, 00]
PROBE_KTX2BC7_WRITE_OK
$ file /tmp/opencode/texture-bc7-probe/out/grad16_bc7.ktx2
/tmp/opencode/texture-bc7-probe/out/grad16_bc7.ktx2: Khronos KTX2 texture, 16 x 16, BC7_SRGB_BLOCK
```

(`0x92 = 146` at offset 12; 416 B file = 160 B header/index/DFD/padding +
256 B of BC7 blocks.)

Validator output (verbatim; the DFD cross-check compares the hand bytes
against `ktx2::dfd::Basic::from_format(Format::BC7_SRGB_BLOCK)` wrapped
via `dfd::Block::to_vec()` + total-size field):

```text
file_bytes=416
header=Header { format: Some(BC7_SRGB_BLOCK), type_size: 1, pixel_width: 16, pixel_height: 16, pixel_depth: 0, layer_count: 0, face_count: 1, level_count: 1, supercompression_scheme: None, index: Index { dfd_byte_offset: 104, dfd_byte_length: 44, kvd_byte_offset: 0, kvd_byte_length: 0, sgd_byte_offset: 0, sgd_byte_length: 0 } }
format_debug=Some(BC7_SRGB_BLOCK) type_size=1 w=16 h=16 levels_header=1
dfd: color_model=Some(BC7) primaries=Some(BT709) transfer=Some(SRGB) flags=DataFormatFlags(0x0) texel_block_dims=[4, 4, 1, 1] bytes_planes=[16, 0, 0] samples=[SampleInformation { bit_offset: 0, bit_length: 128, channel_type: 0, channel_type_qualifiers: ChannelTypeQualifiers(0x0), sample_positions: [0, 0, 0, 0], lower: 0, upper: 4294967295 }]
crate_generated_dfd: type_size=1 len=44 matches_hand_dfd=true bytes=[2c, 00, 00, 00, 00, 00, 00, 00, 02, 00, 28, 00, 86, 01, 02, 00, 03, 03, 00, 00, 10, 00, 00, 00, 00, 00, 00, 00, 00, 00, 7f, 00, 00, 00, 00, 00, 00, 00, 00, 00, ff, ff, ff, ff]
levels=1
 level0 len=256 uncompressed_len=256 prefix_match_raw=true
PROBE_KTX2BC7_READ_OK
```

Honesty note on the cross-check: the first validator iteration compared
against `Basic::to_vec()` alone (forgetting the 8-byte block header,
36 B, `matches_hand_dfd=false`) — a probe bug, fixed to
`Block::Basic(..).to_vec()`; the corrected comparison is the
byte-identical result above. The `ktx2` Reader accepted the file on the
first assembly in both iterations (it parses DFD eagerly,
`ktx2-0.5.0/src/lib.rs:56-105`, but does not cross-validate DFD-vs-vkFormat
or level-length-vs-dims — so the byte-compare against the crate's own
generator is the load-bearing evidence, not Reader acceptance alone).
Note for the slice: the Reader also only bounds-checks levels, so
`uncompressedByteLength` must be set to the BC block byte length
(scheme 0), as done here — not the decoded RGBA length.

## 4. Probe C (revisit) — `basis-universal` KTX2 output — **NOT AVAILABLE via its Rust API**

Probe A passed, so Probe C was run as a source-level revisit only (no new
native build; the T2 Linux build already passed). Question: can the
`basis-universal` 0.3.1 Rust API emit KTX2 directly (the C++ core can)?

Evidence from the registry sources already on disk:

- Safe wrapper (`basis-universal-0.3.1/src/encoding/compressor.rs`,
  `compressor_params.rs`): `Compressor` exposes only
  `basis_file()` / `basis_file_size()`; `CompressorParams` exposes
  `set_basis_format(BasisTextureFormat::{ETC1S, UASTC4x4})`, quality/RDO/
  mip/colorspace setters — **no KTX2 setter and no KTX2 getter**.
- `-sys` allowlist (`basis-universal-sys-0.3.1/generate_bindings.sh:83-102`):
  the bindgen allowlist includes `compressor_get_output_basis_file` and
  the params setters listed above; there is **no**
  `compressor_params_set_create_ktx2_file` and **no**
  `compressor_get_output_ktx2_file`.
- The vendored C++ does support it: `vendor/basis_universal/basisu_tool.cpp:1046-1054`
  sets `params.m_create_ktx2_file = true` for `-ktx2` and reads
  `get_output_ktx2_file()` — but that path is CLI-tool code, unreachable
  through the shipped Rust bindings without patching/forking `-sys`.

Even if reachable, Basis KTX2 is a **UASTC universal** file
(`vkFormat = UNDEFINED`, optional Zstd supercompression), not a
`BC7_SRGB_BLOCK (146)` file — Stage 2 would still need a transcode or a
BasisLZ runtime. Combined with T2's findings (native C++ per cook host,
`unsafe fn init/process`, last release 2023-11-02), **basis stays
rejected for Stage 2**; the path is `texture-compressor` blocks +
hand KTX2 (Probes A+B). This closes ADR-0006's bake-off branch (2)
without the wrapper crate it would have required.

## 5. Integration sketch into `dabi_cook` (for the implementing slice — not done here)

Current Stage-1 shape (`crates/dabi_cook/src/lib.rs`): `cook_texture`
ignores `target` (`:248`), produces per-level `LevelBytes { width, height,
rgba }` via `encode_level` (`:526-565`), then `write_ktx2(levels,
vk_format, srgb)` (`:762`) with a fixed 92-byte RGBA8 DFD (`dfd_bytes`,
`:721`), `typeSize = 1`, 4-byte level alignment (`:776`), and
`uncompressedByteLength == byteLength`. `CookTarget::{Desktop, Mobile}`
(`:143-159`) both emit the same RGBA8 blob; `cook_key` folds a settings
string `mips={};max={};target={}` (`:371-376`) with
`importer_version = env!("CARGO_PKG_VERSION")`, schema 1.

Stage-2 changes, minimal and contained:

1. **Format grows per target.** `Desktop` → BC7: `vkFormat` 146
   (`BC7_SRGB_BLOCK`) for `ColorSpace::SRgb`, 145 (`BC7_UNORM_BLOCK`,
   transfer LINEAR in DFD — same builder row shape,
   `generate.rs:556`) otherwise. `Mobile` → unchanged Stage-1 RGBA8 blob
   for now (ASTC stays BLOCKED, Stage 3). Introduce a small internal
   format enum (or extend `CookSettings`) carrying
   `{ vk_format, dfd_kind, block_alignment, encoder }`; keep
   `CookTarget::as_str` stable (`"desktop"`/`"mobile"`).
2. **Encode step per level**: after the existing working-space mip chain
   and `encode_level` RGBA8 bytes, Desktop levels go through
   `texture_compressor::encode(ImageView::rgba8(&rgba, w, h, w*4),
   &Settings::new(Format::Bc7, Effort::Balanced))`. NPOT levels need no
   padding code (crate replicates edges; Probe A NPOT-verified).
   `LevelBytes.rgba` becomes generic level `data`; its length is
   `ceil(w/4)*ceil(h/4)*16` (`encoded_len`), **not** `w*h*4` — the
   existing length assertions must switch to the per-format length.
3. **Container generalizes**: `write_ktx2` takes the DFD bytes + alignment
   as parameters — RGBA8: 92 B DFD, align 4 (unchanged bytes);
   BC7: 44 B DFD (`dfd_bytes_bc7(srgb)` per §3, byte-identical to the
   `ktx2` generator), align **16**. `typeSize` stays 1 for both.
   Multi-level layout (smallest-first, scheme 0) is unchanged; a BC7
   full-chain file was not probed here (§6), so slice tests must add
   Reader round-trip on a multi-level BC7 blob.
4. **CookKey must distinguish the new blobs** (ADR-0006): add the encoder
   backend + effort to the key inputs —
   `importer_version = format!("{}+texture-compressor-0.2.4", env!("CARGO_PKG_VERSION"))`
   for BC7 cooks and bump `COOK_SCHEMA_VERSION` 1 → 2 (old Stage-1 blobs
   stay addressable under their old keys by construction of the key);
   include `format=bc7;effort=balanced` in the settings string for the
   BC7 path. Without this, a Stage-2 Desktop blob would collide with the
   Stage-1 Desktop RGBA8 key — the one correctness trap in this slice.
5. **Dependencies**: `texture-compressor = { version = "=0.2.4",
   default-features = false, features = ["std"] }` in `dabi_cook`
   (scalar, unsafe-free build — Probe A byte-identical; flip to default
   `simd` features later only as a deliberate perf change with
   re-cook). Dev-dependencies: `bcdec_rs` (already the pattern upstream
   uses) for decode round-trip PSNR tests; `ktx2` is already a
   workspace dev-dependency of `dabi_cook` (`Cargo.toml:19`).
6. **Errors**: encoder failures surface as `CookError::Encode` with the
   crate's `Error` text; never fall back to RGBA8 silently (ADR-0006
   failure modes). Mobile on a Desktop-only path is a cook error, not a
   substitution.

## 6. wgpu upload note + what remains unverified

- `BC7_SRGB_BLOCK (146)` maps to wgpu `Bc7RgbaUnormSrgb`, which requires
  `Features::TEXTURE_COMPRESSION_BC` (wgpu-types 31.0.1 docs, T2 §2).
  The check path in this workspace is `crates/dabi_platform/src/lib.rs`:
  `AdapterReport::from_adapter_info` already receives
  `adapter.features()` (`:110`) but today records only
  `Features::TIMESTAMP_QUERY` (`:80-81,103`), and the device is requested
  with `required_features: Features::empty()` (`:172`). The renderer/
  platform slice should add the analogous
  `supports_texture_compression_bc` field and request the feature only
  for BC7 sampling, falling back to the Stage-1 RGBA8 blob per target.
- **NOT VERIFIED here** (ADR-0006 Stage-2 exit criteria still open):
  wgpu GPU upload/sampling of `Bc7RgbaUnormSrgb` on the RTX 3070
  (headless probe), NPOT-BC level upload sizing, and any Windows/macOS
  cook-host build (scalar pure-Rust mitigates, but is itself unverified
  off this host). Multi-level BC7 KTX2 and `BC7_UNORM_BLOCK (145)` DFD
  were not probed (single-level SRGB only); both follow the same
  patterns proven here.
- ASTC/ETC2 mobile (Stage 3) remains **BLOCKED** exactly as in ADR-0006:
  `ctt-astcenc` native build unprobed, no Android SDK/device here.

## 7. Verdict

**GO** for implementing BC7 in `dabi_cook` as the next slice, with pin:

```toml
texture-compressor = { version = "=0.2.4", default-features = false, features = ["std"] }
# dev-dependencies only:
bcdec_rs = "=0.2.1"
```

Basis stays rejected (§4); `ctt` BC7 backends remain the quality
fallback only if golden-fixture PSNR in the implementing slice is judged
insufficient. Blockers for the slice itself: none found. Open items for
later slices are listed in §6 — none of them invalidate the encode +
container path proven here.
