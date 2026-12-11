//! Dabi Engine texture cooking (Tier 4), Stages 1-3 per ADR-0006:
//! decode -> linear-space mip chain -> per-level encode
//! (uncompressed RGBA8, BC7 on desktop, or ASTC 4x4) -> hand-written
//! `KTX2`.
//!
//! Canonical source bytes stay the source of truth (ADR-0005); a cooked
//! blob here is a derived, regenerable artifact meant to be published to
//! `dabi_assets` under [`cook_key`]. This crate only computes the blob
//! and its key; it performs no I/O.
//!
//! # Compression / target behavior matrix (Stages 2-3)
//!
//! [`Compression`] means "use this encoding *where the target supports
//! it*" for BC7, and an explicit request honored on either target for
//! ASTC:
//!
//! | `compression` | `target` | Stored format |
//! |---|---|---|
//! | `Uncompressed` | Desktop or Mobile | RGBA8 (`VK_FORMAT_R8G8B8A8_SRGB` for sRGB maps, `..._UNORM` otherwise) — the Stage-1 path, byte-identical |
//! | `Bc7` | Desktop | BC7 blocks (`VK_FORMAT_BC7_SRGB_BLOCK` for sRGB maps, `VK_FORMAT_BC7_UNORM_BLOCK` otherwise), encoded per mip level with [`Bc7Effort`] |
//! | `Bc7` | Mobile | **Uncompressed RGBA8 fallback** (no ETC2 mobile encoding yet; see Limitations) |
//! | `Astc4x4` | Desktop or Mobile | ASTC 4x4 blocks (`VK_FORMAT_ASTC_4x4_SRGB_BLOCK` for sRGB maps, `VK_FORMAT_ASTC_4x4_UNORM_BLOCK` otherwise), encoded per mip level with [`AstcPreset`] — the explicit request is honored on both targets (Desktop users normally pick `Bc7`) |
//!
//! [`CookedTexture::vk_format_name`] always reports the format actually
//! stored, so a caller can see the Mobile fallback happened. A BC7
//! *encode failure* on Desktop, or an ASTC encode failure on either
//! target, is a [`CookError::Encode`] — it never silently substitutes
//! another format (ADR-0006 failure modes).
//!
//! BC7 blocks come from the pinned `texture-compressor` 0.2.4 crate
//! (workspace pin: `default-features = false, features = ["std"]`, the
//! scalar pure-Rust build; the Stage-2 probe verified scalar/SIMD
//! byte-identical output, `docs/research/texture-bc7-stage2-probe.md`).
//! Any unsafe/SIMD inside that pinned dependency is confined to the
//! dependency itself (same rationale as the `ufbx` FFI); this crate's
//! own code stays `#![forbid(unsafe_code)]`. `bcdec_rs` is a
//! dev-dependency only, used by tests as an independent BC7 decoder.
//!
//! ASTC 4x4 blocks come from the pinned `ctt-astcenc` 0.6.1 crate
//! (workspace pin; vendored ARM astcenc C++ built via `cc`, no `CMake` —
//! Stage-3 probe `docs/research/texture-astc-stage3-probe.md` section
//! 3). Its public API is safe: `config_init` / `Context::new` /
//! `Context::compress` are safe `fn`s, and the only FFI-shaped value
//! this crate constructs is the bindgen `astcenc_image` struct with a
//! one-element slice-pointer array (the probe's usage) — no `unsafe`
//! blocks in this crate, so `#![forbid(unsafe_code)]` holds on our
//! side. Block size is 4x4 only in v1; larger blocks (6x6 etc.) are a
//! future settings choice with their own `vkFormat`.
//!
//! # Color handling (ADR-0006, `KTX2` spec section 3.10.2)
//!
//! For [`ColorSpace::SRgb`] textures the mip chain follows the spec rule
//! EOTF -> scale -> EOTF^-1: the decoded level is linearized with the
//! exact piecewise sRGB EOTF (256-entry lookup table, built per cook),
//! all scaling happens on linear `f32` RGB, and each level is re-encoded
//! to sRGB bytes. Filtering gamma-encoded bytes directly would darken
//! high-contrast edges; the checkerboard test proves the linear path.
//! Alpha is never gamma-converted (straight alpha, filtered as-is).
//!
//! For [`ColorSpace::Linear`] and [`ColorSpace::Unknown`] textures the
//! data is scaled in its stored (encoded) space and stored as
//! `VK_FORMAT_R8G8B8A8_UNORM`. Unknown is treated as-is, per ADR-0006:
//! unlabeled data is never guessed to be sRGB.
//!
//! # Scaling choices (documented, deterministic)
//!
//! - `max_dimension` cap (when exceeded, before any mip level): an
//!   area-average (box) resample of the working `f32` buffer in the
//!   working color space, with exact integer overlap weights (see
//!   `resize_area`). A box filter is used instead of the `image` crate's
//!   Triangle resize because the resample must happen on linear `f32`
//!   values for sRGB maps, which the `u8`-oriented `imageops::resize`
//!   path cannot do without an intermediate quantization.
//! - Mip halving: a strict 2x2 box average (four taps, fixed order).
//!   Destination pixel `(dx, dy)` averages source taps `(2dx, 2dy)`,
//!   `(2dx+1, 2dy)`, `(2dx, 2dy+1)`, `(2dx+1, 2dy+1)` with each tap
//!   coordinate clamped to the source bounds, so a 1-wide or 1-tall
//!   source dimension duplicates its single row/column (the average is
//!   then of duplicated taps, which is exact). Level dimensions follow
//!   the `KTX2` spec formula (`floor(dim * 2^-p)`, clamped to >= 1):
//!   `next = max(1, dim / 2)` with integer floor division. Because a 2x2
//!   footprint is anchored at even coordinates, an odd source dimension
//!   greater than 1 drops its trailing row/column at the next level
//!   (e.g. 5x3 -> 2x1 -> 1x1); this is the documented consequence of
//!   floor dimensions plus 2x2 blocks and is pinned by tests.
//!
//! # `KTX2` container (hand-written, `supercompressionScheme = 0`)
//!
//! Layout facts are taken from the `KTX2` specification (fetched
//! 2026-12-11, `docs/research/texture-cook-ktx2.md` section 2) and
//! cross-checked against the `ktx2` 0.5.0 crate source in the local
//! registry (`enums.rs` for `VkFormat` values, `dfd/mod.rs` and
//! `dfd/generate.rs` for the basic `DFD` block layout, `lib.rs` for the
//! header/level-index layout) and against the upstream sample
//! `test_tex.ktx2` parsed in the research note:
//!
//! - Identifier `AB 4B 54 58 20 32 30 BB 0D 0A 1A 0A`, then the 80-byte
//!   header, then a level index of `levelCount` 24-byte entries.
//! - `vkFormat`: uncompressed levels use `VK_FORMAT_R8G8B8A8_SRGB`
//!   (43 in `ktx2` `enums.rs`: `R8G8B8A8_SRGB = 43`; also
//!   ADR-0006/research) for sRGB maps and `VK_FORMAT_R8G8B8A8_UNORM`
//!   (37) otherwise. BC7 levels use `VK_FORMAT_BC7_SRGB_BLOCK` (146,
//!   `enums.rs:213`) for sRGB maps and `VK_FORMAT_BC7_UNORM_BLOCK`
//!   (145, `enums.rs:212`) otherwise. ASTC 4x4 levels use
//!   `VK_FORMAT_ASTC_4x4_SRGB_BLOCK` (158, `enums.rs:225`) for sRGB
//!   maps and `VK_FORMAT_ASTC_4x4_UNORM_BLOCK` (157,
//!   `enums.rs:224`) otherwise.
//! - `typeSize` is 1: `KTX2` spec section 3.3 requires the byte size of
//!   a single (8-bit) component for unpacked formats, and the `ktx2`
//!   DFD builder table likewise gives `type_size = 1` for
//!   `R8G8B8A8_*` (confirmed by the upstream sample's `typeSize = 1`).
//! - `layerCount` is 0: spec section 3.5 requires 0 for non-array
//!   textures (the upstream sample also writes 0).
//! - `levelCount` is the explicit stored count (>= 1); in `KTX2` a
//!   stored `0` would instead mean "1 level, generate the rest".
//! - Level index entry 0 is the base (largest) level, but level *data*
//!   is stored smallest-first in the file (spec section 3.7), each
//!   level preceded by `mipPadding` aligning it to
//!   `lcm(texel_block_size, 4)` bytes: 4 for RGBA8 (every level length
//!   is a multiple of 4, so padding is normally zero there) and 16 for
//!   BC7 and ASTC (every level length is a multiple of 16, so padding
//!   is normally zero except possibly before the first stored level).
//!   The header `pixelWidth`/`pixelHeight` are always the base level's
//!   *actual* texel dimensions, even for BC7/ASTC levels whose encoded
//!   byte length is computed from dimensions padded up to a multiple
//!   of 4.
//! - The `DFD` is one basic block. For `R8G8B8A8` it is 92 bytes
//!   (incl. the leading total-size field): vendor 0 / descriptor 0 /
//!   version 2 header, `KHR_DF_MODEL_RGBSDA` (1),
//!   `KHR_DF_PRIMARIES_BT709` (1), transfer `KHR_DF_TRANSFER_SRGB` (2)
//!   or `LINEAR` (1), straight-alpha flag 0, texel block dimensions
//!   1x1x1x1, `bytesPlane0 = 4`, and four 8-bit samples at bit offsets
//!   0/8/16/24 with channel ids R/G/B/alpha (0/1/2/15), lower 0, upper
//!   255. For sRGB formats the alpha sample carries the
//!   `KHR_DF_SAMPLE_DATATYPE_LINEAR` qualifier (alpha is stored
//!   linearly), matching the `ktx2` builder table.
//! - For BC7 the `DFD` is 44 bytes (probe section 3, byte-identical to
//!   the `ktx2` 0.5.0 generator in
//!   `src/dfd/generate.rs:556-557` — `BC7_UNORM_BLOCK` uses the
//!   `Counterpart` transfer (LINEAR) and `BC7_SRGB_BLOCK` uses SRGB,
//!   both `Cm::BC7` (134), texel block 4x4x1x1, 16 bytes/block,
//!   `Dt::Unorm`, one `BC_COLOR` (0) sample): vendor 0 / descriptor 0
//!   / version 2 header with `descriptorBlockSize = 40`, primaries
//!   BT709 (1), transfer SRGB (2) or LINEAR (1), straight-alpha flag
//!   0, texel block dimensions-1 `[3,3,0,0]`, `bytesPlane0 = 16`, and
//!   one 128-bit sample at bit offset 0 (channel 0, qualifiers 0,
//!   positions `[0,0,0,0]`, lower 0, upper `0xFFFFFFFF`, from
//!   `compressed_lower_upper(Unorm)`). Tests byte-compare both BC7
//!   DFDs against the `ktx2` crate's own generator.
//! - For ASTC 4x4 the `DFD` is likewise 44 bytes with the same shape
//!   (probe section 2.1, byte-identical to the `ktx2` 0.5.0 generator
//!   in `src/dfd/generate.rs:572-573` — `ASTC_4x4_UNORM_BLOCK` uses
//!   the `Counterpart` transfer (LINEAR) and `ASTC_4x4_SRGB_BLOCK`
//!   uses SRGB, both `Cm::ASTC` (162), texel block 4x4x1x1, 16
//!   bytes/block, `Dt::Unorm`, one `ASTC_DATA` (0) sample): only the
//!   color-model byte (162 vs BC7's 134) and the transfer selection
//!   differ from BC7. Tests byte-compare both ASTC DFDs against the
//!   `ktx2` crate's own generator.
//! - BC7/ASTC level padding: each level's RGBA8 bytes are padded up to
//!   multiple-of-4 dimensions by edge replication (coordinates
//!   clamped to the source bounds) before encoding, so a 5x3 level
//!   encodes as 8x4 = 2 blocks = 32 bytes. (The encoder replicates
//!   edges internally too; padding explicitly yields the same block
//!   pixels and makes the byte-length rule local to this crate.)
//! - Key/value data and supercompression global data are empty
//!   (offset 0, length 0, per spec sections 3.9.3-3.9.6).
//!
//! Note: two values suggested during planning (`typeSize = 4`,
//! `layerCount = 1`, and `VkFormat` 44) contradict the spec facts above;
//! this implementation follows the spec/`ktx2`-crate evidence, and the
//! tests assert the spec values through `ktx2::Reader`.
//!
//! # Limitations (Stages 1-3, by design)
//!
//! ASTC is 4x4 blocks only in v1 (6x6 and larger are a future settings
//! choice); there is no ETC2 mobile compression yet, so `Bc7` on the
//! Mobile target still falls back to uncompressed RGBA8, as documented
//! in the matrix above. No supercompression, no normal-map
//! renormalization. GPU upload/sampling of the BC7/ASTC blobs (wgpu
//! `TEXTURE_COMPRESSION_BC` / `TEXTURE_COMPRESSION_ASTC` feature
//! negotiation) is a renderer-slice concern and is not verified here
//! (this host has no mobile device); the BC7 container + blocks are
//! verified by the `ktx2` Reader and the independent `bcdec_rs`
//! decoder in tests, and the ASTC container + blocks by the `ktx2`
//! Reader plus `ctt-astcenc`'s own decompressor in unit tests.
//! `Bc7Effort` and `AstcPreset` are recorded in the cook key even for
//! [`Compression::Uncompressed`] (where they do not affect blob
//! bytes), keeping the settings string canonical; the pinned BC7/ASTC
//! encoder backend identities are fixed by the exact workspace
//! dependency pins, so a future backend change must also update the
//! settings string or schema (see [`cook_key`]). External textures
//! are not fetched: [`cook_texture`] rejects them, while [`cook_key`]
//! still hashes their relative path deterministically.

#![forbid(unsafe_code)]

use std::fmt;

use dabi_asset_types::{ColorSpace, TextureData, TextureSource};
use dabi_assets::CookKey;

/// Cooked-output schema version, folded into [`cook_key`]. Bump on any
/// `KTX2` writer layout change (old blobs stay addressable under their
/// old keys). Stages 2-3 keep this at 1: the container layout is
/// unchanged (same header/index/DFD sections for every encoding), and
/// BC7/ASTC blobs are distinguished from uncompressed ones by the
/// compression/effort/preset fields in the settings string (see
/// [`cook_key`]), so existing uncompressed keys' schema component is
/// preserved.
const COOK_SCHEMA_VERSION: u32 = 1;

/// Encoder identity folded into [`cook_key`].
const ENCODER_ID: &str = "dabi_cook";

/// `VK_FORMAT_R8G8B8A8_SRGB` (`ktx2` 0.5.0 `enums.rs`: value 43).
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
/// `VK_FORMAT_R8G8B8A8_UNORM` (`ktx2` 0.5.0 `enums.rs`: value 37).
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
/// `VK_FORMAT_BC7_SRGB_BLOCK` (`ktx2` 0.5.0 `enums.rs:213`: value 146).
const VK_FORMAT_BC7_SRGB_BLOCK: u32 = 146;
/// `VK_FORMAT_BC7_UNORM_BLOCK` (`ktx2` 0.5.0 `enums.rs:212`: value 145).
const VK_FORMAT_BC7_UNORM_BLOCK: u32 = 145;
/// `VK_FORMAT_ASTC_4x4_SRGB_BLOCK` (`ktx2` 0.5.0 `enums.rs:225`: value 158).
const VK_FORMAT_ASTC_4X4_SRGB_BLOCK: u32 = 158;
/// `VK_FORMAT_ASTC_4x4_UNORM_BLOCK` (`ktx2` 0.5.0 `enums.rs:224`: value 157).
const VK_FORMAT_ASTC_4X4_UNORM_BLOCK: u32 = 157;

/// `KTX2` file identifier (`«KTX 20»`), spec section 3.1.
const KTX2_IDENTIFIER: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Size of the `KTX2` header including the identifier, in bytes.
const HEADER_LEN: usize = 80;
/// Size of one level-index entry (`byteOffset`, `byteLength`,
/// `uncompressedByteLength`, each `u64` little-endian).
const LEVEL_INDEX_LEN: usize = 24;
/// Total `DFD` size for our single basic `R8G8B8A8` block:
/// 4 (total-size field) + 8 (block header) + 16 (fixed basic fields)
/// + 4 * 16 (samples).
const DFD_LEN: usize = 92;
/// `descriptorBlockSize` of the basic block (everything after the
/// 4-byte total-size field).
const DFD_BLOCK_LEN: usize = DFD_LEN - 4;
/// Total `DFD` size for our single basic BC7 block: 4 (total-size
/// field) + 8 (block header) + 16 (fixed basic fields) + 16 (the one
/// 128-bit sample).
const DFD_BC7_LEN: usize = 44;
/// Total `DFD` size for our single basic ASTC 4x4 block: same 44-byte
/// shape as BC7 (only the color-model byte differs).
const DFD_ASTC_LEN: usize = 44;

/// `mipPadding` alignment for uncompressed RGBA8 levels:
/// `lcm(texel_block_size = 4, 4)`.
const LEVEL_ALIGNMENT_RGBA8: u64 = 4;
/// `mipPadding` alignment for BC7 levels: `lcm(16, 4)`.
const LEVEL_ALIGNMENT_BC7: u64 = 16;
/// `mipPadding` alignment for ASTC levels: `lcm(16, 4)`.
const LEVEL_ALIGNMENT_ASTC: u64 = 16;

/// Block-compression encoding requested for a cook: "use where the
/// target supports it" (see the crate-level behavior matrix).
/// Defaults to [`Compression::Uncompressed`] (the Stage-1 path).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Compression {
    /// Store uncompressed RGBA8 levels (Stage-1 behavior).
    #[default]
    Uncompressed,
    /// Store BC7 blocks on Desktop; fall back to uncompressed RGBA8
    /// on Mobile (no ETC2 mobile encoder yet).
    Bc7,
    /// Store ASTC 4x4 blocks on either target (explicit request
    /// honored; Desktop users normally pick [`Compression::Bc7`]).
    /// Block size is 4x4 only in v1.
    Astc4x4,
}

impl Compression {
    /// Stable settings/key string for this compression.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Uncompressed => "uncompressed",
            Self::Bc7 => "bc7",
            Self::Astc4x4 => "astc4x4",
        }
    }
}

impl fmt::Display for Compression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// BC7 encoder search effort (maps to `texture-compressor`'s
/// `Effort`). Only affects blobs when [`Compression::Bc7`] is
/// effective (Desktop target); it is still recorded in the cook key
/// for uncompressed cooks. Defaults to [`Bc7Effort::Balanced`] (the
/// Stage-2 probe's recommended default: ~35.5 dB / RMSE 4.30 on the
/// synthetic gradient, ~41.3 dB on the downscaled Fox fixture).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Bc7Effort {
    /// Limited search (fastest).
    Fast,
    /// Intermediate search budget (default).
    #[default]
    Balanced,
    /// Broader search (slowest; marginal quality gain over Balanced
    /// in the probe).
    Quality,
}

impl Bc7Effort {
    /// Stable settings/key string for this effort.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
        }
    }

    /// The pinned `texture-compressor` effort this preset maps to.
    const fn to_texture_compressor(self) -> texture_compressor::Effort {
        match self {
            Self::Fast => texture_compressor::Effort::Fast,
            Self::Balanced => texture_compressor::Effort::Balanced,
            Self::Quality => texture_compressor::Effort::Quality,
        }
    }
}

impl fmt::Display for Bc7Effort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// ASTC encoder search preset (maps to `ctt-astcenc`'s `Preset`).
/// Only affects blobs when [`Compression::Astc4x4`] is requested; it
/// is still recorded in the cook key otherwise. Defaults to
/// [`AstcPreset::Medium`] (the Stage-3 probe's recommended default:
/// 40.00 dB PSNR on the 64x64 Fox fixture at 4x4, vs 40.35 dB for
/// Thorough at ~2.2x the encode time).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AstcPreset {
    /// Limited search (`ctt-astcenc` `Preset::Fast`, quality 10.0).
    Fast,
    /// Intermediate search budget (default; `Preset::Medium`, 60.0).
    #[default]
    Medium,
    /// Broader search (`Preset::Thorough`, 98.0; slowest).
    Thorough,
}

impl AstcPreset {
    /// Stable settings/key string for this preset.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::Thorough => "thorough",
        }
    }

    /// The pinned `ctt-astcenc` preset this maps to (registry source
    /// `src/lib.rs`: `Fast`/`Medium`/`Thorough` are the named points
    /// 10.0/60.0/98.0 of the continuous quality knob).
    const fn to_ctt_preset(self) -> ctt_astcenc::Preset {
        match self {
            Self::Fast => ctt_astcenc::Preset::Fast,
            Self::Medium => ctt_astcenc::Preset::Medium,
            Self::Thorough => ctt_astcenc::Preset::Thorough,
        }
    }
}

impl fmt::Display for AstcPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target platform family a texture is cooked for (ADR-0006).
/// `Desktop` is the only target where BC7 is stored; `Mobile` stores
/// the uncompressed blob when BC7 is requested (documented fallback —
/// there is no ETC2 encoder yet). ASTC 4x4 is stored on either target
/// when explicitly requested. The target is always recorded in the
/// cook key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CookTarget {
    /// Desktop (BC7 when [`Compression::Bc7`] is requested; ASTC 4x4
    /// when [`Compression::Astc4x4`] is requested).
    Desktop,
    /// Mobile (ASTC 4x4 when requested; BC7 falls back to RGBA8).
    Mobile,
}

impl CookTarget {
    /// Stable settings/key string for this target.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Desktop => "desktop",
            Self::Mobile => "mobile",
        }
    }
}

impl fmt::Display for CookTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Settings for one cook (recorded in the cook key; see [`cook_key`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CookSettings {
    /// Whether to generate the full mip chain down to 1x1.
    pub generate_mipmaps: bool,
    /// Cap on the longest decoded side, applied before mip generation.
    /// Must be > 0.
    pub max_dimension: u32,
    /// Requested block compression (see the crate-level behavior
    /// matrix). Defaults to [`Compression::Uncompressed`].
    pub compression: Compression,
    /// BC7 encoder effort, used when `compression` is
    /// [`Compression::Bc7`] on Desktop. Defaults to
    /// [`Bc7Effort::Balanced`].
    pub bc7_effort: Bc7Effort,
    /// ASTC encoder preset, used when `compression` is
    /// [`Compression::Astc4x4`]. Defaults to [`AstcPreset::Medium`].
    pub astc_preset: AstcPreset,
}

impl Default for CookSettings {
    /// Mipmaps on, longest side capped at 4096, uncompressed RGBA8,
    /// BC7 effort Balanced, ASTC preset Medium.
    fn default() -> Self {
        Self {
            generate_mipmaps: true,
            max_dimension: 4096,
            compression: Compression::Uncompressed,
            bc7_effort: Bc7Effort::Balanced,
            astc_preset: AstcPreset::Medium,
        }
    }
}

/// A cooked texture: one hand-written `KTX2` blob plus its
/// base-level dimensions and format name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookedTexture {
    /// Complete `KTX2` file bytes.
    pub ktx2_bytes: Vec<u8>,
    /// Base-level width in texels (after the `max_dimension` cap).
    pub width: u32,
    /// Base-level height in texels (after the `max_dimension` cap).
    pub height: u32,
    /// Number of stored mip levels (>= 1).
    pub mip_level_count: u32,
    /// Vulkan format name of the levels *actually stored* (see the
    /// crate-level behavior matrix): `"VK_FORMAT_R8G8B8A8_SRGB"`
    /// (sRGB) / `"VK_FORMAT_R8G8B8A8_UNORM"` (otherwise) for the
    /// uncompressed encoding — including the documented Mobile
    /// fallback when BC7 was requested — or
    /// `"VK_FORMAT_BC7_SRGB_BLOCK"` (sRGB) /
    /// `"VK_FORMAT_BC7_UNORM_BLOCK"` (otherwise) for stored BC7, or
    /// `"VK_FORMAT_ASTC_4x4_SRGB_BLOCK"` (sRGB) /
    /// `"VK_FORMAT_ASTC_4x4_UNORM_BLOCK"` (otherwise) for stored
    /// ASTC 4x4.
    pub vk_format_name: &'static str,
}

/// Errors from [`cook_texture`]. Cooking never substitutes a fallback
/// blob silently (ADR-0006 failure modes).
#[derive(Debug, thiserror::Error)]
pub enum CookError {
    /// The texture source is `External`; Stage 1 cooks embedded bytes
    /// only and importers never fetch external files.
    #[error("external texture sources cannot be cooked in Stage 1 (embedded bytes required)")]
    ExternalTexture,
    /// The embedded bytes could not be decoded as PNG/JPEG (including
    /// empty bytes). The payload names the texture when it has a name.
    #[error("failed to decode texture: {0}")]
    Decode(String),
    /// Zero or otherwise invalid dimensions in settings or source.
    #[error("invalid texture dimensions: {0}")]
    InvalidDimensions(String),
    /// The cooked levels could not be encoded into a `KTX2` container
    /// (size overflow or an internal layout invariant failure).
    #[error("failed to encode texture: {0}")]
    Encode(String),
}

/// Decodes encoded image `bytes` (PNG/JPEG, sniffed from magic bytes
/// via the `image` crate — the same decode [`cook_texture`] uses) to
/// tight-packed RGBA8, returning `(width, height, rgba)` with
/// `rgba.len() == width * height * 4` (row-major, top row first).
///
/// This is the shared decode half of the cook path, factored out for
/// callers that need raw decoded pixels without cooking a `KTX2` blob
/// (editor/runtime base-color texture upload: decode → GPU texture).
/// No color-space conversion happens here: bytes are stored-space
/// RGBA8 exactly as decoded (sRGB linearization is a cook-path step,
/// not a decode step).
///
/// # Errors
///
/// - [`CookError::Decode`] if `bytes` are empty or not a decodable
///   PNG/JPEG (the payload is the decoder's message).
/// - [`CookError::InvalidDimensions`] if the decoded image has a zero
///   dimension.
/// - [`CookError::Encode`] if the decoded RGBA8 length does not match
///   `width * height * 4` (an internal invariant failure).
pub fn decode_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), CookError> {
    if bytes.is_empty() {
        return Err(CookError::Decode("empty texture bytes".to_owned()));
    }
    // `image` sniffs the format from the magic bytes (features: png,
    // jpeg only); any recorded MIME type is advisory and ignored.
    let decoded =
        image::load_from_memory(bytes).map_err(|err| CookError::Decode(err.to_string()))?;
    let width = decoded.width();
    let height = decoded.height();
    if width == 0 || height == 0 {
        return Err(CookError::InvalidDimensions(format!(
            "decoded texture is {width}x{height}"
        )));
    }
    let rgba8 = decoded.to_rgba8().into_raw();
    let expected_len = checked_rgba_len(width, height)?;
    if rgba8.len() != expected_len {
        return Err(CookError::Encode(format!(
            "decoded RGBA8 length {} does not match {width}x{height} (expected {expected_len})",
            rgba8.len()
        )));
    }
    Ok((width, height, rgba8))
}

/// Decodes `tex`, applies the `max_dimension` cap, builds the mip chain
/// (see crate docs for the color-space and filter rules), encodes each
/// level per `settings.compression`/`target` (see the crate-level
/// behavior matrix) and wraps the levels in a `KTX2` container.
///
/// # Errors
///
/// - [`CookError::ExternalTexture`] if `tex.source` is external.
/// - [`CookError::Decode`] if the embedded bytes are empty or are not a
///   decodable PNG/JPEG.
/// - [`CookError::InvalidDimensions`] if `settings.max_dimension` is 0
///   or the decoded image has a zero dimension.
/// - [`CookError::Encode`] if a level size or file offset overflows,
///   or if BC7 encoding fails on Desktop / ASTC encoding fails on
///   either target (never a silent substitution).
pub fn cook_texture(
    tex: &TextureData,
    settings: &CookSettings,
    target: CookTarget,
) -> Result<CookedTexture, CookError> {
    if settings.max_dimension == 0 {
        return Err(CookError::InvalidDimensions(
            "max_dimension must be greater than 0".to_owned(),
        ));
    }

    let bytes = match &tex.source {
        TextureSource::Embedded { bytes, .. } => bytes.as_slice(),
        TextureSource::External { .. } => return Err(CookError::ExternalTexture),
    };
    // Shared decode ([`decode_rgba8`]): decode failures are re-wrapped
    // with the texture-name context this path has always added;
    // dimension/length failures pass through unchanged. Behaviour is
    // identical to the former inline decode (same error variants and
    // messages, plus the name prefix on decode errors).
    let (width, height, rgba8) = decode_rgba8(bytes).map_err(|err| match err {
        CookError::Decode(message) => CookError::Decode(decode_context(tex, message)),
        other => other,
    })?;

    let srgb = tex.color_space == ColorSpace::SRgb;

    // Working buffer: straight-alpha RGBA as `f32` in 0.0..=1.0. For
    // sRGB maps RGB is linear (EOTF applied); otherwise it is the
    // stored-space value. Alpha is byte/255 in both cases.
    let base_pixels = working_pixels(&rgba8, srgb)?;

    // Cap the longest side before generating mips (area-average box in
    // working space; see crate docs for the filter choice).
    let (capped_w, capped_h) = capped_dimensions(width, height, settings.max_dimension);
    let base_pixels = if (capped_w, capped_h) == (width, height) {
        base_pixels
    } else {
        resize_area(&base_pixels, width, height, capped_w, capped_h)?
    };

    // Mip chain in working space, then encode each level back to bytes.
    let chain = mip_chain_dimensions(capped_w, capped_h, settings.generate_mipmaps);
    let mut working_levels: Vec<Vec<[f32; 4]>> = Vec::with_capacity(chain.len());
    working_levels.push(base_pixels);
    let mut prev_w = capped_w;
    let mut prev_h = capped_h;
    for &(next_w, next_h) in chain.iter().skip(1) {
        let prev = working_levels
            .last()
            .ok_or_else(|| CookError::Encode("mip chain lost its previous level".to_owned()))?;
        let downscaled = box_downscale_half(prev, prev_w, prev_h, next_w, next_h)?;
        working_levels.push(downscaled);
        prev_w = next_w;
        prev_h = next_h;
    }

    let mut encoded_levels: Vec<LevelBytes> = Vec::with_capacity(chain.len());
    for (&(level_w, level_h), pixels) in chain.iter().zip(working_levels.iter()) {
        encoded_levels.push(encode_level(pixels, level_w, level_h, srgb)?);
    }
    let mip_level_count = u32::try_from(encoded_levels.len())
        .map_err(|_| CookError::Encode("too many mip levels".to_owned()))?;

    let stored = resolve_stored_encoding(encoded_levels, srgb, *settings, target)?;
    let ktx2_bytes = write_ktx2(
        &stored.levels,
        stored.vk_format,
        &stored.dfd,
        stored.level_alignment,
    )?;
    let vk_format_name = stored.vk_format_name;

    Ok(CookedTexture {
        ktx2_bytes,
        width: capped_w,
        height: capped_h,
        mip_level_count,
        vk_format_name,
    })
}

/// The stored level encoding resolved from `(compression, target,
/// color space)` — see the crate-level behavior matrix. BC7 is
/// effective only on Desktop when requested; Mobile falls back to
/// uncompressed RGBA8. ASTC 4x4 is effective on either target when
/// requested.
struct StoredEncoding {
    vk_format: u32,
    vk_format_name: &'static str,
    dfd: Vec<u8>,
    level_alignment: u64,
    levels: Vec<LevelBytes>,
}

/// Resolves the stored encoding for `encoded_levels` (packed RGBA8
/// per level) and, when BC7 (Desktop) or ASTC 4x4 (either target) is
/// effective, encodes every level to blocks of that format. Encoder
/// failures propagate as [`CookError::Encode`].
fn resolve_stored_encoding(
    encoded_levels: Vec<LevelBytes>,
    srgb: bool,
    settings: CookSettings,
    target: CookTarget,
) -> Result<StoredEncoding, CookError> {
    if matches!(settings.compression, Compression::Astc4x4) {
        let mut astc_levels = Vec::with_capacity(encoded_levels.len());
        for level in &encoded_levels {
            astc_levels.push(encode_level_astc(level, settings.astc_preset, srgb)?);
        }
        let (vk_format, vk_format_name) = if srgb {
            (
                VK_FORMAT_ASTC_4X4_SRGB_BLOCK,
                "VK_FORMAT_ASTC_4x4_SRGB_BLOCK",
            )
        } else {
            (
                VK_FORMAT_ASTC_4X4_UNORM_BLOCK,
                "VK_FORMAT_ASTC_4x4_UNORM_BLOCK",
            )
        };
        return Ok(StoredEncoding {
            vk_format,
            vk_format_name,
            dfd: dfd_bytes_astc(srgb).to_vec(),
            level_alignment: LEVEL_ALIGNMENT_ASTC,
            levels: astc_levels,
        });
    }
    let use_bc7 =
        matches!(settings.compression, Compression::Bc7) && matches!(target, CookTarget::Desktop);
    if !use_bc7 {
        let (vk_format, vk_format_name) = if srgb {
            (VK_FORMAT_R8G8B8A8_SRGB, "VK_FORMAT_R8G8B8A8_SRGB")
        } else {
            (VK_FORMAT_R8G8B8A8_UNORM, "VK_FORMAT_R8G8B8A8_UNORM")
        };
        return Ok(StoredEncoding {
            vk_format,
            vk_format_name,
            dfd: dfd_bytes(srgb).to_vec(),
            level_alignment: LEVEL_ALIGNMENT_RGBA8,
            levels: encoded_levels,
        });
    }
    let mut bc7_levels = Vec::with_capacity(encoded_levels.len());
    for level in &encoded_levels {
        bc7_levels.push(encode_level_bc7(level, settings.bc7_effort)?);
    }
    let (vk_format, vk_format_name) = if srgb {
        (VK_FORMAT_BC7_SRGB_BLOCK, "VK_FORMAT_BC7_SRGB_BLOCK")
    } else {
        (VK_FORMAT_BC7_UNORM_BLOCK, "VK_FORMAT_BC7_UNORM_BLOCK")
    };
    Ok(StoredEncoding {
        vk_format,
        vk_format_name,
        dfd: dfd_bytes_bc7(srgb).to_vec(),
        level_alignment: LEVEL_ALIGNMENT_BC7,
        levels: bc7_levels,
    })
}

/// Computes the deterministic cook key for `tex` under `settings` and
/// `target` (spec section 6.3; ADR-0006 "`CookKey` integration").
///
/// This is [`CookKey::compute`] from `dabi_assets` with:
///
/// - source input: a folded digest (via `dabi_assets::hash_parts`) over
///   the embedded bytes (or, for external textures, the relative-path
///   bytes), the texture name, and the color-space label, so a rename
///   or relabel invalidates the cooked blob per ADR-0006. For external
///   textures the path bytes stand in for pixel bytes, keeping the key
///   deterministic even though [`cook_texture`] itself rejects them.
/// - importer id `"dabi_cook"`, importer version
///   `env!("CARGO_PKG_VERSION")` (the crate version; encoder changes
///   must bump it or the schema below),
/// - settings string built manually (this crate does not depend on
///   `serde_json`):
///   `format!("mips={};max={};target={};compression={};effort={};astc_preset={}")`,
///   e.g. `"mips=true;max=4096;target=desktop;compression=bc7;effort=balanced;astc_preset=medium"`
///   or `"mips=true;max=4096;target=mobile;compression=uncompressed;effort=balanced;astc_preset=medium"`.
///   Compression, effort and ASTC preset are always recorded
///   (Stage-3 format; Stage-1 keys used the shorter
///   `mips=...;max=...;target=...` string and Stage-2 keys lacked the
///   `astc_preset` field, so keys changed when this format was
///   introduced — old blobs stay addressable under their old keys).
///   Effort/preset are recorded even for uncompressed cooks, where
///   they do not affect blob bytes, keeping the string canonical.
/// - schema version 1 (unchanged in Stages 2-3: the container layout
///   is the same for every encoding, and compression/effort/preset
///   above distinguish BC7/ASTC blobs), and the target string
///   (`"desktop"`/`"mobile"`).
#[must_use]
pub fn cook_key(tex: &TextureData, settings: &CookSettings, target: CookTarget) -> CookKey {
    let primary: &[u8] = match &tex.source {
        TextureSource::Embedded { bytes, .. } => bytes.as_slice(),
        TextureSource::External { relative_path } => relative_path.as_bytes(),
    };
    let folded = dabi_assets::hash_parts(&[
        primary,
        tex.name.as_bytes(),
        color_space_label(tex.color_space).as_bytes(),
    ]);
    let settings_str = format!(
        "mips={};max={};target={};compression={};effort={};astc_preset={}",
        settings.generate_mipmaps,
        settings.max_dimension,
        target.as_str(),
        settings.compression.as_str(),
        settings.bc7_effort.as_str(),
        settings.astc_preset.as_str()
    );
    CookKey::compute(
        folded.as_bytes(),
        ENCODER_ID,
        env!("CARGO_PKG_VERSION"),
        &settings_str,
        COOK_SCHEMA_VERSION,
        target.as_str(),
    )
}

/// Stable label for a color space, folded into the cook key.
const fn color_space_label(color_space: ColorSpace) -> &'static str {
    match color_space {
        ColorSpace::SRgb => "srgb",
        ColorSpace::Linear => "linear",
        ColorSpace::Unknown => "unknown",
    }
}

/// Prefixes a decode failure with the texture name when it has one, so
/// errors name the offending texture (ADR-0006 failure modes).
fn decode_context(tex: &TextureData, message: String) -> String {
    if tex.name.is_empty() {
        message
    } else {
        format!("{}: {message}", tex.name)
    }
}

/// `width * height * 4` with overflow reported as an encode error.
fn checked_rgba_len(width: u32, height: u32) -> Result<usize, CookError> {
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| CookError::Encode("texture pixel count overflows usize".to_owned()))?;
    pixels
        .checked_mul(4)
        .ok_or_else(|| CookError::Encode("texture byte length overflows usize".to_owned()))
}

/// Exact piecewise sRGB EOTF (IEC 61966-2-1) as a 256-entry table:
/// `c / 12.92` for `c <= 0.04045`, else `((c + 0.055) / 1.055)^2.4`,
/// with `c = byte / 255`.
fn srgb_to_linear_lut() -> [f32; 256] {
    let mut lut = [0.0_f32; 256];
    for byte in 0..=255_u8 {
        let c = f32::from(byte) / 255.0;
        lut[usize::from(byte)] = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
}

/// Multiplies a 0.0..=1.0 working value by 255, rounds, and clamps into
/// a byte. The value is clamped before the cast, so the cast cannot
/// truncate an out-of-range value.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn encode_straight_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Inverse sRGB EOTF for one linear channel (exact piecewise form):
/// `12.92 * l` for `l <= 0.003_130_8`, else
/// `1.055 * l^(1/2.4) - 0.055`, then quantized like
/// [`encode_straight_byte`].
fn encode_srgb_byte(linear: f32) -> u8 {
    let linear = linear.clamp(0.0, 1.0);
    let encoded = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    encode_straight_byte(encoded)
}

/// Converts decoded RGBA8 bytes to the working `f32` buffer (see
/// [`cook_texture`] for the space rules; alpha is byte/255 always).
fn working_pixels(rgba8: &[u8], srgb: bool) -> Result<Vec<[f32; 4]>, CookError> {
    let (pixels, remainder) = rgba8.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(CookError::Encode(
            "decoded RGBA8 length is not a multiple of 4".to_owned(),
        ));
    }
    let lut = if srgb {
        Some(srgb_to_linear_lut())
    } else {
        None
    };
    let mut out = Vec::with_capacity(pixels.len());
    for px in pixels {
        let convert = |byte: u8| -> f32 {
            let v = f32::from(byte) / 255.0;
            match lut {
                Some(table) => table[usize::from(byte)],
                None => v,
            }
        };
        out.push([
            convert(px[0]),
            convert(px[1]),
            convert(px[2]),
            f32::from(px[3]) / 255.0,
        ]);
    }
    Ok(out)
}

/// Dimensions after applying the `max_dimension` cap: unchanged when
/// both sides fit, otherwise the longest side becomes exactly
/// `max_dimension` and the other side scales proportionally (rounded
/// half-up, at least 1). `max_dimension` must be > 0.
fn capped_dimensions(width: u32, height: u32, max_dimension: u32) -> (u32, u32) {
    fn scaled(other: u32, longest: u32, max_dimension: u32) -> u32 {
        let numerator = u64::from(other) * u64::from(max_dimension) + u64::from(longest / 2);
        let quotient = numerator / u64::from(longest);
        u32::try_from(quotient).unwrap_or(u32::MAX).max(1)
    }
    if width <= max_dimension && height <= max_dimension {
        return (width, height);
    }
    if width >= height {
        (max_dimension, scaled(height, width, max_dimension))
    } else {
        (scaled(width, height, max_dimension), max_dimension)
    }
}

/// The full level-size sequence: base first, then repeatedly
/// `max(1, dim / 2)` (floor, the `KTX2` spec formula clamped at 1)
/// down to 1x1, or just the base level when `generate_mipmaps` is
/// false. Both dimensions must be >= 1.
fn mip_chain_dimensions(width: u32, height: u32, generate_mipmaps: bool) -> Vec<(u32, u32)> {
    let mut chain = vec![(width, height)];
    if !generate_mipmaps {
        return chain;
    }
    let mut current = (width, height);
    while current != (1, 1) {
        let next = ((current.0 / 2).max(1), (current.1 / 2).max(1));
        chain.push(next);
        current = next;
    }
    chain
}

/// One encoded mip level: actual texel dimensions plus the stored
/// level bytes (packed RGBA8 for the uncompressed encoding, BC7 or
/// ASTC blocks for those encodings — `data.len()` is then
/// `ceil(w/4) * ceil(h/4) * 16`, not `w * h * 4`).
struct LevelBytes {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

/// Encodes one working-space level back to RGBA8 bytes. For sRGB maps
/// RGB goes through the inverse EOTF; alpha is always straight.
fn encode_level(
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
    srgb: bool,
) -> Result<LevelBytes, CookError> {
    if pixels.len() != checked_rgba_len(width, height)? / 4 {
        return Err(CookError::Encode(format!(
            "working level {width}x{height} has {} pixels",
            pixels.len()
        )));
    }
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    for px in pixels {
        if srgb {
            rgba.push(encode_srgb_byte(px[0]));
            rgba.push(encode_srgb_byte(px[1]));
            rgba.push(encode_srgb_byte(px[2]));
        } else {
            rgba.push(encode_straight_byte(px[0]));
            rgba.push(encode_straight_byte(px[1]));
            rgba.push(encode_straight_byte(px[2]));
        }
        rgba.push(encode_straight_byte(px[3]));
    }
    Ok(LevelBytes {
        width,
        height,
        data: rgba,
    })
}

/// Pads packed RGBA8 level bytes up to multiple-of-4 dimensions by
/// edge replication: destination texel `(x, y)` copies source texel
/// `(min(x, width-1), min(y, height-1))`. Returns the padded bytes
/// and the padded dimensions (which the `KTX2` header must *not*
/// use — it stores the level's actual dimensions).
fn pad_rgba_to_block_multiple(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, u32, u32), CookError> {
    if width == 0 || height == 0 {
        return Err(CookError::Encode(format!(
            "cannot block-pad a {width}x{height} level"
        )));
    }
    if rgba.len() != checked_rgba_len(width, height)? {
        return Err(CookError::Encode(format!(
            "level {width}x{height} has {} RGBA8 bytes",
            rgba.len()
        )));
    }
    let src_w = usize::try_from(width)
        .map_err(|_| CookError::Encode("width overflows usize".to_owned()))?;
    let src_h = usize::try_from(height)
        .map_err(|_| CookError::Encode("height overflows usize".to_owned()))?;
    let padded_w = src_w
        .div_ceil(4)
        .checked_mul(4)
        .ok_or_else(|| CookError::Encode("padded width overflows".to_owned()))?;
    let padded_h = src_h
        .div_ceil(4)
        .checked_mul(4)
        .ok_or_else(|| CookError::Encode("padded height overflows".to_owned()))?;
    let padded_u32_dims = (
        u32::try_from(padded_w)
            .map_err(|_| CookError::Encode("padded width overflows u32".to_owned()))?,
        u32::try_from(padded_h)
            .map_err(|_| CookError::Encode("padded height overflows u32".to_owned()))?,
    );
    let padded_len = padded_w
        .checked_mul(padded_h)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| CookError::Encode("padded level length overflows".to_owned()))?;
    let mut padded = Vec::with_capacity(padded_len);
    for dy in 0..padded_h {
        let sy = dy.min(src_h - 1);
        for dx in 0..padded_w {
            let sx = dx.min(src_w - 1);
            let index = sy
                .checked_mul(src_w)
                .and_then(|row| row.checked_add(sx))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| CookError::Encode("padded texel index overflows".to_owned()))?;
            let texel = rgba
                .get(index..index + 4)
                .ok_or_else(|| CookError::Encode("padded texel out of bounds".to_owned()))?;
            padded.extend_from_slice(texel);
        }
    }
    Ok((padded, padded_u32_dims.0, padded_u32_dims.1))
}

/// Encodes one RGBA8 mip level to BC7 blocks with the pinned
/// `texture-compressor` encoder. The level is first padded to
/// multiple-of-4 dimensions by edge replication (see
/// [`pad_rgba_to_block_multiple`]); the returned level keeps the
/// actual dimensions and `data.len() == ceil(w/4) * ceil(h/4) * 16`.
/// Encoder failures are [`CookError::Encode`] — never a silent
/// fallback.
fn encode_level_bc7(level: &LevelBytes, effort: Bc7Effort) -> Result<LevelBytes, CookError> {
    let context = format!("{}x{}", level.width, level.height);
    let (padded, padded_w, padded_h) =
        pad_rgba_to_block_multiple(&level.data, level.width, level.height)?;
    let stride = usize::try_from(padded_w)
        .ok()
        .and_then(|w| w.checked_mul(4))
        .ok_or_else(|| CookError::Encode("BC7 stride overflows".to_owned()))?;
    let view = texture_compressor::ImageView::rgba8(&padded, padded_w, padded_h, stride)
        .map_err(|err| CookError::Encode(format!("BC7 encode view failed for {context}: {err}")))?;
    let settings = texture_compressor::Settings::new(
        texture_compressor::Format::Bc7,
        effort.to_texture_compressor(),
    );
    let blocks = texture_compressor::encode(view, &settings)
        .map_err(|err| CookError::Encode(format!("BC7 encode failed for {context}: {err}")))?;
    let expected =
        texture_compressor::encoded_len(texture_compressor::Format::Bc7, padded_w, padded_h)
            .map_err(|err| {
                CookError::Encode(format!("BC7 encoded length failed for {context}: {err}"))
            })?;
    if blocks.len() != expected {
        return Err(CookError::Encode(format!(
            "BC7 level {context} encoded to {} bytes, expected {expected}",
            blocks.len()
        )));
    }
    Ok(LevelBytes {
        width: level.width,
        height: level.height,
        data: blocks,
    })
}

/// Encodes one RGBA8 mip level to ASTC 4x4 blocks with the pinned
/// `ctt-astcenc` encoder, mirroring [`encode_level_bc7`]: the level is
/// first padded to multiple-of-4 dimensions by edge replication (see
/// [`pad_rgba_to_block_multiple`]), so the returned level keeps the
/// actual dimensions and `data.len() == ceil(w/4) * ceil(h/4) * 16`.
///
/// Profile follows the color space: sRGB maps encode with
/// `Profile::LdrSrgb` (8-bit sRGB-gamma RGB, linear alpha), Linear /
/// Unknown maps with `Profile::Ldr` (8-bit linear LDR), matching the
/// `*_SRGB_BLOCK` / `*_UNORM_BLOCK` vkFormats respectively. Both use
/// `Flags::USE_DECODE_UNORM8` (runtime sampling as unorm8, the common
/// color-texture path; the Stage-3 probe's usage). A fresh encoder
/// context is created per level — context reuse across levels was not
/// probed, so none is assumed. Encoder failures are
/// [`CookError::Encode`] — never a silent fallback to another format
/// for an explicit [`Compression::Astc4x4`] request.
fn encode_level_astc(
    level: &LevelBytes,
    preset: AstcPreset,
    srgb: bool,
) -> Result<LevelBytes, CookError> {
    let context = format!("{}x{}", level.width, level.height);
    let (mut padded, padded_w, padded_h) =
        pad_rgba_to_block_multiple(&level.data, level.width, level.height)?;
    let blocks_x = usize::try_from(padded_w)
        .map_err(|_| CookError::Encode("ASTC padded width overflows usize".to_owned()))?
        / 4;
    let blocks_y = usize::try_from(padded_h)
        .map_err(|_| CookError::Encode("ASTC padded height overflows usize".to_owned()))?
        / 4;
    let expected = blocks_x
        .checked_mul(blocks_y)
        .and_then(|blocks| blocks.checked_mul(16))
        .ok_or_else(|| CookError::Encode("ASTC encoded length overflows".to_owned()))?;
    let profile = if srgb {
        ctt_astcenc::Profile::LdrSrgb
    } else {
        ctt_astcenc::Profile::Ldr
    };
    let config = ctt_astcenc::config_init(
        profile,
        4,
        4,
        1,
        preset.to_ctt_preset(),
        ctt_astcenc::Flags::USE_DECODE_UNORM8,
    )
    .map_err(|err| CookError::Encode(format!("ASTC encode config failed for {context}: {err}")))?;
    let mut encoder = ctt_astcenc::Context::new(&config).map_err(|err| {
        CookError::Encode(format!("ASTC encode context failed for {context}: {err}"))
    })?;
    // The bindgen image struct carries a pointer to a one-element
    // pointer array (the probe's usage); both the pixel buffer and the
    // pointer array outlive the `compress` call below.
    let mut ptrs = [std::ptr::null_mut::<std::ffi::c_void>()];
    ptrs[0] = padded.as_mut_ptr().cast::<std::ffi::c_void>();
    let mut image = ctt_astcenc::bindings::astcenc_image {
        dim_x: padded_w,
        dim_y: padded_h,
        dim_z: 1,
        data_type: ctt_astcenc::bindings::astcenc_type_ASTCENC_TYPE_U8,
        data: ptrs.as_mut_ptr(),
    };
    let mut blocks = vec![0_u8; expected];
    encoder
        .compress(&mut image, ctt_astcenc::Swizzle::IDENTITY, &mut blocks)
        .map_err(|err| CookError::Encode(format!("ASTC encode failed for {context}: {err}")))?;
    Ok(LevelBytes {
        width: level.width,
        height: level.height,
        data: blocks,
    })
}

/// Halves a working level with a strict 2x2 box average (see crate docs
/// for the exact footprint and edge rules). `dst` dimensions must be
/// `mip_chain_dimensions` successors of `src`.
fn box_downscale_half(
    src: &[[f32; 4]],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<[f32; 4]>, CookError> {
    // Fixed tap order (0,0), (1,0), (0,1), (1,1) keeps sums deterministic.
    const TAPS: [(u32, u32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
    if src.len() != checked_rgba_len(src_w, src_h)? / 4 {
        return Err(CookError::Encode(format!(
            "source level {src_w}x{src_h} has {} pixels",
            src.len()
        )));
    }
    let src_w_usize = usize::try_from(src_w)
        .map_err(|_| CookError::Encode("width overflows usize".to_owned()))?;
    let mut out = Vec::with_capacity(
        usize::try_from(dst_w)
            .unwrap_or(usize::MAX)
            .checked_mul(usize::try_from(dst_h).unwrap_or(usize::MAX))
            .ok_or_else(|| CookError::Encode("destination pixel count overflows".to_owned()))?,
    );
    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let mut sum = [0.0_f32; 4];
            for &(tap_x, tap_y) in &TAPS {
                let sx = (u64::from(dx) * 2 + u64::from(tap_x)).min(u64::from(src_w - 1));
                let sy = (u64::from(dy) * 2 + u64::from(tap_y)).min(u64::from(src_h - 1));
                let sx = usize::try_from(sx)
                    .map_err(|_| CookError::Encode("tap x overflows usize".to_owned()))?;
                let sy = usize::try_from(sy)
                    .map_err(|_| CookError::Encode("tap y overflows usize".to_owned()))?;
                let index = sy
                    .checked_mul(src_w_usize)
                    .and_then(|row| row.checked_add(sx))
                    .ok_or_else(|| CookError::Encode("tap index overflows".to_owned()))?;
                let px = src
                    .get(index)
                    .ok_or_else(|| CookError::Encode("tap index out of bounds".to_owned()))?;
                for channel in 0..4 {
                    sum[channel] += px[channel];
                }
            }
            out.push([sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25, sum[3] * 0.25]);
        }
    }
    Ok(out)
}

/// Area-average (box) resample to arbitrary destination dimensions,
/// used only for the `max_dimension` cap. Overlap weights are computed
/// in exact integer arithmetic: source pixel `sx` spans
/// `[sx*dst_w, (sx+1)*dst_w)` and destination pixel `dx` covers
/// `[dx*src_w, (dx+1)*src_w)` in coordinates scaled by `dst_w` (and
/// likewise for y), so each weight is an exact integer overlap and the
/// weights for one destination pixel sum to `src_w * src_h`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn resize_area(
    src: &[[f32; 4]],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<[f32; 4]>, CookError> {
    if src.len() != checked_rgba_len(src_w, src_h)? / 4 {
        return Err(CookError::Encode(format!(
            "source level {src_w}x{src_h} has {} pixels",
            src.len()
        )));
    }
    if (src_w, src_h) == (dst_w, dst_h) {
        return Ok(src.to_vec());
    }
    let dst_len = usize::try_from(dst_w)
        .unwrap_or(usize::MAX)
        .checked_mul(usize::try_from(dst_h).unwrap_or(usize::MAX))
        .ok_or_else(|| CookError::Encode("destination pixel count overflows".to_owned()))?;
    let total_weight = u64::from(src_w)
        .checked_mul(u64::from(src_h))
        .ok_or_else(|| CookError::Encode("area weight overflows".to_owned()))?;
    let total_f64 = total_weight as f64;
    let src_w_usize = usize::try_from(src_w)
        .map_err(|_| CookError::Encode("width overflows usize".to_owned()))?;

    let mut out = Vec::with_capacity(dst_len);
    for dy in 0..dst_h {
        let row_span_start = u64::from(dy) * u64::from(src_h);
        let row_span_end = u64::from(dy + 1) * u64::from(src_h);
        let tap_row_first = row_span_start / u64::from(dst_h);
        let tap_row_end = row_span_end.div_ceil(u64::from(dst_h));
        for dx in 0..dst_w {
            let col_span_start = u64::from(dx) * u64::from(src_w);
            let col_span_end = u64::from(dx + 1) * u64::from(src_w);
            let tap_col_first = col_span_start / u64::from(dst_w);
            let tap_col_last = col_span_end.div_ceil(u64::from(dst_w));
            let mut accum = [0.0_f64; 4];
            let mut tap_row = tap_row_first;
            while tap_row < tap_row_end {
                let overlap_y = (tap_row + 1)
                    .saturating_mul(u64::from(dst_h))
                    .min(row_span_end)
                    .saturating_sub((tap_row * u64::from(dst_h)).max(row_span_start));
                let mut tap_col = tap_col_first;
                while tap_col < tap_col_last {
                    let overlap_x = (tap_col + 1)
                        .saturating_mul(u64::from(dst_w))
                        .min(col_span_end)
                        .saturating_sub((tap_col * u64::from(dst_w)).max(col_span_start));
                    let weight = overlap_x
                        .checked_mul(overlap_y)
                        .ok_or_else(|| CookError::Encode("area weight overflows".to_owned()))?;
                    if weight > 0 {
                        let index = usize::try_from(tap_row)
                            .unwrap_or(usize::MAX)
                            .checked_mul(src_w_usize)
                            .and_then(|row| {
                                usize::try_from(tap_col)
                                    .ok()
                                    .and_then(|x| row.checked_add(x))
                            })
                            .ok_or_else(|| {
                                CookError::Encode("area tap index overflows".to_owned())
                            })?;
                        let px = src.get(index).ok_or_else(|| {
                            CookError::Encode("area tap index out of bounds".to_owned())
                        })?;
                        let weight_f64 = weight as f64;
                        for channel in 0..4 {
                            accum[channel] += f64::from(px[channel]) * weight_f64;
                        }
                    }
                    tap_col += 1;
                }
                tap_row += 1;
            }
            out.push([
                (accum[0] / total_f64) as f32,
                (accum[1] / total_f64) as f32,
                (accum[2] / total_f64) as f32,
                (accum[3] / total_f64) as f32,
            ]);
        }
    }
    Ok(out)
}

/// The 92-byte `DFD` section (total-size field + one basic block) for
/// uncompressed `R8G8B8A8`, following the layout documented at crate
/// level. `srgb` selects the transfer function and the alpha sample's
/// `LINEAR` qualifier.
fn dfd_bytes(srgb: bool) -> [u8; DFD_LEN] {
    // Sample channel ids in bit-offset order: R, G, B, alpha.
    const CHANNELS: [u8; 4] = [0, 1, 2, 15];
    let mut dfd = [0_u8; DFD_LEN];
    // dfdTotalSize, then block header: vendorId|descriptorType<<17 = 0,
    // versionNumber = 2, descriptorBlockSize = 88.
    dfd[0..4].copy_from_slice(&u32::try_from(DFD_LEN).unwrap_or(u32::MAX).to_le_bytes());
    dfd[8..10].copy_from_slice(&2_u16.to_le_bytes());
    dfd[10..12].copy_from_slice(
        &u16::try_from(DFD_BLOCK_LEN)
            .unwrap_or(u16::MAX)
            .to_le_bytes(),
    );
    // Basic fixed fields: colorModel RGBSDA=1, primaries BT709=1,
    // transfer SRGB=2 / LINEAR=1, flags straight alpha=0,
    // texelBlockDimensions-1 = [0,0,0,0], bytesPlanes = [4,0,...].
    dfd[12] = 1;
    dfd[13] = 1;
    dfd[14] = if srgb { 2 } else { 1 };
    dfd[15] = 0;
    dfd[20] = 4;
    // Samples: R,G,B,A at bit offsets 0,8,16,24; 8 bits each (stored
    // minus 1); positions all zero; lower 0, upper 255.
    for (i, &channel) in CHANNELS.iter().enumerate() {
        let start = 28 + i * 16;
        let bit_offset = u16::try_from(i * 8).unwrap_or(u16::MAX);
        dfd[start..start + 2].copy_from_slice(&bit_offset.to_le_bytes());
        dfd[start + 2] = 7; // bitLength 8, stored minus 1
        // Alpha keeps the LINEAR qualifier (1<<4 in this byte) only for
        // sRGB formats, where alpha is stored linearly.
        let qualifiers: u8 = u8::from(srgb && channel == 15);
        dfd[start + 3] = channel | (qualifiers << 4);
        dfd[start + 8..start + 12].copy_from_slice(&0_u32.to_le_bytes());
        dfd[start + 12..start + 16].copy_from_slice(&255_u32.to_le_bytes());
    }
    dfd
}

/// The 44-byte `DFD` section (total-size field + one basic block)
/// for BC7, following the layout documented at crate level
/// (`ktx2` 0.5.0 `dfd/generate.rs:556-557`; byte-identical to that
/// crate's generator, pinned by tests). `srgb` selects the transfer
/// function (SRGB=2 vs LINEAR=1); everything else is identical.
fn dfd_bytes_bc7(srgb: bool) -> [u8; DFD_BC7_LEN] {
    // Color model BC7 = 134 (`ktx2` 0.5.0 `enums.rs`).
    dfd_bytes_block_compressed(134, srgb)
}

/// The 44-byte `DFD` section (total-size field + one basic block)
/// for ASTC 4x4, following the layout documented at crate level
/// (`ktx2` 0.5.0 `dfd/generate.rs:572-573`; byte-identical to that
/// crate's generator, pinned by tests — the Stage-3 probe validated
/// the SRGB bytes the same way). `srgb` selects the transfer
/// function (SRGB=2 vs LINEAR=1 for the UNORM counterpart); the
/// color model is ASTC (162).
fn dfd_bytes_astc(srgb: bool) -> [u8; DFD_ASTC_LEN] {
    dfd_bytes_block_compressed(162, srgb)
}

/// Shared 44-byte `DFD` construction for the 4x4 block-compressed
/// encodings (BC7 and ASTC), which differ only in the color-model
/// byte (`generate.rs` rows for both use texel block [4,4,1], 16
/// bytes/block, `Dt::Unorm`, one channel-0 sample).
fn dfd_bytes_block_compressed(color_model: u8, srgb: bool) -> [u8; DFD_BC7_LEN] {
    let mut dfd = [0_u8; DFD_BC7_LEN];
    // dfdTotalSize=44, then block header: vendorId|descriptorType<<17
    // = 0, versionNumber = 2, descriptorBlockSize = 40.
    dfd[0..4].copy_from_slice(&u32::try_from(DFD_BC7_LEN).unwrap_or(u32::MAX).to_le_bytes());
    dfd[8..10].copy_from_slice(&2_u16.to_le_bytes());
    dfd[10..12].copy_from_slice(
        &u16::try_from(DFD_BC7_LEN - 4)
            .unwrap_or(u16::MAX)
            .to_le_bytes(),
    );
    // Basic fixed fields: colorModel BC7=134 / ASTC=162, primaries
    // BT709=1, transfer SRGB=2 / LINEAR=1, flags straight alpha=0,
    // texelBlockDimensions-1 = [3,3,0,0], bytesPlanes = [16,0,...].
    dfd[12] = color_model;
    dfd[13] = 1;
    dfd[14] = if srgb { 2 } else { 1 };
    dfd[15] = 0;
    dfd[16] = 3;
    dfd[17] = 3;
    dfd[20] = 16;
    // The one sample: bitOffset 0, bitLength 128 (stored minus 1),
    // channel 0 (BC_COLOR / ASTC_DATA) with no qualifiers, positions
    // all zero, lower 0, upper 0xFFFFFFFF (Unorm compressed bounds).
    dfd[30] = 127;
    dfd[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    dfd
}

/// Serializes the hand-written `KTX2` container (see crate docs for
/// the layout). Shared by every encoding: the caller supplies the
/// `vk_format`, the exact `DFD` section bytes (92-byte RGBA8 or
/// 44-byte BC7/ASTC), and the level `level_alignment` for
/// `mipPadding` (4 for RGBA8, 16 for BC7/ASTC). `levels` are in
/// base-first order with their actual dimensions; data is written
/// smallest-first.
fn write_ktx2(
    levels: &[LevelBytes],
    vk_format: u32,
    dfd: &[u8],
    level_alignment: u64,
) -> Result<Vec<u8>, CookError> {
    if level_alignment == 0 {
        return Err(CookError::Encode(
            "KTX2 level alignment must be greater than 0".to_owned(),
        ));
    }
    let base = levels
        .first()
        .ok_or_else(|| CookError::Encode("no mip levels to write".to_owned()))?;
    let level_count = levels.len();
    let dfd_offset = HEADER_LEN + level_count * LEVEL_INDEX_LEN;
    let data_start = dfd_offset + dfd.len();

    // File offsets per level (base-first order). Data is stored
    // smallest-first, each level aligned up to `level_alignment`
    // bytes with mipPadding.
    let mut offsets = vec![0_u64; level_count];
    let mut cursor = u64::try_from(data_start)
        .map_err(|_| CookError::Encode("data offset overflows u64".to_owned()))?;
    for (index, level) in levels.iter().enumerate().rev() {
        let padding = (level_alignment - cursor % level_alignment) % level_alignment;
        cursor += padding;
        offsets[index] = cursor;
        cursor += u64::try_from(level.data.len())
            .map_err(|_| CookError::Encode("level length overflows u64".to_owned()))?;
    }
    let total_len = usize::try_from(cursor)
        .map_err(|_| CookError::Encode("KTX2 file length overflows usize".to_owned()))?;
    let dfd_offset_u32 = u32::try_from(dfd_offset)
        .map_err(|_| CookError::Encode("DFD offset overflows u32".to_owned()))?;

    let mut out: Vec<u8> = Vec::with_capacity(total_len);
    // Header (80 bytes).
    let mut header = [0_u8; HEADER_LEN];
    header[0..12].copy_from_slice(&KTX2_IDENTIFIER);
    let put_u32 = |header: &mut [u8; HEADER_LEN], at: usize, value: u32| {
        header[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };
    put_u32(&mut header, 12, vk_format);
    put_u32(&mut header, 16, 1); // typeSize: one 8-bit component
    put_u32(&mut header, 20, base.width);
    put_u32(&mut header, 24, base.height);
    put_u32(&mut header, 28, 0); // pixelDepth: 2D
    put_u32(&mut header, 32, 0); // layerCount: non-array (spec 3.5)
    put_u32(&mut header, 36, 1); // faceCount
    put_u32(
        &mut header,
        40,
        u32::try_from(level_count).unwrap_or(u32::MAX),
    );
    put_u32(&mut header, 44, 0); // supercompressionScheme: none
    put_u32(&mut header, 48, dfd_offset_u32);
    put_u32(
        &mut header,
        52,
        u32::try_from(dfd.len()).unwrap_or(u32::MAX),
    );
    // kvd/sgd offsets and lengths stay 0 (absent sections).
    out.extend_from_slice(&header);

    // Level index (base first): byteOffset, byteLength,
    // uncompressedByteLength (equal to byteLength for scheme 0 — for
    // BC7 that is the encoded block byte length, not decoded RGBA).
    for (index, level) in levels.iter().enumerate() {
        let length = u64::try_from(level.data.len()).unwrap_or(u64::MAX);
        out.extend_from_slice(&offsets[index].to_le_bytes());
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(&length.to_le_bytes());
    }

    // DFD section.
    out.extend_from_slice(dfd);

    // Mip level array: smallest first, aligned, zero padding.
    for (index, level) in levels.iter().enumerate().rev() {
        let target = usize::try_from(offsets[index]).unwrap_or(usize::MAX);
        if out.len() > target {
            return Err(CookError::Encode(
                "level offset overlaps previously written data".to_owned(),
            ));
        }
        out.resize(target, 0);
        out.extend_from_slice(&level.data);
    }
    if out.len() != total_len {
        return Err(CookError::Encode(format!(
            "written length {} does not match planned length {total_len}",
            out.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_default_is_mips_on_and_4096() {
        let settings = CookSettings::default();
        assert!(settings.generate_mipmaps);
        assert_eq!(settings.max_dimension, 4096);
    }

    #[test]
    fn target_strings_are_stable() {
        assert_eq!(CookTarget::Desktop.as_str(), "desktop");
        assert_eq!(CookTarget::Mobile.as_str(), "mobile");
        assert_eq!(CookTarget::Desktop.to_string(), "desktop");
        assert_eq!(CookTarget::Mobile.to_string(), "mobile");
    }

    #[test]
    fn srgb_lut_roundtrips_all_256_values() {
        let lut = srgb_to_linear_lut();
        for byte in 0..=255_u8 {
            assert_eq!(
                encode_srgb_byte(lut[usize::from(byte)]),
                byte,
                "sRGB byte {byte} did not round-trip"
            );
        }
        // Piecewise anchors: black and white are exact.
        assert!((lut[0] - 0.0).abs() < 1e-7);
        assert!((lut[255] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn straight_byte_encode_clamps_and_rounds() {
        assert_eq!(encode_straight_byte(0.0), 0);
        assert_eq!(encode_straight_byte(1.0), 255);
        assert_eq!(encode_straight_byte(0.5), 128);
        assert_eq!(encode_straight_byte(-3.0), 0);
        assert_eq!(encode_straight_byte(9.0), 255);
    }

    #[test]
    fn capped_dimensions_cases() {
        assert_eq!(capped_dimensions(1024, 512, 4096), (1024, 512));
        assert_eq!(capped_dimensions(4, 4, 2), (2, 2));
        assert_eq!(capped_dimensions(10, 3, 5), (5, 2));
        assert_eq!(capped_dimensions(3, 10, 5), (2, 5));
        assert_eq!(capped_dimensions(7, 7, 7), (7, 7));
        // A very thin image keeps at least 1 texel on the short side.
        assert_eq!(capped_dimensions(100, 1, 10), (10, 1));
    }

    #[test]
    fn mip_chain_dimension_sequences() {
        assert_eq!(
            mip_chain_dimensions(4, 4, true),
            vec![(4, 4), (2, 2), (1, 1)]
        );
        assert_eq!(
            mip_chain_dimensions(5, 3, true),
            vec![(5, 3), (2, 1), (1, 1)]
        );
        assert_eq!(mip_chain_dimensions(1, 1, true), vec![(1, 1)]);
        assert_eq!(mip_chain_dimensions(8, 8, false), vec![(8, 8)]);
        assert_eq!(
            mip_chain_dimensions(1, 5, true),
            vec![(1, 5), (1, 2), (1, 1)]
        );
        assert_eq!(
            mip_chain_dimensions(1024, 1024, true).len(),
            11,
            "1024x1024 must produce an 11-level chain"
        );
    }

    #[test]
    fn dfd_layout_for_srgb_and_unorm() {
        let srgb_dfd = dfd_bytes(true);
        assert_eq!(srgb_dfd.len(), 92);
        // Total size field and block header.
        assert_eq!(u32::from_le_bytes(srgb_dfd[0..4].try_into().unwrap()), 92);
        assert_eq!(u16::from_le_bytes(srgb_dfd[8..10].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(srgb_dfd[10..12].try_into().unwrap()), 88);
        // Basic fields.
        assert_eq!(srgb_dfd[12], 1, "color model RGBSDA");
        assert_eq!(srgb_dfd[13], 1, "primaries BT709");
        assert_eq!(srgb_dfd[14], 2, "transfer SRGB");
        assert_eq!(srgb_dfd[15], 0, "straight alpha");
        assert_eq!(&srgb_dfd[16..20], &[0, 0, 0, 0]);
        assert_eq!(srgb_dfd[20], 4, "bytesPlane0");
        // Alpha sample carries the LINEAR qualifier (channel 15 | 1<<4).
        assert_eq!(srgb_dfd[28 + 3 * 16 + 3], 15 | (1 << 4));

        let unorm_dfd = dfd_bytes(false);
        assert_eq!(unorm_dfd[14], 1, "transfer LINEAR");
        assert_eq!(unorm_dfd[28 + 3 * 16 + 3], 15);
    }

    #[test]
    fn box_downscale_half_averages_2x2_blocks() {
        // 2x2 [[1,0],[0,0]] per channel (alpha all 1) -> 1x1 average.
        let src = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let out = box_downscale_half(&src, 2, 2, 1, 1).unwrap();
        assert_eq!(out.len(), 1);
        assert!((out[0][0] - 0.25).abs() < 1e-7);
        assert!((out[0][3] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn compression_and_effort_defaults_match_stage2_contract() {
        assert_eq!(Compression::default(), Compression::Uncompressed);
        assert_eq!(Bc7Effort::default(), Bc7Effort::Balanced);
        assert_eq!(Compression::Uncompressed.as_str(), "uncompressed");
        assert_eq!(Compression::Bc7.as_str(), "bc7");
        assert_eq!(Bc7Effort::Fast.as_str(), "fast");
        assert_eq!(Bc7Effort::Balanced.as_str(), "balanced");
        assert_eq!(Bc7Effort::Quality.as_str(), "quality");
        let settings = CookSettings::default();
        assert_eq!(settings.compression, Compression::Uncompressed);
        assert_eq!(settings.bc7_effort, Bc7Effort::Balanced);
    }

    #[test]
    fn dfd_bc7_layout_for_srgb_and_unorm() {
        // Expected bytes from the Stage-2 probe (docs/research/
        // texture-bc7-stage2-probe.md section 3): byte-identical to
        // the ktx2 0.5.0 generator; integration tests re-check this
        // against the crate generator itself.
        let expected_srgb: [u8; 44] = [
            44, 0, 0, 0, 0, 0, 0, 0, 2, 0, 40, 0, 134, 1, 2, 0, 3, 3, 0, 0, 16, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255,
        ];
        assert_eq!(dfd_bytes_bc7(true), expected_srgb);

        let unorm = dfd_bytes_bc7(false);
        assert_eq!(unorm[14], 1, "transfer LINEAR for BC7_UNORM_BLOCK");
        let mut expected_unorm = expected_srgb;
        expected_unorm[14] = 1;
        assert_eq!(unorm, expected_unorm);
    }

    #[test]
    fn pad_rgba_replicates_edges_to_multiple_of_four() {
        // 5x3 source, texel (x, y) = [x, y, 0, 255].
        let mut rgba = Vec::new();
        for y in 0..3_u8 {
            for x in 0..5_u8 {
                rgba.extend_from_slice(&[x, y, 0, 255]);
            }
        }
        let (padded, padded_w, padded_h) = pad_rgba_to_block_multiple(&rgba, 5, 3).unwrap();
        assert_eq!((padded_w, padded_h), (8, 4));
        assert_eq!(padded.len(), 8 * 4 * 4);
        let texel = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 8 + x) * 4;
            padded[i..i + 4].try_into().unwrap()
        };
        // Interior texels unchanged.
        assert_eq!(texel(0, 0), [0, 0, 0, 255]);
        assert_eq!(texel(4, 2), [4, 2, 0, 255]);
        // Right edge replicates column 4; bottom edge replicates row 2.
        assert_eq!(texel(5, 1), [4, 1, 0, 255]);
        assert_eq!(texel(7, 1), [4, 1, 0, 255]);
        assert_eq!(texel(2, 3), [2, 2, 0, 255]);
        assert_eq!(texel(7, 3), [4, 2, 0, 255]);
        // Already-multiple-of-4 dimensions pass through unchanged.
        let (same, same_w, same_h) = pad_rgba_to_block_multiple(&padded[..16 * 4], 4, 4).unwrap();
        assert_eq!((same_w, same_h), (4, 4));
        assert_eq!(&same[..], &padded[..16 * 4]);
    }

    #[test]
    fn astc_preset_defaults_and_strings_are_stable() {
        assert_eq!(AstcPreset::default(), AstcPreset::Medium);
        assert_eq!(Compression::Astc4x4.as_str(), "astc4x4");
        assert_eq!(AstcPreset::Fast.as_str(), "fast");
        assert_eq!(AstcPreset::Medium.as_str(), "medium");
        assert_eq!(AstcPreset::Thorough.as_str(), "thorough");
        assert_eq!(AstcPreset::Medium.to_string(), "medium");
        assert_eq!(CookSettings::default().astc_preset, AstcPreset::Medium);
    }

    #[test]
    fn dfd_astc_layout_for_srgb_and_unorm() {
        // Expected bytes from the Stage-3 probe (docs/research/
        // texture-astc-stage3-probe.md section 2.1): byte-identical
        // to the ktx2 0.5.0 generator (`dfd/generate.rs:572-573`);
        // integration tests re-check this against the crate generator
        // itself. Same shape as BC7 except color model 162 (ASTC).
        let expected_srgb: [u8; 44] = [
            44, 0, 0, 0, 0, 0, 0, 0, 2, 0, 40, 0, 162, 1, 2, 0, 3, 3, 0, 0, 16, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255,
        ];
        assert_eq!(dfd_bytes_astc(true), expected_srgb);

        let unorm = dfd_bytes_astc(false);
        assert_eq!(unorm[14], 1, "transfer LINEAR for ASTC_4x4_UNORM_BLOCK");
        let mut expected_unorm = expected_srgb;
        expected_unorm[14] = 1;
        assert_eq!(unorm, expected_unorm);
    }

    /// Decodes ASTC 4x4 blocks with the pinned encoder's own
    /// decompressor (test-only quality oracle; `ctt-astcenc` is a
    /// normal dependency of this crate, so it is visible here).
    /// `width`/`height` are the *padded* encode dimensions.
    fn decode_astc_4x4_for_test(blocks: &[u8], width: u32, height: u32, srgb: bool) -> Vec<u8> {
        let profile = if srgb {
            ctt_astcenc::Profile::LdrSrgb
        } else {
            ctt_astcenc::Profile::Ldr
        };
        let config = ctt_astcenc::config_init(
            profile,
            4,
            4,
            1,
            ctt_astcenc::Preset::Medium,
            ctt_astcenc::Flags::USE_DECODE_UNORM8,
        )
        .expect("ASTC test config must init");
        let mut decoder = ctt_astcenc::Context::new(&config).expect("ASTC test context must init");
        let mut out = vec![0_u8; (width * height * 4) as usize];
        let mut ptrs = [std::ptr::null_mut::<std::ffi::c_void>()];
        ptrs[0] = out.as_mut_ptr().cast::<std::ffi::c_void>();
        let mut image = ctt_astcenc::bindings::astcenc_image {
            dim_x: width,
            dim_y: height,
            dim_z: 1,
            data_type: ctt_astcenc::bindings::astcenc_type_ASTCENC_TYPE_U8,
            data: ptrs.as_mut_ptr(),
        };
        decoder
            .decompress(blocks, &mut image, ctt_astcenc::Swizzle::IDENTITY)
            .expect("ASTC test decompress must succeed");
        out
    }

    /// Root-mean-square per-byte error between two RGBA8 buffers.
    #[allow(clippy::cast_precision_loss)]
    fn rmse(source: &[u8], decoded: &[u8]) -> f64 {
        assert_eq!(source.len(), decoded.len());
        let sum: f64 = source
            .iter()
            .zip(decoded)
            .map(|(&s, &d)| {
                let diff = f64::from(s) - f64::from(d);
                diff * diff
            })
            .sum();
        (sum / source.len() as f64).sqrt()
    }

    #[test]
    fn astc_gradient_16x16_decodes_with_rmse_within_tolerance() {
        // Same synthetic gradient as the BC7 integration fixture
        // (`R=x*17, G=y*17, B=(x+y)*8 mod 256, A=255`). The Stage-3
        // probe measured Medium at PSNR 40.00 dB (MSE 6.50, i.e.
        // RMSE ~2.55) on the 64x64 Fox fixture; for this gradient we
        // assert the documented tolerance RMSE <= 12 per byte, not
        // exact decoded bytes: ASTC is lossy.
        let mut source = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16_u32 {
            for x in 0..16_u32 {
                source.extend_from_slice(&[
                    u8::try_from(x * 17).expect("gradient channel must fit in u8"),
                    u8::try_from(y * 17).expect("gradient channel must fit in u8"),
                    u8::try_from((x + y) * 8 % 256).expect("gradient channel must fit in u8"),
                    255,
                ]);
            }
        }
        let level = LevelBytes {
            width: 16,
            height: 16,
            data: source.clone(),
        };
        let encoded = encode_level_astc(&level, AstcPreset::Medium, true).unwrap();
        assert_eq!(encoded.data.len(), 256, "16x16 ASTC level is 16 blocks");
        let decoded = decode_astc_4x4_for_test(&encoded.data, 16, 16, true);
        let error = rmse(&source, &decoded);
        println!("ASTC 4x4 Medium 16x16 gradient RMSE={error:.3} (tolerance 12.0)");
        assert!(
            error <= 12.0,
            "ASTC Medium RMSE {error} exceeds documented tolerance 12.0"
        );
    }

    #[test]
    fn astc_solid_4x4_decodes_close_to_source() {
        let color = [37_u8, 200, 99, 255];
        let mut source = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            source.extend_from_slice(&color);
        }
        let level = LevelBytes {
            width: 4,
            height: 4,
            data: source.clone(),
        };
        let encoded = encode_level_astc(&level, AstcPreset::Medium, true).unwrap();
        assert_eq!(encoded.data.len(), 16, "one ASTC block");
        let decoded = decode_astc_4x4_for_test(&encoded.data, 4, 4, true);
        // Center texel (2, 2) must be within +/-3 per channel of the
        // source (a solid block has a near-exact ASTC representation;
        // the encoder's own decompressor is the oracle here).
        let center = (2 * 4 + 2) * 4;
        for channel in 0..4 {
            let diff = i32::from(decoded[center + channel]) - i32::from(color[channel]);
            assert!(
                diff.abs() <= 3,
                "decoded center channel {channel} {} differs from source {} by {diff}",
                decoded[center + channel],
                color[channel]
            );
        }
    }
}
