//! Integration tests for the Stage-1 texture cook (ADR-0006).
//!
//! Synthetic PNGs are encoded in-test with the `image` crate and wrapped
//! in canonical `TextureData`. Every cooked blob is read back with the
//! `ktx2` 0.5.0 `Reader` (dev-dependency, validator only): a blob the
//! Reader rejects fails the test, so invalid output cannot pass here.

use std::io::Cursor;

use dabi_asset_types::{ColorSpace, TextureData, TextureSource};
use dabi_cook::{
    AstcPreset, Bc7Effort, Compression, CookError, CookSettings, CookTarget, cook_key,
    cook_texture, decode_rgba8,
};

/// Encodes `pixel(x, y)` as an RGBA8 PNG and wraps it as an embedded
/// texture with the given color space.
fn png_texture<F>(width: u32, height: u32, color_space: ColorSpace, pixel: F) -> TextureData
where
    F: Fn(u32, u32) -> [u8; 4],
{
    let buffer = image::ImageBuffer::from_fn(width, height, |x, y| image::Rgba(pixel(x, y)));
    let mut bytes = Vec::new();
    image::DynamicImage::ImageRgba8(buffer)
        .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("synthetic PNG must encode");
    TextureData {
        name: "test_texture".to_owned(),
        source: TextureSource::Embedded {
            bytes,
            mime: Some("image/png".to_owned()),
        },
        width: Some(width),
        height: Some(height),
        color_space,
    }
}

/// A solid-color embedded texture.
fn solid_texture(width: u32, height: u32, color: [u8; 4], color_space: ColorSpace) -> TextureData {
    png_texture(width, height, color_space, |_, _| color)
}

/// A red/black checkerboard.
fn checker_texture(color_space: ColorSpace) -> TextureData {
    png_texture(4, 4, color_space, |x, y| {
        if (x + y) % 2 == 0 {
            [255, 0, 0, 255]
        } else {
            [0, 0, 0, 255]
        }
    })
}

/// Reads a cooked blob back with the `ktx2` Reader (validates header,
/// DFD and level index eagerly) and returns the reader plus owned level
/// payloads in base-first order.
fn read_back(cooked: &dabi_cook::CookedTexture) -> (ktx2::Reader<Vec<u8>>, Vec<Vec<u8>>) {
    let reader = ktx2::Reader::new(cooked.ktx2_bytes.clone())
        .expect("ktx2::Reader must accept the cooked blob");
    let levels = reader.levels().map(|level| level.data.to_vec()).collect();
    (reader, levels)
}

/// Parses a `u32` little-endian header field manually (independent of
/// the Reader, so the assertions below check our writer directly).
fn header_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// A gradient channel value in `0..=255` for the small test sizes
/// used here (x, y <= 15 in the 16x16 fixtures).
fn gradient_byte(value: u32) -> u8 {
    u8::try_from(value).expect("test gradient channel must fit in u8")
}

/// The probe's synthetic gradient: `R=x*17, G=y*17, B=(x+y)*8 mod 256,
/// A=255` (16x16 in the probe; generalized here).
fn gradient_texture(width: u32, height: u32, color_space: ColorSpace) -> TextureData {
    png_texture(width, height, color_space, |x, y| {
        [
            gradient_byte(x * 17),
            gradient_byte(y * 17),
            gradient_byte((x + y) * 8 % 256),
            255,
        ]
    })
}

/// Settings requesting BC7 at the given effort (other fields default).
fn bc7_settings(effort: Bc7Effort) -> CookSettings {
    CookSettings {
        compression: Compression::Bc7,
        bc7_effort: effort,
        ..CookSettings::default()
    }
}

/// Settings requesting ASTC 4x4 at the given preset (other fields
/// default).
fn astc_settings(preset: AstcPreset) -> CookSettings {
    CookSettings {
        compression: Compression::Astc4x4,
        astc_preset: preset,
        ..CookSettings::default()
    }
}

/// Decodes one BC7 level (blocks in row order, `ceil(w/4) x ceil(h/4)`
/// blocks) with the independent `bcdec_rs` dev-dependency and crops
/// the padded block area back to the actual `width`x`height` texels.
/// The decoded buffer is sized for the padded dimensions because
/// `bcdec_rs::bc7` writes four full rows per block.
fn decode_bc7_level(blocks: &[u8], width: u32, height: u32) -> Vec<u8> {
    let padded_w = width.div_ceil(4) * 4;
    let padded_h = height.div_ceil(4) * 4;
    let pitch = (padded_w * 4) as usize;
    let mut padded = vec![0_u8; pitch * padded_h as usize];
    let blocks_x = (padded_w / 4) as usize;
    let blocks_y = (padded_h / 4) as usize;
    assert_eq!(blocks.len(), blocks_x * blocks_y * 16, "BC7 block bytes");
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block_index = (by * blocks_x + bx) * 16;
            let block = &blocks[block_index..block_index + 16];
            let offset = by * 4 * pitch + bx * 16;
            bcdec_rs::bc7(block, &mut padded[offset..], pitch);
        }
    }
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        let row = y as usize * pitch;
        out.extend_from_slice(&padded[row..row + (width * 4) as usize]);
    }
    out
}

/// Mean absolute per-byte decode error between two RGBA8 buffers.
/// Counts are tiny test-fixture sizes, exact in `f64`.
#[allow(clippy::cast_precision_loss)]
fn mean_abs_error(source: &[u8], decoded: &[u8]) -> f64 {
    assert_eq!(source.len(), decoded.len());
    let total: u64 = source
        .iter()
        .zip(decoded)
        .map(|(&s, &d)| u64::from(s.abs_diff(d)))
        .sum();
    total as f64 / source.len() as f64
}

/// Byte-compares the blob's DFD section against the `ktx2` crate's
/// own DFD generator for `format` (the load-bearing cross-check from
/// the Stage-2 probe section 3: the Reader alone does not validate
/// DFD-vs-vkFormat).
fn assert_dfd_matches_ktx2_generator(cooked: &dabi_cook::CookedTexture, format: ktx2::Format) {
    let reader =
        ktx2::Reader::new(cooked.ktx2_bytes.clone()).expect("ktx2::Reader must accept the blob");
    let index = reader.header().index;
    let file_dfd = &cooked.ktx2_bytes
        [index.dfd_byte_offset as usize..(index.dfd_byte_offset + index.dfd_byte_length) as usize];
    let (basic, type_size) =
        ktx2::dfd::Basic::from_format(format).expect("ktx2 generator must support the format");
    assert_eq!(type_size, 1);
    // Block::to_vec is header(8)+basic-data(32)=40B for BC7; the file
    // DFD prepends the 4-byte total-size field.
    let generated_block = ktx2::dfd::Block::Basic(basic).to_vec();
    let mut expected = Vec::with_capacity(4 + generated_block.len());
    let total_size =
        u32::try_from(4 + generated_block.len()).expect("generated DFD size must fit u32");
    expected.extend_from_slice(&total_size.to_le_bytes());
    expected.extend_from_slice(&generated_block);
    assert_eq!(
        file_dfd,
        expected.as_slice(),
        "hand-written DFD must be byte-identical to the ktx2 crate generator"
    );
}

#[test]
fn srgb_solid_4x4_cooks_to_valid_ktx2_with_full_mip_chain() {
    let color = [37_u8, 200, 99, 77];
    let tex = solid_texture(4, 4, color, ColorSpace::SRgb);
    let cooked = cook_texture(&tex, &CookSettings::default(), CookTarget::Desktop)
        .expect("solid sRGB texture must cook");

    // API-level result.
    assert_eq!(cooked.width, 4);
    assert_eq!(cooked.height, 4);
    assert_eq!(cooked.mip_level_count, 3);
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_R8G8B8A8_SRGB");

    // Raw container fields, parsed independently of the Reader.
    assert_eq!(
        &cooked.ktx2_bytes[0..12],
        &[
            0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
        ],
        "KTX2 identifier"
    );
    // VK_FORMAT_R8G8B8A8_SRGB = 43 (ktx2 crate enums.rs / ADR-0006).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 43);
    // typeSize = 1 (one 8-bit component; KTX2 spec 3.3).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 16), 1);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 20), 4);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 24), 4);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 28), 0);
    // layerCount 0 = non-array (KTX2 spec 3.5).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 32), 0);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 36), 1);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 40), 3);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 44), 0, "no supercompression");
    assert_eq!(header_u32(&cooked.ktx2_bytes, 56), 0, "empty KVD offset");
    assert_eq!(header_u32(&cooked.ktx2_bytes, 60), 0, "empty KVD length");
    assert_eq!(
        u64::from_le_bytes(cooked.ktx2_bytes[64..72].try_into().unwrap()),
        0,
        "empty SGD offset"
    );

    // Reader validation: header agrees, DFD describes sRGB RGBA8, and
    // every level parses with the expected payload size. A uniform
    // color must survive every mip exactly (linear round-trip of a
    // constant field, alpha straight).
    let (reader, levels) = read_back(&cooked);
    let header = reader.header();
    assert_eq!(header.format, Some(ktx2::Format::R8G8B8A8_SRGB));
    assert_eq!(header.type_size, 1);
    assert_eq!(header.pixel_width, 4);
    assert_eq!(header.pixel_height, 4);
    assert_eq!(header.pixel_depth, 0);
    assert_eq!(header.layer_count, 0);
    assert_eq!(header.face_count, 1);
    assert_eq!(header.level_count, 3);
    assert_eq!(header.supercompression_scheme, None);

    let basic = reader
        .basic_dfd()
        .expect("blob must carry a basic DFD block");
    assert_eq!(basic.color_model, Some(ktx2::ColorModel::RGBSDA));
    assert_eq!(basic.color_primaries, Some(ktx2::ColorPrimaries::BT709));
    assert_eq!(basic.transfer_function, Some(ktx2::TransferFunction::SRGB));
    assert_eq!(basic.bytes_planes[0], 4);
    assert_eq!(basic.sample_information.len(), 4);
    let alpha = &basic.sample_information[3];
    assert_eq!(alpha.channel_type, 15);
    assert_eq!(
        alpha.channel_type_qualifiers,
        ktx2::dfd::ChannelTypeQualifiers::LINEAR,
        "sRGB alpha sample must be marked LINEAR"
    );

    assert_eq!(levels.len(), 3);
    assert_eq!(levels[0].len(), 64, "4x4 RGBA8 level 0");
    assert_eq!(levels[1].len(), 16, "2x2 RGBA8 level 1");
    assert_eq!(levels[2].len(), 4, "1x1 RGBA8 level 2");
    for level in &levels {
        for px in level.as_chunks::<4>().0 {
            assert_eq!(
                px.as_slice(),
                color.as_slice(),
                "solid color must survive every mip"
            );
        }
    }
}

#[test]
fn srgb_checkerboard_mips_are_linear_not_naive_averages() {
    // Red (255,0,0) / black (0,0,0) checkerboard, sRGB. Each 2x2 block
    // holds two red and two black texels. In linear space red is 1.0
    // and black is 0.0, so the average is 0.5 linear, which re-encodes
    // to sRGB 188 (1.055 * 0.5^(1/2.4) - 0.055, times 255, rounded).
    // A naive sRGB-byte average would give 128 instead; asserting ~188
    // proves the EOTF -> scale -> EOTF^-1 path.
    let tex = checker_texture(ColorSpace::SRgb);
    let cooked = cook_texture(&tex, &CookSettings::default(), CookTarget::Desktop)
        .expect("checkerboard must cook");
    let (_reader, levels) = read_back(&cooked);
    assert_eq!(levels.len(), 3);

    // Level 0 is the source pattern verbatim.
    assert_eq!(&levels[0][0..4], &[255, 0, 0, 255]);
    assert_eq!(&levels[0][4..8], &[0, 0, 0, 255]);

    for px in levels[1].as_chunks::<4>().0 {
        let red = i32::from(px[0]);
        assert!(
            (red - 188).abs() <= 1,
            "mip1 red channel {red} must be the linear average (~188), not the naive 128"
        );
        assert_eq!(&px[1..4], &[0, 0, 255]);
    }
    assert_eq!(&levels[2][0..4], &[188, 0, 0, 255]);
}

#[test]
fn no_mipmaps_setting_writes_a_single_level() {
    let tex = solid_texture(4, 4, [10, 20, 30, 255], ColorSpace::SRgb);
    let settings = CookSettings {
        generate_mipmaps: false,
        ..CookSettings::default()
    };
    let cooked =
        cook_texture(&tex, &settings, CookTarget::Desktop).expect("no-mipmap cook must succeed");
    assert_eq!(cooked.mip_level_count, 1);
    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().level_count, 1);
    assert_eq!(levels.len(), 1);
    assert_eq!(levels[0].len(), 64);
}

#[test]
fn external_texture_is_rejected_by_cook_but_keyed_deterministically() {
    let tex = TextureData {
        name: "external".to_owned(),
        source: TextureSource::External {
            relative_path: "textures/foo.png".to_owned(),
        },
        width: None,
        height: None,
        color_space: ColorSpace::SRgb,
    };
    let err = cook_texture(&tex, &CookSettings::default(), CookTarget::Desktop)
        .expect_err("external textures must not cook in Stage 1");
    assert!(matches!(err, CookError::ExternalTexture), "{err:?}");

    // The key is still deterministic (hashed over the relative path).
    let key = cook_key(&tex, &CookSettings::default(), CookTarget::Desktop);
    assert_eq!(
        key,
        cook_key(&tex, &CookSettings::default(), CookTarget::Desktop)
    );
    assert_eq!(key.as_str().len(), 64);
}

#[test]
fn corrupt_and_empty_bytes_are_decode_errors() {
    let corrupt = TextureData {
        name: "broken".to_owned(),
        source: TextureSource::Embedded {
            bytes: b"this is not a png".to_vec(),
            mime: Some("image/png".to_owned()),
        },
        width: None,
        height: None,
        color_space: ColorSpace::SRgb,
    };
    let err = cook_texture(&corrupt, &CookSettings::default(), CookTarget::Desktop)
        .expect_err("corrupt bytes must not cook");
    assert!(matches!(err, CookError::Decode(_)), "{err:?}");
    assert!(
        err.to_string().contains("broken"),
        "decode error must name the texture: {err}"
    );

    let empty = TextureData {
        source: TextureSource::Embedded {
            bytes: Vec::new(),
            mime: None,
        },
        ..corrupt.clone()
    };
    let err = cook_texture(&empty, &CookSettings::default(), CookTarget::Desktop)
        .expect_err("empty bytes must not cook");
    assert!(matches!(err, CookError::Decode(_)), "{err:?}");
}

#[test]
fn decode_rgba8_decodes_tiny_png_and_rejects_garbage() {
    // 2x2 PNG with four distinct pixels, encoded by the same helper the
    // cook tests use; decode_rgba8 must return the exact stored-space
    // RGBA8 bytes in row-major order.
    let tex = png_texture(2, 2, ColorSpace::SRgb, |x, y| {
        [
            u8::try_from(x * 100).expect("test x fits u8"),
            u8::try_from(y * 100).expect("test y fits u8"),
            7,
            255,
        ]
    });
    let TextureSource::Embedded { bytes, .. } = &tex.source else {
        panic!("png_texture embeds its bytes");
    };
    let (width, height, rgba) = decode_rgba8(bytes).expect("tiny PNG must decode");
    assert_eq!((width, height), (2, 2));
    assert_eq!(
        rgba,
        vec![
            0, 0, 7, 255, //
            100, 0, 7, 255, //
            0, 100, 7, 255, //
            100, 100, 7, 255,
        ]
    );

    // Empty and corrupt inputs are Decode errors (never a panic).
    assert!(matches!(decode_rgba8(&[]), Err(CookError::Decode(_))));
    assert!(matches!(
        decode_rgba8(b"this is not a png"),
        Err(CookError::Decode(_))
    ));
}

#[test]
fn zero_max_dimension_is_an_invalid_dimensions_error() {
    let tex = solid_texture(4, 4, [1, 2, 3, 255], ColorSpace::SRgb);
    let settings = CookSettings {
        max_dimension: 0,
        ..CookSettings::default()
    };
    let err = cook_texture(&tex, &settings, CookTarget::Desktop)
        .expect_err("zero max_dimension must not cook");
    assert!(matches!(err, CookError::InvalidDimensions(_)), "{err:?}");
}

#[test]
fn max_dimension_caps_the_base_level_before_mips() {
    let color = [200_u8, 30, 60, 255];
    let tex = solid_texture(4, 4, color, ColorSpace::SRgb);
    let settings = CookSettings {
        max_dimension: 2,
        ..CookSettings::default()
    };
    let cooked =
        cook_texture(&tex, &settings, CookTarget::Desktop).expect("capped cook must succeed");
    assert_eq!(cooked.width, 2);
    assert_eq!(cooked.height, 2);
    assert_eq!(cooked.mip_level_count, 2, "2x2 -> 1x1 after the cap");
    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().pixel_width, 2);
    assert_eq!(reader.header().pixel_height, 2);
    assert_eq!(levels[0].len(), 16);
    assert_eq!(levels[1].len(), 4);
    for level in &levels {
        for px in level.as_chunks::<4>().0 {
            assert_eq!(px.as_slice(), color.as_slice());
        }
    }
}

#[test]
fn linear_texture_uses_unorm_and_encoded_space_filtering() {
    // Same checkerboard labeled Linear: stored as R8G8B8A8_UNORM and
    // filtered in encoded space, so the mip red channel is the naive
    // byte average (255 + 0) / 2 = 128 (127.5 rounds to 128).
    let tex = checker_texture(ColorSpace::Linear);
    let cooked = cook_texture(&tex, &CookSettings::default(), CookTarget::Desktop)
        .expect("linear checkerboard must cook");
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_R8G8B8A8_UNORM");
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 37);
    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().format, Some(ktx2::Format::R8G8B8A8_UNORM));
    assert_eq!(
        reader.transfer_function(),
        Some(ktx2::TransferFunction::Linear)
    );
    for px in levels[1].as_chunks::<4>().0 {
        assert_eq!(px, &[128, 0, 0, 255]);
    }
}

#[test]
fn odd_size_uses_floor_mip_dimensions() {
    // Documented rule: next = max(1, dim/2) floor, so 5x3 -> 2x1 -> 1x1.
    let tex = solid_texture(5, 3, [90, 80, 70, 255], ColorSpace::SRgb);
    let cooked = cook_texture(&tex, &CookSettings::default(), CookTarget::Desktop)
        .expect("odd-size texture must cook");
    assert_eq!(cooked.width, 5);
    assert_eq!(cooked.height, 3);
    assert_eq!(cooked.mip_level_count, 3);
    let (_reader, levels) = read_back(&cooked);
    assert_eq!(levels[0].len(), 5 * 3 * 4);
    assert_eq!(levels[1].len(), 8, "2x1 RGBA8");
    assert_eq!(levels[2].len(), 4);
}

#[test]
fn cook_key_is_deterministic_and_sensitive_to_inputs() {
    let tex = solid_texture(4, 4, [1, 2, 3, 255], ColorSpace::SRgb);
    let settings = CookSettings::default();
    let base = cook_key(&tex, &settings, CookTarget::Desktop);

    // Determinism.
    assert_eq!(base, cook_key(&tex, &settings, CookTarget::Desktop));
    assert_eq!(base.as_str().len(), 64);

    // Target changes the key (Stage-1 blobs are identical bytes, but
    // the key must already distinguish targets for later stages).
    assert_ne!(base, cook_key(&tex, &settings, CookTarget::Mobile));

    // Settings changes alter the key.
    let no_mips = CookSettings {
        generate_mipmaps: false,
        ..settings
    };
    assert_ne!(base, cook_key(&tex, &no_mips, CookTarget::Desktop));
    let capped = CookSettings {
        max_dimension: 2,
        ..settings
    };
    assert_ne!(base, cook_key(&tex, &capped, CookTarget::Desktop));

    // Pixel changes alter the key.
    let other_pixels = solid_texture(4, 4, [9, 2, 3, 255], ColorSpace::SRgb);
    assert_ne!(
        base,
        cook_key(&other_pixels, &settings, CookTarget::Desktop)
    );

    // A color-space relabel must invalidate the blob (ADR-0006 key
    // folding): same bytes, different label, different key.
    let mut relabeled = tex.clone();
    relabeled.color_space = ColorSpace::Linear;
    assert_ne!(base, cook_key(&relabeled, &settings, CookTarget::Desktop));
}

#[test]
fn bc7_gradient_16x16_srgb_desktop_round_trips_through_reader_and_bcdec() {
    // Mirrors the Stage-2 probe fixture (Balanced probe: RMSE 4.30,
    // PSNR 35.47 dB). We assert a documented tolerance — mean absolute
    // error <= 8 per byte — not exact bytes: BC7 is lossy.
    let tex = gradient_texture(16, 16, ColorSpace::SRgb);
    let settings = bc7_settings(Bc7Effort::Balanced);
    let cooked =
        cook_texture(&tex, &settings, CookTarget::Desktop).expect("BC7 gradient must cook");

    assert_eq!(cooked.vk_format_name, "VK_FORMAT_BC7_SRGB_BLOCK");
    assert_eq!(cooked.width, 16);
    assert_eq!(cooked.height, 16);
    // VK_FORMAT_BC7_SRGB_BLOCK = 146 (ktx2 enums.rs:213).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 146);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 16), 1, "typeSize");

    let (reader, levels) = read_back(&cooked);
    let header = reader.header();
    assert_eq!(header.format, Some(ktx2::Format::BC7_SRGB_BLOCK));
    assert_eq!(header.pixel_width, 16);
    assert_eq!(header.pixel_height, 16);

    // DFD: BC7 color model, BT709, SRGB transfer, 4x4x1x1 blocks of
    // 16 bytes, one 128-bit BC_COLOR sample, lower 0 / upper u32::MAX.
    let basic = reader.basic_dfd().expect("BC7 blob must carry a DFD");
    assert_eq!(basic.color_model, Some(ktx2::ColorModel::BC7));
    assert_eq!(basic.color_primaries, Some(ktx2::ColorPrimaries::BT709));
    assert_eq!(basic.transfer_function, Some(ktx2::TransferFunction::SRGB));
    let block_dims: Vec<u8> = basic
        .texel_block_dimensions
        .iter()
        .map(|d| d.get())
        .collect();
    assert_eq!(block_dims, vec![4, 4, 1, 1]);
    assert_eq!(basic.bytes_planes[0], 16);
    assert_eq!(basic.sample_information.len(), 1);
    let sample = &basic.sample_information[0];
    assert_eq!(sample.bit_offset, 0);
    assert_eq!(sample.bit_length.get(), 128);
    assert_eq!(sample.channel_type, 0, "BC_COLOR");
    assert_eq!(sample.sample_positions, [0, 0, 0, 0]);
    assert_eq!(sample.lower, 0);
    assert_eq!(sample.upper, u32::MAX);
    assert_dfd_matches_ktx2_generator(&cooked, ktx2::Format::BC7_SRGB_BLOCK);

    // Level 0: 16 blocks * 16 B = 256 B, no supercompression.
    assert_eq!(levels[0].len(), 256);

    // Independent decode vs. the source gradient bytes (level 0 of
    // an uncapped sRGB cook is the source bytes verbatim — the
    // Stage-1 tests pin that round-trip).
    let mut source = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            source.extend_from_slice(&[
                gradient_byte(x * 17),
                gradient_byte(y * 17),
                gradient_byte((x + y) * 8 % 256),
                255,
            ]);
        }
    }
    let decoded = decode_bc7_level(&levels[0], 16, 16);
    let mae = mean_abs_error(&source, &decoded);
    assert!(
        mae <= 8.0,
        "BC7 Balanced mean abs decode error {mae} exceeds documented tolerance 8.0 (probe RMSE was 4.30)"
    );
}

#[test]
fn bc7_solid_color_4x4_decodes_close_to_source() {
    let color = [37_u8, 200, 99, 255];
    let tex = solid_texture(4, 4, color, ColorSpace::SRgb);
    let cooked = cook_texture(
        &tex,
        &bc7_settings(Bc7Effort::Balanced),
        CookTarget::Desktop,
    )
    .expect("BC7 solid must cook");
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_BC7_SRGB_BLOCK");
    let (_reader, levels) = read_back(&cooked);
    assert_eq!(levels[0].len(), 16, "one BC7 block");

    let decoded = decode_bc7_level(&levels[0], 4, 4);
    // Center texel (2, 2) must be within +/-2 per channel of the
    // source (a solid block has a near-exact BC7 representation).
    let center = (2 * 4 + 2) * 4;
    for channel in 0..4 {
        let diff = i32::from(decoded[center + channel]) - i32::from(color[channel]);
        assert!(
            diff.abs() <= 2,
            "decoded center channel {channel} {} differs from source {} by {diff}",
            decoded[center + channel],
            color[channel]
        );
    }
}

#[test]
fn bc7_npot_5x3_uses_actual_dims_and_padded_byte_length() {
    let tex = solid_texture(5, 3, [90, 80, 70, 255], ColorSpace::SRgb);
    let cooked = cook_texture(
        &tex,
        &bc7_settings(Bc7Effort::Balanced),
        CookTarget::Desktop,
    )
    .expect("BC7 NPOT must cook");
    assert_eq!(cooked.width, 5);
    assert_eq!(cooked.height, 3);
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_BC7_SRGB_BLOCK");

    let (reader, levels) = read_back(&cooked);
    // Header reports actual dims, not the padded 8x4 encode dims.
    assert_eq!(reader.header().pixel_width, 5);
    assert_eq!(reader.header().pixel_height, 3);
    // 5x3 -> padded 8x4 -> 2 blocks * 16 B = 32 B; chain 5x3, 2x1, 1x1
    // gives three single/double-block levels.
    assert_eq!(cooked.mip_level_count, 3);
    assert_eq!(levels[0].len(), 32);
    assert_eq!(levels[1].len(), 16, "2x1 padded to one block");
    assert_eq!(levels[2].len(), 16, "1x1 padded to one block");

    // The solid color still decodes approximately at the actual size.
    let decoded = decode_bc7_level(&levels[0], 5, 3);
    for channel in 0..4 {
        let diff = i32::from(decoded[channel]) - i32::from([90_u8, 80, 70, 255][channel]);
        assert!(
            diff.abs() <= 2,
            "NPOT corner channel {channel} off by {diff}"
        );
    }
}

#[test]
fn bc7_on_mobile_falls_back_to_uncompressed_rgba8() {
    // Stage-2 scope: no ASTC/ETC2 mobile encoder yet, so Bc7+Mobile
    // stores uncompressed RGBA8 and reports the actual format.
    let color = [12_u8, 34, 56, 255];
    let tex = solid_texture(4, 4, color, ColorSpace::SRgb);
    let cooked = cook_texture(&tex, &bc7_settings(Bc7Effort::Balanced), CookTarget::Mobile)
        .expect("Mobile BC7-requested cook must fall back, not fail");
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_R8G8B8A8_SRGB");
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 43);
    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().format, Some(ktx2::Format::R8G8B8A8_SRGB));
    assert_eq!(levels[0].len(), 64, "4x4 RGBA8 fallback level");
    for px in levels[0].as_chunks::<4>().0 {
        assert_eq!(px.as_slice(), color.as_slice(), "fallback is lossless");
    }
}

#[test]
fn bc7_linear_desktop_uses_unorm_block_format() {
    let tex = solid_texture(4, 4, [10, 20, 30, 255], ColorSpace::Linear);
    let cooked = cook_texture(
        &tex,
        &bc7_settings(Bc7Effort::Balanced),
        CookTarget::Desktop,
    )
    .expect("Linear BC7 must cook");
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_BC7_UNORM_BLOCK");
    // VK_FORMAT_BC7_UNORM_BLOCK = 145 (ktx2 enums.rs:212).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 145);

    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().format, Some(ktx2::Format::BC7_UNORM_BLOCK));
    assert_eq!(
        reader.transfer_function(),
        Some(ktx2::TransferFunction::Linear)
    );
    let basic = reader.basic_dfd().expect("BC7 blob must carry a DFD");
    assert_eq!(basic.color_model, Some(ktx2::ColorModel::BC7));
    assert_eq!(basic.bytes_planes[0], 16);
    // UNORM DFD = SRGB DFD with transfer LINEAR (generate.rs:556
    // Counterpart row) — byte-compared against the ktx2 generator.
    assert_dfd_matches_ktx2_generator(&cooked, ktx2::Format::BC7_UNORM_BLOCK);
    assert_eq!(levels[0].len(), 16);
}

#[test]
fn bc7_mips_16x16_store_padded_block_sizes_per_level() {
    // Stage-1 mip chain halving to 1x1 gives 16, 8, 4, 2, 1 (five
    // levels); BC7 byte lengths are padded-block counts: 16x16 ->
    // 256 B, 8x8 -> 64 B, 4x4 -> 16 B, and 2x2 / 1x1 each pad up to
    // a single 16 B block.
    let tex = gradient_texture(16, 16, ColorSpace::SRgb);
    let cooked = cook_texture(
        &tex,
        &bc7_settings(Bc7Effort::Balanced),
        CookTarget::Desktop,
    )
    .expect("BC7 mip chain must cook");
    assert_eq!(cooked.mip_level_count, 5);
    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().level_count, 5);
    let lengths: Vec<usize> = levels.iter().map(Vec::len).collect();
    assert_eq!(lengths, vec![256, 64, 16, 16, 16]);
}

#[test]
fn cook_key_distinguishes_compression_and_effort() {
    let tex = solid_texture(4, 4, [1, 2, 3, 255], ColorSpace::SRgb);
    let uncompressed = cook_key(&tex, &CookSettings::default(), CookTarget::Desktop);
    let bc7_fast = cook_key(&tex, &bc7_settings(Bc7Effort::Fast), CookTarget::Desktop);
    let bc7_balanced = cook_key(
        &tex,
        &bc7_settings(Bc7Effort::Balanced),
        CookTarget::Desktop,
    );
    let bc7_quality = cook_key(&tex, &bc7_settings(Bc7Effort::Quality), CookTarget::Desktop);

    assert_ne!(
        uncompressed, bc7_balanced,
        "compression must change the key"
    );
    assert_ne!(bc7_fast, bc7_balanced, "effort must change the key");
    assert_ne!(bc7_balanced, bc7_quality, "effort must change the key");
    assert_ne!(bc7_fast, bc7_quality);
    // Target still distinguishes BC7 Desktop from BC7 Mobile (whose
    // stored blob is the RGBA8 fallback) — via the settings string
    // and the CookKey target field.
    assert_ne!(
        bc7_balanced,
        cook_key(&tex, &bc7_settings(Bc7Effort::Balanced), CookTarget::Mobile)
    );
}

#[test]
fn astc_gradient_16x16_srgb_desktop_round_trips_through_reader() {
    // Stage-3 probe fixture class (ctt 4x4 Medium: PSNR 40.00 dB on
    // the 64x64 Fox, probe section 3). Decode quality is asserted in
    // the `dabi_cook` unit tests via the encoder's own decompressor
    // (integration tests have no ASTC decoder); here we pin the
    // container: format, DFD (byte-compared to the ktx2 generator),
    // and level-0 byte length.
    let tex = gradient_texture(16, 16, ColorSpace::SRgb);
    let cooked = cook_texture(
        &tex,
        &astc_settings(AstcPreset::Medium),
        CookTarget::Desktop,
    )
    .expect("ASTC gradient must cook");

    assert_eq!(cooked.vk_format_name, "VK_FORMAT_ASTC_4x4_SRGB_BLOCK");
    assert_eq!(cooked.width, 16);
    assert_eq!(cooked.height, 16);
    // VK_FORMAT_ASTC_4x4_SRGB_BLOCK = 158 (ktx2 enums.rs:225).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 158);
    assert_eq!(header_u32(&cooked.ktx2_bytes, 16), 1, "typeSize");

    let (reader, levels) = read_back(&cooked);
    let header = reader.header();
    assert_eq!(header.format, Some(ktx2::Format::ASTC_4x4_SRGB_BLOCK));
    assert_eq!(header.pixel_width, 16);
    assert_eq!(header.pixel_height, 16);

    // DFD: ASTC color model, BT709, SRGB transfer, 4x4x1x1 blocks of
    // 16 bytes, one 128-bit ASTC_DATA sample, lower 0 / upper u32::MAX.
    let basic = reader.basic_dfd().expect("ASTC blob must carry a DFD");
    assert_eq!(basic.color_model, Some(ktx2::ColorModel::ASTC));
    assert_eq!(basic.color_primaries, Some(ktx2::ColorPrimaries::BT709));
    assert_eq!(basic.transfer_function, Some(ktx2::TransferFunction::SRGB));
    let block_dims: Vec<u8> = basic
        .texel_block_dimensions
        .iter()
        .map(|d| d.get())
        .collect();
    assert_eq!(block_dims, vec![4, 4, 1, 1]);
    assert_eq!(basic.bytes_planes[0], 16);
    assert_eq!(basic.sample_information.len(), 1);
    let sample = &basic.sample_information[0];
    assert_eq!(sample.bit_offset, 0);
    assert_eq!(sample.bit_length.get(), 128);
    assert_eq!(sample.channel_type, 0, "ASTC_DATA");
    assert_eq!(sample.sample_positions, [0, 0, 0, 0]);
    assert_eq!(sample.lower, 0);
    assert_eq!(sample.upper, u32::MAX);
    assert_dfd_matches_ktx2_generator(&cooked, ktx2::Format::ASTC_4x4_SRGB_BLOCK);

    // Level 0: 16 blocks * 16 B = 256 B (same block math as BC7 4x4).
    assert_eq!(levels[0].len(), 256);
}

#[test]
fn astc_npot_5x3_uses_actual_dims_and_padded_byte_length() {
    let tex = solid_texture(5, 3, [90, 80, 70, 255], ColorSpace::SRgb);
    let cooked = cook_texture(
        &tex,
        &astc_settings(AstcPreset::Medium),
        CookTarget::Desktop,
    )
    .expect("ASTC NPOT must cook");
    assert_eq!(cooked.width, 5);
    assert_eq!(cooked.height, 3);
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_ASTC_4x4_SRGB_BLOCK");

    let (reader, levels) = read_back(&cooked);
    // Header reports actual dims, not the padded 8x4 encode dims.
    assert_eq!(reader.header().pixel_width, 5);
    assert_eq!(reader.header().pixel_height, 3);
    // 5x3 -> padded 8x4 -> 2 blocks * 16 B = 32 B; chain 5x3, 2x1, 1x1
    // gives three single/double-block levels.
    assert_eq!(cooked.mip_level_count, 3);
    assert_eq!(levels[0].len(), 32);
    assert_eq!(levels[1].len(), 16, "2x1 padded to one block");
    assert_eq!(levels[2].len(), 16, "1x1 padded to one block");
}

#[test]
fn astc_on_mobile_is_stored_not_a_fallback() {
    // Stage-3 behavior: an explicit Astc4x4 request is honored on
    // Mobile (unlike Bc7+Mobile, which falls back to RGBA8 — see
    // `bc7_on_mobile_falls_back_to_uncompressed_rgba8`).
    let tex = solid_texture(4, 4, [12, 34, 56, 255], ColorSpace::SRgb);
    let cooked = cook_texture(&tex, &astc_settings(AstcPreset::Medium), CookTarget::Mobile)
        .expect("Mobile ASTC cook must store ASTC blocks");
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_ASTC_4x4_SRGB_BLOCK");
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 158);
    let (reader, levels) = read_back(&cooked);
    assert_eq!(
        reader.header().format,
        Some(ktx2::Format::ASTC_4x4_SRGB_BLOCK)
    );
    assert_eq!(levels[0].len(), 16, "one ASTC block, not 64 B RGBA8");
}

#[test]
fn astc_linear_desktop_uses_unorm_block_format() {
    let tex = solid_texture(4, 4, [10, 20, 30, 255], ColorSpace::Linear);
    let cooked = cook_texture(
        &tex,
        &astc_settings(AstcPreset::Medium),
        CookTarget::Desktop,
    )
    .expect("Linear ASTC must cook");
    assert_eq!(cooked.vk_format_name, "VK_FORMAT_ASTC_4x4_UNORM_BLOCK");
    // VK_FORMAT_ASTC_4x4_UNORM_BLOCK = 157 (ktx2 enums.rs:224).
    assert_eq!(header_u32(&cooked.ktx2_bytes, 12), 157);

    let (reader, levels) = read_back(&cooked);
    assert_eq!(
        reader.header().format,
        Some(ktx2::Format::ASTC_4x4_UNORM_BLOCK)
    );
    assert_eq!(
        reader.transfer_function(),
        Some(ktx2::TransferFunction::Linear)
    );
    let basic = reader.basic_dfd().expect("ASTC blob must carry a DFD");
    assert_eq!(basic.color_model, Some(ktx2::ColorModel::ASTC));
    assert_eq!(basic.bytes_planes[0], 16);
    // UNORM DFD = SRGB DFD with transfer LINEAR (generate.rs:572
    // Counterpart row) — byte-compared against the ktx2 generator.
    assert_dfd_matches_ktx2_generator(&cooked, ktx2::Format::ASTC_4x4_UNORM_BLOCK);
    assert_eq!(levels[0].len(), 16);
}

#[test]
fn astc_mips_16x16_store_padded_block_sizes_per_level() {
    // Mirror of the BC7 mip test: chain 16, 8, 4, 2, 1 (five levels);
    // ASTC byte lengths are padded-block counts: 16x16 -> 256 B,
    // 8x8 -> 64 B, 4x4 -> 16 B, and 2x2 / 1x1 each pad up to a single
    // 16 B block.
    let tex = gradient_texture(16, 16, ColorSpace::SRgb);
    let cooked = cook_texture(
        &tex,
        &astc_settings(AstcPreset::Medium),
        CookTarget::Desktop,
    )
    .expect("ASTC mip chain must cook");
    assert_eq!(cooked.mip_level_count, 5);
    let (reader, levels) = read_back(&cooked);
    assert_eq!(reader.header().level_count, 5);
    let lengths: Vec<usize> = levels.iter().map(Vec::len).collect();
    assert_eq!(lengths, vec![256, 64, 16, 16, 16]);
}

#[test]
fn cook_key_distinguishes_astc_preset_compression_and_target() {
    let tex = solid_texture(4, 4, [1, 2, 3, 255], ColorSpace::SRgb);
    let uncompressed = cook_key(&tex, &CookSettings::default(), CookTarget::Desktop);
    let bc7_balanced = cook_key(
        &tex,
        &bc7_settings(Bc7Effort::Balanced),
        CookTarget::Desktop,
    );
    let astc_fast = cook_key(&tex, &astc_settings(AstcPreset::Fast), CookTarget::Desktop);
    let astc_medium = cook_key(
        &tex,
        &astc_settings(AstcPreset::Medium),
        CookTarget::Desktop,
    );
    let astc_thorough = cook_key(
        &tex,
        &astc_settings(AstcPreset::Thorough),
        CookTarget::Desktop,
    );

    assert_ne!(uncompressed, astc_medium, "compression must change the key");
    assert_ne!(bc7_balanced, astc_medium, "compression must change the key");
    assert_ne!(astc_fast, astc_medium, "ASTC preset must change the key");
    assert_ne!(
        astc_medium, astc_thorough,
        "ASTC preset must change the key"
    );
    assert_ne!(astc_fast, astc_thorough);
    // Target still distinguishes ASTC Desktop from ASTC Mobile (same
    // stored format family, different target) — via the settings
    // string and the CookKey target field.
    assert_ne!(
        astc_medium,
        cook_key(&tex, &astc_settings(AstcPreset::Medium), CookTarget::Mobile)
    );
}
