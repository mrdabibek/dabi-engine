//! Integration tests for the Stage-1 texture cook (ADR-0006).
//!
//! Synthetic PNGs are encoded in-test with the `image` crate and wrapped
//! in canonical `TextureData`. Every cooked blob is read back with the
//! `ktx2` 0.5.0 `Reader` (dev-dependency, validator only): a blob the
//! Reader rejects fails the test, so invalid output cannot pass here.

use std::io::Cursor;

use dabi_asset_types::{ColorSpace, TextureData, TextureSource};
use dabi_cook::{CookError, CookSettings, CookTarget, cook_key, cook_texture};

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
