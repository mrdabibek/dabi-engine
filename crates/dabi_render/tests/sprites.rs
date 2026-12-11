//! Integration tests for the 2D sprite renderer (`SpriteRenderer` /
//! `SpriteTexture`).
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, each test prints a skip message
//! and returns. Any other device-request error is a real failure.
//! Non-GPU logic (validation strings, `sprite_mvp`, fallback
//! detection with injected bad WGSL) is additionally covered by the
//! unit tests in `src/lib.rs`.
//!
//! Colour note: the sprite pipeline samples an `Rgba8UnormSrgb`
//! texture (decoded to linear on sample) into an `Rgba8UnormSrgb`
//! target (re-encoded on write) — the same convention as the mesh
//! pipeline's `CLEAR_COLOR`. The tint therefore multiplies in
//! *linear* space: an exact `1.0`/`0.0` texel round-trips to the
//! same byte, but a `0.5` tint factor on white lands at the sRGB
//! encoding of `0.5` linear (`~0.735` → byte ~187), not at byte
//! `0.5` (~127). The tint test below asserts that behaviour.

#![forbid(unsafe_code)]

use dabi_asset_types::MeshData;
use dabi_math::{Mat4, Transform2, Vec2};
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    OffscreenRenderer, RenderError, SpriteBlend, SpriteDraw, SpriteRenderer, SpriteTexture,
    sprite_mvp,
};

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU sprite test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Renders an empty mesh to learn the exact clear bytes the GPU
/// produces for `CLEAR_COLOR` in `Rgba8UnormSrgb` (same helper
/// pattern as `offscreen_render.rs`).
fn clear_pixel(gpu: &GpuDevice, width: u32, height: u32) -> [u8; 4] {
    let renderer = OffscreenRenderer::new(gpu);
    let image = renderer
        .render_mesh(
            &MeshData::default(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            width,
            height,
        )
        .expect("empty-mesh clear render");
    image.pixel(0, 0).expect("clear image pixel (0, 0)")
}

fn solid_texture(gpu: &GpuDevice, width: u32, height: u32, texel: [u8; 4]) -> SpriteTexture {
    let pixels = (width * height) as usize;
    let mut rgba = Vec::with_capacity(pixels * 4);
    for _ in 0..pixels {
        rgba.extend_from_slice(&texel);
    }
    SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), width, height, &rgba)
        .expect("valid solid sprite texture")
}

fn assert_pixel_near(actual: [u8; 4], expected: [u8; 4], tol: i32, what: &str) {
    for i in 0..4 {
        let diff = (i32::from(actual[i]) - i32::from(expected[i])).abs();
        assert!(
            diff <= tol,
            "{what}: channel {i} actual {} expected {} (tol {tol}), pixel {actual:?}",
            actual[i],
            expected[i]
        );
    }
}

const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

#[test]
fn solid_red_texture_draws_over_clear() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    assert!(
        !renderer.shader_fallback_active() && !renderer.fallback_active(),
        "real sprite WGSL must not fall back to magenta"
    );
    assert!(
        !renderer.shader_diagnostics().has_errors(),
        "real sprite WGSL must have no error diagnostics: {:?}",
        renderer.shader_diagnostics()
    );
    let clear = clear_pixel(&gpu, 64, 64);
    let texture = solid_texture(&gpu, 4, 4, [255, 0, 0, 255]);
    assert_eq!(texture.width, 4);
    assert_eq!(texture.height, 4);
    assert_eq!(texture.texture().width(), 4);
    assert_eq!(
        texture.texture().format(),
        wgpu::TextureFormat::Rgba8UnormSrgb
    );
    let _ = texture.view();
    let _ = texture.sampler();

    let image = renderer
        .render_sprite(
            &texture,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            FULL_UV,
            64,
            64,
        )
        .expect("sprite render");
    assert_eq!(image.rgba.len(), 64 * 64 * 4);

    // Identity MVP: the unit quad covers the centre half of the
    // target; the centre is the solid red texel (sRGB 255,0,0
    // decodes to linear 1,0,0 and re-encodes to the same bytes).
    let center = image.pixel(32, 32).expect("center pixel");
    assert_pixel_near(center, [255, 0, 0, 255], 2, "red sprite centre");
    assert_eq!(
        image.pixel(0, 0).expect("corner pixel"),
        clear,
        "corner pixel must stay clear"
    );
    assert!(
        image.non_clear_pixel_count(clear) > 0,
        "sprite must cover some pixels"
    );
}

#[test]
fn tint_multiplies_sampled_texel_in_linear_space() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    let texture = solid_texture(&gpu, 4, 4, [255, 255, 255, 255]);
    let image = renderer
        .render_sprite(
            &texture,
            Mat4::IDENTITY,
            [0.5, 1.0, 1.0, 1.0],
            FULL_UV,
            64,
            64,
        )
        .expect("tinted sprite render");
    let center = image.pixel(32, 32).expect("center pixel");
    // White texel decodes to linear 1.0; tint x0.5 in red only;
    // the sRGB target encodes 0.5 linear to ~0.735 (~187). This is
    // deliberately NOT ~127: that would be byte-space tinting and
    // would contradict the `Rgba8UnormSrgb` pipeline convention
    // (see the crate docs on `CLEAR_COLOR`).
    assert!(
        (180..=195).contains(&center[0]),
        "tinted red channel must be the sRGB encoding of 0.5 linear (~187), got {}",
        center[0]
    );
    assert!(
        center[1] >= 250 && center[2] >= 250,
        "untinted green/blue channels must stay ~white, got {center:?}"
    );
}

#[test]
fn uv_rect_selects_top_left_quadrant() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    // Row 0 (top, v=0): red, green. Row 1: blue, white.
    let rgba: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let texture = SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 2, 2, &rgba)
        .expect("2x2 quadrant texture");
    let image = renderer
        .render_sprite(
            &texture,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.5, 0.5],
            64,
            64,
        )
        .expect("quadrant sprite render");
    // Quad centre samples uvRect centre (0.25, 0.25): the centre of
    // the top-left (red) texel.
    let center = image.pixel(32, 32).expect("center pixel");
    assert!(
        center[0] > 200 && center[1] < 40 && center[2] < 40,
        "uv_rect (0,0,0.5,0.5) centre must be red-ish, got {center:?}"
    );
}

#[test]
fn mvp_translation_moves_quad_to_right_half() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    let clear = clear_pixel(&gpu, 64, 64);
    let texture = solid_texture(&gpu, 4, 4, [255, 0, 0, 255]);
    // +0.5 x via the Transform2 helper: NDC x span becomes 0..=1,
    // i.e. the right half of the target.
    let mvp = sprite_mvp(&Transform2::from_translation(Vec2::new(0.5, 0.0)));
    let image = renderer
        .render_sprite(&texture, mvp, [1.0, 1.0, 1.0, 1.0], FULL_UV, 64, 64)
        .expect("translated sprite render");
    assert_eq!(
        image.pixel(16, 32).expect("left-center pixel"),
        clear,
        "left-center pixel must stay clear after +0.5x translation"
    );
    let right = image.pixel(48, 32).expect("right-center pixel");
    assert_pixel_near(right, [255, 0, 0, 255], 2, "translated sprite right-center");
}

#[test]
fn batched_two_sprites_one_pass_both_visible() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    assert!(
        !renderer.shader_fallback_active(),
        "real sprite WGSL must not fall back to magenta"
    );
    let clear = clear_pixel(&gpu, 64, 64);
    // One shared white texture; the colour comes purely from tint
    // (linear 1.0/0.0 channels round-trip exactly through the sRGB
    // pipeline, as in `solid_red_texture_draws_over_clear`).
    let texture = solid_texture(&gpu, 4, 4, [255, 255, 255, 255]);
    let left = SpriteDraw {
        texture: &texture,
        mvp: sprite_mvp(&Transform2::from_translation(Vec2::new(-0.5, 0.0))),
        tint: [1.0, 0.0, 0.0, 1.0],
        uv_rect: FULL_UV,
    };
    let right = SpriteDraw {
        texture: &texture,
        mvp: sprite_mvp(&Transform2::from_translation(Vec2::new(0.5, 0.0))),
        tint: [0.0, 1.0, 0.0, 1.0],
        uv_rect: FULL_UV,
    };
    let image = renderer
        .render_sprites(&[left, right], 64, 64)
        .expect("batched sprite render");
    assert_eq!(image.rgba.len(), 64 * 64 * 4);

    // Left quad (NDC x -1..=0) is red at its centre; crucially it
    // SURVIVES the second draw — under the old per-call-clear
    // `draw_sprite` it would have been erased by the right sprite's
    // pass. This is the property the batched API exists for.
    let left_center = image.pixel(16, 32).expect("left-center pixel");
    assert_pixel_near(
        left_center,
        [255, 0, 0, 255],
        2,
        "batched left (red) centre",
    );
    let right_center = image.pixel(48, 32).expect("right-center pixel");
    assert_pixel_near(
        right_center,
        [0, 255, 0, 255],
        2,
        "batched right (green tint) centre",
    );
    assert_eq!(
        image.pixel(0, 0).expect("corner pixel"),
        clear,
        "corner pixel must stay clear (quads span the middle rows only)"
    );
    assert!(
        image.non_clear_pixel_count(clear) > 0,
        "batched sprites must cover some pixels"
    );
}

#[test]
fn render_sprites_empty_draws_is_all_clear() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    let clear = clear_pixel(&gpu, 64, 64);
    // Documented empty-batch behaviour: the clear pass is still
    // recorded, so every pixel is exactly the clear colour.
    let image = renderer
        .render_sprites(&[], 64, 64)
        .expect("empty batched sprite render");
    assert_eq!(
        image.non_clear_pixel_count(clear),
        0,
        "empty draws must produce a pure clear image"
    );
    // Size validation mirrors render_sprite.
    let result = renderer.render_sprites(&[], 0, 64);
    assert!(
        matches!(
            result,
            Err(RenderError::InvalidSize {
                width: 0,
                height: 64
            })
        ),
        "expected InvalidSize{{0, 64}}, got {result:?}"
    );
}

#[test]
fn batched_uv_rect_still_selects_quadrant() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    // Same 2x2 quadrant texture as `uv_rect_selects_top_left_quadrant`:
    // row 0 (top, v=0): red, green. Row 1: blue, white.
    let rgba: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let texture = SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 2, 2, &rgba)
        .expect("2x2 quadrant texture");
    let solid = solid_texture(&gpu, 4, 4, [255, 255, 255, 255]);
    // Batch of two: quadrant-textured quad on the left half sampling
    // only the top-left (red) quadrant, green-tinted white quad on
    // the right half — `uv_rect` must be honoured per draw in a batch.
    let draws = [
        SpriteDraw {
            texture: &texture,
            mvp: sprite_mvp(&Transform2::from_translation(Vec2::new(-0.5, 0.0))),
            tint: [1.0, 1.0, 1.0, 1.0],
            uv_rect: [0.0, 0.0, 0.5, 0.5],
        },
        SpriteDraw {
            texture: &solid,
            mvp: sprite_mvp(&Transform2::from_translation(Vec2::new(0.5, 0.0))),
            tint: [0.0, 1.0, 0.0, 1.0],
            uv_rect: FULL_UV,
        },
    ];
    let image = renderer
        .render_sprites(&draws, 64, 64)
        .expect("batched uv_rect sprite render");
    // Left quad centre samples uvRect centre (0.25, 0.25): the centre
    // of the top-left (red) texel.
    let left_center = image.pixel(16, 32).expect("left-center pixel");
    assert!(
        left_center[0] > 200 && left_center[1] < 40 && left_center[2] < 40,
        "batched uv_rect centre must be red-ish, got {left_center:?}"
    );
    let right_center = image.pixel(48, 32).expect("right-center pixel");
    assert_pixel_near(
        right_center,
        [0, 255, 0, 255],
        2,
        "batched uv_rect right (green tint) centre",
    );
}

#[test]
fn from_rgba8_rejects_bad_dimensions_and_length() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    for (width, height, rgba) in [
        (0, 4, Vec::new()),
        (4, 0, Vec::new()),
        (2, 2, vec![0_u8; 15]),
        (2, 2, vec![0_u8; 17]),
        (4, 4, vec![255_u8; 4]),
    ] {
        let result = SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), width, height, &rgba);
        assert!(
            matches!(result, Err(RenderError::InvalidTexture(_))),
            "size {width}x{height} with {} bytes must be InvalidTexture",
            rgba.len()
        );
    }
}

#[test]
fn render_sprite_rejects_zero_size() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    let texture = solid_texture(&gpu, 4, 4, [255, 0, 0, 255]);
    let result = renderer.render_sprite(
        &texture,
        Mat4::IDENTITY,
        [1.0, 1.0, 1.0, 1.0],
        FULL_UV,
        0,
        64,
    );
    assert!(
        matches!(
            result,
            Err(RenderError::InvalidSize {
                width: 0,
                height: 64
            })
        ),
        "expected InvalidSize{{0, 64}}, got {result:?}"
    );
}

/// sRGB byte -> linear float (IEC 61966-2-1 decode).
fn srgb_byte_to_linear(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear float -> sRGB byte (IEC 61966-2-1 encode, rounded).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn linear_to_srgb_byte(linear: f32) -> u8 {
    let c = if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[test]
fn alpha_blend_semi_transparent_white_over_clear() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new_with_blend(
        gpu.device(),
        gpu.queue(),
        wgpu::TextureFormat::Rgba8UnormSrgb,
        SpriteBlend::Alpha,
    );
    assert_eq!(renderer.blend(), SpriteBlend::Alpha);
    assert!(
        !renderer.shader_fallback_active(),
        "real sprite WGSL must not fall back to magenta"
    );
    let clear = clear_pixel(&gpu, 64, 64);
    eprintln!("measured clear bytes: {clear:?}");
    let texture = solid_texture(&gpu, 4, 4, [255, 255, 255, 255]);
    // White texel (linear 1.0) x tint [1,1,1,0.5]: source colour is
    // linear white, source alpha 0.5. ALPHA_BLENDING colour =>
    // 0.5*src + 0.5*dst over the linearised clear bytes; alpha
    // OVER => 0.5*1 + 0.5*clear_alpha(=1) = 1.0. Derivation (clear
    // bytes measured above, nominally [63,97,153] from
    // CLEAR_COLOR): linear clear ~= [0.05,0.12,0.32], blended
    // linear ~= [0.525,0.56,0.66], re-encoded ~= [192,197,212,255]
    // (measured on RTX 3070/Vulkan 2026-12-11: [191,197,212,255] —
    // red is 1 below the rounded ideal, GPU encode truncation).
    let image = renderer
        .render_sprite(
            &texture,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 0.5],
            FULL_UV,
            64,
            64,
        )
        .expect("alpha-blended sprite render");
    let center = image.pixel(32, 32).expect("center pixel");
    eprintln!("measured alpha-blended centre pixel: {center:?} (clear {clear:?})");
    let mut expected = [0_u8; 4];
    for channel in 0..3 {
        let clear_linear = srgb_byte_to_linear(clear[channel]);
        let blended = 0.5 * 1.0 + 0.5 * clear_linear;
        expected[channel] = linear_to_srgb_byte(blended);
    }
    expected[3] = 255;
    eprintln!("computed expected centre pixel: {expected:?}");
    assert_pixel_near(
        center,
        expected,
        3,
        "alpha-blended semi-transparent white centre",
    );
    // REPLACE default must be unaffected for the same inputs.
    let replace_renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    assert_eq!(replace_renderer.blend(), SpriteBlend::Replace);
    let replace_image = replace_renderer
        .render_sprite(
            &texture,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 0.5],
            FULL_UV,
            64,
            64,
        )
        .expect("replace sprite render");
    let replace_center = replace_image.pixel(32, 32).expect("replace centre");
    assert_pixel_near(
        replace_center,
        [255, 255, 255, 128],
        3,
        "REPLACE default writes tint alpha 0.5 as-is (~128)",
    );
}
