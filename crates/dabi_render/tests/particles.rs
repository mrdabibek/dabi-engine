//! Integration tests for the CPU particle system
//! (`ParticleSystem` / `render_particles_offscreen` in `dabi_render`).
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, each test prints a skip
//! message and returns (same pattern as `sprites.rs`). The
//! simulation semantics (spawn validation, burst determinism,
//! gravity/drag integration, billboard math) are covered without a
//! GPU by the unit tests in `src/particles.rs`; these tests prove
//! the particles actually reach the target through the batched
//! sprite pipeline and move under gravity in image space.

#![forbid(unsafe_code)]

use dabi_asset_types::MeshData;
use dabi_math::Mat4;
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    OffscreenRenderer, ParticleSystem, RenderedImage, SpriteRenderer, SpriteTexture,
    render_particles_offscreen,
};

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU particle test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Renders an empty mesh to learn the exact clear bytes the GPU
/// produces for `CLEAR_COLOR` in `Rgba8UnormSrgb` (same helper
/// pattern as `sprites.rs`).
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
        .expect("valid solid particle texture")
}

/// World → clip for the particle tests: world `x`/`y` in `±3` map to
/// NDC `±1`; clip `z` is pinned to `0.5` (the sprite pipeline has no
/// depth attachment, so particle depth must not clip the quads).
const VIEW_PROJ: [f32; 16] = [
    1.0 / 3.0,
    0.0,
    0.0,
    0.0, //
    0.0,
    1.0 / 3.0,
    0.0,
    0.0, //
    0.0,
    0.0,
    0.0,
    0.0, //
    0.0,
    0.0,
    0.5,
    1.0,
];

/// `(non_clear_count, centroid_x, centroid_y)` in image pixels
/// (origin top-left, y down) over pixels differing from `clear`.
/// Centroid is `(0.0, 0.0)` for an empty image.
#[allow(clippy::cast_precision_loss)] // pixel coordinates are small
fn centroid(image: &RenderedImage, clear: [u8; 4]) -> (usize, f64, f64) {
    let width = usize::try_from(image.width).expect("width fits usize");
    let mut count = 0_usize;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for (index, pixel) in image.rgba.as_chunks::<4>().0.iter().enumerate() {
        if *pixel != clear {
            count += 1;
            sum_x += (index % width) as f64;
            sum_y += (index / width) as f64;
        }
    }
    if count == 0 {
        return (0, 0.0, 0.0);
    }
    let n = count as f64;
    (count, sum_x / n, sum_y / n)
}

const CAMERA_RIGHT: [f32; 3] = [1.0, 0.0, 0.0];
const CAMERA_UP: [f32; 3] = [0.0, 1.0, 0.0];

#[test]
fn burst_particles_render_and_fall_under_gravity() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    assert!(
        !renderer.shader_fallback_active(),
        "real sprite WGSL must not fall back to magenta"
    );
    let clear = clear_pixel(&gpu, 128, 128);
    let texture = solid_texture(&gpu, 8, 8, [255, 255, 255, 255]);
    let view_proj = Mat4::from_cols_array(&VIEW_PROJ);

    // Default gravity [0, -9.81, 0], no drag. 20 particles at the
    // origin, speed <= 1 m/s, size 0.8 world (~17px at 128px/±3).
    let mut system = ParticleSystem::new();
    let spawned = system.emit_burst([0.0, 0.0, 0.0], 20, 1.0, 42, 2.0, 0.8, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(spawned, 20);
    assert_eq!(system.alive_count(), 20);

    // One billboard draw per live particle.
    let draws = system.build_draws(&texture, &view_proj, CAMERA_RIGHT, CAMERA_UP);
    assert_eq!(
        draws.len(),
        20,
        "build_draws must emit one draw per particle"
    );

    let before = render_particles_offscreen(
        &renderer,
        &system,
        &texture,
        &view_proj,
        CAMERA_RIGHT,
        CAMERA_UP,
        128,
        128,
    )
    .expect("burst particle render");
    let (before_count, _before_x, before_y) = centroid(&before, clear);
    eprintln!("particles before update: nonclear={before_count}, centroid_y={before_y:.2}");
    assert!(
        before_count > 200,
        "burst at origin must cover >200 px (one ~17px quad is ~289), got {before_count}"
    );

    // Advance 0.5s in small steps (semi-implicit Euler): the mean
    // gravity displacement is ~1.47 world units ≈ 31px downward in
    // image space (image y grows downward; world -Y is down), on top
    // of the symmetric burst spread.
    for _ in 0..5 {
        system.update(0.1);
    }
    assert_eq!(
        system.alive_count(),
        20,
        "all particles must still be alive"
    );

    let after = render_particles_offscreen(
        &renderer,
        &system,
        &texture,
        &view_proj,
        CAMERA_RIGHT,
        CAMERA_UP,
        128,
        128,
    )
    .expect("post-update particle render");
    let (after_count, _after_x, after_y) = centroid(&after, clear);
    eprintln!(
        "particles after 0.5s gravity: nonclear={after_count}, centroid_y={after_y:.2} \
         (delta {:.2}px)",
        after_y - before_y
    );
    assert!(
        after_count > 200,
        "particles must still be visible after falling, got {after_count} px"
    );
    assert!(
        after_y > before_y + 8.0,
        "centroid must move DOWN (image +y) under gravity: before {before_y:.2}, after {after_y:.2}"
    );
}

#[test]
fn empty_system_renders_pure_clear() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    let clear = clear_pixel(&gpu, 128, 128);
    let texture = solid_texture(&gpu, 8, 8, [255, 255, 255, 255]);
    let view_proj = Mat4::from_cols_array(&VIEW_PROJ);
    let system = ParticleSystem::new();
    assert_eq!(system.alive_count(), 0);
    assert!(
        system
            .build_draws(&texture, &view_proj, CAMERA_RIGHT, CAMERA_UP)
            .is_empty()
    );
    let image = render_particles_offscreen(
        &renderer,
        &system,
        &texture,
        &view_proj,
        CAMERA_RIGHT,
        CAMERA_UP,
        128,
        128,
    )
    .expect("empty particle render");
    assert_eq!(
        image.non_clear_pixel_count(clear),
        0,
        "empty system must produce a pure clear image"
    );
    // Size validation is inherited from the sprite batch path.
    let result = render_particles_offscreen(
        &renderer,
        &system,
        &texture,
        &view_proj,
        CAMERA_RIGHT,
        CAMERA_UP,
        0,
        128,
    );
    assert!(
        matches!(
            result,
            Err(dabi_render::RenderError::InvalidSize {
                width: 0,
                height: 128
            })
        ),
        "expected InvalidSize{{0, 128}}, got {result:?}"
    );
}
