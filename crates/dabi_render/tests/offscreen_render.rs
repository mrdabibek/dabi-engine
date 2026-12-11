//! Integration tests for the offscreen lambert-lite renderer.
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, each test prints a skip message
//! and returns. Any other device-request error is a real failure.
//! Mesh-validation logic is additionally covered without a GPU by the
//! unit tests in `src/lib.rs`.

#![forbid(unsafe_code)]

use dabi_asset_types::MeshData;
use dabi_platform::PlatformError;
use dabi_render::{Mat4, OffscreenRenderer, RenderError};

fn synthetic_triangle() -> MeshData {
    MeshData {
        name: "test triangle".to_owned(),
        positions: vec![[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.0, 0.8, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        indices: vec![0, 1, 2],
        bounds_min: [-0.8, -0.8, 0.0],
        bounds_max: [0.8, 0.8, 0.0],
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_renderer() -> Option<OffscreenRenderer> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(OffscreenRenderer::new(&device)),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU render test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Renders an empty mesh to learn the exact clear bytes the GPU
/// produces for `CLEAR_COLOR` in `Rgba8UnormSrgb`.
fn clear_pixel(renderer: &OffscreenRenderer, width: u32, height: u32) -> [u8; 4] {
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

#[test]
fn triangle_draws_over_clear_background() {
    let Some(renderer) = request_renderer() else {
        return;
    };
    let clear = clear_pixel(&renderer, 64, 64);
    let image = renderer
        .render_mesh(
            &synthetic_triangle(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            64,
            64,
        )
        .expect("triangle render");

    assert_eq!(image.width, 64);
    assert_eq!(image.height, 64);
    assert_eq!(image.rgba.len(), 64 * 64 * 4);

    let center = image.pixel(32, 32).expect("center pixel");
    let corner = image.pixel(0, 0).expect("corner pixel");
    assert_ne!(center, clear, "center pixel must be drawn, not clear");
    assert_eq!(corner, clear, "corner pixel must stay clear");

    let non_clear = image.non_clear_pixel_count(clear);
    assert!(non_clear > 0, "triangle must cover some pixels");
    assert!(
        non_clear < 64 * 64,
        "triangle must not cover the whole image"
    );
}

#[test]
fn empty_mesh_renders_uniform_clear() {
    let Some(renderer) = request_renderer() else {
        return;
    };
    let image = renderer
        .render_mesh(
            &MeshData::default(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            64,
            64,
        )
        .expect("empty-mesh render");

    let clear = image.pixel(0, 0).expect("pixel (0, 0)");
    assert_eq!(image.non_clear_pixel_count(clear), 0);
    for pixel in image.rgba.as_chunks::<4>().0 {
        assert_eq!(*pixel, clear);
    }
}

#[test]
fn mismatched_normals_length_is_rejected() {
    let Some(renderer) = request_renderer() else {
        return;
    };
    let mut mesh = synthetic_triangle();
    mesh.normals = vec![[0.0, 0.0, 1.0]; 2];
    let result = renderer.render_mesh(&mesh, Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 64, 64);
    assert!(
        matches!(result, Err(RenderError::InvalidMesh(_))),
        "expected InvalidMesh, got {result:?}"
    );
}

#[test]
fn real_shader_does_not_use_magenta_fallback() {
    let Some(renderer) = request_renderer() else {
        return;
    };
    assert!(
        !renderer.shader_fallback_active(),
        "real WGSL must not fall back to magenta"
    );
    assert!(
        !renderer.shader_diagnostics().has_errors(),
        "real WGSL must have no error diagnostics: {:?}",
        renderer.shader_diagnostics()
    );
    // render_mesh still works with the real (non-fallback) pipeline.
    let clear = clear_pixel(&renderer, 64, 64);
    let image = renderer
        .render_mesh(
            &synthetic_triangle(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            64,
            64,
        )
        .expect("triangle render after fallback checks");
    let center = image.pixel(32, 32).expect("center pixel");
    assert_ne!(center, clear, "center pixel must be drawn, not clear");
    assert_ne!(
        center,
        [255, 0, 255, 255],
        "center pixel must not be fallback magenta"
    );
}

#[test]
fn zero_width_is_rejected() {
    let Some(renderer) = request_renderer() else {
        return;
    };
    let result = renderer.render_mesh(
        &synthetic_triangle(),
        Mat4::IDENTITY,
        [1.0, 1.0, 1.0, 1.0],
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
