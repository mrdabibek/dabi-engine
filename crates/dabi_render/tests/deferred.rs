//! Integration tests for the deferred shading pipeline
//! (`render_deferred_offscreen`: MRT G-buffer + fullscreen light pass).
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, each GPU test prints a skip
//! message and returns (mirroring `pbr.rs` / `clustered.rs`); any other
//! device-request error is a real failure. All pure validation and
//! WGSL-layout tests always run without an adapter.
//!
//! Colour note: the deferred light pass uses the same Cook-Torrance
//! BRDF and ACES filmic fitted approximation as `PBR_WGSL`, then writes
//! to `Rgba8UnormSrgb` (sRGB-encoded on write). The G-buffer stores
//! linear albedo+metallic and encoded normal+roughness in 8-bit
//! `Rgba8Unorm` targets, so CPU-predicted bytes below use the same
//! formulas and assert within a small tolerance that absorbs 8-bit
//! G-buffer quantisation and driver rounding; measured values are
//! printed by each GPU test.

#![forbid(unsafe_code)]

use std::sync::Arc;

use dabi_asset_types::MeshData;
use dabi_math::{Mat3, Mat4, Transform3, Vec3, perspective_rh};
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    CLEAR_COLOR, DEFERRED_GBUFFER_ALBEDO_FORMAT, DEFERRED_GBUFFER_NORMAL_FORMAT,
    DEFERRED_GBUFFER_WGSL, DEFERRED_LIGHT_WGSL, DEFERRED_PBR_EXPOSURE, DeferredDraw,
    DeferredMaterial, MAX_DEFERRED_POINT_LIGHTS, PointLight, RenderError, RenderedImage,
    render_deferred_offscreen, validate_deferred_scene,
};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU deferred test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Camera at `(0, 0, 5)` looking at the origin, 45 degree vertical FOV,
/// near/far `0.1..100` (the same rig as `clustered.rs`).
fn camera() -> (Mat4, Vec3) {
    let eye = Vec3::new(0.0, 0.0, 5.0);
    let view = Transform3::looking_at(eye, Vec3::ZERO, Vec3::Y)
        .to_matrix()
        .inverse();
    let proj = perspective_rh(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    (proj * view, eye)
}

/// Front-facing quad in the `z = 0` plane with half-extent `half` and
/// `+Z` normals (toward the camera at `+Z`), no UVs.
fn quad_mesh(half: f32) -> Arc<MeshData> {
    Arc::new(MeshData {
        name: "deferred test quad".to_owned(),
        positions: vec![
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        bounds_min: [-half, -half, 0.0],
        bounds_max: [half, half, 0.0],
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    })
}

fn material(base_color: [f32; 3], roughness: f32, metallic: f32) -> DeferredMaterial {
    DeferredMaterial {
        base_color,
        roughness,
        metallic,
    }
}

fn draw(mesh: &Arc<MeshData>, transform: Mat4, material: DeferredMaterial) -> DeferredDraw {
    DeferredDraw {
        mesh: Arc::clone(mesh),
        transform,
        material,
    }
}

/// Directional light travelling straight into the scene (`-Z`), so a
/// front-facing `+Z` quad is lit head-on (`L = V = N = +Z`).
fn head_on_directional() -> ([f32; 3], [f32; 3]) {
    ([0.0, 0.0, -1.0], [1.0, 1.0, 1.0])
}

fn point_light(position: [f32; 3], radius: f32, color: [f32; 3], intensity: f32) -> PointLight {
    PointLight {
        position,
        radius,
        color,
        intensity,
    }
}

fn valid_light() -> PointLight {
    point_light([0.0, 0.0, 1.0], 2.0, [1.0, 1.0, 1.0], 1.0)
}

/// Projects a world point to a pixel in a `WIDTH`x`HEIGHT` image under
/// `view_proj` (NDC y-up -> pixel row 0 at the top).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn project_pixel(view_proj: &Mat4, point: [f32; 3]) -> (u32, u32) {
    let clip = *view_proj * Vec3::from_array(point).extend(1.0);
    assert!(clip.w > 0.0, "sample point {point:?} must be in front");
    let ndc = clip.truncate() / clip.w;
    let x = (((ndc.x * 0.5 + 0.5) * WIDTH as f32).clamp(0.0, (WIDTH - 1) as f32)) as u32;
    let y = (((0.5 - ndc.y * 0.5) * HEIGHT as f32).clamp(0.0, (HEIGHT - 1) as f32)) as u32;
    (x, y)
}

/// Calls [`render_deferred_offscreen`]; if the error looks like a
/// device-loss failure it retries exactly once and logs the retry
/// (same pattern as `instancing_lod.rs`).
#[allow(clippy::too_many_arguments)]
fn render_with_retry(
    gpu: &GpuDevice,
    draws: &[DeferredDraw],
    view_proj: Mat4,
    camera_pos: [f32; 3],
    directional: Option<([f32; 3], [f32; 3])>,
    point_lights: &[PointLight],
    width: u32,
    height: u32,
) -> Result<RenderedImage, RenderError> {
    match render_deferred_offscreen(
        gpu.device(),
        gpu.queue(),
        draws,
        view_proj,
        camera_pos,
        directional,
        point_lights,
        width,
        height,
    ) {
        Ok(result) => Ok(result),
        Err(error) if error.to_string().to_ascii_lowercase().contains("lost") => {
            eprintln!("GPU device lost during deferred render ({error}); retrying once");
            render_deferred_offscreen(
                gpu.device(),
                gpu.queue(),
                draws,
                view_proj,
                camera_pos,
                directional,
                point_lights,
                width,
                height,
            )
        }
        Err(error) => Err(error),
    }
}

/// Learns the exact clear bytes from an empty-draw deferred render and
/// asserts the whole image is uniform clear.
fn deferred_clear(gpu: &GpuDevice, view_proj: Mat4, eye: Vec3) -> [u8; 4] {
    let image = render_with_retry(
        gpu,
        &[],
        view_proj,
        eye.to_array(),
        None,
        &[],
        WIDTH,
        HEIGHT,
    )
    .expect("empty deferred clear render");
    let clear = image.pixel(0, 0).expect("clear pixel (0, 0)");
    assert_eq!(
        image.non_clear_pixel_count(clear),
        0,
        "empty draws must be pure clear"
    );
    clear
}

fn max_rgb(pixel: [u8; 4]) -> u8 {
    pixel[0].max(pixel[1]).max(pixel[2])
}

// ---------------------------------------------------------------------------
// CPU reference shading (same BRDF/ACES/sRGB math as the WGSL shaders)
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn srgb_encode(value: f64) -> u8 {
    let clamped = value.clamp(0.0, 1.0);
    let encoded = if clamped <= 0.003_130_8 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Copies `direct_light` from `PBR_WGSL` / `DEFERRED_LIGHT_WGSL`.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn direct_light_cpu(
    l_dir: Vec3,
    radiance: Vec3,
    n: Vec3,
    v: Vec3,
    albedo: Vec3,
    metallic: f32,
    roughness: f32,
    f0: Vec3,
) -> Vec3 {
    let ndl = n.dot(l_dir).max(0.0);
    if ndl <= 0.0 {
        return Vec3::ZERO;
    }
    let h = (v + l_dir).normalize();
    let ndh = n.dot(h).max(0.0);
    let ndv = n.dot(v).max(0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denominator = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (core::f32::consts::PI * denominator * denominator);
    let k = roughness * roughness * 0.5;
    let geometry = |ndx: f32| ndx / (ndx * (1.0 - k) + k);
    let g = geometry(ndv) * geometry(ndl);
    let m = (1.0 - h.dot(v).max(0.0)).clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    let f = f0 + (Vec3::ONE - f0) * m5;
    let specular = d * g * f / (4.0 * ndv * ndl).max(0.001);
    let kd = (Vec3::ONE - f) * (1.0 - metallic);
    let diffuse = kd * albedo / core::f32::consts::PI;
    (diffuse + specular) * radiance * ndl
}

/// Copies `aces_filmic` from `PBR_WGSL` / `DEFERRED_LIGHT_WGSL`.
fn aces_filmic_cpu(color: Vec3) -> Vec3 {
    let input_mat = Mat3::from_cols(
        Vec3::new(0.59719, 0.07600, 0.02840),
        Vec3::new(0.35458, 0.90834, 0.13383),
        Vec3::new(0.04823, 0.01566, 0.83777),
    );
    let output_mat = Mat3::from_cols(
        Vec3::new(1.60475, -0.10208, -0.00327),
        Vec3::new(-0.53108, 1.10813, -0.07276),
        Vec3::new(-0.07367, -0.00605, 1.07602),
    );
    let x = input_mat * color;
    let y = Vec3::new(
        (x.x * (2.51 * x.x + 0.03)) / (x.x * (2.43 * x.x + 0.59) + 0.14),
        (x.y * (2.51 * x.y + 0.03)) / (x.y * (2.43 * x.y + 0.59) + 0.14),
        (x.z * (2.51 * x.z + 0.03)) / (x.z * (2.43 * x.z + 0.59) + 0.14),
    );
    output_mat * y.clamp(Vec3::ZERO, Vec3::ONE)
}

/// Expected sRGB byte triple for a `+Z` quad lit head-on by a
/// directional light of `radiance` (no point lights), using the same
/// math as `DEFERRED_LIGHT_WGSL`.
fn expected_head_on(material: DeferredMaterial, radiance: Vec3) -> [u8; 3] {
    let albedo = Vec3::from_array(material.base_color).clamp(Vec3::ZERO, Vec3::ONE);
    let metallic = material.metallic.clamp(0.0, 1.0);
    let roughness = material.roughness.clamp(0.045, 1.0);
    let f0 = Vec3::new(0.04, 0.04, 0.04).lerp(albedo, metallic);
    let lit = direct_light_cpu(
        Vec3::Z,
        radiance,
        Vec3::Z,
        Vec3::Z,
        albedo,
        metallic,
        roughness,
        f0,
    ) * DEFERRED_PBR_EXPOSURE;
    let mapped = aces_filmic_cpu(lit);
    [
        srgb_encode(f64::from(mapped.x)),
        srgb_encode(f64::from(mapped.y)),
        srgb_encode(f64::from(mapped.z)),
    ]
}

fn assert_channel_diff(actual: u8, expected: u8, tolerance: i32, context: &str) {
    let difference = i32::from(actual) - i32::from(expected);
    assert!(
        difference.abs() <= tolerance,
        "{context}: actual {actual} vs expected {expected} (diff {difference}, tolerance {tolerance})"
    );
}

// ---------------------------------------------------------------------------
// Pure CPU tests (always run, no GPU required)
// ---------------------------------------------------------------------------

#[test]
fn deferred_constants_and_wgsl_declare_expected_layout() {
    assert_eq!(MAX_DEFERRED_POINT_LIGHTS, 16);
    assert_eq!(DEFERRED_PBR_EXPOSURE, 1.0);
    assert_eq!(
        DEFERRED_GBUFFER_ALBEDO_FORMAT,
        wgpu::TextureFormat::Rgba8Unorm
    );
    assert_eq!(
        DEFERRED_GBUFFER_NORMAL_FORMAT,
        wgpu::TextureFormat::Rgba8Unorm
    );
    assert!(
        DEFERRED_GBUFFER_WGSL.contains("@group(0) @binding(0) var<uniform> view: ViewUniforms;")
    );
    assert!(
        DEFERRED_GBUFFER_WGSL.contains("@group(1) @binding(0) var<uniform> draw: DrawUniforms;")
    );
    assert!(DEFERRED_GBUFFER_WGSL.contains("@location(0) albedo_metal: vec4<f32>,"));
    assert!(DEFERRED_GBUFFER_WGSL.contains("@location(1) normal_rough: vec4<f32>,"));
    assert!(DEFERRED_GBUFFER_WGSL.contains("n * 0.5 + vec3<f32>(0.5)"));
    assert!(DEFERRED_LIGHT_WGSL.contains("@binding(3) var depth_tex: texture_depth_2d;"));
    assert!(DEFERRED_LIGHT_WGSL.contains("lights: array<vec4<f32>, 32>,"));
    assert!(DEFERRED_LIGHT_WGSL.contains("textureLoad(depth_tex, pixel, 0)"));
    assert!(
        DEFERRED_LIGHT_WGSL
            .contains("uniforms.inv_view_proj * vec4<f32>(ndc.x, ndc.y, depth, 1.0)")
    );
    assert!(DEFERRED_LIGHT_WGSL.contains("let falloff = clamp(1.0 - ratio * ratio, 0.0, 1.0);"));
    assert!(DEFERRED_LIGHT_WGSL.contains("CLEAR_COLOR_LINEAR"));
}

#[test]
fn deferred_validation_accepts_max_lights_and_rejects_more() {
    let (view_proj, eye) = camera();
    let lights: Vec<PointLight> = vec![valid_light(); MAX_DEFERRED_POINT_LIGHTS];
    assert!(validate_deferred_scene(&[], view_proj, eye.to_array(), None, &lights, 64, 64).is_ok());
    let mut too_many = lights;
    too_many.push(valid_light());
    assert!(matches!(
        validate_deferred_scene(&[], view_proj, eye.to_array(), None, &too_many, 64, 64),
        Err(RenderError::InvalidLights(_))
    ));

    // Invalid point light fields reuse PointLight::validate's InvalidLights.
    for bad in [
        point_light([f32::NAN, 0.0, 0.0], 1.0, [1.0, 1.0, 1.0], 1.0),
        point_light([0.0, 0.0, 0.0], 0.0, [1.0, 1.0, 1.0], 1.0),
        point_light([0.0, 0.0, 0.0], 1.0, [-1.0, 0.0, 0.0], 1.0),
        point_light([0.0, 0.0, 0.0], 1.0, [1.0, 1.0, 1.0], -0.5),
    ] {
        assert!(matches!(
            validate_deferred_scene(&[], view_proj, eye.to_array(), None, &[bad], 64, 64),
            Err(RenderError::InvalidLights(_))
        ));
    }

    // Invalid directional light inputs reuse validate_directional.
    for bad_directional in [
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ([f32::NAN, 0.0, -1.0], [1.0, 1.0, 1.0]),
        ([0.0, 0.0, -1.0], [-0.1, 1.0, 1.0]),
        ([0.0, 0.0, -1.0], [f32::INFINITY, 1.0, 1.0]),
    ] {
        assert!(matches!(
            validate_deferred_scene(
                &[],
                view_proj,
                eye.to_array(),
                Some(bad_directional),
                &[],
                64,
                64,
            ),
            Err(RenderError::InvalidLights(_))
        ));
    }
}

#[test]
fn deferred_validation_rejects_invalid_mesh_draw_and_material() {
    let (view_proj, eye) = camera();
    let mesh = quad_mesh(1.0);
    let ok_material = material([0.5, 0.5, 0.5], 0.8, 0.0);
    assert!(draw(&mesh, Mat4::IDENTITY, ok_material).validate().is_ok());

    // Empty draw mesh (MeshData::default()) is rejected.
    let empty_mesh = Arc::new(MeshData::default());
    assert!(matches!(
        draw(&empty_mesh, Mat4::IDENTITY, ok_material).validate(),
        Err(RenderError::InvalidMesh(_))
    ));

    // Mesh with an out-of-bounds index is rejected via validate_mesh.
    let mut bad_mesh = (*mesh).clone();
    bad_mesh.indices = vec![0, 1, 99];
    assert!(matches!(
        draw(&Arc::new(bad_mesh), Mat4::IDENTITY, ok_material).validate(),
        Err(RenderError::InvalidMesh(_))
    ));

    // Non-finite and non-invertible transforms are rejected.
    let nan_transform = Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0));
    assert!(matches!(
        draw(&mesh, nan_transform, ok_material).validate(),
        Err(RenderError::InvalidMesh(_))
    ));
    let singular_transform = Mat4::from_scale(Vec3::new(0.0, 1.0, 1.0));
    assert!(matches!(
        draw(&mesh, singular_transform, ok_material).validate(),
        Err(RenderError::InvalidMesh(_))
    ));

    // Non-finite material components are rejected.
    for bad_material in [
        material([f32::NAN, 0.5, 0.5], 0.5, 0.0),
        material([0.5, 0.5, f32::INFINITY], 0.5, 0.0),
        material([0.5, 0.5, 0.5], f32::NAN, 0.0),
        material([0.5, 0.5, 0.5], 0.5, f32::INFINITY),
    ] {
        assert!(matches!(
            bad_material.validate(),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    // Finite out-of-range material values are accepted and clamped at upload.
    let clamped_material = material([2.0, -1.0, 0.25], -3.0, 5.0);
    assert!(clamped_material.validate().is_ok());
    let clamped_draw = draw(&mesh, Mat4::IDENTITY, clamped_material);
    assert!(clamped_draw.validate().is_ok());
    assert!(
        validate_deferred_scene(
            &[clamped_draw],
            view_proj,
            eye.to_array(),
            Some(head_on_directional()),
            &[],
            64,
            64,
        )
        .is_ok()
    );
}

#[test]
fn deferred_validation_rejects_invalid_camera_and_size() {
    let (view_proj, eye) = camera();
    let nan_view_proj = Mat4::from_cols_array(&[f32::NAN; 16]);
    assert!(matches!(
        validate_deferred_scene(&[], nan_view_proj, eye.to_array(), None, &[], 64, 64),
        Err(RenderError::InvalidMesh(_))
    ));
    let singular_view_proj = Mat4::ZERO;
    assert!(matches!(
        validate_deferred_scene(&[], singular_view_proj, eye.to_array(), None, &[], 64, 64,),
        Err(RenderError::InvalidMesh(_))
    ));
    assert!(matches!(
        validate_deferred_scene(&[], view_proj, [0.0, f32::NAN, 0.0], None, &[], 64, 64,),
        Err(RenderError::InvalidMesh(_))
    ));

    assert!(matches!(
        validate_deferred_scene(&[], view_proj, eye.to_array(), None, &[], 0, 64),
        Err(RenderError::InvalidSize {
            width: 0,
            height: 64
        })
    ));
    assert!(matches!(
        validate_deferred_scene(&[], view_proj, eye.to_array(), None, &[], 64, 0),
        Err(RenderError::InvalidSize {
            width: 64,
            height: 0
        })
    ));
    assert!(matches!(
        validate_deferred_scene(&[], view_proj, eye.to_array(), None, &[], u32::MAX, 1,),
        Err(RenderError::InvalidSize { .. })
    ));
}

// ---------------------------------------------------------------------------
// GPU pixel proofs (adapter-gated; graceful skip without adapter)
// ---------------------------------------------------------------------------

#[test]
fn deferred_single_quad_directional_light_lit_grey() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let clear = deferred_clear(&gpu, view_proj, eye);
    let mesh = quad_mesh(1.5);
    let quad_material = material([0.5, 0.5, 0.5], 1.0, 0.0);
    let draws = [draw(&mesh, Mat4::IDENTITY, quad_material)];
    let image = render_with_retry(
        &gpu,
        &draws,
        view_proj,
        eye.to_array(),
        Some(head_on_directional()),
        &[],
        WIDTH,
        HEIGHT,
    )
    .expect("deferred single quad render");
    let center = image.pixel(32, 32).expect("centre pixel");
    let corner = image.pixel(0, 0).expect("corner pixel");
    let expected = expected_head_on(quad_material, Vec3::ONE);
    let non_clear = image.non_clear_pixel_count(clear);
    eprintln!(
        "deferred (a) single quad: centre={center:?} expected={expected:?} corner={corner:?} clear={clear:?} non_clear={non_clear}"
    );

    assert_eq!(corner, clear, "background must match the clear bytes");
    assert!(
        non_clear > (WIDTH * HEIGHT / 2) as usize,
        "quad should cover most of the frame, non_clear={non_clear}"
    );
    assert!(
        max_rgb(center) > 40,
        "lit grey quad should be clearly above black: {center:?}"
    );
    // Neutral grey stays neutral after sRGB encoding.
    assert!(
        i32::from(center[0].max(center[1]).max(center[2]))
            - i32::from(center[0].min(center[1]).min(center[2]))
            <= 3,
        "grey albedo must shade neutral: {center:?}"
    );
    for (channel, (actual, predicted)) in center[..3].iter().zip(expected.iter()).enumerate() {
        assert_channel_diff(
            *actual,
            *predicted,
            10,
            &format!("single quad channel {channel}"),
        );
    }
}

#[test]
fn deferred_depth_test_near_occludes_far_independent_of_order() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let clear = deferred_clear(&gpu, view_proj, eye);
    let near_material = material([0.9, 0.05, 0.05], 1.0, 0.0);
    let far_material = material([0.05, 0.9, 0.05], 1.0, 0.0);
    // Near quad is drawn FIRST and the far quad SECOND: without depth
    // testing the far (green) quad would overwrite the overlap centre.
    let near_mesh = quad_mesh(0.7);
    let far_mesh = quad_mesh(1.5);
    let near_draw = draw(
        &near_mesh,
        Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)),
        near_material,
    );
    let far_draw = draw(
        &far_mesh,
        Mat4::from_translation(Vec3::new(0.0, 0.0, -0.5)),
        far_material,
    );
    let draws = [near_draw, far_draw];
    let image = render_with_retry(
        &gpu,
        &draws,
        view_proj,
        eye.to_array(),
        Some(head_on_directional()),
        &[],
        WIDTH,
        HEIGHT,
    )
    .expect("deferred depth-test render");

    let center = image.pixel(32, 32).expect("centre pixel");
    let (far_x, far_y) = project_pixel(&view_proj, [1.2, 0.0, -0.5]);
    let far_only = image.pixel(far_x, far_y).expect("far-only pixel");
    let corner = image.pixel(0, 0).expect("corner pixel");
    let expected_near = expected_head_on(near_material, Vec3::ONE);
    let expected_far = expected_head_on(far_material, Vec3::ONE);
    let non_clear = image.non_clear_pixel_count(clear);
    eprintln!(
        "deferred (b) depth test: centre={center:?} expected_near={expected_near:?} far_only@{far_x},{far_y}={far_only:?} expected_far={expected_far:?} corner={corner:?} non_clear={non_clear}"
    );

    assert_eq!(corner, clear);
    // Overlap centre shows the near (red) material, not the later-drawn far quad.
    assert!(
        center[0] > center[1] + 40 && center[0] > center[2] + 40,
        "overlap centre must be red-dominant (near quad): {center:?}"
    );
    // Far-only region shows the far (green) material.
    assert!(
        far_only[1] > far_only[0] + 40 && far_only[1] > far_only[2] + 40,
        "far-only region must be green-dominant (far quad): {far_only:?}"
    );
    for (channel, (actual, predicted)) in center[..3].iter().zip(expected_near.iter()).enumerate() {
        assert_channel_diff(
            *actual,
            *predicted,
            10,
            &format!("near centre channel {channel}"),
        );
    }
    for (channel, (actual, predicted)) in far_only[..3].iter().zip(expected_far.iter()).enumerate()
    {
        assert_channel_diff(
            *actual,
            *predicted,
            10,
            &format!("far-only channel {channel}"),
        );
    }
    assert!(non_clear > (WIDTH * HEIGHT / 4) as usize);
}

#[test]
fn deferred_point_lights_and_per_draw_materials() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let clear = deferred_clear(&gpu, view_proj, eye);
    let mesh = quad_mesh(0.5);
    let left_material = material([0.85, 0.85, 0.85], 0.9, 0.0);
    let right_material = material([0.35, 0.35, 0.35], 0.9, 0.0);
    let left_draw = draw(
        &mesh,
        Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.0)),
        left_material,
    );
    let right_draw = draw(
        &mesh,
        Mat4::from_translation(Vec3::new(0.9, 0.0, 0.0)),
        right_material,
    );
    let draws = [left_draw, right_draw];
    let lights = [
        point_light([-0.9, 0.0, 1.0], 2.5, [1.0, 0.0, 0.0], 3.0),
        point_light([0.9, 0.0, 1.0], 2.5, [0.0, 1.0, 0.0], 3.0),
    ];
    let image = render_with_retry(
        &gpu,
        &draws,
        view_proj,
        eye.to_array(),
        None,
        &lights,
        WIDTH,
        HEIGHT,
    )
    .expect("deferred point-light render");

    let (left_x, left_y) = project_pixel(&view_proj, [-0.9, 0.0, 0.0]);
    let (right_x, right_y) = project_pixel(&view_proj, [0.9, 0.0, 0.0]);
    let left = image.pixel(left_x, left_y).expect("left centre pixel");
    let right = image.pixel(right_x, right_y).expect("right centre pixel");
    let corner = image.pixel(0, 0).expect("corner pixel");
    let non_clear = image.non_clear_pixel_count(clear);
    eprintln!(
        "deferred (c) point lights: left@{left_x},{left_y}={left:?} right@{right_x},{right_y}={right:?} corner={corner:?} non_clear={non_clear}"
    );

    assert_eq!(corner, clear);
    assert!(
        left[0] > left[1] + 40 && left[0] > left[2] + 40,
        "left quad must be red-dominant under the red point light: {left:?}"
    );
    assert!(
        right[1] > right[0] + 40 && right[1] > right[2] + 40,
        "right quad must be green-dominant under the green point light: {right:?}"
    );
    // Same geometry/lighting symmetry, different per-draw base_color:
    // 0.85 albedo (left) must be noticeably brighter than 0.35 (right).
    assert!(
        left[0] > right[1] + 15,
        "per-draw material albedo must change brightness: left={left:?} right={right:?}"
    );
    assert!(
        non_clear >= (WIDTH * HEIGHT / 8) as usize,
        "both quads should cover a visible area, non_clear={non_clear}"
    );
}

#[test]
fn deferred_metallic_vs_dielectric_directional_shading_differs() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let clear = deferred_clear(&gpu, view_proj, eye);
    let mesh = quad_mesh(1.5);
    let dielectric = material([0.8, 0.6, 0.4], 0.5, 0.0);
    let metallic = material([0.8, 0.6, 0.4], 0.5, 1.0);
    let dielectric_draws = [draw(&mesh, Mat4::IDENTITY, dielectric)];
    let metallic_draws = [draw(&mesh, Mat4::IDENTITY, metallic)];
    let dielectric_image = render_with_retry(
        &gpu,
        &dielectric_draws,
        view_proj,
        eye.to_array(),
        Some(head_on_directional()),
        &[],
        WIDTH,
        HEIGHT,
    )
    .expect("deferred dielectric render");
    let metallic_image = render_with_retry(
        &gpu,
        &metallic_draws,
        view_proj,
        eye.to_array(),
        Some(head_on_directional()),
        &[],
        WIDTH,
        HEIGHT,
    )
    .expect("deferred metallic render");
    let dielectric_center = dielectric_image.pixel(32, 32).expect("dielectric centre");
    let metallic_center = metallic_image.pixel(32, 32).expect("metallic centre");
    let dielectric_expected = expected_head_on(dielectric, Vec3::ONE);
    let metallic_expected = expected_head_on(metallic, Vec3::ONE);
    eprintln!(
        "deferred (d) metallic: dielectric={dielectric_center:?} expected={dielectric_expected:?} metallic={metallic_center:?} expected={metallic_expected:?} corner={:?}",
        dielectric_image.pixel(0, 0)
    );

    assert_eq!(dielectric_image.pixel(0, 0), Some(clear));
    assert_eq!(metallic_image.pixel(0, 0), Some(clear));
    for (name, center, expected) in [
        ("dielectric", dielectric_center, dielectric_expected),
        ("metallic", metallic_center, metallic_expected),
    ] {
        for (channel, (actual, predicted)) in center[..3].iter().zip(expected.iter()).enumerate() {
            assert_channel_diff(
                *actual,
                *predicted,
                10,
                &format!("{name} channel {channel}"),
            );
        }
    }
    let max_difference = (0..3)
        .map(|channel| {
            (i32::from(metallic_center[channel]) - i32::from(dielectric_center[channel]))
                .unsigned_abs()
        })
        .max()
        .unwrap_or(0);
    assert!(
        max_difference > 20,
        "metallic=1 and metallic=0 must shade differently: dielectric={dielectric_center:?} metallic={metallic_center:?} max_diff={max_difference}"
    );
}

#[test]
fn deferred_empty_draws_is_uniform_clear_color() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let image = render_with_retry(
        &gpu,
        &[],
        view_proj,
        eye.to_array(),
        None,
        &[],
        WIDTH,
        HEIGHT,
    )
    .expect("empty deferred render");
    let corner = image.pixel(0, 0).expect("corner pixel");
    let non_clear = image.non_clear_pixel_count(corner);
    let expected = [
        srgb_encode(CLEAR_COLOR.r),
        srgb_encode(CLEAR_COLOR.g),
        srgb_encode(CLEAR_COLOR.b),
        srgb_encode(CLEAR_COLOR.a),
    ];
    eprintln!(
        "deferred (e) empty: corner={corner:?} expected_clear={expected:?} non_clear={non_clear} total={}",
        WIDTH * HEIGHT
    );

    assert_eq!(non_clear, 0, "every pixel must equal the clear pixel");
    assert_eq!(corner[3], 255, "clear alpha must be opaque");
    for (channel, (actual, predicted)) in corner[..3].iter().zip(expected.iter()).enumerate() {
        assert_channel_diff(
            *actual,
            *predicted,
            2,
            &format!("clear color channel {channel}"),
        );
    }
    assert!(corner[2] > corner[1] && corner[1] > corner[0]);
}

#[test]
fn deferred_render_is_deterministic() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let mesh = quad_mesh(0.7);
    let draws = [
        draw(
            &mesh,
            Mat4::from_translation(Vec3::new(-0.4, 0.0, 0.3)),
            material([0.8, 0.2, 0.2], 0.4, 0.0),
        ),
        draw(
            &mesh,
            Mat4::from_translation(Vec3::new(0.4, 0.0, -0.3)),
            material([0.2, 0.8, 0.2], 0.7, 1.0),
        ),
    ];
    let lights = [
        point_light([-0.5, 0.2, 1.5], 3.0, [1.0, 0.8, 0.6], 2.0),
        point_light([0.5, -0.2, 1.0], 3.0, [0.4, 0.6, 1.0], 1.5),
    ];
    let first = render_with_retry(
        &gpu,
        &draws,
        view_proj,
        eye.to_array(),
        Some(head_on_directional()),
        &lights,
        WIDTH,
        HEIGHT,
    )
    .expect("first deterministic deferred render");
    let second = render_with_retry(
        &gpu,
        &draws,
        view_proj,
        eye.to_array(),
        Some(head_on_directional()),
        &lights,
        WIDTH,
        HEIGHT,
    )
    .expect("second deterministic deferred render");
    eprintln!(
        "deferred (f) determinism: centre={:?} corner={:?} bytes_equal={}",
        first.pixel(32, 32),
        first.pixel(0, 0),
        first == second
    );
    assert_eq!(
        first, second,
        "two identical deferred renders must be byte-identical"
    );
}
