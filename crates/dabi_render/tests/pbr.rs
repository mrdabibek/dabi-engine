//! Integration tests for the metallic-roughness PBR renderer
//! (`PbrRenderer` / `PbrMaterial` / `PbrMeshDraw`, non-skinned v1).
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, each test prints a skip message
//! and returns. Any other device-request error is a real failure.
//! Non-GPU logic (vertex building, material clamp/reject, fallback
//! detection with injected bad WGSL) is additionally covered by the
//! unit tests in `src/lib.rs`.
//!
//! Colour note: the PBR fragment stage multiplies linear radiance
//! by the per-material exposure and applies an ACES filmic
//! tonemapping approximation (`aces_filmic` in `PBR_WGSL`) before
//! writing into an `Rgba8UnormSrgb` target, which sRGB-encodes on
//! write (the lambert/sprite paths write linear values directly).
//! Pinned pixel ranges below were measured on the test host
//! (adapter named in the `eprintln!` evidence) — ranges are
//! deliberately wider than the measured values to absorb small
//! driver rounding differences, while still proving the lighting
//! terms actually differ between materials.

#![forbid(unsafe_code)]

use dabi_asset_types::MeshData;
use dabi_math::Mat4;
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    OffscreenRenderer, PbrMaterial, PbrMeshDraw, PbrRenderer, RenderError, SpriteTexture,
};

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU PBR test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Front-facing triangle in the `z = 0` plane (normal `+Z` toward a
/// camera on `+Z`), no UVs — the same synthetic triangle as the
/// lambert/golden tests, so the lambert comparison uses identical
/// geometry.
fn triangle_mesh() -> MeshData {
    MeshData {
        name: "pbr test triangle".to_owned(),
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

/// XY quad spanning NDC `-0.8..=0.8` with full-range UVs: top-left
/// `(0, 0)`, top-right `(1, 0)`, bottom-right `(1, 1)`, bottom-left
/// `(0, 1)` (y-up positions, matching the sprite texture convention
/// where row 0 / `v = 0` is the top row).
fn quad_mesh() -> MeshData {
    MeshData {
        name: "pbr test quad".to_owned(),
        positions: vec![
            [-0.8, 0.8, 0.0],
            [0.8, 0.8, 0.0],
            [0.8, -0.8, 0.0],
            [-0.8, -0.8, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        bounds_min: [-0.8, -0.8, 0.0],
        bounds_max: [0.8, 0.8, 0.0],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

/// Identity transforms with the camera on `+Z` at distance 5 (so the
/// centre of a front-facing triangle sees `V` ≈ `+Z`).
fn pbr_draw<'a>(mesh: &'a MeshData, material: &'a PbrMaterial<'a>) -> PbrMeshDraw<'a> {
    PbrMeshDraw {
        mesh,
        mvp: Mat4::IDENTITY,
        model: Mat4::IDENTITY,
        normal_matrix: Mat4::IDENTITY,
        camera_position: [0.0, 0.0, 5.0],
        material,
    }
}

fn white_material(
    metallic: f32,
    roughness: f32,
    texture: Option<&SpriteTexture>,
) -> PbrMaterial<'_> {
    white_material_with_exposure(metallic, roughness, texture, 1.0)
}

fn white_material_with_exposure(
    metallic: f32,
    roughness: f32,
    texture: Option<&SpriteTexture>,
    exposure: f32,
) -> PbrMaterial<'_> {
    PbrMaterial {
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        metallic,
        roughness,
        exposure,
        texture,
    }
}

/// The exact clear bytes, learned from an empty PBR batch render.
fn clear_pixel(renderer: &PbrRenderer) -> [u8; 4] {
    let image = renderer
        .render_meshes_pbr_offscreen(&[], 64, 64)
        .expect("empty PBR batch render");
    assert_eq!(
        image.non_clear_pixel_count(image.pixel(0, 0).expect("clear pixel")),
        0,
        "empty PBR batch must be pure clear"
    );
    image.pixel(0, 0).expect("clear pixel (0, 0)")
}

fn max_rgb(pixel: [u8; 4]) -> u8 {
    pixel[0].max(pixel[1]).max(pixel[2])
}

#[test]
fn white_ceramic_differs_from_lambert_and_clear() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    assert!(
        !renderer.fallback_active(),
        "real PBR WGSL must not fall back to magenta"
    );
    assert!(
        !renderer.diagnostics().has_errors(),
        "real PBR WGSL must have no error diagnostics: {:?}",
        renderer.diagnostics()
    );
    let clear = clear_pixel(&renderer);

    let mesh = triangle_mesh();
    let ceramic = white_material(0.0, 0.9, None);
    let pbr = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &ceramic)], 64, 64)
        .expect("white ceramic PBR render");
    let pbr_center = pbr.pixel(32, 32).expect("PBR centre pixel");

    // Same geometry/material colour through the lambert path.
    let lambert_renderer = OffscreenRenderer::new(&gpu);
    let lambert = lambert_renderer
        .render_mesh(&mesh, Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 64, 64)
        .expect("lambert render of same triangle");
    let lambert_center = lambert.pixel(32, 32).expect("lambert centre pixel");

    eprintln!(
        "measured ceramic centre: pbr={pbr_center:?} lambert={lambert_center:?} clear={clear:?}"
    );
    assert_ne!(pbr_center, clear, "PBR ceramic centre must be drawn");
    assert_eq!(
        pbr.pixel(0, 0).expect("corner pixel"),
        clear,
        "corner pixel must stay clear"
    );
    assert!(
        pbr.non_clear_pixel_count(clear) > 0,
        "PBR ceramic must cover some pixels"
    );
    assert_ne!(
        pbr_center, lambert_center,
        "PBR and lambert centres must differ for identical white material/geometry \
         (pbr {pbr_center:?} vs lambert {lambert_center:?})"
    );
    // Measured on NVIDIA GeForce RTX 3070 Laptop GPU (Vulkan),
    // 2026-12-11 (gradient-environment IBL slice): PBR ceramic
    // centre [206, 206, 208, 255] — diffuse IBL adds the horizon
    // sky (0.935, 0.968, 1.045) * albedo / (2π) ≈ 0.16 linear on
    // top of the direct+hemisphere ~0.34, and ACES+sRGB lands at
    // 206 (pre-IBL with ACES it was 184). Lambert centre is
    // unchanged at [206, 206, 206, 255]. The two paths now
    // coincide in the red/green channels and differ only in the
    // blue channel (208 vs 206 — the sky's blue tint surviving
    // the ACES matrices), so the ranges overlap almost completely
    // and the exact-pixel `assert_ne` above carries the
    // separation; it is kept honest by the measured blue delta.
    for channel in 0..3 {
        assert!(
            (186..=226).contains(&pbr_center[channel]),
            "PBR ceramic channel {channel} must be in the measured range around 206, got {pbr_center:?}"
        );
        assert!(
            (185..=225).contains(&lambert_center[channel]),
            "lambert channel {channel} must be in the measured range around 206, got {lambert_center:?}"
        );
    }
}

#[test]
fn metallic_mirror_differs_from_dielectric_same_setup() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    let mesh = triangle_mesh();

    let dielectric = white_material(0.0, 0.15, None);
    let dielectric_image = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &dielectric)], 64, 64)
        .expect("dielectric render");
    let dielectric_center = dielectric_image.pixel(32, 32).expect("dielectric centre");

    let metallic = white_material(1.0, 0.15, None);
    let metallic_image = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &metallic)], 64, 64)
        .expect("metallic render");
    let metallic_center = metallic_image.pixel(32, 32).expect("metallic centre");

    eprintln!(
        "measured metal-vs-dielectric centre: metallic={metallic_center:?} (max {}) \
         dielectric={dielectric_center:?} (max {})",
        max_rgb(metallic_center),
        max_rgb(dielectric_center)
    );
    assert_ne!(
        metallic_center, dielectric_center,
        "metallic and dielectric centres must differ at identical roughness/geometry"
    );
    assert_ne!(
        max_rgb(metallic_center),
        max_rgb(dielectric_center),
        "metallic and dielectric max channels must differ"
    );
    // Measured on NVIDIA GeForce RTX 3070 Laptop GPU (Vulkan),
    // 2026-12-11 (gradient-environment IBL slice): metallic
    // (roughness 0.15) centre [227, 228, 230, 255] — pre-IBL this
    // was [1, 1, 1] (the narrow GGX lobe misses the half-vector
    // at this camera and diffuse-less metal had no ambient term).
    // Now the reflection vector at the centre is +Z (the
    // horizon), so specular IBL samples the horizon sky
    // (0.935, 0.968, 1.045) with F0 = 1 (white metal), Fresnel
    // ≈ 1 at NdotV ≈ 1, and the roughness factor
    // (1 - 0.7*0.15) = 0.895: lo ≈ (0.84, 0.87, 0.94) linear,
    // ACES+sRGB → 227..230. Dielectric centre [207, 208, 209,
    // 255]: direct+hemisphere plus diffuse IBL
    // (horizon * albedo / (2π) ≈ 0.16) and a small specular IBL
    // (F0 = 0.04). Ranges are the measured values ±20.
    assert!(
        max_rgb(metallic_center) > 40,
        "metallic centre must be clearly visible with env IBL (measured max 230, pre-IBL 1), got {metallic_center:?}"
    );
    for (channel, (lo, hi)) in [(207, 247), (208, 248), (210, 250)].iter().enumerate() {
        assert!(
            (*lo..=*hi).contains(&metallic_center[channel]),
            "metallic channel {channel} must be in the measured range around {}±20, got {metallic_center:?}",
            (lo + hi) / 2
        );
    }
    for (channel, (lo, hi)) in [(187, 227), (188, 228), (189, 229)].iter().enumerate() {
        assert!(
            (*lo..=*hi).contains(&dielectric_center[channel]),
            "dielectric channel {channel} must be in the measured range around {}±20, got {dielectric_center:?}",
            (lo + hi) / 2
        );
    }
    // With IBL the metal (pure env reflection, lo ≈ 0.9 linear)
    // now renders *brighter* than the same-roughness dielectric
    // (lo ≈ 0.5 linear): the ordering flipped from the pre-IBL
    // gap (dielectric 183 vs metal 1).
    assert!(
        max_rgb(metallic_center) > max_rgb(dielectric_center),
        "metallic centre must exceed dielectric centre with env IBL (measured 230 vs 209), got metallic {metallic_center:?} dielectric {dielectric_center:?}"
    );
}

#[test]
fn checker_texture_quadrants_tint_by_lighting() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    // 2x2 texture, row 0 (v=0, top): red | green; row 1: blue | white.
    let rgba: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let texture = SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 2, 2, &rgba)
        .expect("2x2 quadrant texture");
    let mesh = quad_mesh();
    let material = white_material(0.0, 0.9, Some(&texture));
    let image = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &material)], 64, 64)
        .expect("textured quad render");

    // Quad spans pixels ~6..58; quadrant centres are near (19, 19),
    // (45, 19), (19, 45), (45, 45). Lighting scales every channel by
    // the same ~1/3 factor (dielectric, flat +Z normal), so the
    // dominant channel of each coloured quadrant must stand out.
    let top_left = image.pixel(19, 19).expect("top-left quadrant pixel");
    let top_right = image.pixel(45, 19).expect("top-right quadrant pixel");
    let bottom_left = image.pixel(19, 45).expect("bottom-left quadrant pixel");
    let bottom_right = image.pixel(45, 45).expect("bottom-right quadrant pixel");
    eprintln!(
        "measured quadrants: TL(red)={top_left:?} TR(green)={top_right:?} \
         BL(blue)={bottom_left:?} BR(white)={bottom_right:?}"
    );
    // Measured on NVIDIA GeForce RTX 3070 Laptop GPU (Vulkan),
    // 2026-12-11 (gradient-environment IBL slice): TL
    // [214, 40, 46], TR [107, 207, 77], BL [31, 36, 205], BR
    // [206, 206, 208] (alpha 255; pre-IBL dominants were ≈184
    // and TL green / BL red landed at exactly 0). Diffuse IBL
    // adds the horizon sky tinted by each quadrant's albedo
    // (≈ +0.16 linear on the dominant channel) and specular IBL
    // adds `env * 0.04 * (1 - 0.7*0.9)` ≈ 0.014 linear to every
    // channel, lifting dominants to the ceramic level above and
    // the off-channels with it; the ACES matrices still mix
    // channels (TR red leaks highest, to 107, from the strong
    // green). Bounds below are the measured values with
    // driver-rounding room; the > 60 dominance margins are
    // unchanged and still hold with a wide gap.
    assert!(
        (194..=234).contains(&top_left[0])
            && top_left[1] < 75
            && top_left[2] < 75
            && top_left[0] > top_left[1] + 60
            && top_left[0] > top_left[2] + 60,
        "top-left quadrant must be red-dominant (measured [214, 40, 46]), got {top_left:?}"
    );
    assert!(
        (187..=227).contains(&top_right[1])
            && top_right[0] < 140
            && top_right[2] < 100
            && top_right[1] > top_right[0] + 60
            && top_right[1] > top_right[2] + 60,
        "top-right quadrant must be green-dominant (measured [107, 207, 77]), got {top_right:?}"
    );
    assert!(
        (185..=225).contains(&bottom_left[2])
            && bottom_left[0] < 75
            && bottom_left[1] < 75
            && bottom_left[2] > bottom_left[0] + 60
            && bottom_left[2] > bottom_left[1] + 60,
        "bottom-left quadrant must be blue-dominant (measured [31, 36, 205]), got {bottom_left:?}"
    );
    assert!(
        (186..=226).contains(&bottom_right[0])
            && (186..=226).contains(&bottom_right[1])
            && (186..=228).contains(&bottom_right[2])
            && max_rgb(bottom_right) < min_rgb(bottom_right) + 25,
        "bottom-right (white) quadrant must be bright and near-neutral (measured [206, 206, 208]), got {bottom_right:?}"
    );
}

fn min_rgb(pixel: [u8; 4]) -> u8 {
    pixel[0].min(pixel[1]).min(pixel[2])
}

#[test]
fn texture_without_uvs_is_ignored_factor_only() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    // Solid red texture on a UV-less mesh: per the documented
    // decision, sampling requires mesh UVs, so the render must match
    // the untextured white ceramic exactly (same shader path with
    // use_texture = 0; only the bound-but-unsampled texture differs).
    let texture = SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 1, 1, &[255, 0, 0, 255])
        .expect("1x1 red texture");
    let mesh = triangle_mesh();
    let untextured = white_material(0.0, 0.9, None);
    let textured = white_material(0.0, 0.9, Some(&texture));
    let plain = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &untextured)], 64, 64)
        .expect("untextured ceramic render");
    let with_texture = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &textured)], 64, 64)
        .expect("textured-but-uvless ceramic render");
    eprintln!(
        "measured uvless textured centre: {:?} vs untextured {:?}",
        with_texture.pixel(32, 32),
        plain.pixel(32, 32)
    );
    assert_eq!(
        with_texture.rgba, plain.rgba,
        "a texture on a mesh without UVs must not be sampled (factor-only shading)"
    );
}

#[test]
fn roughness_out_of_range_clamps_and_non_finite_rejected() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    let clear = clear_pixel(&renderer);
    let mesh = triangle_mesh();

    // roughness 2.0 clamps to 1.0: byte-identical to roughness 1.0.
    // (Tonemapping does not break this identity: both draws feed
    // the identical clamped value through the identical ACES
    // curve, so their tonemapped outputs stay byte-identical.)
    let clamped = white_material(0.0, 2.0, None);
    let clamped_image = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &clamped)], 64, 64)
        .expect("roughness 2.0 must clamp and render");
    let full_rough = white_material(0.0, 1.0, None);
    let full_image = renderer
        .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &full_rough)], 64, 64)
        .expect("roughness 1.0 render");
    eprintln!(
        "measured clamped centre: {:?} vs roughness-1.0 centre: {:?}",
        clamped_image.pixel(32, 32),
        full_image.pixel(32, 32)
    );
    assert_ne!(
        clamped_image.pixel(32, 32).expect("clamped centre"),
        clear,
        "clamped-roughness render must draw"
    );
    assert_eq!(
        clamped_image.rgba, full_image.rgba,
        "roughness 2.0 must clamp to 1.0 (byte-identical render)"
    );

    // Non-finite metallic/roughness: rejected before recording.
    for (metallic, roughness, what) in [
        (f32::NAN, 0.5, "NaN metallic"),
        (0.5, f32::NAN, "NaN roughness"),
        (f32::INFINITY, 0.5, "infinite metallic"),
        (0.5, f32::INFINITY, "infinite roughness"),
    ] {
        let bad = white_material(metallic, roughness, None);
        let result = renderer.render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &bad)], 64, 64);
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "{what} must be InvalidMesh, got {result:?}"
        );
    }

    // Invalid exposure (negative / non-finite): rejected before
    // recording, mirroring the metallic/roughness precedent.
    // (Exposure 0.0 is allowed and renders black — covered by
    // `exposure_orders_and_compresses_highlights`.)
    for (exposure, what) in [
        (-1.0, "negative exposure"),
        (f32::NAN, "NaN exposure"),
        (f32::INFINITY, "infinite exposure"),
    ] {
        let bad = white_material_with_exposure(0.0, 0.9, None, exposure);
        let result = renderer.render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &bad)], 64, 64);
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "{what} must be InvalidMesh, got {result:?}"
        );
    }

    // Zero size mirrors the other offscreen paths.
    let ok = white_material(0.0, 0.9, None);
    let result = renderer.render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &ok)], 0, 64);
    assert!(matches!(result, Err(RenderError::InvalidSize { .. })));
}

#[test]
fn exposure_orders_and_compresses_highlights() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    let mesh = triangle_mesh();

    // Exposure is applied to linear radiance *before* ACES, so the
    // centre channel must rise monotonically with exposure, the
    // ACES shoulder must keep a heavily overexposed white below
    // saturation, and exposure 0 must be exactly black
    // (ACES(0) = 0 through both matrices).
    // Measured on NVIDIA GeForce RTX 3070 Laptop GPU (Vulkan),
    // 2026-12-11 (gradient-environment IBL slice; IBL is part of
    // the linear sum, so exposure scaling/tonemapping semantics
    // are unchanged — the whole ladder just sits ~22 higher):
    // centres 0.0=[0,0,0], 0.25=[115,116,117], 1.0=[206,206,208],
    // 2.0=[232,232,233], 8.0=[252,252,252].
    let centre_at = |exposure: f32| {
        let material = white_material_with_exposure(0.0, 0.9, None, exposure);
        let image = renderer
            .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &material)], 64, 64)
            .expect("exposure render must succeed");
        image.pixel(32, 32).expect("centre pixel")
    };
    let at_025 = centre_at(0.25);
    let at_1 = centre_at(1.0);
    let at_2 = centre_at(2.0);
    let at_8 = centre_at(8.0);
    let at_0 = centre_at(0.0);
    eprintln!(
        "measured exposure centres: 0.0={at_0:?} 0.25={at_025:?} 1.0={at_1:?} 2.0={at_2:?} 8.0={at_8:?}"
    );

    for channel in 0..3 {
        assert!(
            at_025[channel] < at_1[channel],
            "exposure 0.25 channel {channel} must be darker than 1.0: {at_025:?} vs {at_1:?}"
        );
        assert!(
            at_1[channel] < at_2[channel],
            "exposure 1.0 channel {channel} must be darker than 2.0: {at_1:?} vs {at_2:?}"
        );
        assert!(
            at_2[channel] < at_8[channel],
            "exposure 2.0 channel {channel} must be darker than 8.0: {at_2:?} vs {at_8:?}"
        );
        // ACES shoulder: at exposure 8 the white ceramic
        // (~0.50 linear incl. IBL * 8 ≈ 4.0 linear in) maps to
        // ~0.97 display-linear, so its sRGB byte stays below 255
        // instead of clipping like the pre-tonemapping path.
        assert!(
            at_8[channel] <= 254,
            "exposure 8.0 channel {channel} must stay below saturation (<= 254), got {at_8:?}"
        );
    }
    assert_eq!(
        at_0,
        [0, 0, 0, 255],
        "exposure 0.0 must render an exactly black centre (ACES(0) = 0)"
    );
}

#[test]
fn env_intensity_scales_metal_and_zero_restores_pre_ibl_black() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let mut renderer = PbrRenderer::new(gpu.device(), gpu.queue());
    assert_eq!(
        renderer.env_intensity(),
        1.0,
        "default env intensity must be 1.0"
    );
    let mesh = triangle_mesh();
    let metallic = white_material(1.0, 0.15, None);
    let centre = |renderer: &PbrRenderer| {
        renderer
            .render_meshes_pbr_offscreen(&[pbr_draw(&mesh, &metallic)], 64, 64)
            .expect("metal render")
            .pixel(32, 32)
            .expect("metal centre pixel")
    };
    let channel_sum =
        |pixel: [u8; 4]| u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2]);

    // Default intensity 1.0: bright horizon reflection (measured
    // [227, 228, 230] on the RTX 3070 Laptop GPU, 2026-12-11).
    let at_one = centre(&renderer);

    // Intensity 0.0: IBL contributes exactly nothing, restoring
    // the pre-IBL direct-only look — the narrow GGX lobe misses
    // at this camera, so the metal centre is near-black again
    // (measured [1, 1, 1], the same byte values as before IBL).
    renderer.set_env_intensity(0.0);
    assert_eq!(renderer.env_intensity(), 0.0);
    let at_zero = centre(&renderer);
    eprintln!("measured metal centres: env1={at_one:?} env0={at_zero:?}");
    assert!(
        max_rgb(at_zero) <= 5,
        "metal centre at env_intensity 0 must be near-black (measured 1), got {at_zero:?}"
    );

    // Intensity 2.0 strictly brightens every channel sum vs 1.0.
    renderer.set_env_intensity(2.0);
    let at_two = centre(&renderer);
    eprintln!("measured metal centre at env2: {at_two:?}");
    assert!(
        channel_sum(at_two) > channel_sum(at_one),
        "metal centre at env_intensity 2.0 must be brighter than at 1.0: {at_two:?} vs {at_one:?}"
    );
    assert!(
        max_rgb(at_one) > 40,
        "metal centre at env_intensity 1.0 must be clearly visible (measured 230), got {at_one:?}"
    );

    // Invalid values (negative / non-finite) are ignored: the
    // stored intensity and therefore the render are unchanged.
    for bad in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        renderer.set_env_intensity(bad);
        assert_eq!(
            renderer.env_intensity(),
            2.0,
            "set_env_intensity({bad}) must be ignored"
        );
    }
    assert_eq!(
        centre(&renderer),
        at_two,
        "ignored set_env_intensity calls must not change the render"
    );

    // Restoring 1.0 reproduces the default render byte-for-byte.
    renderer.set_env_intensity(1.0);
    assert_eq!(
        centre(&renderer),
        at_one,
        "env_intensity 1.0 must reproduce the default render exactly"
    );
}
