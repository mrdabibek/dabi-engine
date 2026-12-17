//! Integration tests for clustered Forward+ multi-light PBR rendering.
//!
//! GPU-less CI safety: when `dabi_platform::request_headless_device`
//! returns `PlatformError::NoAdapter`, each GPU test prints a skip
//! message and returns (mirroring `pbr.rs` / `sprites.rs`); any other
//! device-request error is a real failure. The entire cluster-grid
//! builder, validation, culling-equivalence, determinism, and cap suite
//! is pure CPU and always runs without an adapter.
//!
//! Colour note: the clustered fragment shader uses the same
//! Cook-Torrance BRDF and ACES filmic fitted approximation as
//! `PBR_WGSL`, then writes to `Rgba8UnormSrgb` (sRGB-encoded on
//! write). The material is fixed to a white dielectric
//! (`metallic 0.0`, `roughness 0.9`, `exposure 1.0`), there is no
//! ambient/IBL term, and a single red point light with intensity
//! `2.0` therefore lands well inside the red-dominant byte range
//! asserted below (measured values are printed by each GPU test).

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use dabi_asset_types::MeshData;
use dabi_math::{Mat4, Transform3, Vec3, perspective_rh};
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    CLUSTER_FAR, CLUSTER_NEAR, CLUSTERED_PBR_WGSL, ClusterConfig, ClusteredGridHeader,
    GpuPointLight, MAX_CLUSTER_LIGHT_REFS, MAX_CLUSTERED_POINT_LIGHTS, PointLight, RenderError,
    build_clusters, render_clustered_pbr_offscreen, validate_point_lights,
};

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU clustered PBR test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Camera at `(0, 0, 5)` looking at the origin, 45 degree vertical FOV,
/// near/far matching the fixed cluster depth range (`0.1..100`).
fn camera() -> (Mat4, Vec3) {
    let eye = Vec3::new(0.0, 0.0, 5.0);
    let view = Transform3::looking_at(eye, Vec3::ZERO, Vec3::Y)
        .to_matrix()
        .inverse();
    let proj = perspective_rh(45.0_f32.to_radians(), 1.0, CLUSTER_NEAR, CLUSTER_FAR);
    (proj * view, eye)
}

/// Front-facing world-space quad in the `z = 0` plane (half-extent
/// `1.5`, normals `+Z` toward the camera at `+Z`), no UVs.
fn quad_mesh() -> MeshData {
    MeshData {
        name: "clustered test quad".to_owned(),
        positions: vec![
            [-1.5, -1.5, 0.0],
            [1.5, -1.5, 0.0],
            [1.5, 1.5, 0.0],
            [-1.5, 1.5, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        bounds_min: [-1.5, -1.5, 0.0],
        bounds_max: [1.5, 1.5, 0.0],
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

/// Projects a world point to a pixel in a `width`x`height` image under
/// `view_proj` (NDC y-up -> pixel row 0 at the top).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn project_pixel(view_proj: &Mat4, point: [f32; 3], width: u32, height: u32) -> (u32, u32) {
    let clip = *view_proj * Vec3::from_array(point).extend(1.0);
    assert!(clip.w > 0.0, "sample point {point:?} must be in front");
    let ndc = clip.truncate() / clip.w;
    let x = (((ndc.x * 0.5 + 0.5) * width as f32).clamp(0.0, (width - 1) as f32)) as u32;
    let y = (((0.5 - ndc.y * 0.5) * height as f32).clamp(0.0, (height - 1) as f32)) as u32;
    (x, y)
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
    point_light([0.0, 0.0, 0.5], 1.0, [1.0, 1.0, 1.0], 1.0)
}

/// The clear bytes of the clustered offscreen target, learned from an
/// empty-mesh render with no lights/directional light.
fn clustered_clear(gpu: &GpuDevice, view_proj: Mat4, eye: Vec3) -> [u8; 4] {
    let image = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &MeshData::default(),
        view_proj,
        eye.to_array(),
        &[],
        None,
        64,
        64,
    )
    .expect("empty clustered render");
    let clear = image.pixel(0, 0).expect("clear pixel (0, 0)");
    assert_eq!(
        image.non_clear_pixel_count(clear),
        0,
        "empty mesh must be pure clear"
    );
    clear
}

fn max_rgb(pixel: [u8; 4]) -> u8 {
    pixel[0].max(pixel[1]).max(pixel[2])
}

fn total_cluster_refs(grid: &dabi_render::ClusteredLightGrid) -> usize {
    grid.clusters
        .iter()
        .map(|cluster| usize::try_from(cluster.count).expect("count fits usize"))
        .sum()
}

// ---------------------------------------------------------------------------
// Pure CPU tests (always run, no GPU required)
// ---------------------------------------------------------------------------

#[test]
fn gpu_types_and_wgsl_declare_expected_layout() {
    assert_eq!(core::mem::size_of::<GpuPointLight>(), 32);
    assert_eq!(core::mem::size_of::<dabi_render::ClusterRefRange>(), 8);
    assert_eq!(MAX_CLUSTERED_POINT_LIGHTS, 64);
    assert_eq!(ClusterConfig::DEFAULT.tiles_x, 16);
    assert_eq!(ClusterConfig::DEFAULT.tiles_y, 9);
    assert_eq!(ClusterConfig::DEFAULT.slices_z, 24);
    // The shader declares the uniform + three read-only storage
    // buffers with the documented layouts and matches the CPU
    // cluster/tile/slice formulas.
    assert!(CLUSTERED_PBR_WGSL.contains("@binding(0) var<uniform> uniforms: Uniforms;"));
    assert!(
        CLUSTERED_PBR_WGSL
            .contains("@binding(1) var<storage, read> cluster_meta: array<vec2<u32>>;")
    );
    assert!(
        CLUSTERED_PBR_WGSL.contains("@binding(2) var<storage, read> light_indices: array<u32>;")
    );
    assert!(
        CLUSTERED_PBR_WGSL.contains("@binding(3) var<storage, read> light_data: array<vec4<f32>>;")
    );
    assert!(
        CLUSTERED_PBR_WGSL
            .contains("let cluster_index = (slice_z * dims.y + tile_y) * dims.x + tile_x;")
    );
    assert!(CLUSTERED_PBR_WGSL.contains(
        "let slice_f = floor(log(depth) * uniforms.cluster_log.x + uniforms.cluster_log.y);"
    ));
    assert!(CLUSTERED_PBR_WGSL.contains(
        "let tile_x_f = floor(input.position.x * f32(dims.x) / uniforms.cluster_screen.x);"
    ));
    assert!(
        CLUSTERED_PBR_WGSL.contains("(uniforms.cluster_screen.y - input.position.y) * f32(dims.y)")
    );
    assert!(CLUSTERED_PBR_WGSL.contains("* falloff * falloff"));
    assert!(CLUSTERED_PBR_WGSL.contains("return vec4<f32>(mapped, 1.0);"));
}

#[test]
fn default_config_header_and_slice_formula_are_deterministic() {
    let (view_proj, eye) = camera();
    let config = ClusterConfig::DEFAULT;
    assert_eq!(config, ClusterConfig::default());
    assert_eq!(config.validate().expect("default config valid"), 3456);

    let grid = build_clusters(&[], &view_proj, eye, 64, 64, &config).expect("empty grid");
    let header = grid.header;
    assert_eq!(header.tiles_x, 16);
    assert_eq!(header.tiles_y, 9);
    assert_eq!(header.slices_z, 24);
    assert_eq!(header.width, 64);
    assert_eq!(header.height, 64);
    assert_eq!(header.near, CLUSTER_NEAR);
    assert_eq!(header.far, CLUSTER_FAR);
    assert_eq!(header.camera_pos, eye.to_array());
    assert_eq!(grid.clusters.len(), 16 * 9 * 24);
    assert_eq!(grid.light_indices.len(), 0);
    assert_eq!(grid.light_data.len(), 0);
    assert!(grid.clusters.iter().all(|c| c.count == 0 && c.offset == 0));
    assert_eq!(
        grid.stats(),
        dabi_render::ClusteredGridStats {
            cluster_count: 16 * 9 * 24,
            total_references: 0,
            max_references_per_cluster: 0,
            lights_culled: 0,
        }
    );

    // Shared log-slice constants and formula.
    let expected_scale = 24.0_f32 / (CLUSTER_FAR / CLUSTER_NEAR).ln();
    let expected_bias = -expected_scale * CLUSTER_NEAR.ln();
    assert!((header.slice_scale - expected_scale).abs() < 1e-6);
    assert!((header.slice_bias - expected_bias).abs() < 1e-6);
    assert_eq!(header.slice_for_depth(CLUSTER_NEAR), 0);
    assert_eq!(header.slice_for_depth(0.0), 0);
    assert_eq!(header.slice_for_depth(-5.0), 0);
    assert_eq!(header.slice_for_depth(CLUSTER_FAR), header.slices_z - 1);
    assert_eq!(header.slice_for_depth(1e9), header.slices_z - 1);

    // Monotonic across the depth range; geometric slice boundaries
    // follow near * (far/near)^(k / slices).
    let mut previous = 0_u32;
    for step in 0..=200 {
        #[allow(clippy::cast_precision_loss)]
        let depth = CLUSTER_NEAR * (CLUSTER_FAR / CLUSTER_NEAR).powf(step as f32 / 200.0);
        let slice = header.slice_for_depth(depth.min(CLUSTER_FAR));
        assert!(slice >= previous, "slice must be monotonic");
        assert!(slice < header.slices_z);
        previous = slice;
    }
    for k in 1..header.slices_z {
        #[allow(clippy::cast_precision_loss)]
        let exponent = k as f32 / header.slices_z as f32;
        let boundary = CLUSTER_NEAR * (CLUSTER_FAR / CLUSTER_NEAR).powf(exponent);
        let below = header.slice_for_depth(boundary * 0.999);
        let above = header.slice_for_depth(boundary * 1.001);
        assert_eq!(below, k - 1, "just below boundary {k}");
        assert_eq!(above, k, "just above boundary {k}");
    }

    // Header cluster index matches slice-major layout.
    assert_eq!(header.cluster_index(0, 0, 0), Some(0));
    assert_eq!(header.cluster_index(1, 0, 0), Some(1));
    assert_eq!(header.cluster_index(0, 1, 0), Some(16));
    assert_eq!(header.cluster_index(0, 0, 1), Some(16 * 9));
    assert_eq!(header.cluster_index(15, 8, 23), Some(16 * 9 * 24 - 1));
    assert_eq!(header.cluster_index(16, 0, 0), None);
    assert_eq!(header.cluster_index(0, 9, 0), None);
    assert_eq!(header.cluster_index(0, 0, 24), None);
    assert!(grid.cluster_light_indices(0, 0, 0).is_some());
    assert_eq!(grid.cluster_light_indices(16, 0, 0), None);
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn cpu_tile_mapping_matches_shader_pixel_formula_at_pixel_centers() {
    let (view_proj, eye) = camera();
    let width = 160_u32;
    let height = 90_u32;
    let grid =
        build_clusters(&[], &view_proj, eye, width, height, &ClusterConfig::DEFAULT).unwrap();
    let header = grid.header;
    for py in 0..height {
        for px in 0..width {
            // CPU maps NDC -> tile: floor((ndc * 0.5 + 0.5) * tiles).
            let pixel_x = px as f32 + 0.5;
            let pixel_y = py as f32 + 0.5;
            let ndc_x = (pixel_x / width as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - (pixel_y / height as f32) * 2.0;
            let cpu = header.tile_for_ndc(ndc_x, ndc_y);
            // WGSL maps pixel -> tile: floor(pixel.x * tiles_x / width)
            // and floor((height - pixel.y) * tiles_y / height).
            let shader_x = ((pixel_x * 16.0) / width as f32).floor();
            let shader_y = (((height as f32 - pixel_y) * 9.0) / height as f32).floor();
            assert_eq!(cpu.0, shader_x as u32, "tile x at pixel {px}");
            assert_eq!(cpu.1, shader_y as u32, "tile y at pixel {py}");
        }
    }
    // NDC edge clamping (tile Y counts up with NDC +Y).
    assert_eq!(header.tile_for_ndc(-5.0, 5.0), (0, 8));
    assert_eq!(header.tile_for_ndc(5.0, -5.0), (15, 0));
    assert_eq!(header.tile_for_ndc(0.0, 0.0), (8, 4));
}

#[test]
fn small_light_occupies_only_center_cluster() {
    let (view_proj, eye) = camera();
    let config = ClusterConfig {
        tiles_x: 5,
        tiles_y: 5,
        slices_z: 4,
    };
    let light = point_light([0.0, 0.0, 0.0], 0.3, [1.0, 0.5, 0.25], 2.0);
    let grid = build_clusters(&[light], &view_proj, eye, 64, 64, &config).unwrap();
    let header = grid.header;
    // View-center projects to NDC (0, 0), which is inside tile (2, 2)
    // of the 5x5 grid (tile boundaries are at odd fifths), depth 5.
    let (tile_x, tile_y) = header.tile_for_ndc(0.0, 0.0);
    assert_eq!((tile_x, tile_y), (2, 2));
    let slice = header.slice_for_depth(5.0);
    let refs = grid
        .cluster_light_indices(tile_x, tile_y, slice)
        .expect("center cluster in bounds");
    assert_eq!(refs, &[0]);
    let stats = grid.stats();
    assert_eq!(stats.cluster_count, 5 * 5 * 4);
    assert_eq!(stats.total_references, 1);
    assert_eq!(stats.max_references_per_cluster, 1);
    assert_eq!(stats.lights_culled, 0);
    assert_eq!(total_cluster_refs(&grid), 1);
    assert_eq!(grid.light_data, vec![GpuPointLight::from(light)]);
    assert_eq!(grid.light_data[0].radius, 0.3);
}

#[test]
fn large_radius_light_spans_multiple_tiles_and_slices() {
    let (view_proj, eye) = camera();
    let config = ClusterConfig {
        tiles_x: 8,
        tiles_y: 8,
        slices_z: 8,
    };
    let light = point_light([0.0, 0.0, 2.0], 3.0, [0.2, 0.8, 1.0], 1.5);
    let grid = build_clusters(&[light], &view_proj, eye, 64, 64, &config).unwrap();
    let stats = grid.stats();
    assert!(stats.total_references > 8, "large light must span clusters");
    assert_eq!(stats.total_references, total_cluster_refs(&grid));
    assert_eq!(stats.lights_culled, 0);
    assert_eq!(stats.max_references_per_cluster, 1);
    // Every referenced cluster's list is exactly [0].
    for (cluster_index, range) in grid.clusters.iter().enumerate() {
        if range.count > 0 {
            let start = usize::try_from(range.offset).expect("offset fits");
            let count = usize::try_from(range.count).expect("count fits");
            assert_eq!(
                count, 1,
                "single light contributes once to cluster {cluster_index}"
            );
            assert_eq!(grid.light_indices[start..start + count], [0]);
        }
    }
    // Spans more than one tile in X, Y and more than one slice.
    let header = grid.header;
    let mut xs = std::collections::BTreeSet::new();
    let mut ys = std::collections::BTreeSet::new();
    let mut zs = std::collections::BTreeSet::new();
    for (cluster_index, range) in grid.clusters.iter().enumerate() {
        if range.count == 0 {
            continue;
        }
        let tiles_per_slice =
            usize::try_from(header.tiles_x * header.tiles_y).expect("tile count fits usize");
        let slice = cluster_index / tiles_per_slice;
        let rem = cluster_index % tiles_per_slice;
        let tile_x = usize::try_from(header.tiles_x).expect("tiles fit usize");
        xs.insert(rem % tile_x);
        ys.insert(rem / tile_x);
        zs.insert(slice);
    }
    assert!(xs.len() > 1, "light must span multiple X tiles");
    assert!(ys.len() > 1, "light must span multiple Y tiles");
    assert!(zs.len() > 1, "light must span multiple depth slices");
}

#[test]
fn offscreen_behind_and_out_of_range_lights_are_culled() {
    let (view_proj, eye) = camera();
    let config = ClusterConfig {
        tiles_x: 4,
        tiles_y: 4,
        slices_z: 4,
    };
    let lights = vec![
        point_light([0.0, 0.0, 0.0], 0.3, [1.0, 1.0, 1.0], 1.0), // visible
        point_light([-50.0, 0.0, 0.0], 1.0, [1.0, 0.0, 0.0], 1.0), // outside frustum
        point_light([0.0, 0.0, 10.0], 1.0, [0.0, 1.0, 0.0], 1.0), // behind camera
        point_light([0.0, 0.0, -200.0], 1.0, [0.0, 0.0, 1.0], 1.0), // beyond far
        point_light([0.0, 0.0, 4.95], 0.01, [1.0, 1.0, 0.0], 1.0), // closer than near
    ];
    let grid = build_clusters(&lights, &view_proj, eye, 64, 64, &config).unwrap();
    let stats = grid.stats();
    assert_eq!(stats.lights_culled, 4);
    assert_eq!(grid.light_data.len(), 5);
    assert_ne!(grid.light_indices, Vec::<u32>::new());
    assert!(
        grid.light_indices.iter().all(|&index| index == 0),
        "only the visible light index 0 may be referenced"
    );
    assert_eq!(grid.stats().total_references, total_cluster_refs(&grid));
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn cluster_lookup_matches_brute_force_sphere_spot_check() {
    let (view_proj, eye) = camera();
    let config = ClusterConfig {
        tiles_x: 8,
        tiles_y: 6,
        slices_z: 12,
    };
    let lights = [
        point_light([-0.5, 0.0, 0.35], 0.8, [1.0, 0.0, 0.0], 1.0),
        point_light([0.6, -0.4, 0.25], 0.7, [0.0, 1.0, 0.0], 1.0),
        point_light([0.0, 0.6, 0.5], 0.6, [0.0, 0.0, 1.0], 1.0),
    ];
    let grid = build_clusters(&lights, &view_proj, eye, 96, 72, &config).unwrap();
    let header = grid.header;

    let mut checked = 0_usize;
    let mut inside_hits = 0_usize;
    let mut conservative_extras = 0_usize;
    // Deterministic 3D sample grid in front of the camera; projection
    // and depth come from the same view_proj. We only check points
    // strictly inside the viewport and away from tile/slice boundary
    // rounding by requiring uniqueness of cluster coordinates.
    for ix in 0..17 {
        for iy in 0..17 {
            for iz in 0..9 {
                let x = -2.4 + ix as f32 * 0.3;
                let y = -2.4 + iy as f32 * 0.3;
                let z = -2.0 + iz as f32 * 0.5;
                let world = Vec3::new(x, y, z);
                let clip = view_proj * world.extend(1.0);
                if clip.w <= CLUSTER_NEAR || clip.w >= CLUSTER_FAR {
                    continue;
                }
                let ndc = clip.truncate() / clip.w;
                if ndc.x.abs() > 0.99 || ndc.y.abs() > 0.99 {
                    continue;
                }
                let (tile_x, tile_y) = header.tile_for_ndc(ndc.x, ndc.y);
                // Skip points whose NDC lies within 1e-4 of a tile
                // boundary (avoids float rounding differences between
                // the projected light AABB corners and sample points).
                let tile_u = (ndc.x * 0.5 + 0.5) * header.tiles_x as f32;
                let tile_v = (ndc.y * 0.5 + 0.5) * header.tiles_y as f32;
                let frac_u = tile_u - tile_u.floor();
                let frac_v = tile_v - tile_v.floor();
                if frac_u < 1e-3 || frac_u > 1.0 - 1e-3 || frac_v < 1e-3 || frac_v > 1.0 - 1e-3 {
                    continue;
                }
                // Also skip sample points within 1e-3 slice-units of a
                // logarithmic depth-slice boundary (float rounding).
                let slice_coord = clip.w.clamp(CLUSTER_NEAR, CLUSTER_FAR).ln() * header.slice_scale
                    + header.slice_bias;
                let slice_frac = slice_coord - slice_coord.floor();
                if slice_frac < 1e-3 || slice_frac > 1.0 - 1e-3 {
                    continue;
                }
                let slice = header.slice_for_depth(clip.w);
                let refs = grid
                    .cluster_light_indices(tile_x, tile_y, slice)
                    .expect("sample cluster in bounds");
                checked += 1;
                for (light_index, light) in lights.iter().enumerate() {
                    let distance = world.distance(Vec3::from_array(light.position));
                    let brute_inside = distance < light.radius;
                    let light_index_u32 = u32::try_from(light_index).expect("small light index");
                    let cluster_has = refs.contains(&light_index_u32);
                    if brute_inside {
                        // No false negatives: a point inside a light
                        // sphere must be in a cluster referencing it.
                        assert!(
                            cluster_has,
                            "light {light_index} at distance {distance} inside radius {} \
                             missing from cluster ({tile_x},{tile_y},{slice})",
                            light.radius
                        );
                        inside_hits += 1;
                    } else if cluster_has {
                        // Conservative clustering may include a light
                        // in an overlapping cluster near the sphere,
                        // but only within a bounded tolerance band
                        // (bounding-cube + one-cell slack), never for
                        // far-away sample points.
                        let slack = light.radius * 2.0 + 2.5;
                        assert!(
                            distance <= light.radius + slack,
                            "cluster ({tile_x},{tile_y},{slice}) references light \
                             {light_index} {distance} away (radius {}, slack {slack})",
                            light.radius
                        );
                        conservative_extras += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "brute-force cluster spot check: checked={checked} inside_hits={inside_hits} \
         conservative_extras={conservative_extras}"
    );
    assert!(checked > 1000, "expected a dense sample grid");
    assert!(
        inside_hits > 0,
        "sample grid must hit inside at least one light"
    );
    // Far corner cluster (depth 90, top-right tile) is far from every
    // sample light and must have no references.
    let far_refs = grid
        .cluster_light_indices(7, 0, header.slice_for_depth(90.0))
        .expect("corner cluster");
    assert_eq!(far_refs.len(), 0, "far corner cluster must be empty");
    // Structural consistency of every cluster range.
    for (cluster_index, range) in grid.clusters.iter().enumerate() {
        let start = usize::try_from(range.offset).expect("offset fits");
        let count = usize::try_from(range.count).expect("count fits");
        let end = start.checked_add(count).expect("range fits");
        assert!(
            end <= grid.light_indices.len(),
            "cluster {cluster_index} range"
        );
    }
}

#[test]
fn same_inputs_produce_equal_grids_and_sorted_indices() {
    let (view_proj, eye) = camera();
    let lights = [
        point_light([-1.0, 0.5, 1.0], 2.0, [1.6, 0.4, 0.2], 2.5),
        point_light([0.8, -0.6, 0.5], 1.5, [0.1, 2.0, 0.8], 1.2),
        point_light([0.0, 0.0, -2.0], 4.0, [0.4, 0.4, 1.8], 0.8),
    ];
    let first = build_clusters(&lights, &view_proj, eye, 64, 64, &ClusterConfig::DEFAULT)
        .expect("first grid");
    let second = build_clusters(&lights, &view_proj, eye, 64, 64, &ClusterConfig::DEFAULT)
        .expect("second grid");
    assert_eq!(first, second, "same inputs must produce identical grids");
    assert_eq!(first.clusters, second.clusters);
    assert_eq!(first.light_indices, second.light_indices);
    assert_eq!(first.light_data, second.light_data);
    // Per-cluster light indices are strictly ascending (each light is
    // appended at most once per cluster, in input order).
    for range in &first.clusters {
        let start = usize::try_from(range.offset).expect("offset fits");
        let count = usize::try_from(range.count).expect("count fits");
        let list = &first.light_indices[start..start + count];
        assert!(list.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(list.iter().all(|&index| (index as usize) < lights.len()));
    }
    // Stats agree with a direct scan.
    let stats = first.stats();
    assert_eq!(stats.cluster_count, first.clusters.len());
    assert_eq!(stats.total_references, first.light_indices.len());
    let max_count = first.clusters.iter().map(|c| c.count).max().unwrap_or(0);
    assert_eq!(stats.max_references_per_cluster, max_count);
    let distinct: std::collections::BTreeSet<u32> = first.light_indices.iter().copied().collect();
    assert_eq!(
        stats.lights_culled,
        u32::try_from(lights.len() - distinct.len()).expect("small count")
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn invalid_lights_and_configs_return_typed_errors() {
    let (view_proj, eye) = camera();
    let config = ClusterConfig::DEFAULT;

    // Per-light validation cases.
    let bad_lights = [
        (
            point_light([f32::NAN, 0.0, 0.0], 1.0, [1.0; 3], 1.0),
            "non-finite position",
        ),
        (
            point_light([0.0, 0.0, 0.0], 0.0, [1.0; 3], 1.0),
            "zero radius",
        ),
        (
            point_light([0.0, 0.0, 0.0], -1.0, [1.0; 3], 1.0),
            "negative radius",
        ),
        (
            point_light([0.0, 0.0, 0.0], f32::INFINITY, [1.0; 3], 1.0),
            "infinite radius",
        ),
        (
            point_light([0.0, 0.0, 0.0], 1.0, [f32::NAN, 0.0, 0.0], 1.0),
            "non-finite colour",
        ),
        (
            point_light([0.0, 0.0, 0.0], 1.0, [-1.0, 0.0, 0.0], 1.0),
            "negative colour",
        ),
        (
            point_light([0.0, 0.0, 0.0], 1.0, [1.0; 3], f32::NAN),
            "non-finite intensity",
        ),
        (
            point_light([0.0, 0.0, 0.0], 1.0, [1.0; 3], -2.0),
            "negative intensity",
        ),
    ];
    for (light, label) in bad_lights {
        let direct = light.validate();
        assert!(
            matches!(direct, Err(RenderError::InvalidLights(_))),
            "{label}: PointLight::validate must reject, got {direct:?}"
        );
        let single = [light];
        let via_slice = validate_point_lights(&single);
        assert!(
            matches!(via_slice, Err(RenderError::InvalidLights(_))),
            "{label}: validate_point_lights must reject, got {via_slice:?}"
        );
        let built = build_clusters(&single, &view_proj, eye, 64, 64, &config);
        assert!(
            matches!(built, Err(RenderError::InvalidLights(_))),
            "{label}: build_clusters must reject, got {built:?}"
        );
    }
    assert!(matches!(
        RenderError::InvalidLights("x").to_string().as_str(),
        s if s.contains("invalid lights")
    ));

    // Too many lights.
    let too_many = vec![valid_light(); MAX_CLUSTERED_POINT_LIGHTS + 1];
    assert!(matches!(
        build_clusters(&too_many, &view_proj, eye, 64, 64, &config),
        Err(RenderError::InvalidLights(_))
    ));
    let max_lights = vec![valid_light(); MAX_CLUSTERED_POINT_LIGHTS];
    assert!(build_clusters(&max_lights, &view_proj, eye, 64, 64, &config).is_ok());

    // Invalid cluster configs.
    for bad_config in [
        ClusterConfig {
            tiles_x: 0,
            tiles_y: 9,
            slices_z: 24,
        },
        ClusterConfig {
            tiles_x: 16,
            tiles_y: 0,
            slices_z: 24,
        },
        ClusterConfig {
            tiles_x: 16,
            tiles_y: 9,
            slices_z: 0,
        },
        ClusterConfig {
            tiles_x: 257,
            tiles_y: 1,
            slices_z: 1,
        },
        ClusterConfig {
            tiles_x: 256,
            tiles_y: 256,
            slices_z: 64,
        },
    ] {
        assert!(
            matches!(
                bad_config.validate(),
                Err(RenderError::InvalidClusterConfig(_))
            ),
            "config {bad_config:?} must be rejected"
        );
        assert!(matches!(
            build_clusters(&[], &view_proj, eye, 64, 64, &bad_config),
            Err(RenderError::InvalidClusterConfig(_))
        ));
    }

    // Invalid sizes and clustering inputs.
    assert!(matches!(
        build_clusters(&[], &view_proj, eye, 0, 64, &config),
        Err(RenderError::InvalidSize {
            width: 0,
            height: 64
        })
    ));
    assert!(matches!(
        build_clusters(&[], &view_proj, eye, 64, 0, &config),
        Err(RenderError::InvalidSize {
            width: 64,
            height: 0
        })
    ));
    let mut nan_vp = view_proj;
    nan_vp.col_mut(0).x = f32::NAN;
    assert!(matches!(
        build_clusters(&[], &nan_vp, eye, 64, 64, &config),
        Err(RenderError::InvalidClusterConfig(_))
    ));
    assert!(matches!(
        build_clusters(
            &[],
            &view_proj,
            Vec3::new(0.0, f32::INFINITY, 5.0),
            64,
            64,
            &config
        ),
        Err(RenderError::InvalidClusterConfig(_))
    ));

    // Manually constructed degenerate header stays panic-free.
    let degenerate = ClusteredGridHeader {
        tiles_x: 0,
        tiles_y: 0,
        slices_z: 0,
        width: 0,
        height: 0,
        near: 0.0,
        far: 0.0,
        slice_scale: 0.0,
        slice_bias: 0.0,
        camera_pos: [0.0; 3],
    };
    assert_eq!(degenerate.slice_for_depth(5.0), 0);
    assert_eq!(degenerate.cluster_index(0, 0, 0), None);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn max_reference_cap_allows_exact_cap_and_rejects_overflow() {
    let (view_proj, eye) = camera();
    // 64 huge lights covering the entire view fill every cluster; with
    // 32*32*16 = 16384 clusters that is exactly 64 * 16384 =
    // MAX_CLUSTER_LIGHT_REFS references (allowed).
    let lights: Vec<PointLight> = (0..MAX_CLUSTERED_POINT_LIGHTS)
        .map(|index| {
            point_light(
                [0.0, 0.0, 0.0],
                500.0,
                [1.0, 0.5 + 0.001 * index as f32, 0.25],
                1.0,
            )
        })
        .collect();
    let exact_config = ClusterConfig {
        tiles_x: 32,
        tiles_y: 32,
        slices_z: 16,
    };
    assert_eq!(
        exact_config
            .validate()
            .expect("exact-cap config valid")
            .saturating_mul(64),
        u32::try_from(MAX_CLUSTER_LIGHT_REFS).expect("cap fits u32")
    );
    let grid = build_clusters(&lights, &view_proj, eye, 64, 64, &exact_config)
        .expect("exactly at the reference cap must succeed");
    assert_eq!(grid.light_indices.len(), MAX_CLUSTER_LIGHT_REFS);
    let stats = grid.stats();
    assert_eq!(stats.total_references, MAX_CLUSTER_LIGHT_REFS);
    assert_eq!(stats.max_references_per_cluster, 64);
    assert_eq!(stats.lights_culled, 0);

    // One extra depth slice pushes total refs over the cap: the
    // builder rejects with ClusterOverflow instead of truncating.
    let overflow_config = ClusterConfig {
        tiles_x: 32,
        tiles_y: 32,
        slices_z: 17,
    };
    let error = build_clusters(&lights, &view_proj, eye, 64, 64, &overflow_config)
        .expect_err("over-cap grid must be rejected");
    assert!(
        matches!(
            error,
            RenderError::ClusterOverflow { limit } if limit == MAX_CLUSTER_LIGHT_REFS
        ),
        "expected ClusterOverflow, got {error:?}"
    );
    assert!(error.to_string().contains("exceed"));
}

// ---------------------------------------------------------------------------
// GPU pixel proofs (adapter-gated; skip gracefully without an adapter)
// ---------------------------------------------------------------------------

#[test]
fn single_red_point_light_centre_is_red_dominant() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let (view_proj, eye) = camera();
    let clear = clustered_clear(&gpu, view_proj, eye);
    let red = point_light([0.0, 0.0, 1.0], 4.0, [1.0, 0.0, 0.0], 2.0);
    let image = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &quad_mesh(),
        view_proj,
        eye.to_array(),
        &[red],
        None,
        64,
        64,
    )
    .expect("single red point-light render");
    let centre = image.pixel(32, 32).expect("centre pixel");
    let corner = image.pixel(0, 0).expect("corner pixel");
    eprintln!(
        "clustered red centre={centre:?} clear={clear:?} non_clear={}",
        image.non_clear_pixel_count(clear)
    );
    assert_ne!(centre, clear, "quad centre must be drawn");
    assert_eq!(corner, clear, "corner outside quad must stay clear");
    assert!(
        image.non_clear_pixel_count(clear) > 0,
        "quad must cover pixels"
    );
    assert!(
        centre[0] > 80,
        "red-dominant centre must have r > 80, got {centre:?}"
    );
    assert!(
        centre[1] < 30,
        "green channel must stay dark for pure red light, got {centre:?}"
    );
    assert!(
        centre[2] < 30,
        "blue channel must stay dark for pure red light, got {centre:?}"
    );
    assert_eq!(centre[3], 255, "clustered output is opaque");
}

#[test]
fn two_symmetric_lights_red_left_green_right_blend_yellow_centre() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let (view_proj, eye) = camera();
    let red = point_light([-1.2, 0.0, 0.8], 2.0, [1.0, 0.0, 0.0], 3.0);
    let green = point_light([1.2, 0.0, 0.8], 2.0, [0.0, 1.0, 0.0], 3.0);
    let image = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &quad_mesh(),
        view_proj,
        eye.to_array(),
        &[red, green],
        None,
        64,
        64,
    )
    .expect("two symmetric lights render");

    let (left_x, left_y) = project_pixel(&view_proj, [-1.0, 0.0, 0.0], 64, 64);
    let (right_x, right_y) = project_pixel(&view_proj, [1.0, 0.0, 0.0], 64, 64);
    let (centre_x, centre_y) = project_pixel(&view_proj, [0.0, 0.0, 0.0], 64, 64);
    let left = image.pixel(left_x, left_y).expect("left sample pixel");
    let right = image.pixel(right_x, right_y).expect("right sample pixel");
    let centre = image.pixel(centre_x, centre_y).expect("centre pixel");
    eprintln!(
        "two-light pixels: left={left:?} right={right:?} centre={centre:?} \
         (left_px={left_x},{left_y} right_px={right_x},{right_y} centre_px={centre_x},{centre_y})"
    );

    assert!(
        left[0] > 80 && left[0] > left[1] && left[0] > left[2],
        "left region must be red-dominant, got {left:?}"
    );
    assert!(
        left[0] > left[1].saturating_mul(2).saturating_add(20),
        "left red must clearly dominate green, got {left:?}"
    );
    // Note on colour: the ACES fitted matrix has wide-gamut cross-talk
    // (pure green input carries 0.35458 into the red channel of the
    // input matrix), so a bright pure-green light tone-maps to a
    // yellow-green with a substantial red byte (measured 217 vs 117),
    // whereas pure red maps to [232, 0, 15]. Green is still the clear
    // dominant channel (largest byte, > both others by 50+).
    assert!(
        right[1] > 80 && right[1] > right[0] && right[1] > right[2],
        "right region must be green-dominant, got {right:?}"
    );
    assert!(
        right[1] > right[0].saturating_add(50) && right[1] > right[2].saturating_add(50),
        "right green must clearly exceed red and blue bytes, got {right:?}"
    );
    assert!(
        centre[0] > 40 && centre[1] > 40,
        "centre must blend both lights (both r and g elevated), got {centre:?}"
    );
    assert!(
        centre[0].abs_diff(centre[1]) <= 20,
        "symmetric lights give balanced red+green at centre, got {centre:?}"
    );
    assert!(
        centre[2] < 40,
        "centre blend of red+green should stay low blue, got {centre:?}"
    );
}

#[test]
fn point_light_outside_radius_leaves_quad_black() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let (view_proj, eye) = camera();
    let clear = clustered_clear(&gpu, view_proj, eye);
    // Light is 2 m in front of the quad plane but radius is 0.5 m:
    // no quad fragment is inside the sphere, so the quad renders
    // unlit (black through ACES) while the background stays clear.
    let light = point_light([0.0, 0.0, 2.0], 0.5, [1.0, 1.0, 1.0], 10.0);
    let image = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &quad_mesh(),
        view_proj,
        eye.to_array(),
        &[light],
        None,
        64,
        64,
    )
    .expect("out-of-radius light render");
    let centre = image.pixel(32, 32).expect("centre pixel");
    let corner = image.pixel(0, 0).expect("corner pixel");
    eprintln!("outside-radius pixels: centre={centre:?} corner={corner:?} clear={clear:?}");
    assert_eq!(corner, clear, "corner outside quad must stay clear");
    assert_ne!(centre, clear, "quad must be drawn over clear");
    assert!(
        max_rgb(centre) <= 2,
        "unlit drawn quad must be black/dark, got {centre:?}"
    );
    assert!(
        image.non_clear_pixel_count(clear) > 0,
        "quad geometry still covers pixels"
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn many_ring_lights_render_deterministically_and_are_localized() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let (view_proj, eye) = camera();
    let clear = clustered_clear(&gpu, view_proj, eye);
    let mut lights = Vec::with_capacity(32);
    for index in 0..32_u32 {
        let angle = index as f32 * TAU / 32.0;
        let color = match index % 3 {
            0 => [1.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0],
            _ => [0.0, 0.0, 1.0],
        };
        lights.push(point_light(
            [1.8 * angle.cos(), 1.8 * angle.sin(), 0.4],
            0.6,
            color,
            1.5,
        ));
    }
    let grid = build_clusters(&lights, &view_proj, eye, 64, 64, &ClusterConfig::DEFAULT)
        .expect("ring lights grid");
    let stats = grid.stats();
    eprintln!(
        "ring lights (32): stats={stats:?} clusters={} refs={} max_per_cluster={} culled={}",
        stats.cluster_count,
        stats.total_references,
        stats.max_references_per_cluster,
        stats.lights_culled
    );
    assert_eq!(stats.cluster_count, 3456);
    assert!(stats.total_references > 0);
    assert!(stats.max_references_per_cluster >= 1);

    let first = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &quad_mesh(),
        view_proj,
        eye.to_array(),
        &lights,
        None,
        64,
        64,
    )
    .expect("32 ring lights render 1");
    let second = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &quad_mesh(),
        view_proj,
        eye.to_array(),
        &lights,
        None,
        64,
        64,
    )
    .expect("32 ring lights render 2");
    assert_eq!(
        first.rgba, second.rgba,
        "repeated renders with the same lights must be byte-identical"
    );
    let lit_pixels = first
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| {
            let rgba = [pixel[0], pixel[1], pixel[2], pixel[3]];
            rgba != clear && max_rgb(rgba) > 10
        })
        .count();
    let non_clear = first.non_clear_pixel_count(clear);
    let centre = first.pixel(32, 32).expect("centre pixel");
    eprintln!(
        "ring lights pixels: non_clear={non_clear} lit_pixels={lit_pixels} centre={centre:?} \
         clear={clear:?}"
    );
    assert!(non_clear > 0, "quad must cover pixels");
    assert!(lit_pixels > 0, "some ring lights must illuminate the quad");
    assert!(
        lit_pixels < non_clear,
        "localized radius-bounded lights must leave some drawn quad pixels dark \
         (lit={lit_pixels}, non_clear={non_clear})"
    );
    // Centre of the quad is 1.8 m from the ring and all footprints are
    // smaller than 0.45 m, so the centre pixel stays unlit black.
    assert!(
        max_rgb(centre) <= 2,
        "centre pixel far from ring lights must stay black, got {centre:?}"
    );
}

#[test]
fn directional_only_differs_from_added_point_light() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let (view_proj, eye) = camera();
    let mesh = quad_mesh();

    let unlit = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &mesh,
        view_proj,
        eye.to_array(),
        &[],
        None,
        64,
        64,
    )
    .expect("unlit render");
    let unlit_centre = unlit.pixel(32, 32).expect("unlit centre");
    assert!(
        max_rgb(unlit_centre) <= 2,
        "no lights and no directional must render black quad, got {unlit_centre:?}"
    );

    let directional = Some(([-0.3, -0.4, -1.0], [2.0, 2.0, 2.0]));
    let dir_only = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &mesh,
        view_proj,
        eye.to_array(),
        &[],
        directional,
        64,
        64,
    )
    .expect("directional-only render");
    let dir_centre = dir_only.pixel(32, 32).expect("directional centre");
    eprintln!("directional-only centre={dir_centre:?} unlit={unlit_centre:?}");
    assert!(
        dir_centre[0] > 60 && dir_centre[1] > 60 && dir_centre[2] > 60,
        "directional light must illuminate the white quad, got {dir_centre:?}"
    );

    let point = point_light([0.0, 0.0, 1.0], 4.0, [1.0, 0.0, 0.0], 2.0);
    let both = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &mesh,
        view_proj,
        eye.to_array(),
        &[point],
        directional,
        64,
        64,
    )
    .expect("directional + point render");
    let both_centre = both.pixel(32, 32).expect("both centre");
    eprintln!("directional+red point centre={both_centre:?}");
    assert_ne!(
        both_centre, dir_centre,
        "adding a point light must change the directional-lit pixel"
    );
    assert!(
        both_centre[0] > dir_centre[0],
        "red point light must raise the red channel ({both_centre:?} vs {dir_centre:?})"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn overlapping_lights_share_cluster_and_isolated_clusters_do_not_leak() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let (view_proj, eye) = camera();
    let mesh = quad_mesh();
    let red = point_light([-0.5, 0.0, 0.8], 3.0, [1.0, 0.0, 0.0], 2.0);
    let green = point_light([0.5, 0.0, 0.8], 3.0, [0.0, 1.0, 0.0], 2.0);
    let blue = point_light([0.0, 0.6, 0.8], 3.0, [0.0, 0.0, 1.0], 2.0);
    // Extra magenta light in a different screen tile: it only adds a
    // reference to clusters covering its own projected tile/slice and
    // does not reach the quad centre (distance 1.72 > radius 0.4).
    let isolated = point_light([-1.2, 1.2, 0.3], 0.4, [1.0, 0.0, 1.0], 3.0);

    // Verify at the grid level that the centre cluster for the quad
    // at (0,0,0) contains exactly the three overlapping lights (all
    // three indices), and that the isolated light is absent from it.
    let centre_clip = view_proj * Vec3::ZERO.extend(1.0);
    let centre_depth = centre_clip.w;
    let (centre_tile_x, centre_tile_y) = (8, 4);
    let base_grid = build_clusters(
        &[red, green, blue],
        &view_proj,
        eye,
        64,
        64,
        &ClusterConfig::DEFAULT,
    )
    .expect("base grid");
    let slice = base_grid.header.slice_for_depth(centre_depth);
    let centre_index = base_grid
        .header
        .cluster_index(centre_tile_x, centre_tile_y, slice)
        .expect("centre cluster in bounds");
    let base_refs = base_grid
        .cluster_light_indices(centre_tile_x, centre_tile_y, slice)
        .expect("centre cluster refs");
    assert_eq!(
        base_refs,
        &[0, 1, 2],
        "centre cluster must contain all three overlapping lights"
    );
    let _ = centre_index;
    let with_isolated = build_clusters(
        &[red, green, blue, isolated],
        &view_proj,
        eye,
        64,
        64,
        &ClusterConfig::DEFAULT,
    )
    .expect("grid with isolated light");
    let isolated_refs = with_isolated
        .cluster_light_indices(centre_tile_x, centre_tile_y, slice)
        .expect("centre cluster refs");
    assert_eq!(
        isolated_refs,
        &[0, 1, 2],
        "isolated light must not be referenced by the centre cluster"
    );
    assert!(
        with_isolated.light_indices.contains(&3),
        "isolated light must be referenced by some other cluster"
    );
    let stats = with_isolated.stats();
    eprintln!(
        "overlap grid stats: cluster={centre_index} centre_refs={isolated_refs:?} \
         total_refs={} max_per_cluster={} culled={}",
        stats.total_references, stats.max_references_per_cluster, stats.lights_culled
    );

    let render = |lights: &[PointLight]| {
        render_clustered_pbr_offscreen(
            gpu.device(),
            gpu.queue(),
            &mesh,
            view_proj,
            eye.to_array(),
            lights,
            None,
            64,
            64,
        )
        .expect("overlap render")
    };
    let two_light_image = render(&[red, green]);
    let three_light_image = render(&[red, green, blue]);
    let with_isolated_image = render(&[red, green, blue, isolated]);
    let two_centre = two_light_image.pixel(32, 32).expect("two-light centre");
    let three_centre = three_light_image.pixel(32, 32).expect("three-light centre");
    let isolated_centre = with_isolated_image.pixel(32, 32).expect("isolated centre");
    eprintln!(
        "overlap centre pixels: red+green={two_centre:?} red+green+blue={three_centre:?} \
         +isolated={isolated_centre:?}"
    );
    assert!(
        three_centre[0] > 30 && three_centre[1] > 30 && three_centre[2] > 30,
        "all three overlapping lights must contribute at centre, got {three_centre:?}"
    );
    assert!(
        three_centre[2] > two_centre[2].saturating_add(20),
        "adding blue light in the same cluster must raise blue \
         ({three_centre:?} vs {two_centre:?})"
    );
    assert_eq!(
        isolated_centre, three_centre,
        "a light in another cluster must not alter the centre pixel"
    );

    // The isolated light's own projected position is in a different
    // tile; on the quad it changes that pixel, proving the shader reads
    // light index 3 from the isolated cluster's reference list, while
    // the centre pixel above stayed byte-identical.
    let (iso_x, iso_y) = project_pixel(&view_proj, [-1.2, 1.2, 0.0], 64, 64);
    let iso_before = three_light_image
        .pixel(iso_x, iso_y)
        .expect("iso pixel before");
    let iso_after = with_isolated_image
        .pixel(iso_x, iso_y)
        .expect("iso pixel after");
    eprintln!("isolated cluster pixel: before={iso_before:?} after={iso_after:?}");
    assert_ne!(
        iso_after, iso_before,
        "isolated light must change its own cluster's pixel"
    );
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn cpu_gpu_cluster_formula_agrees_across_tile_and_slice_boundaries() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let mesh = quad_mesh();

    // Scene 1: light near both a vertical (pixel x = 32) and a
    // horizontal (tile_y boundary near pixel row 21.33) tile boundary.
    // Its small radius keeps it referenced only by clusters around
    // that footprint, so mismatched CPU/GPU tile formulas (e.g. an
    // unflipped Y row) would sample a cluster without this light and
    // render the region dark.
    let (view_proj, eye) = camera();
    let light = point_light([0.0, 0.7, 0.4], 0.6, [1.0, 0.0, 0.0], 3.0);
    let grid = build_clusters(&[light], &view_proj, eye, 64, 64, &ClusterConfig::DEFAULT)
        .expect("boundary light grid");
    let header = grid.header;
    let image = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &mesh,
        view_proj,
        eye.to_array(),
        &[light],
        None,
        64,
        64,
    )
    .expect("boundary light render");
    let depth = (view_proj * Vec3::ZERO.extend(1.0)).w;
    let slice = header.slice_for_depth(depth);
    // Check CPU cluster lookup for sample pixels on both sides of the
    // vertical and horizontal boundaries contains the light.
    for (px, py) in [(31_u32, 21_u32), (32, 21), (31, 22), (32, 22)] {
        let pixel_x = px as f32 + 0.5;
        let pixel_y = py as f32 + 0.5;
        let ndc_x = (pixel_x / 64.0) * 2.0 - 1.0;
        let ndc_y = 1.0 - (pixel_y / 64.0) * 2.0;
        let (tx, ty) = header.tile_for_ndc(ndc_x, ndc_y);
        let refs = grid
            .cluster_light_indices(tx, ty, slice)
            .expect("boundary pixel cluster");
        assert_eq!(
            refs,
            &[0],
            "pixel ({px},{py}) cluster ({tx},{ty},{slice}) must reference light"
        );
        let pixel = image.pixel(px, py).expect("boundary pixel");
        assert!(
            pixel[0] > 80 && pixel[0] > pixel[1] && pixel[0] > pixel[2],
            "pixel ({px},{py}) across tile boundary must be lit red, got {pixel:?}"
        );
    }
    let left_pixel = image.pixel(31, 21).expect("left boundary pixel");
    let right_pixel = image.pixel(32, 21).expect("right boundary pixel");
    eprintln!("tile-boundary pixels: left={left_pixel:?} right={right_pixel:?}");
    assert!(
        left_pixel[0].abs_diff(right_pixel[0]) <= 30,
        "lit region must stay continuous across vertical tile boundary: \
         {left_pixel:?} vs {right_pixel:?}"
    );
    let dark_pixel = image.pixel(32, 50).expect("far pixel");
    assert!(
        max_rgb(dark_pixel) <= 2,
        "far part of the quad must stay unlit, got {dark_pixel:?}"
    );

    // Scene 2: camera pulled back so the quad's view depth (5.55) sits
    // just below the slice-14 logarithmic boundary (5.625), while the
    // light's AABB crosses that slice boundary. The CPU grid references
    // the light in both slices around the boundary and the GPU lookup
    // at the quad fragment must land in the containing slice.
    let eye2 = Vec3::new(0.0, 0.0, 5.55);
    let view2 = Transform3::looking_at(eye2, Vec3::ZERO, Vec3::Y)
        .to_matrix()
        .inverse();
    let proj = perspective_rh(45.0_f32.to_radians(), 1.0, CLUSTER_NEAR, CLUSTER_FAR);
    let view_proj2 = proj * view2;
    let light2 = point_light([0.0, 0.0, 0.2], 0.35, [1.0, 0.0, 0.0], 3.0);
    let grid2 = build_clusters(
        &[light2],
        &view_proj2,
        eye2,
        64,
        64,
        &ClusterConfig::DEFAULT,
    )
    .expect("slice-boundary grid");
    let quad_depth = (view_proj2 * Vec3::ZERO.extend(1.0)).w;
    assert!((quad_depth - 5.55).abs() < 1e-4);
    let quad_slice = grid2.header.slice_for_depth(quad_depth);
    assert_eq!(quad_slice, 13, "5.55 m must sit in slice 13");
    let (centre_tile_x, centre_tile_y) = grid2.header.tile_for_ndc(0.0, 0.0);
    let centre_refs = grid2
        .cluster_light_indices(centre_tile_x, centre_tile_y, quad_slice)
        .expect("slice boundary centre cluster");
    assert_eq!(
        centre_refs,
        &[0],
        "centre slice {quad_slice} must reference the boundary-spanning light"
    );
    let next_slice_refs = grid2
        .cluster_light_indices(centre_tile_x, centre_tile_y, quad_slice + 1)
        .expect("next slice cluster");
    assert!(
        next_slice_refs.contains(&0),
        "light AABB crosses slice boundary and must also be referenced in slice {}",
        quad_slice + 1
    );
    let image2 = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &mesh,
        view_proj2,
        eye2.to_array(),
        &[light2],
        None,
        64,
        64,
    )
    .expect("slice boundary render");
    let centre2 = image2.pixel(32, 32).expect("slice boundary centre pixel");
    eprintln!("slice-boundary: quad_depth={quad_depth} slice={quad_slice} centre={centre2:?}");
    assert!(
        centre2[0] > 80 && centre2[0] > centre2[1] && centre2[0] > centre2[2],
        "slice-boundary scene centre must be lit red, got {centre2:?}"
    );
}

#[test]
fn gpu_helper_validates_directional_mesh_and_empty_mesh() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let mesh = quad_mesh();

    for bad_directional in [
        Some(([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
        Some(([f32::NAN, 0.0, -1.0], [1.0, 1.0, 1.0])),
        Some(([0.0, 0.0, -1.0], [f32::INFINITY, 1.0, 1.0])),
        Some(([0.0, 0.0, -1.0], [-1.0, 1.0, 1.0])),
    ] {
        let result = render_clustered_pbr_offscreen(
            gpu.device(),
            gpu.queue(),
            &mesh,
            view_proj,
            eye.to_array(),
            &[],
            bad_directional,
            64,
            64,
        );
        assert!(
            matches!(result, Err(RenderError::InvalidLights(_))),
            "bad directional {bad_directional:?} must be rejected, got {result:?}"
        );
    }

    let mut bad_mesh = quad_mesh();
    bad_mesh.normals = vec![[0.0, 0.0, 1.0]; 2];
    let mesh_error = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &bad_mesh,
        view_proj,
        eye.to_array(),
        &[],
        None,
        64,
        64,
    );
    assert!(matches!(mesh_error, Err(RenderError::InvalidMesh(_))));

    let size_error = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &mesh,
        view_proj,
        eye.to_array(),
        &[],
        None,
        0,
        64,
    );
    assert!(matches!(
        size_error,
        Err(RenderError::InvalidSize {
            width: 0,
            height: 64
        })
    ));

    // Empty mesh clears uniformly even with lights present.
    let clear_image = render_clustered_pbr_offscreen(
        gpu.device(),
        gpu.queue(),
        &MeshData::default(),
        view_proj,
        eye.to_array(),
        &[point_light([0.0, 0.0, 1.0], 3.0, [1.0, 0.0, 0.0], 2.0)],
        Some(([0.0, 0.0, -1.0], [1.0, 1.0, 1.0])),
        64,
        64,
    )
    .expect("empty clustered mesh render");
    let clear = clear_image.pixel(0, 0).expect("clear pixel");
    assert_eq!(clear_image.non_clear_pixel_count(clear), 0);
    assert_ne!(clear, [0, 0, 0, 255]);
}
