//! Integration tests for procedural terrain mesh generation
//! (`generate_terrain` / `height_at` / `terrain_uv`, single-mesh v1).
//!
//! The CPU tests pin determinism (bit-equal regeneration), the flat
//! and bounded-height cases, bounds/corners, unit upward normals,
//! index count and winding (positive-Y face cross products from the
//! emitted positions), `height_at` ↔ mesh agreement, UV corners,
//! and the invalid-config table. Private noise internals (`hash2`,
//! value-noise interpolation) have unit tests in `src/terrain.rs`.
//!
//! GPU smoke: one offscreen lambert render of a generated terrain
//! through `OffscreenRenderer::render_mesh`, skipped (with a
//! message) when `request_headless_device` reports
//! `PlatformError::NoAdapter` — same pattern as `sprites.rs` /
//! `pbr.rs`. Any other device-request error is a real failure.

#![forbid(unsafe_code)]

use dabi_asset_types::MeshData;
use dabi_math::{Mat4, Transform3, Vec3, perspective_rh};
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    MAX_TERRAIN_OCTAVES, MAX_TERRAIN_RESOLUTION, OffscreenRenderer, RenderError, TerrainConfig,
    generate_terrain, height_at, terrain_uv,
};

/// `None` means "no adapter on this machine; skip the GPU test".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU terrain test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Position of vertex `index` (test helper; indices come from the
/// generated mesh, so the conversion cannot fail in practice).
fn position(mesh: &MeshData, index: u32) -> [f32; 3] {
    let i = usize::try_from(index).expect("generated index fits usize");
    mesh.positions[i]
}

/// Y component of `(p1 - p0) × (p2 - p0)` in `f64` (exact widening
/// of the `f32` positions): the winding check — positive means the
/// face normal points up per the right-hand rule.
fn cross_y(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> f64 {
    let u = [
        f64::from(p1[0] - p0[0]),
        f64::from(p1[1] - p0[1]),
        f64::from(p1[2] - p0[2]),
    ];
    let v = [
        f64::from(p2[0] - p0[0]),
        f64::from(p2[1] - p0[1]),
        f64::from(p2[2] - p0[2]),
    ];
    u[2] * v[0] - u[0] * v[2]
}

/// Finds the vertex at exact world `(x, z)` (grid coordinates are
/// exactly representable in the configs used here, so this compares
/// bit patterns, not approximate equality).
fn find_vertex(mesh: &MeshData, x: f32, z: f32) -> usize {
    mesh.positions
        .iter()
        .position(|p| p[0].to_bits() == x.to_bits() && p[2].to_bits() == z.to_bits())
        .unwrap_or_else(|| panic!("no vertex at ({x}, {z})"))
}

fn custom_config() -> TerrainConfig {
    TerrainConfig {
        size: 20.0,
        resolution: 10,
        seed: 3,
        octaves: 4,
        base_height: 1.0,
        amplitude: 2.5,
    }
}

#[test]
fn default_config_is_deterministic_and_reports_measured_stats() {
    let config = TerrainConfig::default();
    assert_eq!(MAX_TERRAIN_RESOLUTION, 512);
    assert_eq!(MAX_TERRAIN_OCTAVES, 8);

    let first = generate_terrain(&config).expect("default terrain generates");
    let second = generate_terrain(&config).expect("default terrain regenerates");

    // Shape: (32+1)^2 vertices, 32*32*6 indices.
    assert_eq!(first.name, "terrain");
    assert_eq!(first.positions.len(), 33 * 33);
    assert_eq!(first.normals.len(), 33 * 33);
    assert_eq!(first.uvs.len(), 33 * 33);
    assert_eq!(first.indices.len(), 32 * 32 * 6);
    assert_eq!(first.triangle_count(), 32 * 32 * 2);
    assert_eq!(first.material, None);
    assert_eq!(first.joint_indices.len(), 0);
    assert_eq!(first.joint_weights.len(), 0);

    // Bit-for-bit determinism across every emitted array.
    for (a, b) in first.positions.iter().zip(&second.positions) {
        assert_eq!(
            a.iter().map(|c| c.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|c| c.to_bits()).collect::<Vec<_>>()
        );
    }
    for (a, b) in first.normals.iter().zip(&second.normals) {
        assert_eq!(
            a.iter().map(|c| c.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|c| c.to_bits()).collect::<Vec<_>>()
        );
    }
    for (a, b) in first.uvs.iter().zip(&second.uvs) {
        assert_eq!(
            a.iter().map(|c| c.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|c| c.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(first.indices, second.indices);
    assert_eq!(first.bounds_min, second.bounds_min);
    assert_eq!(first.bounds_max, second.bounds_max);

    // A different seed must actually change the heights.
    let other =
        generate_terrain(&TerrainConfig { seed: 2, ..config }).expect("seed-2 terrain generates");
    assert_ne!(first.positions, other.positions);

    eprintln!(
        "terrain default stats: {} verts, {} tris, height range [{}, {}], \
         bounds_min {:?}, bounds_max {:?}",
        first.positions.len(),
        first.triangle_count(),
        first.bounds_min[1],
        first.bounds_max[1],
        first.bounds_min,
        first.bounds_max,
    );
}

#[test]
fn flat_terrain_is_exact_plane_with_up_normals() {
    let config = TerrainConfig {
        size: 16.0,
        resolution: 8,
        seed: 5,
        octaves: 3,
        base_height: -1.5,
        amplitude: 0.0,
    };
    let mesh = generate_terrain(&config).expect("flat terrain generates");
    assert_eq!(mesh.positions.len(), 81);
    for p in &mesh.positions {
        assert_eq!(p[1], -1.5, "flat height must equal base_height exactly");
    }
    assert_eq!(mesh.bounds_min[1], -1.5);
    assert_eq!(mesh.bounds_max[1], -1.5);
    for n in &mesh.normals {
        for (component, expected) in n.iter().zip([0.0_f32, 1.0, 0.0]) {
            assert!(
                (component - expected).abs() < 1e-6,
                "flat normal {n:?} not within 1e-6 of (0,1,0)"
            );
        }
    }
}

#[test]
fn bounds_cover_square_extents_and_height_range() {
    let config = custom_config();
    let mesh = generate_terrain(&config).expect("custom terrain generates");

    // x/z extents are exactly ±size/2 (corners exist at those coords).
    assert_eq!(mesh.bounds_min[0], -10.0);
    assert_eq!(mesh.bounds_max[0], 10.0);
    assert_eq!(mesh.bounds_min[2], -10.0);
    assert_eq!(mesh.bounds_max[2], 10.0);
    for &(x, z) in &[
        (-10.0_f32, -10.0_f32),
        (10.0, -10.0),
        (-10.0, 10.0),
        (10.0, 10.0),
    ] {
        let _ = find_vertex(&mesh, x, z);
    }

    // Heights within [base - amp, base + amp] = [-1.5, 3.5].
    assert!(
        mesh.bounds_min[1] >= -1.5,
        "min height {}",
        mesh.bounds_min[1]
    );
    assert!(
        mesh.bounds_max[1] <= 3.5,
        "max height {}",
        mesh.bounds_max[1]
    );
    assert!(
        mesh.bounds_min[1] < mesh.bounds_max[1],
        "non-flat terrain must vary"
    );
    for p in &mesh.positions {
        assert!((-1.5..=3.5).contains(&p[1]), "height {} out of range", p[1]);
    }

    // Bounds agree with the canonical recomputation.
    let (min, max) = MeshData::compute_bounds(&mesh.positions);
    assert_eq!(mesh.bounds_min, min);
    assert_eq!(mesh.bounds_max, max);
}

#[test]
fn normals_are_unit_length_and_upward() {
    let mesh = generate_terrain(&TerrainConfig::default()).expect("default terrain generates");
    let mut min_ny = f32::INFINITY;
    for (i, n) in mesh.normals.iter().enumerate() {
        let len =
            (f64::from(n[0]).powi(2) + f64::from(n[1]).powi(2) + f64::from(n[2]).powi(2)).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "normal {i} not unit length: {n:?} (|n| = {len})"
        );
        assert!(
            n[1] > 0.0,
            "normal {i} must point up (heightfield), got {n:?}"
        );
        min_ny = min_ny.min(n[1]);
    }
    eprintln!("terrain default min normal.y = {min_ny}");

    // Gentle terrain slopes only slightly, so normals stay near +Y.
    let gentle = TerrainConfig {
        size: 32.0,
        resolution: 16,
        seed: 1,
        octaves: 4,
        base_height: 0.0,
        amplitude: 0.25,
    };
    let gentle_mesh = generate_terrain(&gentle).expect("gentle terrain generates");
    let mut gentle_min_ny = f32::INFINITY;
    for n in &gentle_mesh.normals {
        gentle_min_ny = gentle_min_ny.min(n[1]);
    }
    assert!(
        gentle_min_ny > 0.9,
        "gentle terrain min normal.y should exceed 0.9, got {gentle_min_ny}"
    );
}

#[test]
fn indices_count_max_and_winding_are_upward() {
    let config = TerrainConfig {
        size: 14.0,
        resolution: 7,
        seed: 8,
        octaves: 3,
        base_height: 0.0,
        amplitude: 2.0,
    };
    let mesh = generate_terrain(&config).expect("terrain generates");
    assert_eq!(mesh.positions.len(), 64);
    assert_eq!(mesh.indices.len(), 7 * 7 * 6);
    assert_eq!(
        mesh.indices.iter().max().copied(),
        Some(63),
        "max index must be verts - 1"
    );
    assert_eq!(mesh.indices.iter().min().copied(), Some(0));

    // First triangle specifically, then every triangle.
    let first_y = cross_y(
        position(&mesh, mesh.indices[0]),
        position(&mesh, mesh.indices[1]),
        position(&mesh, mesh.indices[2]),
    );
    assert!(
        first_y > 0.0,
        "first triangle cross.y must be > 0, got {first_y}"
    );
    for tri in mesh.indices.as_chunks::<3>().0 {
        let cy = cross_y(
            position(&mesh, tri[0]),
            position(&mesh, tri[1]),
            position(&mesh, tri[2]),
        );
        assert!(cy > 0.0, "triangle {tri:?} cross.y must be > 0, got {cy}");
    }
}

#[test]
fn height_at_matches_mesh_vertices_bit_for_bit() {
    let config = TerrainConfig {
        size: 16.0,
        resolution: 8,
        seed: 11,
        octaves: 5,
        base_height: 0.5,
        amplitude: 3.0,
    };
    let mesh = generate_terrain(&config).expect("terrain generates");
    // Grid points (step = 16/8 = 2, all exactly representable).
    for &(x, z) in &[
        (-8.0_f32, -8.0_f32),
        (-4.0, 2.0),
        (0.0, 0.0),
        (4.0, -6.0),
        (2.0, 6.0),
        (8.0, 8.0),
    ] {
        let index = find_vertex(&mesh, x, z);
        let mesh_y = mesh.positions[index][1];
        let sampled_y = height_at(&config, x, z);
        assert_eq!(
            mesh_y.to_bits(),
            sampled_y.to_bits(),
            "height_at({x}, {z}) = {sampled_y} must bit-match mesh y = {mesh_y}"
        );
    }
}

#[test]
fn uv_corners_map_to_unit_square() {
    let config = TerrainConfig {
        size: 12.0,
        resolution: 6,
        seed: 4,
        octaves: 2,
        base_height: 0.0,
        amplitude: 1.0,
    };
    let mesh = generate_terrain(&config).expect("terrain generates");
    assert_eq!(mesh.uvs.len(), mesh.positions.len());
    let uv_at = |x: f32, z: f32| mesh.uvs[find_vertex(&mesh, x, z)];
    assert_eq!(uv_at(-6.0, -6.0), [0.0, 0.0]);
    assert_eq!(uv_at(6.0, 6.0), [1.0, 1.0]);
    assert_eq!(uv_at(-6.0, 6.0), [0.0, 1.0]);
    assert_eq!(uv_at(6.0, -6.0), [1.0, 0.0]);
    assert_eq!(uv_at(0.0, 0.0), [0.5, 0.5]);

    // The public helper is the same mapping, unclamped outside.
    assert_eq!(terrain_uv(-6.0, -6.0, 12.0), [0.0, 0.0]);
    assert_eq!(terrain_uv(6.0, 6.0, 12.0), [1.0, 1.0]);
    assert_eq!(terrain_uv(12.0, 0.0, 12.0), [1.5, 0.5]);
}

#[test]
fn invalid_configs_error_and_resolution_cap_boundary_generates() {
    let base = TerrainConfig::default();
    let cases: [(&str, TerrainConfig); 11] = [
        ("size zero", TerrainConfig { size: 0.0, ..base }),
        ("size negative", TerrainConfig { size: -4.0, ..base }),
        (
            "size NaN",
            TerrainConfig {
                size: f32::NAN,
                ..base
            },
        ),
        (
            "size infinite",
            TerrainConfig {
                size: f32::INFINITY,
                ..base
            },
        ),
        (
            "resolution zero",
            TerrainConfig {
                resolution: 0,
                ..base
            },
        ),
        (
            "resolution 513",
            TerrainConfig {
                resolution: 513,
                ..base
            },
        ),
        ("octaves zero", TerrainConfig { octaves: 0, ..base }),
        ("octaves nine", TerrainConfig { octaves: 9, ..base }),
        (
            "amplitude NaN",
            TerrainConfig {
                amplitude: f32::NAN,
                ..base
            },
        ),
        (
            "amplitude negative",
            TerrainConfig {
                amplitude: -1.0,
                ..base
            },
        ),
        (
            "base_height NaN",
            TerrainConfig {
                base_height: f32::NAN,
                ..base
            },
        ),
    ];
    for (name, config) in cases {
        assert!(
            matches!(generate_terrain(&config), Err(RenderError::InvalidMesh(_))),
            "{name} must be rejected with InvalidMesh: {config:?}"
        );
    }

    // At the cap: (512+1)^2 vertices, 512*512*6 indices.
    let capped = TerrainConfig {
        resolution: MAX_TERRAIN_RESOLUTION,
        octaves: 1,
        amplitude: 0.0,
        ..base
    };
    let mesh = generate_terrain(&capped).expect("resolution-cap terrain generates");
    assert_eq!(mesh.positions.len(), 513 * 513);
    assert_eq!(mesh.indices.len(), 512 * 512 * 6);
    assert_eq!(
        mesh.indices.iter().max().copied(),
        Some(513 * 513 - 1),
        "cap mesh max index"
    );
}

#[test]
fn gpu_smoke_terrain_renders_over_clear() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    eprintln!("adapter: {}", gpu.report().adapter_name);
    let renderer = OffscreenRenderer::new(&gpu);
    assert!(
        !renderer.shader_fallback_active(),
        "real lambert WGSL must not fall back to magenta"
    );
    assert!(
        !renderer.shader_diagnostics().has_errors(),
        "real lambert WGSL must have no error diagnostics: {:?}",
        renderer.shader_diagnostics()
    );

    // Exact clear bytes from an empty-mesh render (same pattern as
    // sprites.rs): the clear color is sRGB-encoded on write, so do
    // not guess bytes.
    let clear_image = renderer
        .render_mesh(
            &MeshData::default(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            256,
            256,
        )
        .expect("empty clear render");
    let clear = clear_image.pixel(0, 0).expect("clear pixel (0,0)");

    let config = TerrainConfig {
        size: 14.0,
        resolution: 32,
        seed: 4,
        octaves: 4,
        base_height: 0.0,
        amplitude: 1.5,
    };
    let mesh = generate_terrain(&config).expect("smoke terrain generates");

    // Camera above/front looking at the origin (pattern from
    // pbr.rs shadow_scene_camera: looking_at local-to-world, its
    // inverse is world-to-view; perspective_rh projection).
    let eye = Vec3::new(0.0, 11.0, 14.0);
    let view = Transform3::looking_at(eye, Vec3::ZERO, Vec3::Y)
        .to_matrix()
        .inverse();
    let proj = perspective_rh(50.0_f32.to_radians(), 1.0, 0.1, 100.0);
    let mvp = proj * view;

    let image = renderer
        .render_mesh(&mesh, mvp, [0.4, 0.8, 0.3, 1.0], 256, 256)
        .expect("terrain render");
    assert_eq!(image.rgba.len(), 256 * 256 * 4);

    let center = image.pixel(128, 128).expect("center pixel");
    assert_ne!(center, clear, "center pixel must be terrain, not clear");
    assert_eq!(
        image.pixel(0, 0).expect("top-left pixel"),
        clear,
        "top-left corner must stay clear (sky)"
    );
    assert_eq!(
        image.pixel(255, 0).expect("top-right pixel"),
        clear,
        "top-right corner must stay clear (sky)"
    );
    let non_clear = image.non_clear_pixel_count(clear);
    eprintln!(
        "terrain GPU smoke: {non_clear} non-clear pixels of {}",
        256 * 256
    );
    assert!(
        non_clear > 1000,
        "terrain must cover a substantial frame area, got {non_clear} px"
    );
}
