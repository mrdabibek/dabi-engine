//! Integration tests for the tuple-shaped terrain builder
//! (`build_terrain_mesh`): determinism, spec-math counts, unit
//! upward normals on gentle slopes, and `height_at` agreement.
//! The full `MeshData` form (`generate_terrain`) is covered by
//! `terrain.rs`; these tests pin the tuple builder itself.

#![forbid(unsafe_code)]

use dabi_render::{RenderError, TerrainConfig, build_terrain_mesh, generate_terrain, height_at};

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

fn bits3(v: &[f32; 3]) -> [u32; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

fn bits2(v: [f32; 2]) -> [u32; 2] {
    [v[0].to_bits(), v[1].to_bits()]
}

#[test]
fn build_terrain_mesh_is_deterministic_and_counts_match_spec_math() {
    let config = custom_config();
    let (positions, normals, indices, uvs) = build_terrain_mesh(&config).expect("terrain builds");
    let (positions2, normals2, indices2, uvs2) =
        build_terrain_mesh(&config).expect("terrain rebuilds");

    // Spec math: (resolution + 1)^2 vertices, resolution^2 * 6 indices.
    let resolution = usize::try_from(config.resolution).expect("resolution fits usize");
    assert_eq!(positions.len(), (resolution + 1) * (resolution + 1));
    assert_eq!(normals.len(), positions.len());
    assert_eq!(uvs.len(), positions.len());
    assert_eq!(indices.len(), resolution * resolution * 6);
    assert_eq!(indices.iter().max().copied(), Some(120));
    assert_eq!(indices.iter().min().copied(), Some(0));

    // Same seed + spec -> bit-identical arrays on every channel.
    assert_eq!(positions.len(), positions2.len());
    for (a, b) in positions.iter().zip(&positions2) {
        assert_eq!(bits3(a), bits3(b));
    }
    for (a, b) in normals.iter().zip(&normals2) {
        assert_eq!(bits3(a), bits3(b));
    }
    for (a, b) in uvs.iter().zip(&uvs2) {
        assert_eq!(bits2(*a), bits2(*b));
    }
    assert_eq!(indices, indices2);

    // The tuple builder carries exactly the generate_terrain arrays.
    let mesh = generate_terrain(&config).expect("MeshData terrain generates");
    assert_eq!(positions, mesh.positions);
    assert_eq!(normals, mesh.normals);
    assert_eq!(indices, mesh.indices);
    assert_eq!(uvs, mesh.uvs);

    // A different seed changes the heights (guards a seed-blind stub).
    let other =
        build_terrain_mesh(&TerrainConfig { seed: 4, ..config }).expect("seed-4 terrain builds");
    assert_ne!(positions, other.0);
}

#[test]
fn build_terrain_mesh_normals_are_unit_and_upward_on_gentle_slopes() {
    let gentle = TerrainConfig {
        size: 32.0,
        resolution: 16,
        seed: 1,
        octaves: 4,
        base_height: 0.0,
        amplitude: 0.25,
    };
    let (_positions, normals, _indices, _uvs) =
        build_terrain_mesh(&gentle).expect("gentle terrain builds");
    let mut min_ny = f32::INFINITY;
    for n in &normals {
        let len =
            (f64::from(n[0]).powi(2) + f64::from(n[1]).powi(2) + f64::from(n[2]).powi(2)).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "normal {n:?} not unit (|n|={len})"
        );
        assert!(n[1] > 0.0, "normal {n:?} must point up");
        min_ny = min_ny.min(n[1]);
    }
    assert!(
        min_ny > 0.9,
        "gentle slopes keep normals near +Y, min normal.y = {min_ny}"
    );
    eprintln!("build_terrain_mesh gentle min normal.y = {min_ny}");
}

#[test]
fn build_terrain_mesh_heights_match_height_at_everywhere() {
    let config = custom_config();
    let (positions, _normals, _indices, _uvs) =
        build_terrain_mesh(&config).expect("terrain builds");
    for p in &positions {
        assert_eq!(
            p[1].to_bits(),
            height_at(&config, p[0], p[2]).to_bits(),
            "vertex height at ({}, {}) must bit-match height_at",
            p[0],
            p[2]
        );
    }
}

#[test]
fn build_terrain_mesh_rejects_invalid_spec() {
    let bad = TerrainConfig {
        size: 0.0,
        ..custom_config()
    };
    assert!(matches!(
        build_terrain_mesh(&bad),
        Err(RenderError::InvalidMesh(_))
    ));
}
