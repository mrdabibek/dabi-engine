//! Runtime terrain proof: the in-memory terrain demo scene
//! (`build_terrain_demo_scene`) becomes exactly one draw through
//! the ordinary `runtime_mesh_draws` mesh-node path, and that draw
//! renders offscreen on a headless GPU with a measured non-clear
//! pixel count.
//!
//! GPU gating mirrors the runtime headless-smoke tests in
//! `src/lib.rs` (Ok-or-NoAdapter): only a missing adapter/device
//! skips; any other failure is a real failure. No GUI is launched.

#![forbid(unsafe_code)]

use dabi_render::{TerrainConfig, height_at};
use dabi_runtime::{
    OrbitState, PlaybackState, build_terrain_demo_scene, render_mesh_draws,
    run_terrain_demo_headless_smoke, runtime_mesh_draws,
};

fn smoke_config() -> TerrainConfig {
    TerrainConfig {
        size: 14.0,
        resolution: 32,
        seed: 4,
        octaves: 4,
        base_height: 0.0,
        amplitude: 1.5,
    }
}

/// Parses the integer after `key` in a smoke summary (same helper
/// shape as the `count_after` in the runtime's in-crate tests).
fn count_after(summary: &str, key: &str) -> usize {
    let start = summary
        .find(key)
        .unwrap_or_else(|| panic!("{key} missing in summary: {summary}"))
        + key.len();
    let digits: String = summary[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("non-numeric count after {key} in summary: {summary}"))
}

#[test]
fn terrain_demo_scene_emits_one_runtime_draw() {
    let config = smoke_config();
    let loaded = build_terrain_demo_scene(&config).expect("terrain demo scene builds");

    // Representation: one generated terrain mesh, one material, one node.
    assert_eq!(loaded.mesh_index, 0);
    assert_eq!(loaded.scene.name, "terrain_demo");
    assert_eq!(loaded.scene.meshes.len(), 1);
    assert_eq!(loaded.scene.nodes.len(), 1);
    assert_eq!(loaded.scene.nodes[0].mesh, Some(0));
    let mesh = &loaded.scene.meshes[0];
    assert_eq!(mesh.name, "terrain");
    assert_eq!(mesh.material, Some(0));
    assert_eq!(mesh.positions.len(), 33 * 33);
    assert_eq!(mesh.normals.len(), 33 * 33);
    assert_eq!(mesh.uvs.len(), 33 * 33);
    assert_eq!(mesh.indices.len(), 32 * 32 * 6);
    assert_eq!(loaded.base_color, [0.4, 0.8, 0.3, 1.0]);

    // Every vertex height bit-matches height_at for the same spec.
    for p in &mesh.positions {
        assert_eq!(
            p[1].to_bits(),
            height_at(&config, p[0], p[2]).to_bits(),
            "vertex height at ({}, {}) must bit-match height_at",
            p[0],
            p[2]
        );
    }

    // The ordinary draw builder emits exactly one draw for the terrain node.
    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    assert_eq!(draws.len(), 1, "terrain node must emit exactly one draw");
    assert_eq!(draws[0].mesh_index, 0);
    assert_eq!(draws[0].node_index, Some(0));
    assert_eq!(draws[0].base_color, [0.4, 0.8, 0.3, 1.0]);
    assert!(draws[0].skin.is_none(), "terrain mesh is unskinned");

    // And it converts to a borrowed render-crate draw over the terrain mesh.
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    assert_eq!(render_draws.len(), 1);
    assert_eq!(render_draws[0].mesh.name, "terrain");
}

#[test]
fn terrain_demo_scene_rejects_invalid_config() {
    let bad = TerrainConfig {
        size: 0.0,
        ..smoke_config()
    };
    let error = build_terrain_demo_scene(&bad).expect_err("zero size must be Err");
    assert!(error.contains("terrain:"), "error: {error}");
}

#[test]
fn headless_terrain_demo_renders_over_clear() {
    // Ok-or-NoAdapter pattern (mirrors the runtime smoke tests in
    // src/lib.rs): on a host with a GPU this must be Ok with a real
    // non-clear count; only a missing adapter/device may skip.
    match run_terrain_demo_headless_smoke(&smoke_config()) {
        Ok(summary) => {
            assert!(summary.starts_with("terrain-smoke:"), "summary: {summary}");
            assert!(summary.contains("meshes=1"), "summary: {summary}");
            assert!(summary.contains("draws=1"), "summary: {summary}");
            assert!(summary.contains("adapter="), "summary: {summary}");
            let non_clear = count_after(&summary, "viewport_nonclear=");
            eprintln!("runtime terrain demo measured viewport_nonclear={non_clear} ({summary})");
            assert!(
                non_clear > 0,
                "terrain-only runtime scene must render non-clear pixels: {summary}"
            );
        }
        Err(error) => {
            let lower = error.to_lowercase();
            if lower.contains("adapter") || lower.contains("noadapter") || lower.contains("device")
            {
                eprintln!("skipping runtime terrain GPU assertions: {error}");
            } else {
                panic!(
                    "unexpected terrain smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                );
            }
        }
    }
}
