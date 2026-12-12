//! Runtime persisted-terrain proof: a `SceneFile` carrying a
//! `TerrainSpec` loads through the runtime with the generated terrain
//! appended after the scene's own meshes, draws through the ordinary
//! mesh-node path, and converts to render-crate draws; terrain-less
//! files behave exactly as before; invalid specs are errors, never
//! panics. Headless only — no window is launched.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_render::height_at;
use dabi_runtime::{
    OrbitState, PlaybackState, build_terrain_demo_scene, load_scene_any, load_scene_from_pak,
    load_scene_from_scene_file, render_mesh_draws, runtime_mesh_draws, terrain_config_from_spec,
};
use dabi_scene_types::{SceneFile, TerrainSpec};

fn terrain_spec() -> TerrainSpec {
    TerrainSpec {
        size: 14.0,
        resolution: 8,
        seed: 4,
        octaves: 4,
        base_height: 0.0,
        amplitude: 1.5,
        base_color: [0.25, 0.5, 0.75, 1.0],
    }
}

/// One ordinary (non-terrain) triangle mesh scene with one node and
/// one red material binding mesh 0.
fn one_mesh_scene() -> CanonicalScene {
    let positions = vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]];
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    CanonicalScene {
        name: "plain".to_owned(),
        nodes: vec![NodeData {
            name: "tri".to_owned(),
            mesh: Some(0),
            ..NodeData::default()
        }],
        meshes: vec![MeshData {
            name: "tri".to_owned(),
            positions,
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
            bounds_min,
            bounds_max,
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            material: Some(0),
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
        }],
        materials: vec![MaterialData {
            name: "red".to_owned(),
            base_color_factor: [0.9, 0.1, 0.1, 1.0],
            ..MaterialData::default()
        }],
        ..CanonicalScene::default()
    }
}

#[test]
fn scene_file_terrain_spec_appends_draw_after_scene_meshes() {
    let spec = terrain_spec();
    let mut file = SceneFile::new(one_mesh_scene());
    file.terrain = Some(spec);

    let loaded = load_scene_from_scene_file(file, PathBuf::from("test.dabiscene"))
        .expect("scene file with terrain must load");

    // Primary mesh/color still resolve from the scene's own first mesh.
    assert_eq!(loaded.mesh_index, 0);
    assert_eq!(loaded.base_color, [0.9, 0.1, 0.1, 1.0]);
    // Terrain appended after the scene's meshes/materials/nodes.
    assert_eq!(loaded.scene.meshes.len(), 2);
    assert_eq!(loaded.scene.materials.len(), 2);
    assert_eq!(loaded.scene.nodes.len(), 2);
    let terrain_mesh = &loaded.scene.meshes[1];
    assert_eq!(terrain_mesh.name, "terrain");
    assert_eq!(terrain_mesh.material, Some(1));
    assert_eq!(terrain_mesh.positions.len(), 9 * 9);
    assert_eq!(loaded.scene.materials[1].base_color_factor, spec.base_color);
    assert_eq!(loaded.scene.nodes[1].mesh, Some(1));

    // Every generated height bit-matches height_at for the spec config.
    let config = terrain_config_from_spec(&spec);
    for p in &terrain_mesh.positions {
        assert_eq!(
            p[1].to_bits(),
            height_at(&config, p[0], p[2]).to_bits(),
            "vertex height at ({}, {}) must bit-match height_at",
            p[0],
            p[2]
        );
    }

    // Draws: regular mesh first, terrain second with mesh_index equal
    // to the original scene mesh count (1) and the spec's base color.
    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    assert_eq!(draws.len(), 2);
    assert_eq!(draws[0].mesh_index, 0);
    assert_eq!(draws[0].base_color, [0.9, 0.1, 0.1, 1.0]);
    assert_eq!(draws[1].mesh_index, 1);
    assert_eq!(draws[1].node_index, Some(1));
    assert_eq!(draws[1].base_color, spec.base_color);
    assert!(draws[1].skin.is_none(), "terrain mesh is unskinned");

    // Converts to borrowed render-crate draws without error.
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    assert_eq!(render_draws.len(), 2);
    assert_eq!(render_draws[1].mesh.name, "terrain");
    assert_eq!(render_draws[1].base_color, spec.base_color);
}

#[test]
fn scene_file_without_terrain_leaves_draws_unchanged() {
    let file = SceneFile::new(one_mesh_scene());
    assert_eq!(file.terrain, None);
    let loaded = load_scene_from_scene_file(file, PathBuf::from("test.dabiscene"))
        .expect("terrain-less scene file must load");
    assert_eq!(loaded.scene.meshes.len(), 1);
    assert_eq!(loaded.scene.nodes.len(), 1);
    assert_eq!(loaded.scene.materials.len(), 1);

    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    // Count equals the scene mesh count exactly, as before terrain.
    assert_eq!(draws.len(), loaded.scene.meshes.len());
    assert_eq!(draws[0].mesh_index, 0);
    assert_eq!(draws[0].base_color, [0.9, 0.1, 0.1, 1.0]);
}

#[test]
fn scene_file_invalid_terrain_spec_errors_without_panic() {
    for bad in [
        TerrainSpec {
            resolution: 0,
            ..terrain_spec()
        },
        TerrainSpec {
            octaves: 0,
            ..terrain_spec()
        },
        TerrainSpec {
            size: 0.0,
            ..terrain_spec()
        },
    ] {
        let mut file = SceneFile::new(one_mesh_scene());
        file.terrain = Some(bad);
        let error = load_scene_from_scene_file(file, PathBuf::from("test.dabiscene"))
            .expect_err("invalid terrain spec must be Err, not a panic");
        assert!(error.contains("terrain:"), "error: {error}");
    }
}

#[test]
fn terrain_only_scene_file_loads_with_terrain_as_first_mesh() {
    let spec = terrain_spec();
    let mut file = SceneFile::new(CanonicalScene {
        name: "terrain_only".to_owned(),
        ..CanonicalScene::default()
    });
    file.terrain = Some(spec);
    let loaded = load_scene_from_scene_file(file, PathBuf::from("test.dabiscene"))
        .expect("terrain-only scene file must load");
    assert_eq!(loaded.scene.meshes.len(), 1);
    assert_eq!(loaded.mesh_index, 0);
    assert_eq!(loaded.base_color, spec.base_color);

    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    assert_eq!(draws.len(), 1);
    assert_eq!(draws[0].mesh_index, 0);
    assert_eq!(draws[0].base_color, spec.base_color);
}

#[test]
fn spec_terrain_matches_demo_terrain_geometry() {
    // The persisted-spec path and the in-memory demo build terrain
    // through the same helper: same config => identical arrays (the
    // demo's fixed material color differs from the spec's by design).
    let spec = terrain_spec();
    let config = terrain_config_from_spec(&spec);
    let demo = build_terrain_demo_scene(&config).expect("demo scene builds");
    let mut file = SceneFile::new(one_mesh_scene());
    file.terrain = Some(spec);
    let loaded = load_scene_from_scene_file(file, PathBuf::from("test.dabiscene"))
        .expect("scene file must load");
    let from_spec = &loaded.scene.meshes[1];
    let from_demo = &demo.scene.meshes[0];
    assert_eq!(from_spec.positions, from_demo.positions);
    assert_eq!(from_spec.normals, from_demo.normals);
    assert_eq!(from_spec.indices, from_demo.indices);
    assert_eq!(from_spec.uvs, from_demo.uvs);
    assert_eq!(from_spec.bounds_min, from_demo.bounds_min);
    assert_eq!(from_spec.bounds_max, from_demo.bounds_max);
}

fn temp_dabiscene_path(label: &str) -> (PathBuf, PathBuf) {
    let dir =
        std::env::temp_dir().join(format!("dabi-terrain-scene-{label}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir creates");
    let path = dir.join("scene.dabiscene");
    (dir, path)
}

#[test]
fn load_scene_any_dabiscene_file_expands_persisted_terrain() {
    let spec = terrain_spec();
    let mut file = SceneFile::new(one_mesh_scene());
    file.terrain = Some(spec);
    let text = serde_json::to_string_pretty(&file).expect("scene file serializes");
    assert!(
        text.contains("\"terrain\""),
        "persisted spec in JSON: {text}"
    );

    let (dir, path) = temp_dabiscene_path("with-terrain");
    std::fs::write(&path, &text).expect("scene file writes");
    let loaded = load_scene_any(&path).expect(".dabiscene with terrain must load");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(loaded.source_path, path);
    assert_eq!(loaded.scene.meshes.len(), 2);
    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    assert_eq!(draws.len(), 2);
    assert_eq!(draws[1].mesh_index, 1);
    assert_eq!(draws[1].base_color, spec.base_color);
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    assert_eq!(render_draws.len(), 2);
    assert_eq!(render_draws[1].mesh.name, "terrain");
}

#[test]
fn load_scene_any_legacy_dabiscene_without_terrain_unchanged() {
    // Serialized terrain-less envelope: the JSON must carry no terrain
    // key, and loading it yields exactly the authored scene's draws.
    let file = SceneFile::new(one_mesh_scene());
    let text = serde_json::to_string_pretty(&file).expect("scene file serializes");
    assert!(
        !text.contains("\"terrain\""),
        "legacy serialization omits terrain: {text}"
    );

    let (dir, path) = temp_dabiscene_path("legacy");
    std::fs::write(&path, &text).expect("scene file writes");
    let loaded = load_scene_any(&path).expect("legacy .dabiscene must load");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(loaded.scene.meshes.len(), 1);
    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    assert_eq!(draws.len(), 1);
    assert_eq!(draws[0].mesh_index, 0);
}

#[test]
fn load_scene_from_pak_scan_expands_terrain_entry() {
    let spec = terrain_spec();
    let mut file = SceneFile::new(one_mesh_scene());
    file.terrain = Some(spec);
    let payload = serde_json::to_vec(&file).expect("scene file serializes");
    let key = dabi_assets::CookKey::compute(b"terrain-scene", "test", "1", "", 1, "desktop");
    let bytes = dabi_assets::build_pack(&[(key, payload)]).expect("test pack builds");

    let loaded = load_scene_from_pak(&bytes).expect("pack scene with terrain must load");
    assert_eq!(loaded.scene.meshes.len(), 2);
    let draws = runtime_mesh_draws(
        &loaded.scene,
        &loaded,
        &PlaybackState::default(),
        &OrbitState::default(),
        1.0,
        None,
    );
    assert_eq!(draws.len(), 2);
    assert_eq!(draws[1].mesh_index, 1);
    assert_eq!(draws[1].base_color, spec.base_color);
}
