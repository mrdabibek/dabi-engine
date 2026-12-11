//! Integration tests for deterministic `.dabiscene` save/load.
//!
//! Temp directories live under `std::env::temp_dir()` with unique names
//! (pid + clock + counter) and are removed best-effort on drop — no
//! `tempfile` dependency in this slice.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_scene::{SceneError, load_scene, save_scene, scene_from_json, scene_to_json};
use dabi_scene_types::{SCENE_FORMAT_VERSION, SceneFormatError};

/// A unique temp directory, removed best-effort on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dabi_scene_test_{label}_{}_{nanos}_{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create unique temp dir for test");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// True if any `*.tmp` file from an atomic save lingers in the dir.
    fn has_tmp_file(&self) -> bool {
        let entries = std::fs::read_dir(&self.path).expect("read test temp dir");
        entries
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// One mesh (known positions/indices/bounds), one node referencing it,
/// one material. All floats are exactly representable dyadic values.
fn populated_scene(name: &str) -> CanonicalScene {
    let positions: Vec<[f32; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let mesh = MeshData {
        name: "quad".to_string(),
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 2, 1, 3],
        bounds_min: [0.0, 0.0, 0.0],
        bounds_max: [1.0, 1.0, 0.0],
        positions,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    };
    let node = NodeData {
        name: "quad_node".to_string(),
        translation: [1.5, -0.5, 2.0],
        // Unit quaternion (all components 0.5), exactly representable.
        rotation_xyzw: [0.5, 0.5, 0.5, 0.5],
        scale: [2.0, 0.5, 1.0],
        mesh: Some(0),
        skin: None,
        children: Vec::new(),
        prefab_source: None,
        prefab_overrides: Vec::new(),
    };
    let material = MaterialData {
        name: "matte".to_string(),
        base_color_factor: [0.25, 0.5, 0.75, 1.0],
        base_color_texture: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
    };
    CanonicalScene {
        name: name.to_string(),
        nodes: vec![node],
        meshes: vec![mesh],
        materials: vec![material],
        textures: Vec::new(),
        animations: Vec::new(),
        skins: Vec::new(),
        audios: Vec::new(),
        bodies: Vec::new(),
        prefabs: Vec::new(),
    }
}

#[test]
fn empty_scene_save_load_roundtrip() {
    let dir = TempDir::new("empty");
    let path = dir.file("empty.dabiscene");
    let scene = CanonicalScene::default();

    save_scene(&path, &scene).expect("save empty scene");
    let loaded = load_scene(&path).expect("load empty scene");
    assert_eq!(loaded, scene);
}

#[test]
fn populated_scene_save_load_roundtrip() {
    let dir = TempDir::new("populated");
    let path = dir.file("populated.dabiscene");
    let scene = populated_scene("populated");

    save_scene(&path, &scene).expect("save populated scene");
    let loaded = load_scene(&path).expect("load populated scene");
    assert_eq!(loaded, scene);
}

#[test]
fn json_roundtrip_populated() {
    let scene = populated_scene("json");
    let text = scene_to_json(&scene).expect("serialize populated scene");
    // The envelope header is present and first.
    assert!(text.contains(&format!("\"format_version\": {SCENE_FORMAT_VERSION}")));
    let loaded = scene_from_json(&text).expect("parse serialized scene");
    assert_eq!(loaded, scene);
}

#[test]
fn deterministic_bytes_two_files_identical() {
    let dir = TempDir::new("deterministic");
    let scene = populated_scene("deterministic");
    let path_a = dir.file("a.dabiscene");
    let path_b = dir.file("b.dabiscene");

    save_scene(&path_a, &scene).expect("save first copy");
    save_scene(&path_b, &scene).expect("save second copy");

    let bytes_a = std::fs::read(&path_a).expect("read first copy");
    let bytes_b = std::fs::read(&path_b).expect("read second copy");
    assert_eq!(bytes_a, bytes_b, "same scene must serialize identically");
    // And byte-identical to the in-memory serialization.
    assert_eq!(
        bytes_a,
        scene_to_json(&scene).expect("serialize").into_bytes()
    );
}

#[test]
fn overwrite_replaces_previous_scene() {
    let dir = TempDir::new("overwrite");
    let path = dir.file("scene.dabiscene");
    let v1 = populated_scene("v1");
    let v2 = populated_scene("v2");

    save_scene(&path, &v1).expect("save v1");
    assert_eq!(load_scene(&path).expect("load v1"), v1);

    save_scene(&path, &v2).expect("save v2 over v1");
    assert_eq!(load_scene(&path).expect("load v2"), v2);
}

#[test]
fn corrupt_json_file_is_invalid_json() {
    let dir = TempDir::new("corrupt");
    let path = dir.file("corrupt.dabiscene");
    std::fs::write(&path, "this is not json {{{").expect("write corrupt file");

    let err = load_scene(&path).expect_err("corrupt file must fail to load");
    assert!(
        matches!(err, SceneError::InvalidJson(_)),
        "expected InvalidJson, got {err:?}"
    );
}

#[test]
fn wrong_format_version_is_unsupported() {
    let scene = populated_scene("versioned");
    let text = scene_to_json(&scene).expect("serialize scene");
    let needle = format!("\"format_version\": {SCENE_FORMAT_VERSION}");
    assert!(text.contains(&needle), "serialized text has version field");
    let tampered = text.replace(&needle, "\"format_version\": 999");

    let err = scene_from_json(&tampered).expect_err("version 999 must be rejected");
    assert_eq!(
        err_format(&err),
        Some(SceneFormatError::UnsupportedVersion(999)),
        "expected UnsupportedVersion(999), got {err:?}"
    );
}

fn err_format(err: &SceneError) -> Option<SceneFormatError> {
    match err {
        SceneError::Format(format_err) => Some(format_err.clone()),
        _ => None,
    }
}

#[test]
fn missing_file_is_io_error() {
    let dir = TempDir::new("missing");
    let path = dir.file("does_not_exist.dabiscene");

    let err = load_scene(&path).expect_err("missing file must fail to load");
    assert!(matches!(err, SceneError::Io(_)), "expected Io, got {err:?}");
}

#[test]
fn empty_string_is_error() {
    let err = scene_from_json("").expect_err("empty text must fail to parse");
    assert!(
        matches!(err, SceneError::InvalidJson(_)),
        "expected InvalidJson, got {err:?}"
    );
}

#[test]
fn successful_save_leaves_no_tmp_file() {
    let dir = TempDir::new("notmp");
    let path = dir.file("scene.dabiscene");

    save_scene(&path, &populated_scene("notmp")).expect("save scene");
    assert!(!dir.has_tmp_file(), "no .tmp file may linger after save");
}

#[test]
fn failed_save_leaves_previous_file_intact() {
    let dir = TempDir::new("failedsave");
    let path = dir.file("scene.dabiscene");
    let v1 = populated_scene("v1");
    save_scene(&path, &v1).expect("save valid v1");

    // Saving into a nonexistent directory must fail...
    let bad_path = dir.file("no_such_dir").join("scene.dabiscene");
    let err = save_scene(&bad_path, &populated_scene("v2"))
        .expect_err("save into nonexistent dir must fail");
    assert!(matches!(err, SceneError::Io(_)), "expected Io, got {err:?}");

    // ...leave the original file loadable as v1...
    assert_eq!(load_scene(&path).expect("original still loads"), v1);
    // ...and leave no temp file behind anywhere in the test dir.
    assert!(!dir.has_tmp_file(), "no .tmp file may linger after failure");
}
