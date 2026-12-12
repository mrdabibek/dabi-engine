//! Headless tests for editor terrain authoring: the envelope
//! terrain spec held on [`EditorState::terrain_spec`], its pure
//! add/remove/edit-clamping helpers, and the save/load wiring
//! through the Inspector save action ([`apply_save_action`], which
//! now writes the envelope via `dabi_scene::save_scene_file`) and
//! the envelope open pair ([`open_scene_envelope`] +
//! [`apply_open_scene_envelope`]). No GUI/GPU: file I/O happens in
//! unique temp dirs only.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_editor::{
    EditorState, MIN_TERRAIN_SIZE_REPAIR, SceneDocument, TerrainSpec, add_terrain,
    apply_open_scene_envelope, apply_save_action, clamped_terrain_spec, load_scene,
    load_scene_file, open_scene_envelope, remove_terrain, sanitize_terrain_spec, set_terrain_spec,
    try_replace_model,
};

/// Unique temp subdir under `std::env::temp_dir`, removed on drop
/// (pid + tag + counter; no `tempfile` dependency).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "dabi_editor_terrain_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn box_glb_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb")
}

/// Fresh state backed by a unique, nonexistent temp settings
/// path (pid + counter; no directory is created — loading a
/// missing settings file yields empty recents). Tests must never
/// read the developer's real config via the production
/// constructors (both route through the env-derived default
/// settings path).
fn test_editor_state() -> EditorState {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    EditorState::new_with_settings_path(
        std::env::temp_dir()
            .join(format!(
                "dabi-editor-terrain-tests-{}-{n}",
                std::process::id()
            ))
            .join("settings.json"),
    )
}

/// Distinctive valid spec (all generation ranges satisfied).
fn sample_spec() -> TerrainSpec {
    TerrainSpec {
        size: 20.0,
        resolution: 64,
        seed: 12345,
        octaves: 3,
        base_height: 1.25,
        amplitude: 2.5,
        base_color: [0.1, 0.2, 0.3, 1.0],
    }
}

#[test]
fn default_none_add_gives_default_remove_gives_none() {
    let mut state = test_editor_state();
    assert_eq!(state.terrain_spec, None, "fresh state has no terrain");

    add_terrain(&mut state);
    let spec = state.terrain_spec.expect("add sets a spec");
    assert_eq!(spec, TerrainSpec::default());
    assert_eq!(spec.size.to_bits(), 32.0_f32.to_bits());
    assert_eq!(spec.resolution, 32);
    assert_eq!(spec.seed, 1);
    assert_eq!(spec.octaves, 4);
    assert_eq!(spec.base_height.to_bits(), 0.0_f32.to_bits());
    assert_eq!(spec.amplitude.to_bits(), 4.0_f32.to_bits());
    assert_eq!(spec.base_color, [0.4, 0.8, 0.3, 1.0]);

    // Add again replaces with the default (documented fn semantics;
    // the UI only offers Add while None).
    set_terrain_spec(&mut state, sample_spec());
    assert_eq!(state.terrain_spec, Some(sample_spec()));
    add_terrain(&mut state);
    assert_eq!(state.terrain_spec, Some(TerrainSpec::default()));

    remove_terrain(&mut state);
    assert_eq!(state.terrain_spec, None);
    remove_terrain(&mut state);
    assert_eq!(state.terrain_spec, None, "remove on None stays None");
}

#[test]
fn editing_clamps_to_terrain_generation_ranges() {
    // Bounds mirror dabi_render terrain validation
    // (`MAX_TERRAIN_RESOLUTION = 512`, `MAX_TERRAIN_OCTAVES = 8`,
    // finite size > 0, finite amplitude >= 0, finite
    // base_height ± amplitude; any u32 seed).
    let mut state = test_editor_state();
    set_terrain_spec(
        &mut state,
        TerrainSpec {
            size: 0.0,
            resolution: 0,
            seed: u32::MAX,
            octaves: 0,
            base_height: f32::NAN,
            amplitude: -1.0,
            base_color: [f32::NAN, 0.5, f32::INFINITY, 1.0],
        },
    );
    let spec = state.terrain_spec.expect("set stores a spec");
    assert_eq!(spec.size.to_bits(), MIN_TERRAIN_SIZE_REPAIR.to_bits());
    assert_eq!(spec.resolution, 1, "resolution 0 clamps to the 1 floor");
    assert_eq!(spec.seed, u32::MAX, "any u32 seed is valid, untouched");
    assert_eq!(spec.octaves, 1, "octaves 0 clamps to the 1 floor");
    assert_eq!(spec.base_height.to_bits(), 0.0_f32.to_bits());
    assert_eq!(spec.amplitude.to_bits(), 0.0_f32.to_bits());
    assert_eq!(spec.base_color, [0.0, 0.5, 0.0, 1.0]);

    let clamped = clamped_terrain_spec(TerrainSpec {
        size: f32::NAN,
        resolution: 9999,
        octaves: 99,
        amplitude: f32::INFINITY,
        base_height: f32::NEG_INFINITY,
        ..TerrainSpec::default()
    });
    assert_eq!(clamped.size.to_bits(), MIN_TERRAIN_SIZE_REPAIR.to_bits());
    assert_eq!(clamped.resolution, 512, "resolution caps at 512");
    assert_eq!(clamped.octaves, 8, "octaves cap at 8");
    assert_eq!(clamped.amplitude.to_bits(), 0.0_f32.to_bits());
    assert_eq!(clamped.base_height.to_bits(), 0.0_f32.to_bits());

    // Boundary values are valid and preserved; a finite positive
    // size below the repair minimum is kept (repair != clamp).
    let valid = TerrainSpec {
        size: 0.5,
        resolution: 512,
        octaves: 8,
        ..sample_spec()
    };
    let kept = clamped_terrain_spec(valid);
    assert_eq!(kept, valid);
    assert_eq!(kept.size.to_bits(), valid.size.to_bits());

    // base_height ± amplitude overflow: base repairs to 0.0 while
    // the (finite) amplitude is preserved.
    let overflow = clamped_terrain_spec(TerrainSpec {
        base_height: 3.0e38,
        amplitude: 3.0e38,
        ..TerrainSpec::default()
    });
    assert_eq!(overflow.base_height.to_bits(), 0.0_f32.to_bits());
    assert_eq!(overflow.amplitude.to_bits(), 3.0e38_f32.to_bits());

    // sanitize_terrain_spec is the same surgery in place.
    let mut direct = TerrainSpec {
        resolution: 0,
        ..TerrainSpec::default()
    };
    sanitize_terrain_spec(&mut direct);
    assert_eq!(direct.resolution, 1);
}

#[test]
fn inspector_save_writes_terrain_envelope_and_open_restores_it() {
    let dir = TempDir::new("save_with_terrain");
    let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
    loaded.source_path = dir.path.join("Box.glb");
    let scene_name = loaded.scene.name.clone();

    let mut state = test_editor_state();
    add_terrain(&mut state);
    set_terrain_spec(&mut state, sample_spec());
    let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
    assert_eq!(target, dir.path.join("Box.dabiscene"));
    let raw = std::fs::read_to_string(&target).expect("read saved envelope");
    assert!(
        raw.contains("\"terrain\""),
        "envelope carries terrain: {raw}"
    );

    // The open pair reads the spec back and installs it in state.
    let (opened, spec, scripts) = open_scene_envelope(&target).expect("open saved envelope");
    assert_eq!(spec, Some(sample_spec()));
    assert_eq!(scripts, Vec::new(), "no script attachments were saved");
    assert_eq!(opened.scene.name, scene_name);

    let mut fresh = test_editor_state();
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut fresh, &mut doc, Ok((opened, spec, scripts)));
    assert_eq!(
        fresh.terrain_spec,
        Some(sample_spec()),
        "open restores the envelope spec into state"
    );
    assert!(doc.loaded.is_some(), "scene replaced into the document");
    assert_eq!(fresh.load_error, None);
}

#[test]
fn save_without_terrain_writes_no_key_and_open_sets_none() {
    let dir = TempDir::new("save_without_terrain");
    let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
    loaded.source_path = dir.path.join("Plain.glb");

    let mut state = test_editor_state();
    assert_eq!(state.terrain_spec, None);
    let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
    let raw = std::fs::read_to_string(&target).expect("read saved envelope");
    assert!(
        !raw.contains("\"terrain\""),
        "terrain-less save must not serialize the key: {raw}"
    );

    // Opening that envelope over a state holding a spec clears it
    // to None (the envelope is the truth on this load path).
    let mut holding = test_editor_state();
    set_terrain_spec(&mut holding, sample_spec());
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut holding, &mut doc, open_scene_envelope(&target));
    assert_eq!(holding.terrain_spec, None);
    assert!(doc.loaded.is_some());
}

#[test]
fn legacy_scene_load_paths_leave_terrain_spec_untouched_documented_v1_limit() {
    // Documented v1 split (see `EditorState::terrain_spec` docs):
    // load_scene_file + try_replace_model (Assets click, host
    // initial loads, hub opens) know only the canonical scene and
    // never touch the envelope spec — only apply_open_scene_envelope
    // installs/clears it.
    let mut state = test_editor_state();
    set_terrain_spec(&mut state, sample_spec());
    let mut doc = SceneDocument::default();
    try_replace_model(&mut state, &mut doc, load_scene_file(&box_glb_path()));
    assert!(
        doc.loaded.is_some(),
        "legacy load path still loads the scene"
    );
    assert_eq!(state.load_error, None);
    assert_eq!(
        state.terrain_spec,
        Some(sample_spec()),
        "legacy path leaves the spec untouched in v1"
    );

    // A failed envelope open likewise leaves the spec untouched and
    // only records the load error.
    apply_open_scene_envelope(
        &mut state,
        &mut doc,
        Err("unsupported scene file extension: txt".to_owned()),
    );
    assert_eq!(
        state.load_error.as_deref(),
        Some("unsupported scene file extension: txt")
    );
    assert_eq!(state.terrain_spec, Some(sample_spec()));
}

#[test]
fn open_envelope_glb_returns_none_spec() {
    let (loaded, spec, scripts) =
        open_scene_envelope(&box_glb_path()).expect("Box.glb opens as envelope");
    assert_eq!(spec, None, "GLB carries no envelope terrain spec");
    assert_eq!(scripts, Vec::new(), "GLB carries no envelope scripts");
    assert_eq!(loaded.scene.meshes.len(), 1);
}
