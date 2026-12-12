//! Headless tests for editor autosave/recovery (v1): the timed
//! autosave ([`advance_autosave`]) writing the `.dabiscene`
//! envelope next to the settings file, the coarse dirty
//! definition ([`autosave_is_dirty`]), the explicit startup
//! recovery offer ([`EditorState::pending_recovery`] +
//! [`restore_pending_recovery`] / [`discard_pending_recovery`]),
//! the manual-save clear ([`apply_save_action`]), and the corrupt
//! autosave path. Every state is built on an explicit temp
//! settings path — never the developer's real config — and elapsed
//! time is injected through the pure advance fn (no sleeping).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dabi_asset_types::{CanonicalScene, MeshData, NodeData};
use dabi_editor::{
    AUTOSAVE_FILE_NAME, AUTOSAVE_INTERVAL, EditorState, LoadedScene, SceneDocument,
    ScriptAttachment, ScriptRef, TerrainSpec, TranslationEditSignals, advance_autosave,
    apply_save_action, attach_script, autosave_due, autosave_is_dirty, autosave_path_from,
    discard_pending_recovery, restore_pending_recovery, set_terrain_spec, try_replace_model,
    update_translation_edit_session,
};

/// Unique temp directory per test (pid + label + counter +
/// nanos), removed on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "dabi-autosave-recovery-{label}-{}-{unique}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.path.join(name);
        std::fs::write(&path, text).expect("write fixture");
        path
    }

    /// Production-shaped settings path (`<dir>/dabi-studio/settings.json`);
    /// the parent directory is intentionally not pre-created.
    fn settings_path(&self) -> PathBuf {
        self.path.join("dabi-studio").join("settings.json")
    }

    fn autosave_path(&self) -> PathBuf {
        autosave_path_from(&self.settings_path())
    }

    fn state(&self) -> EditorState {
        EditorState::new_with_settings_path(self.settings_path())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

const SCRIPT: &str = "function on_update(entity, dt) end\n";

/// The autosaved translation the recovery scenario writes.
const AUTOSAVED_TRANSLATION: [f32; 3] = [4.5, -2.25, 7.0];

fn node(name: &str, translation: [f32; 3]) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        ..NodeData::default()
    }
}

fn canonical(name: &str, nodes: Vec<NodeData>) -> CanonicalScene {
    CanonicalScene {
        name: name.to_owned(),
        nodes,
        meshes: vec![MeshData {
            name: "cube".to_owned(),
            positions: vec![[0.0; 3]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min: [-0.5; 3],
            bounds_max: [0.5; 3],
            ..MeshData::default()
        }],
        ..CanonicalScene::default()
    }
}

fn loaded_with(scene_name: &str, nodes: Vec<NodeData>, source_path: PathBuf) -> LoadedScene {
    LoadedScene {
        scene: canonical(scene_name, nodes),
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path,
    }
}

/// Distinctive valid terrain spec (inside every generation range,
/// so the envelope clamp keeps it verbatim).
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

fn load(state: &mut EditorState, doc: &mut SceneDocument, loaded: LoadedScene) {
    try_replace_model(state, doc, Ok(loaded));
    assert_eq!(state.load_error, None);
    assert!(doc.loaded.is_some(), "scene replaced into the document");
}

/// Edit a node's translation the way the Inspector does: the scene
/// value is written first, then one journal transaction commits
/// the before/after pair (bumping the journal revision the
/// autosave dirty check keys on).
fn edit_translation_journaled(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    node_index: usize,
    after: [f32; 3],
) {
    let before = doc.loaded.as_ref().expect("scene loaded").scene.nodes[node_index].translation;
    doc.loaded.as_mut().expect("scene loaded").scene.nodes[node_index].translation = after;
    let executed = update_translation_edit_session(
        &mut state.translation_edit_session,
        &mut state.journal,
        doc,
        node_index,
        before,
        after,
        TranslationEditSignals {
            changed: true,
            ..TranslationEditSignals::default()
        },
        &mut state.camera_target,
        None,
        &mut state.load_error,
    );
    assert!(executed, "translation edit must journal");
}

fn translation_bits(state_doc: &SceneDocument, node_index: usize) -> [u32; 3] {
    state_doc.loaded.as_ref().expect("scene loaded").scene.nodes[node_index]
        .translation
        .map(f32::to_bits)
}

/// Write one autosaved document (translation edit + terrain spec +
/// one script attachment on node "mover") through the timed
/// advance fn, using a state that is then dropped — the
/// crash-recovery fixture for the startup tests. Returns the
/// script path the attachment points at.
fn write_autosave_scenario(dir: &TempDir) -> PathBuf {
    let script = dir.write("mover.luau", SCRIPT);
    let mut state = dir.state();
    assert_eq!(
        state.pending_recovery, None,
        "no autosave before the scenario"
    );
    set_terrain_spec(&mut state, sample_spec());
    assert!(attach_script(&mut state, 0, &script), "attach mover script");

    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "autosave_scene",
            vec![node("mover", [0.0, 0.0, 0.0])],
            dir.path.join("Scene.glb"),
        ),
    );
    edit_translation_journaled(&mut state, &mut doc, 0, AUTOSAVED_TRANSLATION);
    assert!(
        advance_autosave(&mut state, &doc, AUTOSAVE_INTERVAL.as_secs_f32()),
        "scenario autosave must write when due"
    );
    assert!(dir.autosave_path().is_file(), "scenario autosave exists");
    script
}

#[test]
fn autosave_path_is_settings_sibling_and_respects_custom_path() {
    assert_eq!(
        autosave_path_from(Path::new("/x/dabi-studio/settings.json")),
        Path::new("/x/dabi-studio/autosave.dabiscene")
    );
    assert_eq!(
        autosave_path_from(Path::new("cfg/custom/my-settings.json")),
        Path::new("cfg/custom/autosave.dabiscene")
    );
    assert_eq!(
        autosave_path_from(Path::new("settings.json")),
        Path::new(AUTOSAVE_FILE_NAME)
    );
    assert_eq!(
        autosave_path_from(Path::new("/settings.json")),
        Path::new("/autosave.dabiscene")
    );
    assert_eq!(AUTOSAVE_INTERVAL, Duration::from_secs(120));
}

#[test]
fn not_due_before_interval_due_after_and_clean_after_write() {
    let dir = TempDir::new("due");
    // No document loaded: never dirty, never writes, whatever the
    // accumulated elapsed time.
    let mut idle_state = dir.state();
    let idle_doc = SceneDocument::default();
    assert!(!advance_autosave(
        &mut idle_state,
        &idle_doc,
        AUTOSAVE_INTERVAL.as_secs_f32() * 10.0
    ));
    assert!(!dir.autosave_path().exists());

    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "due_scene",
            vec![node("mover", [0.0; 3])],
            dir.path.join("Scene.glb"),
        ),
    );
    edit_translation_journaled(&mut state, &mut doc, 0, [1.0, 2.0, 3.0]);
    assert!(autosave_is_dirty(&state, &doc));

    let almost = AUTOSAVE_INTERVAL
        .checked_sub(Duration::from_secs(1))
        .expect("interval exceeds one second")
        .as_secs_f32();
    assert!(
        !advance_autosave(&mut state, &doc, almost),
        "not due before the interval"
    );
    assert!(!autosave_due(&state, &doc));
    assert!(!dir.autosave_path().exists());

    assert!(
        advance_autosave(&mut state, &doc, 1.0),
        "due once the interval is reached"
    );
    assert!(dir.autosave_path().is_file());
    assert!(
        !autosave_is_dirty(&state, &doc),
        "a written autosave re-captures the baseline"
    );
    assert_eq!(state.autosave_elapsed, Duration::ZERO);
    assert!(!autosave_due(&state, &doc));

    // Clean documents never rewrite, however much time passes.
    let written = std::fs::read(dir.autosave_path()).expect("read autosave");
    assert!(!advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32() * 4.0
    ));
    assert_eq!(
        std::fs::read(dir.autosave_path()).expect("reread autosave"),
        written,
        "clean tick must not rewrite the autosave file"
    );
}

#[test]
fn invalid_dt_ticks_are_ignored() {
    let dir = TempDir::new("invalid-dt");
    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "dt_scene",
            vec![node("mover", [0.0; 3])],
            dir.path.join("Scene.glb"),
        ),
    );
    edit_translation_journaled(&mut state, &mut doc, 0, [1.0, 0.0, 0.0]);

    for dt in [f32::NAN, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            !advance_autosave(&mut state, &doc, dt),
            "dt {dt} must be ignored"
        );
    }
    assert_eq!(state.autosave_elapsed, Duration::ZERO);
    assert!(!dir.autosave_path().exists());
}

#[test]
fn pie_active_skips_autosave_without_accumulating() {
    let dir = TempDir::new("pie");
    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "pie_scene",
            vec![node("mover", [0.0; 3])],
            dir.path.join("Scene.glb"),
        ),
    );
    edit_translation_journaled(&mut state, &mut doc, 0, [2.0, 0.0, 0.0]);

    state.pie_active = true;
    assert!(!advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32() * 10.0
    ));
    assert_eq!(
        state.autosave_elapsed,
        Duration::ZERO,
        "PIE time must not accumulate toward the interval"
    );
    assert!(
        !dir.autosave_path().exists(),
        "PIE must never reach the autosave file"
    );

    state.pie_active = false;
    assert!(advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));
    assert!(dir.autosave_path().is_file());
}

#[test]
fn terrain_and_script_only_changes_count_dirty() {
    // Terrain edits and script attach/detach are not journaled;
    // the fingerprint halves of `autosave_is_dirty` must catch
    // them on their own.
    let dir = TempDir::new("fingerprint");
    let script = dir.write("mover.luau", SCRIPT);
    let loaded = loaded_with(
        "fingerprint_scene",
        vec![node("mover", [0.0; 3])],
        dir.path.join("Scene.glb"),
    );

    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    load(&mut state, &mut doc, loaded);
    let loaded_ref = doc.loaded.as_ref().expect("scene loaded");
    apply_save_action(&mut state, loaded_ref).expect("manual save must succeed");
    assert!(
        !autosave_is_dirty(&state, &doc),
        "clean right after a manual save"
    );

    let revision = state.journal.revision();
    set_terrain_spec(&mut state, sample_spec());
    assert_eq!(
        state.journal.revision(),
        revision,
        "terrain edits do not journal"
    );
    assert!(
        autosave_is_dirty(&state, &doc),
        "terrain-only change is dirty"
    );
    assert!(advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));
    assert!(!autosave_is_dirty(&state, &doc));

    assert!(attach_script(&mut state, 0, &script));
    assert_eq!(
        state.journal.revision(),
        revision,
        "script attach does not journal"
    );
    assert!(
        autosave_is_dirty(&state, &doc),
        "script-only change is dirty"
    );
    assert!(advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));

    let file = dabi_scene::load_scene_file_envelope(&dir.autosave_path()).expect("reload autosave");
    assert_eq!(file.terrain, Some(sample_spec()));
    assert_eq!(
        file.scripts,
        vec![ScriptRef {
            node_name: "mover".to_owned(),
            script_path: script.to_str().expect("fixture path is UTF-8").to_owned(),
        }]
    );
}

#[test]
fn autosave_roundtrip_preserves_translation_terrain_and_scripts() {
    let dir = TempDir::new("roundtrip");
    // The settings parent does not exist yet: the autosave write
    // must create it (like the settings save does).
    assert!(!dir.settings_path().parent().expect("parent").exists());

    let script = write_autosave_scenario(&dir);
    let autosave_path = dir.autosave_path();
    assert_eq!(
        autosave_path,
        dir.path.join("dabi-studio").join("autosave.dabiscene")
    );

    let file =
        dabi_scene::load_scene_file_envelope(&autosave_path).expect("read autosave envelope");
    assert_eq!(file.scene.name, "autosave_scene");
    assert_eq!(file.scene.nodes.len(), 1);
    assert_eq!(
        file.scene.nodes[0].translation.map(f32::to_bits),
        AUTOSAVED_TRANSLATION.map(f32::to_bits),
        "journaled translation edit survives the autosave roundtrip bit-for-bit"
    );
    assert_eq!(file.terrain, Some(sample_spec()));
    assert_eq!(
        file.scripts,
        vec![ScriptRef {
            node_name: "mover".to_owned(),
            script_path: script.to_str().expect("fixture path is UTF-8").to_owned(),
        }]
    );
}

#[test]
fn recovery_offer_at_construction_restore_applies_envelope_and_consumes_file() {
    let dir = TempDir::new("restore");
    let script = write_autosave_scenario(&dir);
    let autosave_path = dir.autosave_path();

    // Fresh state = the restarted editor: the offer is present but
    // nothing has been applied yet.
    let mut state = dir.state();
    assert_eq!(state.pending_recovery, Some(autosave_path.clone()));
    let info = state
        .pending_recovery_info
        .as_ref()
        .expect("banner summary captured");
    assert_eq!(info.scene_name, "autosave_scene");
    assert_eq!(info.mesh_count, 1);
    assert_eq!(info.node_count, 1);
    assert!(info.modified.is_some(), "banner shows the autosave mtime");
    assert_eq!(state.autosave_load_error, None);

    // A host-seeded document (direct assignment, the main.rs
    // startup shape) wins until the explicit restore: the offer
    // survives it.
    let mut doc = SceneDocument {
        loaded: Some(loaded_with(
            "seed_scene",
            vec![node("seed", [9.0, 9.0, 9.0])],
            dir.path.join("Seed.glb"),
        )),
    };
    assert_eq!(state.pending_recovery, Some(autosave_path.clone()));

    assert!(
        restore_pending_recovery(&mut state, &mut doc),
        "explicit restore applies"
    );
    let restored = doc.loaded.as_ref().expect("restored scene");
    assert_eq!(restored.scene.name, "autosave_scene");
    assert_eq!(restored.scene.nodes[0].name, "mover");
    assert_eq!(
        restored.scene.nodes[0].translation.map(f32::to_bits),
        AUTOSAVED_TRANSLATION.map(f32::to_bits)
    );
    assert_eq!(
        state.terrain_spec,
        Some(sample_spec()),
        "terrain restored from the envelope"
    );
    assert_eq!(
        state.script_attachments,
        vec![ScriptAttachment {
            node_index: 0,
            path: script.clone(),
        }],
        "script attachment restored from the envelope"
    );
    assert_eq!(state.load_error, None);

    // Consumed: file deleted, offer cleared, document clean.
    assert!(!autosave_path.exists(), "a consumed autosave is deleted");
    assert_eq!(state.pending_recovery, None);
    assert_eq!(state.pending_recovery_info, None);
    assert!(!advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32() * 4.0
    ));
    assert!(!autosave_path.exists());
    assert!(
        !restore_pending_recovery(&mut state, &mut doc),
        "nothing left to restore"
    );
}

#[test]
fn recovery_discard_removes_file_and_leaves_document_unchanged() {
    let dir = TempDir::new("discard");
    write_autosave_scenario(&dir);
    let autosave_path = dir.autosave_path();

    let mut state = dir.state();
    assert_eq!(state.pending_recovery, Some(autosave_path.clone()));
    let doc = SceneDocument {
        loaded: Some(loaded_with(
            "seed_scene",
            vec![node("seed", [9.0, 9.0, 9.0])],
            dir.path.join("Seed.glb"),
        )),
    };

    assert!(discard_pending_recovery(&mut state));
    assert!(!autosave_path.exists(), "discard deletes the autosave file");
    assert_eq!(state.pending_recovery, None);
    assert_eq!(state.pending_recovery_info, None);
    assert_eq!(
        translation_bits(&doc, 0),
        [9.0, 9.0, 9.0].map(f32::to_bits),
        "the current document is untouched by a discard"
    );
    assert_eq!(state.terrain_spec, None);
    assert!(
        !discard_pending_recovery(&mut state),
        "second discard has nothing to do"
    );
}

#[test]
fn opening_a_scene_through_try_replace_clears_the_offer_but_keeps_the_file() {
    let dir = TempDir::new("open-clears");
    write_autosave_scenario(&dir);
    let autosave_path = dir.autosave_path();

    let mut state = dir.state();
    assert!(state.pending_recovery.is_some());
    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "opened_scene",
            vec![node("opened", [1.0; 3])],
            dir.path.join("Opened.glb"),
        ),
    );
    assert_eq!(
        state.pending_recovery, None,
        "the open supersedes the offer"
    );
    assert_eq!(state.pending_recovery_info, None);
    assert_eq!(state.autosave_load_error, None);
    assert!(
        autosave_path.is_file(),
        "the funnel clears the offer only; the file itself stays for a later explicit decision"
    );
    assert!(
        discard_pending_recovery(&mut state),
        "the leftover file is still discardable"
    );
    assert!(!autosave_path.exists());
}

#[test]
fn manual_save_clears_autosave_and_marks_document_clean() {
    let dir = TempDir::new("manual-save");
    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "save_scene",
            vec![node("mover", [0.0; 3])],
            dir.path.join("Scene.glb"),
        ),
    );
    edit_translation_journaled(&mut state, &mut doc, 0, [3.0, 2.0, 1.0]);
    assert!(advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));
    assert!(dir.autosave_path().is_file());

    let loaded_ref = doc.loaded.as_ref().expect("scene loaded");
    let target = apply_save_action(&mut state, loaded_ref).expect("manual save must succeed");
    assert_eq!(target, dir.path.join("Scene.dabiscene"));
    assert!(target.is_file());
    assert!(
        !dir.autosave_path().exists(),
        "a saved document makes the autosave obsolete"
    );
    assert_eq!(state.pending_recovery, None);
    assert!(
        !autosave_is_dirty(&state, &doc),
        "baseline re-captured at the manual save"
    );

    assert!(!advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32() * 4.0
    ));
    assert!(
        !dir.autosave_path().exists(),
        "a clean tick must not recreate the autosave"
    );
}

#[test]
fn corrupt_autosave_is_flagged_not_applied_and_discardable() {
    let dir = TempDir::new("corrupt");
    let settings_path = dir.settings_path();
    let autosave_path = dir.autosave_path();
    std::fs::create_dir_all(autosave_path.parent().expect("parent")).expect("create settings dir");
    std::fs::write(&autosave_path, b"\xff\xfe not a scene {{{").expect("write garbage autosave");

    let mut state = EditorState::new_with_settings_path(settings_path);
    assert_eq!(
        state.pending_recovery, None,
        "corrupt autosave must not offer recovery"
    );
    assert_eq!(state.pending_recovery_info, None);
    let error = state
        .autosave_load_error
        .as_ref()
        .expect("unreadable flag set at construction");
    assert!(
        error.contains("autosave unreadable"),
        "error names the failure: {error}"
    );
    assert!(
        autosave_path.is_file(),
        "the corrupt file is left on disk at construction"
    );

    let mut doc = SceneDocument::default();
    assert!(!restore_pending_recovery(&mut state, &mut doc));
    assert!(doc.loaded.is_none(), "nothing was applied");

    assert!(discard_pending_recovery(&mut state));
    assert!(!autosave_path.exists(), "discard removes the corrupt file");
    assert_eq!(state.autosave_load_error, None);
}

#[test]
fn failed_autosave_sets_error_once_keeps_dirty_and_recovers() {
    let dir = TempDir::new("write-failure");
    // Block the autosave directory with a regular file so every
    // write fails at parent creation.
    let blocker = dir.path.join("blocked");
    std::fs::write(&blocker, b"not a directory").expect("write blocker file");
    let settings_path = blocker.join("settings.json");
    let autosave_path = autosave_path_from(&settings_path);

    let mut state = EditorState::new_with_settings_path(settings_path);
    assert_eq!(state.pending_recovery, None);
    assert_eq!(state.autosave_load_error, None);
    let mut doc = SceneDocument::default();
    load(
        &mut state,
        &mut doc,
        loaded_with(
            "fail_scene",
            vec![node("mover", [0.0; 3])],
            dir.path.join("Scene.glb"),
        ),
    );
    edit_translation_journaled(&mut state, &mut doc, 0, [5.0, 0.0, 0.0]);

    assert!(!advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));
    let first_error = state
        .autosave_error
        .clone()
        .expect("write failure is surfaced once");
    assert!(
        first_error.contains("autosave failed"),
        "error text: {first_error}"
    );
    assert!(
        autosave_is_dirty(&state, &doc),
        "still dirty after a failed write"
    );
    assert_eq!(
        state.autosave_elapsed,
        Duration::ZERO,
        "retry is interval-gated, not per-frame"
    );

    assert!(!advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));
    assert_eq!(
        state.autosave_error.as_deref(),
        Some(first_error.as_str()),
        "the first failure text wins until a success clears it"
    );
    assert!(!autosave_path.exists());

    // Unblock: the next due tick writes and clears the status.
    std::fs::remove_file(&blocker).expect("remove blocker");
    std::fs::create_dir(&blocker).expect("create autosave dir");
    assert!(advance_autosave(
        &mut state,
        &doc,
        AUTOSAVE_INTERVAL.as_secs_f32()
    ));
    assert_eq!(state.autosave_error, None);
    assert!(autosave_path.is_file());
    assert!(!autosave_is_dirty(&state, &doc));
}
