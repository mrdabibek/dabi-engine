//! Headless tests for Luau script-attachment persistence in the
//! `.dabiscene` envelope: the Inspector save action
//! ([`apply_save_action`]) converts index-keyed
//! [`EditorState::script_attachments`] to name-keyed [`ScriptRef`]
//! records, and the envelope open pair ([`open_scene_envelope`] +
//! [`apply_open_scene_envelope`]) restores them by first-match node
//! name against the newly opened scene. No GUI/GPU: file I/O happens
//! in unique temp dirs only.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_asset_types::{CanonicalScene, MeshData, NodeData};
use dabi_editor::{
    EditorState, LoadedScene, SceneDocument, ScriptAttachment, ScriptRef,
    apply_open_scene_envelope, apply_save_action, attach_script, open_scene_envelope,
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
            "dabi-script-persistence-{label}-{}-{unique}-{nanos}",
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

    fn state(&self) -> EditorState {
        EditorState::new_with_settings_path(self.path.join("settings.toml"))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

const SCRIPT: &str = "function on_update(entity, dt) end\n";

fn node(name: &str) -> NodeData {
    NodeData {
        name: name.to_owned(),
        ..NodeData::default()
    }
}

fn canonical(nodes: Vec<NodeData>) -> CanonicalScene {
    CanonicalScene {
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

fn loaded_with(nodes: Vec<NodeData>, source_path: PathBuf) -> LoadedScene {
    LoadedScene {
        scene: canonical(nodes),
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path,
    }
}

/// Write an envelope fixture through `dabi_scene::save_scene_file`
/// (the same writer the editor save delegates to) and return its
/// path.
fn write_envelope(
    dir: &TempDir,
    file_name: &str,
    nodes: Vec<NodeData>,
    scripts: Vec<ScriptRef>,
) -> PathBuf {
    let mut file = dabi_scene::SceneFile::new(canonical(nodes));
    file.scripts = scripts;
    let path = dir.path.join(file_name);
    dabi_scene::save_scene_file(&path, &file).expect("save envelope fixture");
    path
}

fn script_ref(node_name: &str, path: &Path) -> ScriptRef {
    ScriptRef {
        node_name: node_name.to_owned(),
        script_path: path.to_str().expect("fixture paths are UTF-8").to_owned(),
    }
}

#[test]
fn inspector_save_persists_script_attachments_by_node_name() {
    let dir = TempDir::new("save-by-name");
    let a = dir.write("mover.luau", SCRIPT);
    let b = dir.write("enemy.luau", SCRIPT);
    let loaded = loaded_with(
        vec![node("primary"), node("mover"), node("enemy")],
        dir.path.join("Scene.glb"),
    );

    let mut state = dir.state();
    assert!(attach_script(&mut state, 1, &a), "attach mover script");
    assert!(attach_script(&mut state, 2, &b), "attach enemy script");
    // Out-of-range index: attach_script does not bounds-check, and
    // the save conversion silently skips it (no name to key by).
    assert!(attach_script(&mut state, 9, &a), "attach stale index");

    let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
    assert_eq!(target, dir.path.join("Scene.dabiscene"));
    let raw = std::fs::read_to_string(&target).expect("read saved envelope");
    assert!(
        raw.contains("\"scripts\""),
        "envelope carries scripts: {raw}"
    );

    let file = dabi_scene::load_scene_file_envelope(&target).expect("reload envelope");
    assert_eq!(
        file.scripts,
        vec![script_ref("mover", &a), script_ref("enemy", &b)],
        "attachments persist as name-keyed records in attach order, \
         paths verbatim, stale index skipped"
    );
}

#[test]
fn envelope_open_restores_attachments_by_name_at_new_indices() {
    let dir = TempDir::new("open-by-name");
    let a = dir.write("mover.luau", SCRIPT);
    let b = dir.write("enemy.luau", SCRIPT);

    // The records were saved when "mover" was node 1; in this
    // fixture scene it sits at index 2 (order shuffled). Resolution
    // is by name, so it must land on index 2 regardless. The final
    // duplicate record dedupes through the manual-attach rules.
    let path = write_envelope(
        &dir,
        "opened.dabiscene",
        vec![node("enemy"), node("primary"), node("mover")],
        vec![
            script_ref("mover", &a),
            script_ref("enemy", &b),
            script_ref("mover", &a),
        ],
    );

    let mut state = dir.state();
    // Stale attachment from a previous scene: the envelope open
    // replaces the list (envelope-is-truth, like terrain_spec).
    assert!(attach_script(&mut state, 0, &a), "seed stale attachment");
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut state, &mut doc, open_scene_envelope(&path));

    assert!(doc.loaded.is_some(), "scene replaced into the document");
    if let Some(loaded) = &doc.loaded {
        let names: Vec<&str> = loaded.scene.nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, vec!["enemy", "primary", "mover"]);
    }
    assert_eq!(
        state.script_attachments,
        vec![
            ScriptAttachment {
                node_index: 2,
                path: a.clone(),
            },
            ScriptAttachment {
                node_index: 0,
                path: b.clone(),
            },
        ],
        "restored by name at the new indices, duplicate deduped, stale replaced"
    );
    assert_eq!(state.script_attach_error, None);
}

#[test]
fn envelope_open_skips_unresolved_node_names_and_summarizes() {
    let dir = TempDir::new("open-unresolved");
    let a = dir.write("mover.luau", SCRIPT);
    let b = dir.write("enemy.luau", SCRIPT);
    let path = write_envelope(
        &dir,
        "opened.dabiscene",
        vec![node("primary"), node("mover"), node("enemy")],
        vec![
            script_ref("mover", &a),
            script_ref("ghost", &a),
            script_ref("enemy", &b),
        ],
    );

    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut state, &mut doc, open_scene_envelope(&path));

    assert_eq!(
        state.script_attachments,
        vec![
            ScriptAttachment {
                node_index: 1,
                path: a.clone(),
            },
            ScriptAttachment {
                node_index: 2,
                path: b.clone(),
            },
        ],
        "resolvable records applied, unresolved name skipped"
    );
    assert_eq!(
        state.script_attach_error.as_deref(),
        Some("1 script attachment(s) could not be restored")
    );
}

#[test]
fn envelope_open_skips_missing_script_files_and_summarizes() {
    let dir = TempDir::new("open-missing-file");
    let present = dir.write("present.luau", SCRIPT);
    let missing_one = dir.path.join("gone-one.luau");
    let missing_two = dir.path.join("gone-two.luau");
    assert!(!missing_one.exists() && !missing_two.exists());
    let path = write_envelope(
        &dir,
        "opened.dabiscene",
        vec![node("primary"), node("mover"), node("enemy")],
        vec![
            script_ref("mover", &missing_one),
            script_ref("enemy", &missing_two),
            script_ref("primary", &present),
        ],
    );

    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut state, &mut doc, open_scene_envelope(&path));

    assert_eq!(
        state.script_attachments,
        vec![ScriptAttachment {
            node_index: 0,
            path: present.clone(),
        }],
        "only the record whose file exists at restore time is applied"
    );
    assert_eq!(
        state.script_attach_error.as_deref(),
        Some("2 script attachment(s) could not be restored")
    );
}

#[test]
fn envelope_open_duplicate_node_names_first_match_wins() {
    let dir = TempDir::new("open-duplicate-names");
    let a = dir.write("twin.luau", SCRIPT);
    // CanonicalScene does not guarantee unique node names; the
    // documented resolution rule is first-match.
    let path = write_envelope(
        &dir,
        "opened.dabiscene",
        vec![node("primary"), node("twin"), node("twin")],
        vec![script_ref("twin", &a)],
    );

    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut state, &mut doc, open_scene_envelope(&path));

    assert_eq!(
        state.script_attachments,
        vec![ScriptAttachment {
            node_index: 1,
            path: a.clone(),
        }],
        "first node named twin (index 1) wins over index 2"
    );
    assert_eq!(state.script_attach_error, None);
}

#[test]
fn save_without_attachments_writes_no_scripts_key_and_state_unchanged() {
    let dir = TempDir::new("save-no-scripts");
    let loaded = loaded_with(
        vec![node("primary"), node("mover")],
        dir.path.join("Plain.glb"),
    );
    let mut state = dir.state();
    assert_eq!(state.script_attachments, Vec::<ScriptAttachment>::new());

    let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
    let raw = std::fs::read_to_string(&target).expect("read saved envelope");
    assert!(
        !raw.contains("\"scripts\""),
        "script-less save must not serialize the key: {raw}"
    );

    let file = dabi_scene::load_scene_file_envelope(&target).expect("reload envelope");
    assert_eq!(file.scripts, Vec::<ScriptRef>::new());
    assert!(
        state.script_attachments.is_empty(),
        "save leaves attachment state unchanged"
    );
}

#[test]
fn legacy_envelope_without_scripts_key_loads_attachments_unchanged() {
    let dir = TempDir::new("open-legacy");
    // An envelope written with no scripts is byte-shaped like a
    // pre-persistence legacy file: the key is absent entirely.
    let path = write_envelope(
        &dir,
        "legacy.dabiscene",
        vec![node("primary"), node("mover")],
        Vec::new(),
    );
    let raw = std::fs::read_to_string(&path).expect("read legacy envelope");
    assert!(
        !raw.contains("\"scripts\""),
        "legacy fixture has no scripts key: {raw}"
    );

    let mut state = dir.state();
    assert_eq!(state.script_attachments, Vec::<ScriptAttachment>::new());
    let mut doc = SceneDocument::default();
    apply_open_scene_envelope(&mut state, &mut doc, open_scene_envelope(&path));

    assert!(doc.loaded.is_some(), "legacy scene still loads");
    assert_eq!(state.load_error, None);
    assert!(
        state.script_attachments.is_empty(),
        "empty attachments stay empty on a legacy load"
    );
    assert_eq!(state.script_attach_error, None);
}
