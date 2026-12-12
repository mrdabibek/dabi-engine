//! Headless tests for per-entity Luau script attachments during
//! PIE (`dabi_editor` script-attach slice): attach validation /
//! dedupe / removal, PIE-session movement through the
//! `PieWorld` clone (the canonical document is never written),
//! stop-discards semantics, script-error containment, and denied
//! sandbox capabilities. No window/GPU: PIE is driven through
//! [`handle_pie_requests`] + [`step_pie`] exactly like the
//! in-crate PIE tests drive physics headless.

use dabi_asset_types::{CanonicalScene, MeshData, NodeData};
use dabi_editor::{
    EditorState, LoadedScene, PieWorld, SceneDocument, attach_script, handle_pie_requests,
    pie_viewport_mesh_draws, remove_script_attachment, script_attachments_for_node, step_pie,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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
            "dabi-script-attach-{label}-{}-{unique}-{nanos}",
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

const MOVER: &str = r"
function on_update(entity, dt)
    entity.position.x = entity.position.x + dt
end
";

const ON_START_MOVER: &str = r"
function on_start(entity)
    entity.position.x = 5
    entity.position.y = entity.position.y + 1
end
function on_update(entity, dt)
    entity.position.x = entity.position.x + dt
end
";

const BAD: &str = r#"
function on_update(entity, dt)
    dabi.log("bad-tick")
    error("boom")
end
"#;

const DENIED: &str = r#"
function on_update(entity, dt)
    os.execute("echo hi")
end
"#;

fn node(name: &str, translation: [f32; 3], mesh: Option<usize>) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
        mesh,
        ..NodeData::default()
    }
}

fn loaded_with(nodes: Vec<NodeData>) -> LoadedScene {
    LoadedScene {
        scene: CanonicalScene {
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
        },
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path: PathBuf::from("synthetic.glb"),
    }
}

/// Two-mesh scene: node 0 is the physics primary, node 1 the
/// scripted second mesh.
fn two_mesh_doc() -> SceneDocument {
    SceneDocument {
        loaded: Some(loaded_with(vec![
            node("primary", [0.0, 3.0, 0.0], Some(0)),
            node("mover", [1.0, 2.0, 3.0], Some(0)),
        ])),
    }
}

fn start_pie(state: &mut EditorState, pie: &mut Option<PieWorld>, doc: &SceneDocument) {
    state.pie_wants_start = true;
    handle_pie_requests(state, pie, &doc.loaded);
}

fn stop_pie(state: &mut EditorState, pie: &mut Option<PieWorld>, doc: &SceneDocument) {
    state.pie_wants_stop = true;
    handle_pie_requests(state, pie, &doc.loaded);
}

fn doc_node(doc: &SceneDocument, index: usize) -> &NodeData {
    &doc.loaded.as_ref().expect("doc loaded").scene.nodes[index]
}

#[test]
fn attach_missing_file_rejected_without_state_change() {
    let dir = TempDir::new("attach-missing");
    let mut state = dir.state();
    let missing = dir.path.join("nope.luau");
    assert!(!missing.exists());

    assert!(
        !attach_script(&mut state, 0, &missing),
        "missing file must be rejected"
    );
    assert!(
        state.script_attachments.is_empty(),
        "invalid attach changes nothing"
    );
    let error = state
        .script_attach_error
        .as_ref()
        .expect("attach error recorded");
    assert!(error.contains("attach failed"), "error text: {error}");
    assert!(error.contains("nope.luau"), "error names path: {error}");
}

#[test]
fn attach_valid_is_deduped_and_removable() {
    let dir = TempDir::new("attach-dedupe");
    let a = dir.write("a.luau", MOVER);
    let b = dir.write("b.luau", MOVER);
    let mut state = dir.state();

    assert!(attach_script(&mut state, 0, &a));
    assert_eq!(state.script_attachments.len(), 1);
    assert_eq!(state.script_attach_error, None);

    // Same path on the same node again: deduped (still one entry).
    assert!(attach_script(&mut state, 0, &a));
    assert_eq!(
        state.script_attachments.len(),
        1,
        "duplicate (node, path) must dedupe"
    );

    // Different path on same node, same path on different node.
    assert!(attach_script(&mut state, 0, &b));
    assert!(attach_script(&mut state, 1, &a));
    assert_eq!(script_attachments_for_node(&state, 0).len(), 2);
    assert_eq!(script_attachments_for_node(&state, 1).len(), 1);
    assert_eq!(script_attachments_for_node(&state, 9).len(), 0);

    // Remove works once, then reports false; wrong node too.
    assert!(remove_script_attachment(&mut state, 0, &a));
    assert_eq!(script_attachments_for_node(&state, 0).len(), 1);
    assert!(!remove_script_attachment(&mut state, 0, &a));
    assert!(!remove_script_attachment(&mut state, 7, &b));
    assert_eq!(state.script_attachments.len(), 2);
}

#[test]
fn pie_on_update_moves_scripted_node_and_viewport_draw() {
    let dir = TempDir::new("pie-moves");
    let mover = dir.write("mover.luau", MOVER);
    let mut state = dir.state();
    let doc = two_mesh_doc();
    assert!(attach_script(&mut state, 1, &mover));

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    assert!(state.pie_active && pie.is_some(), "PIE must start");

    // 30 fixed steps of 1/60 s -> 30 on_update calls -> +0.5 in x.
    let steps = 30;
    for _ in 0..steps {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }
    let pie_ref = pie.as_ref().expect("pie");
    let session = pie_ref.pie_scripts.as_ref().expect("script session");
    let trs = session.trs_for_node(1).expect("scripted node TRS");
    // 30 steps * (1/60 s) = 0.5 exactly (binary), so x: 1.0 -> 1.5.
    let expected_x = 1.5_f32;
    eprintln!(
        "pie script movement: x={} (expected {expected_x}), y={} z={}",
        trs.translation[0], trs.translation[1], trs.translation[2]
    );
    assert!(
        (trs.translation[0] - expected_x).abs() < 1e-3,
        "x must advance by steps*dt: got {}, want {expected_x}",
        trs.translation[0]
    );
    assert!(
        (trs.translation[1] - 2.0).abs() < 1e-6,
        "y unchanged: got {}",
        trs.translation[1]
    );
    assert!(
        (trs.translation[2] - 3.0).abs() < 1e-6,
        "z unchanged: got {}",
        trs.translation[2]
    );

    // The transform the PIE viewport renders for node 1 moved too.
    let loaded = doc.loaded.as_ref().expect("loaded");
    let draws = pie_viewport_mesh_draws(&loaded.scene, loaded, pie_ref, None, 0.0, 0.0, 0.0, 1.0);
    let draw = draws
        .iter()
        .find(|draw| draw.node_index == Some(1))
        .expect("node 1 draw");
    let world_translation = draw.world.to_scale_rotation_translation().2;
    assert!(
        (world_translation.x - expected_x).abs() < 1e-3,
        "viewport world x must move with the script: got {world_translation:?}"
    );

    // Canonical document untouched even mid-PIE (clone semantics).
    assert_eq!(doc_node(&doc, 1).translation, [1.0, 2.0, 3.0]);
}

#[test]
fn pie_on_start_runs_once_at_start() {
    let dir = TempDir::new("pie-on-start");
    let script = dir.write("starter.luau", ON_START_MOVER);
    let mut state = dir.state();
    let doc = two_mesh_doc();
    assert!(attach_script(&mut state, 1, &script));

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    let pie_ref = pie.as_ref().expect("pie");
    let session = pie_ref.pie_scripts.as_ref().expect("session");
    let trs = session.trs_for_node(1).expect("trs");
    assert_eq!(
        trs.translation,
        [5.0, 3.0, 3.0],
        "on_start applied at PIE start"
    );

    // One fixed step: on_update adds 1/60 on top of on_start's x.
    step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    let session = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session");
    let after = session.trs_for_node(1).expect("trs").translation;
    assert!(
        (after[0] - (5.0 + 1.0 / 60.0)).abs() < 1e-4,
        "on_update advances from on_start state: {after:?}"
    );
    assert_eq!(after[1], 3.0);
}

#[test]
fn pie_stop_discards_script_transforms_document_bits_exact() {
    let dir = TempDir::new("pie-stop-restore");
    let mover_path = dir.write("mover.luau", MOVER);
    let mut state = dir.state();
    let doc = two_mesh_doc();
    assert!(attach_script(&mut state, 1, &mover_path));

    let bits_before: Vec<([u32; 3], [u32; 4], [u32; 3])> = doc
        .loaded
        .as_ref()
        .expect("loaded")
        .scene
        .nodes
        .iter()
        .map(|node| {
            (
                node.translation.map(f32::to_bits),
                node.rotation_xyzw.map(f32::to_bits),
                node.scale.map(f32::to_bits),
            )
        })
        .collect();

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    for _ in 0..10 {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }
    // Sanity: the script really moved the session TRS.
    let moved = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session")
        .trs_for_node(1)
        .expect("trs")
        .translation[0];
    assert!(moved > 1.1, "script must move x before stop, got {moved}");

    stop_pie(&mut state, &mut pie, &doc);
    assert!(
        pie.is_none() && !state.pie_active,
        "stop drops the PIE clone"
    );

    let bits_after: Vec<([u32; 3], [u32; 4], [u32; 3])> = doc
        .loaded
        .as_ref()
        .expect("loaded")
        .scene
        .nodes
        .iter()
        .map(|node| {
            (
                node.translation.map(f32::to_bits),
                node.rotation_xyzw.map(f32::to_bits),
                node.scale.map(f32::to_bits),
            )
        })
        .collect();
    assert_eq!(
        bits_before, bits_after,
        "canonical document must be bit-identical after PIE stop"
    );
}

#[test]
fn pie_script_error_is_contained_and_disables_only_that_script() {
    let dir = TempDir::new("pie-error");
    let bad = dir.write("bad.luau", BAD);
    let mover = dir.write("mover.luau", MOVER);
    let mut state = dir.state();
    let doc = SceneDocument {
        loaded: Some(loaded_with(vec![
            node("primary", [0.0, 3.0, 0.0], Some(0)),
            node("bad", [0.0, 0.0, 0.0], None),
            node("good", [10.0, 0.0, 0.0], None),
        ])),
    };
    assert!(attach_script(&mut state, 1, &bad));
    assert!(attach_script(&mut state, 2, &mover));

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    for _ in 0..5 {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }

    // Frame-start sync surfaces the first error + logs into state.
    handle_pie_requests(&mut state, &mut pie, &doc.loaded);
    let pie_error = state.pie_error.as_ref().expect("pie_error recorded");
    assert!(pie_error.contains("boom"), "error surfaced: {pie_error}");
    let bad_ticks = state
        .script_log_lines
        .iter()
        .filter(|line| *line == "bad-tick")
        .count();
    assert_eq!(bad_ticks, 1, "erroring script called exactly once");

    let session = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session");
    assert_eq!(
        session.active_runner_count(),
        1,
        "only the good runner lives"
    );
    assert_eq!(
        session.trs_for_node(1).expect("bad trs").translation,
        [0.0, 0.0, 0.0],
        "erroring script applies nothing"
    );
    let good_x = session.trs_for_node(2).expect("good trs").translation[0];
    assert!(
        (good_x - (10.0 + 5.0 / 60.0)).abs() < 1e-3,
        "good script kept moving: {good_x}"
    );

    // More steps: bad script stays silent, good script advances.
    for _ in 0..10 {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }
    handle_pie_requests(&mut state, &mut pie, &doc.loaded);
    let bad_ticks_after = state
        .script_log_lines
        .iter()
        .filter(|line| *line == "bad-tick")
        .count();
    assert_eq!(bad_ticks_after, 1, "disabled script never called again");
    let good_x_after = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session")
        .trs_for_node(2)
        .expect("good trs")
        .translation[0];
    assert!(
        (good_x_after - (10.0 + 15.0 / 60.0)).abs() < 1e-3,
        "good script still advancing: {good_x_after}"
    );
    assert!(state.pie_active, "PIE itself continues after script error");
}

#[test]
fn pie_denied_capability_is_contained() {
    let dir = TempDir::new("pie-denied");
    let denied = dir.write("denied.luau", DENIED);
    let mover = dir.write("mover.luau", MOVER);
    let mut state = dir.state();
    let doc = SceneDocument {
        loaded: Some(loaded_with(vec![
            node("primary", [0.0, 3.0, 0.0], Some(0)),
            node("denied", [0.0, 0.0, 0.0], None),
            node("good", [5.0, 0.0, 0.0], None),
        ])),
    };
    assert!(attach_script(&mut state, 1, &denied));
    assert!(attach_script(&mut state, 2, &mover));

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    for _ in 0..3 {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }

    let session = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session");
    let error = session.first_error().expect("denied error recorded");
    eprintln!("denied-capability error: {error}");
    assert!(!error.is_empty(), "denied attempt must produce an error");
    assert!(
        error.contains("execute") || error.contains("nil"),
        "sandbox denial text: {error}"
    );
    assert_eq!(session.active_runner_count(), 1);
    assert_eq!(
        session.trs_for_node(1).expect("trs").translation,
        [0.0, 0.0, 0.0]
    );
    let good_x = session.trs_for_node(2).expect("good trs").translation[0];
    assert!(
        (good_x - (5.0 + 3.0 / 60.0)).abs() < 1e-3,
        "PIE + good script continue: {good_x}"
    );
}

#[test]
fn pie_start_skips_scripts_whose_file_vanished() {
    let dir = TempDir::new("pie-vanished");
    let mover = dir.write("mover.luau", MOVER);
    let mut state = dir.state();
    let doc = two_mesh_doc();
    assert!(attach_script(&mut state, 1, &mover));
    std::fs::remove_file(&mover).expect("delete fixture after attach");

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    assert!(pie.is_some() && state.pie_active, "PIE still starts");
    let pie_error = state.pie_error.as_ref().expect("read error surfaced");
    assert!(pie_error.contains("read"), "read error text: {pie_error}");

    let session = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session");
    assert_eq!(session.active_runner_count(), 0);
    for _ in 0..5 {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }
    let session = pie
        .as_ref()
        .expect("pie")
        .pie_scripts
        .as_ref()
        .expect("session");
    assert_eq!(
        session.trs_for_node(1).expect("trs").translation,
        [1.0, 2.0, 3.0],
        "skipped script never moves the node"
    );
}

#[test]
fn pie_with_no_scripts_behaves_as_before() {
    let dir = TempDir::new("pie-empty");
    let mut state = dir.state();
    let doc = two_mesh_doc();
    let mut pie: Option<PieWorld> = None;

    start_pie(&mut state, &mut pie, &doc);
    assert!(pie.is_some() && state.pie_active);
    assert!(
        pie.as_ref().expect("pie").pie_scripts.is_none(),
        "no attachments -> no script session"
    );
    assert_eq!(state.pie_error, None);
    for _ in 0..3 {
        step_pie(pie.as_mut().expect("pie"), 1.0 / 60.0);
    }
    stop_pie(&mut state, &mut pie, &doc);
    assert!(pie.is_none() && !state.pie_active);
}
