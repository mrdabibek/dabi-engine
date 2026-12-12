//! Headless tests for the worker-offloaded model import client
//! (Assets-tab `.glb` open): the pure seams — job-line encoding
//! ([`build_worker_job_line`]), response parsing
//! ([`parse_worker_response`]), the stale-response generation rule
//! ([`should_apply_response`]), and sibling-binary location
//! ([`locate_worker_binary_in`]) — plus the end-to-end open path
//! ([`open_model_path`] + [`poll_worker_import`]) in whichever
//! environment the test runs: with no worker binary reachable it
//! must fall back to the in-process load and still land the scene;
//! if a real `dabi_import_worker` *is* reachable it must apply the
//! worker's scene instead. Either way the observable document is
//! the same, which is the fallback contract. No GUI/GPU involved.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use dabi_editor::{
    EditorState, SceneDocument, WorkerImportRoute, build_worker_job_line, locate_worker_binary_in,
    open_model_path, parse_worker_response, poll_worker_import, should_apply_response,
};

/// Unique temp subdir under `std::env::temp_dir`, removed on drop
/// (mirrors the `editor_hub.rs` helper).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("dabi_editor_worker_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    /// Settings path inside this temp dir — never the developer's
    /// real config (mirrors `editor_hub.rs`).
    fn settings_path(&self) -> PathBuf {
        self.path.join("dabi-studio").join("settings.toml")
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

fn box_glb_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb")
}

/// Drive a queued worker import to settlement (bounded poll loop);
/// a no-op for the in-process route.
fn drive_until_settled(state: &mut EditorState, doc: &mut SceneDocument, route: WorkerImportRoute) {
    if route == WorkerImportRoute::FellBackInProcess {
        return;
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.worker_import.is_some() && Instant::now() < deadline {
        if !poll_worker_import(state, doc) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

#[test]
fn job_line_encoding_is_exact() {
    // Field order is fixed: path, format (when present),
    // include_scene (only when true).
    assert_eq!(
        build_worker_job_line(Path::new("/abs/Box.glb"), None, true),
        "{\"path\":\"/abs/Box.glb\",\"include_scene\":true}"
    );
    assert_eq!(
        build_worker_job_line(Path::new("/abs/Box.glb"), Some("glb"), false),
        "{\"path\":\"/abs/Box.glb\",\"format\":\"glb\"}"
    );
    assert_eq!(
        build_worker_job_line(Path::new("rel/tri.obj"), Some("obj"), true),
        "{\"path\":\"rel/tri.obj\",\"format\":\"obj\",\"include_scene\":true}"
    );
    // String values are JSON-escaped.
    assert_eq!(
        build_worker_job_line(Path::new("a\"b.glb"), None, false),
        "{\"path\":\"a\\\"b.glb\"}"
    );
}

#[test]
fn parse_worker_response_ok_line_yields_canonical_scene() {
    // Build a realistic response line from the in-process Box load
    // (1 mesh, 2 nodes — the parity target used across the suite).
    let loaded = dabi_editor::load_scene_file(&box_glb_path()).expect("Box fixture loads");
    let scene_value = serde_json::to_value(&loaded.scene).expect("scene serializes");
    let line = serde_json::json!({
        "ok": true,
        "result": { "meshes": 1, "scene": scene_value },
    })
    .to_string();
    let scene = parse_worker_response(&line).expect("ok line with scene parses");
    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(scene.nodes.len(), 2);
}

#[test]
fn parse_worker_response_error_and_malformed_cases() {
    // Worker-side failure: the error text is carried verbatim so the
    // editor fallback chain can quote it.
    let error_line = "{\"ok\":false,\"error\":\"failed to import X.glb: bogus\"}";
    let error = parse_worker_response(error_line).expect_err("ok=false is Err");
    assert_eq!(error, "failed to import X.glb: bogus");

    // ok=true but no scene payload (e.g. an old counts-only worker).
    let no_scene = "{\"ok\":true,\"result\":{\"meshes\":1}}";
    let error = parse_worker_response(no_scene).expect_err("missing scene is Err");
    assert!(error.contains("invalid scene"), "error: {error}");

    // Not JSON at all, and JSON without a boolean ok.
    let error = parse_worker_response("this is not json").expect_err("garbage is Err");
    assert!(
        error.contains("malformed worker response"),
        "error: {error}"
    );
    let error = parse_worker_response("{\"result\":{}}").expect_err("no ok is Err");
    assert!(
        error.contains("malformed worker response"),
        "error: {error}"
    );
}

#[test]
fn should_apply_response_only_latest_attempt() {
    assert!(should_apply_response(5, 5), "current attempt applies");
    assert!(!should_apply_response(4, 5), "stale attempt is discarded");
    assert!(!should_apply_response(6, 5), "future id never applies");
}

#[test]
fn locate_worker_binary_in_probes_sibling_only() {
    let dir = TempDir::new("locate");
    // Empty dir: no sibling -> None (the in-process fallback case;
    // this is also the test-exe environment: no worker binary sits
    // next to the test executable).
    assert_eq!(locate_worker_binary_in(&dir.path), None);

    // A sibling file appears -> located by exact path.
    let sibling = dir.path.join("dabi_import_worker");
    std::fs::write(&sibling, b"not really a binary").expect("write stub sibling");
    assert_eq!(locate_worker_binary_in(&dir.path), Some(sibling));
}

#[test]
fn open_box_glb_lands_scene_via_worker_or_fallback() {
    let dir = TempDir::new("open_box");
    let mut state = dir.state();
    let mut doc = SceneDocument::default();

    let route = open_model_path(&mut state, &mut doc, &box_glb_path());
    assert_eq!(state.import_generation, 1, "attempt bumps the generation");
    drive_until_settled(&mut state, &mut doc, route);

    let loaded = doc.loaded.as_ref().expect("Box scene must land");
    assert_eq!(loaded.scene.meshes.len(), 1);
    assert_eq!(loaded.scene.nodes.len(), 2);
    assert_eq!(loaded.source_path, box_glb_path());
    assert_eq!(state.load_error, None, "no error on success either route");
    assert!(state.worker_import.is_none(), "session settled");
}

#[test]
fn open_missing_glb_chains_worker_and_load_errors() {
    let dir = TempDir::new("open_missing");
    let mut state = dir.state();
    let mut doc = SceneDocument::default();
    let missing = dir.path.join("nope.glb");

    let route = open_model_path(&mut state, &mut doc, &missing);
    drive_until_settled(&mut state, &mut doc, route);

    assert!(doc.loaded.is_none(), "nothing loads from a missing file");
    let error = state.load_error.expect("load error recorded");
    // Fallback decision (see `fallback_in_process`): the worker
    // failure is chained in front of the in-process failure.
    assert!(
        error.contains("import worker unavailable ("),
        "worker failure chained: {error}"
    );
    assert!(
        error.contains("in-process load failed:"),
        "load failure: {error}"
    );
    assert!(error.contains("nope.glb"), "path named: {error}");
}

#[test]
fn open_dabiscene_never_touches_worker() {
    // `.dabiscene` opens are canonical load-backs, not imports: the
    // route is always in-process and no session is ever queued.
    let dir = TempDir::new("open_dabiscene");
    let mut state = dir.state();
    let mut doc = SceneDocument::default();

    // Missing file: plain (unchained) load error, no worker attempt.
    let missing = dir.path.join("nope.dabiscene");
    let route = open_model_path(&mut state, &mut doc, &missing);
    assert_eq!(route, WorkerImportRoute::FellBackInProcess);
    assert!(state.worker_import.is_none());
    let error = state.load_error.expect("load error recorded");
    assert!(
        !error.contains("import worker unavailable"),
        "non-glb opens never chain a worker error: {error}"
    );
}
