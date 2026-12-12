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

use std::ffi::OsStr;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use dabi_editor::{
    EditorState, SceneDocument, WorkerImportRoute, build_worker_job_line,
    locate_worker_binary_from, locate_worker_binary_in, open_model_path, parse_worker_response,
    poll_worker_import, should_apply_response,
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

#[test]
fn locate_worker_binary_from_override_precedence_and_empty_is_unset() {
    let dir = TempDir::new("locate_from");
    // Neither override nor sibling -> None (in-process fallback case).
    assert_eq!(locate_worker_binary_from(None, &dir.path), None);
    // Empty override counts as unset -> still None with no sibling.
    assert_eq!(
        locate_worker_binary_from(Some(OsStr::new("")), &dir.path),
        None
    );

    // Sibling present -> found with no override, and with empty override.
    let sibling = dir.path.join("dabi_import_worker");
    std::fs::write(&sibling, b"not really a binary").expect("write stub sibling");
    assert_eq!(
        locate_worker_binary_from(None, &dir.path),
        Some(sibling.clone())
    );
    assert_eq!(
        locate_worker_binary_from(Some(OsStr::new("")), &dir.path),
        Some(sibling)
    );

    // Non-empty override wins over the sibling and is returned
    // verbatim (no existence check: the path need not exist — a bogus
    // override surfaces as a spawn failure and falls back in-process;
    // see `locate_worker_binary_from` docs).
    let override_path = dir.path.join("elsewhere").join("custom_worker");
    assert_eq!(
        locate_worker_binary_from(Some(override_path.as_os_str()), &dir.path),
        Some(override_path)
    );
}

/// Env key selecting a [`real_import_worker_subprocess_drives_open_model_path`]
/// child-process phase (`wrapper` / `bogus`); set by the parent test
/// on the child `Command` only, never mutated in this process.
#[cfg(unix)]
const E2E_PHASE_ENV: &str = "DABI_WORKER_E2E_PHASE";
/// Env key carrying the wrapper marker path to an E2E child phase.
#[cfg(unix)]
const E2E_MARKER_ENV: &str = "DABI_WORKER_E2E_MARKER";
/// Env key carrying the parent's temp dir (settings location) to an
/// E2E child phase.
#[cfg(unix)]
const E2E_DIR_ENV: &str = "DABI_WORKER_E2E_DIR";
/// Exact test name the E2E parent re-executes in child processes;
/// must stay identical to the `#[test] fn` below.
#[cfg(unix)]
const E2E_TEST_NAME: &str = "real_import_worker_subprocess_drives_open_model_path";

/// Prebuilt worker binary under the workspace `target/debug`, located
/// relative to this crate's manifest dir (option (b): skip-if-absent,
/// never a surprise build from inside a test suite).
#[cfg(unix)]
fn real_worker_binary_path() -> PathBuf {
    let mut path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug");
    path.push(if cfg!(windows) {
        "dabi_import_worker.exe"
    } else {
        "dabi_import_worker"
    });
    path
}

/// Single-quote a path for embedding in the POSIX-sh wrapper script
/// (the workspace path itself contains a space on this host).
#[cfg(unix)]
fn shell_single_quoted(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

/// Write an executable shell wrapper that records each spawn in
/// `marker` and then `exec`s the real worker (same stdin/stdout
/// pipes, argv forwarded verbatim). Marker existence/count is the
/// timing-independent proof that the production spawn path ran.
#[cfg(unix)]
fn write_worker_wrapper(dir: &Path, real_worker: &Path, marker: &Path) -> PathBuf {
    let wrapper = dir.join("worker-wrapper.sh");
    let script = format!(
        "#!/bin/sh\necho spawned >> {}\nexec {} \"$@\"\n",
        shell_single_quoted(marker),
        shell_single_quoted(real_worker)
    );
    std::fs::write(&wrapper, script).expect("write worker wrapper script");
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755))
        .expect("make worker wrapper executable");
    wrapper
}

/// Number of lines in the wrapper marker (0 when absent).
#[cfg(unix)]
fn marker_line_count(marker: &Path) -> usize {
    std::fs::read_to_string(marker).map_or(0, |text| text.lines().count())
}

/// Spawn this test binary as a one-test child process for one E2E
/// phase, with `DABI_IMPORT_WORKER_BIN` set on the child via
/// `Command::env` (see the test docs for why the env is never mutated
/// in-process). Bounded: the child is killed after 12 s (its own poll
/// deadline is 10 s, so a wedged child fails fast on its own first).
#[cfg(unix)]
fn run_e2e_phase_child(phase: &str, worker_bin: &Path, marker: &Path, dir: &Path) {
    let exe = std::env::current_exe().expect("current test exe resolves");
    let mut command = std::process::Command::new(exe);
    command
        .arg(E2E_TEST_NAME)
        .arg("--exact")
        .arg("--nocapture")
        .env("DABI_IMPORT_WORKER_BIN", worker_bin)
        .env(E2E_PHASE_ENV, phase)
        .env(E2E_MARKER_ENV, marker)
        .env(E2E_DIR_ENV, dir);
    let mut child = command.spawn().expect("spawn e2e child test process");
    let deadline = Instant::now() + Duration::from_secs(12);
    let status = loop {
        match child.try_wait().expect("poll e2e child process") {
            Some(status) => break status,
            None if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            None => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("e2e child phase {phase} exceeded its 12s bound and was killed");
            }
        }
    };
    assert!(status.success(), "e2e child phase {phase} failed: {status}");
}

/// One E2E phase, executed inside a child test process whose
/// `DABI_IMPORT_WORKER_BIN` the parent set via `Command::env`:
/// drives the production [`open_model_path`] + [`poll_worker_import`]
/// entry (the same seam the Assets tab uses) against `Box.glb`.
#[cfg(unix)]
fn run_real_worker_phase(phase: &str) {
    let marker = PathBuf::from(
        std::env::var_os(E2E_MARKER_ENV).expect("parent sets the marker env for e2e phases"),
    );
    let dir = PathBuf::from(
        std::env::var_os(E2E_DIR_ENV).expect("parent sets the temp-dir env for e2e phases"),
    );
    let mut state = EditorState::new_with_settings_path(dir.join("settings").join("settings.toml"));
    let mut doc = SceneDocument::default();

    let route = open_model_path(&mut state, &mut doc, &box_glb_path());
    if phase == "wrapper" {
        assert_eq!(
            route,
            WorkerImportRoute::QueuedToWorker,
            "env override must queue the import to the (wrapped) worker"
        );
    } else if phase == "bogus" {
        assert_eq!(
            route,
            WorkerImportRoute::FellBackInProcess,
            "bogus override spawn failure must fall back in-process"
        );
    } else {
        panic!("unknown e2e phase {phase}");
    }

    // Bounded poll loop (test-only cadence: 10 ms between polls,
    // 10 s deadline — the production 30 s worker timeout is untouched).
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.worker_import.is_some() {
        if !poll_worker_import(&mut state, &mut doc) {
            assert!(
                Instant::now() < deadline,
                "worker import did not settle within 10s (phase {phase})"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    let loaded = doc
        .loaded
        .as_ref()
        .expect("Box scene must land either route");
    assert_eq!(
        loaded.scene.meshes.len(),
        1,
        "Box has 1 mesh (phase {phase})"
    );
    assert_eq!(
        loaded.scene.nodes.len(),
        2,
        "Box has 2 nodes (phase {phase})"
    );
    assert_eq!(loaded.source_path, box_glb_path());
    assert_eq!(
        state.load_error, None,
        "no error on success (phase {phase})"
    );
    assert!(
        state.worker_import.is_none(),
        "session settled (phase {phase})"
    );

    if phase == "wrapper" {
        assert_eq!(
            marker_line_count(&marker),
            1,
            "wrapper marker proves the real worker subprocess was spawned"
        );
    } else {
        assert_eq!(
            marker_line_count(&marker),
            1,
            "bogus override must not spawn the wrapper (marker unchanged)"
        );
    }
}

/// Real-subprocess E2E: drive the production [`open_model_path`]
/// against `fixtures/glb/Box.glb` with `DABI_IMPORT_WORKER_BIN`
/// pointing at a shell wrapper around the real `dabi_import_worker`
/// binary, proving the located-binary → `Command` spawn → NDJSON →
/// apply path end to end (the route enum plus the wrapper marker
/// are the observable signals). A second phase points the override
/// at a nonexistent path and proves the in-process fallback still
/// lands the same scene without spawning the wrapper.
///
/// To exercise this test the worker binary must be built once from
/// the workspace root:
///
/// ```text
/// cargo build -p dabi_import_worker
/// ```
///
/// which produces `target/debug/dabi_import_worker`; this test
/// locates it relative to the workspace root and **skips honestly**
/// (with that build instruction) when it is absent — it never builds
/// anything itself. Run it with `cargo test -p dabi_editor --test
/// worker_import real_import_worker_subprocess -- --nocapture`.
///
/// Why child processes: the production override is read from the
/// process environment, but this crate is edition 2024 under
/// workspace `unsafe_code = forbid`, where `std::env::set_var` is
/// unsafe in-process (and racy against parallel tests besides).
/// Instead the parent test re-executes this test binary once per
/// phase with `--exact` and sets the override on the child via
/// `Command::env`; each child runs only its phase branch at the top
/// of this test. Phases are sequential; each child is bounded
/// (10 s poll deadline inside, 12 s kill bound in the parent), so
/// the whole test stays well under 30 s. Unix-only: the wrapper
/// proof needs a POSIX shell + `exec`.
#[test]
#[cfg(unix)]
fn real_import_worker_subprocess_drives_open_model_path() {
    if let Some(phase) = std::env::var_os(E2E_PHASE_ENV) {
        run_real_worker_phase(&phase.to_string_lossy());
        return;
    }

    let real_worker = real_worker_binary_path();
    if !real_worker.is_file() {
        eprintln!(
            "skipping real-worker subprocess E2E: worker binary not built at {}; \
             build it with `cargo build -p dabi_import_worker` from the workspace root",
            real_worker.display()
        );
        return;
    }

    let dir = TempDir::new("e2e_real_worker");
    let marker = dir.path.join("worker-spawned.marker");
    let wrapper = write_worker_wrapper(&dir.path, &real_worker, &marker);

    // Phase 1 (positive): override -> wrapper -> real worker. The
    // child asserts the QueuedToWorker route and lands Box via the
    // worker; the marker (asserted in the child and again here)
    // proves the spawn really happened.
    run_e2e_phase_child("wrapper", &wrapper, &marker, &dir.path);
    assert_eq!(
        marker_line_count(&marker),
        1,
        "parent-side marker proof: wrapper spawned exactly once"
    );

    // Phase 2 (negative control): bogus override -> spawn failure ->
    // in-process fallback lands the same Box scene, wrapper untouched.
    let bogus = dir.path.join("no-such-worker-binary");
    run_e2e_phase_child("bogus", &bogus, &marker, &dir.path);
    assert_eq!(
        marker_line_count(&marker),
        1,
        "bogus phase must not spawn the wrapper (marker unchanged)"
    );
}

/// Non-unix stand-in: the wrapper-marker proof needs a POSIX shell,
/// so the real-subprocess E2E above is unix-only (the pure locate
/// test runs everywhere).
#[test]
#[cfg(not(unix))]
fn real_import_worker_subprocess_drives_open_model_path() {
    eprintln!("skipping real-worker subprocess E2E: wrapper proof is unix-only");
}
