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

// ---------------------------------------------------------------------------
// Long-lived worker session (additive tests): the pure `WorkerQueue`
// lockstep state machine plus real-subprocess proofs that one worker
// process is reused across sequential opens and respawned after death.
// ---------------------------------------------------------------------------

fn box_animated_glb_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/BoxAnimated.glb")
}

#[test]
fn worker_queue_idle_enqueue_is_ready_to_send() {
    let mut queue = dabi_editor::WorkerQueue::new();
    assert!(!queue.is_busy(), "fresh queue is idle");
    assert_eq!(queue.pending_generation(), None);

    let outcome = queue.enqueue(1, Path::new("/a/Box.glb"));
    assert_eq!(outcome, dabi_editor::WorkerQueueEnqueue::ReadyToSend);
    assert!(queue.is_busy(), "job outstanding after idle enqueue");
    assert_eq!(queue.pending_generation(), Some(1));
    assert_eq!(queue.pending_path(), Some(Path::new("/a/Box.glb")));
    assert_eq!(queue.queued_generation(), None);

    // The matching response drains the queue (nothing queued).
    assert_eq!(queue.response_arrived(), None);
    assert!(!queue.is_busy(), "idle again after the response");
    assert_eq!(queue.pending_generation(), None);
}

#[test]
fn worker_queue_busy_supersede_promotes_latest_fifo() {
    let mut queue = dabi_editor::WorkerQueue::new();
    assert_eq!(
        queue.enqueue(1, Path::new("/a.glb")),
        dabi_editor::WorkerQueueEnqueue::ReadyToSend
    );

    // Busy (lockstep): opens queue up instead of sending; the
    // latest superseding open replaces any earlier queued one.
    assert_eq!(
        queue.enqueue(2, Path::new("/b.glb")),
        dabi_editor::WorkerQueueEnqueue::Queued
    );
    assert_eq!(queue.pending_generation(), Some(1), "A still outstanding");
    assert_eq!(queue.queued_generation(), Some(2));
    assert_eq!(
        queue.enqueue(3, Path::new("/c.glb")),
        dabi_editor::WorkerQueueEnqueue::Queued
    );
    assert_eq!(
        queue.queued_generation(),
        Some(3),
        "B replaced by C (latest wanted file wins)"
    );
    assert_eq!(
        queue.pending_generation(),
        Some(1),
        "A untouched until answered"
    );

    // A's response arrives (FIFO pairing): C is promoted to
    // outstanding for the caller to send next; B never sends.
    assert_eq!(
        queue.response_arrived(),
        Some((3, PathBuf::from("/c.glb"))),
        "the response to A promotes C, not B"
    );
    assert_eq!(queue.pending_generation(), Some(3));
    assert_eq!(queue.pending_path(), Some(Path::new("/c.glb")));
    assert_eq!(queue.queued_generation(), None);

    // C's response drains the queue.
    assert_eq!(queue.response_arrived(), None);
    assert!(!queue.is_busy());
}

#[test]
fn worker_queue_fallback_target_prefers_queued_then_pending() {
    // Death/timeout with both outstanding and queued: fall back for
    // the latest wanted file (queued), clearing the queue.
    let mut queue = dabi_editor::WorkerQueue::new();
    queue.enqueue(1, Path::new("/a.glb"));
    queue.enqueue(2, Path::new("/b.glb"));
    assert_eq!(
        queue.fallback_target(),
        Some((2, PathBuf::from("/b.glb"))),
        "queued superseding open is the fallback target"
    );
    assert!(!queue.is_busy(), "teardown clears the queue");
    assert_eq!(
        queue.fallback_target(),
        None,
        "cleared target stays cleared"
    );

    // Outstanding only: that job is the fallback target.
    let mut queue = dabi_editor::WorkerQueue::new();
    queue.enqueue(5, Path::new("/a.glb"));
    assert_eq!(queue.fallback_target(), Some((5, PathBuf::from("/a.glb"))));

    // Idle: nothing to fall back for.
    let mut queue = dabi_editor::WorkerQueue::new();
    assert_eq!(queue.fallback_target(), None);
}

#[test]
fn worker_queue_pending_expiry() {
    let mut queue = dabi_editor::WorkerQueue::new();
    let now = Instant::now();
    assert!(
        !queue.pending_expired(now),
        "idle queue never reports expiry"
    );
    queue.enqueue(1, Path::new("/a.glb"));
    assert!(
        !queue.pending_expired(now),
        "freshly enqueued job is within its deadline"
    );
    assert!(
        queue.pending_expired(now + dabi_editor::WORKER_IMPORT_TIMEOUT + Duration::from_secs(1)),
        "past the WORKER_IMPORT_TIMEOUT deadline the job has expired"
    );
}

/// Env key selecting a long-lived-session E2E child phase; set by
/// the parent tests on the child `Command` only (never mutated
/// in-process, same rationale as `E2E_PHASE_ENV` above).
#[cfg(unix)]
const E2E_REUSE_PHASE_ENV: &str = "DABI_WORKER_E2E_REUSE_PHASE";
/// Exact test name the reuse E2E parent re-executes in its child.
#[cfg(unix)]
const E2E_REUSE_TEST_NAME: &str = "real_import_worker_reused_across_two_opens";
/// Exact test name the death/respawn E2E parent re-executes.
#[cfg(unix)]
const E2E_DEATH_TEST_NAME: &str = "real_import_worker_death_recovers_and_respawns";

/// Spawn this test binary as a one-test child for a long-lived
/// session E2E phase (`test_name` + phase env set on the child via
/// `Command::env`): same bounds as `run_e2e_phase_child` (12 s kill
/// bound; each phase polls with its own 10 s deadline inside).
#[cfg(unix)]
fn run_e2e_child_named(
    test_name: &str,
    phase_env_key: &str,
    phase: &str,
    worker_bin: &Path,
    marker: &Path,
    dir: &Path,
) {
    let exe = std::env::current_exe().expect("current test exe resolves");
    let mut command = std::process::Command::new(exe);
    command
        .arg(test_name)
        .arg("--exact")
        .arg("--nocapture")
        .env("DABI_IMPORT_WORKER_BIN", worker_bin)
        .env(phase_env_key, phase)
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

/// Write an executable shell wrapper for the death/respawn E2E:
/// every spawn appends one line to `marker` (spawn count), the
/// FIRST spawn then exits 0 without answering (simulating a worker
/// dying mid-job), and every later spawn `exec`s the real worker
/// (same pipes/argv). The `died_flag` file records that the fatal
/// first spawn already happened.
#[cfg(unix)]
fn write_die_once_wrapper(
    dir: &Path,
    real_worker: &Path,
    marker: &Path,
    died_flag: &Path,
) -> PathBuf {
    let wrapper = dir.join("worker-die-once-wrapper.sh");
    let script = format!(
        "#!/bin/sh\necho spawned >> {}\nif [ -f {} ]; then\n  exec {} \"$@\"\nfi\necho died >> {}\nexit 0\n",
        shell_single_quoted(marker),
        shell_single_quoted(died_flag),
        shell_single_quoted(real_worker),
        shell_single_quoted(died_flag),
    );
    std::fs::write(&wrapper, script).expect("write die-once worker wrapper script");
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755))
        .expect("make die-once worker wrapper executable");
    wrapper
}

/// One reuse-E2E phase inside a child test process (parent set
/// `DABI_IMPORT_WORKER_BIN` to the counting wrapper): open Box via
/// the worker, let it settle (in-flight slot empties, process
/// parks), then open `BoxAnimated` — the second open must reuse the
/// same worker process: the wrapper marker stays at 1 spawn while
/// the second scene still lands through the worker route.
#[cfg(unix)]
fn run_reuse_phase() {
    let marker = PathBuf::from(
        std::env::var_os(E2E_MARKER_ENV).expect("parent sets the marker env for reuse phase"),
    );
    let dir = PathBuf::from(
        std::env::var_os(E2E_DIR_ENV).expect("parent sets the temp-dir env for reuse phase"),
    );
    let mut state = EditorState::new_with_settings_path(dir.join("settings").join("settings.toml"));
    let mut doc = SceneDocument::default();

    let route1 = open_model_path(&mut state, &mut doc, &box_glb_path());
    assert_eq!(
        route1,
        WorkerImportRoute::QueuedToWorker,
        "first open queues to the wrapped worker"
    );
    drive_until_settled(&mut state, &mut doc, route1);
    let loaded = doc.loaded.as_ref().expect("Box scene must land");
    assert_eq!(loaded.scene.meshes.len(), 1, "Box has 1 mesh");
    assert_eq!(loaded.scene.nodes.len(), 2, "Box has 2 nodes");
    assert_eq!(loaded.source_path, box_glb_path());
    assert_eq!(state.load_error, None, "no error on success");
    assert!(state.worker_import.is_none(), "in-flight job settled");
    assert!(
        state.worker_process.is_some(),
        "worker process parked idle after settle (reused by next open)"
    );
    assert_eq!(
        marker_line_count(&marker),
        1,
        "first open spawned the worker exactly once"
    );

    let route2 = open_model_path(&mut state, &mut doc, &box_animated_glb_path());
    assert_eq!(
        route2,
        WorkerImportRoute::QueuedToWorker,
        "second open still routes to the worker (parked process reused)"
    );
    drive_until_settled(&mut state, &mut doc, route2);
    let loaded = doc.loaded.as_ref().expect("BoxAnimated scene must land");
    assert_eq!(loaded.scene.meshes.len(), 2, "BoxAnimated has 2 meshes");
    assert_eq!(loaded.scene.nodes.len(), 4, "BoxAnimated has 4 nodes");
    assert_eq!(loaded.scene.animations.len(), 1, "BoxAnimated has 1 clip");
    assert_eq!(loaded.source_path, box_animated_glb_path());
    assert_eq!(state.load_error, None, "no error on success");
    assert!(state.worker_import.is_none(), "in-flight job settled");
    assert!(
        state.worker_process.is_some(),
        "worker process parked idle again after second settle"
    );
    assert_eq!(
        marker_line_count(&marker),
        1,
        "second open reused the long-lived worker: still exactly one spawn"
    );
}

/// One death/respawn-E2E phase inside a child test process (parent
/// set `DABI_IMPORT_WORKER_BIN` to the die-once wrapper): the first
/// open's worker dies mid-job and Box still lands (in-process
/// fallback via the disconnect path, or synchronously if the job
/// write itself was refused); the second open respawns — the
/// wrapper now execs the real worker — and `BoxAnimated` lands
/// through the worker route.
#[cfg(unix)]
fn run_death_phase() {
    let marker = PathBuf::from(
        std::env::var_os(E2E_MARKER_ENV).expect("parent sets the marker env for death phase"),
    );
    let dir = PathBuf::from(
        std::env::var_os(E2E_DIR_ENV).expect("parent sets the temp-dir env for death phase"),
    );
    let mut state = EditorState::new_with_settings_path(dir.join("settings").join("settings.toml"));
    let mut doc = SceneDocument::default();

    // Route is timing-dependent (Queued-then-disconnect-fallback
    // vs FellBack-on-write); the observable contract is the same:
    // Box lands with no error, nothing left in flight or parked.
    let route1 = open_model_path(&mut state, &mut doc, &box_glb_path());
    drive_until_settled(&mut state, &mut doc, route1);
    let loaded = doc
        .loaded
        .as_ref()
        .expect("Box must land despite worker death");
    assert_eq!(loaded.scene.meshes.len(), 1, "Box has 1 mesh");
    assert_eq!(loaded.scene.nodes.len(), 2, "Box has 2 nodes");
    assert_eq!(loaded.source_path, box_glb_path());
    assert_eq!(state.load_error, None, "fallback success shows no error");
    assert!(state.worker_import.is_none(), "dead session settled");
    assert!(
        state.worker_process.is_none(),
        "dead worker torn down, not parked for reuse"
    );
    assert_eq!(marker_line_count(&marker), 1, "first (fatal) spawn counted");

    let route2 = open_model_path(&mut state, &mut doc, &box_animated_glb_path());
    assert_eq!(
        route2,
        WorkerImportRoute::QueuedToWorker,
        "second open respawns the worker and queues to it"
    );
    drive_until_settled(&mut state, &mut doc, route2);
    let loaded = doc
        .loaded
        .as_ref()
        .expect("BoxAnimated must land via the respawned worker");
    assert_eq!(loaded.scene.meshes.len(), 2, "BoxAnimated has 2 meshes");
    assert_eq!(loaded.source_path, box_animated_glb_path());
    assert_eq!(state.load_error, None, "no error on success");
    assert!(state.worker_import.is_none(), "in-flight job settled");
    assert!(
        state.worker_process.is_some(),
        "respawned worker parked idle after settle"
    );
    assert_eq!(
        marker_line_count(&marker),
        2,
        "second open spawned again (respawn); wrapper exec'd the real worker"
    );
}

/// Real-subprocess E2E for long-lived reuse: two sequential opens
/// (Box, then `BoxAnimated`) within one `EditorState` session must
/// spawn the worker **once** (wrapper marker stays 1) while both
/// scenes land via the worker route — the per-import spawn this
/// replaces spawned once per open. Same harness/skipping rules as
/// [`real_import_worker_subprocess_drives_open_model_path`]: needs
/// `cargo build -p dabi_import_worker` once, skips honestly when
/// the binary is absent, unix-only (POSIX shell wrapper).
#[test]
#[cfg(unix)]
fn real_import_worker_reused_across_two_opens() {
    if std::env::var_os(E2E_REUSE_PHASE_ENV).is_some() {
        run_reuse_phase();
        return;
    }

    let real_worker = real_worker_binary_path();
    if !real_worker.is_file() {
        eprintln!(
            "skipping real-worker reuse E2E: worker binary not built at {}; \
             build it with `cargo build -p dabi_import_worker` from the workspace root",
            real_worker.display()
        );
        return;
    }

    let dir = TempDir::new("e2e_reuse_worker");
    let marker = dir.path.join("worker-spawned.marker");
    let wrapper = write_worker_wrapper(&dir.path, &real_worker, &marker);
    run_e2e_child_named(
        E2E_REUSE_TEST_NAME,
        E2E_REUSE_PHASE_ENV,
        "reuse",
        &wrapper,
        &marker,
        &dir.path,
    );
    assert_eq!(
        marker_line_count(&marker),
        1,
        "parent-side marker proof: two opens, one worker spawn (long-lived reuse)"
    );
}

/// Non-unix stand-in for the reuse E2E (wrapper proof is unix-only).
#[test]
#[cfg(not(unix))]
fn real_import_worker_reused_across_two_opens() {
    eprintln!("skipping real-worker reuse E2E: wrapper proof is unix-only");
}

/// Real-subprocess E2E for death recovery: a wrapper that dies
/// mid-job on its first spawn must settle the first open through
/// the in-process fallback (scene lands, dead process not parked),
/// and the next open must lazily respawn (spawn count 2, real
/// worker exec'd by the wrapper) and land through the worker
/// route. Same build/skip rules as the other real-worker E2Es.
#[test]
#[cfg(unix)]
fn real_import_worker_death_recovers_and_respawns() {
    if std::env::var_os(E2E_REUSE_PHASE_ENV).is_some() {
        run_death_phase();
        return;
    }

    let real_worker = real_worker_binary_path();
    if !real_worker.is_file() {
        eprintln!(
            "skipping real-worker death E2E: worker binary not built at {}; \
             build it with `cargo build -p dabi_import_worker` from the workspace root",
            real_worker.display()
        );
        return;
    }

    let dir = TempDir::new("e2e_death_worker");
    let marker = dir.path.join("worker-spawn-count.marker");
    let died_flag = dir.path.join("worker-died.flag");
    let wrapper = write_die_once_wrapper(&dir.path, &real_worker, &marker, &died_flag);
    run_e2e_child_named(
        E2E_DEATH_TEST_NAME,
        E2E_REUSE_PHASE_ENV,
        "die_respawn",
        &wrapper,
        &marker,
        &dir.path,
    );
    assert_eq!(
        marker_line_count(&marker),
        2,
        "parent-side marker proof: fatal first spawn + respawn on the next open"
    );
}

/// Non-unix stand-in for the death E2E (wrapper proof is unix-only).
#[test]
#[cfg(not(unix))]
fn real_import_worker_death_recovers_and_respawns() {
    eprintln!("skipping real-worker death E2E: wrapper proof is unix-only");
}

// ---------------------------------------------------------------------------
// Route extension + idle-death + timeout E2Es (additive tests): the
// scene-bearing route set, a parked-session `.fbx` open, idle-death
// respawn detection, and the wedged-worker deadline path.
// ---------------------------------------------------------------------------

#[test]
fn worker_route_for_path_covers_scene_bearing_extensions() {
    // Routed: exactly the extensions whose worker response carries
    // a canonical scene (serve dispatch minus `wav`/`usd`).
    for path in [
        "model.glb",
        "model.GLB",
        "model.GlB",
        "model.gltf",
        "model.GLTF",
        "model.fbx",
        "model.FBX",
        "model.obj",
        "model.OBJ",
        "model.usda",
        "model.USDA",
        "dir/sub/model.fbx",
    ] {
        assert!(
            dabi_editor::worker_route_for_path(Path::new(path)),
            "{path} must route to the worker"
        );
    }
    // Not routed: load-backs, sceneless audio, extension-rejected
    // USD, and everything else (including no extension).
    for path in [
        "scene.dabiscene",
        "scene.DABISCENE",
        "clip.wav",
        "clip.WAV",
        "image.png",
        "model.usd",
        "model.USD",
        "model",
        "model.",
        ".glb",
    ] {
        assert!(
            !dabi_editor::worker_route_for_path(Path::new(path)),
            "{path} must stay in-process"
        );
    }
    // Non-UTF-8 extension: `extension().to_str()` is `None`, so it
    // stays in-process. A non-UTF-8 stem with a routed UTF-8
    // extension still routes (only the extension is consulted).
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        let non_utf8_ext = PathBuf::from(std::ffi::OsString::from_vec(b"model.\xff".to_vec()));
        assert!(
            !dabi_editor::worker_route_for_path(&non_utf8_ext),
            "non-UTF-8 extension must stay in-process"
        );
        let non_utf8_stem = PathBuf::from(std::ffi::OsString::from_vec(b"\xff.glb".to_vec()));
        assert!(
            dabi_editor::worker_route_for_path(&non_utf8_stem),
            "non-UTF-8 stem with .glb extension must route to the worker"
        );
    }
}

#[cfg(unix)]
fn cube_fbx_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/fbx/cube.fbx")
}

/// Env key selecting the FBX-route E2E child phase.
#[cfg(unix)]
const E2E_FBX_ROUTE_PHASE_ENV: &str = "DABI_WORKER_E2E_FBX_ROUTE_PHASE";
/// Exact test name the FBX-route E2E parent re-executes.
#[cfg(unix)]
const E2E_FBX_ROUTE_TEST_NAME: &str = "real_import_worker_routes_fbx_through_parked_session";
/// Env key selecting the idle-death E2E child phase.
#[cfg(unix)]
const E2E_IDLE_DEATH_PHASE_ENV: &str = "DABI_WORKER_E2E_IDLE_DEATH_PHASE";
/// Exact test name the idle-death E2E parent re-executes.
#[cfg(unix)]
const E2E_IDLE_DEATH_TEST_NAME: &str = "real_import_worker_idle_death_respawns_on_next_open";
/// Env key selecting the timeout E2E child phase.
#[cfg(unix)]
const E2E_TIMEOUT_PHASE_ENV: &str = "DABI_WORKER_E2E_TIMEOUT_PHASE";
/// Exact test name the timeout E2E parent re-executes.
#[cfg(unix)]
const E2E_TIMEOUT_TEST_NAME: &str = "real_import_worker_timeout_kills_wedged_worker_and_falls_back";

/// One FBX-route phase inside a child test process: Box lands via
/// the worker and parks it; `cube.fbx` then lands through the same
/// parked session (`.fbx` is worker-routed now) with no extra spawn.
#[cfg(unix)]
fn run_fbx_route_phase() {
    let marker = PathBuf::from(
        std::env::var_os(E2E_MARKER_ENV).expect("parent sets the marker env for fbx phase"),
    );
    let dir = PathBuf::from(
        std::env::var_os(E2E_DIR_ENV).expect("parent sets the temp-dir env for fbx phase"),
    );
    let mut state = EditorState::new_with_settings_path(dir.join("settings").join("settings.toml"));
    let mut doc = SceneDocument::default();

    let route1 = open_model_path(&mut state, &mut doc, &box_glb_path());
    assert_eq!(route1, WorkerImportRoute::QueuedToWorker);
    drive_until_settled(&mut state, &mut doc, route1);
    assert!(state.worker_process.is_some(), "worker parked after Box");
    assert_eq!(marker_line_count(&marker), 1, "Box spawned the worker once");

    let route2 = open_model_path(&mut state, &mut doc, &cube_fbx_path());
    assert_eq!(
        route2,
        WorkerImportRoute::QueuedToWorker,
        ".fbx must route to the worker"
    );
    drive_until_settled(&mut state, &mut doc, route2);
    let loaded = doc.loaded.as_ref().expect("cube.fbx scene must land");
    assert_eq!(loaded.scene.meshes.len(), 1, "cube.fbx has 1 mesh");
    assert_eq!(loaded.scene.nodes.len(), 2, "cube.fbx has 2 nodes");
    assert_eq!(loaded.source_path, cube_fbx_path());
    assert_eq!(state.load_error, None, "no error on success");
    assert!(state.worker_import.is_none(), "in-flight job settled");
    assert!(state.worker_process.is_some(), "worker parked again");
    assert_eq!(
        marker_line_count(&marker),
        1,
        ".fbx open reused the parked worker: still one spawn"
    );
}

/// Real-subprocess E2E for the `.fbx` route: after a Box open parks
/// the long-lived worker, a `cube.fbx` open must land through that
/// same session (marker stays 1). Same build/skip rules as the other
/// real-worker E2Es.
#[test]
#[cfg(unix)]
fn real_import_worker_routes_fbx_through_parked_session() {
    if std::env::var_os(E2E_FBX_ROUTE_PHASE_ENV).is_some() {
        run_fbx_route_phase();
        return;
    }

    let real_worker = real_worker_binary_path();
    if !real_worker.is_file() {
        eprintln!(
            "skipping real-worker fbx-route E2E: worker binary not built at {}; \
             build it with `cargo build -p dabi_import_worker` from the workspace root",
            real_worker.display()
        );
        return;
    }

    let dir = TempDir::new("e2e_fbx_route_worker");
    let marker = dir.path.join("worker-spawned.marker");
    let wrapper = write_worker_wrapper(&dir.path, &real_worker, &marker);
    run_e2e_child_named(
        E2E_FBX_ROUTE_TEST_NAME,
        E2E_FBX_ROUTE_PHASE_ENV,
        "fbx_route",
        &wrapper,
        &marker,
        &dir.path,
    );
    assert_eq!(
        marker_line_count(&marker),
        1,
        "parent-side marker proof: Box + cube.fbx, one worker spawn"
    );
}

/// Non-unix stand-in for the FBX-route E2E (wrapper proof is unix-only).
#[test]
#[cfg(not(unix))]
fn real_import_worker_routes_fbx_through_parked_session() {
    eprintln!("skipping real-worker fbx-route E2E: wrapper proof is unix-only");
}

/// Body (after the `REAL_WORKER`/`MARKER`/`EXITED` assignments) of
/// the idle-death proxy wrapper: forward exactly one job line to
/// the real worker, forward its response, then exit — simulating a
/// worker that dies while parked idle after serving one job. The
/// `EXITED` file is written just before exit so the test can wait
/// deterministically for the death instead of sleeping blindly.
#[cfg(unix)]
const PROXY_ONCE_BODY: &str = r#"
import subprocess
import sys

with open(MARKER, "a") as marker_file:
    marker_file.write("spawned\n")

real = subprocess.Popen(
    [REAL_WORKER] + sys.argv[1:],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    text=True,
)
try:
    line = sys.stdin.readline()
    if line:
        real.stdin.write(line)
        real.stdin.flush()
        response = real.stdout.readline()
        if response:
            sys.stdout.write(response)
            sys.stdout.flush()
finally:
    try:
        real.kill()
    except Exception:
        pass
    try:
        real.wait(timeout=5)
    except Exception:
        pass

with open(EXITED, "w") as exited_file:
    exited_file.write("exited\n")
"#;

/// Write the executable python3 proxy-once wrapper (see
/// [`PROXY_ONCE_BODY`]); every spawn appends one line to `marker`.
#[cfg(unix)]
fn write_proxy_once_wrapper(
    dir: &Path,
    real_worker: &Path,
    marker: &Path,
    exited: &Path,
) -> PathBuf {
    let real_json =
        serde_json::to_string(&real_worker.display().to_string()).expect("worker path as JSON");
    let marker_json =
        serde_json::to_string(&marker.display().to_string()).expect("marker path as JSON");
    let exited_json =
        serde_json::to_string(&exited.display().to_string()).expect("exited path as JSON");
    let script = format!(
        "#!/usr/bin/env python3\nREAL_WORKER = {real_json}\nMARKER = {marker_json}\nEXITED = {exited_json}\n{PROXY_ONCE_BODY}"
    );
    let wrapper = dir.join("worker-proxy-once.py");
    std::fs::write(&wrapper, script).expect("write proxy-once worker wrapper");
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755))
        .expect("make proxy-once worker wrapper executable");
    wrapper
}

/// One idle-death phase inside a child test process: Box lands via
/// the proxy-once wrapper, the wrapper exits (idle death while the
/// editor holds the parked process), and the next open (`cube.fbx`)
/// must detect the disconnect, respawn (second wrapper spawn,
/// marker 2), and land via the worker again — no fallback error.
#[cfg(unix)]
fn run_idle_death_phase() {
    let marker = PathBuf::from(
        std::env::var_os(E2E_MARKER_ENV).expect("parent sets the marker env for idle phase"),
    );
    let dir = PathBuf::from(
        std::env::var_os(E2E_DIR_ENV).expect("parent sets the temp-dir env for idle phase"),
    );
    let exited = dir.join("worker-proxy-exited.flag");
    let mut state = EditorState::new_with_settings_path(dir.join("settings").join("settings.toml"));
    let mut doc = SceneDocument::default();

    let route1 = open_model_path(&mut state, &mut doc, &box_glb_path());
    assert_eq!(route1, WorkerImportRoute::QueuedToWorker);
    drive_until_settled(&mut state, &mut doc, route1);
    let loaded = doc.loaded.as_ref().expect("Box scene must land");
    assert_eq!(loaded.scene.meshes.len(), 1, "Box has 1 mesh");
    assert!(state.worker_process.is_some(), "worker parked after Box");
    assert_eq!(marker_line_count(&marker), 1, "first spawn counted");

    // Wait (bounded) for the wrapper to actually exit, then give
    // the reader thread a moment to observe EOF/disconnect.
    let deadline = Instant::now() + Duration::from_secs(5);
    while !exited.is_file() {
        assert!(
            Instant::now() < deadline,
            "proxy-once wrapper did not exit within 5s"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(200));

    let route2 = open_model_path(&mut state, &mut doc, &cube_fbx_path());
    assert_eq!(
        route2,
        WorkerImportRoute::QueuedToWorker,
        "dead parked worker must be detected and respawned, not reused/fallen back"
    );
    drive_until_settled(&mut state, &mut doc, route2);
    let loaded = doc.loaded.as_ref().expect("cube.fbx scene must land");
    assert_eq!(loaded.scene.meshes.len(), 1, "cube.fbx has 1 mesh");
    assert_eq!(loaded.scene.nodes.len(), 2, "cube.fbx has 2 nodes");
    assert_eq!(loaded.source_path, cube_fbx_path());
    assert_eq!(
        state.load_error, None,
        "no fallback error on respawn success"
    );
    assert!(state.worker_import.is_none(), "in-flight job settled");
    assert_eq!(
        marker_line_count(&marker),
        2,
        "idle-dead parked worker respawned exactly once"
    );
}

/// Real-subprocess E2E for idle-death respawn: a python3 proxy
/// wrapper serves one job then exits; the editor parks the (now
/// dead) process, and the next open must detect the disconnect at
/// open time, respawn (spawn count 2), and land via the worker.
/// Same build/skip rules as the other real-worker E2Es.
#[test]
#[cfg(unix)]
fn real_import_worker_idle_death_respawns_on_next_open() {
    if std::env::var_os(E2E_IDLE_DEATH_PHASE_ENV).is_some() {
        run_idle_death_phase();
        return;
    }

    let real_worker = real_worker_binary_path();
    if !real_worker.is_file() {
        eprintln!(
            "skipping real-worker idle-death E2E: worker binary not built at {}; \
             build it with `cargo build -p dabi_import_worker` from the workspace root",
            real_worker.display()
        );
        return;
    }

    let dir = TempDir::new("e2e_idle_death_worker");
    let marker = dir.path.join("worker-spawn-count.marker");
    let exited = dir.path.join("worker-proxy-exited.flag");
    let wrapper = write_proxy_once_wrapper(&dir.path, &real_worker, &marker, &exited);
    run_e2e_child_named(
        E2E_IDLE_DEATH_TEST_NAME,
        E2E_IDLE_DEATH_PHASE_ENV,
        "idle_death",
        &wrapper,
        &marker,
        &dir.path,
    );
    assert_eq!(
        marker_line_count(&marker),
        2,
        "parent-side marker proof: first spawn died idle, second open respawned"
    );
}

/// Non-unix stand-in for the idle-death E2E (wrapper proof is unix-only).
#[test]
#[cfg(not(unix))]
fn real_import_worker_idle_death_respawns_on_next_open() {
    eprintln!("skipping real-worker idle-death E2E: wrapper proof is unix-only");
}

/// Body (after the `MARKER`/`PIDFILE` assignments) of the wedged
/// wrapper: record spawn + pid, swallow one job line, then sleep
/// forever (the editor's injected deadline must kill it).
#[cfg(unix)]
const WEDGED_BODY: &str = r#"
import os
import sys
import time

with open(MARKER, "a") as marker_file:
    marker_file.write("spawned\n")
with open(PIDFILE, "w") as pid_file:
    pid_file.write(str(os.getpid()))

sys.stdin.readline()
while True:
    time.sleep(3600)
"#;

/// Write the executable python3 wedged wrapper (see [`WEDGED_BODY`]).
#[cfg(unix)]
fn write_wedged_wrapper(dir: &Path, marker: &Path, pidfile: &Path) -> PathBuf {
    let marker_json =
        serde_json::to_string(&marker.display().to_string()).expect("marker path as JSON");
    let pid_json =
        serde_json::to_string(&pidfile.display().to_string()).expect("pidfile path as JSON");
    let script = format!(
        "#!/usr/bin/env python3\nMARKER = {marker_json}\nPIDFILE = {pid_json}\n{WEDGED_BODY}"
    );
    let wrapper = dir.join("worker-wedged.py");
    std::fs::write(&wrapper, script).expect("write wedged worker wrapper");
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755))
        .expect("make wedged worker wrapper executable");
    wrapper
}

/// Whether `pid` is still present as a `/proc` entry (unix).
#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// Read the pid recorded by the wedged wrapper.
#[cfg(unix)]
fn read_wedged_pid(pidfile: &Path) -> u32 {
    let text = std::fs::read_to_string(pidfile).expect("wedged wrapper wrote its pid file");
    text.trim()
        .parse::<u32>()
        .expect("pid file holds a numeric pid")
}

/// Assert (bounded) that `pid` is gone.
#[cfg(unix)]
fn assert_pid_dead(pid: u32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while pid_alive(pid) {
        assert!(
            Instant::now() < deadline,
            "wedged worker pid {pid} still alive 5s after teardown"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// One timeout phase inside a child test process: with a 300 ms
/// injected deadline, a wedged worker must be killed at expiry,
/// the session + parked slot torn down, and Box landed via the
/// in-process fallback with no error shown.
#[cfg(unix)]
fn run_timeout_phase() {
    let marker = PathBuf::from(
        std::env::var_os(E2E_MARKER_ENV).expect("parent sets the marker env for timeout phase"),
    );
    let dir = PathBuf::from(
        std::env::var_os(E2E_DIR_ENV).expect("parent sets the temp-dir env for timeout phase"),
    );
    let pidfile = dir.join("wedged-worker.pid");
    let mut state = EditorState::new_with_settings_path(dir.join("settings").join("settings.toml"));
    // Injected deadline seam: production default stays 30 s.
    assert_eq!(
        state.worker_import_timeout,
        dabi_editor::WORKER_IMPORT_TIMEOUT,
        "production default deadline is untouched"
    );
    state.worker_import_timeout = Duration::from_millis(300);
    let mut doc = SceneDocument::default();

    let route = open_model_path(&mut state, &mut doc, &box_glb_path());
    assert_eq!(
        route,
        WorkerImportRoute::QueuedToWorker,
        "Box queues to the wedged wrapper"
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.worker_import.is_some() {
        if !poll_worker_import(&mut state, &mut doc) {
            assert!(
                Instant::now() < deadline,
                "wedged import did not settle within 10s"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    let loaded = doc
        .loaded
        .as_ref()
        .expect("Box must land via in-process fallback after timeout");
    assert_eq!(loaded.scene.meshes.len(), 1, "Box has 1 mesh");
    assert_eq!(loaded.scene.nodes.len(), 2, "Box has 2 nodes");
    assert_eq!(loaded.source_path, box_glb_path());
    assert_eq!(state.load_error, None, "fallback success shows no error");
    assert!(state.worker_import.is_none(), "timed-out session torn down");
    assert!(
        state.worker_process.is_none(),
        "wedged worker not parked for reuse"
    );
    assert_eq!(marker_line_count(&marker), 1, "wedged wrapper spawned once");

    let pid = read_wedged_pid(&pidfile);
    assert_pid_dead(pid);
}

/// Real-subprocess E2E for the timeout path: a wedged python3
/// wrapper swallows the job and sleeps; with the deadline injected
/// at 300 ms the editor must kill it (pid gone), tear the session
/// down, and land Box in-process. Total runtime is dominated by
/// the 300 ms deadline plus fallback load (well under 10 s).
/// Same build/skip rules as the other real-worker E2Es (the real
/// worker binary need not even be exercised here, but the skip
/// rule is kept uniform).
#[test]
#[cfg(unix)]
fn real_import_worker_timeout_kills_wedged_worker_and_falls_back() {
    if std::env::var_os(E2E_TIMEOUT_PHASE_ENV).is_some() {
        run_timeout_phase();
        return;
    }

    let real_worker = real_worker_binary_path();
    if !real_worker.is_file() {
        eprintln!(
            "skipping real-worker timeout E2E: worker binary not built at {}; \
             build it with `cargo build -p dabi_import_worker` from the workspace root",
            real_worker.display()
        );
        return;
    }

    let dir = TempDir::new("e2e_timeout_worker");
    let marker = dir.path.join("worker-spawn-count.marker");
    let pidfile = dir.path.join("wedged-worker.pid");
    let wrapper = write_wedged_wrapper(&dir.path, &marker, &pidfile);
    run_e2e_child_named(
        E2E_TIMEOUT_TEST_NAME,
        E2E_TIMEOUT_PHASE_ENV,
        "timeout",
        &wrapper,
        &marker,
        &dir.path,
    );
    assert_eq!(
        marker_line_count(&marker),
        1,
        "parent-side marker proof: wedged wrapper spawned exactly once"
    );
    let pid = read_wedged_pid(&pidfile);
    assert_pid_dead(pid);
}

/// Non-unix stand-in for the timeout E2E (wrapper proof is unix-only).
#[test]
#[cfg(not(unix))]
fn real_import_worker_timeout_kills_wedged_worker_and_falls_back() {
    eprintln!("skipping real-worker timeout E2E: wrapper proof is unix-only");
}
