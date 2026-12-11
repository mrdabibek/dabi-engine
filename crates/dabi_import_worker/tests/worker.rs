//! Integration tests for `dabi_import_worker` against a FAKE Blender.
//!
//! The fake is a small Python script (shebang, chmod +x) selected via
//! `--blender`; it records its argv to `$FAKE_BLENDER_ARGV`, then behaves
//! per `$FAKE_BLENDER_MODE`:
//!
//! - `ok` (default): writes a well-formed 32-byte GLB header + payload to
//!   the last argv token (the staged output path) and exits 0;
//! - `fail`: prints a diagnostic to stderr and exits 3;
//! - `slow`: sleeps 5s (the worker's `--timeout 1` must kill it).
//!
//! Real-Blender conversion is exercised manually by the lead (see the
//! crate docs); these tests pin the CLI/security/timeout contract without
//! depending on a Blender install.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Fake Blender source. Written to a temp file and executed directly via
/// its shebang, exactly as the worker would execute a real Blender path.
const FAKE_BLENDER: &str = r#"#!/usr/bin/env python3
import os
import sys
import time

args = sys.argv[1:]
record = os.environ.get("FAKE_BLENDER_ARGV")
if record:
    with open(record, "w", encoding="utf-8") as fh:
        fh.write("\n".join(args))

mode = os.environ.get("FAKE_BLENDER_MODE", "ok")
if mode == "fail":
    print("fake blender failure diagnostic", file=sys.stderr)
    sys.exit(3)
if mode == "slow":
    time.sleep(5)

out = args[-1]
# Well-formed GLB header: magic, version 2, declared length 32, + 20 payload bytes.
data = b"glTF" + (2).to_bytes(4, "little") + (32).to_bytes(4, "little") + b"01234567890123456789"
assert len(data) == 32
with open(out, "wb") as fh:
    fh.write(data)
print("fake conversion ok")
"#;

/// The exact payload the fake Blender writes on success.
const FAKE_GLB_BYTES: [u8; 32] = [
    b'g', b'l', b'T', b'F', 2, 0, 0, 0, 32, 0, 0, 0, b'0', b'1', b'2', b'3', b'4', b'5', b'6',
    b'7', b'8', b'9', b'0', b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9',
];

/// A unique temp directory, removed best-effort on drop (same style as the
/// `dabi_import` tests; no `tempfile` dependency in this slice).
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
            "dabi_worker_test_{label}_{}_{nanos}_{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create unique temp dir for test");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.file(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs for test file");
        }
        std::fs::write(&path, bytes).expect("write test file");
        path
    }

    /// Writes the fake Blender executable and marks it executable (unix).
    fn write_fake_blender(&self) -> PathBuf {
        let path = self.write("fake-blender", FAKE_BLENDER.as_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o755);
            std::fs::set_permissions(&path, perms).expect("chmod fake blender");
        }
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct Run {
    output: Output,
    elapsed: Duration,
}

/// Runs the worker binary with `args` (OsString-ready) and extra env vars.
fn run_worker(args: &[&str], envs: &[(&str, &Path)]) -> Run {
    let started = Instant::now();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dabi_import_worker"));
    cmd.args(args);
    for (key, value) in envs {
        cmd.env(key, value);
    }
    let output = cmd.output().expect("spawn dabi_import_worker");
    Run {
        output,
        elapsed: started.elapsed(),
    }
}

fn stdout_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Reads the fake Blender's recorded argv (one token per line).
fn recorded_argv(record: &Path) -> Vec<String> {
    std::fs::read_to_string(record)
        .expect("fake blender recorded argv")
        .lines()
        .map(ToOwned::to_owned)
        .collect()
}

#[test]
fn fake_blender_success_converts_and_cleans_staging() {
    let tmp = TempDir::new("ok");
    let fake = tmp.write_fake_blender();
    let input = tmp.write("scene.fbx", b"not a real fbx (fake ignores it)");
    let output = tmp.file("result.glb");
    let record = tmp.file("argv.txt");

    let run = run_worker(
        &[
            input.to_str().expect("utf8 temp path"),
            output.to_str().expect("utf8 temp path"),
            "--blender",
            fake.to_str().expect("utf8 temp path"),
        ],
        &[("FAKE_BLENDER_ARGV", &record)],
    );

    assert!(
        run.output.status.success(),
        "worker failed: {}",
        stderr_text(&run.output)
    );
    assert_eq!(run.output.status.code(), Some(0));

    // Exactly one summary line on stdout.
    let stdout = stdout_text(&run.output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "stdout: {stdout:?}");
    assert!(lines[0].starts_with("converted "), "line: {}", lines[0]);
    assert!(lines[0].contains("(32 bytes, "), "line: {}", lines[0]);

    // Published output is exactly the fake's GLB bytes.
    let published = std::fs::read(&output).expect("output must exist");
    assert_eq!(published, FAKE_GLB_BYTES);

    // Recorded argv: host flags present, forbidden flags absent, script staged.
    let argv = recorded_argv(&record);
    assert_eq!(argv[0], "--background", "argv: {argv:?}");
    assert_eq!(argv[1], "--factory-startup", "argv: {argv:?}");
    for required in ["--disable-autoexec", "--offline-mode", "--python-exit-code"] {
        assert!(
            argv.contains(&required.to_owned()),
            "argv missing {required}: {argv:?}"
        );
    }
    for forbidden in ["--python-text", "--enable-autoexec", "-y", "--python-expr"] {
        assert!(
            !argv.contains(&forbidden.to_owned()),
            "argv contains forbidden {forbidden}: {argv:?}"
        );
    }
    let python_at = argv
        .iter()
        .position(|a| a == "--python")
        .expect("--python recorded");
    let script = &argv[python_at + 1];
    assert!(script.ends_with("convert.py"), "script path: {script}");
    assert!(
        script.contains("dabi_import_worker"),
        "script must be staged under dabi_import_worker/: {script}"
    );

    // After `--`: original input, then the STAGED output (not the destination).
    let sep = argv.iter().position(|a| a == "--").expect("-- recorded");
    assert_eq!(argv[sep + 1], input.display().to_string());
    let staged_output = &argv[sep + 2];
    assert!(
        staged_output.ends_with("output.glb"),
        "staged: {staged_output}"
    );
    assert_ne!(staged_output, &output.display().to_string());

    // Staging tree removed after the run (script path captured above is gone).
    assert!(
        !Path::new(script).exists(),
        "staged script must be cleaned up: {script}"
    );
}

#[test]
fn fake_blender_blend_input_uses_positional_load() {
    let tmp = TempDir::new("blend");
    let fake = tmp.write_fake_blender();
    let input = tmp.write("scene.blend", b"not a real blend (fake ignores it)");
    let output = tmp.file("result.glb");
    let record = tmp.file("argv.txt");

    let run = run_worker(
        &[
            input.to_str().expect("utf8 temp path"),
            output.to_str().expect("utf8 temp path"),
            "--blender",
            fake.to_str().expect("utf8 temp path"),
        ],
        &[("FAKE_BLENDER_ARGV", &record)],
    );

    assert!(
        run.output.status.success(),
        "worker failed: {}",
        stderr_text(&run.output)
    );
    assert!(output.exists(), "output must exist");

    let argv = recorded_argv(&record);
    assert_eq!(argv[0], "--background", "argv: {argv:?}");
    assert_eq!(
        argv[1],
        input.display().to_string(),
        ".blend must be the positional argument: {argv:?}"
    );
    assert!(
        !argv.contains(&"--factory-startup".to_owned()),
        "no --factory-startup for .blend: {argv:?}"
    );
    assert!(argv.contains(&"--disable-autoexec".to_owned()));
}

#[test]
fn fake_blender_failure_leaves_no_output() {
    let tmp = TempDir::new("fail");
    let fake = tmp.write_fake_blender();
    let input = tmp.write("scene.fbx", b"fake input");
    let output = tmp.file("result.glb");
    let record = tmp.file("argv.txt");

    let run = run_worker(
        &[
            input.to_str().expect("utf8 temp path"),
            output.to_str().expect("utf8 temp path"),
            "--blender",
            fake.to_str().expect("utf8 temp path"),
        ],
        &[
            ("FAKE_BLENDER_ARGV", &record),
            ("FAKE_BLENDER_MODE", Path::new("fail")),
        ],
    );

    assert_eq!(
        run.output.status.code(),
        Some(1),
        "stderr: {}",
        stderr_text(&run.output)
    );
    assert!(
        !output.exists(),
        "failed conversion must not publish an output file"
    );
    let stderr = stderr_text(&run.output);
    assert!(
        stderr.contains("fake blender failure diagnostic"),
        "stderr must echo blender output: {stderr}"
    );
    assert!(
        stderr.contains("blender:"),
        "stderr must prefix lines: {stderr}"
    );
}

#[test]
fn fake_blender_timeout_kills_and_leaves_no_output() {
    let tmp = TempDir::new("slow");
    let fake = tmp.write_fake_blender();
    let input = tmp.write("scene.usd", b"fake input");
    let output = tmp.file("result.glb");

    let run = run_worker(
        &[
            input.to_str().expect("utf8 temp path"),
            output.to_str().expect("utf8 temp path"),
            "--blender",
            fake.to_str().expect("utf8 temp path"),
            "--timeout",
            "1",
        ],
        &[("FAKE_BLENDER_MODE", Path::new("slow"))],
    );

    assert_eq!(
        run.output.status.code(),
        Some(1),
        "stderr: {}",
        stderr_text(&run.output)
    );
    assert!(
        run.elapsed < Duration::from_secs(4),
        "timeout must kill the 5s fake quickly (took {:?})",
        run.elapsed
    );
    assert!(
        run.elapsed >= Duration::from_millis(900),
        "worker should wait ~1s for the timeout (took {:?})",
        run.elapsed
    );
    assert!(
        !output.exists(),
        "timed-out conversion must publish nothing"
    );
    assert!(
        stderr_text(&run.output).contains("timed out"),
        "stderr: {}",
        stderr_text(&run.output)
    );
}

#[test]
fn usage_exit_codes() {
    // No args -> usage error exit 2 with usage on stderr.
    let run = run_worker(&[], &[]);
    assert_eq!(run.output.status.code(), Some(2));
    assert!(
        stderr_text(&run.output).contains("Usage: dabi_import_worker"),
        "stderr: {}",
        stderr_text(&run.output)
    );

    // Unknown flag -> exit 2.
    let run = run_worker(&["in.fbx", "out.glb", "--bogus"], &[]);
    assert_eq!(run.output.status.code(), Some(2));

    // Non-.glb output -> exit 2.
    let run = run_worker(&["in.fbx", "out.gltf"], &[]);
    assert_eq!(run.output.status.code(), Some(2));

    // --help -> usage on stdout, exit 0.
    let run = run_worker(&["--help"], &[]);
    assert_eq!(run.output.status.code(), Some(0));
    assert!(
        stdout_text(&run.output).contains("Usage: dabi_import_worker"),
        "stdout: {}",
        stdout_text(&run.output)
    );
}

#[test]
fn unsupported_input_extension_exits_1() {
    let tmp = TempDir::new("ext");
    let fake = tmp.write_fake_blender();
    let input = tmp.write("mesh.obj", b"fake input");
    let output = tmp.file("result.glb");

    let run = run_worker(
        &[
            input.to_str().expect("utf8 temp path"),
            output.to_str().expect("utf8 temp path"),
            "--blender",
            fake.to_str().expect("utf8 temp path"),
        ],
        &[],
    );

    assert_eq!(run.output.status.code(), Some(1));
    assert!(
        stderr_text(&run.output).contains("unsupported input extension"),
        "stderr: {}",
        stderr_text(&run.output)
    );
    assert!(!output.exists());
}
