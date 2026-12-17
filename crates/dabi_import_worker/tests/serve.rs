//! Subprocess smoke tests for `dabi_import_worker --serve` (NDJSON mode):
//! the binary is spawned with piped stdin/stdout, fed job lines, and its
//! stdout JSON lines are asserted. Lib-level loop behaviour (including
//! the Box.glb parity numbers) is covered by the unit tests in
//! `src/serve.rs`; these tests pin the process contract: one response
//! line per job, per-job errors never kill the worker, EOF exits 0.
//!
//! Every spawn is deadline-bounded (15s): a hung worker fails the test
//! instead of hanging the suite.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(rel)
}

/// Builds one job line JSON-escaped via serde (path/format as given).
fn job_line(path: &Path, format: Option<&str>) -> String {
    match format {
        Some(format) => {
            serde_json::json!({ "path": path.display().to_string(), "format": format }).to_string()
        }
        None => serde_json::json!({ "path": path.display().to_string() }).to_string(),
    }
}

/// Spawns `--serve`, writes `input` to its stdin, closes stdin, and
/// collects output with a hard deadline.
fn run_serve(input: &str) -> Output {
    run_serve_args(&["--serve"], input)
}

/// Spawns the worker with `args` (normally `--serve` plus optional
/// `--root`), writes `input` to its stdin, and collects output with the
/// same 15s hard deadline as [`run_serve`].
fn run_serve_args(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_dabi_import_worker"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn dabi_import_worker --serve");
    child
        .stdin
        .as_mut()
        .expect("piped stdin")
        .write_all(input.as_bytes())
        .expect("write serve input");
    // Closing stdin signals EOF; the worker must exit 0 on its own.
    drop(child.stdin.take());
    let deadline = Instant::now() + Duration::from_secs(15);
    while child.try_wait().expect("poll worker").is_none() {
        assert!(
            Instant::now() < deadline,
            "worker did not exit within 15s of stdin EOF"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
    child.wait_with_output().expect("collect worker output")
}

fn responses(output: &Output) -> Vec<serde_json::Value> {
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .map(|line| serde_json::from_str(line).expect("each stdout line must be JSON"))
        .collect()
}

fn temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "dabi_worker_serve_it_{label}_{}_{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Minimal s16 mono 22050 Hz WAV, 11025 frames (same hand-built header
/// construction as the `dabi_cli` export tests; samples are zero).
fn tiny_wav_bytes() -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&22050_u32.to_le_bytes());
    fmt.extend_from_slice(&44100_u32.to_le_bytes());
    fmt.extend_from_slice(&2_u16.to_le_bytes());
    fmt.extend_from_slice(&16_u16.to_le_bytes());
    let data = vec![0_u8; 22050];
    let mut chunks = Vec::new();
    for (id, body) in [(b"fmt " as &[u8], &fmt), (b"data" as &[u8], &data)] {
        chunks.extend_from_slice(id);
        chunks.extend_from_slice(
            &u32::try_from(body.len())
                .expect("tiny wav fits u32")
                .to_le_bytes(),
        );
        chunks.extend_from_slice(body);
        if body.len() % 2 == 1 {
            chunks.push(0);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(
        &u32::try_from(4 + chunks.len())
            .expect("tiny wav fits u32")
            .to_le_bytes(),
    );
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&chunks);
    out
}

#[test]
fn serve_glb_without_format_field_dispatches_by_extension() {
    let input = format!("{}\n", job_line(&fixture("glb/Box.glb"), None));
    let output = run_serve(&input);
    assert_eq!(output.status.code(), Some(0));
    let lines = responses(&output);
    assert_eq!(lines.len(), 1, "stdout lines: {lines:?}");
    // Parity with `dabi_cli inspect fixtures/glb/Box.glb --json`
    // (meshes 1, nodes 2, vertices 24, triangles 12, materials 1).
    let result = &lines[0]["result"];
    assert_eq!(lines[0]["ok"], true, "response: {}", lines[0]);
    assert_eq!(result["format"], "glb");
    assert_eq!(result["meshes"], 1);
    assert_eq!(result["nodes"], 2);
    assert_eq!(result["vertices"], 24);
    assert_eq!(result["triangles"], 12);
    assert_eq!(result["materials"], 1);
}

#[test]
fn serve_bad_json_line_errors_and_worker_survives() {
    let input = format!(
        "not json at all\n{}\n",
        job_line(&fixture("glb/Box.glb"), Some("glb"))
    );
    let output = run_serve(&input);
    assert_eq!(output.status.code(), Some(0));
    let lines = responses(&output);
    assert_eq!(lines.len(), 2, "stdout lines: {lines:?}");
    assert_eq!(lines[0]["ok"], false, "first: {}", lines[0]);
    assert!(
        lines[0]["error"]
            .as_str()
            .is_some_and(|m| m.contains("invalid job")),
        "first: {}",
        lines[0]
    );
    assert_eq!(lines[1]["ok"], true, "second: {}", lines[1]);
    assert_eq!(lines[1]["result"]["triangles"], 12);
}

#[test]
fn serve_unknown_format_and_missing_file_are_per_job_errors() {
    let missing = Path::new("/no/such/missing.glb");
    let input = format!(
        "{}\n{}\n",
        job_line(missing, Some("bogus")),
        job_line(missing, Some("glb"))
    );
    let output = run_serve(&input);
    assert_eq!(output.status.code(), Some(0));
    let lines = responses(&output);
    assert_eq!(lines.len(), 2, "stdout lines: {lines:?}");
    assert_eq!(lines[0]["ok"], false, "first: {}", lines[0]);
    assert!(
        lines[0]["error"]
            .as_str()
            .is_some_and(|m| m.contains("unsupported inspect format: bogus")),
        "first: {}",
        lines[0]
    );
    assert_eq!(lines[1]["ok"], false, "second: {}", lines[1]);
    assert!(
        lines[1]["error"]
            .as_str()
            .is_some_and(|m| m.contains("/no/such/missing.glb")),
        "second: {}",
        lines[1]
    );
}

#[test]
fn serve_usda_and_wav_jobs() {
    let dir = temp_dir("mixed");
    let usda = dir.join("tri.usda");
    std::fs::write(
        &usda,
        "#usda 1.0\ndef Mesh \"Tri\"\n{\n    float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    int[] faceVertexCounts = [3]\n    int[] faceVertexIndices = [0, 1, 2]\n}\n",
    )
    .expect("write usda fixture");
    let wav = dir.join("tiny.wav");
    std::fs::write(&wav, tiny_wav_bytes()).expect("write wav fixture");

    let input = format!("{}\n{}\n", job_line(&usda, None), job_line(&wav, None));
    let output = run_serve(&input);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(output.status.code(), Some(0));
    let lines = responses(&output);
    assert_eq!(lines.len(), 2, "stdout lines: {lines:?}");

    let usda_result = &lines[0]["result"];
    assert_eq!(lines[0]["ok"], true, "usda: {}", lines[0]);
    assert_eq!(usda_result["format"], "usda");
    assert_eq!(usda_result["meshes"], 1);
    assert_eq!(usda_result["triangles"], 1);
    assert_eq!(usda_result["vertices"], 3);

    let wav_result = &lines[1]["result"];
    assert_eq!(lines[1]["ok"], true, "wav: {}", lines[1]);
    assert_eq!(wav_result["format"], "wav");
    assert_eq!(wav_result["audios"], 1);
    assert_eq!(wav_result["audio_sample_rate"], 22050);
    assert_eq!(wav_result["audio_channels"], 1);
    let duration = wav_result["audio_duration_secs"]
        .as_f64()
        .expect("wav duration present");
    assert!((duration - 0.5).abs() < 1e-6, "duration: {duration}");
}

#[test]
fn serve_empty_stdin_exits_zero_with_no_output() {
    let output = run_serve("");
    assert_eq!(output.status.code(), Some(0));
    assert!(
        output.stdout.is_empty(),
        "stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn serve_with_conversion_positionals_is_usage_error() {
    let output = Command::new(env!("CARGO_BIN_EXE_dabi_import_worker"))
        .args(["--serve", "in.fbx", "out.glb"])
        .output()
        .expect("spawn worker");
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--serve cannot be combined"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn serve_root_confines_relative_and_absolute_job_paths() {
    let base = temp_dir("root_cli");
    let root = base.join("root");
    std::fs::create_dir_all(&root).expect("create root dir");
    std::fs::copy(fixture("glb/Box.glb"), root.join("Box.glb")).expect("copy inside fixture");
    let outside = base.join("outside.glb");
    std::fs::copy(fixture("glb/Box.glb"), &outside).expect("copy outside fixture");
    let canonical_outside = std::fs::canonicalize(&outside).expect("canonical outside");
    let root_arg = root.display().to_string();
    let outside_arg = canonical_outside.display().to_string();
    let input = format!(
        "{{\"path\": \"Box.glb\"}}\n\
         {{\"path\": \"../outside.glb\"}}\n\
         {{\"path\": \"{outside_arg}\"}}\n\
         {{\"path\": \"Box.glb\"}}\n"
    );
    let output = run_serve_args(&["--serve", "--root", &root_arg], &input);
    let _ = std::fs::remove_dir_all(&base);
    assert_eq!(output.status.code(), Some(0));
    let lines = responses(&output);
    assert_eq!(lines.len(), 4, "stdout lines: {lines:?}");
    assert_eq!(lines[0]["ok"], true, "relative inside: {}", lines[0]);
    assert_eq!(lines[0]["result"]["meshes"], 1);
    assert_eq!(lines[0]["result"]["triangles"], 12);
    assert_eq!(lines[1]["ok"], false, "traversal: {}", lines[1]);
    assert!(
        lines[1]["error"]
            .as_str()
            .is_some_and(|m| m.contains("invalid serve path ../outside.glb")),
        "traversal error: {}",
        lines[1]
    );
    assert_eq!(lines[2]["ok"], false, "absolute outside: {}", lines[2]);
    assert!(
        lines[2]["error"]
            .as_str()
            .is_some_and(|m| m.starts_with("path outside serve root: ")),
        "outside error: {}",
        lines[2]
    );
    assert_eq!(lines[3]["ok"], true, "good job continues: {}", lines[3]);
    assert_eq!(lines[3]["result"]["triangles"], 12);
}

#[test]
fn serve_root_usage_errors_and_missing_root_exit_nonzero() {
    // `--serve --root` missing value -> usage error exit 2.
    let output = Command::new(env!("CARGO_BIN_EXE_dabi_import_worker"))
        .args(["--serve", "--root"])
        .output()
        .expect("spawn worker");
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("flag --root requires a value"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // `--root` without `--serve` -> usage error exit 2.
    let output = Command::new(env!("CARGO_BIN_EXE_dabi_import_worker"))
        .args(["--root", "/tmp/not-used"])
        .output()
        .expect("spawn worker");
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("flag --root requires --serve"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // Nonexistent serve root -> startup failure exit 1, no job output.
    let base = temp_dir("root_missing_bin");
    let missing = base.join("does-not-exist");
    let missing_arg = missing.display().to_string();
    let output = run_serve_args(&["--serve", "--root", &missing_arg], "");
    let _ = std::fs::remove_dir_all(&base);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        output.stdout.is_empty(),
        "stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("invalid serve root"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
