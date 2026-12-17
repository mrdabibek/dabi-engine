//! `--serve` NDJSON job loop: newline-delimited JSON in, one JSON line
//! out per job, sequential v1 (no threads; an async pool is a follow-up).
//!
//! # Protocol
//!
//! Each non-blank input line is one job:
//!
//! ```json
//! {"path": "/abs/or/relative/Box.glb", "format": "glb"}
//! ```
//!
//! - `path` (required, string): filesystem path to import.
//! - `format` (optional, string): one of `glb`, `gltf`, `fbx`, `obj`,
//!   `usda`, `usd`, `stl`, `ply`, `xyz`, `wav` (case-insensitive; a leading
//!   `.` is tolerated).
//!   When absent, dispatch is by the path's lowercased extension,
//!   mirroring `dabi_cli::run_inspect`'s table exactly — including the
//!   OBJ sibling-`<stem>.mtl` heuristic and the rejection of `.usd` by
//!   extension (text USD by extension is `.usda`; an explicit
//!   `"format": "usd"` selects the same `import_usd` byte-sniffing path
//!   as `"usda"`).
//! - `include_scene` (optional, boolean, default `false`): when
//!   `true`, a successful response's `result` also carries `"scene"`:
//!   the full canonical scene (`ImportOutcome.scene`) as JSON. This is
//!   the shape the editor consumes to build a document without parsing
//!   in-process. A scene JSON can be large (inline buffers/base64), so
//!   this mode is meant for the local editor↔worker pipe only — do not
//!   send it over a network. Absent or `false`, the response is
//!   byte-identical to the counts-only shape below. A non-boolean
//!   value (e.g. `"yes"`) makes the whole job malformed (error line,
//!   loop continues); `include_scene: true` on a `wav` job (no
//!   canonical scene exists) is likewise a per-job error.
//!
//! Each job produces exactly one output line:
//!
//! - success: `{"ok": true, "result": {...}}` where `result` is a
//!   [`WorkerSummary`] — the same field set as `dabi_cli`'s
//!   `InspectSummary` (this crate defines its own struct rather than
//!   depending on the Tier-6 CLI crate);
//! - failure: `{"ok": false, "error": "..."}`. Error strings mirror
//!   `run_inspect` where sensible (`failed to read <path>: ...`,
//!   `failed to import <path>: ...`, `unsupported inspect format: X`).
//!
//! A malformed job line (bad JSON, missing `path`, …) yields an error
//! line and the loop **continues** — one bad job never kills the worker.
//! Blank lines are skipped (no output, not counted). EOF ends the loop
//! normally. Output is flushed after every job so an interactive caller
//! (the editor) receives results without buffering delay.
//!
//! # Serve root confinement (`--root`)
//!
//! The binary accepts `--serve --root <dir>` (or `--root=<dir>`). When a
//! root is supplied, [`run_worker_in`] mounts it with `dabi_vfs::FsVfs`
//! and every job's `path` is resolved through containment before any
//! reader runs:
//!
//! - a relative `path` is interpreted relative to the serve root (not
//!   the process cwd) and must be a valid portable virtual path
//!   (`dabi_vfs::VfsPath`: no `..`, no leading `/`, no drive prefix, no
//!   backslash, no NUL);
//! - an absolute `path` is accepted only when it lies lexically under
//!   the canonical serve root; anything else fails with a per-job
//!   `path outside serve root: <path>` error line;
//! - any symbolic-link component under the root — escaping or contained
//!   — is rejected as a per-job error; symlinks are never followed;
//! - the resolved absolute path is what the readers open and what the
//!   response summary's `path` field displays. The OBJ sibling-MTL probe
//!   is also resolved through the same containment check.
//!
//! Without a root (the default [`WorkerOptions`]) job paths are used
//! verbatim, byte-identical to the historic behavior. Root confinement
//! covers the primary job path and the OBJ sibling-MTL probe; v1 does
//! not confine transitive external resource loads performed inside
//! importers (e.g. a glTF external buffer resolved by `import_gltf`),
//! and the same TOCTOU local-trust caveat as `dabi_vfs` applies.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use dabi_vfs::{FsVfs, VfsError};
use serde::{Deserialize, Serialize};

/// One import job, as sent by the caller on one stdin line.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct JobRequest {
    /// Filesystem path of the asset to import (required).
    pub path: String,
    /// Optional explicit format override (`glb`, `gltf`, `fbx`, `obj`,
    /// `usda`, `usd`, `stl`, `ply`, `xyz`, `wav`; case-insensitive, leading
    /// `.` tolerated).
    /// Absent means dispatch by the path's extension.
    #[serde(default)]
    pub format: Option<String>,
    /// When `true`, a successful response's `result` gains a `"scene"`
    /// field holding the full canonical scene as JSON (local-pipe
    /// only; see the module docs). Absent/`false` keeps the historic
    /// counts-only response byte-identical. A non-boolean value fails
    /// job deserialization, yielding an `ok: false` line.
    #[serde(default)]
    pub include_scene: bool,
}

/// Summary of one imported asset: the same field set as `dabi_cli`'s
/// `InspectSummary`, defined locally because this crate must not depend
/// on the Tier-6 `dabi_cli` application crate. For `wav` inputs the mesh
/// counts are `0`, `audios` is `1`, and the `audio_*` fields carry the
/// single clip's header values; for mesh formats the `audio_*` fields
/// are `null` (mirroring `run_inspect`) and `audios` is the scene's
/// canonical audio count.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkerSummary {
    /// Inspected path, as displayed (lossy).
    pub path: String,
    /// Lowercased format actually dispatched on (`"glb"`, `"gltf"`,
    /// `"fbx"`, `"obj"`, `"usda"`, `"usd"`, `"stl"`, `"ply"`, `"xyz"`, or
    /// `"wav"`).
    pub format: String,
    /// Number of canonical meshes.
    pub meshes: usize,
    /// Number of canonical nodes.
    pub nodes: usize,
    /// Total vertices across all canonical meshes.
    pub vertices: usize,
    /// Total complete triangles across all canonical meshes.
    pub triangles: usize,
    /// Number of canonical materials.
    pub materials: usize,
    /// Number of canonical textures.
    pub textures: usize,
    /// Number of canonical animation clips.
    pub animations: usize,
    /// Number of canonical skins.
    pub skins: usize,
    /// Number of canonical audio clips (`1` for a `wav` job).
    pub audios: usize,
    /// Sample rate (Hz) of the inspected audio clip, if known.
    pub audio_sample_rate: Option<u32>,
    /// Channel count of the inspected audio clip, if known.
    pub audio_channels: Option<u16>,
    /// Duration (seconds) of the inspected audio clip, if derivable.
    pub audio_duration_secs: Option<f32>,
    /// Importer diagnostics (lossy/unsupported-feature notes).
    pub diagnostics: Vec<String>,
}

/// Options controlling one `--serve` run.
///
/// The default matches the historic unconfined behavior (`root: None`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerOptions {
    /// Optional serve root directory. When `Some`, the directory must
    /// exist and be a directory at loop start (otherwise [`run_worker_in`]
    /// returns an I/O error before processing any job), and every job path
    /// is resolved inside it with `dabi_vfs::FsVfs` containment: relative
    /// paths are taken relative to the root, absolute paths must lie
    /// lexically under the canonical root, and traversal or any symlink
    /// component under the root is rejected as a per-job error.
    pub root: Option<PathBuf>,
}

/// Runs the NDJSON serve loop: reads job lines from `input` until EOF,
/// writes one JSON response line per non-blank job to `output` (flushed
/// after every job), and returns the number of jobs processed (successful
/// and failed jobs both count; blank lines do not).
///
/// Per-job failures (malformed JSON, unreadable file, importer
/// rejection, unknown format) are reported as `{"ok": false, ...}` lines
/// and never abort the loop. Only I/O failures on the input/output
/// streams themselves are returned as `Err`.
///
/// The loop is strictly sequential in v1: jobs run one at a time on the
/// caller's thread. A parallel pool queued behind this same protocol is
/// the documented follow-up; the wire format does not change.
pub fn run_worker<R: BufRead, W: Write>(input: R, output: W) -> io::Result<usize> {
    run_worker_in(input, output, WorkerOptions::default())
}

/// Runs the NDJSON serve loop with [`WorkerOptions`] (same per-job
/// contract as [`run_worker`]). With `options.root` set, the root is
/// mounted once at loop start with `dabi_vfs::FsVfs`; an invalid root
/// returns an `io::Error` with `ErrorKind::InvalidInput` and no jobs are
/// processed. Per-job containment failures are ordinary `ok: false`
/// lines and the loop continues.
pub fn run_worker_in<R: BufRead, W: Write>(
    input: R,
    mut output: W,
    options: WorkerOptions,
) -> io::Result<usize> {
    let WorkerOptions { root } = options;
    let root = match root {
        Some(root) => Some(FsVfs::new(&root).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid serve root {}: {error}", root.display()),
            )
        })?),
        None => None,
    };
    let mut processed = 0_usize;
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        processed += 1;
        let response = process_line(&line, root.as_ref());
        output.write_all(response.as_bytes())?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
    Ok(processed)
}

/// Processes one job line into its single-line JSON response. Never
/// panics on malformed input: bad JSON becomes an `ok: false` line.
fn process_line(line: &str, root: Option<&FsVfs>) -> String {
    let job: JobRequest = match serde_json::from_str(line) {
        Ok(job) => job,
        Err(error) => {
            return error_line(&format!("invalid job: {error}"));
        }
    };
    match inspect_path(&job.path, job.format.as_deref(), job.include_scene, root) {
        Ok((summary, scene)) => {
            if job.include_scene {
                match scene {
                    Some(scene_value) => ok_line_with_scene(&summary, scene_value),
                    None => error_line(&format!(
                        "include_scene requested but no canonical scene for {}",
                        job.path
                    )),
                }
            } else {
                // Historic counts-only response, byte-identical.
                ok_line(&summary)
            }
        }
        Err(message) => error_line(&message),
    }
}

fn ok_line(summary: &WorkerSummary) -> String {
    // Serializing this plain-data struct cannot fail in practice; the
    // fallback keeps the loop panic-free regardless.
    serde_json::to_string(&serde_json::json!({ "ok": true, "result": summary }))
        .unwrap_or_else(|_| FALLBACK_ERROR_LINE.to_owned())
}

/// Success line with the canonical scene embedded: `result` is the
/// summary object plus a `"scene"` field (the
/// `serde_json::to_value` of the import outcome's canonical scene).
fn ok_line_with_scene(summary: &WorkerSummary, scene: serde_json::Value) -> String {
    let Ok(mut result) = serde_json::to_value(summary) else {
        return FALLBACK_ERROR_LINE.to_owned();
    };
    if let serde_json::Value::Object(map) = &mut result {
        map.insert("scene".to_owned(), scene);
    }
    serde_json::to_string(&serde_json::json!({ "ok": true, "result": result }))
        .unwrap_or_else(|_| FALLBACK_ERROR_LINE.to_owned())
}

fn error_line(message: &str) -> String {
    serde_json::to_string(&serde_json::json!({ "ok": false, "error": message }))
        .unwrap_or_else(|_| FALLBACK_ERROR_LINE.to_owned())
}

/// Static last-resort response if response serialization itself fails.
const FALLBACK_ERROR_LINE: &str = "{\"ok\":false,\"error\":\"serialization failed\"}";

/// Normalizes an explicit format override: trim surrounding whitespace,
/// drop one leading `.`, lowercase. (Extension-derived formats are
/// already lowercased without a dot.)
fn normalize_format(raw: &str) -> String {
    raw.trim()
        .strip_prefix('.')
        .unwrap_or_else(|| raw.trim())
        .to_lowercase()
}

/// Imports the asset at `path` as wav and builds its single-clip
/// summary (mesh counts 0, `audios` 1, header fields from the clip).
fn wav_summary(path: &Path, format: String) -> Result<WorkerSummary, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let audio = dabi_import::import_wav(&bytes)
        .map_err(|error| format!("failed to import {}: {error}", path.display()))?;
    Ok(WorkerSummary {
        path: path.display().to_string(),
        format,
        meshes: 0,
        nodes: 0,
        vertices: 0,
        triangles: 0,
        materials: 0,
        textures: 0,
        animations: 0,
        skins: 0,
        audios: 1,
        audio_sample_rate: audio.sample_rate,
        audio_channels: audio.channels,
        audio_duration_secs: audio.duration_secs,
        diagnostics: Vec::new(),
    })
}

/// Resolves one job's path through the optional serve root.
fn resolve_job_path(raw: &str, root: Option<&FsVfs>) -> Result<PathBuf, String> {
    let Some(vfs) = root else {
        return Ok(PathBuf::from(raw));
    };
    vfs.resolve_host(Path::new(raw))
        .map_err(|error| serve_vfs_error(raw, &error))
}

/// Formats a `dabi_vfs` resolution error as a per-job serve error string.
fn serve_vfs_error(raw: &str, error: &VfsError) -> String {
    match error {
        VfsError::OutsideRoot(_) => format!("path outside serve root: {raw}"),
        other => format!("invalid serve path {raw}: {other}"),
    }
}

/// Reads the sibling `<stem>.mtl` beside an OBJ input when it exists
/// (the `run_inspect` heuristic: `<stem>.mtl` always, never an
/// `mtllib`-parsed name). Under a serve root the sibling path also goes
/// through containment so a symlinked MTL cannot escape the root.
fn obj_sibling_mtl(path: &Path, root: Option<&FsVfs>) -> Result<Option<String>, String> {
    if path.file_stem().is_none() {
        return Ok(None);
    }
    let mtl_path = path.with_extension("mtl");
    if !mtl_path.is_file() {
        return Ok(None);
    }
    let mut resolved = mtl_path.clone();
    if let Some(vfs) = root {
        let raw = mtl_path.display().to_string();
        resolved = vfs
            .resolve_host(&mtl_path)
            .map_err(|error| serve_vfs_error(&raw, &error))?;
    }
    std::fs::read_to_string(&resolved)
        .map(Some)
        .map_err(|error| format!("failed to read {}: {error}", resolved.display()))
}

/// Imports the asset at the job's path and summarizes the canonical
/// result, mirroring `dabi_cli::run_inspect`'s dispatch:
///
/// - `wav`: read bytes, `dabi_import::import_wav`, single-clip summary;
/// - `glb`/`fbx`/`usda`/`usd`/`stl`: read bytes, call the matching
///   importer (`usd` reaches `import_usd` only via an explicit format
///   override; by extension `.usd` is unsupported, exactly as in
///   `run_inspect`);
/// - `ply`: read text, `dabi_import::import_ply`;
/// - `xyz`: read text, `dabi_import::import_xyz` (point cloud; no
///   faces — triangles report `0`);
/// - `gltf`: `dabi_import::import_gltf(path)` (path-based external
///   buffer resolution);
/// - `obj`: read text, sibling `<stem>.mtl` read and passed when it
///   exists (the `run_inspect` heuristic; `<stem>.mtl` always, never an
///   `mtllib`-parsed name);
/// - anything else (or no extension): `unsupported inspect format: ...`.
fn inspect_path(
    raw_path: &str,
    format_override: Option<&str>,
    include_scene: bool,
    root: Option<&FsVfs>,
) -> Result<(WorkerSummary, Option<serde_json::Value>), String> {
    let resolved_path = resolve_job_path(raw_path, root)?;
    let path = resolved_path.as_path();
    let (format, from_extension) = match format_override {
        Some(raw) => (normalize_format(raw), false),
        None => (
            path.extension()
                .map_or_default(|extension| extension.to_string_lossy().to_lowercase()),
            true,
        ),
    };
    if format == "wav" {
        // A wav import has no canonical scene; `include_scene` on
        // wav is answered as a per-job error by the caller.
        return Ok((wav_summary(path, format)?, None));
    }
    // `.usd` by extension is unsupported in run_inspect (text USD is
    // `.usda`); an explicit "usd" format override dispatches to the
    // same import_usd path as "usda".
    if format == "usd" && from_extension {
        return Err(format!("unsupported inspect format: {format}"));
    }
    let outcome = match format.as_str() {
        "glb" => {
            let bytes = std::fs::read(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            dabi_import::import_glb(&bytes)
        }
        "gltf" => dabi_import::import_gltf(path),
        "fbx" => {
            let bytes = std::fs::read(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            dabi_import::import_fbx(&bytes)
        }
        "obj" => {
            let obj_text = std::fs::read_to_string(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            let mtl_text = obj_sibling_mtl(path, root)?;
            dabi_import::import_obj(&obj_text, mtl_text.as_deref())
        }
        "usda" | "usd" => {
            let bytes = std::fs::read(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            dabi_import::import_usd(&bytes)
        }
        "stl" => {
            let bytes = std::fs::read(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            dabi_import::import_stl(&bytes)
        }
        "ply" => {
            let ply_text = std::fs::read_to_string(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            dabi_import::import_ply(&ply_text)
        }
        "xyz" => {
            let xyz_text = std::fs::read_to_string(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            dabi_import::import_xyz(&xyz_text)
        }
        "" if from_extension => {
            return Err(format!(
                "unsupported inspect format: {} (no extension)",
                path.display()
            ));
        }
        other => return Err(format!("unsupported inspect format: {other}")),
    }
    .map_err(|error| format!("failed to import {}: {error}", path.display()))?;

    let scene = &outcome.scene;
    // Serialize the canonical scene only when asked: counts-only jobs
    // skip the (potentially large) JSON conversion entirely. A
    // serialization failure degrades to `None`, which the caller
    // turns into a per-job error when `include_scene` was set.
    let scene_value = if include_scene {
        serde_json::to_value(&outcome.scene).ok()
    } else {
        None
    };
    Ok((
        WorkerSummary {
            path: path.display().to_string(),
            format,
            meshes: outcome.report.mesh_count,
            nodes: outcome.report.node_count,
            vertices: outcome.report.vertex_count,
            triangles: outcome.report.triangle_count,
            materials: scene.material_count(),
            textures: scene.texture_count(),
            animations: scene.animation_count(),
            skins: scene.skin_count(),
            audios: scene.audio_count(),
            audio_sample_rate: None,
            audio_channels: None,
            audio_duration_secs: None,
            diagnostics: outcome.report.diagnostics,
        },
        scene_value,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fixture(rel: &str) -> String {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
            .display()
            .to_string()
    }

    /// Runs the loop over `input` and returns (jobs processed, parsed
    /// response lines).
    fn run_loop(input: &str) -> (usize, Vec<serde_json::Value>) {
        let mut out: Vec<u8> = Vec::new();
        let count = run_worker(Cursor::new(input.as_bytes()), &mut out)
            .expect("loop over in-memory streams must not io-fail");
        let text = String::from_utf8(out).expect("responses are utf8");
        let values = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("each response line is JSON"))
            .collect();
        (count, values)
    }

    /// Runs the loop with explicit [`WorkerOptions`] over `input`.
    fn run_loop_with(input: &str, options: WorkerOptions) -> (usize, Vec<serde_json::Value>) {
        let mut out: Vec<u8> = Vec::new();
        let count = run_worker_in(Cursor::new(input.as_bytes()), &mut out, options)
            .expect("loop over in-memory streams must not io-fail");
        let text = String::from_utf8(out).expect("responses are utf8");
        let values = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("each response line is JSON"))
            .collect();
        (count, values)
    }

    fn temp_dir(label: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dabi_worker_serve_{label}_{}_{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn box_glb_job_matches_cli_inspect_numbers() {
        // Measured parity target: `dabi_cli inspect fixtures/glb/Box.glb`
        // reports meshes 1, nodes 2, vertices 24, triangles 12,
        // materials 1, textures/animations/skins/audios 0, one diagnostic.
        let job = format!("{{\"path\": \"{}\"}}\n", fixture("glb/Box.glb"));
        let (count, responses) = run_loop(&job);
        assert_eq!(count, 1);
        let response = &responses[0];
        assert_eq!(response["ok"], true, "response: {response}");
        let result = &response["result"];
        assert_eq!(result["format"], "glb");
        assert_eq!(result["meshes"], 1);
        assert_eq!(result["nodes"], 2);
        assert_eq!(result["vertices"], 24);
        assert_eq!(result["triangles"], 12);
        assert_eq!(result["materials"], 1);
        assert_eq!(result["textures"], 0);
        assert_eq!(result["animations"], 0);
        assert_eq!(result["skins"], 0);
        assert_eq!(result["audios"], 0);
        assert_eq!(result["audio_sample_rate"], serde_json::Value::Null);
        let diagnostics = result["diagnostics"].as_array().expect("diagnostics array");
        assert_eq!(diagnostics.len(), 1, "diagnostics: {diagnostics:?}");
    }

    #[test]
    fn bad_json_line_errors_and_next_job_still_runs() {
        let input = format!(
            "this is not json\n{{\"path\": \"{}\"}}\n",
            fixture("glb/Box.glb")
        );
        let (count, responses) = run_loop(&input);
        assert_eq!(count, 2);
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["ok"], false, "first: {}", responses[0]);
        assert!(
            responses[0]["error"]
                .as_str()
                .is_some_and(|m| m.contains("invalid job")),
            "first: {}",
            responses[0]
        );
        assert_eq!(responses[1]["ok"], true, "second: {}", responses[1]);
        assert_eq!(responses[1]["result"]["triangles"], 12);
    }

    #[test]
    fn unknown_format_and_missing_file_are_per_job_errors() {
        let input = concat!(
            "{\"path\": \"/no/such/thing.glb\", \"format\": \"bogus\"}\n",
            "{\"path\": \"/no/such/missing.glb\"}\n",
            "{\"format\": \"glb\"}\n"
        );
        let (count, responses) = run_loop(input);
        assert_eq!(count, 3);
        assert_eq!(responses[0]["ok"], false);
        assert!(
            responses[0]["error"]
                .as_str()
                .is_some_and(|m| m.contains("unsupported inspect format: bogus")),
            "first: {}",
            responses[0]
        );
        assert_eq!(responses[1]["ok"], false);
        assert!(
            responses[1]["error"]
                .as_str()
                .is_some_and(|m| m.contains("/no/such/missing.glb")),
            "second: {}",
            responses[1]
        );
        // Missing required `path` field: malformed job, still answered.
        assert_eq!(responses[2]["ok"], false, "third: {}", responses[2]);
    }

    #[test]
    fn extension_dispatch_needs_no_format_field() {
        let job = format!("{{\"path\": \"{}\"}}\n", fixture("obj/triangle.obj"));
        let (count, responses) = run_loop(&job);
        assert_eq!(count, 1);
        let result = &responses[0]["result"];
        assert_eq!(responses[0]["ok"], true, "response: {}", responses[0]);
        assert_eq!(result["format"], "obj");
        assert_eq!(result["meshes"], 1);
        assert_eq!(result["triangles"], 1);
    }

    #[test]
    fn empty_and_blank_input_processes_zero_jobs() {
        let (count, responses) = run_loop("");
        assert_eq!(count, 0);
        assert_eq!(responses.len(), 0);
        let (count, responses) = run_loop("\n\n   \n");
        assert_eq!(count, 0);
        assert_eq!(responses.len(), 0);
    }

    #[test]
    fn explicit_usd_format_and_usda_extension_both_import() {
        let dir = temp_dir("usda");
        let path = dir.join("tri.usda");
        std::fs::write(
            &path,
            "#usda 1.0\ndef Mesh \"Tri\"\n{\n    float3[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    int[] faceVertexCounts = [3]\n    int[] faceVertexIndices = [0, 1, 2]\n}\n",
        )
        .expect("write usda fixture");
        let input = format!(
            "{{\"path\": \"{}\"}}\n{{\"path\": \"{}\", \"format\": \"usd\"}}\n",
            path.display(),
            path.display()
        );
        let (count, responses) = run_loop(&input);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(count, 2);
        assert_eq!(responses[0]["ok"], true, "ext: {}", responses[0]);
        assert_eq!(responses[0]["result"]["format"], "usda");
        assert_eq!(responses[0]["result"]["meshes"], 1);
        assert_eq!(responses[0]["result"]["triangles"], 1);
        assert_eq!(responses[0]["result"]["vertices"], 3);
        assert_eq!(responses[1]["ok"], true, "explicit: {}", responses[1]);
        assert_eq!(responses[1]["result"]["format"], "usd");
        assert_eq!(responses[1]["result"]["triangles"], 1);
    }

    #[test]
    fn xyz_extension_and_explicit_format_both_import() {
        let dir = temp_dir("xyz");
        let path = dir.join("pts.xyz");
        std::fs::write(&path, "# cloud\n0 0 0\n1 0 0\n0 1 0\n").expect("write xyz fixture");
        let input = format!(
            "{{\"path\": \"{}\"}}\n{{\"path\": \"{}\", \"format\": \".XYZ\"}}\n",
            path.display(),
            path.display()
        );
        let (count, responses) = run_loop(&input);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(count, 2);
        assert_eq!(responses[0]["ok"], true, "ext: {}", responses[0]);
        assert_eq!(responses[0]["result"]["format"], "xyz");
        assert_eq!(responses[0]["result"]["meshes"], 1);
        assert_eq!(responses[0]["result"]["vertices"], 3);
        assert_eq!(responses[0]["result"]["triangles"], 0);
        assert_eq!(responses[1]["ok"], true, "explicit: {}", responses[1]);
        assert_eq!(responses[1]["result"]["format"], "xyz");
        assert_eq!(responses[1]["result"]["vertices"], 3);
    }

    #[test]
    fn wav_job_returns_audio_summary() {
        // Hand-built minimal WAV (s16 mono 22050 Hz, 11025 frames),
        // same construction as the dabi_cli export tests.
        let dir = temp_dir("wav");
        let path = dir.join("tiny.wav");
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&22050u32.to_le_bytes());
        fmt.extend_from_slice(&44100u32.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        let data = vec![0_u8; 22050];
        let mut chunks = Vec::new();
        for (id, body) in [(b"fmt " as &[u8], &fmt), (b"data" as &[u8], &data)] {
            chunks.extend_from_slice(id);
            chunks.extend_from_slice(
                &(u32::try_from(body.len()).expect("wav fits u32")).to_le_bytes(),
            );
            chunks.extend_from_slice(body);
            if body.len() % 2 == 1 {
                chunks.push(0);
            }
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(
            &(u32::try_from(4 + chunks.len()).expect("wav fits u32")).to_le_bytes(),
        );
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(&chunks);
        std::fs::write(&path, &wav).expect("write wav fixture");

        let job = format!("{{\"path\": \"{}\"}}\n", path.display());
        let (count, responses) = run_loop(&job);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(count, 1);
        let result = &responses[0]["result"];
        assert_eq!(responses[0]["ok"], true, "response: {}", responses[0]);
        assert_eq!(result["format"], "wav");
        assert_eq!(result["audios"], 1);
        assert_eq!(result["meshes"], 0);
        assert_eq!(result["audio_sample_rate"], 22050);
        assert_eq!(result["audio_channels"], 1);
        let duration = result["audio_duration_secs"]
            .as_f64()
            .expect("duration present");
        assert!((duration - 0.5).abs() < 1e-6, "duration: {duration}");
        assert_eq!(result["diagnostics"].as_array().expect("array").len(), 0);
    }

    #[test]
    fn include_scene_true_embeds_canonical_scene() {
        // Box.glb: 1 mesh, 2 nodes (same parity target as the
        // counts-only test above). The embedded scene is the full
        // canonical JSON the editor deserializes.
        let job = format!(
            "{{\"path\": \"{}\", \"include_scene\": true}}\n",
            fixture("glb/Box.glb")
        );
        let (count, responses) = run_loop(&job);
        assert_eq!(count, 1);
        let result = &responses[0]["result"];
        assert_eq!(responses[0]["ok"], true, "response: {}", responses[0]);
        assert_eq!(result["meshes"], 1);
        let scene = &result["scene"];
        assert!(
            scene.is_object(),
            "scene must be present when requested: {result}"
        );
        assert_eq!(
            scene["meshes"]
                .as_array()
                .expect("scene meshes array")
                .len(),
            1,
            "scene: {scene}"
        );
        assert_eq!(
            scene["nodes"].as_array().expect("scene nodes array").len(),
            2,
            "scene: {scene}"
        );
    }

    #[test]
    fn include_scene_absent_or_false_has_no_scene_key_in_raw_text() {
        // Regression proof: without the flag the wire shape is the
        // historic counts-only line — raw text must not mention a
        // scene payload at all.
        for job in [
            format!("{{\"path\": \"{}\"}}\n", fixture("glb/Box.glb")),
            format!(
                "{{\"path\": \"{}\", \"include_scene\": false}}\n",
                fixture("glb/Box.glb")
            ),
        ] {
            let mut out: Vec<u8> = Vec::new();
            let count = run_worker(Cursor::new(job.as_bytes()), &mut out)
                .expect("loop over in-memory streams must not io-fail");
            assert_eq!(count, 1);
            let text = String::from_utf8(out).expect("responses are utf8");
            assert!(
                !text.contains("\"scene\""),
                "counts-only response must carry no scene key: {text}"
            );
            let value: serde_json::Value =
                serde_json::from_str(text.trim()).expect("response is JSON");
            assert_eq!(value["ok"], true, "response: {value}");
        }
    }

    #[test]
    fn include_scene_wrong_type_is_per_job_error_and_loop_continues() {
        let input = format!(
            "{{\"path\": \"{}\", \"include_scene\": \"yes\"}}\n{{\"path\": \"{}\"}}\n",
            fixture("glb/Box.glb"),
            fixture("glb/Box.glb")
        );
        let (count, responses) = run_loop(&input);
        assert_eq!(count, 2);
        assert_eq!(responses[0]["ok"], false, "first: {}", responses[0]);
        assert!(
            responses[0]["error"]
                .as_str()
                .is_some_and(|m| m.contains("invalid job")),
            "first: {}",
            responses[0]
        );
        assert_eq!(responses[1]["ok"], true, "second: {}", responses[1]);
        assert_eq!(responses[1]["result"]["triangles"], 12);
    }

    #[test]
    fn serve_root_relative_and_absolute_paths_resolve_inside_root() {
        let root = temp_dir("root_ok");
        std::fs::copy(fixture("glb/Box.glb"), root.join("Box.glb")).expect("copy fixture");
        let canonical_root = std::fs::canonicalize(&root).expect("canonical root");
        let nested_dir = canonical_root.join("nested");
        std::fs::create_dir_all(&nested_dir).expect("create nested dir");
        std::fs::copy(fixture("glb/Box.glb"), nested_dir.join("scene.glb"))
            .expect("copy nested fixture");
        let absolute_inside = canonical_root.join("Box.glb");
        let absolute_inside_text = absolute_inside.display().to_string();
        // Relative job paths resolve against the serve root, not the test
        // process cwd; absolute paths inside the root are accepted.
        let input = format!(
            "{{\"path\": \"Box.glb\"}}\n{{\"path\": \"nested/scene.glb\"}}\n{{\"path\": \"{absolute_inside_text}\"}}\n"
        );
        let (count, responses) = run_loop_with(
            &input,
            WorkerOptions {
                root: Some(root.clone()),
            },
        );
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(count, 3);
        for (index, response) in responses.iter().enumerate() {
            assert_eq!(response["ok"], true, "response {index}: {response}");
            let result = &response["result"];
            assert_eq!(result["format"], "glb");
            assert_eq!(result["meshes"], 1);
            assert_eq!(result["triangles"], 12);
        }
        let expected_path = canonical_root.join("Box.glb").display().to_string();
        assert_eq!(
            responses[0]["result"]["path"].as_str(),
            Some(expected_path.as_str())
        );
        assert_eq!(
            responses[2]["result"]["path"].as_str(),
            Some(expected_path.as_str())
        );
        let expected_nested = canonical_root
            .join("nested/scene.glb")
            .display()
            .to_string();
        assert_eq!(
            responses[1]["result"]["path"].as_str(),
            Some(expected_nested.as_str())
        );
    }

    #[test]
    fn serve_root_rejects_traversal_and_absolute_outside_and_loop_continues() {
        let base = temp_dir("root_escape");
        let root = base.join("root");
        std::fs::create_dir_all(&root).expect("create root");
        std::fs::copy(fixture("glb/Box.glb"), root.join("Box.glb")).expect("copy inside");
        let outside = base.join("outside.glb");
        std::fs::copy(fixture("glb/Box.glb"), &outside).expect("copy outside");
        let canonical_outside = std::fs::canonicalize(&outside).expect("canonical outside");
        let input = format!(
            "{{\"path\": \"../outside.glb\"}}\n{{\"path\": \"{}\"}}\n{{\"path\": \"Box.glb\"}}\n",
            canonical_outside.display()
        );
        let (count, responses) = run_loop_with(
            &input,
            WorkerOptions {
                root: Some(root.clone()),
            },
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(count, 3);
        assert_eq!(responses[0]["ok"], false, "traversal: {}", responses[0]);
        let traversal_error = responses[0]["error"].as_str().expect("error string");
        assert!(
            traversal_error.contains("invalid serve path ../outside.glb"),
            "error: {traversal_error}"
        );
        assert!(
            traversal_error.contains("\"..\""),
            "error must name the traversal component: {traversal_error}"
        );
        assert_eq!(
            responses[1]["ok"], false,
            "absolute outside: {}",
            responses[1]
        );
        let outside_error = responses[1]["error"].as_str().expect("error string");
        assert!(
            outside_error.starts_with("path outside serve root: "),
            "error: {outside_error}"
        );
        assert!(
            outside_error.contains("outside.glb"),
            "error: {outside_error}"
        );
        assert_eq!(
            responses[2]["ok"], true,
            "good job after errors: {}",
            responses[2]
        );
        assert_eq!(responses[2]["result"]["triangles"], 12);
    }

    #[cfg(unix)]
    #[test]
    fn serve_root_rejects_symlink_escape_and_contained_symlink() {
        use std::os::unix::fs::symlink;
        let base = temp_dir("root_symlink");
        let root = base.join("root");
        std::fs::create_dir_all(&root).expect("create root");
        std::fs::copy(fixture("glb/Box.glb"), root.join("Box.glb")).expect("copy inside");
        let outside = base.join("outside.glb");
        std::fs::copy(fixture("glb/Box.glb"), &outside).expect("copy outside");
        symlink(&outside, root.join("escape.glb")).expect("create escaping symlink");
        symlink(root.join("Box.glb"), root.join("alias.glb")).expect("create contained symlink");
        let input =
            "{\"path\": \"escape.glb\"}\n{\"path\": \"alias.glb\"}\n{\"path\": \"Box.glb\"}\n";
        let (count, responses) = run_loop_with(
            input,
            WorkerOptions {
                root: Some(root.clone()),
            },
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(count, 3);
        for (index, response) in responses.iter().take(2).enumerate() {
            assert_eq!(response["ok"], false, "symlink {index}: {response}");
            let error = response["error"].as_str().expect("error string");
            assert!(error.contains("symlink"), "error: {error}");
            assert!(error.contains("invalid serve path"), "error: {error}");
        }
        assert_eq!(
            responses[2]["ok"], true,
            "good job continues: {}",
            responses[2]
        );
        assert_eq!(responses[2]["result"]["triangles"], 12);
    }

    #[cfg(unix)]
    #[test]
    fn serve_root_rejects_symlink_obj_mtl_sibling() {
        use std::os::unix::fs::symlink;
        let base = temp_dir("root_mtl");
        let root = base.join("root");
        std::fs::create_dir_all(&root).expect("create root");
        std::fs::copy(fixture("obj/triangle.obj"), root.join("tri.obj")).expect("copy obj");
        let outside_mtl = base.join("outside.mtl");
        std::fs::write(&outside_mtl, "newmtl steal\n").expect("write outside mtl");
        symlink(&outside_mtl, root.join("tri.mtl")).expect("create mtl symlink");
        let input = "{\"path\": \"tri.obj\"}\n{\"path\": \"tri.obj\", \"format\": \"obj\"}\n";
        let (count, responses) = run_loop_with(
            input,
            WorkerOptions {
                root: Some(root.clone()),
            },
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(count, 2);
        for (index, response) in responses.iter().enumerate() {
            assert_eq!(response["ok"], false, "obj mtl symlink {index}: {response}");
            let error = response["error"].as_str().expect("error string");
            assert!(error.contains("symlink"), "error: {error}");
        }
    }

    #[test]
    fn serve_root_missing_directory_is_io_error_before_jobs() {
        let base = temp_dir("root_missing");
        let missing = base.join("does-not-exist");
        let mut out: Vec<u8> = Vec::new();
        let job = format!("{{\"path\": \"{}\"}}\n", fixture("glb/Box.glb"));
        let error = run_worker_in(
            Cursor::new(job.as_bytes()),
            &mut out,
            WorkerOptions {
                root: Some(missing),
            },
        )
        .expect_err("missing root must fail the loop");
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        let message = error.to_string();
        assert!(message.contains("invalid serve root"), "message: {message}");
        assert!(out.is_empty(), "no job responses before root failure");
    }

    #[test]
    fn normalize_format_table() {
        assert_eq!(normalize_format("glb"), "glb");
        assert_eq!(normalize_format("GLB"), "glb");
        assert_eq!(normalize_format(".Glb"), "glb");
        assert_eq!(normalize_format(" wav "), "wav");
        assert_eq!(normalize_format(""), "");
    }
}
