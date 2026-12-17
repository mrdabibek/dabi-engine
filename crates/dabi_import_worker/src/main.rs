//! Dabi import converter worker (Tier-6 application binary, ADR-0007).
//!
//! Converts a Blender-readable 3D scene to glTF-Binary (`.glb`) by running a
//! user-installed Blender headless with the worker's own audited conversion
//! script. Blender is an opt-in external tool: Dabi never distributes or
//! requires it for basic GLB/FBX workflows (ADR-0007 (c)), and the eventual
//! trust boundary for Blender's output is the bounds-checked `import_glb`
//! in `dabi_import` — this worker additionally validates exit status and the
//! GLB header before publishing any file.
//!
//! # CLI contract
//!
//! ```text
//! dabi_import_worker <input> <output.glb> [--blender <path>] [--timeout <secs>]
//! ```
//!
//! - `<input>`: `.blend`, `.fbx`, `.usd`, `.usdc`, or `.usdz`
//!   (case-insensitive extension). Any other extension is a conversion
//!   failure: diagnostic on stderr, exit 1.
//! - `<output.glb>`: destination path; the suffix must be `.glb`
//!   (case-insensitive), otherwise a usage error (exit 2).
//!   Missing parent directories are created. On failure no (partial) file
//!   is left at the destination: Blender writes to a staged path inside a
//!   per-run temp dir and the result is copied over only after Blender
//!   exits 0 and the staged GLB header validates.
//! - `--blender <path>` / `--blender=<path>`: explicit Blender executable
//!   (highest-priority detection source). Also `-h` / `--help`: usage to
//!   stdout, exit 0. Paths beginning with `-` are not supported as
//!   positionals (use `--` to force positional interpretation).
//! - `--timeout <secs>` / `--timeout=<secs>`: wall-clock limit in seconds,
//!   `1..=600` (default 60); out-of-range or unparsable values are usage
//!   errors (exit 2). On expiry the Blender child is killed.
//!
//! Exit codes: `0` success; `2` usage error (usage text on stderr);
//! `1` conversion/tool failure (diagnostics on stderr; the last 50 lines of
//! Blender's captured output are echoed, each prefixed with `blender:`).
//! On success exactly one summary line goes to stdout:
//! `converted <input> -> <output> (<bytes> bytes, <secs>s)`.
//!
//! # `--serve` NDJSON mode (background import loop)
//!
//! `--serve` (optionally with `--root <dir>`) switches the binary from
//! the one-shot conversion CLI above to a long-lived stdin/stdout job loop
//! implemented in the library (`dabi_import_worker::serve::run_worker` /
//! `run_worker_in`): each non-blank stdin line is one JSON job
//! `{"path": "...", "format": "glb|gltf|fbx|obj|usda|usd|wav"}`
//! (`format` optional — extension dispatch mirrors `dabi_cli`'s
//! `run_inspect`, including the OBJ sibling-MTL heuristic), and each job
//! yields exactly one stdout line: `{"ok": true, "result": {...}}` with
//! an `InspectSummary`-shaped count summary, or
//! `{"ok": false, "error": "..."}`. A malformed job line is an error
//! line, never fatal; EOF on stdin exits 0. Jobs run sequentially in
//! v1 (an async pool behind the same protocol is a follow-up). This
//! mode consumes only `dabi_import` and never invokes Blender.
//!
//! With `--serve --root <dir>` (or `--root=<dir>`), the root directory
//! must exist and every job path is confined to it through `dabi_vfs`:
//! relative paths resolve against the root, absolute paths must lie
//! lexically under the canonical root, and traversal or any symlink
//! component under the root is a per-job error line (the loop continues).
//! Without `--root` job paths are used verbatim (historic behavior).
//! An invalid root is a startup failure (exit 1, diagnostic on stderr).
//!
//! # Blender detection (seed of the future `dabi doctor` logic)
//!
//! In order, skipping candidates that do not exist:
//!
//! 1. `--blender <path>`;
//! 2. `$DABI_BLENDER_BIN`;
//! 3. `blender` found on `$PATH`, confirmed runnable by a
//!    `blender --version` spawn test;
//! 4. `$HOME/.local/bin/blender`.
//!
//! If none resolve, the worker prints a remedy message (install Blender,
//! set `$DABI_BLENDER_BIN`, pass `--blender`, or use the standard per-user
//! install location) and exits 1. Selection itself is the pure, unit-tested
//! [`select_blender`] over an injected exists-checker.
//!
//! # Security contract (spec §6.6, ADR-0007 (a), probe §6.3)
//!
//! Blender is spawned as an argv array — never through a shell — as:
//!
//! ```text
//! blender --background [<input.blend> | --factory-startup]
//!         --disable-autoexec --offline-mode --python-exit-code 1
//!         --python <staged convert.py> -- <input> <staged output.glb>
//! ```
//!
//! - `--disable-autoexec` (`-Y`): drivers and registered text blocks in a
//!   `.blend` file are refused, never executed (probe-verified §6.2).
//!   `--enable-autoexec` / `-y` are never passed.
//! - `--offline-mode`: asks Blender to disallow internet access (flag-only
//!   efficacy is NOT VERIFIED on this host; see probe §6.2).
//! - `--python-exit-code 1`: Python failures in the worker script make
//!   Blender exit 1.
//! - `--python <path>`: runs only the worker's own audited script, embedded
//!   below as [`WORKER_SCRIPT`] and staged into the per-run temp dir.
//!   `--python-text` and `--python-expr` are never used, and no
//!   file-derived text is ever treated as code. No
//!   `--python-use-system-env` is passed, keeping Blender's bundled Python
//!   isolated from the system interpreter.
//! - Argument order matters in Blender (arguments execute in order): for
//!   `.blend` inputs the file is the positional argument right after
//!   `--background` so Blender loads it natively before the script runs;
//!   for other inputs `--factory-startup` gives an empty scene and the
//!   script imports the file itself. Inputs/outputs reach the script only
//!   as argv after `--`.
//! - Environment: `BLENDER_USER_CONFIG`, `BLENDER_USER_SCRIPTS`,
//!   `BLENDER_USER_DATAFILES`, and `BLENDER_USER_EXTENSIONS` are pointed at
//!   fresh per-run subdirectories, and `TMPDIR` at a per-run temp dir, so
//!   Blender sees factory-clean user state (probe §6.2 isolation probe).
//!   `PYTHONPATH` and `PYTHONHOME` are removed so the caller's environment
//!   cannot inject modules into Blender's Python; everything else is
//!   inherited. `BLENDER_SYSTEM_SCRIPTS` is deliberately NOT set: pointing
//!   it elsewhere would hide Blender's bundled add-ons (including the
//!   glTF exporter) and break conversion.
//! - Staging: everything happens under
//!   `$TMPDIR/dabi_import_worker/<pid>-<counter>/` (`convert.py`, staged
//!   `output.glb`, Blender stdout/stderr logs, isolated env dirs), removed
//!   best-effort on every exit path. The input file is referenced in place
//!   (read-only use; external relative resources resolve against its real
//!   location) — inputs are not copied into staging in v1.
//! - Timeout: the child is polled with `try_wait` every ~50 ms and killed
//!   after `--timeout` seconds. Only the direct child is killed (std-only
//!   worker; no process-group management in v1). Blender's stdout/stderr
//!   are redirected to staged log files to avoid pipe-buffer deadlock.
//! - Output validation (fail closed, before publishing): exit status 0,
//!   staged file exists, size ≥ 12 bytes, magic `glTF`, version 2, and
//!   declared length equal to the actual file size.
//!
//! # Conversion settings and known limitations (v1)
//!
//! Fixed glTF export settings mirror the probe scripts (research §3):
//! `export_format='GLB'`, `export_apply=True` (modifiers evaluated/baked —
//! a reported fidelity loss, probe §7), `export_yup=True`,
//! `export_materials='EXPORT'`, `export_image_format='AUTO'` (images
//! embedded in the GLB), `export_texcoords=True`, `export_normals=True`.
//! No `path_mode` is set (probe scripts set none; GLB embeds images
//! regardless). One deliberate deviation from the probe scripts:
//! `export_animations=True` (probe used `False` because animation fidelity
//! through the funnel was unprobed). Animation fidelity in v1 is therefore
//! UNVERIFIED — skins/morphs follow Blender exporter defaults — while
//! static-scene conversion is probe-verified.
//!
//! Not in v1: native USD reading (USD goes through Blender's importer;
//! layers/references/variants are not carried — probe §7), fidelity-loss
//! enumeration/reporting in the worker (ADR-0007 (a) describes it; it
//! belongs with the importer-side conversion report), memory/CPU limits
//! beyond the wall-clock timeout, OS-level network sandboxing, and
//! process-group kill. No provenance/cache-key handling: GLB bytes are
//! handed to the caller's `import_glb` path (spec §6.3 direction).

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Default wall-clock limit for one Blender conversion, in seconds.
const DEFAULT_TIMEOUT_SECS: u64 = 60;
/// Smallest accepted `--timeout` value, in seconds.
const MIN_TIMEOUT_SECS: u64 = 1;
/// Largest accepted `--timeout` value, in seconds.
const MAX_TIMEOUT_SECS: u64 = 600;
/// How often the Blender child is polled while waiting for it to finish.
const POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Lines of captured Blender output echoed (prefixed) on failure.
const BLENDER_TAIL_LINES: usize = 50;

/// Usage text printed for `--help` (stdout, exit 0) and usage errors
/// (stderr, exit 2).
const USAGE: &str = "\
Usage: dabi_import_worker <input> <output.glb> [--blender <path>] [--timeout <secs>]
       dabi_import_worker --serve [--root <dir>]

Convert a Blender-readable 3D scene (.blend, .fbx, .usd, .usdc, .usdz) to
glTF-Binary (.glb) by running a user-installed Blender headless with an
audited embedded conversion script (ADR-0007). Blender is opt-in: basic
GLB/FBX workflows never require it.

Arguments:
  <input>            Input scene: .blend, .fbx, .usd, .usdc, .usdz (case-insensitive)
  <output.glb>       Output glTF-Binary path; suffix must be .glb (case-insensitive)

Options:
  --serve            NDJSON job mode (sole argument, optionally with
                     --root): read path/format job lines from stdin, write
                     one ok/result-or-error JSON line per job to stdout,
                     exit 0 at EOF. Sequential v1; never invokes Blender
                     (background import-inspect loop)
  --root <dir>       With --serve only: confine every job path to this
                     existing directory through dabi_vfs (relative paths
                     resolve against root; absolute paths must lie inside
                     root; traversal and symlink components are rejected
                     as per-job errors)
  --blender <path>   Blender executable (highest-priority detection source)
  --timeout <secs>   Wall-clock timeout in seconds, 1..=600 (default 60);
                     Blender is killed when it expires
  -h, --help         Show this help and exit 0

Exit codes: 0 success; 2 usage error; 1 conversion/tool failure
(diagnostics on stderr). On success one summary line is printed:
converted <input> -> <output> (<bytes> bytes, <secs>s).

Blender detection order (skipping candidates that do not exist):
--blender > $DABI_BLENDER_BIN > blender on PATH (spawn-tested with
--version) > ~/.local/bin/blender.

Security: Blender runs as an argv array (no shell) with --background,
--disable-autoexec, --offline-mode, --python-exit-code 1 and
--python <staged audited script>; never --python-text or
--enable-autoexec/-y. BLENDER_USER_CONFIG/BLENDER_USER_SCRIPTS/
BLENDER_USER_DATAFILES/BLENDER_USER_EXTENSIONS and TMPDIR point at a
per-run temp dir; PYTHONPATH/PYTHONHOME are removed. Output is staged
in the temp dir and copied to the destination only after Blender exits
0 and the GLB header validates, so failures leave no partial output.";

/// The audited conversion script staged into the per-run temp dir at
/// runtime. This is the ONLY Python Blender ever runs for a conversion;
/// input/output paths arrive as argv after `--`.
///
/// Adapted from the Phase-2 probe scripts
/// `/tmp/opencode/converter-probe/scripts/fbx_to_glb.py` and
/// `export_current_glb.py` (docs/research/blend-usd-converter-probe.md
/// §§3--5): same import dispatch and fixed glTF export settings, plus
/// fail-closed `WORKER_ERROR` handling, and `export_animations=True`
/// instead of the probe's `False` (see crate-level limitations).
const WORKER_SCRIPT: &str = r#"# dabi_import_worker conversion script (audited; embedded in the binary).
# Adapted from the Phase-2 Blender converter probe scripts
# (docs/research/blend-usd-converter-probe.md sections 3-5, 2026-12-11):
# fbx_to_glb.py (FBX/USD import + GLB export) and export_current_glb.py
# (.blend already loaded by the Blender CLI positional argument).
# Contract: Blender runs ONLY this script (via --python <staged copy>);
# input/output paths arrive as argv after `--`. Untrusted input files are
# never executed: Blender is launched with --disable-autoexec, so drivers
# and registered text blocks inside a .blend file are refused, not run.
import os
import sys

import bpy


def fail(message):
    print(f"WORKER_ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 2:
        fail(f"expected <input> <output> after --, got {argv!r}")
    inp, outp = argv
    lower = inp.lower()
    try:
        if lower.endswith(".blend"):
            # Already loaded by Blender as the positional CLI argument;
            # the current scene IS the input. Never reset factory settings.
            pass
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            if lower.endswith(".fbx"):
                bpy.ops.import_scene.fbx(filepath=inp)
            elif lower.endswith((".usd", ".usdc", ".usdz")):
                bpy.ops.wm.usd_import(filepath=inp)
            else:
                fail(f"unsupported input extension: {inp}")
    except SystemExit:
        raise
    except Exception as exc:  # worker must fail closed, never export garbage
        fail(f"import failed for {inp}: {exc!r}")
    print(
        "IMPORTED "
        f"objects={[(o.name, o.type) for o in bpy.data.objects]} "
        f"meshes={len(bpy.data.meshes)} materials={len(bpy.data.materials)} "
        f"images={len(bpy.data.images)}"
    )
    try:
        # Fixed export settings (ADR-0007 / probe section 3), with one
        # deliberate change from the probe scripts: export_animations=True
        # (probes used False; animation fidelity is UNVERIFIED in v1).
        # export_apply=True bakes modifiers (known fidelity loss, probe s7).
        # No path_mode: probe scripts set none; GLB embeds images regardless.
        bpy.ops.export_scene.gltf(
            filepath=outp,
            export_format="GLB",
            export_apply=True,
            export_yup=True,
            export_materials="EXPORT",
            export_image_format="AUTO",
            export_texcoords=True,
            export_normals=True,
            export_animations=True,
        )
    except Exception as exc:
        fail(f"gltf export failed: {exc!r}")
    if not os.path.exists(outp):
        fail(f"exporter reported success but output missing: {outp}")
    print(f"WORKER_OK output={outp} size={os.path.getsize(outp)}")


if __name__ == "__main__":
    main()
"#;

/// Which Blender import route an accepted input uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputKind {
    /// Opened natively by Blender as the positional CLI argument.
    Blend,
    /// Imported by the worker script via `import_scene.fbx`.
    Fbx,
    /// Imported by the worker script via `wm.usd_import`.
    Usd,
}

/// Classifies an input path by case-insensitive extension. Returns `None`
/// for anything outside the accepted set (`.blend`, `.fbx`, `.usd`,
/// `.usdc`, `.usdz`); the caller turns that into an exit-1 diagnostic.
fn classify_input(path: &Path) -> Option<InputKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "blend" => Some(InputKind::Blend),
        "fbx" => Some(InputKind::Fbx),
        "usd" | "usdc" | "usdz" => Some(InputKind::Usd),
        _ => None,
    }
}

/// Whether `path` carries a `.glb` suffix (case-insensitive), as required
/// for the output argument.
fn is_glb_output(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
}

/// Parsed conversion arguments (the `Convert` outcome of [`parse_args`]).
#[derive(Debug, PartialEq)]
struct ConvertArgs {
    input: PathBuf,
    output: PathBuf,
    blender: Option<String>,
    timeout_secs: u64,
}

/// Outcome of parsing the command line.
#[derive(Debug, PartialEq)]
enum ParseOutcome {
    /// `-h`/`--help` was present: print usage to stdout, exit 0.
    Help,
    /// Valid conversion arguments.
    Convert(Box<ConvertArgs>),
    /// `--serve` was the sole argument: run the NDJSON job loop.
    Serve,
    /// `--serve --root <dir>`: run the NDJSON job loop confined to the
    /// given serve root.
    ServeWithRoot(PathBuf),
}

/// A usage error (printed with the usage text to stderr, exit 2). The
/// variants are part of the unit-tested CLI contract.
#[derive(Debug, PartialEq)]
enum UsageError {
    /// Fewer than the two required positional arguments were given.
    MissingArgs,
    /// More than two positional arguments were given.
    UnexpectedPositional(String),
    /// An unrecognised `-`-prefixed token was given.
    UnknownFlag(String),
    /// `--blender`/`--timeout` was given without a value.
    MissingFlagValue(&'static str),
    /// `--timeout` value did not parse as an unsigned integer.
    InvalidTimeout(String),
    /// `--timeout` parsed but fell outside `1..=600`.
    TimeoutOutOfRange(u64),
    /// The output path does not end in `.glb`.
    NonGlbOutput(PathBuf),
    /// `--serve` was combined with conversion arguments; it must be the
    /// sole argument. The payload names the conflicting kind.
    ServeWithOtherArgs(&'static str),
    /// `--root` was given without `--serve`.
    RootRequiresServe,
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingArgs => {
                write!(f, "missing required arguments: <input> and <output.glb>")
            }
            Self::UnexpectedPositional(arg) => write!(f, "unexpected argument: {arg}"),
            Self::UnknownFlag(arg) => write!(f, "unknown flag: {arg}"),
            Self::MissingFlagValue(flag) => write!(f, "flag {flag} requires a value"),
            Self::InvalidTimeout(value) => {
                write!(f, "invalid --timeout value: {value} (expected seconds)")
            }
            Self::TimeoutOutOfRange(value) => write!(
                f,
                "--timeout {value} out of range (expected {MIN_TIMEOUT_SECS}..={MAX_TIMEOUT_SECS})"
            ),
            Self::NonGlbOutput(path) => write!(
                f,
                "output path must end in .glb (case-insensitive): {}",
                path.display()
            ),
            Self::ServeWithOtherArgs(kind) => {
                write!(f, "flag --serve cannot be combined with {kind}")
            }
            Self::RootRequiresServe => write!(f, "flag --root requires --serve"),
        }
    }
}

impl std::error::Error for UsageError {}

/// Parses command-line arguments (excluding the program name).
///
/// Flags may be intermixed with the two positionals and `--` forces the
/// remaining tokens to be positional. Duplicate flags: the last one wins.
fn parse_args<I>(args: I) -> Result<ParseOutcome, UsageError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut positionals: Vec<PathBuf> = Vec::new();
    let mut blender: Option<String> = None;
    let mut timeout_secs = DEFAULT_TIMEOUT_SECS;
    let mut timeout_set = false;
    let mut serve = false;
    let mut root: Option<PathBuf> = None;
    let mut only_positional = false;
    let mut iter = args.into_iter().peekable();
    while let Some(arg) = iter.next() {
        let text = arg.to_string_lossy().into_owned();
        if !only_positional && text == "--" {
            only_positional = true;
            continue;
        }
        if only_positional {
            positionals.push(PathBuf::from(arg));
            continue;
        }
        match text.as_str() {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--serve" => serve = true,
            "--blender" | "--timeout" | "--root" => {
                let flag: &'static str = if text == "--blender" {
                    "--blender"
                } else if text == "--timeout" {
                    "--timeout"
                } else {
                    "--root"
                };
                let value = iter.next().ok_or(UsageError::MissingFlagValue(flag))?;
                if flag == "--blender" {
                    blender = Some(value.to_string_lossy().into_owned());
                } else if flag == "--timeout" {
                    timeout_secs = parse_timeout(&value.to_string_lossy())?;
                    timeout_set = true;
                } else {
                    root = Some(PathBuf::from(value));
                }
            }
            _ if text.starts_with("--blender=") => {
                blender = Some(text["--blender=".len()..].to_owned());
            }
            _ if text.starts_with("--timeout=") => {
                timeout_secs = parse_timeout(&text["--timeout=".len()..])?;
                timeout_set = true;
            }
            _ if text.starts_with("--root=") => {
                root = Some(PathBuf::from(&text["--root=".len()..]));
            }
            _ if text.starts_with('-') && text.len() > 1 => {
                return Err(UsageError::UnknownFlag(text));
            }
            _ => positionals.push(PathBuf::from(arg)),
        }
    }
    if serve {
        // NDJSON mode is a different program shape (stdin/stdout loop);
        // it must be the sole argument so the conversion CLI contract
        // above stays unambiguous.
        if !positionals.is_empty() {
            return Err(UsageError::ServeWithOtherArgs("positional arguments"));
        }
        if blender.is_some() {
            return Err(UsageError::ServeWithOtherArgs("--blender"));
        }
        if timeout_set {
            return Err(UsageError::ServeWithOtherArgs("--timeout"));
        }
        return Ok(match root {
            Some(dir) => ParseOutcome::ServeWithRoot(dir),
            None => ParseOutcome::Serve,
        });
    }
    if root.is_some() {
        return Err(UsageError::RootRequiresServe);
    }
    if positionals.len() < 2 {
        return Err(UsageError::MissingArgs);
    }
    if positionals.len() > 2 {
        return Err(UsageError::UnexpectedPositional(
            positionals[2].display().to_string(),
        ));
    }
    let mut positionals = positionals.into_iter();
    let input = positionals.next().expect("two positionals checked above");
    let output = positionals.next().expect("two positionals checked above");
    if !is_glb_output(&output) {
        return Err(UsageError::NonGlbOutput(output));
    }
    Ok(ParseOutcome::Convert(Box::new(ConvertArgs {
        input,
        output,
        blender,
        timeout_secs,
    })))
}

/// Parses and range-checks a `--timeout` value.
fn parse_timeout(value: &str) -> Result<u64, UsageError> {
    let secs: u64 = value
        .trim()
        .parse()
        .map_err(|_| UsageError::InvalidTimeout(value.to_owned()))?;
    if !(MIN_TIMEOUT_SECS..=MAX_TIMEOUT_SECS).contains(&secs) {
        return Err(UsageError::TimeoutOutOfRange(secs));
    }
    Ok(secs)
}

/// Picks the first existing candidate, in detection order: explicit flag,
/// environment variable, PATH hit, per-user install location. Pure and
/// unit-testable via the injected `exists` checker; the production caller
/// passes [`Path::exists`].
fn select_blender(
    explicit: Option<&Path>,
    env_bin: Option<&Path>,
    path_bin: Option<&Path>,
    home_bin: Option<&Path>,
    exists: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    [explicit, env_bin, path_bin, home_bin]
        .into_iter()
        .flatten()
        .find(|candidate| exists(candidate))
        .map(Path::to_path_buf)
}

/// Finds an executable named `blender` in a PATH-style directory list,
/// using the injected `exists` checker. Pure; see [`find_on_path_env`]
/// for the production wrapper.
fn find_on_path(path_var: Option<&OsStr>, exists: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    let paths = path_var?;
    std::env::split_paths(paths)
        .map(|dir| dir.join("blender"))
        .find(|candidate| exists(candidate))
}

/// Finds `blender` on the real `$PATH`.
fn find_on_path_env() -> Option<PathBuf> {
    find_on_path(std::env::var_os("PATH").as_deref(), Path::exists)
}

/// Resolves the Blender executable in detection order (see crate docs).
/// PATH candidates are spawn-tested with `--version` (a hit that cannot run
/// does not count), and that test is only paid when no higher-priority
/// existing candidate won.
fn find_blender(explicit: Option<&str>) -> Option<PathBuf> {
    let env_bin = non_empty_var("DABI_BLENDER_BIN");
    let home_bin = non_empty_var("HOME").map(|home| home.join(".local/bin/blender"));
    if let Some(found) = select_blender(
        explicit.map(Path::new),
        env_bin.as_deref(),
        None,
        None,
        Path::exists,
    ) {
        return Some(found);
    }
    if let Some(on_path) = find_on_path_env().filter(|candidate| blender_runs(candidate)) {
        return Some(on_path);
    }
    select_blender(None, None, None, home_bin.as_deref(), Path::exists)
}

/// Reads an environment variable as a non-empty path, if set.
fn non_empty_var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Spawn-tests a Blender candidate with `--version`.
fn blender_runs(candidate: &Path) -> bool {
    Command::new(candidate)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Builds the Blender argument vector for one conversion (see the crate
/// docs for the full security rationale). Pure; unit-tested for the
/// forbidden-flag invariants.
fn blender_argv(
    kind: InputKind,
    input: &Path,
    script: &Path,
    staged_output: &Path,
) -> Vec<OsString> {
    let mut argv: Vec<OsString> = vec![OsString::from("--background")];
    match kind {
        // Blender loads the positional .blend natively, before --python runs.
        InputKind::Blend => argv.push(input.as_os_str().to_os_string()),
        // Other formats start from an empty factory scene; the script imports.
        InputKind::Fbx | InputKind::Usd => argv.push(OsString::from("--factory-startup")),
    }
    for flag in [
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "1",
    ] {
        argv.push(OsString::from(flag));
    }
    argv.push(OsString::from("--python"));
    argv.push(script.as_os_str().to_os_string());
    argv.push(OsString::from("--"));
    argv.push(input.as_os_str().to_os_string());
    argv.push(staged_output.as_os_str().to_os_string());
    argv
}

/// Validates a staged GLB file header and returns its byte length: at
/// least 12 bytes, magic `glTF`, version 2, declared length equal to the
/// actual size. (Full structural validation remains `import_glb`'s job.)
fn validate_glb(path: &Path) -> Result<u64, String> {
    let len = fs::metadata(path)
        .map_err(|err| format!("cannot stat staged output {}: {err}", path.display()))?
        .len();
    if len < 12 {
        return Err(format!(
            "staged output {} is only {len} bytes (not a GLB)",
            path.display()
        ));
    }
    let mut header = [0_u8; 12];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .map_err(|err| format!("cannot read staged output {}: {err}", path.display()))?;
    if &header[0..4] != b"glTF" {
        return Err(format!(
            "staged output {} has bad GLB magic (expected 'glTF')",
            path.display()
        ));
    }
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if version != 2 {
        return Err(format!(
            "staged output {} declares glTF version {version} (expected 2)",
            path.display()
        ));
    }
    let declared = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    let declared = u64::from(declared);
    if declared != len {
        return Err(format!(
            "staged output {} declares {declared} bytes but is {len} bytes",
            path.display()
        ));
    }
    Ok(len)
}

/// A per-run staging directory, removed best-effort on drop so every exit
/// path (success, failure, timeout) cleans up.
struct StagedDir {
    path: PathBuf,
}

impl StagedDir {
    /// Creates `$TMPDIR/dabi_import_worker/<pid>-<counter>/`, retrying with
    /// the next counter value if a stale directory from a crashed run with
    /// a recycled pid is in the way.
    fn create() -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir().join("dabi_import_worker");
        fs::create_dir_all(&base)
            .map_err(|err| format!("cannot create staging base {}: {err}", base.display()))?;
        for _ in 0..100 {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("{}-{n}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(format!(
                        "cannot create staging dir {}: {err}",
                        path.display()
                    ));
                }
            }
        }
        Err(format!(
            "cannot allocate a unique staging dir under {}",
            base.display()
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for StagedDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Reads the last `max_lines` lines of captured Blender stdout+stderr
/// (stdout first) for failure diagnostics.
fn blender_tail(stdout_log: &Path, stderr_log: &Path, max_lines: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for log in [stdout_log, stderr_log] {
        if let Ok(bytes) = fs::read(log) {
            lines.extend(
                String::from_utf8_lossy(&bytes)
                    .lines()
                    .map(ToOwned::to_owned),
            );
        }
    }
    let start = lines.len().saturating_sub(max_lines);
    lines.split_off(start)
}

/// A conversion failure with a one-line diagnostic plus the tail of
/// Blender's captured output (empty when Blender never ran).
struct Failure {
    message: String,
    tail: Vec<String>,
}

impl Failure {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            tail: Vec::new(),
        }
    }

    fn with_tail(message: impl Into<String>, tail: Vec<String>) -> Self {
        Self {
            message: message.into(),
            tail,
        }
    }
}

/// Successful conversion facts for the summary line.
struct Success {
    bytes: u64,
    elapsed: Duration,
}

/// Runs one conversion: stages inputs, spawns Blender, enforces the
/// timeout, validates the staged GLB, and copies it to the destination.
/// The staging dir (and everything in it) is removed when this returns.
/// Paths created inside the staging dir for one conversion run.
struct StagePaths {
    script: PathBuf,
    staged_output: PathBuf,
    stdout_log: PathBuf,
    stderr_log: PathBuf,
}

/// Creates the isolated Blender user-state subdirs and stages the audited
/// worker script (`convert.py`) inside the staging dir.
fn stage_inputs(root: &Path) -> Result<StagePaths, Failure> {
    let sub_path = |name: &str| root.join(name);
    for name in ["config", "scripts", "datafiles", "extensions", "tmp"] {
        fs::create_dir_all(sub_path(name))
            .map_err(|err| Failure::new(format!("cannot create staging subdir {name}: {err}")))?;
    }
    let script = sub_path("convert.py");
    fs::write(&script, WORKER_SCRIPT).map_err(|err| {
        Failure::new(format!(
            "cannot write worker script {}: {err}",
            script.display()
        ))
    })?;
    Ok(StagePaths {
        script,
        staged_output: sub_path("output.glb"),
        stdout_log: sub_path("blender.stdout.log"),
        stderr_log: sub_path("blender.stderr.log"),
    })
}

/// Spawns Blender with the isolated environment, redirects its output to
/// staged log files, and polls until it exits or the timeout kills it.
fn run_blender(
    blender: &Path,
    kind: InputKind,
    input: &Path,
    paths: &StagePaths,
    root: &Path,
    started: Instant,
    timeout_secs: u64,
) -> Result<std::process::ExitStatus, Failure> {
    let stdout_file = File::create(&paths.stdout_log).map_err(|err| {
        Failure::new(format!(
            "cannot create {}: {err}",
            paths.stdout_log.display()
        ))
    })?;
    let stderr_file = File::create(&paths.stderr_log).map_err(|err| {
        Failure::new(format!(
            "cannot create {}: {err}",
            paths.stderr_log.display()
        ))
    })?;
    let spawn_args = blender_argv(kind, input, &paths.script, &paths.staged_output);
    let sub_path = |name: &str| root.join(name);
    let mut child = Command::new(blender)
        .args(&spawn_args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .env("BLENDER_USER_CONFIG", sub_path("config"))
        .env("BLENDER_USER_SCRIPTS", sub_path("scripts"))
        .env("BLENDER_USER_DATAFILES", sub_path("datafiles"))
        .env("BLENDER_USER_EXTENSIONS", sub_path("extensions"))
        .env("TMPDIR", sub_path("tmp"))
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .spawn()
        .map_err(|err| {
            Failure::new(format!(
                "failed to launch Blender at {}: {err}",
                blender.display()
            ))
        })?;

    // Poll for completion; kill the child when the timeout expires.
    let timeout = Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(Failure::with_tail(
                        format!("blender timed out after {timeout_secs}s and was killed"),
                        blender_tail(&paths.stdout_log, &paths.stderr_log, BLENDER_TAIL_LINES),
                    ));
                }
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(Failure::with_tail(
                    format!("failed waiting for Blender: {err}"),
                    blender_tail(&paths.stdout_log, &paths.stderr_log, BLENDER_TAIL_LINES),
                ));
            }
        }
    }
}

fn convert(args: &ConvertArgs, blender: &Path, kind: InputKind) -> Result<Success, Failure> {
    let started = Instant::now();
    let staged = StagedDir::create().map_err(Failure::new)?;
    let paths = stage_inputs(staged.path())?;
    let status = run_blender(
        blender,
        kind,
        &args.input,
        &paths,
        staged.path(),
        started,
        args.timeout_secs,
    )?;
    if !status.success() {
        return Err(Failure::with_tail(
            format!("blender failed ({status})"),
            blender_tail(&paths.stdout_log, &paths.stderr_log, BLENDER_TAIL_LINES),
        ));
    }
    if !paths.staged_output.exists() {
        return Err(Failure::with_tail(
            format!(
                "blender exited 0 but produced no output at {}",
                paths.staged_output.display()
            ),
            blender_tail(&paths.stdout_log, &paths.stderr_log, BLENDER_TAIL_LINES),
        ));
    }
    let bytes = validate_glb(&paths.staged_output).map_err(|message| {
        Failure::with_tail(
            message,
            blender_tail(&paths.stdout_log, &paths.stderr_log, BLENDER_TAIL_LINES),
        )
    })?;

    // Publish: only now does the destination get touched.
    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Failure::new(format!(
                "cannot create output directory {}: {err}",
                parent.display()
            ))
        })?;
    }
    fs::copy(&paths.staged_output, &args.output).map_err(|err| {
        Failure::new(format!(
            "cannot write output {}: {err}",
            args.output.display()
        ))
    })?;
    Ok(Success {
        bytes,
        elapsed: started.elapsed(),
    })
}

/// Runs the NDJSON `--serve` loop with an optional confinement root and
/// maps its outcome to the process exit code.
fn run_serve_loop(root: Option<PathBuf>) -> ExitCode {
    // NDJSON background loop (see crate docs): stdin jobs, stdout
    // responses, exit 0 at EOF. Per-job failures are response lines, not
    // process failures; an invalid root is a startup failure.
    let stdin = std::io::stdin().lock();
    let stdout = std::io::stdout().lock();
    let options = dabi_import_worker::serve::WorkerOptions { root };
    match dabi_import_worker::serve::run_worker_in(stdin, stdout, options) {
        Ok(_jobs) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("dabi_import_worker: serve loop failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let parsed = match parse_args(args) {
        Ok(ParseOutcome::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(ParseOutcome::Convert(args)) => args,
        Ok(ParseOutcome::Serve) => return run_serve_loop(None),
        Ok(ParseOutcome::ServeWithRoot(root)) => return run_serve_loop(Some(root)),
        Err(err) => {
            eprintln!("dabi_import_worker: {err}");
            eprintln!();
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    let Some(kind) = classify_input(&parsed.input) else {
        eprintln!(
            "dabi_import_worker: unsupported input extension: {} \
             (supported: .blend, .fbx, .usd, .usdc, .usdz)",
            parsed.input.display()
        );
        return ExitCode::FAILURE;
    };
    if !parsed.input.is_file() {
        eprintln!(
            "dabi_import_worker: input file not found: {}",
            parsed.input.display()
        );
        return ExitCode::FAILURE;
    }
    let Some(blender) = find_blender(parsed.blender.as_deref()) else {
        eprintln!(
            "dabi_import_worker: no Blender found. Install Blender, put \
             `blender` on PATH, set DABI_BLENDER_BIN, pass --blender <path>, \
             or place it at ~/.local/bin/blender (see --help)."
        );
        return ExitCode::FAILURE;
    };

    match convert(&parsed, &blender, kind) {
        Ok(success) => {
            println!(
                "converted {} -> {} ({} bytes, {:.2}s)",
                parsed.input.display(),
                parsed.output.display(),
                success.bytes,
                success.elapsed.as_secs_f64()
            );
            ExitCode::SUCCESS
        }
        Err(failure) => {
            eprintln!("dabi_import_worker: {}", failure.message);
            for line in &failure.tail {
                eprintln!("blender: {line}");
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os_args(parts: &[&str]) -> Vec<OsString> {
        parts.iter().map(OsString::from).collect()
    }

    fn parse_ok(parts: &[&str]) -> ConvertArgs {
        match parse_args(os_args(parts)) {
            Ok(ParseOutcome::Convert(args)) => *args,
            other => panic!("expected Convert, got {other:?}"),
        }
    }

    // -- Blender detection (pure precedence over injected candidates) --

    #[test]
    fn select_blender_flag_wins_over_all() {
        let found = select_blender(
            Some(Path::new("/flag/blender")),
            Some(Path::new("/env/blender")),
            Some(Path::new("/path/blender")),
            Some(Path::new("/home/blender")),
            |_| true,
        );
        assert_eq!(found, Some(PathBuf::from("/flag/blender")));
    }

    #[test]
    fn select_blender_falls_through_in_order() {
        let path = PathBuf::from("/path/blender");
        let found = select_blender(
            None,
            Some(Path::new("/env/blender")),
            Some(path.as_path()),
            Some(Path::new("/home/blender")),
            |candidate| candidate != Path::new("/env/blender"),
        );
        assert_eq!(found, Some(path));

        let found = select_blender(
            Some(Path::new("/missing/blender")),
            None,
            None,
            Some(Path::new("/home/blender")),
            |candidate| candidate == Path::new("/home/blender"),
        );
        assert_eq!(found, Some(PathBuf::from("/home/blender")));
    }

    #[test]
    fn select_blender_none_when_nothing_exists() {
        let found = select_blender(
            Some(Path::new("/flag/blender")),
            Some(Path::new("/env/blender")),
            Some(Path::new("/path/blender")),
            Some(Path::new("/home/blender")),
            |_| false,
        );
        assert_eq!(found, None);
    }

    #[test]
    fn find_on_path_scans_dirs_in_order() {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let joined = format!("/a{sep}/b{sep}/c");
        let found = find_on_path(Some(OsStr::new(&joined)), |candidate| {
            candidate == Path::new("/b/blender")
        });
        assert_eq!(found, Some(PathBuf::from("/b/blender")));
        assert_eq!(find_on_path(None, |_| true), None);
    }

    // -- Input/output extension dispatch --

    #[test]
    fn classify_input_table() {
        let cases = [
            ("scene.blend", Some(InputKind::Blend)),
            ("scene.BLEND", Some(InputKind::Blend)),
            ("a/b/cube.fbx", Some(InputKind::Fbx)),
            ("cube.FBX", Some(InputKind::Fbx)),
            ("stage.usd", Some(InputKind::Usd)),
            ("stage.USDC", Some(InputKind::Usd)),
            ("stage.UsDz", Some(InputKind::Usd)),
            ("stage.usda", None),
            ("model.glb", None),
            ("model.gltf", None),
            ("mesh.obj", None),
            ("noext", None),
            ("scene.blend.bak", None),
            // A bare dotfile has no extension under Path::extension semantics.
            (".blend", None),
        ];
        for (path, expected) in cases {
            assert_eq!(classify_input(Path::new(path)), expected, "path: {path}");
        }
    }

    #[test]
    fn glb_output_suffix_table() {
        assert!(is_glb_output(Path::new("out.glb")));
        assert!(is_glb_output(Path::new("dir/Out.GLB")));
        assert!(!is_glb_output(Path::new("out.gltf")));
        assert!(!is_glb_output(Path::new("out.glb2")));
        assert!(!is_glb_output(Path::new("out")));
    }

    // -- Argument parsing --

    #[test]
    fn parse_minimal_positionals() {
        let args = parse_ok(&["in.fbx", "out.glb"]);
        assert_eq!(args.input, PathBuf::from("in.fbx"));
        assert_eq!(args.output, PathBuf::from("out.glb"));
        assert_eq!(args.blender, None);
        assert_eq!(args.timeout_secs, DEFAULT_TIMEOUT_SECS);
    }

    #[test]
    fn parse_flags_space_and_equals_forms() {
        let spaced = parse_ok(&[
            "in.blend",
            "out.glb",
            "--blender",
            "/opt/b",
            "--timeout",
            "30",
        ]);
        assert_eq!(spaced.blender.as_deref(), Some("/opt/b"));
        assert_eq!(spaced.timeout_secs, 30);

        let equals = parse_ok(&["--timeout=5", "in.usd", "--blender=/x/b", "out.GLB"]);
        assert_eq!(equals.blender.as_deref(), Some("/x/b"));
        assert_eq!(equals.timeout_secs, 5);
        assert_eq!(equals.input, PathBuf::from("in.usd"));
        assert_eq!(equals.output, PathBuf::from("out.GLB"));
    }

    #[test]
    fn parse_help_outcome() {
        for parts in [&["--help"][..], &["-h"][..], &["in.fbx", "--help"][..]] {
            assert_eq!(
                parse_args(os_args(parts)),
                Ok(ParseOutcome::Help),
                "args: {parts:?}"
            );
        }
    }

    #[test]
    fn parse_missing_args_is_usage_error() {
        for parts in [&[][..], &["only-input.fbx"][..]] {
            assert_eq!(
                parse_args(os_args(parts)),
                Err(UsageError::MissingArgs),
                "args: {parts:?}"
            );
        }
    }

    #[test]
    fn parse_extra_positional_is_usage_error() {
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.glb", "extra"])),
            Err(UsageError::UnexpectedPositional("extra".to_owned()))
        );
    }

    #[test]
    fn parse_unknown_flag_is_usage_error() {
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.glb", "--bogus"])),
            Err(UsageError::UnknownFlag("--bogus".to_owned()))
        );
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.glb", "-z"])),
            Err(UsageError::UnknownFlag("-z".to_owned()))
        );
    }

    #[test]
    fn parse_missing_flag_value_is_usage_error() {
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.glb", "--blender"])),
            Err(UsageError::MissingFlagValue("--blender"))
        );
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.glb", "--timeout"])),
            Err(UsageError::MissingFlagValue("--timeout"))
        );
    }

    #[test]
    fn parse_timeout_bounds() {
        assert_eq!(
            parse_ok(&["i.fbx", "o.glb", "--timeout", "1"]).timeout_secs,
            1
        );
        assert_eq!(
            parse_ok(&["i.fbx", "o.glb", "--timeout", "600"]).timeout_secs,
            600
        );
        assert_eq!(
            parse_args(os_args(&["i.fbx", "o.glb", "--timeout", "0"])),
            Err(UsageError::TimeoutOutOfRange(0))
        );
        assert_eq!(
            parse_args(os_args(&["i.fbx", "o.glb", "--timeout", "601"])),
            Err(UsageError::TimeoutOutOfRange(601))
        );
        assert_eq!(
            parse_args(os_args(&["i.fbx", "o.glb", "--timeout", "soon"])),
            Err(UsageError::InvalidTimeout("soon".to_owned()))
        );
        assert_eq!(
            parse_args(os_args(&["i.fbx", "o.glb", "--timeout=-3"])),
            Err(UsageError::InvalidTimeout("-3".to_owned()))
        );
    }

    #[test]
    fn parse_non_glb_output_is_usage_error() {
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.gltf"])),
            Err(UsageError::NonGlbOutput(PathBuf::from("out.gltf")))
        );
    }

    #[test]
    fn parse_double_dash_forces_positionals() {
        let args = parse_ok(&["--", "-dash.fbx", "out.glb"]);
        assert_eq!(args.input, PathBuf::from("-dash.fbx"));
    }

    #[test]
    fn parse_serve_as_sole_argument() {
        assert_eq!(parse_args(os_args(&["--serve"])), Ok(ParseOutcome::Serve));
    }

    #[test]
    fn parse_serve_conflicts_with_conversion_args() {
        assert_eq!(
            parse_args(os_args(&["--serve", "in.fbx", "out.glb"])),
            Err(UsageError::ServeWithOtherArgs("positional arguments"))
        );
        assert_eq!(
            parse_args(os_args(&["--blender", "/x/b", "--serve"])),
            Err(UsageError::ServeWithOtherArgs("--blender"))
        );
        assert_eq!(
            parse_args(os_args(&["--serve", "--timeout", "5"])),
            Err(UsageError::ServeWithOtherArgs("--timeout"))
        );
        assert_eq!(
            parse_args(os_args(&["--serve", "--timeout=5"])),
            Err(UsageError::ServeWithOtherArgs("--timeout"))
        );
    }

    #[test]
    fn parse_serve_with_root_space_and_equals_forms() {
        assert_eq!(
            parse_args(os_args(&["--serve", "--root", "/tmp/vfs-root"])),
            Ok(ParseOutcome::ServeWithRoot(PathBuf::from("/tmp/vfs-root")))
        );
        assert_eq!(
            parse_args(os_args(&["--root=/tmp/other", "--serve"])),
            Ok(ParseOutcome::ServeWithRoot(PathBuf::from("/tmp/other")))
        );
        // Duplicate flags: last one wins.
        assert_eq!(
            parse_args(os_args(&["--serve", "--root=/a", "--root", "/b"])),
            Ok(ParseOutcome::ServeWithRoot(PathBuf::from("/b")))
        );
    }

    #[test]
    fn parse_root_requires_serve_and_needs_a_value() {
        assert_eq!(
            parse_args(os_args(&["--serve", "--root"])),
            Err(UsageError::MissingFlagValue("--root"))
        );
        assert_eq!(
            parse_args(os_args(&["--root", "/tmp/x"])),
            Err(UsageError::RootRequiresServe)
        );
        assert_eq!(
            parse_args(os_args(&["in.fbx", "out.glb", "--root=/tmp/x"])),
            Err(UsageError::RootRequiresServe)
        );
        assert_eq!(
            parse_args(os_args(&[
                "--serve", "--root", "/tmp/x", "in.fbx", "out.glb"
            ])),
            Err(UsageError::ServeWithOtherArgs("positional arguments"))
        );
    }

    // -- Blender argv construction (security invariants) --

    fn argv_strings(argv: &[OsString]) -> Vec<String> {
        argv.iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    fn assert_argv_invariants(argv: &[String]) {
        assert_eq!(argv[0], "--background");
        for required in [
            "--disable-autoexec",
            "--offline-mode",
            "--python-exit-code",
            "1",
            "--python",
        ] {
            assert!(argv.contains(&required.to_owned()), "missing {required}");
        }
        let python_at = argv
            .iter()
            .position(|a| a == "--python")
            .expect("--python present");
        assert!(argv[python_at + 1].ends_with("convert.py"));
        for forbidden in ["--python-text", "--enable-autoexec", "-y", "--python-expr"] {
            assert!(
                !argv.contains(&forbidden.to_owned()),
                "forbidden flag present: {forbidden}"
            );
        }
        let sep = argv.iter().position(|a| a == "--").expect("-- separator");
        assert!(sep < argv.len() - 2, "input and output must follow --");
    }

    #[test]
    fn argv_blend_loads_positionally_without_factory_startup() {
        let argv = blender_argv(
            InputKind::Blend,
            Path::new("/in/scene.blend"),
            Path::new("/stage/convert.py"),
            Path::new("/stage/output.glb"),
        );
        let argv = argv_strings(&argv);
        assert_argv_invariants(&argv);
        assert_eq!(argv[1], "/in/scene.blend");
        assert!(!argv.contains(&"--factory-startup".to_owned()));
        assert_eq!(argv[argv.len() - 2], "/in/scene.blend");
        assert_eq!(argv[argv.len() - 1], "/stage/output.glb");
    }

    #[test]
    fn argv_non_blend_uses_factory_startup_and_script_import() {
        for kind in [InputKind::Fbx, InputKind::Usd] {
            let argv = blender_argv(
                kind,
                Path::new("/in/scene.fbx"),
                Path::new("/stage/convert.py"),
                Path::new("/stage/output.glb"),
            );
            let argv = argv_strings(&argv);
            assert_argv_invariants(&argv);
            assert_eq!(argv[1], "--factory-startup");
            assert_eq!(argv[argv.len() - 2], "/in/scene.fbx");
            assert_eq!(argv[argv.len() - 1], "/stage/output.glb");
        }
    }

    // -- Embedded worker script (light audits; behaviour is integration-tested) --

    #[test]
    fn worker_script_exports_glb_with_fixed_settings() {
        for needle in [
            "import bpy",
            "import_scene.fbx",
            "wm.usd_import",
            "export_scene.gltf(",
            "export_format=\"GLB\"",
            "export_apply=True",
            "export_yup=True",
            "export_materials=\"EXPORT\"",
            "export_animations=True",
            "WORKER_ERROR",
            "sys.exit(1)",
        ] {
            assert!(WORKER_SCRIPT.contains(needle), "script missing: {needle}");
        }
    }

    #[test]
    fn worker_script_never_execs_file_content() {
        assert!(!WORKER_SCRIPT.contains("exec("));
        assert!(!WORKER_SCRIPT.contains("--python-text"));
        assert!(!WORKER_SCRIPT.contains("--enable-autoexec"));
        assert!(!WORKER_SCRIPT.contains("os.system"));
        assert!(!WORKER_SCRIPT.contains("eval("));
    }

    // -- GLB header validation --

    #[test]
    fn validate_glb_accepts_well_formed_header() {
        let dir = std::env::temp_dir().join(format!("dabi_worker_unit_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("ok.glb");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"glTF");
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&32_u32.to_le_bytes());
        bytes.extend_from_slice(&[7_u8; 20]);
        fs::write(&path, &bytes).expect("write glb fixture");
        assert_eq!(validate_glb(&path), Ok(32));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_glb_rejects_bad_files() {
        let dir = std::env::temp_dir().join(format!("dabi_worker_unit_bad_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let write = |name: &str, bytes: &[u8]| {
            let path = dir.join(name);
            fs::write(&path, bytes).expect("write fixture");
            path
        };
        assert!(validate_glb(&write("short.glb", b"glTF")).is_err());
        let mut bad_magic = Vec::new();
        bad_magic.extend_from_slice(b"XXXX");
        bad_magic.extend_from_slice(&2_u32.to_le_bytes());
        bad_magic.extend_from_slice(&12_u32.to_le_bytes());
        assert!(validate_glb(&write("magic.glb", &bad_magic)).is_err());
        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(b"glTF");
        bad_version.extend_from_slice(&1_u32.to_le_bytes());
        bad_version.extend_from_slice(&12_u32.to_le_bytes());
        assert!(validate_glb(&write("version.glb", &bad_version)).is_err());
        let mut bad_length = Vec::new();
        bad_length.extend_from_slice(b"glTF");
        bad_length.extend_from_slice(&2_u32.to_le_bytes());
        bad_length.extend_from_slice(&99_u32.to_le_bytes());
        assert!(validate_glb(&write("length.glb", &bad_length)).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
