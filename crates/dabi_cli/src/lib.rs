//! Dabi CLI logic (Tier 6): `doctor`, `inspect`, `new`, `export`,
//! `run`, `validate`, `formats`, `open`, `import`, and `cook` commands.
//!
//! `doctor` reports missing prerequisites with remediation (master spec
//! section 11) in human form by default and as machine-readable JSON
//! with `--json`. The probe logic here is intentionally pure-ish:
//! [`parse_args`] is a pure function over the argument list, and
//! [`run_doctor`] gathers one [`Check`] per prerequisite by running
//! version probes, enumerating GPU adapters through `dabi_platform`,
//! and inspecting the environment/filesystem. It never panics on a
//! probing failure; every failure mode becomes a `warn` or `fail`
//! check with a remediation hint.
//!
//! `run` launches the located `dabi_runtime` player on a scene
//! ([`run_scene`]): the scene must exist as a file (checked before
//! the binary is located), the binary is found with the same
//! [`locate_runtime_binary_with`] precedence as `export --bundle`,
//! and the child inherits stdout/stderr and is waited on.
//! [`run_scene_opts`] additionally forwards the runtime's
//! save-on-exit flags (`--save-slot`/`--slot-dir`, see
//! [`RunOptions`]) after the scene argument. `inspect`
//! imports an asset through `dabi_import` and summarizes the
//! canonical result ([`run_inspect`], [`InspectSummary`], rendered by
//! [`render_inspect_human`] or as JSON); a `.dabipak` bundle is
//! instead listed (not imported/decoded) through
//! `dabi_assets::PackReader`, with content-detected per-entry kinds
//! and the export manifest fields when present. `new` scaffolds a minimal
//! project directory ([`run_new`], or [`run_new_opts`] with
//! `--terrain` and/or `--template <name>`): a
//! `<name>.dabiproject` manifest
//! (v1 shape documented there) plus `scenes/main.dabiscene` holding a
//! starter cube scene ([`starter_scene`], or a [`template_scene`]
//! variant), written envelope-aware
//! with `dabi_scene::save_scene_file` — with `--terrain` (or the
//! terrain-implying `action` template) the
//! envelope carries `dabi_scene_types::TerrainSpec::default()`,
//! without it `terrain` stays `None` and the bytes are identical to
//! the pre-terrain `dabi_scene::save_scene` output. There is no
//! `mobile` template: mobile differentiation is the export target
//! (`export --target mobile`), not scene content.
//!
//! `export` cooks a project into a `.dabipak` bundle
//! ([`run_export`]): the manifest's start scene (via the canonical
//! `dabi_scene::load_project_manifest`) is serialized as the scene
//! entry, each embedded texture is cooked with `dabi_cook` for the
//! chosen [`ExportTarget`] (external textures are rejected), each
//! embedded audio clip is stored verbatim as a passthrough entry
//! (ADR-0011 Decision 5; external audio is rejected the same way),
//! and an `export.json` manifest entry records the keys — the same
//! bytes are also written as a plaintext `export.json` next to the
//! pack for inspectability. The runtime loads such packs back through
//! `dabi_runtime::load_scene_from_pak`. With `--bundle`, the located
//! `dabi_runtime` binary is also copied next to the pack (see
//! [`locate_runtime_binary`]); with `--build-release` too, the
//! runtime is first built in release mode
//! ([`build_runtime_release`]) unless an explicit `--runtime-bin`
//! or `$DABI_RUNTIME_BIN` pins a binary (precedence documented on
//! [`run_export_opts`]). This v1 bundle copies the runtime binary
//! as built (debug or release) and is **not** a stripped
//! release-player build yet — stripping editor/AI/importers and
//! signing per master spec section 11 are future work.
//!
//! `validate` checks a project directory (or a lone `.dabiproject`
//! manifest file), a `.dabiscene` file, or a `.dabipak` bundle with
//! the existing loaders ([`run_validate`]): manifest load plus
//! envelope load for projects/scenes, and pack open plus
//! manifest-guided scene resolve for packs. `formats` lists the
//! import/native/export/cook formats this CLI actually dispatches
//! ([`supported_formats`]). `open` launches the located
//! `dabi_editor` binary (`--project <dir>` for a directory,
//! `--model <file>` for a file; [`run_open`]), mirroring `run`'s
//! binary-location precedence for the runtime player. `import`
//! imports one asset into a project as a canonical scene file under
//! `<project>/scenes/` ([`run_import`]; layout/overwrite/traversal
//! contract documented there), and `cook` cooks one standalone
//! PNG/JPEG image file to a `.ktx2` blob with `dabi_cook`
//! ([`run_cook`]), reusing the export cook settings/targets.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

/// Overall usage text printed for `--help` (stdout, exit 0) and for
/// usage errors (stderr, exit 2).
pub const USAGE: &str = "\
Usage: dabi doctor [--json] [--strict] [--project <path>]
       dabi inspect <path> [--json]
       dabi new <dir> [--terrain] [--template <name>]
       dabi export <project> [--target desktop|mobile] [--out <dir>] [--bundle [--build-release]] [--runtime-bin <path>]
       dabi run <scene> [--runtime-bin <path>] [--save-slot <name> [--slot-dir <dir>]]
       dabi validate <path> [--json]
       dabi formats [--json]
       dabi open <project> [--editor-bin <path>]
       dabi import <asset-file> --project <dir> [--out-scene <relative/path.dabiscene>] [--force] [--json]
       dabi cook <texture-file> --out <file.ktx2> [--target desktop|mobile] [--force] [--json]
       dabi --help
       dabi --version

Dabi Engine command-line tools (spec section 11).

Commands:
  doctor             Report environment prerequisites: rustc, cargo,
                     Blender, GPU adapters, git, Android SDK, Android
                     target, Rust targets, Java, project
  inspect <path>     Import an asset (glb/gltf/fbx/obj/usda/wav) and
                     print a summary: meshes, nodes, vertices,
                     triangles, materials, textures, animations,
                     skins, audios (wav header fields), diagnostics;
                     a .dabipak bundle is listed instead (pack
                     entries, kinds, export manifest fields)
  new <dir>          Create a new Dabi project in <dir> (must not exist
                     or be an empty directory): <name>.dabiproject plus
                     scenes/main.dabiscene (starter cube; --terrain
                     adds the default terrain spec to that scene;
                     --template empty|platformer|action|multiplayer
                     selects a starter-scene variant — action implies
                     --terrain; there is no mobile template, mobile
                     is an export target, not scene content)
  export <project>   Cook the project at <project> into
                     <out>/assets.dabipak plus export.json (default
                     out: <project>/dist)
  run <scene>        Launch the dabi_runtime player on <scene>
                     (windowed; the child inherits stdout/stderr;
                     --save-slot/--slot-dir are forwarded for
                     save-on-exit; no other args are forwarded in v1)
  validate <path>    Validate a project directory (or .dabiproject
                     file), a .dabiscene file, or a .dabipak bundle
                     with the engine loaders; exit 1 when invalid
  formats            List the import/native/export/cook formats
                     this CLI actually dispatches, with limits
  open <project>     Launch the dabi_editor binary on <project>
                     (directory: --project; file: --model; the
                     child inherits stdout/stderr)
  import <asset>     Import one asset (glb/gltf/fbx/obj/usda/stl/
                     ply/xyz; binary USD rejected) into a project
                     as <project>/scenes/<stem>.dabiscene (wav is
                     rejected: no canonical scene)
  cook <texture>     Cook one PNG/JPEG image file to a .ktx2 blob
                     (desktop BC7 by default; mobile ASTC 4x4)

Options (doctor):
  --json             Machine-readable JSON report on stdout
  --strict           Exit 1 when any check warns (not only on fail)
  --project <path>   Check this project directory (must contain
                     Cargo.toml); without it, a Dabi workspace root is
                     auto-detected from the current directory

Options (inspect):
  --json             Machine-readable JSON summary on stdout

Options (new):
  --terrain          Starter scene also carries the default
                     terrain spec (TerrainSpec::default())
  --template <name>  Starter-scene variant (space or = form):
                     empty (default: the starter cube alone, exactly
                     the no-flag scaffold — a mesh-less scene would
                     be refused by the runtime, so the cube is the
                     honest empty minimum), platformer (starter cube
                     on a static-bodied ground plus two floating
                     platforms), action (starter cube plus three
                     prop cubes; implies --terrain), multiplayer
                     (starter cube plus Spawn1..Spawn4 markers).
                     --terrain ORs into any template. There is no
                     mobile template: mobile differs only by export
                     target/packaging (see export --target mobile),
                     not by scene content

Options (export):
  --target <t>       Cook target: desktop (BC7 textures, default)
                     or mobile (ASTC 4x4 textures)
  --out <dir>        Output directory for assets.dabipak and
                     export.json (default: <project>/dist)
  --bundle           Also copy the located dabi_runtime player
                     binary next to the pack (as built; not a
                     stripped release player yet; no signing)
  --build-release    With --bundle, build dabi_runtime in release
                     mode first (cargo build -p dabi_runtime
                     --release in the Dabi workspace; cargo must be
                     on PATH or $CARGO set). Skipped when
                     --runtime-bin or $DABI_RUNTIME_BIN pins a
                     binary (those win). Ignored without --bundle.
  --runtime-bin <p>  Runtime binary to copy with --bundle
                     (default: $DABI_RUNTIME_BIN, then a
                     --build-release build when requested, then
                     <workspace>/target/release/dabi_runtime, then
                     <workspace>/target/debug/dabi_runtime)

Options (run):
  --runtime-bin <p>  Runtime binary to launch (default:
                     $DABI_RUNTIME_BIN, then
                     <workspace>/target/release/dabi_runtime, then
                     <workspace>/target/debug/dabi_runtime, then a
                     bare dabi_runtime file in the current
                     directory; the workspace is searched from the
                     scene's directory, then the cwd)
  --save-slot <name> Save the player's orbit/playback state on
                     clean exit to <slot-dir>/<name>.json;
                     forwarded to the runtime verbatim (the
                     runtime validates the slot name; this CLI
                     only rejects an empty or missing value)
  --slot-dir <dir>   Save slot directory for --save-slot
                     (default: saves, the runtime default, when
                     omitted). Requires --save-slot.

Options (validate):
  --json             Machine-readable JSON report on stdout

Options (formats):
  --json             Machine-readable JSON listing on stdout

Options (import):
  --project <dir>    Project directory (required; must contain a
                     loadable .dabiproject manifest)
  --out-scene <rel>  Scene path relative to <project>/scenes/
                     (absolute paths and .. escapes are rejected;
                     default: <asset file stem>.dabiscene)
  --force            Overwrite the destination scene if it exists
                     (without it, an existing destination is an
                     error and nothing is written)
  --json             Machine-readable JSON summary on stdout

Options (cook):
  --out <file.ktx2>  Output .ktx2 file (required; its parent
                     directory must already exist)
  --target <t>       Cook target: desktop (BC7 textures, default)
                     or mobile (ASTC 4x4 textures)
  --force            Overwrite the output file if it exists
                     (without it, an existing file is an error)
  --json             Machine-readable JSON report on stdout

Options (open):
  --editor-bin <p>   Editor binary to launch (default:
                     $DABI_EDITOR_BIN, then a dabi_editor sibling
                     next to this binary, then
                     <workspace>/target/release/dabi_editor, then
                     <workspace>/target/debug/dabi_editor, then
                     dabi_editor on $PATH; the workspace is
                     searched from the target, then the cwd)

Common:
  -h, --help         Show this help and exit 0

Exit codes: 0 success (doctor: all checks ok, or only warns without
--strict); 1 runtime failure (doctor: a check failed, or any check
warned with --strict; inspect/new/export/import/cook: the operation failed;
validate: the target is invalid; open: the editor was not found,
failed to launch, or exited non-zero); 2 usage error. For `run`
and `open`, the exit code is the child's exit code when it is
>= 0; a child killed by a signal has no exit code and maps to 1
(run_scene/run_open themselves return -1 for that case).

Blender detection order: $DABI_BLENDER_BIN, then `blender` on $PATH
(probed with --version), then ~/.local/bin/blender.";

/// Outcome of one prerequisite check, serialized lowercase
/// (`"ok"` / `"warn"` / `"fail"`) in the JSON report.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    /// Prerequisite satisfied.
    Ok,
    /// Prerequisite missing but non-fatal (the engine still works,
    /// possibly with reduced features).
    Warn,
    /// Prerequisite missing and required (e.g. the toolchain).
    Fail,
}

impl CheckStatus {
    /// Lowercase label used in human output (`[ok]`, `[warn]`, `[fail]`).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }
}

/// One prerequisite probe result.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Check {
    /// Stable machine-readable check name (e.g. `"rustc"`).
    pub name: String,
    /// Probe outcome.
    pub status: CheckStatus,
    /// Human-readable evidence (version line, path, adapter summary).
    pub detail: String,
    /// How to fix a `warn`/`fail` (absent for `ok` checks).
    pub remediation: Option<String>,
}

/// The full `doctor` report: an ordered list of checks.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct DoctorReport {
    /// Checks in probe order: `rustc`, `cargo`, `blender`, `gpu`,
    /// `git`, `android-sdk`, `android-target`, `targets`, `java`,
    /// `project`.
    pub checks: Vec<Check>,
}

impl DoctorReport {
    /// Process exit code for this report: `1` when any check failed,
    /// or (with `strict`) when any check warned; otherwise `0`.
    #[must_use]
    pub fn overall_exit_code(&self, strict: bool) -> i32 {
        if self
            .checks
            .iter()
            .any(|check| check.status == CheckStatus::Fail)
        {
            return 1;
        }
        if strict
            && self
                .checks
                .iter()
                .any(|check| check.status == CheckStatus::Warn)
        {
            return 1;
        }
        0
    }

    /// Pretty-printed JSON form of the report (the `--json` output).
    ///
    /// Serialization of this plain-data struct cannot fail in
    /// practice; the fallback keeps the CLI panic-free regardless.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Human-readable rendering: one `[ok] name: detail` line per
    /// check, an indented remediation line where present, and a
    /// summary line with per-status counts.
    #[must_use]
    pub fn render_human(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let (mut ok, mut warn, mut fail) = (0_usize, 0_usize, 0_usize);
        for check in &self.checks {
            match check.status {
                CheckStatus::Ok => ok += 1,
                CheckStatus::Warn => warn += 1,
                CheckStatus::Fail => fail += 1,
            }
            let _ = writeln!(
                out,
                "[{}] {}: {}",
                check.status.label(),
                check.name,
                check.detail
            );
            if let Some(remediation) = &check.remediation {
                let _ = writeln!(out, "  -> {remediation}");
            }
        }
        let _ = write!(out, "summary: {ok} ok, {warn} warn, {fail} fail");
        out
    }
}

/// Runs every prerequisite check, in report order, and collects the
/// [`DoctorReport`]. `project` is the optional `--project` value; see
/// `project_check`.
#[must_use]
pub fn run_doctor(project: Option<&Path>) -> DoctorReport {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    DoctorReport {
        checks: vec![
            tool_check(
                "rustc",
                "rustc",
                "install Rust via rustup: https://rustup.rs",
            ),
            tool_check(
                "cargo",
                "cargo",
                "install Rust via rustup: https://rustup.rs",
            ),
            check_blender(),
            check_gpu(),
            tool_check("git", "git", "install git: https://git-scm.com/downloads"),
            check_android_sdk(),
            check_android_target(),
            check_doctor_targets(),
            check_java(),
            project_check(project, &cwd),
        ],
    }
}

/// `<program> --version` probe for the toolchain checks: `ok` with
/// the first output line as detail when the command runs and exits
/// successfully, `fail` otherwise.
fn tool_check(name: &str, program: &str, remediation: &str) -> Check {
    match probe_version_line(Path::new(program), &["--version"]) {
        Some(version) => Check {
            name: name.to_owned(),
            status: CheckStatus::Ok,
            detail: version,
            remediation: None,
        },
        None => Check {
            name: name.to_owned(),
            status: CheckStatus::Fail,
            detail: format!("{program} not found or failed to run"),
            remediation: Some(remediation.to_owned()),
        },
    }
}

/// Runs `program` with `args`, capturing output, and returns the
/// first non-empty stdout line when the exit status is success.
fn probe_version_line(program: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    first_non_empty_line(&stdout)
}

/// First non-empty, trimmed line of `text`, if any. Pure helper shared
/// by the version probes (stdout and, for `java`, stderr).
fn first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(ToOwned::to_owned)
}

/// Reads an environment variable as a non-empty path, if set.
fn non_empty_var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Finds an executable named `blender` in a PATH-style directory
/// list, using the injected `exists` checker. Mirrors the pure
/// `find_on_path` helper in `dabi_import_worker`.
fn find_on_path(
    path_var: Option<&std::ffi::OsStr>,
    exists: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    find_named_on_path(path_var, "blender", exists)
}

/// Finds an executable named `name` in a PATH-style directory list,
/// using the injected `exists` checker (the named generalization of
/// [`find_on_path`], for the `open` command's editor lookup).
fn find_named_on_path(
    path_var: Option<&std::ffi::OsStr>,
    name: &str,
    exists: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let paths = path_var?;
    std::env::split_paths(paths)
        .map(|dir| dir.join(name))
        .find(|candidate| exists(candidate))
}

/// Blender check, mirroring the import worker's detection order:
/// `$DABI_BLENDER_BIN`, then `blender` on `$PATH`, then
/// `~/.local/bin/blender`. Each candidate must actually run
/// (`--version` probe). Missing Blender is a warning only: native
/// `GLB`/`FBX`/`OBJ` import works without it.
fn check_blender() -> Check {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(env_bin) = non_empty_var("DABI_BLENDER_BIN") {
        candidates.push(env_bin);
    }
    if let Some(on_path) = find_on_path(std::env::var_os("PATH").as_deref(), Path::exists) {
        candidates.push(on_path);
    }
    if let Some(home) = non_empty_var("HOME") {
        candidates.push(home.join(".local/bin/blender"));
    }
    for candidate in &candidates {
        if let Some(version) = probe_version_line(candidate, &["--version"]) {
            return Check {
                name: "blender".to_owned(),
                status: CheckStatus::Ok,
                detail: format!("{}: {version}", candidate.display()),
                remediation: None,
            };
        }
    }
    Check {
        name: "blender".to_owned(),
        status: CheckStatus::Warn,
        detail: "Blender not found (checked $DABI_BLENDER_BIN, PATH, ~/.local/bin/blender)"
            .to_owned(),
        remediation: Some(
            "install Blender 4.x/5.x for .blend/USD conversion, or set DABI_BLENDER_BIN; \
             native GLB/FBX/OBJ import works without it"
                .to_owned(),
        ),
    }
}

/// GPU check via `dabi_platform::enumerate_adapters`.
///
/// That API returns `Ok(vec)` (empty allowed) and never errors in
/// its current implementation; an `Err` is nevertheless treated as
/// a `warn` (with the error as detail), never a panic or `fail`,
/// because headless/CI machines legitimately have no GPU.
fn check_gpu() -> Check {
    match dabi_platform::enumerate_adapters() {
        Ok(adapters) if adapters.is_empty() => Check {
            name: "gpu".to_owned(),
            status: CheckStatus::Warn,
            detail: "no GPU adapters enumerated (headless/CI?)".to_owned(),
            remediation: Some(
                "install or update GPU drivers, or run on a machine with a GPU".to_owned(),
            ),
        },
        Ok(adapters) => Check {
            name: "gpu".to_owned(),
            status: CheckStatus::Ok,
            detail: format!(
                "{} adapter(s); first: {}",
                adapters.len(),
                adapters[0].summary()
            ),
            remediation: None,
        },
        Err(error) => Check {
            name: "gpu".to_owned(),
            status: CheckStatus::Warn,
            detail: format!("adapter enumeration failed: {error}"),
            remediation: Some(
                "check GPU drivers / Vulkan ICD installation, or run on a machine with a GPU"
                    .to_owned(),
            ),
        },
    }
}

/// Candidate Android SDK roots in probe order: `$ANDROID_HOME`,
/// `$ANDROID_SDK_ROOT`, `$HOME/Android/Sdk` (Linux convention), then
/// `$HOME/Library/Android/sdk` (macOS convention — code only, not
/// exercised on a macOS host by this slice). Pure over the injected
/// `env` getter and explicit `home` path, so unit tests stay
/// hermetic regardless of the host's real environment/defaults.
/// Empty or unset env values are skipped.
fn android_sdk_candidates(
    env: &dyn Fn(&str) -> Option<String>,
    home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for name in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(value) = env(name).filter(|value| !value.is_empty()) {
            candidates.push(PathBuf::from(value));
        }
    }
    if let Some(home) = home {
        candidates.push(home.join("Android/Sdk"));
        candidates.push(home.join("Library/Android/sdk"));
    }
    candidates
}

/// First candidate root for which the injected `exists` probe
/// succeeds, cloned. Pure given `exists`, for precedence tests.
fn first_existing_android_root(
    candidates: &[PathBuf],
    exists: &dyn Fn(&Path) -> bool,
) -> Option<PathBuf> {
    candidates
        .iter()
        .find(|candidate| exists(candidate.as_path()))
        .cloned()
}

/// Sorted names of the subdirectories of `dir` (empty when the
/// directory is missing/unreadable): the evidence listing used for
/// an SDK root's `platforms/` and `ndk/` subdirectories.
fn sorted_dir_names(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Platform list for the android-sdk detail: `"none"` when empty,
/// all names when at most three, otherwise the latest three plus a
/// `(+N earlier)` tail so long platform lists stay one line.
fn summarize_platforms(platforms: &[String]) -> String {
    if platforms.is_empty() {
        return "none".to_owned();
    }
    if platforms.len() <= 3 {
        return platforms.join(", ");
    }
    let shown = &platforms[platforms.len() - 3..];
    format!("{} (+{} earlier)", shown.join(", "), platforms.len() - 3)
}

/// Remediation shared by the no-root-found android-sdk `warn`.
fn android_sdk_not_found_remediation() -> String {
    "install the Android SDK and set ANDROID_HOME (or ANDROID_SDK_ROOT) to its \
     root, or install it at ~/Android/Sdk (Linux) or ~/Library/Android/sdk (macOS)"
        .to_owned()
}

/// Android SDK check at one existing `root`: `ok` only when both
/// `platforms/` and `ndk/` exist and are non-empty; otherwise
/// `warn` naming which of the two is missing or empty. Presence
/// only — no `sdkmanager`/Gradle/signing probing in this slice.
fn android_sdk_check_at_root(root: &Path) -> Check {
    let platforms = sorted_dir_names(&root.join("platforms"));
    let ndk = sorted_dir_names(&root.join("ndk"));
    let ndk_detail = if ndk.is_empty() {
        "none".to_owned()
    } else {
        ndk.join(", ")
    };
    let detail = format!(
        "Android SDK at {} (platforms: {}; ndk: {ndk_detail})",
        root.display(),
        summarize_platforms(&platforms)
    );
    let platforms_missing = platforms.is_empty();
    let ndk_missing = ndk.is_empty();
    if !platforms_missing && !ndk_missing {
        return Check {
            name: "android-sdk".to_owned(),
            status: CheckStatus::Ok,
            detail,
            remediation: None,
        };
    }
    let mut missing: Vec<&str> = Vec::new();
    if platforms_missing {
        missing.push("platforms");
    }
    if ndk_missing {
        missing.push("ndk");
    }
    let detail = format!("{detail} — missing or empty: {}", missing.join(", "));
    let remediation = if platforms_missing && ndk_missing {
        format!(
            "install an Android platform into {} and an Android NDK into {} \
             (via sdkmanager/Android Studio), or set ANDROID_HOME to a complete \
             SDK root",
            root.join("platforms").display(),
            root.join("ndk").display()
        )
    } else if platforms_missing {
        format!(
            "install an Android platform (e.g. android-35) into {} \
             (via sdkmanager/Android Studio), or set ANDROID_HOME to a complete \
             SDK root",
            root.join("platforms").display()
        )
    } else {
        format!(
            "install an Android NDK into {} (via sdkmanager/Android Studio), or \
             set ANDROID_HOME to a complete SDK root",
            root.join("ndk").display()
        )
    };
    Check {
        name: "android-sdk".to_owned(),
        status: CheckStatus::Warn,
        detail,
        remediation: Some(remediation),
    }
}

/// Android SDK check over injected environment/home/exists probes.
///
/// Status semantics are backward-compatible with the previous
/// env-only check (`ok` iff a usable SDK root exists, else `warn`,
/// never `fail`), deepened with evidence: candidate roots are
/// [`android_sdk_candidates`] in order, the first existing root
/// wins, and that root must have non-empty `platforms/` and `ndk/`
/// subdirectories to be `ok` (see [`android_sdk_check_at_root`]).
/// When no root exists, a set-but-missing env var is still named in
/// the detail; otherwise the generic not-found `warn` applies.
fn android_check(
    env: &dyn Fn(&str) -> Option<String>,
    home: Option<&Path>,
    exists: &dyn Fn(&Path) -> bool,
) -> Check {
    let candidates = android_sdk_candidates(env, home);
    if let Some(root) = first_existing_android_root(&candidates, exists) {
        return android_sdk_check_at_root(&root);
    }
    for name in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(value) = env(name).filter(|value| !value.is_empty()) {
            let path = PathBuf::from(value);
            if !exists(&path) {
                return Check {
                    name: "android-sdk".to_owned(),
                    status: CheckStatus::Warn,
                    detail: format!(
                        "{name} is set to {} but that directory does not exist; \
                         Android SDK not found; Android export unavailable \
                         (see ROADMAP Phase 6)",
                        path.display()
                    ),
                    remediation: Some(android_sdk_not_found_remediation()),
                };
            }
        }
    }
    Check {
        name: "android-sdk".to_owned(),
        status: CheckStatus::Warn,
        detail: "Android SDK not found; Android export unavailable (see ROADMAP Phase 6)"
            .to_owned(),
        remediation: Some(android_sdk_not_found_remediation()),
    }
}

/// Production Android SDK check wiring the real environment: env
/// getter over `std::env`, home from `$HOME`, existence via
/// `is_dir`.
fn check_android_sdk() -> Check {
    let home = non_empty_var("HOME");
    android_check(
        &|name| std::env::var(name).ok().filter(|value| !value.is_empty()),
        home.as_deref(),
        &|path: &Path| path.is_dir(),
    )
}

/// Rust target triple required for Android ARM64 builds.
const ANDROID_RUST_TARGET: &str = "aarch64-linux-android";

/// Whether `rustup target list --installed` output (stdout text)
/// contains the Android ARM64 target. Pure: lines are trimmed, so
/// surrounding whitespace and CRLF endings are accepted, and a
/// merely similar triple does not match.
fn parse_installed_targets(output: &str) -> bool {
    output
        .lines()
        .map(str::trim)
        .any(|line| line == ANDROID_RUST_TARGET)
}

/// Android-target check from a `rustup target list --installed`
/// probe: `Some(output)` when rustup ran, `None` when it is missing
/// or failed. `ok` iff the Android ARM64 target is listed.
fn android_target_check(probe: Option<&str>) -> Check {
    match probe {
        Some(output) if parse_installed_targets(output) => Check {
            name: "android-target".to_owned(),
            status: CheckStatus::Ok,
            detail: format!("{ANDROID_RUST_TARGET} installed"),
            remediation: None,
        },
        Some(_) => Check {
            name: "android-target".to_owned(),
            status: CheckStatus::Warn,
            detail: format!("{ANDROID_RUST_TARGET} target not installed"),
            remediation: Some(format!("rustup target add {ANDROID_RUST_TARGET}")),
        },
        None => Check {
            name: "android-target".to_owned(),
            status: CheckStatus::Warn,
            detail: "rustup not found or `rustup target list --installed` failed".to_owned(),
            remediation: Some(format!(
                "install rustup: https://rustup.rs, then run `rustup target add \
                 {ANDROID_RUST_TARGET}`"
            )),
        },
    }
}

/// Runs `rustup target list --installed`, returning its stdout text
/// on success (`None` when rustup is missing or exits non-zero).
fn probe_installed_rust_targets() -> Option<String> {
    let output = Command::new("rustup")
        .args(["target", "list", "--installed"])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Production android-target check.
fn check_android_target() -> Check {
    android_target_check(probe_installed_rust_targets().as_deref())
}

/// Rust target triples reported by the `targets` doctor check, in
/// report order: web (wasm), Apple mobile/desktop, Android. Apple
/// targets are reported `NOT INSTALLED` (never omitted, never faked)
/// on hosts without them; see ADR-0015.
pub const DOCTOR_TARGETS: [&str; 6] = [
    "wasm32-unknown-unknown",
    "aarch64-apple-ios",
    "aarch64-apple-ios-sim",
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "aarch64-linux-android",
];

/// Availability of one [`DOCTOR_TARGETS`] triple, serialized
/// snake-case (`"installed"` / `"not_installed"` / `"unknown"`) in
/// JSON; [`DoctorTargetAvailability::label`] gives the uppercase
/// form used in the human detail.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DoctorTargetAvailability {
    /// Present in `rustup target list --installed` output.
    Installed,
    /// Absent from an otherwise successful probe.
    NotInstalled,
    /// Probe failed (rustup missing/non-zero exit); nothing is claimed.
    Unknown,
}

impl DoctorTargetAvailability {
    /// Uppercase human label (`"INSTALLED"` / `"NOT INSTALLED"` /
    /// `"UNKNOWN"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Installed => "INSTALLED",
            Self::NotInstalled => "NOT INSTALLED",
            Self::Unknown => "UNKNOWN",
        }
    }
}

/// One per-target line of the `targets` doctor report.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct DoctorTargetReport {
    /// Rust target triple (one of [`DOCTOR_TARGETS`]).
    pub target: String,
    /// Whether the triple is installed, absent, or unknowable.
    pub availability: DoctorTargetAvailability,
}

/// Parses `rustup target list --installed` stdout into trimmed,
/// non-empty target names, deduplicated in first-seen order. Pure:
/// whitespace/CRLF/blank lines and duplicate lines are normalized
/// away; unrecognized lines are kept (they simply match nothing).
#[must_use]
pub fn parse_installed_target_names(output: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for line in output.lines() {
        let name = line.trim();
        if !name.is_empty() && !names.iter().any(|existing| existing == name) {
            names.push(name.to_owned());
        }
    }
    names
}

/// Pure per-target report from an installed-targets list: exactly one
/// entry per [`DOCTOR_TARGETS`] triple, in that order, `Installed`
/// iff the (trimmed) triple appears in `installed` and `NotInstalled`
/// otherwise. Duplicate/unknown entries in `installed` never change
/// the shape, and absent Apple targets are reported, not omitted.
#[must_use]
pub fn doctor_target_reports(installed: &[String]) -> Vec<DoctorTargetReport> {
    DOCTOR_TARGETS
        .iter()
        .map(|target| {
            let present = installed.iter().any(|name| name.trim() == *target);
            DoctorTargetReport {
                target: (*target).to_owned(),
                availability: if present {
                    DoctorTargetAvailability::Installed
                } else {
                    DoctorTargetAvailability::NotInstalled
                },
            }
        })
        .collect()
}

/// Pure unknown report used when the rustup probe itself failed:
/// every [`DOCTOR_TARGETS`] triple is `Unknown` (nothing faked).
#[must_use]
pub fn doctor_target_reports_unknown() -> Vec<DoctorTargetReport> {
    DOCTOR_TARGETS
        .iter()
        .map(|target| DoctorTargetReport {
            target: (*target).to_owned(),
            availability: DoctorTargetAvailability::Unknown,
        })
        .collect()
}

/// Renders reports as `target=LABEL` pairs joined with `; ` (the
/// one-line `targets` detail body).
fn render_target_reports(reports: &[DoctorTargetReport]) -> String {
    reports
        .iter()
        .map(|report| format!("{}={}", report.target, report.availability.label()))
        .collect::<Vec<_>>()
        .join("; ")
}

/// `targets` check from a `rustup target list --installed` probe:
/// `Ok(installed)` for a successful probe (the parsed name list),
/// `Err(error)` when rustup is missing or exited non-zero. Status
/// mirrors `android-target` exactly: `Ok` only when every triple is
/// installed, otherwise `Warn` (never `Fail`, so `--strict` is the
/// only way missing optional targets fail the exit code); a failed
/// probe reports every target `UNKNOWN` with the error, never a
/// faked `INSTALLED`. Pure over `probe`.
#[must_use]
pub fn doctor_targets_check(probe: Result<&[String], &str>) -> Check {
    match probe {
        Ok(installed) => {
            let reports = doctor_target_reports(installed);
            let detail = render_target_reports(&reports);
            let missing: Vec<&DoctorTargetReport> = reports
                .iter()
                .filter(|report| report.availability == DoctorTargetAvailability::NotInstalled)
                .collect();
            if missing.is_empty() {
                Check {
                    name: "targets".to_owned(),
                    status: CheckStatus::Ok,
                    detail,
                    remediation: None,
                }
            } else {
                let mut remediation = format!(
                    "install missing targets: {}",
                    missing
                        .iter()
                        .map(|report| format!("rustup target add {}", report.target))
                        .collect::<Vec<_>>()
                        .join("; ")
                );
                if missing
                    .iter()
                    .any(|report| report.target.contains("-apple-"))
                {
                    remediation.push_str(
                        "; Apple targets additionally require a macOS host \
                         with Xcode SDKs to build/link (see \
                         docs/adr/0015-apple-platforms.md)",
                    );
                }
                Check {
                    name: "targets".to_owned(),
                    status: CheckStatus::Warn,
                    detail,
                    remediation: Some(remediation),
                }
            }
        }
        Err(error) => Check {
            name: "targets".to_owned(),
            status: CheckStatus::Warn,
            detail: format!(
                "`rustup target list --installed` failed: {error}; {}",
                render_target_reports(&doctor_target_reports_unknown())
            ),
            remediation: Some(
                "install rustup: https://rustup.rs, then run \
                 `rustup target list --installed`"
                    .to_owned(),
            ),
        },
    }
}

/// Runs `rustup target list --installed`, returning stdout on
/// success; on failure an error string naming the spawn failure or
/// the non-zero exit plus its first stderr line.
fn probe_installed_rust_targets_detailed() -> Result<String, String> {
    let output = Command::new("rustup")
        .args(["target", "list", "--installed"])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|error| format!("failed to run `rustup target list --installed`: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first = first_non_empty_line(&stderr).unwrap_or_else(|| "no stderr output".to_owned());
        return Err(format!(
            "`rustup target list --installed` exited with {}: {first}",
            output.status
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Production `targets` check wiring the real rustup probe into the
/// pure [`doctor_targets_check`].
fn check_doctor_targets() -> Check {
    match probe_installed_rust_targets_detailed() {
        Ok(output) => {
            let names = parse_installed_target_names(&output);
            doctor_targets_check(Ok(&names))
        }
        Err(error) => doctor_targets_check(Err(&error)),
    }
}

/// Java check from a probed `java -version` first line: `ok` with
/// that line as detail, `warn` when `java` is unavailable. A JDK is
/// required for Android packaging, but doctor stays advisory.
fn java_check_from_version(version: Option<&str>) -> Check {
    match version {
        Some(version) => Check {
            name: "java".to_owned(),
            status: CheckStatus::Ok,
            detail: version.to_owned(),
            remediation: None,
        },
        None => Check {
            name: "java".to_owned(),
            status: CheckStatus::Warn,
            detail: "java not found or failed to run `java -version`".to_owned(),
            remediation: Some(
                "install a JDK (needed for Android packaging) and put `java` on PATH".to_owned(),
            ),
        },
    }
}

/// Probes `java -version`: `OpenJDK` writes its version banner to
/// stderr, so the first non-empty stdout line wins, falling back
/// to the first non-empty stderr line.
fn probe_java_version() -> Option<String> {
    let output = Command::new("java")
        .arg("-version")
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    if let Some(line) = first_non_empty_line(&stdout) {
        return Some(line);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    first_non_empty_line(&stderr)
}

/// Production java check.
fn check_java() -> Check {
    java_check_from_version(probe_java_version().as_deref())
}

/// Walks up from `start` (the start directory plus up to 8 parents)
/// looking for a Dabi workspace root: a directory containing
/// `crates/dabi_editor` (the doctor marker), or a directory
/// containing `Cargo.toml` plus `crates/dabi_cli` (the export-bundle
/// workspace hint). Either marker identifies the same engine
/// checkout. Pure given the filesystem.
#[must_use]
pub fn find_workspace_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .take(9)
        .find(|candidate| {
            candidate.join("crates/dabi_editor").is_dir()
                || (candidate.join("Cargo.toml").is_file()
                    && candidate.join("crates/dabi_cli").is_dir())
        })
        .map(Path::to_path_buf)
}

/// Project check (always present in the report).
///
/// With an explicit `--project` path: `ok` when the directory exists
/// and contains a `Cargo.toml`, `fail` otherwise. Without one: the
/// workspace root is auto-detected by walking up from `cwd`
/// ([`find_workspace_root`]); `warn` when none is found.
fn project_check(project: Option<&Path>, cwd: &Path) -> Check {
    if let Some(path) = project {
        if path.is_dir() && path.join("Cargo.toml").is_file() {
            return Check {
                name: "project".to_owned(),
                status: CheckStatus::Ok,
                detail: path.display().to_string(),
                remediation: None,
            };
        }
        return Check {
            name: "project".to_owned(),
            status: CheckStatus::Fail,
            detail: format!(
                "{} is not a project directory (Cargo.toml missing or not a directory)",
                path.display()
            ),
            remediation: Some(
                "pass --project <dabi workspace root containing Cargo.toml>".to_owned(),
            ),
        };
    }
    match find_workspace_root(cwd) {
        Some(root) => Check {
            name: "project".to_owned(),
            status: CheckStatus::Ok,
            detail: format!(
                "workspace root detected at {} (auto-detected from cwd)",
                root.display()
            ),
            remediation: None,
        },
        None => Check {
            name: "project".to_owned(),
            status: CheckStatus::Warn,
            detail: "no Dabi workspace found from cwd; pass --project".to_owned(),
            remediation: Some(
                "run from inside a Dabi workspace or pass --project <path>".to_owned(),
            ),
        },
    }
}

/// One `.dabipak` pack entry as listed by [`run_inspect`]: its
/// 64-character lowercase hex key, payload length in bytes, and a
/// detected kind (`"manifest"`, `"scene"`, `"texture"`, `"audio"`,
/// or `"unknown"`; detection is by manifest/content, never by
/// filename — packs carry no filenames). See `classify_pack_entry`
/// in this module for the exact rules.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackEntryInfo {
    /// Entry key (64 lowercase hex characters).
    pub key: String,
    /// Payload length in bytes.
    pub bytes: usize,
    /// Detected entry kind (see the type docs).
    pub kind: String,
}

/// Summary of one inspected asset: canonical counts from
/// `dabi_import` plus its diagnostics. For `wav` inputs the mesh
/// counts are `0` and the `audio_*` fields carry the single clip's
/// header values; the `audio_*` fields are `#[serde(default)]` so
/// JSON written before the audio slice still loads. For `dabipak`
/// inputs no import is performed (mesh/audio counts stay `0`) and
/// the `pack_*` fields list the bundle contents instead; they are
/// likewise `#[serde(default)]` so older JSON still loads, and they
/// default (`0` / `false` / `None` / empty) for every non-pack
/// format. (No `Eq` derive: `audio_duration_secs` is an `f32`.)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InspectSummary {
    /// Inspected path, as displayed (lossy).
    pub path: String,
    /// Lowercased format/extension (`"glb"`, `"gltf"`, `"fbx"`,
    /// `"obj"`, `"usda"`, `"wav"`, `"dabipak"`).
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
    /// Number of canonical audio clips (`1` for a `wav` inspect).
    #[serde(default)]
    pub audios: usize,
    /// Sample rate (Hz) of the inspected audio clip, if known.
    #[serde(default)]
    pub audio_sample_rate: Option<u32>,
    /// Channel count of the inspected audio clip, if known.
    #[serde(default)]
    pub audio_channels: Option<u16>,
    /// Duration (seconds) of the inspected audio clip, if derivable.
    #[serde(default)]
    pub audio_duration_secs: Option<f32>,
    /// Number of entries in an inspected `.dabipak` pack (`0` for
    /// every non-pack format).
    #[serde(default)]
    pub pack_entries: usize,
    /// Total `.dabipak` file size in bytes (`0` for non-pack formats).
    #[serde(default)]
    pub pack_total_bytes: u64,
    /// `scene_key` from the pack's export manifest, when a manifest
    /// entry is present and parseable.
    #[serde(default)]
    pub pack_scene_key: Option<String>,
    /// `project` from the pack's export manifest, when present and
    /// parseable.
    #[serde(default)]
    pub pack_project: Option<String>,
    /// `target` (`"desktop"` / `"mobile"`) from the pack's export
    /// manifest, when present and parseable.
    #[serde(default)]
    pub pack_target: Option<String>,
    /// Whether the pack contains an export manifest entry: a payload
    /// that parses as an export manifest (the target-agnostic scan),
    /// or an entry under a known manifest key even when its payload
    /// does not parse (present but unreadable).
    #[serde(default)]
    pub pack_manifest_present: bool,
    /// Per-entry listing of an inspected `.dabipak` pack, in index
    /// (ascending-key) order; empty for non-pack formats. The JSON
    /// form always carries the full list.
    #[serde(default)]
    pub pack_entries_detail: Vec<PackEntryInfo>,
    /// Importer diagnostics (lossy/unsupported-feature notes).
    pub diagnostics: Vec<String>,
}

impl InspectSummary {
    /// Pretty-printed JSON form (the `inspect --json` output).
    ///
    /// Serialization of this plain-data struct cannot fail in
    /// practice; the fallback keeps the CLI panic-free regardless.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Maximum number of `pack_entry:` lines in the human rendering
/// (the JSON form always carries the full list; a
/// `pack_entries_more: +N more` line reports the remainder).
const PACK_ENTRY_HUMAN_CAP: usize = 20;

/// Human-readable rendering of an [`InspectSummary`]: one
/// `key: value` line per count, then one `diagnostic: ...` line per
/// importer diagnostic. Audio lines (`audios`, `audio_sample_rate`,
/// `audio_channels`, `audio_duration_secs`) are emitted only when
/// `audios > 0`, so mesh-format summaries keep their exact legacy
/// line set. Pack lines (`pack_entries`, `pack_total_bytes`,
/// `pack_manifest_present`, `pack_project`, `pack_target`,
/// `pack_scene_key`, then per-entry lines capped at
/// `PACK_ENTRY_HUMAN_CAP` with a `pack_entries_more: +N more`
/// remainder line) are emitted only for `format == "dabipak"`, so
/// non-pack summaries keep their exact legacy line set too.
#[must_use]
pub fn render_inspect_human(summary: &InspectSummary) -> String {
    let mut lines = vec![
        format!("path: {}", summary.path),
        format!("format: {}", summary.format),
        format!("meshes: {}", summary.meshes),
        format!("nodes: {}", summary.nodes),
        format!("vertices: {}", summary.vertices),
        format!("triangles: {}", summary.triangles),
        format!("materials: {}", summary.materials),
        format!("textures: {}", summary.textures),
        format!("animations: {}", summary.animations),
        format!("skins: {}", summary.skins),
    ];
    if summary.audios > 0 {
        lines.push(format!("audios: {}", summary.audios));
        lines.push(format!(
            "audio_sample_rate: {}",
            summary
                .audio_sample_rate
                .map_or_else(|| "unknown".to_owned(), |rate| rate.to_string())
        ));
        lines.push(format!(
            "audio_channels: {}",
            summary
                .audio_channels
                .map_or_else(|| "unknown".to_owned(), |channels| channels.to_string())
        ));
        lines.push(format!(
            "audio_duration_secs: {}",
            summary
                .audio_duration_secs
                .map_or_else(|| "unknown".to_owned(), |duration| duration.to_string())
        ));
    }
    if summary.format == "dabipak" {
        lines.push(format!("pack_entries: {}", summary.pack_entries));
        lines.push(format!("pack_total_bytes: {}", summary.pack_total_bytes));
        lines.push(format!(
            "pack_manifest_present: {}",
            summary.pack_manifest_present
        ));
        lines.push(format!(
            "pack_project: {}",
            summary
                .pack_project
                .as_deref()
                .map_or("unknown", |project| project)
        ));
        lines.push(format!(
            "pack_target: {}",
            summary
                .pack_target
                .as_deref()
                .map_or("unknown", |target| target)
        ));
        lines.push(format!(
            "pack_scene_key: {}",
            summary
                .pack_scene_key
                .as_deref()
                .map_or("unknown", |scene_key| scene_key)
        ));
        for entry in summary
            .pack_entries_detail
            .iter()
            .take(PACK_ENTRY_HUMAN_CAP)
        {
            lines.push(format!(
                "pack_entry: {} ({} bytes, {})",
                entry.key, entry.bytes, entry.kind
            ));
        }
        if summary.pack_entries_detail.len() > PACK_ENTRY_HUMAN_CAP {
            lines.push(format!(
                "pack_entries_more: +{} more",
                summary.pack_entries_detail.len() - PACK_ENTRY_HUMAN_CAP
            ));
        }
    }
    for diagnostic in &summary.diagnostics {
        lines.push(format!("diagnostic: {diagnostic}"));
    }
    lines.join("\n")
}

/// `KTX2` file identifier (`«KTX 20»` + `\xBB\r\n\x1A\n` framing):
/// every cooked texture entry in a pack starts with these bytes.
const PACK_KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Parsed `export.json` manifest entry (the shape written by
/// `run_export_core`): `project` / `target` / `scene_key` /
/// `textures[].key` / `audios[].key` / `format_version`.
struct PackManifestInfo {
    project: Option<String>,
    target: Option<String>,
    scene_key: String,
    texture_keys: Vec<String>,
    audio_keys: Vec<String>,
}

/// Parses `payload` as an export manifest, when it is one: a JSON
/// object with a string `scene_key` and a `format_version` field
/// (the two fields every manifest written by `run_export` carries).
/// This content scan is the primary manifest-discovery strategy for
/// inspect — it is target-agnostic, unlike the
/// `export_manifest_key(target)` lookup, whose key depends on the
/// (a priori unknown) export target string.
fn parse_pack_manifest(payload: &[u8]) -> Option<PackManifestInfo> {
    let value: serde_json::Value = serde_json::from_slice(payload).ok()?;
    let object = value.as_object()?;
    let scene_key = object.get("scene_key")?.as_str()?.to_owned();
    if !object.contains_key("format_version") {
        return None;
    }
    let record_keys = |field: &str| -> Vec<String> {
        object
            .get(field)
            .and_then(serde_json::Value::as_array)
            .map_or_default(|records| {
                records
                    .iter()
                    .filter_map(|record| {
                        record
                            .get("key")
                            .and_then(serde_json::Value::as_str)
                            .map(ToOwned::to_owned)
                    })
                    .collect()
            })
    };
    Some(PackManifestInfo {
        project: object
            .get("project")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned),
        target: object
            .get("target")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned),
        scene_key,
        texture_keys: record_keys("textures"),
        audio_keys: record_keys("audios"),
    })
}

/// Whether `payload` starts with a WAV `RIFF`/`WAVE` header (audio
/// passthrough entries store the source WAV bytes verbatim).
fn is_wav_payload(payload: &[u8]) -> bool {
    payload.len() >= 12
        && payload.get(..4) == Some(b"RIFF".as_slice())
        && payload.get(8..12) == Some(b"WAVE".as_slice())
}

/// Whether `payload` parses as a packed scene envelope: a JSON
/// object with an object-valued `scene` field and a
/// `format_version` field (the `SceneFile` shape export writes).
fn is_scene_payload(payload: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(payload) else {
        return false;
    };
    let Some(object) = value.as_object() else {
        return false;
    };
    object.contains_key("format_version")
        && object
            .get("scene")
            .is_some_and(serde_json::Value::is_object)
}

/// Detects the kind of one pack entry by manifest/content, never by
/// filename (packs carry no filenames). Rules, in order:
///
/// 1. the key is a known manifest key
///    (`export_manifest_key` for [`ExportTarget::Desktop`] /
///    [`ExportTarget::Mobile`]) → `"manifest"`, even when the
///    payload does not parse;
/// 2. the payload parses as an export manifest
///    ([`parse_pack_manifest`]) → `"manifest"` (the target-agnostic
///    scan; covers future targets whose keys are not known here);
/// 3. the manifest names this key as its `scene_key` → `"scene"`,
///    or lists it under `textures[]` / `audios[]` → `"texture"` /
///    `"audio"`;
/// 4. the payload starts with the KTX2 identifier → `"texture"`,
///    or with a WAV `RIFF`/`WAVE` header → `"audio"` (audio
///    passthrough stores WAV bytes verbatim), or parses as a scene
///    envelope ([`is_scene_payload`]) → `"scene"`;
/// 5. otherwise → `"unknown"`.
///
/// `payload` is `None` when the entry could not be read through
/// `PackReader::get` (checksum mismatch); key-based rules (1 and 3)
/// still apply in that case. `manifest` is the pack's parsed
/// manifest, when one was found by the scan.
fn classify_pack_entry(
    key: &str,
    payload: Option<&[u8]>,
    manifest: Option<&PackManifestInfo>,
    known_manifest_keys: &[String],
) -> String {
    if known_manifest_keys.iter().any(|known| known == key) {
        return "manifest".to_owned();
    }
    if let Some(payload) = payload
        && parse_pack_manifest(payload).is_some()
    {
        return "manifest".to_owned();
    }
    if let Some(manifest) = manifest {
        if manifest.scene_key == key {
            return "scene".to_owned();
        }
        if manifest.texture_keys.iter().any(|known| known == key) {
            return "texture".to_owned();
        }
        if manifest.audio_keys.iter().any(|known| known == key) {
            return "audio".to_owned();
        }
    }
    if let Some(payload) = payload {
        if payload.starts_with(&PACK_KTX2_MAGIC) {
            return "texture".to_owned();
        }
        if is_wav_payload(payload) {
            return "audio".to_owned();
        }
        if is_scene_payload(payload) {
            return "scene".to_owned();
        }
    }
    "unknown".to_owned()
}

/// Summarizes the `.dabipak` pack in `bytes` (already read from
/// `path`) without importing/decoding any entry: counts stay `0`
/// (honest — inspect does not decode the scene); the `pack_*`
/// fields carry the listing.
///
/// Manifest discovery is the target-agnostic scan first: every
/// entry payload is tried against [`parse_pack_manifest`], so a
/// manifest from any (including future) target is found without
/// knowing its key up front. The known-key lookup
/// (`export_manifest_key` for desktop/mobile) is only a fallback
/// presence signal: an entry under a known manifest key whose
/// payload does not parse still sets `pack_manifest_present`, with
/// the manifest fields left `None`. A pack with no manifest entry
/// at all is not an error — inspect is a diagnostic, not a loader —
/// it lists its entries with `pack_manifest_present: false`.
///
/// Entry payloads are read through `PackReader::get` (checksum
/// verified); an entry that fails verification is listed with its
/// index length and classified by key alone (usually `"unknown"`).
///
/// # Errors
///
/// `"failed to open pack <path>: …"` when `bytes` is not a valid
/// v1 pack (the read itself is the caller's `failed to read`
/// error, mirroring the other dispatch arms).
fn pack_inspect_summary(path: &Path, bytes: &[u8]) -> Result<InspectSummary, String> {
    let reader = dabi_assets::PackReader::open(bytes)
        .map_err(|error| format!("failed to open pack {}: {error}", path.display()))?;
    let known_manifest_keys: Vec<String> = [ExportTarget::Desktop, ExportTarget::Mobile]
        .iter()
        .map(|target| export_manifest_key(*target).as_str().to_owned())
        .collect();
    // Payloads in index order; a checksum failure reads as `None`
    // (the entry is still listed, classified by key alone).
    let mut payloads: Vec<Option<&[u8]>> = Vec::with_capacity(reader.len());
    for entry in reader.entries() {
        let payload = dabi_assets::CookKey::from_hex(&entry.key)
            .ok()
            .and_then(|key| reader.get(&key).ok())
            .flatten();
        payloads.push(payload);
    }
    let manifest = payloads
        .iter()
        .flatten()
        .find_map(|payload| parse_pack_manifest(payload));
    let manifest_present = manifest.is_some()
        || reader
            .entries()
            .iter()
            .any(|entry| known_manifest_keys.iter().any(|known| known == &entry.key));
    let detail: Vec<PackEntryInfo> = reader
        .entries()
        .iter()
        .zip(payloads.iter())
        .map(|(entry, payload)| PackEntryInfo {
            key: entry.key.clone(),
            bytes: usize::try_from(entry.length).unwrap_or(usize::MAX),
            kind: classify_pack_entry(
                &entry.key,
                *payload,
                manifest.as_ref(),
                &known_manifest_keys,
            ),
        })
        .collect();
    Ok(InspectSummary {
        path: path.display().to_string(),
        format: "dabipak".to_owned(),
        meshes: 0,
        nodes: 0,
        vertices: 0,
        triangles: 0,
        materials: 0,
        textures: 0,
        animations: 0,
        skins: 0,
        audios: 0,
        audio_sample_rate: None,
        audio_channels: None,
        audio_duration_secs: None,
        pack_entries: reader.len(),
        pack_total_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
        pack_scene_key: manifest.as_ref().map(|info| info.scene_key.clone()),
        pack_project: manifest.as_ref().and_then(|info| info.project.clone()),
        pack_target: manifest.as_ref().and_then(|info| info.target.clone()),
        pack_manifest_present: manifest_present,
        pack_entries_detail: detail,
        diagnostics: Vec::new(),
    })
}

/// Imports the asset at `path` and summarizes the canonical result.
///
/// Dispatch is by lowercased extension: `glb` reads the file bytes and
/// calls `dabi_import::import_glb`; `gltf` calls
/// `dabi_import::import_gltf(path)`; `fbx` reads bytes and calls
/// `dabi_import::import_fbx`; `obj` reads the text and calls
/// `dabi_import::import_obj`; `usda` reads the bytes and calls
/// `dabi_import::import_usd` (USD ASCII subset; binary USD is rejected
/// with a typed error); `wav` reads the bytes and calls
/// `dabi_import::import_wav`, summarizing the single clip
/// (`format: "wav"`, mesh counts `0`, `audios: 1` plus the header
/// `audio_*` fields, no diagnostics — header-only validation, see
/// `dabi_import::import_wav`). For `obj`, the sibling `<stem>.mtl` file
/// beside the OBJ is read and passed as the MTL text when it exists;
/// otherwise `None` is passed. The OBJ `mtllib` line is *not* parsed
/// (our OBJ importer takes an explicit `mtl_text`), so a differently
/// named MTL referenced only from `mtllib` is not picked up — that is
/// the documented sibling-file heuristic for this slice. A
/// `dabipak` extension instead reads the bytes and lists the pack
/// through `dabi_assets::PackReader::open` (no import/decode; see
/// `pack_inspect_summary` there for the manifest-discovery scan and
/// `classify_pack_entry` for the entry-kind rules): the summary
/// carries `format: "dabipak"`, zero import counts, the `pack_*`
/// fields, and the full per-entry listing.
///
/// # Errors
///
/// Returns an `Err` string naming the path when the file cannot be
/// read (`"failed to read <path>: …"`), when the importer rejects
/// the file (`"failed to import <path>: …"`), when a pack cannot be
/// opened (`"failed to open pack <path>: …"`), or when the extension
/// is unsupported (`"unsupported inspect format: ..."`). Note that
/// `.dabiscene` / `.dabiproject` inspection is not supported in this
/// slice and reports the unsupported-format error.
#[allow(clippy::too_many_lines)] // inspect dispatch reads top-to-bottom in one place
pub fn run_inspect(path: &Path) -> Result<InspectSummary, String> {
    let format = path
        .extension()
        .map_or_default(|extension| extension.to_string_lossy().to_lowercase());
    if format == "dabipak" {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        return pack_inspect_summary(path, &bytes);
    }
    if format == "wav" {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        let audio = dabi_import::import_wav(&bytes)
            .map_err(|error| format!("failed to import {}: {error}", path.display()))?;
        return Ok(InspectSummary {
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
            pack_entries: 0,
            pack_total_bytes: 0,
            pack_scene_key: None,
            pack_project: None,
            pack_target: None,
            pack_manifest_present: false,
            pack_entries_detail: Vec::new(),
            diagnostics: Vec::new(),
        });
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
            // Sibling-MTL heuristic: `<stem>.mtl` beside the OBJ, if it
            // exists, is passed explicitly (no `mtllib` parsing; see docs).
            let mtl_text = if path.file_stem().is_some() {
                let mtl_path = path.with_extension("mtl");
                if mtl_path.is_file() {
                    Some(std::fs::read_to_string(&mtl_path).map_err(|error| {
                        format!("failed to read {}: {error}", mtl_path.display())
                    })?)
                } else {
                    None
                }
            } else {
                None
            };
            dabi_import::import_obj(&obj_text, mtl_text.as_deref())
        }
        "usda" => {
            // USD ASCII (text) only; binary USD/.usdc returns the typed
            // "unsupported binary USD" importer error (see dabi_import::usd).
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
        "" => {
            return Err(format!(
                "unsupported inspect format: {} (no extension)",
                path.display()
            ));
        }
        other => return Err(format!("unsupported inspect format: {other}")),
    }
    .map_err(|error| format!("failed to import {}: {error}", path.display()))?;

    let scene = &outcome.scene;
    Ok(InspectSummary {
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
        pack_entries: 0,
        pack_total_bytes: 0,
        pack_scene_key: None,
        pack_project: None,
        pack_target: None,
        pack_manifest_present: false,
        pack_entries_detail: Vec::new(),
        diagnostics: outcome.report.diagnostics,
    })
}

/// Summary of one successful [`run_import`]: the asset and target
/// project, the written scene path and its on-disk size, the
/// canonical counts (mesh/node/vertex/triangle counts from
/// `dabi_import`'s `ImportReport`; material/texture/animation/
/// skin/audio counts from the canonical scene, mirroring
/// [`InspectSummary`] field naming), and the importer diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportSummary {
    /// Imported asset path, as displayed (lossy).
    pub asset: String,
    /// Lowercased format/extension (`"glb"`, `"gltf"`, `"fbx"`,
    /// `"obj"`, `"usda"`, `"stl"`, `"ply"`, `"xyz"`).
    pub format: String,
    /// Project name from the `.dabiproject` manifest.
    pub project: String,
    /// Written canonical scene path, as displayed (lossy).
    pub written_scene: String,
    /// On-disk size of the written scene file in bytes.
    pub bytes: u64,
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
    /// Number of canonical audio clips.
    pub audios: usize,
    /// Importer diagnostics (lossy/unsupported-feature notes).
    pub diagnostics: Vec<String>,
}

impl ImportSummary {
    /// Pretty-printed JSON form (the `import --json` output).
    ///
    /// Serialization of this plain-data struct cannot fail in
    /// practice; the fallback keeps the CLI panic-free regardless.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Human-readable rendering of an [`ImportSummary`]: one
/// `key: value` line per field (mirrors [`render_inspect_human`]),
/// then one `diagnostic: ...` line per importer diagnostic.
#[must_use]
pub fn render_import_human(summary: &ImportSummary) -> String {
    let mut lines = vec![
        format!("asset: {}", summary.asset),
        format!("format: {}", summary.format),
        format!("project: {}", summary.project),
        format!("written_scene: {}", summary.written_scene),
        format!("bytes: {}", summary.bytes),
        format!("meshes: {}", summary.meshes),
        format!("nodes: {}", summary.nodes),
        format!("vertices: {}", summary.vertices),
        format!("triangles: {}", summary.triangles),
        format!("materials: {}", summary.materials),
        format!("textures: {}", summary.textures),
        format!("animations: {}", summary.animations),
        format!("skins: {}", summary.skins),
        format!("audios: {}", summary.audios),
    ];
    for diagnostic in &summary.diagnostics {
        lines.push(format!("diagnostic: {diagnostic}"));
    }
    lines.join("\n")
}

/// Imports one asset with the exact dispatch of [`run_inspect`]'s
/// mesh arms (see there for the per-format rules, including the
/// OBJ sibling-`<stem>.mtl` heuristic): `glb`/`fbx`/`stl`/`usda`
/// read bytes, `gltf` hands the path to `dabi_import::import_gltf`,
/// `obj`/`ply`/`xyz` read text. The binary-USD extensions `usd`,
/// `usdc`, and `usdz` are also dispatched to `dabi_import::import_usd`
/// (unlike `inspect`'s unsupported-format rejection): a text `#usda`
/// payload under one of those extensions imports, and binary USD
/// (e.g. a `PXR-USDC` crate) propagates the importer's typed error.
/// `wav` never reaches this helper ([`run_import`] rejects it: a
/// WAV has no canonical scene; inspect its header with `inspect`).
fn import_outcome_for(asset: &Path, format: &str) -> Result<dabi_import::ImportOutcome, String> {
    match format {
        "glb" => {
            let bytes = std::fs::read(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            dabi_import::import_glb(&bytes)
        }
        "gltf" => dabi_import::import_gltf(asset),
        "fbx" => {
            let bytes = std::fs::read(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            dabi_import::import_fbx(&bytes)
        }
        "obj" => {
            let obj_text = std::fs::read_to_string(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            // Sibling-MTL heuristic (mirrors run_inspect): `<stem>.mtl`
            // beside the OBJ, if it exists, is passed explicitly.
            let mtl_text = if asset.file_stem().is_some() {
                let mtl_path = asset.with_extension("mtl");
                if mtl_path.is_file() {
                    Some(std::fs::read_to_string(&mtl_path).map_err(|error| {
                        format!("failed to read {}: {error}", mtl_path.display())
                    })?)
                } else {
                    None
                }
            } else {
                None
            };
            dabi_import::import_obj(&obj_text, mtl_text.as_deref())
        }
        "usda" | "usd" | "usdc" | "usdz" => {
            // USD ASCII (text) only; binary USD returns the typed
            // "unsupported binary USD" importer error (see dabi_import::usd).
            let bytes = std::fs::read(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            dabi_import::import_usd(&bytes)
        }
        "stl" => {
            let bytes = std::fs::read(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            dabi_import::import_stl(&bytes)
        }
        "ply" => {
            let ply_text = std::fs::read_to_string(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            dabi_import::import_ply(&ply_text)
        }
        "xyz" => {
            let xyz_text = std::fs::read_to_string(asset)
                .map_err(|error| format!("failed to read {}: {error}", asset.display()))?;
            dabi_import::import_xyz(&xyz_text)
        }
        "" => {
            return Err(format!(
                "unsupported import format: {} (no extension)",
                asset.display()
            ));
        }
        other => return Err(format!("unsupported import format: {other}")),
    }
    .map_err(|error| format!("failed to import {}: {error}", asset.display()))
}

/// Resolves the destination scene path for [`run_import`]:
///
/// * `out_scene = Some(rel)`: `rel` must be a non-empty relative
///   path naming a file, joined under `<project>/scenes/`. Absolute
///   paths and any `..` component (parent escape) are rejected;
///   `.` components are inert. Validation is lexical over path
///   components (a symlinked directory inside `scenes/` pointing
///   outside is not chased — this CLI does not resolve symlinks).
/// * `out_scene = None`: `<project>/scenes/<stem>.dabiscene` where
///   `stem` is the asset's [`Path::file_stem`] (lossy, verbatim —
///   no sanitizing beyond the file name itself, which cannot
///   contain a separator); an asset with no usable stem is an error.
fn import_scene_target(
    project: &Path,
    asset: &Path,
    out_scene: Option<&Path>,
) -> Result<PathBuf, String> {
    let scenes_dir = project.join("scenes");
    if let Some(rel) = out_scene {
        if rel.as_os_str().is_empty() {
            return Err("--out-scene must not be empty".to_owned());
        }
        if rel.is_absolute() {
            return Err(format!(
                "--out-scene must be a relative path under scenes/: {}",
                rel.display()
            ));
        }
        let mut has_normal = false;
        for component in rel.components() {
            match component {
                Component::Normal(_) => has_normal = true,
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!(
                        "--out-scene must not escape the project scenes directory: {}",
                        rel.display()
                    ));
                }
            }
        }
        if !has_normal {
            return Err(format!(
                "--out-scene must name a scene file under scenes/: {}",
                rel.display()
            ));
        }
        return Ok(scenes_dir.join(rel));
    }
    let stem = asset
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty() && name != "." && name != "..");
    let Some(stem) = stem else {
        return Err(format!(
            "cannot derive scene name from asset path {}: missing file stem",
            asset.display()
        ));
    };
    Ok(scenes_dir.join(format!("{stem}.dabiscene")))
}

/// Imports one asset file into the project at `project` as a
/// canonical `.dabiscene` and returns its [`ImportSummary`].
///
/// Contract:
///
/// * **Project**: `project` must contain a loadable `.dabiproject`
///   manifest (`dabi_scene::load_project_manifest`); otherwise an
///   `Err` naming the project path (mirroring `run_export`).
/// * **Formats**: dispatched by lowercased extension exactly like
///   [`run_inspect`]'s mesh arms (`glb`, `gltf`, `fbx`, `obj` with
///   the sibling-MTL heuristic, `usda`, `stl`, `ply`, `xyz`), plus
///   `usd`/`usdc`/`usdz` routed to `dabi_import::import_usd` so
///   binary USD propagates the importer's typed error (a text
///   `#usda` payload under those extensions imports). `wav` is
///   **rejected** (`audio import into scene not supported by dabi
///   import: …`): a WAV clip has no canonical scene — use
///   `dabi inspect` for its header summary. `.dabipak` and any
///   other extension are unsupported here.
/// * **Layout**: the canonical scene envelope
///   (`dabi_scene_types::SceneFile::new`, terrain `None`) is written
///   under `<project>/scenes/`: by default to
///   `<project>/scenes/<asset file stem>.dabiscene`, or to
///   `--out-scene <relative/path>` joined under `scenes/` (absolute
///   paths and `..` escapes rejected; see `import_scene_target`).
///   Missing parent directories under `scenes/` are created.
/// * **Overwrite**: if the destination exists and `force` is false,
///   this is an `Err` refusing to overwrite (checked before the
///   import runs; nothing is written). With `force`, the atomic
///   `dabi_scene::save_scene_file` replace applies (an existing
///   destination survives any failure before the rename).
/// * **Self-check**: after writing, the scene is reloaded with
///   `dabi_scene::load_scene_file_envelope` and its mesh count must
///   match the import outcome's report count, or this is an `Err`
///   (internal consistency guard; the written file is left in place
///   for inspection in that impossible-in-practice case).
///
/// # Errors
///
/// `Err` strings naming the failing stage: manifest load, the
/// `wav` rejection, destination resolution (traversal/collision),
/// asset read/import, parent-directory creation, scene save,
/// reload, the mesh-count self-check, or stat of the written file.
pub fn run_import(
    asset: &Path,
    project: &Path,
    out_scene: Option<&Path>,
    force: bool,
) -> Result<ImportSummary, String> {
    let (manifest, _start_path) = dabi_scene::load_project_manifest(project)
        .map_err(|error| format!("load project manifest in {}: {error}", project.display()))?;
    let format = asset
        .extension()
        .map_or_default(|extension| extension.to_string_lossy().to_lowercase());
    if format == "wav" {
        return Err(format!(
            "audio import into scene not supported by dabi import: {} \
             (wav has no canonical scene; use `dabi inspect {}` for the wav header summary)",
            asset.display(),
            asset.display()
        ));
    }
    let target = import_scene_target(project, asset, out_scene)?;
    if target.exists() && !force {
        return Err(format!(
            "refusing to overwrite existing scene {} (pass --force to overwrite)",
            target.display()
        ));
    }
    let outcome = import_outcome_for(asset, &format)?;
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create directory {}: {error}", parent.display()))?;
    }
    let envelope = dabi_scene_types::SceneFile::new(outcome.scene.clone());
    dabi_scene::save_scene_file(&target, &envelope)
        .map_err(|error| format!("failed to save {}: {error}", target.display()))?;
    let reloaded = dabi_scene::load_scene_file_envelope(&target)
        .map_err(|error| format!("reload written scene {}: {error}", target.display()))?;
    if reloaded.scene.mesh_count() != outcome.report.mesh_count {
        return Err(format!(
            "written scene {} mesh count {} does not match imported mesh count {} \
             (internal consistency check failed)",
            target.display(),
            reloaded.scene.mesh_count(),
            outcome.report.mesh_count
        ));
    }
    let bytes = std::fs::metadata(&target)
        .map(|metadata| metadata.len())
        .map_err(|error| format!("failed to stat written scene {}: {error}", target.display()))?;
    let scene = &outcome.scene;
    Ok(ImportSummary {
        asset: asset.display().to_string(),
        format,
        project: manifest.name,
        written_scene: target.display().to_string(),
        bytes,
        meshes: outcome.report.mesh_count,
        nodes: outcome.report.node_count,
        vertices: outcome.report.vertex_count,
        triangles: outcome.report.triangle_count,
        materials: scene.material_count(),
        textures: scene.texture_count(),
        animations: scene.animation_count(),
        skins: scene.skin_count(),
        audios: scene.audio_count(),
        diagnostics: outcome.report.diagnostics,
    })
}

/// Project name for a `new` target directory: the directory's
/// `file_name`, or `"dabi_project"` when it has none (e.g. `/`, `.`).
#[must_use]
pub fn project_name_for_dir(dir: &Path) -> String {
    dir.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty() && name != "." && name != "..")
        .unwrap_or_else(|| "dabi_project".to_owned())
}

/// Stable `--template` names for `dabi new`, in display order.
pub const PROJECT_TEMPLATE_NAMES: [&str; 4] = ["empty", "platformer", "action", "multiplayer"];

/// Starter-scene variant for `dabi new --template <name>` (v1
/// templates are starter-scene variants plus the unchanged v1
/// project manifest; they are project scaffolds, not copies of the
/// runnable samples).
///
/// There is deliberately **no `Mobile` variant**: mobile
/// differentiation in this engine is the export target / packaging
/// (`dabi export --target mobile` cooks ASTC textures), not scene
/// content, and the fixed v1 [`dabi_scene_types::ProjectManifest`]
/// has no mobile fields to set. A `mobile` template would be a
/// starter cube under a misleading name, so the parser rejects it
/// as an invalid `--template` value listing the valid names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProjectTemplate {
    /// `empty` (the default): [`starter_scene`] unchanged — one
    /// starter cube, no bodies, no extra nodes. A mesh-less scene
    /// would be refused by the runtime/editor ("no meshes"), so
    /// the starter cube is the honest empty minimum; scaffolding
    /// with `--template empty` is byte-identical to no flag.
    #[default]
    Empty,
    /// `platformer`: starter cube resting on a large thin ground
    /// cuboid plus two floating platform cuboids, each with a
    /// matching static cuboid body (see [`template_scene`]).
    Platformer,
    /// `action`: starter cube plus three scattered prop cubes, and
    /// the template implies the default terrain spec even without
    /// `--terrain` (see [`ProjectTemplate::implies_terrain`]).
    Action,
    /// `multiplayer`: starter cube plus four mesh-less
    /// `Spawn1`..`Spawn4` marker nodes at compass offsets. The
    /// runnable multiplayer demo remains the `arena_mp` sample;
    /// this template only seeds spawn markers.
    Multiplayer,
}

impl ProjectTemplate {
    /// Stable lowercase label (`"empty"` / `"platformer"` /
    /// `"action"` / `"multiplayer"`), used in CLI output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Platformer => "platformer",
            Self::Action => "action",
            Self::Multiplayer => "multiplayer",
        }
    }

    /// Parses a `--template` value. `None` for anything outside
    /// [`PROJECT_TEMPLATE_NAMES`] (including `"mobile"`; see the
    /// enum docs).
    fn parse(value: &str) -> Option<Self> {
        match value {
            "empty" => Some(Self::Empty),
            "platformer" => Some(Self::Platformer),
            "action" => Some(Self::Action),
            "multiplayer" => Some(Self::Multiplayer),
            _ => None,
        }
    }

    /// Whether this template carries the default terrain spec on
    /// its own, without `--terrain`. Only `action` does; see
    /// [`template_implies_terrain`].
    #[must_use]
    pub const fn implies_terrain(self) -> bool {
        matches!(self, Self::Action)
    }

    /// Terrain presence after combining this template with the
    /// `--terrain` flag: the flag ORs in for every template, and
    /// `action` forces it on.
    #[must_use]
    pub const fn effective_terrain(self, terrain_flag: bool) -> bool {
        terrain_flag || self.implies_terrain()
    }
}

/// Whether `template` carries the default terrain spec without
/// `--terrain` (only [`ProjectTemplate::Action`]).
#[must_use]
pub const fn template_implies_terrain(template: ProjectTemplate) -> bool {
    template.implies_terrain()
}

/// Options for [`run_new_opts`]: whether the starter scene also
/// carries a terrain spec (`--terrain`), and which starter-scene
/// variant (`--template`, default [`ProjectTemplate::Empty`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NewOptions {
    /// Write the starter scene with
    /// `terrain = Some(TerrainSpec::default())` (the render-default
    /// size 32 / resolution 32 / seed 1 / octaves 4 / amplitude 4,
    /// color `[0.4, 0.8, 0.3, 1.0]`, used verbatim) instead of
    /// `terrain = None`. The starter meshes are kept as-is either
    /// way; a runtime loading the scene expands the terrain after
    /// the scene meshes. Combined with `template` via
    /// [`NewOptions::effective_terrain`].
    pub terrain: bool,
    /// Starter-scene variant (see [`template_scene`]). The default
    /// ([`ProjectTemplate::Empty`]) keeps today's scaffold bytes.
    pub template: ProjectTemplate,
}

impl NewOptions {
    /// Effective terrain presence for the scaffolded envelope:
    /// `terrain || template.implies_terrain()` (so `action` always
    /// carries the default terrain spec, and `--terrain` ORs into
    /// every other template).
    #[must_use]
    pub const fn effective_terrain(&self) -> bool {
        self.template.effective_terrain(self.terrain)
    }
}

/// Creates a new minimal Dabi project in `dir` and returns `dir`.
/// Convenience form delegating to [`run_new_opts`] with default
/// options (no terrain).
///
/// # Errors
///
/// As [`run_new_opts`].
pub fn run_new(dir: &Path) -> Result<PathBuf, String> {
    run_new_opts(dir, &NewOptions::default())
}

/// Creates a new minimal Dabi project in `dir` (with `opts`) and
/// returns `dir`.
///
/// * If `dir` exists and is a non-empty directory (or exists and is
///   not a directory), this is an error; an existing *empty*
///   directory is reused. A missing `dir` is created with all parents.
/// * The project name is `dir`'s `file_name` (see
///   [`project_name_for_dir`]).
/// * Writes `<dir>/<name>.dabiproject`: pretty JSON with the v1
///   manifest shape
///   `{"name": name, "format_version": 1, "engine_version": "0.1.0", "start_scene": "scenes/main.dabiscene"}`
///   (no timestamps; the content is deterministic), serialized from
///   the canonical [`dabi_scene_types::ProjectManifest`] struct
///   that `dabi_scene::load_project_manifest` (and `run_export`)
///   read back. No README is written and the manifest schema is
///   unchanged by `opts` (there is no description field to extend).
/// * Creates `scenes/` and writes `scenes/main.dabiscene` with
///   `dabi_scene::save_scene_file` for
///   `template_scene(opts.template)` ([`ProjectTemplate::Empty`]
///   is exactly [`starter_scene`]). Terrain presence follows
///   [`NewOptions::effective_terrain`]: `--terrain` ORs into every
///   template, and `action` implies it, so the matrix is
///   empty/platformer/multiplayer off without the flag and on with
///   it, action always on. With effective terrain the envelope
///   carries `terrain = Some(TerrainSpec::default())` verbatim;
///   without it `terrain` stays `None`. The default (empty, no
///   terrain) bytes are identical to the pre-option output:
///   `dabi_scene::save_scene` is itself `save_scene_file` over
///   `SceneFile::new(scene)`, and a `None` terrain is skipped
///   during serialization. `--template empty` therefore produces
///   byte-identical output to no flag at all.
///
/// # Errors
///
/// `"target directory exists and is not empty"` when the target is a
/// non-empty directory; otherwise an `Err` string naming the path
/// for read/create/write failures.
pub fn run_new_opts(dir: &Path, opts: &NewOptions) -> Result<PathBuf, String> {
    if dir.exists() {
        if !dir.is_dir() {
            return Err(format!(
                "target path exists and is not a directory: {}",
                dir.display()
            ));
        }
        let mut entries = std::fs::read_dir(dir)
            .map_err(|error| format!("failed to read {}: {error}", dir.display()))?;
        if entries.next().is_some() {
            return Err("target directory exists and is not empty".to_owned());
        }
    } else {
        std::fs::create_dir_all(dir)
            .map_err(|error| format!("failed to create directory {}: {error}", dir.display()))?;
    }

    let name = project_name_for_dir(dir);
    let manifest = dabi_scene_types::ProjectManifest {
        name: name.clone(),
        format_version: dabi_scene_types::PROJECT_FORMAT_VERSION,
        engine_version: "0.1.0".to_owned(),
        start_scene: "scenes/main.dabiscene".to_owned(),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|error| format!("failed to serialize project manifest: {error}"))?;
    let manifest_path = dir.join(format!("{name}.dabiproject"));
    std::fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|error| format!("failed to write {}: {error}", manifest_path.display()))?;

    let scenes_dir = dir.join("scenes");
    std::fs::create_dir_all(&scenes_dir).map_err(|error| {
        format!(
            "failed to create directory {}: {error}",
            scenes_dir.display()
        )
    })?;
    let scene_path = scenes_dir.join("main.dabiscene");
    // Envelope-aware write for every mode: with the empty template
    // and no terrain this is exactly what the old envelope-blind
    // `save_scene` did (`save_scene` is `save_scene_file` over
    // `SceneFile::new`), so the default scaffold stays
    // byte-identical; with effective terrain (`--terrain`, or the
    // terrain-implying action template) the envelope carries the
    // default spec verbatim alongside the template meshes.
    let mut envelope = dabi_scene_types::SceneFile::new(template_scene(opts.template));
    if opts.effective_terrain() {
        envelope.terrain = Some(dabi_scene_types::TerrainSpec::default());
    }
    dabi_scene::save_scene_file(&scene_path, &envelope)
        .map_err(|error| format!("failed to save {}: {error}", scene_path.display()))?;

    Ok(dir.to_path_buf())
}

/// Human-readable one-line summary of a successful `dabi new`
/// (mirrors the binary's historical line): the created directory,
/// its manifest, and the starter scene, plus a terrain note when
/// `terrain` was requested. This is the empty-template form; see
/// [`render_new_human_with_template`].
#[must_use]
pub fn render_new_human(created: &Path, terrain: bool) -> String {
    render_new_human_with_template(created, terrain, ProjectTemplate::Empty)
}

/// Like [`render_new_human`], with a template note for non-default
/// templates. `terrain` is the *effective* terrain presence (see
/// [`NewOptions::effective_terrain`], so an `action` scaffold
/// without `--terrain` still reports its implied terrain). The
/// historical line is unchanged for the empty template: a
/// `, template: <name>` note appears only when `template` is not
/// [`ProjectTemplate::Empty`], before any terrain note.
#[must_use]
pub fn render_new_human_with_template(
    created: &Path,
    terrain: bool,
    template: ProjectTemplate,
) -> String {
    let template_note = if template == ProjectTemplate::Empty {
        String::new()
    } else {
        format!(", template: {}", template.as_str())
    };
    let terrain_note = if terrain {
        ", terrain: default TerrainSpec"
    } else {
        ""
    };
    format!(
        "created project {} ({}.dabiproject, scenes/main.dabiscene{template_note}{terrain_note})",
        created.display(),
        project_name_for_dir(created)
    )
}

/// Starter scene for `dabi new`: one unit cube mesh + its node, so a fresh
/// project opens with visible content in the editor/runtime (an empty scene
/// would fail the editor's mesh requirement). Bounds are ±0.5 m.
pub fn starter_scene() -> dabi_asset_types::CanonicalScene {
    use dabi_asset_types::{MeshData, NodeData};
    // (face normal, 4 corners CCW seen from outside, half-extent 0.5)
    let h = 0.5f32;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [[h, -h, -h], [h, h, -h], [h, h, h], [h, -h, h]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-h, -h, h], [-h, h, h], [-h, h, -h], [-h, -h, -h]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-h, h, -h], [-h, h, h], [h, h, h], [h, h, -h]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-h, -h, h], [-h, -h, -h], [h, -h, -h], [h, -h, h]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
        ),
        (
            [0.0, 0.0, -1.0],
            [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (face_index, (normal, corners)) in faces.iter().enumerate() {
        // face_index < 6 by construction (fixed array), cast cannot truncate.
        #[allow(clippy::cast_possible_truncation)]
        let base = (face_index * 4) as u32;
        positions.extend(corners.iter().copied());
        normals.extend(std::iter::repeat_n(*normal, 4));
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    let mesh = MeshData {
        name: "StarterCube".to_owned(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    };
    let node = NodeData {
        name: "StarterCube".to_owned(),
        mesh: Some(0),
        ..NodeData::default()
    };
    dabi_asset_types::CanonicalScene {
        prefabs: Vec::new(),
        name: "main".to_owned(),
        nodes: vec![node],
        meshes: vec![mesh],
        materials: Vec::new(),
        textures: Vec::new(),
        animations: Vec::new(),
        skins: Vec::new(),
        audios: Vec::new(),
        bodies: Vec::new(),
    }
}

/// Axis-aligned cuboid mesh centred on the origin with the given
/// half-extents (24 verts, outward face normals, outward winding —
/// the [`starter_scene`] face pattern scaled per axis). Placement
/// is the referencing node's translation, so a node's world bounds
/// are `translation ± half_extents` and a matching
/// [`dabi_asset_types::ShapeData::Cuboid`] body uses the same half
/// extents at the node origin.
fn cuboid_mesh(name: &str, half_extents: [f32; 3]) -> dabi_asset_types::MeshData {
    use dabi_asset_types::MeshData;
    // (face normal, 4 corner signs CCW seen from outside — the
    // starter-cube pattern, here as signs scaled by half_extents)
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
                [1.0, -1.0, 1.0],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, -1.0],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-1.0, -1.0, 1.0],
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
            ],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        // Vertex count fits u32 by construction (24 verts).
        #[allow(clippy::cast_possible_truncation)]
        let base = positions.len() as u32;
        for sign in corners {
            positions.push([
                sign[0] * half_extents[0],
                sign[1] * half_extents[1],
                sign[2] * half_extents[2],
            ]);
            normals.push(normal);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    MeshData {
        name: name.to_owned(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

/// Scene for a [`ProjectTemplate`]: [`starter_scene`] mutated per
/// template. Every variant keeps at least the starter mesh, so
/// every scaffolded scene is loadable by the editor/runtime mesh
/// requirement; terrain is an envelope field (see
/// [`NewOptions::effective_terrain`]), never part of this scene.
///
/// * `Empty`: [`starter_scene`] unchanged (1 mesh, 1 node, no
///   bodies) — byte-identical to the no-flag scaffold.
/// * `Platformer`: starter cube (resting on the ground: its bottom
///   at `y = -0.5` meets the ground top) plus a `Ground` cuboid
///   (half `[8, 0.5, 4]` at `[0, -1, 0]`) and `Platform1` /
///   `Platform2` cuboids (half `[1.5, 0.25, 1]` at
///   `[-3, 1.5, -2]` / `[3, 2.5, 2]`): 4 meshes, 4 nodes, and one
///   static cuboid body per added mesh with matching half extents
///   (the runtime/editor physics build uses bodies, so platforms
///   without bodies would silently not collide).
/// * `Action`: starter cube plus `PropCube1`..`PropCube3` unit
///   cuboids (half `[0.5, 0.5, 0.5]`) at `[3, 0.5, -2]`,
///   `[-4, 0.5, 1]`, `[0, 0.5, 5]`: 4 meshes, 4 nodes, no bodies.
///   Terrain is implied at the envelope level, not here.
/// * `Multiplayer`: starter cube plus mesh-less `Spawn1`..`Spawn4`
///   nodes at `[0, 0, -6]`, `[6, 0, 0]`, `[0, 0, 6]`, `[-6, 0, 0]`:
///   1 mesh, 5 nodes, no bodies.
#[must_use]
pub fn template_scene(template: ProjectTemplate) -> dabi_asset_types::CanonicalScene {
    use dabi_asset_types::{BodyDef, BodyKindData, NodeData, ShapeData};
    let mut scene = starter_scene();
    // Appends one cuboid mesh + its node (and optionally its static
    // body); returns nothing — indices stay implicit in push order.
    let push_cuboid = |scene: &mut dabi_asset_types::CanonicalScene,
                       name: &str,
                       half_extents: [f32; 3],
                       translation: [f32; 3],
                       with_body: bool| {
        let mesh_index = scene.meshes.len();
        let node_index = scene.nodes.len();
        scene.meshes.push(cuboid_mesh(name, half_extents));
        scene.nodes.push(NodeData {
            name: name.to_owned(),
            translation,
            mesh: Some(mesh_index),
            ..NodeData::default()
        });
        if with_body {
            scene.bodies.push(BodyDef {
                node: node_index,
                kind: BodyKindData::Static,
                shape: ShapeData::Cuboid { half_extents },
                ccd: false,
            });
        }
    };
    match template {
        ProjectTemplate::Empty => {}
        ProjectTemplate::Platformer => {
            push_cuboid(
                &mut scene,
                "Ground",
                [8.0, 0.5, 4.0],
                [0.0, -1.0, 0.0],
                true,
            );
            push_cuboid(
                &mut scene,
                "Platform1",
                [1.5, 0.25, 1.0],
                [-3.0, 1.5, -2.0],
                true,
            );
            push_cuboid(
                &mut scene,
                "Platform2",
                [1.5, 0.25, 1.0],
                [3.0, 2.5, 2.0],
                true,
            );
        }
        ProjectTemplate::Action => {
            push_cuboid(
                &mut scene,
                "PropCube1",
                [0.5, 0.5, 0.5],
                [3.0, 0.5, -2.0],
                false,
            );
            push_cuboid(
                &mut scene,
                "PropCube2",
                [0.5, 0.5, 0.5],
                [-4.0, 0.5, 1.0],
                false,
            );
            push_cuboid(
                &mut scene,
                "PropCube3",
                [0.5, 0.5, 0.5],
                [0.0, 0.5, 5.0],
                false,
            );
        }
        ProjectTemplate::Multiplayer => {
            for (name, translation) in [
                ("Spawn1", [0.0, 0.0, -6.0]),
                ("Spawn2", [6.0, 0.0, 0.0]),
                ("Spawn3", [0.0, 0.0, 6.0]),
                ("Spawn4", [-6.0, 0.0, 0.0]),
            ] {
                scene.nodes.push(NodeData {
                    name: name.to_owned(),
                    translation,
                    mesh: None,
                    ..NodeData::default()
                });
            }
        }
    }
    scene
}

/// Cook target for [`run_export`] (`--target desktop|mobile`).
///
/// `Desktop` cooks embedded textures as BC7; `Mobile` cooks them as
/// ASTC 4x4. The target string (`"desktop"`/`"mobile"`) is folded
/// into every pack entry key, so the two bundles never collide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportTarget {
    /// Desktop target (BC7 textures). The default.
    #[default]
    Desktop,
    /// Mobile target (ASTC 4x4 textures).
    Mobile,
}

impl ExportTarget {
    /// Stable lowercase label (`"desktop"` / `"mobile"`), used in
    /// key computation, `export.json`, and CLI output.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Desktop => "desktop",
            Self::Mobile => "mobile",
        }
    }

    /// Parses a `--target` value (`"desktop"` / `"mobile"`).
    fn parse(value: &str) -> Option<Self> {
        match value {
            "desktop" => Some(Self::Desktop),
            "mobile" => Some(Self::Mobile),
            _ => None,
        }
    }

    /// The `dabi_cook` target this export cooks for.
    const fn cook_target(self) -> dabi_cook::CookTarget {
        match self {
            Self::Desktop => dabi_cook::CookTarget::Desktop,
            Self::Mobile => dabi_cook::CookTarget::Mobile,
        }
    }

    /// The texture compression this export requests.
    const fn compression(self) -> dabi_cook::Compression {
        match self {
            Self::Desktop => dabi_cook::Compression::Bc7,
            Self::Mobile => dabi_cook::Compression::Astc4x4,
        }
    }
}

impl fmt::Display for ExportTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `export.json` format version written by [`run_export`] (both as
/// the manifest pack entry and as the plaintext sibling file).
pub const EXPORT_FORMAT_VERSION: u32 = 1;

/// Importer id folded into every export pack-entry key.
const EXPORT_IMPORTER_ID: &str = "dabi_export";
/// Importer version folded into every export pack-entry key.
const EXPORT_IMPORTER_VERSION: &str = "1";
/// Source bytes hashed (with the target) for the `export.json`
/// manifest entry key.
const EXPORT_MANIFEST_SOURCE: &[u8] = b"dabi-export-manifest";

/// Cook settings for one export: target compression (BC7 on
/// desktop, ASTC 4x4 on mobile) over the `dabi_cook` defaults
/// (mipmaps on, 4096 cap, Balanced effort, Medium ASTC preset).
fn export_cook_settings(target: ExportTarget) -> dabi_cook::CookSettings {
    dabi_cook::CookSettings {
        compression: target.compression(),
        ..dabi_cook::CookSettings::default()
    }
}

/// Deterministic settings string folded into the scene entry key:
/// `format!("target={};compression={}", target, compression)`,
/// e.g. `"target=desktop;compression=bc7"` or
/// `"target=mobile;compression=astc4x4"`. Documented builder: the
/// string depends only on the export target, so re-exporting the
/// same scene for the same target reproduces the same scene key.
fn export_scene_settings_string(target: ExportTarget, settings: dabi_cook::CookSettings) -> String {
    format!(
        "target={};compression={}",
        target.as_str(),
        settings.compression.as_str()
    )
}

/// Cook key of the `export.json` manifest entry:
/// `CookKey::compute(b"dabi-export-manifest", "dabi_export", "1", "", 1, target)`.
/// The empty settings string and fixed source bytes make the key
/// depend only on the target, so readers can locate the manifest
/// entry without scanning (the runtime scene scan does not rely
/// on this — it tries every entry).
fn export_manifest_key(target: ExportTarget) -> dabi_assets::CookKey {
    dabi_assets::CookKey::compute(
        EXPORT_MANIFEST_SOURCE,
        EXPORT_IMPORTER_ID,
        EXPORT_IMPORTER_VERSION,
        "",
        1,
        target.as_str(),
    )
}

/// Passthrough pack entries for a scene's embedded audio clips
/// plus their `export.json` records (see
/// [`export_audio_passthrough_entries`]).
struct AudioPassthrough {
    entries: Vec<(dabi_assets::CookKey, Vec<u8>)>,
    records: Vec<serde_json::Value>,
}

/// Builds the passthrough entries for a scene's embedded audio
/// clips (ADR-0011 Decision 5): bytes verbatim under the
/// `dabi_audio_passthrough` key scheme documented on
/// [`run_export`]. An external clip is an error, so callers fail
/// before writing anything.
fn export_audio_passthrough_entries(
    scene: &dabi_asset_types::CanonicalScene,
    target: ExportTarget,
) -> Result<AudioPassthrough, String> {
    let mut entries = Vec::new();
    let mut records = Vec::new();
    for (index, audio) in scene.audios.iter().enumerate() {
        let bytes = match &audio.source {
            dabi_asset_types::AudioSource::Embedded { bytes, mime: _ } => bytes,
            dabi_asset_types::AudioSource::External { relative_path } => {
                return Err(format!(
                    "external audio not cookable: {relative_path} (audio {index})"
                ));
            }
        };
        let key = dabi_assets::CookKey::compute(
            bytes,
            "dabi_audio_passthrough",
            "1",
            "format=source",
            1,
            target.as_str(),
        );
        records.push(serde_json::json!({
            "key": key.as_str(),
            "source_index": index,
            "bytes": bytes.len(),
        }));
        entries.push((key, bytes.clone()));
    }
    Ok(AudioPassthrough { entries, records })
}

/// File name of the runtime player binary (`dabi_runtime`, the
/// binary built by `crates/dabi_runtime`).
pub const RUNTIME_BINARY_NAME: &str = "dabi_runtime";

/// Candidate runtime-binary paths for a bundle export, in the order
/// they are tried after the explicit `--runtime-bin` path and
/// `$DABI_RUNTIME_BIN`:
///
/// 1. `<hint>/target/release/dabi_runtime` (plus the
///    `dabi_runtime.exe` variant of the same path under
///    `#[cfg(windows)]`),
/// 2. `<hint>/target/debug/dabi_runtime` (plus its `.exe` variant
///    under `#[cfg(windows)]`),
/// 3. the bare name `dabi_runtime` (plus `dabi_runtime.exe` under
///    `#[cfg(windows)]`). The bare name is a cwd-relative candidate
///    only: it is selected only when the injected/production exists
///    check (`is_file` in [`locate_runtime_binary`]) succeeds for
///    that relative path. No `$PATH` search is performed in this
///    slice, because a bare name cannot be reliably exists-checked
///    without resolving it against `$PATH`.
///
/// With no workspace hint, only the bare-name candidate(s) remain.
#[must_use]
pub fn runtime_binary_candidates(workspace_root_hint: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(hint) = workspace_root_hint {
        candidates.push(hint.join("target/release").join(RUNTIME_BINARY_NAME));
        #[cfg(windows)]
        candidates.push(hint.join("target/release/dabi_runtime.exe"));
        candidates.push(hint.join("target/debug").join(RUNTIME_BINARY_NAME));
        #[cfg(windows)]
        candidates.push(hint.join("target/debug/dabi_runtime.exe"));
    }
    candidates.push(PathBuf::from(RUNTIME_BINARY_NAME));
    #[cfg(windows)]
    candidates.push(PathBuf::from("dabi_runtime.exe"));
    candidates
}

/// File name of the copied runtime binary inside a bundle output
/// directory: `dabi_runtime.exe` on Windows, `dabi_runtime`
/// elsewhere.
fn bundled_runtime_binary_name() -> &'static str {
    if cfg!(windows) {
        "dabi_runtime.exe"
    } else {
        RUNTIME_BINARY_NAME
    }
}

/// Locates the runtime binary to copy for a `--bundle` export,
/// given an injected existence checker (for hermetic tests).
///
/// Precedence:
///
/// 1. `explicit` (`--runtime-bin`): returned when it exists; an
///    explicit path that does not exist is an `Err` naming it (it
///    does **not** fall through to the environment or candidates).
/// 2. `env_bin` (`$DABI_RUNTIME_BIN`): same must-exist rule, with
///    an `Err` naming the variable and path.
/// 3. `candidates` in order (see [`runtime_binary_candidates`]):
///    the first existing candidate wins.
///
/// When nothing exists, the error says to build it first with
/// `cargo build -p dabi_runtime --release`, or to pass
/// `--runtime-bin <path>`.
pub fn locate_runtime_binary_with(
    explicit: Option<&Path>,
    env_bin: Option<&Path>,
    candidates: &[PathBuf],
    exists: impl Fn(&Path) -> bool,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if exists(path) {
            return Ok(path.to_path_buf());
        }
        return Err(format!(
            "runtime binary not found: --runtime-bin {} does not exist",
            path.display()
        ));
    }
    if let Some(path) = env_bin {
        if exists(path) {
            return Ok(path.to_path_buf());
        }
        return Err(format!(
            "runtime binary not found: $DABI_RUNTIME_BIN {} does not exist",
            path.display()
        ));
    }
    if let Some(found) = candidates
        .iter()
        .find(|candidate| exists(candidate.as_path()))
    {
        return Ok(found.clone());
    }
    Err(
        "runtime binary not found: build it first with `cargo build -p dabi_runtime --release`, or pass --runtime-bin <path>"
            .to_owned(),
    )
}

/// Locates the runtime binary to copy for a `--bundle` export.
///
/// Reads `DABI_RUNTIME_BIN` from the environment (empty values are
/// ignored, mirroring the other env probes in this module) and
/// builds the candidate list from `workspace_root_hint` (see
/// [`runtime_binary_candidates`]). The production existence check
/// is `is_file`, so a directory named `dabi_runtime` never counts
/// as a usable binary.
///
/// # Errors
///
/// See [`locate_runtime_binary_with`] for precedence and messages.
pub fn locate_runtime_binary(
    explicit: Option<&Path>,
    workspace_root_hint: Option<&Path>,
) -> Result<PathBuf, String> {
    let env_bin = non_empty_var("DABI_RUNTIME_BIN");
    let candidates = runtime_binary_candidates(workspace_root_hint);
    locate_runtime_binary_with(explicit, env_bin.as_deref(), &candidates, |path| {
        path.is_file()
    })
}

/// Release-profile runtime binary path under `workspace_root`:
/// `<root>/target/release/dabi_runtime` (`.exe` on Windows).
fn runtime_release_binary_path(workspace_root: &Path) -> PathBuf {
    if cfg!(windows) {
        workspace_root.join("target/release/dabi_runtime.exe")
    } else {
        workspace_root
            .join("target/release")
            .join(RUNTIME_BINARY_NAME)
    }
}

/// Builds the `dabi_runtime` player in release mode in
/// `workspace_root` and returns the built binary path.
///
/// Runs `<cargo> build -p dabi_runtime --release` with
/// `workspace_root` as the working directory, where `<cargo>` is
/// `$CARGO` when set (non-empty), else `cargo` from `$PATH`. The
/// child inherits this process's stdin/stdout/stderr, so cargo's
/// progress (and any errors) stay visible. This writes into the
/// workspace's shared `target/` directory and so contends for
/// cargo's target lock with any parallel cargo builds.
///
/// # Errors
///
/// `Err("failed to run cargo: <error>")` when the spawn itself
/// fails (e.g. cargo is not on `PATH`), or
/// `Err("cargo build -p dabi_runtime --release failed with exit
/// code <code>")` when cargo exits non-successfully (`<code>` is
/// `None` when the child was killed by a signal).
pub fn build_runtime_release(workspace_root: &Path) -> Result<PathBuf, String> {
    let cargo = std::env::var_os("CARGO")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OsString::from("cargo"));
    let status = Command::new(&cargo)
        .args(["build", "-p", "dabi_runtime", "--release"])
        .current_dir(workspace_root)
        .status()
        .map_err(|error| format!("failed to run cargo: {error}"))?;
    if !status.success() {
        return Err(format!(
            "cargo build -p dabi_runtime --release failed with exit code {:?}",
            status.code()
        ));
    }
    Ok(runtime_release_binary_path(workspace_root))
}

/// Workspace root to build the runtime in for `--build-release`:
/// the root found from the project directory first ([`find_workspace_root`]
/// on `project_dir`), else the root found from `cwd` (the `dabi run`
/// hint-derivation order). Pure given the filesystem, so tests inject
/// both roots hermetically.
fn resolve_build_workspace_root(project_dir: &Path, cwd: &Path) -> Option<PathBuf> {
    find_workspace_root(project_dir).or_else(|| find_workspace_root(cwd))
}

/// Maps a child [`ExitStatus`] to an exit code: the child's code, or
/// `-1` when it has none (killed by a signal on Unix). Callers that
/// must produce a process exit code map `-1` to `1` (see `dabi run`
/// in `main.rs`).
fn exit_code_of(status: std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

/// Derives the workspace-root hint for [`run_scene`] when the caller
/// passes no explicit hint: search the ancestors of the scene's
/// canonical parent directory first (canonicalizing resolves `.`/
/// `..`/symlinks so ancestors are real), then fall back to searching
/// from the current directory. A scene given as a bare file name has
/// an empty parent and goes straight to the cwd fallback; a parent
/// that cannot be canonicalized is tried as given before the cwd.
fn derive_run_workspace_hint(scene: &Path) -> Option<PathBuf> {
    let parent = scene
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        let start = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        if let Some(root) = find_workspace_root(&start) {
            return Some(root);
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    find_workspace_root(&cwd)
}

/// Options for [`run_scene_opts`]: the runtime's save-on-exit
/// forwarding (`--save-slot <name>` plus an optional
/// `--slot-dir <dir>`). These are runtime-binary flags forwarded
/// verbatim after the scene argument; the CLI does not duplicate
/// the runtime's slot-name validation (name charset/length stay
/// the runtime's, validated on its side before any window opens)
/// beyond rejecting an empty/missing value at parse time (see
/// `parse_run_args`) and the same emptiness/dependency checks in
/// [`run_scene_opts`] for direct library callers. Other runtime
/// flags (`--headless-smoke`, `--clip`, …) are deliberately not
/// forwarded by `dabi run` in v1 — only the save flags are.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunOptions {
    /// Save slot name forwarded as `--save-slot <name>`, or `None`
    /// for a plain run with no save-on-exit.
    pub save_slot: Option<String>,
    /// Save slot directory forwarded as `--slot-dir <dir>`; only
    /// meaningful with `save_slot` (see [`run_scene_opts`]). When
    /// `None` with a slot, no `--slot-dir` is forwarded and the
    /// runtime applies its own default (`saves` under the working
    /// directory).
    pub slot_dir: Option<PathBuf>,
}

/// Human-readable one-line save announcement for a `dabi run`
/// invocation with save-on-exit requested, or `None` when no slot
/// was requested (the plain run prints nothing extra, keeping the
/// output byte-identical for existing users). Format:
/// `save-on-exit: slot=<name> dir=<dir>`, with
/// `dir=saves (runtime default)` when no `--slot-dir` was given
/// (`saves` mirrors the runtime's `DEFAULT_SAVE_SLOT_DIR`, which
/// this crate deliberately does not depend on).
#[must_use]
pub fn render_run_human(opts: &RunOptions) -> Option<String> {
    let slot = opts.save_slot.as_deref()?;
    let dir = opts.slot_dir.as_ref().map_or_else(
        || "saves (runtime default)".to_owned(),
        |dir| dir.display().to_string(),
    );
    Some(format!("save-on-exit: slot={slot} dir={dir}"))
}

/// Launches the `dabi_runtime` player on `scene` and returns the
/// child's exit code. Convenience form delegating to
/// [`run_scene_opts`] with default [`RunOptions`] (no save-on-exit
/// forwarding); see that function for the full contract.
///
/// # Errors
///
/// As [`run_scene_opts`].
pub fn run_scene(
    scene: &Path,
    runtime_bin: Option<&Path>,
    workspace_hint: Option<&Path>,
) -> Result<i32, String> {
    run_scene_opts(scene, runtime_bin, workspace_hint, &RunOptions::default())
}

/// Launches the `dabi_runtime` player on `scene` (with `opts`)
/// and returns the child's exit code.
///
/// Order (documented, unit-tested): the scene is validated first —
/// it must exist as a file, else `Err("scene not found: <path>")`
/// before any binary locate or spawn. The save options are then
/// validated for direct library callers (the CLI parser enforces
/// the same rules as usage errors; see `parse_run_args`):
/// `--slot-dir` without `--save-slot`, an empty slot name, or an
/// empty slot directory each fail before any locate or spawn. The
/// binary is then located with the exact V3 precedence of
/// [`locate_runtime_binary_with`]: explicit `runtime_bin`, then
/// `$DABI_RUNTIME_BIN`, then [`runtime_binary_candidates`] for the
/// effective workspace hint, with `is_file` as the existence
/// check. The effective hint is `workspace_hint` when given;
/// otherwise it is derived by `derive_run_workspace_hint`
/// (ancestors of the scene's canonical parent, then the cwd). An
/// explicit binary bypasses the candidates entirely. This is the
/// only runtime spawn site for `dabi run`: whether the binary was
/// explicit, from the environment, or a workspace candidate, the
/// argv construction below is identical (there is no build step
/// on the `run` path — building is `export --build-release`'s
/// `locate_bundle_source` concern).
///
/// The child is spawned as `<bin> <scene>` followed, when `opts`
/// requests save-on-exit, by `--save-slot <name>` and then
/// `--slot-dir <dir>` (the latter only when given; omitted, the
/// runtime applies its default). No `--headless-smoke`, `--clip`,
/// or other runtime args are forwarded in v1. This append order
/// is pinned by tests (existing scene-first order preserved, save
/// flags appended after); the runtime's own parser is
/// order-insensitive, so the placement is a CLI contract, not a
/// runtime requirement. The child inherits this process's
/// stdin/stdout/stderr. Its exit code is returned via
/// `exit_code_of`: `-1` when the child was killed by a signal and
/// has no code (`dabi run` maps that to process exit `1`).
///
/// # Errors
///
/// `Err("scene not found: <path>")` when `scene` is not an existing
/// file; an `Err` naming the save flags for an invalid
/// [`RunOptions`] combination; the
/// [`locate_runtime_binary_with`] error when no usable binary
/// exists; or `"failed to launch runtime <bin>: <error>"` when the
/// spawn itself fails.
pub fn run_scene_opts(
    scene: &Path,
    runtime_bin: Option<&Path>,
    workspace_hint: Option<&Path>,
    opts: &RunOptions,
) -> Result<i32, String> {
    if !scene.is_file() {
        return Err(format!("scene not found: {}", scene.display()));
    }
    match &opts.save_slot {
        Some(slot) if slot.is_empty() => {
            return Err("--save-slot requires a non-empty slot name".to_owned());
        }
        None if opts.slot_dir.is_some() => {
            return Err("flag --slot-dir requires --save-slot".to_owned());
        }
        _ => {}
    }
    if opts
        .slot_dir
        .as_ref()
        .is_some_and(|dir| dir.as_os_str().is_empty())
    {
        return Err("--slot-dir requires a non-empty directory".to_owned());
    }
    let effective_hint = match workspace_hint {
        Some(hint) => Some(hint.to_path_buf()),
        None => derive_run_workspace_hint(scene),
    };
    let env_bin = non_empty_var("DABI_RUNTIME_BIN");
    let candidates = runtime_binary_candidates(effective_hint.as_deref());
    let bin = locate_runtime_binary_with(runtime_bin, env_bin.as_deref(), &candidates, |path| {
        path.is_file()
    })?;
    let mut command = Command::new(&bin);
    command.arg(scene);
    if let Some(slot) = &opts.save_slot {
        command.arg("--save-slot").arg(slot);
    }
    if let Some(dir) = &opts.slot_dir {
        command.arg("--slot-dir").arg(dir);
    }
    let status = command
        .status()
        .map_err(|error| format!("failed to launch runtime {}: {error}", bin.display()))?;
    Ok(exit_code_of(status))
}

/// Locates the bundle runtime source when `bundle` is true; `None`
/// when not bundling (`build_release` is then ignored entirely and
/// `build_fn` is never called).
///
/// Precedence (documented on [`run_export_opts`]): an explicit
/// `runtime_bin` or an injected `env_bin` (`$DABI_RUNTIME_BIN`,
/// resolved by the caller) pins the binary — the must-exist rules
/// of [`locate_runtime_binary_with`] apply and `build_fn` is **not**
/// called. Otherwise, when `build_release` is set, the workspace
/// root is resolved with `resolve_build_workspace_root` from
/// `project_dir`/`cwd`, `build_fn` builds the release runtime
/// there, and the returned path is validated (`is_file`) and used
/// directly (build beats the workspace candidates). Otherwise the
/// usual candidate locate runs with the hint from
/// [`find_workspace_root`] on `project_dir`.
///
/// This runs before any cooking/writing in the export, so every
/// failure here (including a builder error) writes nothing.
fn locate_bundle_source(
    bundle: bool,
    build_release: bool,
    runtime_bin: Option<&Path>,
    env_bin: Option<&Path>,
    project_dir: &Path,
    cwd: &Path,
    build_fn: &dyn Fn(&Path) -> Result<PathBuf, String>,
) -> Result<Option<PathBuf>, String> {
    if !bundle {
        return Ok(None);
    }
    if runtime_bin.is_some() || env_bin.is_some() {
        let workspace_hint = find_workspace_root(project_dir);
        let candidates = runtime_binary_candidates(workspace_hint.as_deref());
        return Ok(Some(locate_runtime_binary_with(
            runtime_bin,
            env_bin,
            &candidates,
            Path::is_file,
        )?));
    }
    if build_release {
        let workspace_root = resolve_build_workspace_root(project_dir, cwd)
            .ok_or_else(|| "cannot locate workspace root to build runtime".to_owned())?;
        let built = build_fn(&workspace_root)?;
        if !built.is_file() {
            return Err(format!(
                "runtime binary not found: built binary {} does not exist",
                built.display()
            ));
        }
        return Ok(Some(built));
    }
    let workspace_hint = find_workspace_root(project_dir);
    let candidates = runtime_binary_candidates(workspace_hint.as_deref());
    Ok(Some(locate_runtime_binary_with(
        None,
        None,
        &candidates,
        Path::is_file,
    )?))
}

/// Copies the located runtime binary `source` into `out_dir` under
/// [`bundled_runtime_binary_name`], marking it executable (`0o755`)
/// on Unix, and returns `(dest, bytes_copied)`.
fn copy_runtime_binary_to_bundle(source: &Path, out_dir: &Path) -> Result<(PathBuf, u64), String> {
    let dest = out_dir.join(bundled_runtime_binary_name());
    let copied = std::fs::copy(source, &dest).map_err(|error| {
        format!(
            "failed to copy runtime binary {} to {}: {error}",
            source.display(),
            dest.display()
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o755)).map_err(
            |error| {
                format!(
                    "failed to mark runtime binary {} executable: {error}",
                    dest.display()
                )
            },
        )?;
    }
    Ok((dest, copied))
}

/// Options for [`run_export_opts`]: whether to copy the runtime
/// binary next to the pack (`bundle`), whether to build that
/// binary in release mode first (`build_release`), and an explicit
/// runtime binary pin (`runtime_bin`, `--runtime-bin`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportOptions {
    /// Also copy the located/built `dabi_runtime` binary next to
    /// the pack.
    pub bundle: bool,
    /// With `bundle`, build `dabi_runtime` in release mode before
    /// bundling (see [`build_runtime_release`]) unless `runtime_bin`
    /// or `$DABI_RUNTIME_BIN` pins a binary. Ignored without
    /// `bundle` (the flag still parses; documented no-op).
    pub build_release: bool,
    /// Explicit runtime binary to copy with `bundle`, or `None` to
    /// locate/build per the precedence on [`run_export_opts`].
    /// Only consulted when `bundle` is true.
    pub runtime_bin: Option<PathBuf>,
}

/// Summary of one [`run_export`] bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportSummary {
    /// Project name from the `.dabiproject` manifest.
    pub project: String,
    /// Cook target the bundle was exported for.
    pub target: ExportTarget,
    /// Output directory (`assets.dabipak` + `export.json` live here).
    pub out_dir: PathBuf,
    /// Path of the written pack (`<out_dir>/assets.dabipak`).
    pub pak_path: PathBuf,
    /// Number of pack entries (scene + textures + audios + manifest).
    pub entry_count: usize,
    /// On-disk size in bytes of the built `.dabipak` file
    /// (header + index + payloads, i.e. the `build_pack` length).
    pub total_bytes: u64,
    /// Path of the copied runtime binary
    /// (`<out_dir>/dabi_runtime`, `.exe` on Windows) when the export
    /// used `bundle = true`; `None` otherwise.
    pub bundle_binary: Option<PathBuf>,
    /// Size in bytes of the copied runtime binary (`0` when no
    /// binary was copied).
    pub bundle_bytes: u64,
}

/// Human-readable rendering of an [`ExportSummary`]: one
/// `key: value` line per field (mirrors [`render_inspect_human`]).
#[must_use]
pub fn render_export_human(summary: &ExportSummary) -> String {
    let mut lines = vec![
        format!("project: {}", summary.project),
        format!("target: {}", summary.target),
        format!("out_dir: {}", summary.out_dir.display()),
        format!("pak: {}", summary.pak_path.display()),
        format!("entries: {}", summary.entry_count),
        format!("total_bytes: {}", summary.total_bytes),
    ];
    if let Some(binary) = &summary.bundle_binary {
        lines.push(format!(
            "binary: {} ({} bytes)",
            binary.display(),
            summary.bundle_bytes
        ));
    }
    lines.join("\n")
}

/// Exports the project in `project_dir` into a cooked `.dabipak`
/// bundle and returns its [`ExportSummary`]. This convenience form
/// delegates to [`run_export_opts`] with `build_release: false`;
/// use that (or `--build-release`) for the release-build step
/// described below.
///
/// Steps:
/// - The manifest is loaded with the canonical
///   `dabi_scene::load_project_manifest` (single `*.dabiproject`,
///   version/traversal guards) and the start scene with
///   `dabi_scene::load_scene`.
/// - Each texture is cooked with `dabi_cook::cook_texture` under
///   `export_cook_settings` (Desktop → BC7, Mobile → ASTC 4x4)
///   and keyed by `dabi_cook::cook_key`. An **external** texture
///   is an error (`external texture not cookable: <path>
///   (texture <index>)`) — export v1 bundles embedded bytes only
///   and never fetches external files.
/// - Each embedded audio clip is stored **verbatim** (passthrough:
///   ADR-0011 Decision 5 — source bytes in the pak, decoded at
///   runtime by `dabi_audio`), keyed by
///   `CookKey::compute(bytes, "dabi_audio_passthrough", "1",
///   "format=source", 1, target)`. An **external** audio clip is
///   an error (`external audio not cookable: <path>
///   (audio <index>)`), raised before anything is written like
///   the texture rule above.
/// - Pack entries (all `dabi_assets::CookKey`s):
///   - scene: `CookKey::compute(scene_json_bytes, "dabi_export",
///     "1", settings_string, 1, target)` where `scene_json_bytes`
///     is the `dabi_scene::scene_to_json` output and
///     `settings_string` is `export_scene_settings_string`;
///   - one texture entry per cooked texture (its `cook_key`);
///   - one audio entry per passthrough clip (key above);
///   - manifest: `export.json` pretty JSON
///     `{"project", "target", "scene_key", "textures":
///     [{"key", "source_index", "bytes"}], "audios":
///     [{"key", "source_index", "bytes"}], "format_version": 1}`,
///     keyed by `export_manifest_key`.
/// - `build_pack` + `write_pack_file` publish
///   `<out_dir>/assets.dabipak` (the pack sorts entries by key, so
///   the bundle bytes are deterministic). `out_dir` defaults to
///   `<project_dir>/dist` and is created when missing. The exact
///   manifest-entry bytes are also written as plaintext
///   `<out_dir>/export.json` for inspectability.
/// - With `bundle = true`, the runtime binary is resolved
///   **before** any texture cooking or writing, so a resolve
///   failure writes nothing (no partial dist). Precedence:
///   explicit `runtime_bin` (`--runtime-bin`), then
///   `$DABI_RUNTIME_BIN`, then — only when `build_release` is set
///   (`--build-release`) — a release build via
///   [`build_runtime_release`] in the workspace root resolved by
///   `resolve_build_workspace_root` (project ancestors first,
///   then the cwd; neither found is
///   `Err("cannot locate workspace root to build runtime")`), then
///   the workspace candidates of [`locate_runtime_binary`]
///   (release before debug; hint from [`find_workspace_root`] on
///   `project_dir`). After the pack and `export.json` are written,
///   the resolved binary is copied to `<out_dir>/dabi_runtime`
///   (`.exe` on Windows) and, on Unix, marked executable (`0o755`);
///   the summary records `bundle_binary`/`bundle_bytes`.
///   `build_release` without `bundle` is ignored (documented
///   no-op); `runtime_bin` is only consulted when `bundle` is true.
///
/// Limitations (v1, documented): `--bundle` copies the resolved
/// runtime binary **as built** (whichever debug/release build the
/// resolve step finds or `--build-release` just built) — it is
/// **not** a stripped release-player build yet: stripping
/// editor/AI/external importers and dev tools from the release
/// player (master spec section 11) and signing are future work,
/// and no signing is performed here. `--build-release` needs cargo
/// on `PATH` (or `$CARGO`) and writes into the workspace's shared
/// `target/` directory, contending for cargo's target lock with
/// parallel cargo builds. The pack is
/// a plain v1 bundle (checksums detect corruption, do not
/// authenticate); external textures and external audio block the
/// export (above); the runtime finds the scene by scanning entries
/// (see `dabi_runtime::load_scene_from_pak`), not by the manifest
/// key.
///
/// # Errors
///
/// `Err` strings naming the failing stage: manifest load, start
/// scene load, runtime-binary locate/copy (bundle exports),
/// per-texture cook failure, pack build/write, or the
/// `export.json` write.
pub fn run_export(
    project_dir: &Path,
    target: ExportTarget,
    out: Option<&Path>,
    bundle: bool,
    runtime_bin: Option<&Path>,
) -> Result<ExportSummary, String> {
    run_export_opts(
        project_dir,
        target,
        out,
        &ExportOptions {
            bundle,
            build_release: false,
            runtime_bin: runtime_bin.map(Path::to_path_buf),
        },
    )
}

/// Exports with [`ExportOptions`] (see [`run_export`] for the full
/// step/error contract): bundles per `opts.bundle`, builds the
/// runtime in release mode first only when `opts.bundle &&
/// opts.build_release` and neither `opts.runtime_bin` nor
/// `$DABI_RUNTIME_BIN` pins a binary (precedence: explicit > env >
/// build-release > workspace candidates), using the real
/// [`build_runtime_release`].
///
/// # Errors
///
/// As [`run_export`], plus the [`build_runtime_release`] error when
/// a `--build-release` build runs and fails.
pub fn run_export_opts(
    project_dir: &Path,
    target: ExportTarget,
    out: Option<&Path>,
    opts: &ExportOptions,
) -> Result<ExportSummary, String> {
    let env_bin = non_empty_var("DABI_RUNTIME_BIN");
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    run_export_core(
        project_dir,
        target,
        out,
        opts,
        env_bin.as_deref(),
        &cwd,
        &build_runtime_release,
    )
}

/// Core export with injected environment/build seams for hermetic
/// tests: `env_bin` is the already-resolved `$DABI_RUNTIME_BIN`
/// pin, `cwd` is the build-root fallback search start, and
/// `build_fn` builds the release runtime in a workspace root
/// (production passes [`build_runtime_release`]; tests pass a stub
/// that records calls and writes a fake binary, so no real cargo
/// build runs). The body is [`run_export_opts`]'s.
#[allow(clippy::too_many_lines)] // export pipeline reads top-to-bottom in one place
fn run_export_core(
    project_dir: &Path,
    target: ExportTarget,
    out: Option<&Path>,
    opts: &ExportOptions,
    env_bin: Option<&Path>,
    cwd: &Path,
    build_fn: &dyn Fn(&Path) -> Result<PathBuf, String>,
) -> Result<ExportSummary, String> {
    let (manifest, start_path) =
        dabi_scene::load_project_manifest(project_dir).map_err(|error| {
            format!(
                "load project manifest in {}: {error}",
                project_dir.display()
            )
        })?;
    // Load the ENVELOPE (not just the canonical scene) so a persisted
    // TerrainSpec survives export into the pak instead of being
    // dropped by the envelope-blind load_scene (web terrain probe:
    // export previously serialized terrain=None, web loader then saw
    // a mesh-less scene and fell back to the embedded demo).
    let scene_file = dabi_scene::load_scene_file_envelope(&start_path)
        .map_err(|error| format!("load {}: {error}", start_path.display()))?;
    let scene = scene_file.scene.clone();

    // Bundle: resolve/build the runtime BEFORE cooking/writing
    // so failures fail fast with no partial dist. Copy below.
    let bundle_source = locate_bundle_source(
        opts.bundle,
        opts.build_release,
        opts.runtime_bin.as_deref(),
        env_bin,
        project_dir,
        cwd,
        build_fn,
    )?;

    let cook_target = target.cook_target();
    let settings = export_cook_settings(target);

    // Cook every texture first: an external (or undecodable)
    // texture fails the whole export before anything is written.
    let mut entries: Vec<(dabi_assets::CookKey, Vec<u8>)> = Vec::new();
    let mut texture_records: Vec<serde_json::Value> = Vec::new();
    for (index, tex) in scene.textures.iter().enumerate() {
        if let dabi_asset_types::TextureSource::External { relative_path } = &tex.source {
            return Err(format!(
                "external texture not cookable: {relative_path} (texture {index})"
            ));
        }
        let cooked = dabi_cook::cook_texture(tex, &settings, cook_target)
            .map_err(|error| format!("cook texture {} (texture {}): {error}", tex.name, index))?;
        let key = dabi_cook::cook_key(tex, &settings, cook_target);
        texture_records.push(serde_json::json!({
            "key": key.as_str(),
            "source_index": index,
            "bytes": cooked.ktx2_bytes.len(),
        }));
        entries.push((key, cooked.ktx2_bytes));
    }

    // Audio passthrough (ADR-0011 Decision 5): embedded clips are
    // stored verbatim — no decode/transcode at export. Like
    // textures, an external clip fails the whole export before
    // anything is written.
    let AudioPassthrough {
        entries: audio_entries,
        records: audio_records,
    } = export_audio_passthrough_entries(&scene, target)?;
    entries.extend(audio_entries);

    let scene_json = dabi_scene::scene_file_to_json(&scene_file)
        .map_err(|error| format!("serialize start scene {}: {error}", start_path.display()))?;
    let settings_string = export_scene_settings_string(target, settings);
    let scene_key = dabi_assets::CookKey::compute(
        scene_json.as_bytes(),
        EXPORT_IMPORTER_ID,
        EXPORT_IMPORTER_VERSION,
        &settings_string,
        1,
        target.as_str(),
    );
    entries.push((scene_key.clone(), scene_json.into_bytes()));

    let manifest_json = serde_json::json!({
        "project": manifest.name.clone(),
        "target": target.as_str(),
        "scene_key": scene_key.as_str(),
        "textures": texture_records,
        "audios": audio_records,
        "format_version": EXPORT_FORMAT_VERSION,
    });
    let manifest_bytes = serde_json::to_string_pretty(&manifest_json)
        .map_err(|error| format!("failed to serialize export manifest: {error}"))?
        .into_bytes();
    entries.push((export_manifest_key(target), manifest_bytes.clone()));

    let out_dir: PathBuf =
        out.map_or_else(|| project_dir.join("dist"), std::path::Path::to_path_buf);
    std::fs::create_dir_all(&out_dir).map_err(|error| {
        format!(
            "failed to create output directory {}: {error}",
            out_dir.display()
        )
    })?;
    let pak_path = out_dir.join("assets.dabipak");
    let entry_count = entries.len();
    // Build once here to size the summary deterministically (and
    // surface duplicate-key errors with pack context);
    // `write_pack_file` rebuilds the identical bytes.
    let pak_bytes = dabi_assets::build_pack(&entries)
        .map_err(|error| format!("failed to build {}: {error}", pak_path.display()))?;
    let total_bytes = u64::try_from(pak_bytes.len()).unwrap_or(u64::MAX);
    dabi_assets::write_pack_file(&pak_path, &entries)
        .map_err(|error| format!("failed to write {}: {error}", pak_path.display()))?;

    // Plaintext copy of the manifest entry (same bytes) for
    // inspectability without unpacking.
    let export_json_path = out_dir.join("export.json");
    std::fs::write(&export_json_path, &manifest_bytes)
        .map_err(|error| format!("failed to write {}: {error}", export_json_path.display()))?;

    // Bundle copy (after the successful pak write): place the
    // located runtime binary next to the pack and mark it
    // executable on Unix so the bundle runs in place.
    let (bundle_binary, bundle_bytes) = if let Some(source) = &bundle_source {
        let (dest, copied) = copy_runtime_binary_to_bundle(source, &out_dir)?;
        (Some(dest), copied)
    } else {
        (None, 0)
    };

    Ok(ExportSummary {
        project: manifest.name,
        target,
        out_dir,
        pak_path,
        entry_count,
        total_bytes,
        bundle_binary,
        bundle_bytes,
    })
}

/// Summary of one successful [`run_cook`]: the input image, the
/// cook target, the written `.ktx2` path and byte length, the
/// `dabi_cook::cook_key` of the cooked texture (64 lowercase hex
/// characters, as recorded in export pack manifests), and the
/// cooked blob's base dimensions / stored format.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookSummary {
    /// Input image path, as displayed (lossy).
    pub input: String,
    /// Cook target (`"desktop"` / `"mobile"`).
    pub target: ExportTarget,
    /// Written `.ktx2` path, as displayed (lossy).
    pub out: String,
    /// On-disk size of the written `.ktx2` blob in bytes.
    pub bytes: u64,
    /// Cook key of the cooked texture (64 lowercase hex characters).
    pub key: String,
    /// Base-level width in texels (after the 4096 cap).
    pub width: u32,
    /// Base-level height in texels (after the 4096 cap).
    pub height: u32,
    /// Number of stored mip levels.
    pub mip_level_count: u32,
    /// Vulkan format name of the stored levels (see
    /// `dabi_cook::CookedTexture::vk_format_name`).
    pub vk_format_name: String,
}

impl CookSummary {
    /// Pretty-printed JSON form (the `cook --json` output).
    ///
    /// Serialization of this plain-data struct cannot fail in
    /// practice; the fallback keeps the CLI panic-free regardless.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Human-readable rendering of a [`CookSummary`]: one
/// `key: value` line per field (mirrors [`render_inspect_human`]).
#[must_use]
pub fn render_cook_human(summary: &CookSummary) -> String {
    [
        format!("input: {}", summary.input),
        format!("target: {}", summary.target),
        format!("out: {}", summary.out),
        format!("bytes: {}", summary.bytes),
        format!("key: {}", summary.key),
        format!("width: {}", summary.width),
        format!("height: {}", summary.height),
        format!("mip_level_count: {}", summary.mip_level_count),
        format!("vk_format: {}", summary.vk_format_name),
    ]
    .join("\n")
}

/// Advisory MIME type sniffed from the magic bytes of an image
/// file (`image/png` / `image/jpeg`): `dabi_cook`'s decode sniffs
/// the format itself and ignores the recorded MIME, so this only
/// documents what was cooked (and is folded nowhere — the cook key
/// hashes the bytes, the name, and the color space).
fn sniff_texture_mime(bytes: &[u8]) -> Option<String> {
    const PNG_MAGIC: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.starts_with(&PNG_MAGIC) {
        return Some("image/png".to_owned());
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg".to_owned());
    }
    None
}

/// Writes `bytes` to `path` atomically for [`run_cook`]: write +
/// `sync_all` a sibling temp file `<path>.tmp-<pid>`, then rename
/// over `path`; on any error the temp file is removed best-effort
/// and an existing destination is left untouched. The parent
/// directory must already exist (the caller checks; this helper
/// never creates directories).
fn write_cook_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(format!(".tmp-{}", std::process::id()));
    let tmp_path = PathBuf::from(tmp_name);
    let write_result = (|| -> std::io::Result<()> {
        use std::io::Write as _;
        let mut file = std::fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to write {}: {error}", path.display()));
    }
    if let Err(error) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to write {}: {error}", path.display()));
    }
    Ok(())
}

/// Cooks one standalone image file into a `.ktx2` blob at `out`
/// and returns its [`CookSummary`].
///
/// Contract:
///
/// * **Input**: the file bytes are read and wrapped as an embedded
///   [`dabi_asset_types::TextureData`] — name = the input file
///   stem (lossy; `"texture"` when it has none), dimensions
///   unknown, color space sRGB (standalone files carry no label;
///   this mirrors the `dabi_cook` cook probe), MIME sniffed from
///   the magic bytes (advisory only; decode sniffs the format).
///   The decode therefore accepts exactly what
///   `dabi_cook::cook_texture` accepts: PNG and JPEG (the `image`
///   crate with `png`/`jpeg` features). Anything else (garbage,
///   other image formats) is the cook decode error.
/// * **Cook**: settings come from `export_cook_settings`
///   (`Desktop` → BC7, `Mobile` → ASTC 4x4, over the `dabi_cook`
///   defaults: mipmaps on, 4096 cap) with `ExportTarget`'s cook
///   target — the same path `run_export` cooks embedded textures
///   with. The reported key is `dabi_cook::cook_key` for that
///   texture/settings/target, folded over the bytes, the stem
///   name, and the sRGB label.
/// * **Output**: `out`'s parent directory must already exist
///   (never created here). If `out` exists and `force` is false,
///   this is an `Err` refusing to overwrite (checked before the
///   cook runs; nothing is written). The blob is published
///   atomically (sibling `<out>.tmp-<pid>` + rename; see
///   `write_cook_atomic`), so a failed cook/write leaves no
///   partial file and an existing destination untouched.
///
/// # Errors
///
/// `Err` strings naming the failing stage: missing output parent
/// directory, overwrite refusal, input read
/// (`"failed to read <path>: …"`), cook failure
/// (`"cook texture <path>: …"`, mirroring `run_export`'s per-texture
/// prefix), or the atomic write.
pub fn run_cook(
    input: &Path,
    out: &Path,
    target: ExportTarget,
    force: bool,
) -> Result<CookSummary, String> {
    if let Some(parent) = out.parent().filter(|parent| !parent.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(format!(
            "output directory does not exist: {} \
             (cook --out parent directories are not created)",
            parent.display()
        ));
    }
    if out.exists() && !force {
        return Err(format!(
            "refusing to overwrite existing file {} (pass --force to overwrite)",
            out.display()
        ));
    }
    let bytes = std::fs::read(input)
        .map_err(|error| format!("failed to read {}: {error}", input.display()))?;
    let mime = sniff_texture_mime(&bytes);
    let name = input
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "texture".to_owned());
    let tex = dabi_asset_types::TextureData {
        name,
        source: dabi_asset_types::TextureSource::Embedded { bytes, mime },
        width: None,
        height: None,
        color_space: dabi_asset_types::ColorSpace::SRgb,
    };
    let settings = export_cook_settings(target);
    let cook_target = target.cook_target();
    let cooked = dabi_cook::cook_texture(&tex, &settings, cook_target)
        .map_err(|error| format!("cook texture {}: {error}", input.display()))?;
    let key = dabi_cook::cook_key(&tex, &settings, cook_target);
    write_cook_atomic(out, &cooked.ktx2_bytes)?;
    Ok(CookSummary {
        input: input.display().to_string(),
        target,
        out: out.display().to_string(),
        bytes: u64::try_from(cooked.ktx2_bytes.len()).unwrap_or(u64::MAX),
        key: key.as_str().to_owned(),
        width: cooked.width,
        height: cooked.height,
        mip_level_count: cooked.mip_level_count,
        vk_format_name: cooked.vk_format_name.to_owned(),
    })
}

/// Report of one [`run_validate`] check: the target kind, whether
/// it validated, structured error strings (empty when valid), the
/// loaded scene's canonical counts when a scene was loaded, and
/// pack fields for `.dabipak` inputs. Counts stay `0` when no scene
/// loaded (the `errors` say why).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidateReport {
    /// Validated path, as displayed (lossy).
    pub path: String,
    /// Target kind: `"project"`, `"scene"`, `"pak"`, or `"unknown"`
    /// (missing path or unsupported extension).
    pub kind: String,
    /// Whether the target loaded cleanly through the engine
    /// loaders (`errors.is_empty()`).
    pub valid: bool,
    /// Structured validation errors, in check order.
    pub errors: Vec<String>,
    /// Project name from the manifest (`project` / `pak` kinds,
    /// when a manifest was read).
    pub project: Option<String>,
    /// Manifest `start_scene` string (project kind only).
    pub start_scene: Option<String>,
    /// Loaded scene mesh count.
    pub meshes: usize,
    /// Loaded scene node count.
    pub nodes: usize,
    /// Loaded scene material count.
    pub materials: usize,
    /// Loaded scene texture count.
    pub textures: usize,
    /// Loaded scene animation count.
    pub animations: usize,
    /// Loaded scene skin count.
    pub skins: usize,
    /// Loaded scene audio count.
    pub audios: usize,
    /// Whether the loaded scene envelope carries a terrain spec.
    pub terrain: bool,
    /// Pack entry count (`pak` kind only; `0` otherwise).
    pub pack_entries: usize,
    /// Pack file size in bytes (`pak` kind only; `0` otherwise).
    pub pack_total_bytes: u64,
    /// Export target (`"desktop"` / `"mobile"`) from the pack
    /// manifest, when present (`pak` kind only).
    pub pack_target: Option<String>,
}

impl ValidateReport {
    /// Process exit code for this report: `0` when valid, else `1`
    /// (mirrors [`DoctorReport::overall_exit_code`]'s convention).
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        if self.errors.is_empty() { 0 } else { 1 }
    }

    /// Pretty-printed JSON form (the `validate --json` output).
    ///
    /// Serialization of this plain-data struct cannot fail in
    /// practice; the fallback keeps the CLI panic-free regardless.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Human-readable rendering of a [`ValidateReport`]: `key: value`
/// lines (mirrors [`render_inspect_human`]), `project`/`start_scene`
/// only when known, pack lines only for the `pak` kind, then one
/// `error: ...` line per error.
#[must_use]
pub fn render_validate_human(report: &ValidateReport) -> String {
    let mut lines = vec![
        format!("path: {}", report.path),
        format!("kind: {}", report.kind),
        format!("valid: {}", report.valid),
    ];
    if let Some(project) = &report.project {
        lines.push(format!("project: {project}"));
    }
    if let Some(start_scene) = &report.start_scene {
        lines.push(format!("start_scene: {start_scene}"));
    }
    lines.push(format!("meshes: {}", report.meshes));
    lines.push(format!("nodes: {}", report.nodes));
    lines.push(format!("materials: {}", report.materials));
    lines.push(format!("textures: {}", report.textures));
    lines.push(format!("animations: {}", report.animations));
    lines.push(format!("skins: {}", report.skins));
    lines.push(format!("audios: {}", report.audios));
    lines.push(format!("terrain: {}", report.terrain));
    if report.kind == "pak" {
        lines.push(format!("pack_entries: {}", report.pack_entries));
        lines.push(format!("pack_total_bytes: {}", report.pack_total_bytes));
        lines.push(format!(
            "pack_target: {}",
            report
                .pack_target
                .as_deref()
                .map_or("unknown", |target| target)
        ));
    }
    for error in &report.errors {
        lines.push(format!("error: {error}"));
    }
    lines.join("\n")
}

/// Empty [`ValidateReport`] base for one validate target.
fn empty_validate_report(path: &Path, kind: &str) -> ValidateReport {
    ValidateReport {
        path: path.display().to_string(),
        kind: kind.to_owned(),
        valid: false,
        errors: Vec::new(),
        project: None,
        start_scene: None,
        meshes: 0,
        nodes: 0,
        materials: 0,
        textures: 0,
        animations: 0,
        skins: 0,
        audios: 0,
        terrain: false,
        pack_entries: 0,
        pack_total_bytes: 0,
        pack_target: None,
    }
}

/// Fills the scene-count fields of `report` from a loaded envelope.
fn fill_validate_scene_counts(report: &mut ValidateReport, file: &dabi_scene_types::SceneFile) {
    let scene = &file.scene;
    report.meshes = scene.meshes.len();
    report.nodes = scene.nodes.len();
    report.materials = scene.material_count();
    report.textures = scene.texture_count();
    report.animations = scene.animation_count();
    report.skins = scene.skin_count();
    report.audios = scene.audio_count();
    report.terrain = file.terrain.is_some();
}

/// Validates the project in `project_dir` into `report`: the
/// manifest load (`dabi_scene::load_project_manifest`, which also
/// guards the `start_scene` string) and the start-scene envelope
/// load (`dabi_scene::load_scene_file_envelope`, terrain included).
/// A missing start-scene file surfaces at the envelope load, since
/// the manifest loader does not check existence.
fn validate_project_dir(project_dir: &Path, report: &mut ValidateReport) {
    let (manifest, start_path) = match dabi_scene::load_project_manifest(project_dir) {
        Ok(pair) => pair,
        Err(error) => {
            report.errors.push(format!(
                "load project manifest in {}: {error}",
                project_dir.display()
            ));
            return;
        }
    };
    report.project = Some(manifest.name);
    report.start_scene = Some(manifest.start_scene);
    match dabi_scene::load_scene_file_envelope(&start_path) {
        Ok(file) => fill_validate_scene_counts(report, &file),
        Err(error) => {
            report.errors.push(format!(
                "load start scene {}: {error}",
                start_path.display()
            ));
        }
    }
}

/// Validates the `.dabipak` pack at `path` into `report`: pack open
/// (`dabi_assets::PackReader::open`), the target-agnostic manifest
/// scan shared with `inspect` ([`parse_pack_manifest`]), a
/// manifest-guided scene resolve (the manifest's `scene_key`
/// entry, checksum-verified, parsed as a scene envelope), and
/// presence/readability of every manifest-listed texture/audio
/// entry. Unlike `inspect` (a diagnostic listing), `validate`
/// requires the manifest: without it the scene cannot be resolved.
fn validate_pak(path: &Path, report: &mut ValidateReport) {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            report
                .errors
                .push(format!("failed to read {}: {error}", path.display()));
            return;
        }
    };
    report.pack_total_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let reader = match dabi_assets::PackReader::open(&bytes) {
        Ok(reader) => reader,
        Err(error) => {
            report
                .errors
                .push(format!("failed to open pack {}: {error}", path.display()));
            return;
        }
    };
    report.pack_entries = reader.len();

    // Manifest scan over payloads in index order; an entry that
    // fails its checksum (or whose key is not valid hex) is a
    // structured error, never a silent skip.
    let mut manifest: Option<PackManifestInfo> = None;
    for entry in reader.entries() {
        match dabi_assets::CookKey::from_hex(&entry.key) {
            Ok(key) => match reader.get(&key) {
                Ok(Some(payload)) => {
                    if manifest.is_none() {
                        manifest = parse_pack_manifest(payload);
                    }
                }
                Ok(None) => report.errors.push(format!(
                    "pack entry {} disappeared from pack index",
                    entry.key
                )),
                Err(error) => report
                    .errors
                    .push(format!("read pack entry {}: {error}", entry.key)),
            },
            Err(error) => report
                .errors
                .push(format!("invalid pack entry key {}: {error}", entry.key)),
        }
    }
    let Some(manifest) = manifest else {
        report.errors.push(format!(
            "no export manifest entry found in pack {}",
            path.display()
        ));
        return;
    };
    report.project.clone_from(&manifest.project);
    report.pack_target.clone_from(&manifest.target);

    // Manifest-listed texture/audio entries must exist and read
    // back (checksum-verified) through the pack.
    for key_text in manifest
        .texture_keys
        .iter()
        .chain(manifest.audio_keys.iter())
    {
        match dabi_assets::CookKey::from_hex(key_text) {
            Ok(key) => match reader.get(&key) {
                Ok(Some(_)) => {}
                Ok(None) => report
                    .errors
                    .push(format!("manifest entry {key_text} not found in pack")),
                Err(error) => report
                    .errors
                    .push(format!("read manifest entry {key_text}: {error}")),
            },
            Err(error) => report
                .errors
                .push(format!("invalid manifest entry key {key_text}: {error}")),
        }
    }

    validate_pak_scene_entry(&reader, &manifest, report);
}

/// Manifest-guided scene resolve for [`validate_pak`]: the
/// manifest's `scene_key` entry (checksum-verified through the
/// reader), parsed as a scene envelope into `report`'s counts.
fn validate_pak_scene_entry(
    reader: &dabi_assets::PackReader<'_>,
    manifest: &PackManifestInfo,
    report: &mut ValidateReport,
) {
    let scene_key = match dabi_assets::CookKey::from_hex(&manifest.scene_key) {
        Ok(key) => key,
        Err(error) => {
            report.errors.push(format!(
                "invalid manifest scene_key {}: {error}",
                manifest.scene_key
            ));
            return;
        }
    };
    let payload = match reader.get(&scene_key) {
        Ok(Some(payload)) => payload,
        Ok(None) => {
            report.errors.push(format!(
                "export manifest scene_key {} not found in pack",
                manifest.scene_key
            ));
            return;
        }
        Err(error) => {
            report
                .errors
                .push(format!("read scene entry {}: {error}", manifest.scene_key));
            return;
        }
    };
    let text = match std::str::from_utf8(payload) {
        Ok(text) => text,
        Err(error) => {
            report.errors.push(format!(
                "scene entry {} is not valid UTF-8: {error}",
                manifest.scene_key
            ));
            return;
        }
    };
    match dabi_scene::scene_file_from_json(text) {
        Ok(file) => fill_validate_scene_counts(report, &file),
        Err(error) => {
            report
                .errors
                .push(format!("parse scene entry {}: {error}", manifest.scene_key));
        }
    }
}

/// Validates `path` and returns the [`ValidateReport`] (never
/// fails: every failure mode becomes a structured `errors` entry,
/// like [`run_doctor`]'s report).
///
/// Dispatch, in order:
///
/// * a directory → project validation (`validate_project_dir`);
/// * a `.dabiproject` file → project validation of its parent
///   directory (the loader reads the directory's sole manifest);
/// * a `.dabiscene` file → envelope load
///   (`dabi_scene::load_scene_file_envelope`, terrain included),
///   counts in the report;
/// * a `.dabipak` file → `validate_pak`;
/// * anything else → `kind: "unknown"` with an unsupported-target
///   error (arbitrary assets such as `.glb` are `inspect`'s job,
///   not validate's), and a missing path likewise reports
///   `validate target not found: <path>`.
#[must_use]
pub fn run_validate(path: &Path) -> ValidateReport {
    let mut report = if path.is_dir() {
        let mut report = empty_validate_report(path, "project");
        validate_project_dir(path, &mut report);
        report
    } else if path.is_file() {
        let extension = path
            .extension()
            .map_or_default(|extension| extension.to_string_lossy().to_lowercase());
        match extension.as_str() {
            "dabiproject" => {
                let mut report = empty_validate_report(path, "project");
                let project_dir = path
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty());
                match project_dir {
                    Some(project_dir) => validate_project_dir(project_dir, &mut report),
                    None => report
                        .errors
                        .push("project manifest has no parent directory".to_owned()),
                }
                report
            }
            "dabiscene" => {
                let mut report = empty_validate_report(path, "scene");
                match dabi_scene::load_scene_file_envelope(path) {
                    Ok(file) => fill_validate_scene_counts(&mut report, &file),
                    Err(error) => {
                        report
                            .errors
                            .push(format!("load {}: {error}", path.display()));
                    }
                }
                report
            }
            "dabipak" => {
                let mut report = empty_validate_report(path, "pak");
                validate_pak(path, &mut report);
                report
            }
            _ => {
                let mut report = empty_validate_report(path, "unknown");
                report.errors.push(format!(
                    "unsupported validate target: {} (expected a project directory, .dabiproject, .dabiscene, or .dabipak)",
                    path.display()
                ));
                report
            }
        }
    } else {
        let mut report = empty_validate_report(path, "unknown");
        report
            .errors
            .push(format!("validate target not found: {}", path.display()));
        report
    };
    report.valid = report.errors.is_empty();
    report
}

/// One format this CLI actually dispatches (see
/// [`supported_formats`]): its extension/label, the capability
/// category (`"import"`, `"native"`, `"export"`, or `"cook"`), the
/// backend that implements it, and honest limit notes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatInfo {
    /// Extension or label (e.g. `"glb"`, `"dabipak"`, `"ktx2/bc7"`).
    pub format: String,
    /// Capability category: `"import"`, `"native"`, `"export"`, or
    /// `"cook"`.
    pub category: String,
    /// Implementing backend (function/crate that dispatches it).
    pub backend: String,
    /// Limits and exclusions that apply to this format.
    pub notes: String,
}

/// The `formats` listing: every [`FormatInfo`] this CLI dispatches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatsReport {
    /// Format entries in dispatch order (import, native, export,
    /// then cook).
    pub formats: Vec<FormatInfo>,
}

impl FormatsReport {
    /// Pretty-printed JSON form (the `formats --json` output).
    ///
    /// Serialization of this plain-data struct cannot fail in
    /// practice; the fallback keeps the CLI panic-free regardless.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Lists the formats this CLI actually dispatches, derived from the
/// real dispatch tables in this crate (there is no importer
/// registry in `dabi_import` to enumerate — `run_inspect`'s /
/// `run_import`'s extension dispatch and `run_export`'s /
/// `run_cook`'s cook targets are the source of truth, and unit
/// tests pin this list against them):
///
/// * **import** — exactly the extensions `run_inspect` accepts
///   (`glb`, `gltf`, `fbx`, `obj`, `usda`, `stl`, `ply`, `xyz`,
///   `wav`, `dabipak`), each with its `dabi_import` backend and
///   limits (binary USD rejected; `obj` sibling-MTL heuristic;
///   `wav` header-only; `dabipak` listed, not imported). The mesh
///   formats are also dispatched by `run_import` (backend strings
///   say so); `wav` is rejected there (no canonical scene) and
///   `dabipak` is not imported at all, so their backends stay
///   `run_inspect`-only. This list enumerates *formats*, not
///   commands, so `import`/`cook` add no rows of their own;
/// * **native** — `dabiproject` / `dabiscene` through
///   `dabi_scene`'s loaders;
/// * **export** — the `run_export` bundle (`dabipak`, plaintext
///   `export.json`, embedded-audio passthrough);
/// * **cook** — one `ktx2/<compression>` entry per
///   [`ExportTarget`] (the compression string is derived from
///   `ExportTarget::compression`, not hand-copied), with the
///   embedded-PNG/JPEG-only and external-texture-rejected limits
///   of `dabi_cook::cook_texture` as dispatched by `run_export`
///   and by the standalone-file `run_cook`.
#[must_use]
#[allow(clippy::too_many_lines)] // format table reads top-to-bottom in one place
pub fn supported_formats() -> Vec<FormatInfo> {
    fn info(format: &str, category: &str, backend: &str, notes: &str) -> FormatInfo {
        FormatInfo {
            format: format.to_owned(),
            category: category.to_owned(),
            backend: backend.to_owned(),
            notes: notes.to_owned(),
        }
    }
    let mut formats = vec![
        info(
            "glb",
            "import",
            "dabi_import::import_glb via run_inspect/run_import",
            "binary glTF 2.0 (GLB container)",
        ),
        info(
            "gltf",
            "import",
            "dabi_import::import_gltf via run_inspect/run_import",
            "external buffers loaded with URI containment; uri images are recorded external and never read",
        ),
        info(
            "fbx",
            "import",
            "dabi_import::import_fbx via run_inspect/run_import",
            "ufbx loader on native targets; the wasm target returns a typed unsupported error",
        ),
        info(
            "obj",
            "import",
            "dabi_import::import_obj via run_inspect/run_import",
            "sibling <stem>.mtl beside the .obj is used when present (no mtllib parsing)",
        ),
        info(
            "usda",
            "import",
            "dabi_import::import_usd via run_inspect/run_import",
            "USD ASCII subset (#usda) only; binary USD (.usd/.usdc/.usdz) is rejected with a typed error",
        ),
        info(
            "stl",
            "import",
            "dabi_import::import_stl via run_inspect/run_import",
            "ASCII and binary STL (binary detected by the 84+50*count size equation, winning over a 'solid' header); triangle soup with facet normals",
        ),
        info(
            "ply",
            "import",
            "dabi_import::import_ply via run_inspect/run_import",
            "ASCII PLY 1.0 via inspect (binary_little_endian via dabi_import::import_ply_bytes; binary_big_endian rejected); vertex colors parsed and ignored (no MeshData field)",
        ),
        info(
            "xyz",
            "import",
            "dabi_import::import_xyz via run_inspect/run_import",
            "plain-text XYZ point cloud (x y z per line, # comments); extra columns beyond x y z ignored with a diagnostic; no faces — not rendered as points in v1 (no point-list renderer)",
        ),
        info(
            "wav",
            "import",
            "dabi_import::import_wav via run_inspect",
            "header-only validation; samples decode at runtime (ADR-0011)",
        ),
        info(
            "dabipak",
            "import",
            "dabi_assets::PackReader via run_inspect",
            "listed only (entries and export manifest); not imported or decoded by inspect",
        ),
        info(
            "dabiproject",
            "native",
            "dabi_scene::load_project_manifest",
            "project manifest v1 (new/export/validate/open)",
        ),
        info(
            "dabiscene",
            "native",
            "dabi_scene::load_scene_file_envelope",
            "scene envelope v1 including the optional terrain spec",
        ),
        info(
            "dabipak",
            "export",
            "run_export (dabi_assets::build_pack)",
            "cooked bundle: scene entry plus export.json manifest entry, cooked textures, and audio passthrough entries",
        ),
        info(
            "export.json",
            "export",
            "run_export",
            "plaintext copy of the pack manifest entry, written beside assets.dabipak",
        ),
        info(
            "audio passthrough",
            "export",
            "run_export embedded-audio passthrough (ADR-0011)",
            "embedded clip bytes stored verbatim in the pack; external audio is rejected at export",
        ),
    ];
    for target in [ExportTarget::Desktop, ExportTarget::Mobile] {
        formats.push(FormatInfo {
            format: format!("ktx2/{}", target.compression().as_str()),
            category: "cook".to_owned(),
            backend: format!("dabi_cook::cook_texture via run_export/run_cook --target {target}"),
            notes: "embedded PNG/JPEG textures only (dabi_cook decode); external textures are rejected at export"
                .to_owned(),
        });
    }
    formats
}

/// The `dabi formats` report: [`supported_formats`] wrapped for
/// rendering/JSON (mirrors [`run_inspect`]'s summary shape).
#[must_use]
pub fn run_formats() -> FormatsReport {
    FormatsReport {
        formats: supported_formats(),
    }
}

/// Human-readable rendering of a [`FormatsReport`]: one
/// `format: <format> (<category>; <backend>): <notes>` line per
/// entry (mirrors [`render_inspect_human`]'s `key: value` style).
#[must_use]
pub fn render_formats_human(report: &FormatsReport) -> String {
    report
        .formats
        .iter()
        .map(|info| {
            format!(
                "format: {} ({}; {}): {}",
                info.format, info.category, info.backend, info.notes
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// File name of the editor binary (`dabi_editor`, the binary built
/// by `crates/dabi_editor`).
pub const EDITOR_BINARY_NAME: &str = "dabi_editor";

/// Environment variable pinning the editor binary for `dabi open`
/// (`$DABI_EDITOR_BIN`, mirroring `$DABI_RUNTIME_BIN` for `run`).
pub const EDITOR_BINARY_ENV_VAR: &str = "DABI_EDITOR_BIN";

/// Candidate editor-binary paths for `dabi open`, in the order they
/// are tried after the explicit `--editor-bin` path,
/// `$DABI_EDITOR_BIN`, and the sibling next to this binary (see
/// [`locate_editor_binary`]):
///
/// 1. `<hint>/target/release/dabi_editor` (plus the `.exe` variant
///    under `#[cfg(windows)]`),
/// 2. `<hint>/target/debug/dabi_editor` (plus its `.exe` variant),
/// 3. the bare name `dabi_editor` (cwd-relative; selected only
///    when the production `is_file` check succeeds for it — the
///    `$PATH` search is a separate candidate in
///    [`locate_editor_binary`]).
///
/// With no workspace hint, only the bare-name candidate(s) remain.
#[must_use]
pub fn editor_binary_candidates(workspace_root_hint: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(hint) = workspace_root_hint {
        candidates.push(hint.join("target/release").join(EDITOR_BINARY_NAME));
        #[cfg(windows)]
        candidates.push(hint.join("target/release/dabi_editor.exe"));
        candidates.push(hint.join("target/debug").join(EDITOR_BINARY_NAME));
        #[cfg(windows)]
        candidates.push(hint.join("target/debug/dabi_editor.exe"));
    }
    candidates.push(PathBuf::from(EDITOR_BINARY_NAME));
    #[cfg(windows)]
    candidates.push(PathBuf::from("dabi_editor.exe"));
    candidates
}

/// Locates the editor binary for `dabi open`, given an injected
/// existence checker (for hermetic tests). Mirrors
/// [`locate_runtime_binary_with`]'s precedence exactly:
///
/// 1. `explicit` (`--editor-bin`): returned when it exists; an
///    explicit path that does not exist is an `Err` naming it (no
///    fall-through).
/// 2. `env_bin` (`$DABI_EDITOR_BIN`): same must-exist rule, with
///    an `Err` naming the variable and path.
/// 3. `candidates` in order: the first existing candidate wins.
///
/// When nothing exists, the error says to build it first with
/// `cargo build -p dabi_editor --release`, or to pass
/// `--editor-bin <path>`.
pub fn locate_editor_binary_with(
    explicit: Option<&Path>,
    env_bin: Option<&Path>,
    candidates: &[PathBuf],
    exists: impl Fn(&Path) -> bool,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if exists(path) {
            return Ok(path.to_path_buf());
        }
        return Err(format!(
            "editor binary not found: --editor-bin {} does not exist",
            path.display()
        ));
    }
    if let Some(path) = env_bin {
        if exists(path) {
            return Ok(path.to_path_buf());
        }
        return Err(format!(
            "editor binary not found: $DABI_EDITOR_BIN {} does not exist",
            path.display()
        ));
    }
    if let Some(found) = candidates
        .iter()
        .find(|candidate| exists(candidate.as_path()))
    {
        return Ok(found.clone());
    }
    Err(
        "editor binary not found: build it first with `cargo build -p dabi_editor --release`, or pass --editor-bin <path>"
            .to_owned(),
    )
}

/// Locates the editor binary for `dabi open` in production:
///
/// reads `$DABI_EDITOR_BIN` (via [`EDITOR_BINARY_ENV_VAR`]; empty
/// values ignored) and builds the candidate list as:
///
/// 1. a `dabi_editor` sibling next to this executable
///    (`std::env::current_exe`'s parent — the `cargo build` layout
///    puts both binaries in the same `target/<profile>` directory;
///    `.exe` variant included on Windows),
/// 2. [`editor_binary_candidates`] for `workspace_root_hint`
///    (release, debug, bare name),
/// 3. `dabi_editor` found on `$PATH` (`find_named_on_path`).
///
/// The production existence check is `is_file`.
///
/// # Errors
///
/// See [`locate_editor_binary_with`] for precedence and messages.
pub fn locate_editor_binary(
    explicit: Option<&Path>,
    workspace_root_hint: Option<&Path>,
) -> Result<PathBuf, String> {
    let env_bin = non_empty_var(EDITOR_BINARY_ENV_VAR);
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(EDITOR_BINARY_NAME));
        #[cfg(windows)]
        candidates.push(dir.join("dabi_editor.exe"));
    }
    candidates.extend(editor_binary_candidates(workspace_root_hint));
    if let Some(on_path) = find_named_on_path(
        std::env::var_os("PATH").as_deref(),
        EDITOR_BINARY_NAME,
        Path::is_file,
    ) {
        candidates.push(on_path);
    }
    locate_editor_binary_with(explicit, env_bin.as_deref(), &candidates, Path::is_file)
}

/// How [`run_open`] launches the editor on its target (mirrors the
/// editor binary's own `--project`/`--model` startup-source flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenMode {
    /// Target is a directory: the editor gets `--project <dir>`.
    Project,
    /// Target is a file: the editor gets `--model <file>`.
    Model,
}

impl OpenMode {
    /// Stable lowercase label (`"project"` / `"model"`), used in
    /// CLI output.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Model => "model",
        }
    }
}

impl fmt::Display for OpenMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Summary of one [`run_open`] editor launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenSummary {
    /// The located editor binary that was launched.
    pub editor_bin: PathBuf,
    /// The target path passed to the editor.
    pub target: PathBuf,
    /// Launch mode (`--project` for a directory, `--model` for a
    /// file).
    pub mode: OpenMode,
    /// The editor child's exit code (`-1` when killed by a signal;
    /// `dabi open` maps that to process exit `1`).
    pub exit_code: i32,
}

/// Human-readable rendering of an [`OpenSummary`]: one
/// `key: value` line per field (mirrors [`render_export_human`]).
#[must_use]
pub fn render_open_human(summary: &OpenSummary) -> String {
    [
        format!("editor: {}", summary.editor_bin.display()),
        format!("mode: {}", summary.mode),
        format!("target: {}", summary.target.display()),
        format!("exit_code: {}", summary.exit_code),
    ]
    .join("\n")
}

/// Derives the workspace-root hint for [`run_open`]: search up from
/// the target itself (a directory target) or its parent (a file
/// target), canonicalizing first so ancestors are real, then fall
/// back to the current directory.
fn derive_editor_workspace_hint(target: &Path) -> Option<PathBuf> {
    let start = if target.is_dir() {
        target.to_path_buf()
    } else {
        target
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    };
    let start = std::fs::canonicalize(&start).unwrap_or(start);
    if let Some(root) = find_workspace_root(&start) {
        return Some(root);
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    find_workspace_root(&cwd)
}

/// Launches the `dabi_editor` binary on `target` and returns the
/// [`OpenSummary`] (including the child's exit code).
///
/// Order (documented, unit-tested, mirroring [`run_scene_opts`]):
/// the target is validated first — a directory launches with
/// `--project <dir>`, a regular file with `--model <file>`, and
/// anything else is `Err("target not found: <path>")` before any
/// binary locate or spawn. The binary is then located by
/// [`locate_editor_binary`] (explicit `editor_bin`, then
/// `$DABI_EDITOR_BIN`, then sibling/workspace/`$PATH` candidates;
/// the workspace hint is derived by
/// `derive_editor_workspace_hint`). The child inherits this
/// process's stdin/stdout/stderr and is waited on; its exit code
/// is recorded via `exit_code_of` (`-1` when killed by a signal).
/// No editor flags beyond the startup source are forwarded in v1.
///
/// # Errors
///
/// `Err("target not found: <path>")` when `target` is neither an
/// existing directory nor a file; the [`locate_editor_binary_with`]
/// error when no usable editor binary exists (there is no silent
/// fallback — a missing editor is a loud failure); or
/// `"failed to launch editor <bin>: <error>"` when the spawn
/// itself fails.
pub fn run_open(target: &Path, editor_bin: Option<&Path>) -> Result<OpenSummary, String> {
    let mode = if target.is_dir() {
        OpenMode::Project
    } else if target.is_file() {
        OpenMode::Model
    } else {
        return Err(format!("target not found: {}", target.display()));
    };
    let hint = derive_editor_workspace_hint(target);
    let bin = locate_editor_binary(editor_bin, hint.as_deref())?;
    let mut command = Command::new(&bin);
    match mode {
        OpenMode::Project => command.arg("--project"),
        OpenMode::Model => command.arg("--model"),
    }
    .arg(target);
    let status = command
        .status()
        .map_err(|error| format!("failed to launch editor {}: {error}", bin.display()))?;
    Ok(OpenSummary {
        editor_bin: bin,
        target: target.to_path_buf(),
        mode,
        exit_code: exit_code_of(status),
    })
}

/// Parsed top-level command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    /// `dabi doctor [--json] [--strict] [--project <path>]`.
    Doctor {
        /// Emit the JSON report instead of the human rendering.
        json: bool,
        /// Exit 1 when any check warns.
        strict: bool,
        /// Explicit project directory, if given.
        project: Option<PathBuf>,
    },
    /// `dabi inspect <path> [--json]`.
    Inspect {
        /// Asset path to inspect.
        path: PathBuf,
        /// Emit the JSON summary instead of the human rendering.
        json: bool,
    },
    /// `dabi new <dir> [--terrain] [--template <name>]`.
    New {
        /// Target project directory.
        dir: PathBuf,
        /// Also scaffold the starter scene with the default
        /// terrain spec (`--terrain`).
        terrain: bool,
        /// Starter-scene variant (`--template`; default
        /// [`ProjectTemplate::Empty`]). Combined with `terrain`
        /// via [`NewOptions::effective_terrain`] at scaffold time.
        template: ProjectTemplate,
    },
    /// `dabi export <project> [--target desktop|mobile] [--out <dir>] [--bundle [--build-release]] [--runtime-bin <path>]`.
    Export {
        /// Project directory to export.
        project: PathBuf,
        /// Cook target (desktop by default).
        target: ExportTarget,
        /// Output directory, or `None` for `<project>/dist`.
        out: Option<PathBuf>,
        /// Also copy the located runtime binary next to the pack.
        bundle: bool,
        /// With `--bundle`, build `dabi_runtime` in release mode
        /// first unless `--runtime-bin`/`$DABI_RUNTIME_BIN` pins a
        /// binary (see [`run_export_opts`]). Parses without
        /// `--bundle` but is then ignored (documented no-op).
        build_release: bool,
        /// Explicit runtime binary to copy with `--bundle`, or
        /// `None` to locate/build via `$DABI_RUNTIME_BIN`,
        /// `--build-release`, then workspace candidates (see
        /// [`run_export_opts`]). Only consulted when `bundle` is
        /// true.
        runtime_bin: Option<PathBuf>,
    },
    /// `dabi run <scene> [--runtime-bin <path>] [--save-slot <name> [--slot-dir <dir>]]`.
    Run {
        /// Scene path passed as the first argument to the runtime.
        scene: PathBuf,
        /// Explicit runtime binary to launch, or `None` to locate
        /// via `$DABI_RUNTIME_BIN`/workspace candidates (see
        /// [`run_scene_opts`]).
        runtime_bin: Option<PathBuf>,
        /// Save-on-exit slot name (`--save-slot`), forwarded to
        /// the runtime after the scene; `None` for a plain run.
        save_slot: Option<String>,
        /// Save slot directory (`--slot-dir`), forwarded after
        /// `--save-slot` when given; requires `save_slot` (the
        /// parser rejects it alone as a usage error).
        slot_dir: Option<PathBuf>,
    },
    /// `dabi validate <path> [--json]`.
    Validate {
        /// Project directory / `.dabiproject` / `.dabiscene` /
        /// `.dabipak` path to validate.
        path: PathBuf,
        /// Emit the JSON report instead of the human rendering.
        json: bool,
    },
    /// `dabi formats [--json]`.
    Formats {
        /// Emit the JSON listing instead of the human rendering.
        json: bool,
    },
    /// `dabi open <project> [--editor-bin <path>]`.
    Open {
        /// Project directory (or model file) to open in the editor.
        target: PathBuf,
        /// Explicit editor binary to launch, or `None` to locate
        /// via `$DABI_EDITOR_BIN`/sibling/workspace/`$PATH`
        /// candidates (see [`run_open`]).
        editor_bin: Option<PathBuf>,
    },
    /// `dabi import <asset-file> --project <dir> [--out-scene <relative/path.dabiscene>] [--force] [--json]`.
    Import {
        /// Asset file to import (dispatched by extension; see
        /// [`run_import`]).
        asset: PathBuf,
        /// Project directory to import into (must contain a
        /// loadable `.dabiproject` manifest).
        project: PathBuf,
        /// Destination scene path relative to `<project>/scenes/`,
        /// or `None` for `<asset file stem>.dabiscene` (see
        /// [`run_import`]).
        out_scene: Option<PathBuf>,
        /// Overwrite the destination scene if it exists.
        force: bool,
        /// Emit the JSON summary instead of the human rendering.
        json: bool,
    },
    /// `dabi cook <texture-file> --out <file.ktx2> [--target desktop|mobile] [--force] [--json]`.
    Cook {
        /// Image file to cook (PNG/JPEG; see [`run_cook`]).
        input: PathBuf,
        /// Output `.ktx2` file (parent must already exist).
        out: PathBuf,
        /// Cook target (desktop by default).
        target: ExportTarget,
        /// Overwrite the output file if it exists.
        force: bool,
        /// Emit the JSON report instead of the human rendering.
        json: bool,
    },
    /// `dabi --help` / `dabi -h` / `dabi doctor --help`.
    Help,
    /// `dabi --version`.
    Version,
}

/// A usage error (printed with [`USAGE`] to stderr, exit 2). The
/// variants are part of the unit-tested CLI contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsageError {
    /// No command was given at all.
    MissingCommand,
    /// The first argument is not a known command.
    UnknownCommand(String),
    /// An unrecognised flag was given.
    UnknownFlag(String),
    /// A flag requiring a value was given without one.
    MissingFlagValue(&'static str),
    /// A positional argument was given where none is accepted.
    UnexpectedArgument(String),
    /// A required positional argument was not given. The payload is
    /// its placeholder spelling (e.g. `"<path>"`, `"<dir>"`).
    MissingArgument(&'static str),
    /// A flag was given a value outside its accepted set. Payloads
    /// are the flag spelling (e.g. `"--target"`) and the offending
    /// value verbatim.
    InvalidFlagValue(&'static str, String),
    /// A flag was given without another flag it requires. Payloads
    /// are the given flag and the required flag (e.g. `"--slot-dir"`
    /// requires `"--save-slot"` for `dabi run`).
    RequiresFlag(&'static str, &'static str),
    /// A flag that must be given was absent (payload: the flag
    /// spelling, e.g. `"--project"` for `dabi import`, `"--out"`
    /// for `dabi cook`).
    MissingRequiredFlag(&'static str),
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingCommand => {
                write!(
                    f,
                    "missing command (expected `doctor`, `inspect`, `new`, `export`, `run`, `validate`, `formats`, `open`, `import`, or `cook`)"
                )
            }
            Self::UnknownCommand(command) => write!(f, "unknown command: {command}"),
            Self::UnknownFlag(flag) => write!(f, "unknown flag: {flag}"),
            Self::MissingFlagValue(flag) => write!(f, "flag {flag} requires a value"),
            Self::UnexpectedArgument(arg) => write!(f, "unexpected argument: {arg}"),
            Self::MissingArgument(arg) => write!(f, "missing argument: expected {arg}"),
            Self::InvalidFlagValue(flag, value) if *flag == "--template" => {
                write!(
                    f,
                    "invalid value {value:?} for flag {flag} (expected one of: {})",
                    PROJECT_TEMPLATE_NAMES.join(", ")
                )
            }
            Self::InvalidFlagValue(flag, value) => {
                write!(f, "invalid value {value:?} for flag {flag}")
            }
            Self::RequiresFlag(flag, required) => {
                write!(f, "flag {flag} requires {required}")
            }
            Self::MissingRequiredFlag(flag) => {
                write!(f, "missing required flag: {flag}")
            }
        }
    }
}

impl std::error::Error for UsageError {}

/// Parses command-line arguments (excluding the program name).
///
/// Hand-written (no `clap` dependency): top level accepts
/// `--help`/`-h`, `--version`, and the `doctor`, `inspect`, `new`,
/// `export`, `run`, `validate`, `formats`, `open`, `import`, and
/// `cook` subcommands;
/// `doctor` accepts `--json`,
/// `--strict`, `--project <path>` (or `--project=<path>`), and
/// `--help`/`-h`; `inspect` accepts one positional `<path>` plus
/// `--json` and `--help`/`-h`; `new` accepts one positional `<dir>`
/// plus `--terrain` (a boolean flag, before or after the
/// positional; repeating it is idempotent, like `--bundle`) and
/// `--template <name>` in space or `=` form (one of
/// [`PROJECT_TEMPLATE_NAMES`]; duplicate: last wins, like
/// `--target`), and
/// `--help`/`-h`; `export` accepts one positional `<project>`
/// plus `--target desktop|mobile` (default desktop), `--out <dir>`,
/// `--bundle`, `--build-release` (parses without `--bundle`, then
/// ignored), and `--runtime-bin <path>` (space or `=` forms for
/// the value flags) and `--help`/`-h`; `run` accepts one positional
/// `<scene>` plus `--runtime-bin <path>`, `--save-slot <name>`, and
/// `--slot-dir <dir>` (space or `=` form for the value flags) and
/// `--help`/`-h`; `validate` accepts one positional `<path>` plus
/// `--json` and `--help`/`-h`; `formats` accepts `--json` and
/// `--help`/`-h` only (no positional); `open` accepts one
/// positional `<project>` plus `--editor-bin <path>` (space or `=`
/// form) and `--help`/`-h`; `import` accepts one positional
/// `<asset-file>` plus the required `--project <dir>`, optional
/// `--out-scene <relative/path>`, and the boolean `--force` /
/// `--json` flags (space or `=` form for the value flags);
/// `cook` accepts one positional `<texture-file>` plus the
/// required `--out <file.ktx2>`, `--target desktop|mobile`
/// (default desktop), and the boolean `--force` / `--json` flags
/// (space or `=` form for the value flags). Both accept
/// `--help`/`-h`. Anything else is a [`UsageError`]; a missing
/// required flag is [`UsageError::MissingRequiredFlag`] and an
/// empty required-flag value is [`UsageError::InvalidFlagValue`].
/// Duplicate flags: the last one wins. For `run`, `--slot-dir`
/// without `--save-slot` is a usage error, as are empty
/// `--save-slot` / `--slot-dir` values; the slot name's other
/// validation is the runtime's (see [`RunOptions`]).
pub fn parse_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let Some((first, rest)) = args.split_first() else {
        return Err(UsageError::MissingCommand);
    };
    match first.as_str() {
        "--help" | "-h" => Ok(CliCommand::Help),
        "--version" | "-V" => Ok(CliCommand::Version),
        "doctor" => parse_doctor_args(rest),
        "inspect" => parse_inspect_args(rest),
        "new" => parse_new_args(rest),
        "export" => parse_export_args(rest),
        "run" => parse_run_args(rest),
        "validate" => parse_validate_args(rest),
        "formats" => parse_formats_args(rest),
        "open" => parse_open_args(rest),
        "import" => parse_import_args(rest),
        "cook" => parse_cook_args(rest),
        other if other.starts_with('-') => Err(UsageError::UnknownFlag(other.to_owned())),
        other => Err(UsageError::UnknownCommand(other.to_owned())),
    }
}

/// Parses the arguments after the `doctor` subcommand.
fn parse_doctor_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut json = false;
    let mut strict = false;
    let mut project: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--json" => json = true,
            "--strict" => strict = true,
            "--project" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--project"))?;
                project = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--project=") => {
                project = Some(PathBuf::from(&arg["--project=".len()..]));
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    Ok(CliCommand::Doctor {
        json,
        strict,
        project,
    })
}

/// Parses the arguments after the `inspect` subcommand: one
/// positional `<path>` (required) plus `--json` before or after it.
fn parse_inspect_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut json = false;
    let mut path: Option<PathBuf> = None;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--json" => json = true,
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if path.is_none() => path = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let path = path.ok_or(UsageError::MissingArgument("<path>"))?;
    Ok(CliCommand::Inspect { path, json })
}

/// Parses the arguments after the `new` subcommand: one positional
/// `<dir>` (required) plus `--terrain` (boolean, before or after
/// the positional; repeating it simply sets it again, mirroring
/// `--bundle`/`--json` handling), `--template <name>` in space or
/// `=` form (one of [`PROJECT_TEMPLATE_NAMES`]; a missing value is
/// [`UsageError::MissingFlagValue`], an unknown name — including
/// `mobile`, see [`ProjectTemplate`] — is
/// [`UsageError::InvalidFlagValue`]; duplicates: last wins,
/// mirroring `--target`/`--out`), and `--help`/`-h`. No `=` form
/// for the boolean `--terrain`: boolean flags elsewhere in this
/// parser take no value.
fn parse_new_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut dir: Option<PathBuf> = None;
    let mut terrain = false;
    let mut template = ProjectTemplate::Empty;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--terrain" => terrain = true,
            "--template" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--template"))?;
                template = ProjectTemplate::parse(value)
                    .ok_or_else(|| UsageError::InvalidFlagValue("--template", value.clone()))?;
            }
            _ if arg.starts_with("--template=") => {
                let value = &arg["--template=".len()..];
                template = ProjectTemplate::parse(value)
                    .ok_or_else(|| UsageError::InvalidFlagValue("--template", value.to_owned()))?;
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if dir.is_none() => dir = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let dir = dir.ok_or(UsageError::MissingArgument("<dir>"))?;
    Ok(CliCommand::New {
        dir,
        terrain,
        template,
    })
}

/// Parses the arguments after the `export` subcommand: one
/// positional `<project>` (required) plus `--target desktop|mobile`
/// (default desktop), `--out <dir>`, `--bundle`, `--build-release`
/// (a boolean flag; parses without `--bundle` and is then ignored
/// by `run_export_opts`, documented there), and
/// `--runtime-bin <path>`, in space or `=` form (for the value
/// flags), before or after the positional. Duplicate flags: last
/// wins (matching the existing `--target`/`--out` handling).
fn parse_export_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut project: Option<PathBuf> = None;
    let mut target = ExportTarget::Desktop;
    let mut out: Option<PathBuf> = None;
    let mut bundle = false;
    let mut build_release = false;
    let mut runtime_bin: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--target" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--target"))?;
                target = ExportTarget::parse(value)
                    .ok_or_else(|| UsageError::InvalidFlagValue("--target", value.clone()))?;
            }
            "--out" => {
                let value = iter.next().ok_or(UsageError::MissingFlagValue("--out"))?;
                out = Some(PathBuf::from(value));
            }
            "--bundle" => bundle = true,
            "--build-release" => build_release = true,
            "--runtime-bin" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--runtime-bin"))?;
                runtime_bin = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--target=") => {
                let value = &arg["--target=".len()..];
                target = ExportTarget::parse(value)
                    .ok_or_else(|| UsageError::InvalidFlagValue("--target", value.to_owned()))?;
            }
            _ if arg.starts_with("--out=") => {
                out = Some(PathBuf::from(&arg["--out=".len()..]));
            }
            _ if arg.starts_with("--runtime-bin=") => {
                runtime_bin = Some(PathBuf::from(&arg["--runtime-bin=".len()..]));
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if project.is_none() => project = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let project = project.ok_or(UsageError::MissingArgument("<project>"))?;
    Ok(CliCommand::Export {
        project,
        target,
        out,
        bundle,
        build_release,
        runtime_bin,
    })
}

/// Parses the arguments after the `run` subcommand: one positional
/// `<scene>` (required) plus `--runtime-bin <path>`,
/// `--save-slot <name>`, and `--slot-dir <dir>` in space or `=`
/// form, before or after the positional. Duplicate value flags:
/// last wins (matching the existing `--target`/`--out`/
/// `--runtime-bin` handling; a repeated `--save-slot`/`--slot-dir`
/// therefore forwards only its final value once, unlike the
/// runtime binary's own duplicate rejection). Cross-flag rule,
/// mirroring the runtime parser: `--slot-dir` without
/// `--save-slot` is a [`UsageError::RequiresFlag`]; the missing
/// `<scene>` error takes precedence over it (the runtime likewise
/// requires the scene path first). Empty `--save-slot`/
/// `--slot-dir` values (space or `=` form) are
/// [`UsageError::InvalidFlagValue`]; a missing value is
/// [`UsageError::MissingFlagValue`]. The slot name's charset/
/// length validation stays the runtime's. No other runtime flags
/// (`--headless-smoke`, `--clip`, …) are accepted or forwarded
/// in v1.
fn parse_run_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut scene: Option<PathBuf> = None;
    let mut runtime_bin: Option<PathBuf> = None;
    let mut save_slot: Option<String> = None;
    let mut slot_dir: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--runtime-bin" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--runtime-bin"))?;
                runtime_bin = Some(PathBuf::from(value));
            }
            "--save-slot" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--save-slot"))?;
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--save-slot", value.clone()));
                }
                save_slot = Some(value.clone());
            }
            "--slot-dir" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--slot-dir"))?;
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--slot-dir", value.clone()));
                }
                slot_dir = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--runtime-bin=") => {
                runtime_bin = Some(PathBuf::from(&arg["--runtime-bin=".len()..]));
            }
            _ if arg.starts_with("--save-slot=") => {
                let value = &arg["--save-slot=".len()..];
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue(
                        "--save-slot",
                        value.to_owned(),
                    ));
                }
                save_slot = Some(value.to_owned());
            }
            _ if arg.starts_with("--slot-dir=") => {
                let value = &arg["--slot-dir=".len()..];
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--slot-dir", value.to_owned()));
                }
                slot_dir = Some(PathBuf::from(value));
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if scene.is_none() => scene = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let scene = scene.ok_or(UsageError::MissingArgument("<scene>"))?;
    if slot_dir.is_some() && save_slot.is_none() {
        return Err(UsageError::RequiresFlag("--slot-dir", "--save-slot"));
    }
    Ok(CliCommand::Run {
        scene,
        runtime_bin,
        save_slot,
        slot_dir,
    })
}

/// Parses the arguments after the `validate` subcommand: one
/// positional `<path>` (required) plus `--json` before or after it
/// (mirrors `parse_inspect_args`).
fn parse_validate_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut json = false;
    let mut path: Option<PathBuf> = None;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--json" => json = true,
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if path.is_none() => path = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let path = path.ok_or(UsageError::MissingArgument("<path>"))?;
    Ok(CliCommand::Validate { path, json })
}

/// Parses the arguments after the `formats` subcommand: `--json`
/// only (no positional; mirroring `doctor`'s flag-only shape).
fn parse_formats_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--json" => json = true,
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    Ok(CliCommand::Formats { json })
}

/// Parses the arguments after the `open` subcommand: one positional
/// `<project>` (required) plus `--editor-bin <path>` in space or
/// `=` form, before or after the positional. Duplicate
/// `--editor-bin`: last wins (mirroring `--runtime-bin`).
fn parse_open_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut target: Option<PathBuf> = None;
    let mut editor_bin: Option<PathBuf> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--editor-bin" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--editor-bin"))?;
                editor_bin = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--editor-bin=") => {
                editor_bin = Some(PathBuf::from(&arg["--editor-bin=".len()..]));
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if target.is_none() => target = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let target = target.ok_or(UsageError::MissingArgument("<project>"))?;
    Ok(CliCommand::Open { target, editor_bin })
}

/// Parses the arguments after the `import` subcommand: one
/// positional `<asset-file>` (required) plus `--project <dir>`
/// (required), `--out-scene <relative/path>`, and the boolean
/// `--force` / `--json` flags, in space or `=` form for the value
/// flags, before or after the positional. Duplicate flags: last
/// wins (mirroring `--target`/`--out`). The missing-positional
/// error takes precedence over the missing-required-flag error
/// (mirroring `run`'s scene-before-cross-flag rule); an empty
/// `--project` / `--out-scene` value is
/// [`UsageError::InvalidFlagValue`]. Boolean flags take no `=`
/// value (`--force=true` is an unknown flag, like `--terrain=true`
/// for `new`). The `--out-scene` path itself is validated by
/// [`run_import`] (traversal is a runtime error, exit 1, not a
/// usage error).
fn parse_import_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut asset: Option<PathBuf> = None;
    let mut project: Option<PathBuf> = None;
    let mut out_scene: Option<PathBuf> = None;
    let mut force = false;
    let mut json = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--json" => json = true,
            "--force" => force = true,
            "--project" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--project"))?;
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--project", value.clone()));
                }
                project = Some(PathBuf::from(value));
            }
            "--out-scene" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--out-scene"))?;
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--out-scene", value.clone()));
                }
                out_scene = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--project=") => {
                let value = &arg["--project=".len()..];
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--project", value.to_owned()));
                }
                project = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--out-scene=") => {
                let value = &arg["--out-scene=".len()..];
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue(
                        "--out-scene",
                        value.to_owned(),
                    ));
                }
                out_scene = Some(PathBuf::from(value));
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if asset.is_none() => asset = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let asset = asset.ok_or(UsageError::MissingArgument("<asset-file>"))?;
    let project = project.ok_or(UsageError::MissingRequiredFlag("--project"))?;
    Ok(CliCommand::Import {
        asset,
        project,
        out_scene,
        force,
        json,
    })
}

/// Parses the arguments after the `cook` subcommand: one
/// positional `<texture-file>` (required) plus `--out <file.ktx2>`
/// (required), `--target desktop|mobile` (default desktop), and
/// the boolean `--force` / `--json` flags, in space or `=` form
/// for the value flags, before or after the positional. Duplicate
/// flags: last wins (mirroring `export`). The missing-positional
/// error takes precedence over the missing-required-flag error;
/// an empty `--out` value is [`UsageError::InvalidFlagValue`].
/// Boolean flags take no `=` value.
fn parse_cook_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let mut input: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut target = ExportTarget::Desktop;
    let mut force = false;
    let mut json = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--json" => json = true,
            "--force" => force = true,
            "--out" => {
                let value = iter.next().ok_or(UsageError::MissingFlagValue("--out"))?;
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--out", value.clone()));
                }
                out = Some(PathBuf::from(value));
            }
            "--target" => {
                let value = iter
                    .next()
                    .ok_or(UsageError::MissingFlagValue("--target"))?;
                target = ExportTarget::parse(value)
                    .ok_or_else(|| UsageError::InvalidFlagValue("--target", value.clone()))?;
            }
            _ if arg.starts_with("--out=") => {
                let value = &arg["--out=".len()..];
                if value.is_empty() {
                    return Err(UsageError::InvalidFlagValue("--out", value.to_owned()));
                }
                out = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--target=") => {
                let value = &arg["--target=".len()..];
                target = ExportTarget::parse(value)
                    .ok_or_else(|| UsageError::InvalidFlagValue("--target", value.to_owned()))?;
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(UsageError::UnknownFlag(arg.clone()));
            }
            _ if input.is_none() => input = Some(PathBuf::from(arg)),
            _ => return Err(UsageError::UnexpectedArgument(arg.clone())),
        }
    }
    let input = input.ok_or(UsageError::MissingArgument("<texture-file>"))?;
    let out = out.ok_or(UsageError::MissingRequiredFlag("--out"))?;
    Ok(CliCommand::Cook {
        input,
        out,
        target,
        force,
        json,
    })
}

/// Collects `std::env::args_os()` (skipping the program name) as
/// lossy strings for [`parse_args`].
#[must_use]
pub fn collect_args() -> Vec<String> {
    std::env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

/// Owned `OsString` argument list, for callers that prefer it
/// (mirrors the import worker's parsing input shape).
#[must_use]
pub fn os_args_to_strings(args: &[OsString]) -> Vec<String> {
    args.iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn strings(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    fn doctor(json: bool, strict: bool, project: Option<&str>) -> CliCommand {
        CliCommand::Doctor {
            json,
            strict,
            project: project.map(PathBuf::from),
        }
    }

    fn inspect(path: &str, json: bool) -> CliCommand {
        CliCommand::Inspect {
            path: PathBuf::from(path),
            json,
        }
    }

    fn new_project(dir: &str) -> CliCommand {
        CliCommand::New {
            dir: PathBuf::from(dir),
            terrain: false,
            template: ProjectTemplate::Empty,
        }
    }

    fn new_project_terrain(dir: &str) -> CliCommand {
        CliCommand::New {
            dir: PathBuf::from(dir),
            terrain: true,
            template: ProjectTemplate::Empty,
        }
    }

    fn synthetic_check(status: CheckStatus) -> Check {
        Check {
            name: "synthetic".to_owned(),
            status,
            detail: "synthetic detail".to_owned(),
            remediation: None,
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("dabi_cli_{tag}_{}_{n}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    // -- Argument parsing table --

    #[test]
    fn parse_doctor_minimal() {
        assert_eq!(
            parse_args(&strings(&["doctor"])),
            Ok(doctor(false, false, None))
        );
    }

    #[test]
    fn parse_doctor_flags() {
        assert_eq!(
            parse_args(&strings(&["doctor", "--json", "--strict"])),
            Ok(doctor(true, true, None))
        );
        assert_eq!(
            parse_args(&strings(&["doctor", "--strict", "--json"])),
            Ok(doctor(true, true, None))
        );
    }

    #[test]
    fn parse_doctor_project_space_and_equals_forms() {
        assert_eq!(
            parse_args(&strings(&["doctor", "--project", "/some/project"])),
            Ok(doctor(false, false, Some("/some/project")))
        );
        assert_eq!(
            parse_args(&strings(&["doctor", "--json", "--project=/some/project"])),
            Ok(doctor(true, false, Some("/some/project")))
        );
    }

    #[test]
    fn parse_help_and_version() {
        for parts in [&["--help"][..], &["-h"][..], &["doctor", "--help"][..]] {
            assert_eq!(
                parse_args(&strings(parts)),
                Ok(CliCommand::Help),
                "args: {parts:?}"
            );
        }
        assert_eq!(
            parse_args(&strings(&["--version"])),
            Ok(CliCommand::Version)
        );
    }

    #[test]
    fn parse_missing_command_is_usage_error() {
        assert_eq!(parse_args(&[]), Err(UsageError::MissingCommand));
        assert_eq!(
            parse_args(&strings(&["--bogus"])),
            Err(UsageError::UnknownFlag("--bogus".to_owned()))
        );
    }

    #[test]
    fn parse_unknown_command_is_usage_error() {
        assert_eq!(
            parse_args(&strings(&["bogus"])),
            Err(UsageError::UnknownCommand("bogus".to_owned()))
        );
    }

    #[test]
    fn parse_doctor_unknown_flag_is_usage_error() {
        assert_eq!(
            parse_args(&strings(&["doctor", "--bogus"])),
            Err(UsageError::UnknownFlag("--bogus".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["doctor", "--json", "-z"])),
            Err(UsageError::UnknownFlag("-z".to_owned()))
        );
    }

    #[test]
    fn parse_doctor_missing_project_value_is_usage_error() {
        assert_eq!(
            parse_args(&strings(&["doctor", "--project"])),
            Err(UsageError::MissingFlagValue("--project"))
        );
        assert_eq!(
            parse_args(&strings(&["doctor", "--json", "--project"])),
            Err(UsageError::MissingFlagValue("--project"))
        );
    }

    #[test]
    fn parse_doctor_positional_is_usage_error() {
        assert_eq!(
            parse_args(&strings(&["doctor", "extra"])),
            Err(UsageError::UnexpectedArgument("extra".to_owned()))
        );
    }

    #[test]
    fn parse_inspect_variants() {
        assert_eq!(
            parse_args(&strings(&["inspect", "fixtures/glb/Box.glb"])),
            Ok(inspect("fixtures/glb/Box.glb", false))
        );
        assert_eq!(
            parse_args(&strings(&["inspect", "Box.glb", "--json"])),
            Ok(inspect("Box.glb", true))
        );
        assert_eq!(
            parse_args(&strings(&["inspect", "--json", "Box.glb"])),
            Ok(inspect("Box.glb", true))
        );
        assert_eq!(
            parse_args(&strings(&["inspect", "--help"])),
            Ok(CliCommand::Help)
        );
    }

    #[test]
    fn parse_inspect_missing_path_is_usage_error() {
        assert_eq!(
            parse_args(&strings(&["inspect"])),
            Err(UsageError::MissingArgument("<path>"))
        );
        assert_eq!(
            parse_args(&strings(&["inspect", "--json"])),
            Err(UsageError::MissingArgument("<path>"))
        );
    }

    #[test]
    fn parse_inspect_unknown_flag_and_extra_arg_are_usage_errors() {
        assert_eq!(
            parse_args(&strings(&["inspect", "Box.glb", "--bogus"])),
            Err(UsageError::UnknownFlag("--bogus".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["inspect", "--strict", "Box.glb"])),
            Err(UsageError::UnknownFlag("--strict".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["inspect", "a.glb", "b.glb"])),
            Err(UsageError::UnexpectedArgument("b.glb".to_owned()))
        );
    }

    #[test]
    fn parse_new_variants() {
        assert_eq!(
            parse_args(&strings(&["new", "my-game"])),
            Ok(new_project("my-game"))
        );
        assert_eq!(
            parse_args(&strings(&["new", "a/b/c"])),
            Ok(new_project("a/b/c"))
        );
        assert_eq!(
            parse_args(&strings(&["new", "--help"])),
            Ok(CliCommand::Help)
        );
    }

    #[test]
    fn parse_new_terrain_flag_variants() {
        // Before or after the positional; repeating the boolean
        // flag is idempotent (mirrors `--bundle`/`--json`).
        for args in [
            &["new", "my-game", "--terrain"][..],
            &["new", "--terrain", "my-game"][..],
            &["new", "--terrain", "my-game", "--terrain"][..],
        ] {
            assert_eq!(
                parse_args(&strings(args)),
                Ok(new_project_terrain("my-game")),
                "args: {args:?}"
            );
        }
        assert_eq!(
            parse_args(&strings(&["new", "--terrain"])),
            Err(UsageError::MissingArgument("<dir>"))
        );
        assert_eq!(
            parse_args(&strings(&["new", "my-game", "--terrain=true"])),
            Err(UsageError::UnknownFlag("--terrain=true".to_owned()))
        );
    }

    #[test]
    fn parse_new_missing_dir_and_unknown_flag_are_usage_errors() {
        assert_eq!(
            parse_args(&strings(&["new"])),
            Err(UsageError::MissingArgument("<dir>"))
        );
        assert_eq!(
            parse_args(&strings(&["new", "--json", "my-game"])),
            Err(UsageError::UnknownFlag("--json".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["new", "a", "b"])),
            Err(UsageError::UnexpectedArgument("b".to_owned()))
        );
    }

    fn export(project: &str, target: ExportTarget, out: Option<&str>) -> CliCommand {
        CliCommand::Export {
            project: PathBuf::from(project),
            target,
            out: out.map(PathBuf::from),
            bundle: false,
            build_release: false,
            runtime_bin: None,
        }
    }

    fn export_bundle(project: &str, bundle: bool, runtime_bin: Option<&str>) -> CliCommand {
        CliCommand::Export {
            project: PathBuf::from(project),
            target: ExportTarget::Desktop,
            out: None,
            bundle,
            build_release: false,
            runtime_bin: runtime_bin.map(PathBuf::from),
        }
    }

    fn export_build_release(
        project: &str,
        bundle: bool,
        build_release: bool,
        runtime_bin: Option<&str>,
    ) -> CliCommand {
        CliCommand::Export {
            project: PathBuf::from(project),
            target: ExportTarget::Desktop,
            out: None,
            bundle,
            build_release,
            runtime_bin: runtime_bin.map(PathBuf::from),
        }
    }

    #[test]
    fn parse_export_variants() {
        // Default target is desktop, default out is None.
        assert_eq!(
            parse_args(&strings(&["export", "my-game"])),
            Ok(export("my-game", ExportTarget::Desktop, None))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--target", "mobile"])),
            Ok(export("my-game", ExportTarget::Mobile, None))
        );
        assert_eq!(
            parse_args(&strings(&["export", "--target=mobile", "my-game"])),
            Ok(export("my-game", ExportTarget::Mobile, None))
        );
        assert_eq!(
            parse_args(&strings(&[
                "export", "my-game", "--target", "desktop", "--out", "dist2"
            ])),
            Ok(export("my-game", ExportTarget::Desktop, Some("dist2")))
        );
        assert_eq!(
            parse_args(&strings(&["export", "--out=dist3", "my-game"])),
            Ok(export("my-game", ExportTarget::Desktop, Some("dist3")))
        );
        // Duplicate flags: last one wins.
        assert_eq!(
            parse_args(&strings(&[
                "export", "my-game", "--target", "mobile", "--target", "desktop"
            ])),
            Ok(export("my-game", ExportTarget::Desktop, None))
        );
        assert_eq!(
            parse_args(&strings(&["export", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(ExportTarget::Desktop.as_str(), "desktop");
        assert_eq!(ExportTarget::Mobile.as_str(), "mobile");
        assert_eq!(ExportTarget::default(), ExportTarget::Desktop);
    }

    #[test]
    fn parse_export_bundle_and_runtime_bin_forms() {
        // --bundle flag alone (runtime-bin defaults to None).
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--bundle"])),
            Ok(export_bundle("my-game", true, None))
        );
        // Space form for --runtime-bin, before/after the positional.
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "--bundle",
                "my-game",
                "--runtime-bin",
                "target/debug/dabi_runtime"
            ])),
            Ok(export_bundle(
                "my-game",
                true,
                Some("target/debug/dabi_runtime")
            ))
        );
        // Equals form for --runtime-bin.
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--bundle",
                "--runtime-bin=/opt/dabi/dabi_runtime"
            ])),
            Ok(export_bundle(
                "my-game",
                true,
                Some("/opt/dabi/dabi_runtime")
            ))
        );
        // --runtime-bin without --bundle still parses (it is only
        // consulted by run_export when bundle is true).
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--runtime-bin",
                "/opt/dabi/dabi_runtime"
            ])),
            Ok(export_bundle(
                "my-game",
                false,
                Some("/opt/dabi/dabi_runtime")
            ))
        );
        // Duplicate --runtime-bin: last one wins (existing style).
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--bundle",
                "--runtime-bin",
                "/first/dabi_runtime",
                "--runtime-bin=/second/dabi_runtime"
            ])),
            Ok(export_bundle("my-game", true, Some("/second/dabi_runtime")))
        );
        // Missing --runtime-bin value is a usage error.
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--bundle",
                "--runtime-bin"
            ])),
            Err(UsageError::MissingFlagValue("--runtime-bin"))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--runtime-bin"])),
            Err(UsageError::MissingFlagValue("--runtime-bin"))
        );
    }

    #[test]
    fn parse_export_build_release_flag_forms_and_no_bundle_noop() {
        // --bundle --build-release, flag before/after the positional.
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--bundle",
                "--build-release"
            ])),
            Ok(export_build_release("my-game", true, true, None))
        );
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "--build-release",
                "--bundle",
                "my-game"
            ])),
            Ok(export_build_release("my-game", true, true, None))
        );
        // --build-release without --bundle parses (documented no-op:
        // run_export_opts ignores it when bundle is false).
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--build-release"])),
            Ok(export_build_release("my-game", false, true, None))
        );
        // Absent flag defaults to false; duplicates stay true.
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--bundle"])),
            Ok(export_build_release("my-game", true, false, None))
        );
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--bundle",
                "--build-release",
                "--build-release"
            ])),
            Ok(export_build_release("my-game", true, true, None))
        );
        // Combined with --runtime-bin (explicit still wins at run time).
        assert_eq!(
            parse_args(&strings(&[
                "export",
                "my-game",
                "--bundle",
                "--build-release",
                "--runtime-bin=/opt/dabi/dabi_runtime"
            ])),
            Ok(export_build_release(
                "my-game",
                true,
                true,
                Some("/opt/dabi/dabi_runtime")
            ))
        );
    }

    #[test]
    fn parse_export_usage_errors() {
        assert_eq!(
            parse_args(&strings(&["export"])),
            Err(UsageError::MissingArgument("<project>"))
        );
        assert_eq!(
            parse_args(&strings(&["export", "--target", "mobile"])),
            Err(UsageError::MissingArgument("<project>"))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--target"])),
            Err(UsageError::MissingFlagValue("--target"))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--out"])),
            Err(UsageError::MissingFlagValue("--out"))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--target", "bogus"])),
            Err(UsageError::InvalidFlagValue("--target", "bogus".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--target=bogus"])),
            Err(UsageError::InvalidFlagValue("--target", "bogus".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["export", "my-game", "--bogus"])),
            Err(UsageError::UnknownFlag("--bogus".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["export", "a", "b"])),
            Err(UsageError::UnexpectedArgument("b".to_owned()))
        );
        // The invalid-value message names flag and value.
        let message = UsageError::InvalidFlagValue("--target", "bogus".to_owned()).to_string();
        assert!(
            message.contains("--target") && message.contains("bogus"),
            "{message}"
        );
    }

    // -- Run command parsing --

    fn run_cmd(scene: &str, runtime_bin: Option<&str>) -> CliCommand {
        CliCommand::Run {
            scene: PathBuf::from(scene),
            runtime_bin: runtime_bin.map(PathBuf::from),
            save_slot: None,
            slot_dir: None,
        }
    }

    fn run_cmd_save(
        scene: &str,
        runtime_bin: Option<&str>,
        save_slot: Option<&str>,
        slot_dir: Option<&str>,
    ) -> CliCommand {
        CliCommand::Run {
            scene: PathBuf::from(scene),
            runtime_bin: runtime_bin.map(PathBuf::from),
            save_slot: save_slot.map(str::to_owned),
            slot_dir: slot_dir.map(PathBuf::from),
        }
    }

    #[test]
    fn parse_run_variants_and_runtime_bin_forms() {
        assert_eq!(
            parse_args(&strings(&["run", "fixtures/glb/Box.glb"])),
            Ok(run_cmd("fixtures/glb/Box.glb", None))
        );
        // Space form, before/after the positional.
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--runtime-bin",
                "target/release/dabi_runtime"
            ])),
            Ok(run_cmd("scene.glb", Some("target/release/dabi_runtime")))
        );
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "--runtime-bin",
                "/opt/dabi/dabi_runtime",
                "scene.dabiscene"
            ])),
            Ok(run_cmd("scene.dabiscene", Some("/opt/dabi/dabi_runtime")))
        );
        // Equals form.
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--runtime-bin=/opt/dabi/dabi_runtime"
            ])),
            Ok(run_cmd("scene.glb", Some("/opt/dabi/dabi_runtime")))
        );
        // Duplicate --runtime-bin: last one wins (existing style).
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--runtime-bin",
                "/first/dabi_runtime",
                "--runtime-bin=/second/dabi_runtime"
            ])),
            Ok(run_cmd("scene.glb", Some("/second/dabi_runtime")))
        );
        assert_eq!(
            parse_args(&strings(&["run", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(parse_args(&strings(&["run", "-h"])), Ok(CliCommand::Help));
    }

    #[test]
    fn parse_run_usage_errors() {
        // Missing scene.
        assert_eq!(
            parse_args(&strings(&["run"])),
            Err(UsageError::MissingArgument("<scene>"))
        );
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "--runtime-bin",
                "/opt/dabi/dabi_runtime"
            ])),
            Err(UsageError::MissingArgument("<scene>"))
        );
        // Missing --runtime-bin value.
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--runtime-bin"])),
            Err(UsageError::MissingFlagValue("--runtime-bin"))
        );
        // Unknown flag (nothing beyond --runtime-bin is forwarded in v1).
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--bogus"])),
            Err(UsageError::UnknownFlag("--bogus".to_owned()))
        );
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--headless-smoke"])),
            Err(UsageError::UnknownFlag("--headless-smoke".to_owned()))
        );
        // Extra positional.
        assert_eq!(
            parse_args(&strings(&["run", "a.glb", "b.glb"])),
            Err(UsageError::UnexpectedArgument("b.glb".to_owned()))
        );
    }

    #[test]
    fn parse_run_save_slot_and_slot_dir_forms() {
        // Space form, after the positional.
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--save-slot", "hero"])),
            Ok(run_cmd_save("scene.glb", None, Some("hero"), None))
        );
        // Before the positional.
        assert_eq!(
            parse_args(&strings(&["run", "--save-slot", "hero", "scene.dabiscene"])),
            Ok(run_cmd_save("scene.dabiscene", None, Some("hero"), None))
        );
        // Equals form.
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--save-slot=hero"])),
            Ok(run_cmd_save("scene.glb", None, Some("hero"), None))
        );
        // With --slot-dir (space): appended in parse regardless of order.
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--save-slot",
                "hero",
                "--slot-dir",
                "out/saves"
            ])),
            Ok(run_cmd_save(
                "scene.glb",
                None,
                Some("hero"),
                Some("out/saves")
            ))
        );
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "--slot-dir",
                "out/saves",
                "--save-slot",
                "hero",
                "scene.glb"
            ])),
            Ok(run_cmd_save(
                "scene.glb",
                None,
                Some("hero"),
                Some("out/saves")
            ))
        );
        // Equals forms for both, combined with --runtime-bin.
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--runtime-bin=/opt/dabi/dabi_runtime",
                "--save-slot=hero",
                "--slot-dir=out/saves"
            ])),
            Ok(run_cmd_save(
                "scene.glb",
                Some("/opt/dabi/dabi_runtime"),
                Some("hero"),
                Some("out/saves")
            ))
        );
        // Duplicates: last wins (same rule as --target/--runtime-bin),
        // so only the final value is ever forwarded to the runtime.
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--save-slot",
                "first",
                "--slot-dir",
                "x",
                "--save-slot=second",
                "--slot-dir=y"
            ])),
            Ok(run_cmd_save("scene.glb", None, Some("second"), Some("y")))
        );
    }

    #[test]
    fn parse_run_save_flag_usage_errors() {
        // --slot-dir without --save-slot (runtime's own rule).
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--slot-dir", "out"])),
            Err(UsageError::RequiresFlag("--slot-dir", "--save-slot"))
        );
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--slot-dir=out"])),
            Err(UsageError::RequiresFlag("--slot-dir", "--save-slot"))
        );
        let message = UsageError::RequiresFlag("--slot-dir", "--save-slot").to_string();
        assert!(
            message.contains("--slot-dir") && message.contains("--save-slot"),
            "{message}"
        );
        // Missing <scene> is reported before the cross-flag rule
        // (mirrors the runtime requiring the scene path first).
        assert_eq!(
            parse_args(&strings(&["run", "--slot-dir", "out"])),
            Err(UsageError::MissingArgument("<scene>"))
        );
        // Missing values.
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--save-slot"])),
            Err(UsageError::MissingFlagValue("--save-slot"))
        );
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--save-slot",
                "hero",
                "--slot-dir"
            ])),
            Err(UsageError::MissingFlagValue("--slot-dir"))
        );
        // Empty values (space and equals forms).
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--save-slot", ""])),
            Err(UsageError::InvalidFlagValue("--save-slot", String::new()))
        );
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--save-slot="])),
            Err(UsageError::InvalidFlagValue("--save-slot", String::new()))
        );
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--save-slot",
                "hero",
                "--slot-dir",
                ""
            ])),
            Err(UsageError::InvalidFlagValue("--slot-dir", String::new()))
        );
        assert_eq!(
            parse_args(&strings(&[
                "run",
                "scene.glb",
                "--save-slot=hero",
                "--slot-dir="
            ])),
            Err(UsageError::InvalidFlagValue("--slot-dir", String::new()))
        );
        // Unknown flags are still rejected (nothing else forwarded in v1).
        assert_eq!(
            parse_args(&strings(&["run", "scene.glb", "--clip", "2"])),
            Err(UsageError::UnknownFlag("--clip".to_owned()))
        );
    }

    #[test]
    fn render_run_human_only_announces_save_on_exit() {
        // No slot: no line (plain runs stay byte-identical).
        assert_eq!(render_run_human(&RunOptions::default()), None);
        // Slot without dir: the runtime default dir is named.
        assert_eq!(
            render_run_human(&RunOptions {
                save_slot: Some("hero".to_owned()),
                slot_dir: None,
            }),
            Some("save-on-exit: slot=hero dir=saves (runtime default)".to_owned())
        );
        // Explicit dir is shown verbatim.
        assert_eq!(
            render_run_human(&RunOptions {
                save_slot: Some("hero".to_owned()),
                slot_dir: Some(PathBuf::from("out/saves")),
            }),
            Some("save-on-exit: slot=hero dir=out/saves".to_owned())
        );
        // A slot_dir alone (unreachable via the parser) announces nothing.
        assert_eq!(
            render_run_human(&RunOptions {
                save_slot: None,
                slot_dir: Some(PathBuf::from("out")),
            }),
            None
        );
    }

    // -- Run command execution (fake runtime scripts, cfg(unix)) --

    #[cfg(unix)]
    fn write_unix_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        // Publish atomically: write+chmod a sibling temp file, then
        // rename. Executing the final path directly after writing
        // it intermittently fails with ETXTBSY ("Text file busy")
        // under parallel test load (the file is still open for
        // writing in the writer's flush window); a closed-then-
        // renamed file can never be exec'd while open for write.
        let script = dir.join(name);
        let staging = dir.join(format!("{name}.tmp-{}", std::process::id()));
        std::fs::write(&staging, format!("#!/bin/sh\n{body}"))
            .expect("write fake runtime script (staging)");
        std::fs::set_permissions(&staging, std::fs::Permissions::from_mode(0o755))
            .expect("mark fake runtime executable (staging)");
        std::fs::rename(&staging, &script).expect("publish fake runtime script");
        script
    }

    /// Serializes the fake-binary spawn tests: under parallel test
    /// threads their write-then-exec sequences intermittently hit
    /// ETXTBSY ("Text file busy", os error 26) on this host even
    /// though each test owns a unique temp dir — concurrent
    /// script writes/execs churn triggers it. Holding this lock for
    /// each test's whole body (write -> spawn -> wait) removes the
    /// race; cost is negligible (7 short-lived tests).
    #[cfg(unix)]
    static FAKE_SCRIPT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(unix)]
    #[test]
    fn run_scene_fake_runtime_records_argv_and_returns_its_exit_code() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        let dir = temp_dir("run_fake_argv");
        let scene = dir.join("scene.glb");
        std::fs::write(&scene, b"fake scene").expect("write scene file");
        let argv_file = dir.join("argv.txt");
        let script = write_unix_script(
            &dir,
            "fake_runtime",
            &format!(
                "printf '%s\\n' \"$@\" > '{}'\nexit 7\n",
                argv_file.display()
            ),
        );
        // Explicit fake binary bypasses workspace candidates (bogus
        // hint must not matter).
        let code = run_scene(
            &scene,
            Some(&script),
            Some(Path::new("/nonexistent/dabi-test-ws")),
        )
        .expect("run_scene with explicit fake runtime");
        assert_eq!(code, 7);
        let recorded = std::fs::read_to_string(&argv_file).expect("argv file written by script");
        let argv: Vec<&str> = recorded.lines().collect();
        assert_eq!(argv, vec![scene.display().to_string().as_str()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn run_scene_opts_fake_runtime_forwards_save_flags_after_scene() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        let dir = temp_dir("run_fake_save_argv");
        let scene = dir.join("scene.glb");
        std::fs::write(&scene, b"fake scene").expect("write scene file");
        let argv_file = dir.join("argv.txt");
        let script = write_unix_script(
            &dir,
            "fake_runtime_save",
            &format!(
                "printf '%s\\n' \"$@\" > '{}'\nexit 7\n",
                argv_file.display()
            ),
        );
        // Both flags: scene first (legacy order), then --save-slot,
        // then --slot-dir. Explicit fake binary bypasses candidates.
        let code = run_scene_opts(
            &scene,
            Some(&script),
            Some(Path::new("/nonexistent/dabi-test-ws")),
            &RunOptions {
                save_slot: Some("hero".to_owned()),
                slot_dir: Some(PathBuf::from("out/saves")),
            },
        )
        .expect("run_scene_opts with explicit fake runtime");
        assert_eq!(code, 7);
        let recorded = std::fs::read_to_string(&argv_file).expect("argv file written by script");
        let argv: Vec<&str> = recorded.lines().collect();
        assert_eq!(
            argv,
            vec![
                scene.display().to_string().as_str(),
                "--save-slot",
                "hero",
                "--slot-dir",
                "out/saves"
            ]
        );
        // Slot only: no --slot-dir forwarded (runtime defaults it).
        let code = run_scene_opts(
            &scene,
            Some(&script),
            None,
            &RunOptions {
                save_slot: Some("hero".to_owned()),
                slot_dir: None,
            },
        )
        .expect("run_scene_opts slot only");
        assert_eq!(code, 7);
        let recorded = std::fs::read_to_string(&argv_file).expect("argv file rewritten by script");
        let argv: Vec<&str> = recorded.lines().collect();
        assert_eq!(
            argv,
            vec![scene.display().to_string().as_str(), "--save-slot", "hero"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn run_scene_opts_invalid_save_options_err_before_spawn() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        let dir = temp_dir("run_invalid_save_opts");
        let scene = dir.join("scene.glb");
        std::fs::write(&scene, b"fake scene").expect("write scene file");
        let marker = dir.join("spawned.marker");
        let script = write_unix_script(
            &dir,
            "marker_runtime_save",
            &format!("touch '{}'\nexit 0\n", marker.display()),
        );
        // --slot-dir without --save-slot.
        let error = run_scene_opts(
            &scene,
            Some(&script),
            None,
            &RunOptions {
                save_slot: None,
                slot_dir: Some(PathBuf::from("out")),
            },
        )
        .expect_err("slot-dir without save-slot must err before spawn");
        assert!(
            error.contains("--slot-dir") && error.contains("--save-slot"),
            "{error}"
        );
        assert!(!marker.exists(), "runtime script must not have executed");
        // Empty slot name.
        let error = run_scene_opts(
            &scene,
            Some(&script),
            None,
            &RunOptions {
                save_slot: Some(String::new()),
                slot_dir: None,
            },
        )
        .expect_err("empty slot must err before spawn");
        assert!(error.contains("--save-slot"), "{error}");
        assert!(!marker.exists(), "runtime script must not have executed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn run_scene_bin_true_is_zero_and_bin_false_is_one() {
        let dir = temp_dir("run_true_false");
        let scene = dir.join("scene.glb");
        std::fs::write(&scene, b"fake scene").expect("write scene file");
        assert_eq!(
            run_scene(&scene, Some(Path::new("/bin/true")), None).expect("/bin/true runs"),
            0
        );
        assert_eq!(
            run_scene(&scene, Some(Path::new("/bin/false")), None).expect("/bin/false runs"),
            1
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn run_scene_missing_scene_errs_before_spawn() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        let dir = temp_dir("run_missing_scene");
        let marker = dir.join("spawned.marker");
        let script = write_unix_script(
            &dir,
            "marker_runtime",
            &format!("touch '{}'\nexit 0\n", marker.display()),
        );
        let missing = dir.join("no-such-scene.glb");
        let error = run_scene(&missing, Some(&script), None)
            .expect_err("missing scene must err before locating/spawning");
        assert_eq!(error, format!("scene not found: {}", missing.display()));
        assert!(!marker.exists(), "runtime script must not have executed");
        assert!(!script.exists() || marker != script);
        // A directory is not a scene file either.
        let error = run_scene(&dir, Some(&script), None).expect_err("directory scene must err");
        assert_eq!(error, format!("scene not found: {}", dir.display()));
        assert!(!marker.exists(), "runtime script must not have executed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_scene_explicit_missing_runtime_bin_errs_naming_it() {
        let dir = temp_dir("run_missing_bin");
        let scene = dir.join("scene.glb");
        std::fs::write(&scene, b"fake scene").expect("write scene file");
        let missing_bin = dir.join("no-such-runtime");
        let error = run_scene(&scene, Some(&missing_bin), None)
            .expect_err("explicit missing runtime binary must err");
        assert!(
            error.contains(&missing_bin.display().to_string()),
            "{error}"
        );
        assert!(error.contains("--runtime-bin"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn run_scene_signal_death_maps_to_minus_one() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        // Script kills itself: the wait status has no exit code, so
        // exit_code_of yields -1 (documented; `dabi run` maps it to 1).
        let dir = temp_dir("run_signal_death");
        let scene = dir.join("scene.glb");
        std::fs::write(&scene, b"fake scene").expect("write scene file");
        let script = write_unix_script(&dir, "kill_runtime", "kill -9 $$\n");
        let code =
            run_scene(&scene, Some(&script), None).expect("signal-killed child still spawns");
        assert_eq!(code, -1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Runtime-binary locate precedence (injected exists checker) --

    #[test]
    fn locate_runtime_precedence_explicit_then_env_then_candidates() {
        let explicit = Path::new("/explicit/dabi_runtime");
        let env_bin = Path::new("/env/dabi_runtime");
        let release = PathBuf::from("/ws/target/release/dabi_runtime");
        let debug = PathBuf::from("/ws/target/debug/dabi_runtime");
        let candidates = vec![
            release.clone(),
            debug.clone(),
            PathBuf::from("dabi_runtime"),
        ];

        // Explicit hit wins over env and candidates.
        assert_eq!(
            locate_runtime_binary_with(Some(explicit), Some(env_bin), &candidates, |_| true),
            Ok(explicit.to_path_buf())
        );
        // Env hit wins over candidates when no explicit path given.
        assert_eq!(
            locate_runtime_binary_with(None, Some(env_bin), &candidates, |_| true),
            Ok(env_bin.to_path_buf())
        );
        // Candidate order: release before debug before bare name.
        assert_eq!(
            locate_runtime_binary_with(None, None, &candidates, |_| true),
            Ok(release.clone())
        );
        assert_eq!(
            locate_runtime_binary_with(None, None, &candidates, |path| path == debug),
            Ok(debug.clone())
        );
        assert_eq!(
            locate_runtime_binary_with(None, None, &candidates, |path| path
                == Path::new("dabi_runtime")),
            Ok(PathBuf::from("dabi_runtime"))
        );
    }

    #[test]
    fn locate_runtime_explicit_missing_errs_before_env_hit() {
        let explicit = Path::new("/explicit/missing_runtime");
        let env_bin = Path::new("/env/dabi_runtime");
        let candidates = vec![PathBuf::from("/ws/target/release/dabi_runtime")];
        // Everything except the explicit path "exists".
        let error =
            locate_runtime_binary_with(Some(explicit), Some(env_bin), &candidates, |path| {
                path != explicit
            })
            .expect_err("missing explicit must err before env fallback");
        assert!(error.contains("/explicit/missing_runtime"), "{error}");
        assert!(error.contains("--runtime-bin"), "{error}");
    }

    #[test]
    fn locate_runtime_env_missing_errs_naming_variable() {
        let env_bin = Path::new("/env/missing_runtime");
        let candidates = vec![PathBuf::from("/ws/target/release/dabi_runtime")];
        let error =
            locate_runtime_binary_with(None, Some(env_bin), &candidates, |path| path != env_bin)
                .expect_err("missing env binary must err before candidates");
        assert!(error.contains("DABI_RUNTIME_BIN"), "{error}");
        assert!(error.contains("/env/missing_runtime"), "{error}");
    }

    #[test]
    fn locate_runtime_none_existing_err_names_build_command() {
        let candidates = vec![
            PathBuf::from("/ws/target/release/dabi_runtime"),
            PathBuf::from("/ws/target/debug/dabi_runtime"),
            PathBuf::from("dabi_runtime"),
        ];
        let error = locate_runtime_binary_with(None, None, &candidates, |_| false)
            .expect_err("no existing candidate must err");
        assert!(error.contains("cargo build -p dabi_runtime"), "{error}");
        assert!(error.contains("--runtime-bin"), "{error}");
        assert_eq!(
            error,
            "runtime binary not found: build it first with `cargo build -p dabi_runtime --release`, or pass --runtime-bin <path>"
        );
    }

    #[test]
    fn runtime_binary_candidates_order_release_debug_bare() {
        let hint = Path::new("/ws");
        let candidates = runtime_binary_candidates(Some(hint));
        let release = hint.join("target/release/dabi_runtime");
        let debug = hint.join("target/debug/dabi_runtime");
        let pos = |needle: &Path| {
            candidates
                .iter()
                .position(|candidate| candidate == needle)
                .expect("candidate present")
        };
        assert!(pos(&release) < pos(&debug), "{candidates:?}");
        assert!(
            pos(&debug) < pos(Path::new("dabi_runtime")),
            "{candidates:?}"
        );
        // No hint: only the bare-name candidate(s) remain.
        let bare_only = runtime_binary_candidates(None);
        assert!(
            bare_only.contains(&PathBuf::from("dabi_runtime")),
            "{bare_only:?}"
        );
        assert!(
            !bare_only.iter().any(|candidate| candidate.is_absolute()),
            "{bare_only:?}"
        );
    }

    // -- Export --build-release core (stub builder, no real cargo) --

    /// Fake-workspace root (`Cargo.toml` + `crates/dabi_cli` marker)
    /// with a `run_new` project inside it: `(ws_root, project_dir)`.
    /// Explicitly a test fixture — the stub builder below stands in
    /// for the real cargo build (no real cargo runs in these tests).
    fn fake_workspace_project(tag: &str) -> (PathBuf, PathBuf) {
        let root = temp_dir(tag);
        std::fs::write(root.join("Cargo.toml"), "[workspace]\n").expect("ws manifest");
        std::fs::create_dir_all(root.join("crates/dabi_cli")).expect("cli marker");
        let project = root.join("game");
        run_new(&project).expect("scaffold project in fake workspace");
        (root, project)
    }

    /// Stub `build_fn`: records call count + workspace roots seen,
    /// writes `fake_bytes` at the expected release binary path, and
    /// returns that path.
    fn recording_build_stub(
        calls: std::sync::Arc<AtomicU64>,
        seen_roots: std::sync::Arc<std::sync::Mutex<Vec<PathBuf>>>,
        fake_bytes: &'static [u8],
    ) -> impl Fn(&Path) -> Result<PathBuf, String> {
        move |root: &Path| {
            calls.fetch_add(1, Ordering::Relaxed);
            seen_roots
                .lock()
                .expect("seen roots lock")
                .push(root.to_path_buf());
            let built = runtime_release_binary_path(root);
            std::fs::create_dir_all(built.parent().expect("release path has parent"))
                .expect("stub release dir");
            std::fs::write(&built, fake_bytes).expect("stub binary writes");
            Ok(built)
        }
    }

    #[test]
    fn resolve_build_workspace_root_prefers_project_then_cwd() {
        let ws_project = temp_dir("build_root_preferred");
        std::fs::write(ws_project.join("Cargo.toml"), "[workspace]\n").expect("manifest 1");
        std::fs::create_dir_all(ws_project.join("crates/dabi_cli")).expect("cli marker 1");
        let ws_cwd = temp_dir("build_root_cwd");
        std::fs::write(ws_cwd.join("Cargo.toml"), "[workspace]\n").expect("manifest 2");
        std::fs::create_dir_all(ws_cwd.join("crates/dabi_cli")).expect("cli marker 2");
        let proj_nested = ws_project.join("deep/game");
        std::fs::create_dir_all(&proj_nested).expect("nested project dir");
        let cwd_nested = ws_cwd.join("deep");
        std::fs::create_dir_all(&cwd_nested).expect("nested cwd dir");
        // Project ancestors win over the cwd fallback.
        assert_eq!(
            resolve_build_workspace_root(&proj_nested, &cwd_nested),
            Some(ws_project.clone())
        );
        // Project outside any workspace: cwd fallback applies.
        let outside = temp_dir("build_root_outside");
        assert_eq!(
            resolve_build_workspace_root(&outside, &cwd_nested),
            Some(ws_cwd.clone())
        );
        // Neither side in a workspace: None.
        let outside_cwd = temp_dir("build_root_outside_cwd");
        assert_eq!(resolve_build_workspace_root(&outside, &outside_cwd), None);
        let _ = std::fs::remove_dir_all(&ws_project);
        let _ = std::fs::remove_dir_all(&ws_cwd);
        let _ = std::fs::remove_dir_all(&outside);
        let _ = std::fs::remove_dir_all(&outside_cwd);
    }

    #[test]
    fn export_core_explicit_runtime_bin_beats_build_release() {
        let (ws, project) = fake_workspace_project("core_explicit_beats_build");
        let explicit_bytes: &[u8] = b"EXPLICIT-PINNED-RUNTIME";
        let explicit = ws.join("pinned_runtime");
        std::fs::write(&explicit, explicit_bytes).expect("explicit fake runtime");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = recording_build_stub(
            std::sync::Arc::clone(&calls),
            std::sync::Arc::clone(&seen),
            b"STUB-SHOULD-NOT-BE-BUILT",
        );
        let out = ws.join("dist_explicit");
        let opts = ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: Some(explicit.clone()),
        };
        let summary = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            None,
            &ws,
            &stub,
        )
        .expect("explicit-pinned bundle export");
        assert_eq!(calls.load(Ordering::Relaxed), 0, "builder must not run");
        assert!(seen.lock().expect("seen lock").is_empty());
        let bundled = out.join(bundled_runtime_binary_name());
        assert_eq!(summary.bundle_binary, Some(bundled.clone()));
        assert_eq!(
            std::fs::read(&bundled).expect("bundled explicit reads"),
            explicit_bytes,
            "explicit binary must be copied, not a build"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn export_core_env_bin_beats_build_release() {
        let (ws, project) = fake_workspace_project("core_env_beats_build");
        let env_bytes: &[u8] = b"ENV-PINNED-RUNTIME";
        let env_fake = ws.join("env_runtime");
        std::fs::write(&env_fake, env_bytes).expect("env fake runtime");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = recording_build_stub(
            std::sync::Arc::clone(&calls),
            std::sync::Arc::clone(&seen),
            b"STUB-SHOULD-NOT-BE-BUILT",
        );
        let out = ws.join("dist_env");
        let opts = ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: None,
        };
        let summary = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            Some(&env_fake),
            &ws,
            &stub,
        )
        .expect("env-pinned bundle export");
        assert_eq!(calls.load(Ordering::Relaxed), 0, "builder must not run");
        assert!(seen.lock().expect("seen lock").is_empty());
        let bundled = out.join(bundled_runtime_binary_name());
        assert_eq!(summary.bundle_binary, Some(bundled.clone()));
        assert_eq!(
            std::fs::read(&bundled).expect("bundled env reads"),
            env_bytes,
            "env-pinned binary must be copied, not a build"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn export_core_env_bin_missing_beats_build_release() {
        let (ws, project) = fake_workspace_project("core_env_missing_build");
        let missing_env = ws.join("no-such-env-runtime");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = recording_build_stub(
            std::sync::Arc::clone(&calls),
            std::sync::Arc::clone(&seen),
            b"STUB-SHOULD-NOT-BE-BUILT",
        );
        let out = ws.join("dist_env_missing");
        let opts = ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: None,
        };
        let error = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            Some(&missing_env),
            &ws,
            &stub,
        )
        .expect_err("missing env pin must err before any build");
        assert!(error.contains("DABI_RUNTIME_BIN"), "{error}");
        assert!(
            error.contains(&missing_env.display().to_string()),
            "{error}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0, "builder must not run");
        assert!(!out.exists(), "nothing may be written on env-pin failure");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn export_core_build_release_runs_builder_and_copies_stub_bytes() {
        let (ws, project) = fake_workspace_project("core_build_runs");
        let stub_bytes: &[u8] = b"STUB-RELEASE-RUNTIME-BYTES";
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = recording_build_stub(
            std::sync::Arc::clone(&calls),
            std::sync::Arc::clone(&seen),
            stub_bytes,
        );
        // Cwd outside the fake workspace: project ancestors must win.
        let plain_cwd = temp_dir("core_build_plain_cwd");
        let out = ws.join("dist_build");
        let opts = ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: None,
        };
        let summary = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            None,
            &plain_cwd,
            &stub,
        )
        .expect("build-release bundle export with stub builder");
        assert_eq!(calls.load(Ordering::Relaxed), 1, "builder runs once");
        assert_eq!(
            *seen.lock().expect("seen lock"),
            vec![ws.clone()],
            "builder must receive the fake workspace root"
        );
        let built = runtime_release_binary_path(&ws);
        assert_eq!(
            std::fs::read(&built).expect("stub built binary reads"),
            stub_bytes
        );
        let bundled = out.join(bundled_runtime_binary_name());
        assert_eq!(summary.bundle_binary, Some(bundled.clone()));
        assert_eq!(
            summary.bundle_bytes,
            u64::try_from(stub_bytes.len()).expect("stub length fits u64")
        );
        assert_eq!(
            std::fs::read(&bundled).expect("bundled stub reads"),
            stub_bytes,
            "bundle must copy the stub-built binary bytes"
        );
        assert!(out.join("assets.dabipak").is_file());
        let _ = std::fs::remove_dir_all(&ws);
        let _ = std::fs::remove_dir_all(&plain_cwd);
    }

    #[test]
    fn export_core_build_release_failure_writes_nothing() {
        let (ws, project) = fake_workspace_project("core_build_fails");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let failing_calls = std::sync::Arc::clone(&calls);
        let stub = move |_root: &Path| -> Result<PathBuf, String> {
            failing_calls.fetch_add(1, Ordering::Relaxed);
            Err("stub cargo build exploded".to_owned())
        };
        let out = ws.join("dist_buildfail");
        let opts = ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: None,
        };
        let error = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            None,
            &ws,
            &stub,
        )
        .expect_err("builder failure must propagate");
        assert_eq!(error, "stub cargo build exploded");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(
            !out.join("assets.dabipak").exists(),
            "no pak may be written when the build fails"
        );
        assert!(
            !out.join("export.json").exists(),
            "no export.json may be written when the build fails"
        );
        assert!(!out.exists(), "out dir must not be created (fail fast)");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn export_core_build_release_no_workspace_root_errs_before_builder() {
        let base = temp_dir("core_build_no_root");
        let project = base.join("game");
        run_new(&project).expect("scaffold plain project");
        let plain_cwd = temp_dir("core_build_no_root_cwd");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = recording_build_stub(
            std::sync::Arc::clone(&calls),
            std::sync::Arc::clone(&seen),
            b"STUB-SHOULD-NOT-BE-BUILT",
        );
        let out = base.join("dist_noroot");
        let opts = ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: None,
        };
        let error = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            None,
            &plain_cwd,
            &stub,
        )
        .expect_err("build-release outside any workspace must err");
        assert_eq!(error, "cannot locate workspace root to build runtime");
        assert_eq!(calls.load(Ordering::Relaxed), 0, "builder must not run");
        assert!(!out.exists(), "nothing may be written without a build root");
        let _ = std::fs::remove_dir_all(&base);
        let _ = std::fs::remove_dir_all(&plain_cwd);
    }

    #[test]
    fn export_core_build_release_ignored_without_bundle() {
        let (ws, project) = fake_workspace_project("core_build_no_bundle");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = recording_build_stub(
            std::sync::Arc::clone(&calls),
            std::sync::Arc::clone(&seen),
            b"STUB-SHOULD-NOT-BE-BUILT",
        );
        let out = ws.join("dist_nobundle");
        let opts = ExportOptions {
            bundle: false,
            build_release: true,
            runtime_bin: None,
        };
        let summary = run_export_core(
            &project,
            ExportTarget::Desktop,
            Some(&out),
            &opts,
            None,
            &ws,
            &stub,
        )
        .expect("non-bundle export ignores build_release");
        assert_eq!(calls.load(Ordering::Relaxed), 0, "builder must not run");
        assert_eq!(summary.bundle_binary, None);
        assert_eq!(summary.bundle_bytes, 0);
        assert!(out.join("assets.dabipak").is_file());
        let _ = std::fs::remove_dir_all(&ws);
    }

    // -- Exit-code logic (synthetic reports) --

    #[test]
    fn exit_code_all_ok_is_zero() {
        let report = DoctorReport {
            checks: vec![synthetic_check(CheckStatus::Ok)],
        };
        assert_eq!(report.overall_exit_code(false), 0);
        assert_eq!(report.overall_exit_code(true), 0);
    }

    #[test]
    fn exit_code_warn_only_fails_when_strict() {
        let report = DoctorReport {
            checks: vec![
                synthetic_check(CheckStatus::Ok),
                synthetic_check(CheckStatus::Warn),
            ],
        };
        assert_eq!(report.overall_exit_code(false), 0);
        assert_eq!(report.overall_exit_code(true), 1);
    }

    #[test]
    fn exit_code_fail_always_one() {
        let report = DoctorReport {
            checks: vec![
                synthetic_check(CheckStatus::Warn),
                synthetic_check(CheckStatus::Fail),
            ],
        };
        assert_eq!(report.overall_exit_code(false), 1);
        assert_eq!(report.overall_exit_code(true), 1);
    }

    #[test]
    fn exit_code_empty_report_is_zero() {
        let report = DoctorReport { checks: Vec::new() };
        assert_eq!(report.overall_exit_code(false), 0);
        assert_eq!(report.overall_exit_code(true), 0);
    }

    // -- JSON shape (synthetic report, parsed back) --

    #[test]
    fn json_shape_statuses_are_lowercase_strings() {
        let warn_check = Check {
            name: "blender".to_owned(),
            status: CheckStatus::Warn,
            detail: "not found".to_owned(),
            remediation: Some("install Blender".to_owned()),
        };
        let report = DoctorReport {
            checks: vec![synthetic_check(CheckStatus::Ok), warn_check],
        };
        let json = report.to_json_pretty();
        let value: serde_json::Value = serde_json::from_str(&json).expect("doctor JSON must parse");
        let checks = value["checks"].as_array().expect("checks array");
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0]["name"], "synthetic");
        assert_eq!(checks[0]["status"], "ok");
        assert_eq!(checks[0]["remediation"], serde_json::Value::Null);
        assert_eq!(checks[1]["name"], "blender");
        assert_eq!(checks[1]["status"], "warn");
        assert_eq!(checks[1]["remediation"], "install Blender");
    }

    #[test]
    fn check_status_serializes_lowercase() {
        let cases = [
            (CheckStatus::Ok, "\"ok\""),
            (CheckStatus::Warn, "\"warn\""),
            (CheckStatus::Fail, "\"fail\""),
        ];
        for (status, expected) in cases {
            assert_eq!(
                serde_json::to_string(&status).expect("status serializes"),
                expected,
                "status: {status:?}"
            );
            assert_eq!(status.label(), expected.trim_matches('"'));
        }
    }

    #[test]
    fn human_render_has_status_lines_and_summary() {
        let report = DoctorReport {
            checks: vec![
                synthetic_check(CheckStatus::Ok),
                Check {
                    name: "git".to_owned(),
                    status: CheckStatus::Fail,
                    detail: "git not found".to_owned(),
                    remediation: Some("install git".to_owned()),
                },
            ],
        };
        let text = report.render_human();
        assert!(text.contains("[ok] synthetic: synthetic detail"), "{text}");
        assert!(text.contains("[fail] git: git not found"), "{text}");
        assert!(text.contains("-> install git"), "{text}");
        assert!(text.contains("summary: 1 ok, 0 warn, 1 fail"), "{text}");
    }

    // -- Android SDK / target / java checks (hermetic, injected probes) --

    fn fake_sdk_root(tag: &str, platforms: &[&str], ndk: &[&str]) -> PathBuf {
        let root = temp_dir(tag);
        for platform in platforms {
            std::fs::create_dir_all(root.join("platforms").join(platform)).expect("platform dir");
        }
        for version in ndk {
            std::fs::create_dir_all(root.join("ndk").join(version)).expect("ndk dir");
        }
        root
    }

    fn unset_env(_name: &str) -> Option<String> {
        None
    }

    #[test]
    fn android_candidates_precedence_env_then_home_defaults() {
        let env = |name: &str| match name {
            "ANDROID_HOME" => Some("/env/home".to_owned()),
            "ANDROID_SDK_ROOT" => Some("/env/root".to_owned()),
            _ => None,
        };
        let candidates = android_sdk_candidates(&env, Some(Path::new("/home/test")));
        assert_eq!(
            candidates,
            vec![
                PathBuf::from("/env/home"),
                PathBuf::from("/env/root"),
                PathBuf::from("/home/test/Android/Sdk"),
                PathBuf::from("/home/test/Library/Android/sdk"),
            ]
        );
    }

    #[test]
    fn android_candidates_skip_unset_and_empty_env_and_missing_home() {
        let env = |name: &str| match name {
            "ANDROID_HOME" => Some(String::new()),
            _ => None,
        };
        let candidates = android_sdk_candidates(&env, Some(Path::new("/home/test")));
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0], PathBuf::from("/home/test/Android/Sdk"));
        assert_eq!(android_sdk_candidates(&env, None), Vec::<PathBuf>::new());
    }

    #[test]
    fn first_existing_android_root_wins_with_injected_exists() {
        let candidates = vec![
            PathBuf::from("/a"),
            PathBuf::from("/b"),
            PathBuf::from("/c"),
        ];
        let exists = |path: &Path| path != Path::new("/a");
        assert_eq!(
            first_existing_android_root(&candidates, &exists),
            Some(PathBuf::from("/b"))
        );
        assert_eq!(first_existing_android_root(&candidates, &|_| false), None);
    }

    #[test]
    fn android_check_ok_fake_root_with_platforms_and_ndk() {
        let root = fake_sdk_root("android_ok", &["android-35"], &["28"]);
        let root_arg = root.to_string_lossy().into_owned();
        let env = move |name: &str| match name {
            "ANDROID_HOME" => Some(root_arg.clone()),
            _ => None,
        };
        let check = android_check(&env, Some(Path::new("/unused-home")), &|path: &Path| {
            path.is_dir()
        });
        assert_eq!(check.status, CheckStatus::Ok, "{}", check.detail);
        assert_eq!(check.name, "android-sdk");
        assert!(
            check
                .detail
                .contains(&format!("Android SDK at {}", root.display())),
            "{}",
            check.detail
        );
        assert!(
            check.detail.contains("platforms: android-35"),
            "{}",
            check.detail
        );
        assert!(check.detail.contains("ndk: 28"), "{}", check.detail);
        assert_eq!(check.remediation, None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn android_check_warn_root_without_ndk() {
        let root = fake_sdk_root("android_no_ndk", &["android-35"], &[]);
        let root_arg = root.to_string_lossy().into_owned();
        let env = move |name: &str| match name {
            "ANDROID_SDK_ROOT" => Some(root_arg.clone()),
            _ => None,
        };
        let check = android_check(&env, None, &|path: &Path| path.is_dir());
        assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
        assert!(check.detail.contains("ndk"), "{}", check.detail);
        assert!(
            check.detail.contains("missing or empty: ndk"),
            "{}",
            check.detail
        );
        let remediation = check.remediation.expect("warn carries remediation");
        assert!(remediation.contains("NDK"), "{remediation}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn android_check_warn_root_without_platforms() {
        let root = fake_sdk_root("android_no_platforms", &[], &["28"]);
        let root_arg = root.to_string_lossy().into_owned();
        let env = move |name: &str| match name {
            "ANDROID_HOME" => Some(root_arg.clone()),
            _ => None,
        };
        let check = android_check(&env, None, &|path: &Path| path.is_dir());
        assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
        assert!(
            check.detail.contains("missing or empty: platforms"),
            "{}",
            check.detail
        );
        let remediation = check.remediation.expect("warn carries remediation");
        assert!(remediation.contains("platform"), "{remediation}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn android_check_warn_no_root_found_hermetic() {
        // Explicit empty home + unset env: hermetic even though the
        // real host has ~/Android/Sdk.
        let home = temp_dir("android_no_root_home");
        let check = android_check(&unset_env, Some(&home), &|path: &Path| path.is_dir());
        assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
        assert!(
            check.detail.contains("Android SDK not found"),
            "{}",
            check.detail
        );
        let remediation = check.remediation.expect("warn carries remediation");
        assert!(remediation.contains("ANDROID_HOME"), "{remediation}");
        assert!(remediation.contains("ANDROID_SDK_ROOT"), "{remediation}");
        assert!(remediation.contains("Android/Sdk"), "{remediation}");
        assert!(remediation.contains("Library/Android/sdk"), "{remediation}");
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn android_check_warn_env_set_but_missing_names_variable() {
        let home = temp_dir("android_env_missing_home");
        let env = |name: &str| match name {
            "ANDROID_HOME" => Some("/nonexistent/dabi-test-sdk".to_owned()),
            _ => None,
        };
        let check = android_check(&env, Some(&home), &|path: &Path| path.is_dir());
        assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
        assert!(check.detail.contains("ANDROID_HOME"), "{}", check.detail);
        assert!(check.detail.contains("does not exist"), "{}", check.detail);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn android_check_summarizes_latest_platforms() {
        let root = fake_sdk_root(
            "android_many_platforms",
            &["android-34", "android-35", "android-36", "android-37.0"],
            &["28.2.13676358"],
        );
        let root_arg = root.to_string_lossy().into_owned();
        let env = move |name: &str| match name {
            "ANDROID_HOME" => Some(root_arg.clone()),
            _ => None,
        };
        let check = android_check(&env, None, &|path: &Path| path.is_dir());
        assert_eq!(check.status, CheckStatus::Ok, "{}", check.detail);
        assert!(check.detail.contains("android-35"), "{}", check.detail);
        assert!(check.detail.contains("android-37.0"), "{}", check.detail);
        assert!(check.detail.contains("(+1 earlier)"), "{}", check.detail);
        assert!(!check.detail.contains("android-34"), "{}", check.detail);
        assert!(
            check.detail.contains("ndk: 28.2.13676358"),
            "{}",
            check.detail
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summarize_platforms_none_few_and_many() {
        assert_eq!(summarize_platforms(&[]), "none");
        assert_eq!(
            summarize_platforms(&["android-34".to_owned(), "android-35".to_owned()]),
            "android-34, android-35"
        );
        let many: Vec<String> = ["a", "b", "c", "d", "e"]
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        assert_eq!(summarize_platforms(&many), "c, d, e (+2 earlier)");
    }

    #[test]
    fn parse_installed_targets_matches_aarch64_with_whitespace_and_crlf() {
        assert!(parse_installed_targets(
            "aarch64-linux-android\nwasm32-unknown-unknown\nx86_64-unknown-linux-gnu\n"
        ));
        assert!(parse_installed_targets(
            "  aarch64-linux-android \r\n\tx86_64-unknown-linux-gnu\r\n"
        ));
    }

    #[test]
    fn parse_installed_targets_rejects_absent_empty_and_similar() {
        assert!(!parse_installed_targets(
            "wasm32-unknown-unknown\nx86_64-unknown-linux-gnu\n"
        ));
        assert!(!parse_installed_targets(""));
        assert!(!parse_installed_targets("aarch64-linux-android-extra\n"));
    }

    #[test]
    fn android_target_check_ok_when_installed() {
        let check = android_target_check(Some("aarch64-linux-android\nx86_64-unknown-linux-gnu\n"));
        assert_eq!(check.name, "android-target");
        assert_eq!(check.status, CheckStatus::Ok);
        assert_eq!(check.detail, "aarch64-linux-android installed");
        assert_eq!(check.remediation, None);
    }

    #[test]
    fn android_target_check_warn_when_not_installed() {
        let check = android_target_check(Some("x86_64-unknown-linux-gnu\n"));
        assert_eq!(check.status, CheckStatus::Warn);
        let remediation = check.remediation.expect("warn carries remediation");
        assert!(
            remediation.contains("rustup target add aarch64-linux-android"),
            "{remediation}"
        );
    }

    #[test]
    fn android_target_check_warn_when_rustup_missing() {
        let check = android_target_check(None);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("rustup"), "{}", check.detail);
        let remediation = check.remediation.expect("warn carries remediation");
        assert!(remediation.contains("rustup"), "{remediation}");
    }

    #[test]
    fn java_check_ok_with_version_line() {
        let line = "openjdk version \"21.0.13.1\" 2026-11-17 LTS";
        let check = java_check_from_version(Some(line));
        assert_eq!(check.name, "java");
        assert_eq!(check.status, CheckStatus::Ok);
        assert_eq!(check.detail, line);
        assert_eq!(check.remediation, None);
    }

    #[test]
    fn java_check_warn_without_java() {
        let check = java_check_from_version(None);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("java"), "{}", check.detail);
        let remediation = check.remediation.expect("warn carries remediation");
        assert!(remediation.contains("JDK"), "{remediation}");
    }

    #[test]
    fn first_non_empty_line_trims_and_skips_blanks() {
        assert_eq!(
            first_non_empty_line("\n  \r\n  openjdk version \"21\"  \nsecond"),
            Some("openjdk version \"21\"".to_owned())
        );
        assert_eq!(first_non_empty_line(" \n\t\n"), None);
    }

    // -- Project / workspace detection (temp-dir fixtures) --

    #[test]
    fn find_workspace_root_walks_up() {
        let root = temp_dir("ws_root");
        std::fs::create_dir_all(root.join("crates/dabi_editor")).expect("editor dir");
        let nested = root.join("crates/dabi_cli/src");
        std::fs::create_dir_all(&nested).expect("nested dir");
        assert_eq!(find_workspace_root(&nested), Some(root.clone()));
        assert_eq!(find_workspace_root(&root), Some(root.clone()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn find_workspace_root_via_cargo_and_cli_marker_walks_up() {
        // Bundle-hint marker: Cargo.toml + crates/dabi_cli (no
        // crates/dabi_editor directory in this fixture).
        let root = temp_dir("ws_root_cargo_cli");
        std::fs::write(root.join("Cargo.toml"), "[workspace]\n").expect("workspace manifest");
        std::fs::create_dir_all(root.join("crates/dabi_cli")).expect("cli dir");
        let nested = root.join("some/deep/project");
        std::fs::create_dir_all(&nested).expect("nested dir");
        assert_eq!(find_workspace_root(&nested), Some(root.clone()));
        assert_eq!(find_workspace_root(&root), Some(root.clone()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn find_workspace_root_none_outside_workspace() {
        let dir = temp_dir("ws_none");
        assert_eq!(find_workspace_root(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn project_check_explicit_path() {
        let root = temp_dir("proj_ok");
        std::fs::write(root.join("Cargo.toml"), "[package]\n").expect("manifest");
        let check = project_check(Some(&root), Path::new("/unused"));
        assert_eq!(check.status, CheckStatus::Ok);
        assert_eq!(check.detail, root.display().to_string());

        let missing = root.join("nope");
        let check = project_check(Some(&missing), Path::new("/unused"));
        assert_eq!(check.status, CheckStatus::Fail);

        let no_manifest = temp_dir("proj_no_manifest");
        let check = project_check(Some(&no_manifest), Path::new("/unused"));
        assert_eq!(check.status, CheckStatus::Fail);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&no_manifest);
    }

    #[test]
    fn project_check_autodetect_warns_outside_workspace() {
        let dir = temp_dir("proj_autodetect_none");
        let check = project_check(None, &dir);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("pass --project"), "{}", check.detail);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- PATH lookup (pure over injected candidates) --

    #[test]
    fn find_on_path_scans_dirs_in_order() {
        use std::ffi::OsStr;
        let sep = if cfg!(windows) { ";" } else { ":" };
        let joined = format!("/a{sep}/b{sep}/c");
        let found = find_on_path(Some(OsStr::new(&joined)), |candidate| {
            candidate == Path::new("/b/blender")
        });
        assert_eq!(found, Some(PathBuf::from("/b/blender")));
        assert_eq!(find_on_path(None, |_| true), None);
    }

    // -- Inspect / new (real repo fixtures + temp dirs) --

    fn fixture(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    #[test]
    fn inspect_box_glb_counts_and_render() {
        let path = fixture("glb/Box.glb");
        let summary = run_inspect(&path).expect("Box.glb inspects");
        assert_eq!(summary.format, "glb");
        assert_eq!(summary.meshes, 1);
        assert_eq!(summary.triangles, 12);
        let human = render_inspect_human(&summary);
        assert!(human.contains("format: glb"), "{human}");
        assert!(human.contains("triangles: 12"), "{human}");
        // JSON round-trips through the derived Deserialize.
        let json = summary.to_json_pretty();
        let back: InspectSummary =
            serde_json::from_str(&json).expect("inspect JSON must parse back");
        assert_eq!(back, summary);
    }

    #[test]
    fn inspect_fox_glb_skins_and_animations() {
        let summary = run_inspect(&fixture("glb/Fox.glb")).expect("Fox.glb inspects");
        assert_eq!(summary.skins, 1);
        assert_eq!(summary.animations, 3);
    }

    #[test]
    fn inspect_box_animated_has_one_animation() {
        let summary =
            run_inspect(&fixture("glb/BoxAnimated.glb")).expect("BoxAnimated.glb inspects");
        assert_eq!(summary.animations, 1);
    }

    #[test]
    fn inspect_cube_fbx_counts() {
        let summary = run_inspect(&fixture("fbx/cube.fbx")).expect("cube.fbx inspects");
        assert_eq!(summary.format, "fbx");
        assert_eq!(summary.meshes, 1);
    }

    #[test]
    fn inspect_triangle_obj_counts() {
        let summary = run_inspect(&fixture("obj/triangle.obj")).expect("triangle.obj inspects");
        assert_eq!(summary.format, "obj");
        assert_eq!(summary.meshes, 1);
        assert_eq!(summary.triangles, 1);
    }

    /// Synthetic `export.json` manifest payload (target `"desktop"`):
    /// proves the content scan that `classify_pack_entry` and
    /// `pack_inspect_summary` share. Keys are fixed 64-hex strings.
    fn synthetic_manifest_payload() -> Vec<u8> {
        format!(
            "{{\"project\":\"synth\",\"target\":\"desktop\",\"scene_key\":\"{}\",\"textures\":[{{\"key\":\"{}\",\"source_index\":0,\"bytes\":12}}],\"audios\":[{{\"key\":\"{}\",\"source_index\":0,\"bytes\":12}}],\"format_version\":1}}",
            "a".repeat(64),
            "b".repeat(64),
            "c".repeat(64),
        )
        .into_bytes()
    }

    #[test]
    fn pack_manifest_parse_requires_scene_key_and_format_version() {
        let manifest = parse_pack_manifest(&synthetic_manifest_payload()).expect("manifest parses");
        assert_eq!(manifest.project.as_deref(), Some("synth"));
        assert_eq!(manifest.target.as_deref(), Some("desktop"));
        assert_eq!(manifest.scene_key, "a".repeat(64));
        assert_eq!(manifest.texture_keys, vec!["b".repeat(64)]);
        assert_eq!(manifest.audio_keys, vec!["c".repeat(64)]);

        // Arbitrary JSON with a `scene_key` but no `format_version`
        // is not an export manifest.
        assert!(parse_pack_manifest(br#"{"scene_key":"x"}"#).is_none());
        assert!(parse_pack_manifest(b"not json").is_none());
        assert!(parse_pack_manifest(b"[]").is_none());
    }

    #[test]
    fn pack_entry_classification_by_manifest_and_content() {
        let manifest = parse_pack_manifest(&synthetic_manifest_payload()).expect("manifest");
        let known: Vec<String> = [ExportTarget::Desktop, ExportTarget::Mobile]
            .iter()
            .map(|target| export_manifest_key(*target).as_str().to_owned())
            .collect();
        let scene_key = "a".repeat(64);
        let texture_key = "b".repeat(64);
        let audio_key = "c".repeat(64);
        let unknown_key = "d".repeat(64);

        // Rule 1: a known manifest key classifies even with no payload.
        assert_eq!(
            classify_pack_entry(&known[0], None, None, &known),
            "manifest"
        );
        // Rule 2: the manifest payload itself classifies by content,
        // under an unknown (future-target) key.
        assert_eq!(
            classify_pack_entry(
                &unknown_key,
                Some(&synthetic_manifest_payload()),
                Some(&manifest),
                &known,
            ),
            "manifest"
        );
        // Rule 3: manifest-listed keys classify with no payload.
        assert_eq!(
            classify_pack_entry(&scene_key, None, Some(&manifest), &known),
            "scene"
        );
        assert_eq!(
            classify_pack_entry(&texture_key, None, Some(&manifest), &known),
            "texture"
        );
        assert_eq!(
            classify_pack_entry(&audio_key, None, Some(&manifest), &known),
            "audio"
        );
        // Rule 4: content magics with no manifest at all.
        let mut ktx2 = PACK_KTX2_MAGIC.to_vec();
        ktx2.extend_from_slice(b"payload");
        assert_eq!(
            classify_pack_entry(&texture_key, Some(&ktx2), None, &known),
            "texture"
        );
        let wav = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
        assert_eq!(
            classify_pack_entry(&audio_key, Some(&wav), None, &known),
            "audio"
        );
        let scene = br#"{"format_version":1,"scene":{"name":"main"}}"#.to_vec();
        assert_eq!(
            classify_pack_entry(&scene_key, Some(&scene), None, &known),
            "scene"
        );
        // Rule 5: unrecognized payload / no payload.
        assert_eq!(
            classify_pack_entry(&unknown_key, Some(b"opaque bytes"), None, &known),
            "unknown"
        );
        assert_eq!(
            classify_pack_entry(&unknown_key, None, None, &known),
            "unknown"
        );
    }

    #[test]
    fn inspect_pack_without_manifest_lists_entries() {
        // Hand-built pack through the public writer seam
        // (`dabi_assets::build_pack`): one opaque entry, no manifest.
        // Inspect is a diagnostic, not a loader: no error, entries
        // still listed, manifest fields empty.
        let dir = temp_dir("inspect_pack_no_manifest");
        let key = dabi_assets::CookKey::compute(b"opaque-payload", "test", "1", "", 1, "test");
        let bytes =
            dabi_assets::build_pack(&[(key.clone(), b"opaque payload".to_vec())]).expect("pack");
        let path = dir.join("bare.dabipak");
        std::fs::write(&path, &bytes).expect("pack writes");

        let summary = run_inspect(&path).expect("manifest-less pack still inspects");
        assert_eq!(summary.format, "dabipak");
        assert_eq!(summary.meshes, 0);
        assert_eq!(summary.pack_entries, 1);
        assert_eq!(
            summary.pack_total_bytes,
            u64::try_from(bytes.len()).expect("pack length fits u64")
        );
        assert!(!summary.pack_manifest_present);
        assert_eq!(summary.pack_scene_key, None);
        assert_eq!(summary.pack_project, None);
        assert_eq!(summary.pack_target, None);
        assert_eq!(summary.pack_entries_detail.len(), 1);
        assert_eq!(summary.pack_entries_detail[0].key, key.as_str());
        assert_eq!(
            summary.pack_entries_detail[0].bytes,
            b"opaque payload".len()
        );
        assert_eq!(summary.pack_entries_detail[0].kind, "unknown");
        let human = render_inspect_human(&summary);
        assert!(human.contains("pack_manifest_present: false"), "{human}");
        assert!(human.contains("pack_project: unknown"), "{human}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_pack_garbage_bytes_err_open_pack_prefix() {
        let dir = temp_dir("inspect_pack_garbage");
        let path = dir.join("junk.dabipak");
        std::fs::write(&path, b"this is not a dabipak pack at all").expect("junk writes");
        let error = run_inspect(&path).expect_err("garbage pack must err");
        assert!(
            error.contains(&format!("failed to open pack {}", path.display())),
            "{error}"
        );

        let missing = dir.join("missing.dabipak");
        let error = run_inspect(&missing).expect_err("missing pack must err");
        assert!(
            error.contains(&format!("failed to read {}:", missing.display())),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_pack_human_cap_and_more_line() {
        // 25 opaque entries: human output caps at 20 `pack_entry:`
        // lines plus a `pack_entries_more: +5 more` remainder; the
        // JSON form always carries the full detail list.
        let dir = temp_dir("inspect_pack_cap");
        let entries: Vec<(dabi_assets::CookKey, Vec<u8>)> = (0_u32..25)
            .map(|i| {
                (
                    dabi_assets::CookKey::compute(
                        format!("payload-{i}").as_bytes(),
                        "test",
                        "1",
                        "",
                        1,
                        "test",
                    ),
                    b"x".to_vec(),
                )
            })
            .collect();
        let bytes = dabi_assets::build_pack(&entries).expect("pack builds");
        let path = dir.join("many.dabipak");
        std::fs::write(&path, &bytes).expect("pack writes");

        let summary = run_inspect(&path).expect("many-entry pack inspects");
        assert_eq!(summary.pack_entries, 25);
        assert_eq!(summary.pack_entries_detail.len(), 25);
        let human = render_inspect_human(&summary);
        assert_eq!(human.matches("pack_entry: ").count(), 20, "{human}");
        assert!(human.contains("pack_entries_more: +5 more"), "{human}");
        let back: InspectSummary =
            serde_json::from_str(&summary.to_json_pretty()).expect("pack JSON parses back");
        assert_eq!(back, summary);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_unknown_extension_and_missing_file_err() {
        let dir = temp_dir("inspect_unknown");
        let bogus = dir.join("thing.bogus");
        std::fs::write(&bogus, b"nope").expect("write bogus");
        let error = run_inspect(&bogus).expect_err("bogus extension must err");
        assert!(error.contains("unsupported inspect format"), "{error}");

        let missing = dir.join("missing.glb");
        let error = run_inspect(&missing).expect_err("missing file must err");
        assert!(error.contains("missing.glb"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn new_creates_project_files_and_rejects_nonempty() {
        let base = temp_dir("new_project");
        let dir = base.join("myproj");
        let created = run_new(&dir).expect("run_new creates");
        assert_eq!(created, dir);

        let manifest_path = dir.join("myproj.dabiproject");
        let manifest_text = std::fs::read_to_string(&manifest_path).expect("manifest exists");
        let manifest: serde_json::Value =
            serde_json::from_str(&manifest_text).expect("manifest parses");
        assert_eq!(manifest["name"], "myproj");
        assert_eq!(manifest["format_version"], 1);
        assert_eq!(manifest["engine_version"], "0.1.0");
        assert_eq!(manifest["start_scene"], "scenes/main.dabiscene");

        let scene_path = dir.join("scenes/main.dabiscene");
        let scene = dabi_scene::load_scene(&scene_path).expect("main scene loads");
        assert_eq!(scene.name, "main");
        // Starter scene carries a visible cube (editor requires meshes).
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].triangle_count(), 12);
        assert_eq!(scene.nodes[0].mesh, Some(0));

        let error = run_new(&dir).expect_err("second run_new must err");
        assert_eq!(error, "target directory exists and is not empty");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn new_creates_nested_parents_and_reuses_empty_dir() {
        let base = temp_dir("new_nested");
        let nested = base.join("a/b/c");
        run_new(&nested).expect("nested run_new creates parents");
        assert!(nested.join("c.dabiproject").is_file());
        assert!(nested.join("scenes/main.dabiscene").is_file());

        let empty = base.join("emptyproj");
        std::fs::create_dir_all(&empty).expect("empty dir");
        run_new(&empty).expect("existing empty dir is reused");
        assert!(empty.join("emptyproj.dabiproject").is_file());
        let _ = std::fs::remove_dir_all(&base);
    }

    // -- Live host integration: shape only (statuses are host facts) --

    #[test]
    fn run_doctor_reports_all_expected_checks() {
        let report = run_doctor(None);
        let names: Vec<&str> = report
            .checks
            .iter()
            .map(|check| check.name.as_str())
            .collect();
        // Exact order is the contract; android/java statuses are
        // host facts and deliberately not asserted here.
        assert_eq!(
            names,
            [
                "rustc",
                "cargo",
                "blender",
                "gpu",
                "git",
                "android-sdk",
                "android-target",
                "targets",
                "java",
                "project",
            ]
        );
        let rustc = report
            .checks
            .iter()
            .find(|check| check.name == "rustc")
            .expect("rustc check present");
        assert_eq!(
            rustc.status,
            CheckStatus::Ok,
            "rustc detail: {}",
            rustc.detail
        );
        assert_ne!(rustc.detail, "");
        // The JSON form of the live report must parse back.
        let parsed: serde_json::Value =
            serde_json::from_str(&report.to_json_pretty()).expect("live JSON parses");
        assert_eq!(
            parsed["checks"].as_array().expect("checks array").len(),
            report.checks.len()
        );
    }

    // -- Validate / formats / open parsing --

    #[test]
    fn parse_validate_formats_open_variants() {
        assert_eq!(
            parse_args(&strings(&["validate", "scenes/main.dabiscene"])),
            Ok(CliCommand::Validate {
                path: PathBuf::from("scenes/main.dabiscene"),
                json: false
            })
        );
        assert_eq!(
            parse_args(&strings(&["validate", "--json", "game"])),
            Ok(CliCommand::Validate {
                path: PathBuf::from("game"),
                json: true
            })
        );
        assert_eq!(
            parse_args(&strings(&["validate", "game", "--json"])),
            Ok(CliCommand::Validate {
                path: PathBuf::from("game"),
                json: true
            })
        );
        assert_eq!(
            parse_args(&strings(&["validate", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(
            parse_args(&strings(&["formats"])),
            Ok(CliCommand::Formats { json: false })
        );
        assert_eq!(
            parse_args(&strings(&["formats", "--json"])),
            Ok(CliCommand::Formats { json: true })
        );
        assert_eq!(
            parse_args(&strings(&["open", "my-game"])),
            Ok(CliCommand::Open {
                target: PathBuf::from("my-game"),
                editor_bin: None
            })
        );
        // Space and equals forms for --editor-bin, before/after
        // the positional; duplicates: last wins (mirrors run).
        assert_eq!(
            parse_args(&strings(&[
                "open",
                "my-game",
                "--editor-bin",
                "target/debug/dabi_editor"
            ])),
            Ok(CliCommand::Open {
                target: PathBuf::from("my-game"),
                editor_bin: Some(PathBuf::from("target/debug/dabi_editor"))
            })
        );
        assert_eq!(
            parse_args(&strings(&[
                "open",
                "--editor-bin=/opt/dabi/dabi_editor",
                "my-game"
            ])),
            Ok(CliCommand::Open {
                target: PathBuf::from("my-game"),
                editor_bin: Some(PathBuf::from("/opt/dabi/dabi_editor"))
            })
        );
        assert_eq!(
            parse_args(&strings(&[
                "open",
                "my-game",
                "--editor-bin",
                "/first/dabi_editor",
                "--editor-bin=/second/dabi_editor"
            ])),
            Ok(CliCommand::Open {
                target: PathBuf::from("my-game"),
                editor_bin: Some(PathBuf::from("/second/dabi_editor"))
            })
        );
        assert_eq!(
            parse_args(&strings(&["open", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(
            parse_args(&strings(&["formats", "-h"])),
            Ok(CliCommand::Help)
        );
    }

    #[test]
    fn parse_validate_formats_open_usage_errors() {
        let cases: Vec<(Vec<String>, UsageError)> = vec![
            (
                strings(&["validate"]),
                UsageError::MissingArgument("<path>"),
            ),
            (
                strings(&["validate", "--json"]),
                UsageError::MissingArgument("<path>"),
            ),
            (
                strings(&["validate", "a", "b"]),
                UsageError::UnexpectedArgument("b".to_owned()),
            ),
            (
                strings(&["validate", "a", "--bogus"]),
                UsageError::UnknownFlag("--bogus".to_owned()),
            ),
            (
                strings(&["formats", "extra"]),
                UsageError::UnexpectedArgument("extra".to_owned()),
            ),
            (
                strings(&["formats", "--bogus"]),
                UsageError::UnknownFlag("--bogus".to_owned()),
            ),
            (strings(&["open"]), UsageError::MissingArgument("<project>")),
            (
                strings(&["open", "--editor-bin", "/opt/dabi_editor"]),
                UsageError::MissingArgument("<project>"),
            ),
            (
                strings(&["open", "game", "--editor-bin"]),
                UsageError::MissingFlagValue("--editor-bin"),
            ),
            (
                strings(&["open", "game", "--json"]),
                UsageError::UnknownFlag("--json".to_owned()),
            ),
            (
                strings(&["open", "a", "b"]),
                UsageError::UnexpectedArgument("b".to_owned()),
            ),
        ];
        for (args, expected) in cases {
            assert_eq!(parse_args(&args), Err(expected), "args: {args:?}");
        }
    }

    // -- Import / cook parsing --

    #[test]
    fn parse_import_cook_variants() {
        assert_eq!(
            parse_args(&strings(&["import", "Box.glb", "--project", "my-game"])),
            Ok(CliCommand::Import {
                asset: PathBuf::from("Box.glb"),
                project: PathBuf::from("my-game"),
                out_scene: None,
                force: false,
                json: false
            })
        );
        // Flags in any position, space and equals forms.
        assert_eq!(
            parse_args(&strings(&[
                "import",
                "--json",
                "--project=my-game",
                "Box.glb",
                "--out-scene",
                "sub/Box.dabiscene",
                "--force"
            ])),
            Ok(CliCommand::Import {
                asset: PathBuf::from("Box.glb"),
                project: PathBuf::from("my-game"),
                out_scene: Some(PathBuf::from("sub/Box.dabiscene")),
                force: true,
                json: true
            })
        );
        assert_eq!(
            parse_args(&strings(&[
                "import",
                "Box.glb",
                "--project",
                "my-game",
                "--out-scene=Custom.dabiscene"
            ])),
            Ok(CliCommand::Import {
                asset: PathBuf::from("Box.glb"),
                project: PathBuf::from("my-game"),
                out_scene: Some(PathBuf::from("Custom.dabiscene")),
                force: false,
                json: false
            })
        );
        assert_eq!(
            parse_args(&strings(&["import", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(
            parse_args(&strings(&["cook", "red.png", "--out", "red.ktx2"])),
            Ok(CliCommand::Cook {
                input: PathBuf::from("red.png"),
                out: PathBuf::from("red.ktx2"),
                target: ExportTarget::Desktop,
                force: false,
                json: false
            })
        );
        assert_eq!(
            parse_args(&strings(&[
                "cook",
                "--target=mobile",
                "red.png",
                "--out=out/red.ktx2",
                "--force",
                "--json"
            ])),
            Ok(CliCommand::Cook {
                input: PathBuf::from("red.png"),
                out: PathBuf::from("out/red.ktx2"),
                target: ExportTarget::Mobile,
                force: true,
                json: true
            })
        );
        assert_eq!(
            parse_args(&strings(&[
                "cook", "red.png", "--out", "red.ktx2", "--target", "desktop"
            ])),
            Ok(CliCommand::Cook {
                input: PathBuf::from("red.png"),
                out: PathBuf::from("red.ktx2"),
                target: ExportTarget::Desktop,
                force: false,
                json: false
            })
        );
        assert_eq!(parse_args(&strings(&["cook", "-h"])), Ok(CliCommand::Help));
    }

    #[test]
    fn parse_import_cook_usage_errors() {
        let cases: Vec<(Vec<String>, UsageError)> = vec![
            (
                strings(&["import"]),
                UsageError::MissingArgument("<asset-file>"),
            ),
            (
                strings(&["import", "--project", "my-game"]),
                UsageError::MissingArgument("<asset-file>"),
            ),
            (
                strings(&["import", "Box.glb"]),
                UsageError::MissingRequiredFlag("--project"),
            ),
            (
                strings(&["import", "Box.glb", "--json"]),
                UsageError::MissingRequiredFlag("--project"),
            ),
            (
                strings(&["import", "Box.glb", "--project"]),
                UsageError::MissingFlagValue("--project"),
            ),
            (
                strings(&["import", "Box.glb", "--project="]),
                UsageError::InvalidFlagValue("--project", String::new()),
            ),
            (
                strings(&["import", "Box.glb", "--project", ""]),
                UsageError::InvalidFlagValue("--project", String::new()),
            ),
            (
                strings(&["import", "Box.glb", "--project", "g", "--out-scene"]),
                UsageError::MissingFlagValue("--out-scene"),
            ),
            (
                strings(&["import", "Box.glb", "--project", "g", "--out-scene="]),
                UsageError::InvalidFlagValue("--out-scene", String::new()),
            ),
            (
                strings(&["import", "Box.glb", "--project", "g", "--bogus"]),
                UsageError::UnknownFlag("--bogus".to_owned()),
            ),
            (
                strings(&["import", "Box.glb", "--project", "g", "--force=true"]),
                UsageError::UnknownFlag("--force=true".to_owned()),
            ),
            (
                strings(&["import", "a.glb", "b.glb", "--project", "g"]),
                UsageError::UnexpectedArgument("b.glb".to_owned()),
            ),
            (
                strings(&["cook"]),
                UsageError::MissingArgument("<texture-file>"),
            ),
            (
                strings(&["cook", "--out", "red.ktx2"]),
                UsageError::MissingArgument("<texture-file>"),
            ),
            (
                strings(&["cook", "red.png"]),
                UsageError::MissingRequiredFlag("--out"),
            ),
            (
                strings(&["cook", "red.png", "--json"]),
                UsageError::MissingRequiredFlag("--out"),
            ),
            (
                strings(&["cook", "red.png", "--out"]),
                UsageError::MissingFlagValue("--out"),
            ),
            (
                strings(&["cook", "red.png", "--out="]),
                UsageError::InvalidFlagValue("--out", String::new()),
            ),
            (
                strings(&["cook", "red.png", "--out", ""]),
                UsageError::InvalidFlagValue("--out", String::new()),
            ),
            (
                strings(&["cook", "red.png", "--out", "r.ktx2", "--target"]),
                UsageError::MissingFlagValue("--target"),
            ),
            (
                strings(&["cook", "red.png", "--out", "r.ktx2", "--target", "bogus"]),
                UsageError::InvalidFlagValue("--target", "bogus".to_owned()),
            ),
            (
                strings(&["cook", "red.png", "--out", "r.ktx2", "--bogus"]),
                UsageError::UnknownFlag("--bogus".to_owned()),
            ),
            (
                strings(&["cook", "a.png", "b.png", "--out", "r.ktx2"]),
                UsageError::UnexpectedArgument("b.png".to_owned()),
            ),
        ];
        for (args, expected) in cases {
            assert_eq!(parse_args(&args), Err(expected), "args: {args:?}");
        }
    }

    // -- Validate command execution --

    #[test]
    fn validate_project_and_scene_ok() {
        let base = temp_dir("validate_ok");
        let dir = base.join("valproj");
        run_new(&dir).expect("run_new scaffolds");

        let report = run_validate(&dir);
        assert!(report.valid, "{report:?}");
        assert_eq!(report.exit_code(), 0);
        assert_eq!(report.kind, "project");
        assert_eq!(report.project.as_deref(), Some("valproj"));
        assert_eq!(report.start_scene.as_deref(), Some("scenes/main.dabiscene"));
        assert_eq!(report.meshes, 1);
        assert_eq!(report.nodes, 1);
        assert!(!report.terrain);
        assert_eq!(report.errors, Vec::<String>::new(), "{report:?}");
        let human = render_validate_human(&report);
        assert!(human.contains("kind: project"), "{human}");
        assert!(human.contains("valid: true"), "{human}");
        assert!(human.contains("meshes: 1"), "{human}");
        let back: ValidateReport =
            serde_json::from_str(&report.to_json_pretty()).expect("validate JSON parses back");
        assert_eq!(back, report);

        // A lone .dabiproject file validates its project directory.
        let manifest_file = dir.join("valproj.dabiproject");
        let by_file = run_validate(&manifest_file);
        assert!(by_file.valid, "{by_file:?}");
        assert_eq!(by_file.kind, "project");

        // The starter scene alone validates as kind `scene`.
        let scene_report = run_validate(&dir.join("scenes/main.dabiscene"));
        assert!(scene_report.valid, "{scene_report:?}");
        assert_eq!(scene_report.kind, "scene");
        assert_eq!(scene_report.meshes, 1);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_terrain_project_reports_terrain() {
        let base = temp_dir("validate_terrain");
        let dir = base.join("terraval");
        run_new_opts(
            &dir,
            &NewOptions {
                terrain: true,
                template: ProjectTemplate::Empty,
            },
        )
        .expect("terrain project scaffolds");
        let report = run_validate(&dir.join("scenes/main.dabiscene"));
        assert!(report.valid, "{report:?}");
        assert!(report.terrain);
        assert!(render_validate_human(&report).contains("terrain: true"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_project_missing_manifest_and_missing_start_scene() {
        let base = temp_dir("validate_bad_proj");
        let empty = base.join("emptydir");
        std::fs::create_dir_all(&empty).expect("empty dir");
        let report = run_validate(&empty);
        assert!(!report.valid);
        assert_eq!(report.exit_code(), 1);
        assert_eq!(report.kind, "project");
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("no .dabiproject manifest")),
            "{report:?}"
        );

        let dir = base.join("brokenproj");
        run_new(&dir).expect("run_new scaffolds");
        std::fs::remove_file(dir.join("scenes/main.dabiscene")).expect("remove start scene");
        let report = run_validate(&dir);
        assert!(!report.valid, "{report:?}");
        assert_eq!(report.project.as_deref(), Some("brokenproj"));
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("load start scene")),
            "{report:?}"
        );
        let human = render_validate_human(&report);
        assert!(human.contains("valid: false"), "{human}");
        assert!(human.contains("error: load start scene"), "{human}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_corrupt_scene_missing_and_unsupported() {
        let dir = temp_dir("validate_scene_errs");
        let junk = dir.join("junk.dabiscene");
        std::fs::write(&junk, b"this is not a scene").expect("junk scene writes");
        let report = run_validate(&junk);
        assert!(!report.valid);
        assert_eq!(report.kind, "scene");
        assert!(
            report.errors.iter().any(|error| error.contains("load ")),
            "{report:?}"
        );

        let missing = dir.join("no-such.dabiscene");
        let report = run_validate(&missing);
        assert!(!report.valid);
        assert_eq!(report.kind, "unknown");
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("validate target not found")),
            "{report:?}"
        );

        let glb = dir.join("model.glb");
        std::fs::write(&glb, b"glTF").expect("glb writes");
        let report = run_validate(&glb);
        assert!(!report.valid);
        assert_eq!(report.kind, "unknown");
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("unsupported validate target")),
            "{report:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_exported_pak_ok_and_manifestless_pak_invalid() {
        let base = temp_dir("validate_pak");
        let project = base.join("pakproj");
        run_new(&project).expect("run_new scaffolds");
        run_export(&project, ExportTarget::Desktop, None, false, None).expect("desktop export");
        let pak = project.join("dist/assets.dabipak");
        let report = run_validate(&pak);
        assert!(report.valid, "{report:?}");
        assert_eq!(report.kind, "pak");
        assert_eq!(report.project.as_deref(), Some("pakproj"));
        assert_eq!(report.pack_target.as_deref(), Some("desktop"));
        assert_eq!(report.pack_entries, 2);
        assert_eq!(report.meshes, 1);
        let human = render_validate_human(&report);
        assert!(human.contains("pack_entries: 2"), "{human}");
        assert!(human.contains("pack_target: desktop"), "{human}");

        // A pack with no export manifest cannot resolve its scene:
        // validate (unlike inspect's listing) must say so.
        let key = dabi_assets::CookKey::compute(b"opaque", "test", "1", "", 1, "test");
        let opaque_bytes =
            dabi_assets::build_pack(&[(key, b"opaque payload".to_vec())]).expect("pack");
        let bare_path = base.join("bare.dabipak");
        std::fs::write(&bare_path, &opaque_bytes).expect("bare pack writes");
        let report = run_validate(&bare_path);
        assert!(!report.valid, "{report:?}");
        assert_eq!(report.pack_entries, 1);
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("no export manifest entry")),
            "{report:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_pak_dangling_manifest_refs_and_garbage() {
        let dir = temp_dir("validate_pak_dangling");
        // Synthetic manifest naming scene/texture/audio keys that
        // are not in the pack: every dangling reference is an error.
        let manifest_key =
            dabi_assets::CookKey::compute(b"manifest-entry", "test", "1", "", 1, "test");
        let bytes = dabi_assets::build_pack(&[(manifest_key, synthetic_manifest_payload())])
            .expect("pack builds");
        let path = dir.join("dangling.dabipak");
        std::fs::write(&path, &bytes).expect("pack writes");
        let report = run_validate(&path);
        assert!(!report.valid, "{report:?}");
        assert_eq!(report.project.as_deref(), Some("synth"));
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("not found in pack")),
            "{report:?}"
        );
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("scene_key")),
            "{report:?}"
        );

        let junk = dir.join("junk.dabipak");
        std::fs::write(&junk, b"not a pack").expect("junk writes");
        let report = run_validate(&junk);
        assert!(!report.valid);
        assert!(
            report
                .errors
                .iter()
                .any(|error| error.contains("failed to open pack")),
            "{report:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Formats command --

    #[test]
    fn formats_list_matches_dispatch_and_derived_cook_targets() {
        let report = run_formats();
        let formats: Vec<&str> = report
            .formats
            .iter()
            .map(|info| info.format.as_str())
            .collect();
        for expected in [
            "glb",
            "gltf",
            "fbx",
            "obj",
            "usda",
            "wav",
            "dabipak",
            "dabiproject",
            "dabiscene",
            "export.json",
            "audio passthrough",
        ] {
            assert!(
                formats.contains(&expected),
                "missing {expected} in {formats:?}"
            );
        }
        // Cook entries are derived from the ExportTarget dispatch:
        // their format labels carry each target's compression.
        for target in [ExportTarget::Desktop, ExportTarget::Mobile] {
            let label = format!("ktx2/{}", target.compression().as_str());
            let entry = report
                .formats
                .iter()
                .find(|info| info.format == label)
                .unwrap_or_else(|| panic!("missing cook entry {label}"));
            assert_eq!(entry.category, "cook");
            assert!(entry.backend.contains(target.as_str()), "{}", entry.backend);
            assert!(
                entry.notes.contains("external textures are rejected"),
                "{}",
                entry.notes
            );
        }
        // Honest limit notes are part of the contract.
        let usda = report
            .formats
            .iter()
            .find(|info| info.format == "usda")
            .expect("usda entry");
        assert!(usda.notes.contains("binary USD"), "{}", usda.notes);
        assert!(usda.notes.contains("rejected"), "{}", usda.notes);

        let human = render_formats_human(&report);
        assert!(human.contains("format: glb (import;"), "{human}");
        assert!(human.contains("format: ktx2/bc7 (cook;"), "{human}");
        assert!(human.contains("format: ktx2/astc4x4 (cook;"), "{human}");
        let back: FormatsReport =
            serde_json::from_str(&report.to_json_pretty()).expect("formats JSON parses back");
        assert_eq!(back, report);
    }

    #[test]
    fn formats_import_entries_match_inspect_dispatch() {
        // Drift guard: every import-category extension in the
        // formats list must be accepted by run_inspect's dispatch
        // (a missing file yields a read/import error, never the
        // unsupported-format error).
        let dir = temp_dir("formats_drift");
        for info in supported_formats() {
            if info.category != "import" {
                continue;
            }
            let path = dir.join(format!("missing.{}", info.format));
            let error = run_inspect(&path).expect_err("missing import path must err");
            assert!(
                !error.contains("unsupported inspect format"),
                "{} via {}: {error}",
                info.format,
                info.backend
            );
        }
        // Binary USD is deliberately not an inspect format.
        let usd = dir.join("model.usd");
        let error = run_inspect(&usd).expect_err("usd must err");
        assert!(error.contains("unsupported inspect format"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Open command: locate precedence (injected exists checker) --

    #[test]
    fn locate_editor_precedence_explicit_then_env_then_candidates() {
        let explicit = Path::new("/explicit/dabi_editor");
        let env_bin = Path::new("/env/dabi_editor");
        let release = PathBuf::from("/ws/target/release/dabi_editor");
        let debug = PathBuf::from("/ws/target/debug/dabi_editor");
        let candidates = vec![release.clone(), debug.clone(), PathBuf::from("dabi_editor")];
        assert_eq!(
            locate_editor_binary_with(Some(explicit), Some(env_bin), &candidates, |_| true),
            Ok(explicit.to_path_buf())
        );
        assert_eq!(
            locate_editor_binary_with(None, Some(env_bin), &candidates, |_| true),
            Ok(env_bin.to_path_buf())
        );
        assert_eq!(
            locate_editor_binary_with(None, None, &candidates, |_| true),
            Ok(release.clone())
        );
        assert_eq!(
            locate_editor_binary_with(None, None, &candidates, |path| path == debug),
            Ok(debug.clone())
        );
    }

    #[test]
    fn locate_editor_explicit_and_env_missing_err_naming_source() {
        let explicit = Path::new("/explicit/missing_editor");
        let env_bin = Path::new("/env/missing_editor");
        let candidates = vec![PathBuf::from("/ws/target/release/dabi_editor")];
        let error = locate_editor_binary_with(Some(explicit), Some(env_bin), &candidates, |path| {
            path != explicit
        })
        .expect_err("missing explicit must err before env fallback");
        assert!(error.contains("/explicit/missing_editor"), "{error}");
        assert!(error.contains("--editor-bin"), "{error}");

        let error =
            locate_editor_binary_with(None, Some(env_bin), &candidates, |path| path != env_bin)
                .expect_err("missing env binary must err before candidates");
        assert!(error.contains("DABI_EDITOR_BIN"), "{error}");
        assert!(error.contains("/env/missing_editor"), "{error}");

        let error = locate_editor_binary_with(None, None, &candidates, |_| false)
            .expect_err("no existing candidate must err (no fake success)");
        assert!(error.contains("cargo build -p dabi_editor"), "{error}");
        assert!(error.contains("--editor-bin"), "{error}");
        assert_eq!(
            error,
            "editor binary not found: build it first with `cargo build -p dabi_editor --release`, or pass --editor-bin <path>"
        );
    }

    #[test]
    fn editor_binary_candidates_order_release_debug_bare() {
        let hint = Path::new("/ws");
        let candidates = editor_binary_candidates(Some(hint));
        let release = hint.join("target/release/dabi_editor");
        let debug = hint.join("target/debug/dabi_editor");
        let pos = |needle: &Path| {
            candidates
                .iter()
                .position(|candidate| candidate == needle)
                .expect("candidate present")
        };
        assert!(pos(&release) < pos(&debug), "{candidates:?}");
        assert!(
            pos(&debug) < pos(Path::new("dabi_editor")),
            "{candidates:?}"
        );
        let bare_only = editor_binary_candidates(None);
        assert!(
            bare_only.contains(&PathBuf::from(EDITOR_BINARY_NAME)),
            "{bare_only:?}"
        );
        assert!(
            !bare_only.iter().any(|candidate| candidate.is_absolute()),
            "{bare_only:?}"
        );
    }

    #[test]
    fn find_named_on_path_scans_dirs_in_order() {
        use std::ffi::OsStr;
        let sep = if cfg!(windows) { ";" } else { ":" };
        let joined = format!("/a{sep}/b{sep}/c");
        let found = find_named_on_path(Some(OsStr::new(&joined)), "dabi_editor", |candidate| {
            candidate == Path::new("/c/dabi_editor")
        });
        assert_eq!(found, Some(PathBuf::from("/c/dabi_editor")));
        assert_eq!(find_named_on_path(None, "dabi_editor", |_| true), None);
        // The blender helper keeps its exact legacy behavior.
        assert_eq!(
            find_on_path(Some(OsStr::new(&joined)), |candidate| {
                candidate == Path::new("/a/blender")
            }),
            Some(PathBuf::from("/a/blender"))
        );
    }

    // -- Open command execution (fake editor scripts, cfg(unix)) --

    #[cfg(unix)]
    #[test]
    fn run_open_fake_editor_project_and_model_argv() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        let dir = temp_dir("open_fake_argv");
        let project = dir.join("gameproj");
        std::fs::create_dir_all(&project).expect("project dir");
        let model = dir.join("scene.glb");
        std::fs::write(&model, b"fake model").expect("model file");
        let argv_file = dir.join("argv.txt");
        let script = write_unix_script(
            &dir,
            "fake_editor",
            &format!(
                "printf '%s\\n' \"$@\" > '{}'\nexit 7\n",
                argv_file.display()
            ),
        );

        // Directory target: --project <dir>, exit code propagated.
        let summary = run_open(&project, Some(&script)).expect("open project with fake editor");
        assert_eq!(summary.mode, OpenMode::Project);
        assert_eq!(summary.exit_code, 7);
        assert_eq!(summary.editor_bin, script);
        let recorded = std::fs::read_to_string(&argv_file).expect("argv file written");
        let argv: Vec<&str> = recorded.lines().collect();
        assert_eq!(
            argv,
            vec!["--project", project.display().to_string().as_str()]
        );
        let human = render_open_human(&summary);
        assert!(human.contains("mode: project"), "{human}");
        assert!(human.contains("exit_code: 7"), "{human}");

        // File target: --model <file>.
        let summary = run_open(&model, Some(&script)).expect("open model with fake editor");
        assert_eq!(summary.mode, OpenMode::Model);
        let recorded = std::fs::read_to_string(&argv_file).expect("argv file rewritten");
        let argv: Vec<&str> = recorded.lines().collect();
        assert_eq!(argv, vec!["--model", model.display().to_string().as_str()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn run_open_missing_target_errs_before_spawn() {
        let _script_guard = FAKE_SCRIPT_LOCK.lock().expect("fake script lock");
        let dir = temp_dir("open_missing_target");
        let marker = dir.join("spawned.marker");
        let script = write_unix_script(
            &dir,
            "marker_editor",
            &format!("touch '{}'\nexit 0\n", marker.display()),
        );
        let missing = dir.join("no-such-project");
        let error = run_open(&missing, Some(&script))
            .expect_err("missing target must err before locating/spawning");
        assert_eq!(error, format!("target not found: {}", missing.display()));
        assert!(!marker.exists(), "editor script must not have executed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_open_explicit_missing_editor_bin_errs_naming_it() {
        let dir = temp_dir("open_missing_bin");
        let project = dir.join("gameproj");
        std::fs::create_dir_all(&project).expect("project dir");
        let missing_bin = dir.join("no-such-editor");
        let error = run_open(&project, Some(&missing_bin))
            .expect_err("explicit missing editor binary must err");
        assert!(
            error.contains(&missing_bin.display().to_string()),
            "{error}"
        );
        assert!(error.contains("--editor-bin"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
