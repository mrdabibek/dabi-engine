//! Dabi CLI logic (Tier 6): `dabi doctor` environment diagnostics.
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

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

/// Overall usage text printed for `--help` (stdout, exit 0) and for
/// usage errors (stderr, exit 2).
pub const USAGE: &str = "\
Usage: dabi doctor [--json] [--strict] [--project <path>]
       dabi --help
       dabi --version

Dabi Engine command-line tools (doctor slice, spec section 11).

Commands:
  doctor             Report environment prerequisites: rustc, cargo,
                     Blender, GPU adapters, git, Android SDK, project

Options (doctor):
  --json             Machine-readable JSON report on stdout
  --strict           Exit 1 when any check warns (not only on fail)
  --project <path>   Check this project directory (must contain
                     Cargo.toml); without it, a Dabi workspace root is
                     auto-detected from the current directory
  -h, --help         Show this help and exit 0

Exit codes: 0 all checks ok (or only warns without --strict);
1 a check failed (or any check warned with --strict); 2 usage error.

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
    /// `git`, `android-sdk`, `project`.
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
/// [`project_check`].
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
    String::from_utf8_lossy(&output.stdout)
        .lines()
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
    let paths = path_var?;
    std::env::split_paths(paths)
        .map(|dir| dir.join("blender"))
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

/// Android SDK check over injected `(variable name, value)`
/// candidates: `ok` when a set variable points at an existing
/// directory, `warn` otherwise. Pure over the filesystem `is_dir`
/// tests so it is unit-testable without touching the environment.
fn android_check(candidates: &[(&'static str, Option<PathBuf>)]) -> Check {
    for (name, value) in candidates {
        if let Some(path) = value
            && path.is_dir()
        {
            return Check {
                name: "android-sdk".to_owned(),
                status: CheckStatus::Ok,
                detail: format!("{name}={}", path.display()),
                remediation: None,
            };
        }
    }
    for (name, value) in candidates {
        let Some(path) = value else { continue };
        return Check {
            name: "android-sdk".to_owned(),
            status: CheckStatus::Warn,
            detail: format!(
                "{name} is set to {} but that directory does not exist; \
                 Android SDK not found; Android export unavailable (see ROADMAP Phase 6)",
                path.display()
            ),
            remediation: Some(
                "install the Android SDK and set ANDROID_HOME to its root".to_owned(),
            ),
        };
    }
    Check {
        name: "android-sdk".to_owned(),
        status: CheckStatus::Warn,
        detail: "Android SDK not found; Android export unavailable (see ROADMAP Phase 6)"
            .to_owned(),
        remediation: Some("install the Android SDK and set ANDROID_HOME to its root".to_owned()),
    }
}

/// Production Android SDK check from the real environment:
/// `$ANDROID_HOME`, then `$ANDROID_SDK_ROOT`.
fn check_android_sdk() -> Check {
    android_check(&[
        ("ANDROID_HOME", non_empty_var("ANDROID_HOME")),
        ("ANDROID_SDK_ROOT", non_empty_var("ANDROID_SDK_ROOT")),
    ])
}

/// Walks up from `start` (the start directory plus up to 8 parents)
/// looking for a Dabi workspace root: a directory containing
/// `crates/dabi_editor`. Pure given the filesystem.
fn find_workspace_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .take(9)
        .find(|candidate| candidate.join("crates/dabi_editor").is_dir())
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
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingCommand => write!(f, "missing command (expected `doctor`)"),
            Self::UnknownCommand(command) => write!(f, "unknown command: {command}"),
            Self::UnknownFlag(flag) => write!(f, "unknown flag: {flag}"),
            Self::MissingFlagValue(flag) => write!(f, "flag {flag} requires a value"),
            Self::UnexpectedArgument(arg) => write!(f, "unexpected argument: {arg}"),
        }
    }
}

impl std::error::Error for UsageError {}

/// Parses command-line arguments (excluding the program name).
///
/// Hand-written (no `clap` dependency): top level accepts
/// `--help`/`-h`, `--version`, and the `doctor` subcommand; `doctor`
/// accepts `--json`, `--strict`, `--project <path>` (or
/// `--project=<path>`), and `--help`/`-h`. Anything else is a
/// [`UsageError`]. Duplicate flags: the last one wins.
pub fn parse_args(args: &[String]) -> Result<CliCommand, UsageError> {
    let Some((first, rest)) = args.split_first() else {
        return Err(UsageError::MissingCommand);
    };
    match first.as_str() {
        "--help" | "-h" => Ok(CliCommand::Help),
        "--version" | "-V" => Ok(CliCommand::Version),
        "doctor" => parse_doctor_args(rest),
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
        assert_eq!(
            parse_args(&strings(&["new", "my-game"])),
            Err(UsageError::UnknownCommand("new".to_owned()))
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

    // -- Android check (pure over injected candidates) --

    #[test]
    fn android_check_ok_when_env_dir_exists() {
        let dir = temp_dir("android_ok");
        let check = android_check(&[
            ("ANDROID_HOME", Some(dir.clone())),
            ("ANDROID_SDK_ROOT", None),
        ]);
        assert_eq!(check.status, CheckStatus::Ok);
        assert!(check.detail.contains("ANDROID_HOME="), "{}", check.detail);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn android_check_warn_when_env_dir_missing() {
        let missing = temp_dir("android_missing_root").join("does-not-exist");
        let check = android_check(&[("ANDROID_HOME", Some(missing)), ("ANDROID_SDK_ROOT", None)]);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("does not exist"), "{}", check.detail);
    }

    #[test]
    fn android_check_warn_when_env_unset() {
        let check = android_check(&[("ANDROID_HOME", None), ("ANDROID_SDK_ROOT", None)]);
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(
            check.detail.contains("Android SDK not found"),
            "{}",
            check.detail
        );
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

    // -- Live host integration: shape only (statuses are host facts) --

    #[test]
    fn run_doctor_reports_all_expected_checks() {
        let report = run_doctor(None);
        let names: Vec<&str> = report
            .checks
            .iter()
            .map(|check| check.name.as_str())
            .collect();
        for expected in [
            "rustc",
            "cargo",
            "blender",
            "gpu",
            "git",
            "android-sdk",
            "project",
        ] {
            assert!(
                names.contains(&expected),
                "missing check {expected} in {names:?}"
            );
        }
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
}
