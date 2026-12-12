//! `dabi` CLI entry point (Tier 6).
//!
//! Implements the `doctor`, `inspect`, `new`, `export`, and `run`
//! commands (spec section 11): environment prerequisite checks, asset
//! summary, project scaffolding, cooked-bundle export, and launching
//! the runtime player on a scene. All parsing and logic lives in the
//! `dabi_cli` library; this file only wires argv/stdout/exit codes.
//!
//! Exit codes: `0` success (doctor: all checks ok, or only warns
//! without `--strict`); `1` runtime failure (doctor: any `fail`, or
//! any `warn` with `--strict`; inspect/new/export: the operation
//! failed, reported as `dabi: ...` on stderr); `2` usage error
//! (usage on stderr). For `run`, the exit code is the runtime
//! child's code when it is `>= 0`; a child killed by a signal has
//! none (`run_scene_opts` returns `-1`) and maps to `1` here.

use std::path::Path;
use std::process::ExitCode;

use dabi_cli::{
    CliCommand, ExportOptions, NewOptions, RunOptions, USAGE, collect_args, parse_args,
    render_export_human, render_inspect_human, render_new_human, render_run_human, run_doctor,
    run_export_opts, run_inspect, run_new_opts, run_scene_opts,
};

fn main() -> ExitCode {
    match parse_args(&collect_args()) {
        Ok(CliCommand::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Version) => {
            println!("dabi {} (dabi_cli)", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Doctor {
            json,
            strict,
            project,
        }) => {
            let report = run_doctor(project.as_deref());
            if json {
                println!("{}", report.to_json_pretty());
            } else {
                println!("{}", report.render_human());
            }
            if report.overall_exit_code(strict) == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Ok(CliCommand::Inspect { path, json }) => match run_inspect(&path) {
            Ok(summary) => {
                if json {
                    println!("{}", summary.to_json_pretty());
                } else {
                    println!("{}", render_inspect_human(&summary));
                }
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("dabi: {error}");
                ExitCode::from(1)
            }
        },
        Ok(CliCommand::Export {
            project,
            target,
            out,
            bundle,
            build_release,
            runtime_bin,
        }) => match run_export_opts(
            &project,
            target,
            out.as_deref(),
            &ExportOptions {
                bundle,
                build_release,
                runtime_bin,
            },
        ) {
            Ok(summary) => {
                println!("{}", render_export_human(&summary));
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("dabi: {error}");
                ExitCode::from(1)
            }
        },
        Ok(CliCommand::Run {
            scene,
            runtime_bin,
            save_slot,
            slot_dir,
        }) => dispatch_run(
            &scene,
            runtime_bin.as_deref(),
            &RunOptions {
                save_slot,
                slot_dir,
            },
        ),
        Ok(CliCommand::New { dir, terrain }) => match run_new_opts(&dir, &NewOptions { terrain }) {
            Ok(created) => {
                println!("{}", render_new_human(&created, terrain));
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("dabi: {error}");
                ExitCode::from(1)
            }
        },
        Err(error) => {
            eprintln!("dabi: {error}");
            eprintln!();
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// `dabi run` dispatch: announce save-on-exit (when requested)
/// before spawning — the child inherits stdout/stderr, so the
/// line precedes its output; a plain run prints nothing extra —
/// then map the child's exit code as documented in
/// [`run_scene_opts`].
fn dispatch_run(scene: &Path, runtime_bin: Option<&Path>, opts: &RunOptions) -> ExitCode {
    if let Some(line) = render_run_human(opts) {
        println!("{line}");
    }
    match run_scene_opts(scene, runtime_bin, None, opts) {
        Ok(code) if code >= 0 => match u8::try_from(code) {
            Ok(byte) => ExitCode::from(byte),
            Err(_) => ExitCode::from(1),
        },
        // Signal death: no exit code (run_scene_opts returns -1) -> 1.
        Ok(_) => ExitCode::from(1),
        Err(error) => {
            eprintln!("dabi: {error}");
            ExitCode::from(1)
        }
    }
}
