//! `dabi` CLI entry point (Tier 6).
//!
//! Implements the `doctor`, `inspect`, `new`, `export`, `run`,
//! `validate`, `formats`, `open`, `import`, and `cook` commands
//! (spec section 11):
//! environment prerequisite checks, asset summary, project
//! scaffolding, cooked-bundle export, launching the runtime player
//! on a scene, validating a project/scene/pack, listing the
//! supported formats, launching the editor on a project, importing
//! one asset into a project scene, and cooking one standalone
//! image to a `.ktx2` blob. All
//! parsing and logic lives in the `dabi_cli` library; this file
//! only wires argv/stdout/exit codes.
//!
//! Exit codes: `0` success (doctor: all checks ok, or only warns
//! without `--strict`); `1` runtime failure (doctor: any `fail`, or
//! any `warn` with `--strict`; inspect/new/export/open/import/cook: the
//! operation failed, reported as `dabi: ...` on stderr; validate:
//! the report is invalid); `2` usage error (usage on stderr). For
//! `run` and `open`, the exit code is the child's code when it is
//! `>= 0`; a child killed by a signal has none (`run_scene_opts` /
//! `run_open` return `-1`) and maps to `1` here.

use std::path::Path;
use std::process::ExitCode;

use dabi_cli::{
    CliCommand, ExportOptions, ExportTarget, NewOptions, ProjectTemplate, RunOptions, USAGE,
    collect_args, parse_args, render_cook_human, render_export_human, render_formats_human,
    render_import_human, render_inspect_human, render_new_human_with_template, render_open_human,
    render_run_human, render_validate_human, run_cook, run_doctor, run_export_opts, run_formats,
    run_import, run_inspect, run_new_opts, run_open, run_scene_opts, run_validate,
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
        }) => dispatch_doctor(json, strict, project.as_deref()),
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
        Ok(CliCommand::New {
            dir,
            terrain,
            template,
        }) => dispatch_new(&dir, terrain, template),
        Ok(CliCommand::Validate { path, json }) => dispatch_validate(&path, json),
        Ok(CliCommand::Formats { json }) => dispatch_formats(json),
        Ok(CliCommand::Open { target, editor_bin }) => {
            dispatch_open(&target, editor_bin.as_deref())
        }
        Ok(CliCommand::Import {
            asset,
            project,
            out_scene,
            force,
            json,
        }) => dispatch_import(&asset, &project, out_scene.as_deref(), force, json),
        Ok(CliCommand::Cook {
            input,
            out,
            target,
            force,
            json,
        }) => dispatch_cook(&input, &out, target, force, json),
        Err(error) => {
            eprintln!("dabi: {error}");
            eprintln!();
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// `dabi import` dispatch: print the import summary (human or
/// JSON); a failure is `dabi: ...` on stderr, exit 1.
#[allow(clippy::too_many_arguments)]
fn dispatch_import(
    asset: &Path,
    project: &Path,
    out_scene: Option<&Path>,
    force: bool,
    json: bool,
) -> ExitCode {
    match run_import(asset, project, out_scene, force) {
        Ok(summary) => {
            if json {
                println!("{}", summary.to_json_pretty());
            } else {
                println!("{}", render_import_human(&summary));
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("dabi: {error}");
            ExitCode::from(1)
        }
    }
}

/// `dabi cook` dispatch: print the cook report (human or JSON);
/// a failure is `dabi: ...` on stderr, exit 1.
fn dispatch_cook(
    input: &Path,
    out: &Path,
    target: ExportTarget,
    force: bool,
    json: bool,
) -> ExitCode {
    match run_cook(input, out, target, force) {
        Ok(summary) => {
            if json {
                println!("{}", summary.to_json_pretty());
            } else {
                println!("{}", render_cook_human(&summary));
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("dabi: {error}");
            ExitCode::from(1)
        }
    }
}

/// `dabi new` dispatch: scaffold with `options`, print the
/// summary line (effective terrain, so `action` reports its
/// implied terrain), exit `1` on failure.
fn dispatch_new(dir: &Path, terrain: bool, template: ProjectTemplate) -> ExitCode {
    let options = NewOptions { terrain, template };
    match run_new_opts(dir, &options) {
        Ok(created) => {
            println!(
                "{}",
                render_new_human_with_template(&created, options.effective_terrain(), template)
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("dabi: {error}");
            ExitCode::from(1)
        }
    }
}

/// `dabi doctor` dispatch: print the report (human or JSON) on
/// stdout; exit `1` when any check failed, or any warned under
/// `--strict` (see [`dabi_cli::DoctorReport::overall_exit_code`]).
fn dispatch_doctor(json: bool, strict: bool, project: Option<&Path>) -> ExitCode {
    let report = run_doctor(project);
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

/// `dabi validate` dispatch: print the report (human or JSON) on
/// stdout either way (mirrors `doctor`); exit `1` when invalid.
fn dispatch_validate(path: &Path, json: bool) -> ExitCode {
    let report = run_validate(path);
    if json {
        println!("{}", report.to_json_pretty());
    } else {
        println!("{}", render_validate_human(&report));
    }
    if report.exit_code() == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// `dabi formats` dispatch: print the listing (human or JSON) on
/// stdout; always exit `0` (the listing itself cannot fail).
fn dispatch_formats(json: bool) -> ExitCode {
    let report = run_formats();
    if json {
        println!("{}", report.to_json_pretty());
    } else {
        println!("{}", render_formats_human(&report));
    }
    ExitCode::SUCCESS
}

/// `dabi open` dispatch: launch the editor (child inherits
/// stdout/stderr), print the launch summary, and map the child's
/// exit code as documented in [`run_open`] (signal death maps to
/// `1`); a locate/launch failure is `dabi: ...` on stderr, exit 1.
fn dispatch_open(target: &Path, editor_bin: Option<&Path>) -> ExitCode {
    match run_open(target, editor_bin) {
        Ok(summary) => {
            println!("{}", render_open_human(&summary));
            match u8::try_from(summary.exit_code) {
                Ok(byte) if summary.exit_code >= 0 => ExitCode::from(byte),
                _ => ExitCode::from(1),
            }
        }
        Err(error) => {
            eprintln!("dabi: {error}");
            ExitCode::from(1)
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
