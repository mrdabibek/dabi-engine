//! `dabi` CLI entry point (Tier 6).
//!
//! Currently implements the `doctor` command (spec section 11):
//! environment prerequisite checks with remediation, human-readable
//! or `--json` output. All parsing and probing logic lives in the
//! `dabi_cli` library; this file only wires argv/stdout/exit codes.
//!
//! Exit codes: `0` success (doctor: all checks ok, or only warns
//! without `--strict`); `1` doctor failure (any `fail`, or any
//! `warn` with `--strict`); `2` usage error (usage on stderr).

use std::process::ExitCode;

use dabi_cli::{CliCommand, USAGE, collect_args, parse_args, run_doctor};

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
        Err(error) => {
            eprintln!("dabi: {error}");
            eprintln!();
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
