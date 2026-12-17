//! `xtask` CLI entry point: developer automation for Dabi Engine.

#![forbid(unsafe_code)]

use std::process::{Command, ExitCode};

use xtask::{CheckReport, TIER_TABLE, check_graph, parse_metadata_json, tier_label};

const USAGE: &str = "\
xtask - developer automation for Dabi Engine

Usage:
  xtask check-architecture   Check the workspace dependency DAG against the tier table
  xtask --help               Print this help
  xtask --version            Print the xtask crate version

Commands:
  check-architecture
      Runs `cargo metadata --format-version 1 --no-deps --locked`, keeps
      workspace-internal normal dependencies, and checks every workspace
      member against TIER_TABLE (xtask/src/lib.rs):
        - every workspace member is registered (no unknown members),
        - every tier-table entry exists in the workspace,
        - each normal dependency points to a strictly earlier tier.
      Exit codes: 0 clean, 1 violations/failures, 2 usage error.

From the workspace root the alias `cargo xtask check-architecture` runs the
same command (see .cargo/config.toml). The quality gate runs it as the `arch`
stage.
";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(first) = args.next() else {
        eprintln!("[xtask] error: missing command");
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    match first.as_str() {
        "-h" | "--help" => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            println!("xtask {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "check-architecture" => match args.next() {
            None => run_check_architecture(),
            Some(flag) if flag == "-h" || flag == "--help" => {
                print!("{USAGE}");
                ExitCode::SUCCESS
            }
            Some(other) => {
                eprintln!("[xtask] error: unexpected argument for check-architecture: {other}");
                eprint!("{USAGE}");
                ExitCode::from(2)
            }
        },
        other => {
            eprintln!("[xtask] error: unknown command: {other}");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run_check_architecture() -> ExitCode {
    match load_packages() {
        Ok(packages) => {
            let report = check_graph(&packages, TIER_TABLE);
            print_report(&report);
            if report.is_ok() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(err) => {
            eprintln!("[xtask] error: {err}");
            ExitCode::from(1)
        }
    }
}

fn load_packages() -> Result<Vec<xtask::PkgDeps>, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(&cargo)
        .args(["metadata", "--format-version", "1", "--no-deps", "--locked"])
        .output()
        .map_err(|err| format!("failed to execute `{cargo} metadata`: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "`{cargo} metadata --format-version 1 --no-deps --locked` failed ({}): {}",
            output.status,
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|err| format!("cargo metadata stdout is not valid UTF-8: {err}"))?;
    parse_metadata_json(&stdout)
}

fn print_report(report: &CheckReport) {
    println!(
        "[xtask] check-architecture: {} workspace member(s), {} internal normal dependency edge(s)",
        report.member_count, report.edge_count
    );
    println!("[xtask] tier distribution:");
    for (&tier, &count) in &report.tier_counts {
        println!("[xtask]   tier {}: {}", tier_label(tier), count);
    }
    for name in &report.unregistered {
        println!(
            "[xtask] ERROR: unregistered workspace member: {name} (add it to xtask tier table + ARCHITECTURE.md)"
        );
    }
    for name in &report.missing_from_workspace {
        println!("[xtask] ERROR: registered crate not in workspace: {name}");
    }
    for violation in &report.violations {
        println!("[xtask] {}", violation.line());
    }
    if report.is_ok() {
        println!(
            "[xtask] PASS: {} workspace member(s) match the tier table and every dependency points to an earlier tier",
            report.member_count
        );
    } else {
        println!(
            "[xtask] FAIL: {} issue(s) ({} unregistered, {} stale table entry(ies), {} violation(s))",
            report.issue_count(),
            report.unregistered.len(),
            report.missing_from_workspace.len(),
            report.violations.len()
        );
    }
}
