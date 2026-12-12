//! Mobile-casual sample binary.
//!
//! Modes:
//! * (no args | `demo`) — deterministic headless bot demo
//!   ([`mobile_casual::run_bot_demo`]): the built-in homing bot
//!   driver feeds `dabi_input` events per tick toward the nearest
//!   target and holds tap to capture, over a 20 s default run.
//!
//! Exit code 0 iff the demo's internal expectations hold after the
//! run (at least 3 targets hit, score > 0, finite final position,
//! the full 1200 ticks executed); 1 with the reason on stderr
//! otherwise; 2 on a usage error.

use std::process::ExitCode;

use mobile_casual::{BOT_TICKS, SimReport};

const USAGE: &str = "usage:\n  mobile_casual [demo]";

/// Internal demo expectations, checked before anything is printed
/// as success (mirroring `vehicle_drive`'s hard course checks).
fn validate_demo(report: &SimReport) -> Result<(), String> {
    if !report.final_position.iter().all(|c| c.is_finite()) {
        return Err(format!(
            "final position non-finite: {:?}",
            report.final_position
        ));
    }
    if report.ticks_run != BOT_TICKS {
        return Err(format!(
            "demo ran {} ticks, expected the full {BOT_TICKS}",
            report.ticks_run
        ));
    }
    if report.targets_hit < 3 {
        return Err(format!(
            "bot demo hit only {} targets (expected >= 3): {report:?}",
            report.targets_hit
        ));
    }
    if report.final_score == 0 {
        return Err(format!(
            "bot demo scored 0 with {} hits: {report:?}",
            report.targets_hit
        ));
    }
    Ok(())
}

fn parse_args(args: &[String]) -> Result<bool, String> {
    match args.first().map(String::as_str) {
        None | Some("demo") => {
            if args.len() > 1 {
                return Err(format!(
                    "unexpected arguments after `demo`: {:?}",
                    &args[1..]
                ));
            }
            Ok(false)
        }
        Some("-h" | "--help" | "help") => Ok(true),
        Some(other) => Err(format!("unknown subcommand {other:?}")),
    }
}

fn run_demo_mode() -> Result<(), String> {
    let report = mobile_casual::run_bot_demo()?;
    validate_demo(&report)?;
    println!(
        "final_position=({:.4}, {:.4})",
        report.final_position[0], report.final_position[1]
    );
    println!(
        "final_score={} targets_hit={} targets_expired={} max_combo={}",
        report.final_score, report.targets_hit, report.targets_expired, report.max_combo
    );
    println!(
        "ticks={} duration_secs={:.4}",
        report.ticks_run, report.duration_secs
    );
    println!(
        "SIM_OK score={} hits={} expired={} max_combo={} ticks={}",
        report.final_score,
        report.targets_hit,
        report.targets_expired,
        report.max_combo,
        report.ticks_run
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(true) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(false) => match run_demo_mode() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("mobile_casual failed: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("mobile_casual: {error}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
