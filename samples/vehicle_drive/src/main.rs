//! Vehicle-drive sample binary.
//!
//! Modes:
//! * (no args | `drive`) — deterministic headless drive course over
//!   rolling heightfield terrain ([`vehicle_drive::run_drive`]),
//!   scripted through `dabi_input` into the physics vehicle facade.
//!
//! Exit code 0 on success (course completed: braked stop inside the
//! target tolerance, upright, grounded, sane peak speed); 1 with the
//! reason on stderr on failure; 2 on a usage error.

use std::process::ExitCode;

const USAGE: &str = "usage:\n  vehicle_drive [drive]";

fn parse_args(args: &[String]) -> Result<bool, String> {
    match args.first().map(String::as_str) {
        None | Some("drive") => {
            if args.len() > 1 {
                return Err(format!(
                    "unexpected arguments after `drive`: {:?}",
                    &args[1..]
                ));
            }
            Ok(false)
        }
        Some("-h" | "--help" | "help") => Ok(true),
        Some(other) => Err(format!("unknown subcommand {other:?}")),
    }
}

fn run_drive_mode() -> Result<(), String> {
    let report = vehicle_drive::run_drive()?;
    println!(
        "final_position=({:.4}, {:.4}, {:.4})",
        report.final_position[0], report.final_position[1], report.final_position[2]
    );
    println!(
        "final_velocity=({:.6}, {:.6}, {:.6}) final_forward_speed={:.6}",
        report.final_velocity[0],
        report.final_velocity[1],
        report.final_velocity[2],
        report.final_forward_speed
    );
    println!(
        "max_speed={:.4} heading_change_rad={:.4} min_up_y={:.4} stayed_upright={} \
         min_clearance={:.4} went_airborne={} airborne_ticks={}",
        report.max_speed,
        report.heading_change_rad,
        report.min_up_y,
        report.stayed_upright,
        report.min_clearance,
        report.went_airborne,
        report.airborne_ticks
    );
    println!(
        "DRIVE_OK ticks={} distance_to_target={:.4} target=({:.4}, {:.4}, {:.4})",
        report.ticks_run,
        report.distance_to_target,
        vehicle_drive::TARGET_POSITION[0],
        vehicle_drive::TARGET_POSITION[1],
        vehicle_drive::TARGET_POSITION[2]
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
        Ok(false) => match run_drive_mode() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("vehicle_drive failed: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("vehicle_drive: {error}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
