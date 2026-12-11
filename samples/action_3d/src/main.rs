//! Action 3D sample binary: headless gameplay composition proof.
//!
//! Usage (from the workspace root):
//! `cargo run -p action_3d -- [--headless | --help]`
//!
//! This sample is HEADLESS ONLY: no window, renderer, or camera is
//! created (a windowed third-person slice is future work — see the
//! `action_3d` library docs). With no arguments (or `--headless`)
//! the binary runs [`action_3d::run_simulation`] once — 180 fixed
//! physics steps driven by synthetic WASD input on a ball-proxy
//! player, plus start/end Luau chunks on the script host's separate
//! world — prints the recorded trajectory every 30 steps and a
//! final `SIM_OK` summary, and exits 0. A failed sim check exits 1;
//! unknown arguments print usage and exit 2.

use std::process::ExitCode;

const USAGE: &str = "usage: action_3d [--headless | --help]";

/// Parsed command-line mode. Pure parsing (`parse_args`) is
/// unit-tested below.
#[derive(Debug, PartialEq)]
enum Mode {
    /// Run the headless simulation (the only mode in this slice).
    Headless,
    Help,
}

fn parse_args(args: &[String]) -> Result<Mode, ()> {
    match args {
        [] => Ok(Mode::Headless),
        [only] if only == "--headless" => Ok(Mode::Headless),
        [only] if only == "--help" || only == "-h" => Ok(Mode::Help),
        _ => Err(()),
    }
}

/// Run the simulation and print its trajectory plus script logs.
/// Returns `Err` with the sim's message on any failed check.
fn run() -> Result<(), String> {
    let result = action_3d::run_simulation()?;
    for (index, position) in result.trajectory.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let step = index as u32 * 30;
        println!(
            "step {step} pos=({:.4},{:.4},{:.4})",
            position[0], position[1], position[2]
        );
    }
    for line in &result.script_logs {
        println!("script: {line}");
    }
    println!(
        "SIM_OK grounded={} final=({:.4},{:.4},{:.4}) steps={}",
        result.grounded,
        result.final_position[0],
        result.final_position[1],
        result.final_position[2],
        result.steps
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Err(()) => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Ok(Mode::Help) => {
            println!("{USAGE}");
            println!("  (no args) / --headless  run the deterministic headless sim");
            ExitCode::SUCCESS
        }
        Ok(Mode::Headless) => match run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("action_3d: {e}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, parse_args};

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_args_defaults_to_headless() {
        assert_eq!(parse_args(&[]), Ok(Mode::Headless));
        assert_eq!(parse_args(&args(&["--headless"])), Ok(Mode::Headless));
    }

    #[test]
    fn parse_args_help_and_rejects_unknown() {
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["--window"])), Err(()));
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless", "--help"])), Err(()));
    }
}
