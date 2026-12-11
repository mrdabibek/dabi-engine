//! Manual GPU/window probe for `dabi_platform`.
//!
//! - No arguments: open the clear-only window.
//! - `--headless`: enumerate adapters and request a headless device.
//! - `--help` / `-h`: print usage.
//! - Anything else: print usage to stderr and exit with code 2.

#![forbid(unsafe_code)]

use std::process::ExitCode;

const USAGE: &str = "usage: gpu_probe [--headless | --help]";

fn run_headless() -> ExitCode {
    let reports = match dabi_platform::enumerate_adapters() {
        Ok(reports) => reports,
        Err(error) => {
            eprintln!("gpu_probe: adapter enumeration failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    println!("gpu_probe: {} adapter(s) found", reports.len());
    for report in &reports {
        println!("{}", report.summary());
    }

    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => {
            println!("gpu_probe: device ready: {}", device.report().summary());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu_probe: headless device request failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => match dabi_platform::run_clear_window("Dabi Platform Probe") {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("gpu_probe: window failed: {error}");
                ExitCode::FAILURE
            }
        },
        [arg] if arg == "--headless" => run_headless(),
        [arg] if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
