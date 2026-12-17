//! Example Wasm plugin runner.
//!
//! ```sh
//! cargo run -p dabi_plugin --features wasm --example plugin_run -- \
//!     manifest.json plugin.wasm 10
//! ```
//!
//! Prints the aggregated tick report; commands are journal candidates and are
//! not applied by this crate.

use std::process::ExitCode;

use dabi_plugin::{PluginHost, PluginManifest};

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: plugin_run <manifest.json> <plugin.wasm> <ticks>".to_owned());
    }
    let manifest_json =
        std::fs::read_to_string(&args[0]).map_err(|err| format!("manifest read: {err}"))?;
    let manifest = PluginManifest::parse(&manifest_json).map_err(|err| err.to_string())?;
    let wasm_bytes = std::fs::read(&args[1]).map_err(|err| format!("wasm read: {err}"))?;
    let ticks: u32 = args[2]
        .parse()
        .map_err(|err| format!("ticks parse: {err}"))?;
    let host = PluginHost::new().map_err(|err| err.to_string())?;
    let mut plugin = host
        .instantiate(&manifest, &wasm_bytes)
        .map_err(|err| err.to_string())?;
    let report = plugin.run_ticks(ticks).map_err(|err| err.to_string())?;
    println!(
        "plugin {} {}: ticks={} commands={} logs={} denied={} fuel_remaining={:?}",
        manifest.name,
        manifest.version,
        report.ticks_run,
        report.commands.len(),
        report.logs.len(),
        report.denied_calls,
        report.fuel_remaining
    );
    for command in &report.commands {
        println!("command: {command}");
    }
    for log in &report.logs {
        println!("log[{}]: {}", log.level, log.text);
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("plugin_run: {message}");
            ExitCode::from(2)
        }
    }
}
