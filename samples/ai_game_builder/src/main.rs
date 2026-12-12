//! AI-game-builder sample binary.
//!
//! Runs the deterministic headless builder
//! ([`ai_game_builder::run_builder`]) with the default config
//! (mutations approved, happy stub script) and scaffolds the
//! resulting project.
//!
//! Exit code 0 iff the run completed, mutations were applied, and
//! the written scaffold reloaded validly (`AI_BUILDER_OK`); 1 with
//! the reason on stderr on failure (`AI_BUILDER_FAIL`); 2 on a
//! usage error.

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage:\n  ai_game_builder <out-dir>\n  ai_game_builder --out <out-dir>";

fn parse_args(args: &[String]) -> Result<Option<PathBuf>, String> {
    match args.first().map(String::as_str) {
        None => Err(format!("missing output directory\n{USAGE}")),
        Some("-h" | "--help" | "help") => Ok(None),
        Some("--out") => match args.get(1) {
            Some(dir) if args.len() == 2 => Ok(Some(PathBuf::from(dir))),
            _ => Err(format!(
                "expected exactly one directory after --out, got {:?}\n{USAGE}",
                &args[1..]
            )),
        },
        Some(dir) => {
            if args.len() > 1 {
                return Err(format!(
                    "unexpected extra arguments: {:?}\n{USAGE}",
                    &args[1..]
                ));
            }
            Ok(Some(PathBuf::from(dir)))
        }
    }
}

fn run_build_mode(out_dir: PathBuf) -> Result<(), String> {
    let config = ai_game_builder::BuilderConfig::new(out_dir);
    let report = ai_game_builder::run_builder(&config)?;
    println!("request={}", report.request);
    println!(
        "outcome={} tool_calls_executed={} applied_mutations={} journal_revision={} events={} provider_requests={}",
        report.outcome,
        report.executed_calls.len(),
        report.applied_mutations,
        report.journal_revision,
        report.event_count,
        report.provider_requests
    );
    println!(
        "final_scene name={} nodes={} meshes={} materials={}",
        report.final_scene.name,
        report.final_scene.node_count(),
        report.final_scene.mesh_count(),
        report.final_scene.material_count()
    );
    println!(
        "out_dir={} manifest={} scene={}",
        report.out_dir.display(),
        report.manifest_path.display(),
        report.scene_path.display()
    );
    if report.applied_mutations == 0 {
        return Err("run completed but no mutations were applied".to_owned());
    }
    println!("AI_BUILDER_OK");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(out_dir)) => match run_build_mode(out_dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("ai_game_builder failed: {error}");
                eprintln!("AI_BUILDER_FAIL");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("ai_game_builder: {error}");
            ExitCode::from(2)
        }
    }
}
