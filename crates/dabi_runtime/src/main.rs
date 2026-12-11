//! Dabi runtime player binary (Tier-6 application).
//!
//! Modes:
//! - `<scene-path> [--clip <idx>]`: windowed player on
//!   `dabi_platform::run_windowed_full` — playback advances first
//!   each frame (the pose drawn THIS frame, no lag), canonical-body
//!   physics (when the scene authors any) steps by the same frame
//!   dt before draws and overrides body mesh nodes' worlds,
//!   WASD/arrows
//!   orbit, `Space` pauses/resumes, `R` resets the view, drawing
//!   that frame's posed (and, for skinned meshes, GPU-skinned)
//!   mesh nodes directly into the surface via
//!   `dabi_render::draw_meshes` (one clear, then every draw).
//!   When the scene carries audio, its first
//!   clip loops audibly through the default output device
//!   (started at player setup; a missing/unusable/mismatched
//!   device falls back to silence with a stderr warning — audio
//!   never blocks or crashes the player, and `Space` does not
//!   pause the sound in v1), spatialized per frame against the
//!   orbit camera and the primary mesh node (camera-relative
//!   pan/gain — see `dabi_runtime::update_spatial`).
//! - `<scene-path> --headless-smoke`: one static offscreen render
//!   plus (when applicable) one posed-skinned render on a headless
//!   GPU device, plus a 0.5 s *offline* (no device, silent) render
//!   of the first audio clip reported as `audio_frames`/
//!   `audio_nonzero` (see `dabi_runtime::run_headless_smoke`);
//!   prints the summary line and exits 0 on success, 1 on
//!   failure. No window is created and no audio device is opened.
//!   `--clip` is accepted but ignored here (the smoke always poses
//!   clip 0).
//! - `--help`: usage, exit 0. A scene path is required (the
//!   runtime player needs a scene); missing/unknown arguments
//!   exit 2, a scene load failure exits 1 before any window opens.
//!
//! Runtime status of the windowed path: IMPLEMENTED-UNVERIFIED.
//! It compiles and is clippy-clean, and shares the headless-
//! verified render/pose/input pieces, but no GUI window was
//! launched during development/testing (per task rule); a
//! user-desktop run is the pending proof step.
//!
//! V1 limitations (documented, not stubbed): no UI panels;
//! physics is canonical ball/cuboid node bodies only (no joints
//! or character controller in the runtime loop, no editor PIE
//! mesh-derived proxies) and an invalid body definition is a
//! fatal startup error (printed, exit 1 — invalid scene data
//! never silently plays without physics) — animation playback
//! plus keyboard orbit plus the
//! looped first audio clip (windowed only; first clip only, no
//! volume/mute UI, no resampling — a device whose rate/channels
//! differ from the clip plays silent), through the fixed
//! 45-degree bounds-fit camera. `draw_mesh` /
//! `draw_mesh_skinned` recreate their pipeline and buffers on
//! every call (a known `dabi_render` Phase-1 cost), so an
//! `OffscreenRenderer` is deliberately not cached here: that type
//! builds pipelines for the offscreen format only, while the
//! windowed draw needs the surface format (which the free draw
//! functions take per call). Repaint is busy while playing,
//! physics-active, or audio-present and event-driven otherwise
//! (translated input events request a redraw, so a held key
//! advances on OS key repeats).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use dabi_runtime::{
    LoadedRuntimeScene, load_scene_any, run_headless_smoke, run_windowed_loaded_scene,
};

const USAGE: &str = "usage: dabi_runtime <scene-path> [--headless-smoke] [--clip <idx>]";

/// Parsed command-line mode. Pure parsing (`parse_args`) is
/// unit-tested; actually opening a window is not (see crate docs).
/// `clip_index` is the starting clip for the windowed player
/// (clamped to range at use sites; ignored by the headless smoke,
/// which always poses clip 0).
#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Help,
    Headless { path: PathBuf, clip_index: usize },
    Window { path: PathBuf, clip_index: usize },
}

fn parse_args(args: &[String]) -> Result<Mode, ()> {
    // `--help`/`-h` are only valid as the sole argument.
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        return Ok(Mode::Help);
    }
    let mut path: Option<PathBuf> = None;
    let mut headless = false;
    let mut clip_index = 0_usize;
    let mut clip_seen = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--headless-smoke" => {
                if headless {
                    return Err(());
                }
                headless = true;
            }
            "--clip" => {
                if clip_seen {
                    return Err(());
                }
                clip_seen = true;
                let value = iter.next().ok_or(())?;
                clip_index = value.parse::<usize>().map_err(|_| ())?;
            }
            "--help" | "-h" => return Err(()),
            _ if arg.starts_with('-') => return Err(()),
            _ => {
                if path.is_some() {
                    return Err(());
                }
                path = Some(PathBuf::from(arg));
            }
        }
    }
    let Some(path) = path else {
        return Err(());
    };
    Ok(if headless {
        Mode::Headless { path, clip_index }
    } else {
        Mode::Window { path, clip_index }
    })
}

/// Window title for `loaded`: the scene's name when it has one,
/// else the source file stem, else the generic player name.
fn window_title(loaded: &LoadedRuntimeScene) -> String {
    if !loaded.scene.name.is_empty() {
        return loaded.scene.name.clone();
    }
    if let Some(stem) = loaded.source_path.file_stem() {
        return stem.to_string_lossy().into_owned();
    }
    "Dabi Runtime".to_owned()
}

/// Windowed player: load the scene (failure exits before any
/// window opens — there is no UI to show the error in), then run
/// the shared library loop ([`run_windowed_loaded_scene`], which
/// hosts the draw/events closures on
/// `dabi_platform::run_windowed_full`; the Android entry hosts the
/// same closures via `run_android_loaded_scene`).
///
/// Runtime status: IMPLEMENTED-UNVERIFIED (not launched during
/// development/testing; see crate docs).
fn run_window(path: &Path, clip_index: usize) -> Result<(), String> {
    let loaded =
        load_scene_any(path).map_err(|error| format!("load {}: {error}", path.display()))?;
    let title = window_title(&loaded);
    println!(
        "window: opening '{title}' (Esc or close to exit; WASD/arrows orbit, Space play/pause, R resets)"
    );
    run_windowed_loaded_scene(loaded, &title, clip_index)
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
            println!("  <scene-path>        .glb or .dabiscene scene to play (required)");
            println!("  --headless-smoke    one headless render proof, then exit 0");
            println!("  --clip <idx>        starting animation clip in windowed mode (default 0)");
            ExitCode::SUCCESS
        }
        Ok(Mode::Headless { path, .. }) => match run_headless_smoke(&path) {
            Ok(summary) => {
                println!("{summary}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("dabi_runtime: {error}");
                ExitCode::FAILURE
            }
        },
        Ok(Mode::Window { path, clip_index }) => match run_window(&path, clip_index) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("dabi_runtime: {error}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, parse_args, window_title};
    use dabi_runtime::LoadedRuntimeScene;
    use std::path::PathBuf;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn loaded_with(scene_name: &str, source: &str) -> LoadedRuntimeScene {
        let scene = dabi_asset_types::CanonicalScene {
            name: scene_name.to_owned(),
            ..dabi_asset_types::CanonicalScene::default()
        };
        LoadedRuntimeScene {
            scene,
            mesh_index: 0,
            base_color: [1.0, 1.0, 1.0, 1.0],
            source_path: PathBuf::from(source),
        }
    }

    #[test]
    fn window_title_prefers_scene_name_then_file_stem() {
        assert_eq!(window_title(&loaded_with("My Scene", "x.glb")), "My Scene");
        assert_eq!(window_title(&loaded_with("", "/tmp/models/Fox.glb")), "Fox");
        assert_eq!(window_title(&loaded_with("", "/")), "Dabi Runtime");
    }

    #[test]
    fn parse_args_help_only_alone() {
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["--help", "scene.glb"])), Err(()));
        assert_eq!(parse_args(&args(&["scene.glb", "--help"])), Err(()));
    }

    #[test]
    fn parse_args_window_and_headless_with_path() {
        assert_eq!(
            parse_args(&args(&["scene.glb"])),
            Ok(Mode::Window {
                path: PathBuf::from("scene.glb"),
                clip_index: 0,
            })
        );
        assert_eq!(
            parse_args(&args(&["scene.glb", "--headless-smoke"])),
            Ok(Mode::Headless {
                path: PathBuf::from("scene.glb"),
                clip_index: 0,
            })
        );
        assert_eq!(
            parse_args(&args(&["--headless-smoke", "scene.dabiscene"])),
            Ok(Mode::Headless {
                path: PathBuf::from("scene.dabiscene"),
                clip_index: 0,
            })
        );
    }

    #[test]
    fn parse_args_clip_selects_starting_clip() {
        assert_eq!(
            parse_args(&args(&["scene.glb", "--clip", "2"])),
            Ok(Mode::Window {
                path: PathBuf::from("scene.glb"),
                clip_index: 2,
            })
        );
        assert_eq!(
            parse_args(&args(&["--clip", "1", "scene.glb", "--headless-smoke"])),
            Ok(Mode::Headless {
                path: PathBuf::from("scene.glb"),
                clip_index: 1,
            })
        );
    }

    #[test]
    fn parse_args_rejects_missing_unknown_and_duplicated() {
        // No scene path (the runtime needs one) and flag-only forms.
        assert_eq!(parse_args(&args(&[])), Err(()));
        assert_eq!(parse_args(&args(&["--headless-smoke"])), Err(()));
        assert_eq!(parse_args(&args(&["--clip", "1"])), Err(()));
        // Unknown flags and extra positionals.
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--bogus", "scene.glb"])), Err(()));
        assert_eq!(parse_args(&args(&["a.glb", "b.glb"])), Err(()));
        // Duplicated flags.
        assert_eq!(
            parse_args(&args(&[
                "scene.glb",
                "--headless-smoke",
                "--headless-smoke"
            ])),
            Err(())
        );
        assert_eq!(
            parse_args(&args(&["--clip", "1", "--clip", "2", "scene.glb"])),
            Err(())
        );
        // Missing/invalid --clip values.
        assert_eq!(parse_args(&args(&["scene.glb", "--clip"])), Err(()));
        assert_eq!(parse_args(&args(&["--clip"])), Err(()));
        assert_eq!(parse_args(&args(&["--clip", "x", "scene.glb"])), Err(()));
        assert_eq!(parse_args(&args(&["--clip", "-1", "scene.glb"])), Err(()));
        assert_eq!(
            parse_args(&args(&["--clip", "--headless-smoke", "scene.glb"])),
            Err(())
        );
    }
}
