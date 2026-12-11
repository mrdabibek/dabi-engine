//! Dabi runtime player binary (Tier-6 application).
//!
//! Modes:
//! - `<scene-path> [--clip <idx>]`: windowed player on
//!   `dabi_platform::run_windowed_full` — playback advances first
//!   each frame (the pose drawn THIS frame, no lag), WASD/arrows
//!   orbit, `Space` pauses/resumes, `R` resets the view, drawing
//!   that frame's posed (and, for skinned meshes, GPU-skinned)
//!   mesh directly into the surface via `dabi_render::draw_mesh` /
//!   `draw_mesh_skinned`.
//! - `<scene-path> --headless-smoke`: one static offscreen render
//!   plus (when applicable) one posed-skinned render on a headless
//!   GPU device (see `dabi_runtime::run_headless_smoke`); prints
//!   the summary line and exits 0 on success, 1 on failure. No
//!   window is created. `--clip` is accepted but ignored here
//!   (the smoke always poses clip 0).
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
//! V1 limitations (documented, not stubbed): no UI panels, audio,
//! or physics — animation playback plus keyboard orbit only,
//! through the fixed 45-degree bounds-fit camera. `draw_mesh` /
//! `draw_mesh_skinned` recreate their pipeline and buffers on
//! every call (a known `dabi_render` Phase-1 cost), so an
//! `OffscreenRenderer` is deliberately not cached here: that type
//! builds pipelines for the offscreen format only, while the
//! windowed draw needs the surface format (which the free draw
//! functions take per call). Repaint is busy while playing and
//! event-driven while paused (translated input events request a
//! redraw, so a held key advances on OS key repeats).

use std::cell::Cell;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use dabi_input::InputState;
use dabi_platform::{DrawContext, PlatformError};
use dabi_runtime::{
    LoadedRuntimeScene, OrbitState, PlaybackState, apply_runtime_input, default_runtime_map,
    load_scene_any, run_headless_smoke, runtime_mvp,
};
use winit::window::Window;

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

/// Width/height aspect for the runtime MVP, guarding zero
/// dimensions (the platform never draws zero-sized frames, but
/// the fit must never divide by zero).
// Pixel counts are far below 2^24, so the `f32` casts are exact here.
#[allow(clippy::cast_precision_loss)]
fn aspect_ratio(width: u32, height: u32) -> f32 {
    width.max(1) as f32 / height.max(1) as f32
}

/// Maximum playback step per presented frame, in seconds. A long
/// stall (window drag, debugger pause) must not fast-forward the
/// clip across the whole loop in one frame; the excess time is
/// dropped (documented v1 clamp).
const MAX_FRAME_DT: f32 = 0.1;

/// Mutable windowed-player state shared by the draw and events
/// closures (`Rc<RefCell<…>>`, single-threaded winit loop): the
/// events closure feeds `input`, the draw closure consumes it.
struct RuntimeInner {
    loaded: LoadedRuntimeScene,
    playback: PlaybackState,
    orbit: OrbitState,
    input: InputState,
    /// Timestamp of the previous presented frame, for the
    /// playback `dt` (clamped to [`MAX_FRAME_DT`] per frame).
    last_instant: Instant,
}

/// Windowed player: load the scene (failure exits before any
/// window opens — there is no UI to show the error in), then
/// draw its first mesh every frame through
/// `dabi_platform::run_windowed_full`.
///
/// Per presented frame, in order: compute `dt` from the previous
/// frame (clamped to [`MAX_FRAME_DT`]), advance playback FIRST
/// (so this frame shows the new pose — no one-frame lag),
/// consume one frame of keyboard input, compute the posed/
/// skinned MVP via [`runtime_mvp`] at the surface aspect, draw
/// (skinned when [`runtime_mvp`] produced skin matrices), submit,
/// busy-repaint while playing, and finally close the input
/// frame with `begin_frame` — at the END of the draw, so edges
/// fed between draws are consumed by this draw exactly once
/// (the gallery/editor lifecycle lesson).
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
    // Clamped to the clip range at every use site; an out-of-range
    // --clip value therefore selects the last clip, not an error.
    let playback = PlaybackState {
        clip_index,
        ..PlaybackState::default()
    };
    let shared = Rc::new(RefCell::new(RuntimeInner {
        loaded,
        playback,
        orbit: OrbitState::default(),
        input: InputState::new(default_runtime_map()),
        last_instant: Instant::now(),
    }));
    let exit_flag = Rc::new(Cell::new(false));
    let draw_shared = Rc::clone(&shared);
    let events_shared = Rc::clone(&shared);
    let exit_flag_ref: &Cell<bool> = &exit_flag;

    dabi_platform::run_windowed_full(
        &title,
        move |ctx: &DrawContext| -> Result<(), PlatformError> {
            let mut inner = draw_shared.borrow_mut();
            // Disjoint field split so playback/orbit/input can be
            // borrowed independently below (same pattern as the
            // gallery/editor windowed hosts).
            let RuntimeInner {
                loaded,
                playback,
                orbit,
                input,
                last_instant,
            } = &mut *inner;
            // Playback first: advance by this frame's dt (clamped)
            // so the pose computed below is the current one.
            let dt = last_instant.elapsed().as_secs_f32().min(MAX_FRAME_DT);
            *last_instant = Instant::now();
            playback.advance(&loaded.scene, dt);
            // Consume this frame's keyboard input (edges fed by
            // the events closure since the last draw).
            apply_runtime_input(playback, orbit, input);
            let aspect = aspect_ratio(ctx.width, ctx.height);
            let (mvp, skin) = runtime_mvp(&loaded.scene, loaded, playback, orbit, aspect);
            let Some(mesh) = loaded.mesh() else {
                input.begin_frame();
                return Err(PlatformError::SurfaceCreateFailed(
                    "runtime scene mesh missing".to_owned(),
                ));
            };
            let base_color = loaded.base_color;
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dabi_runtime encoder"),
                });
            let draw_result = match &skin {
                Some(joint_matrices) => dabi_render::draw_mesh_skinned(
                    ctx.device,
                    ctx.queue,
                    &mut encoder,
                    ctx.view,
                    ctx.format,
                    mesh,
                    mvp,
                    base_color,
                    joint_matrices,
                ),
                None => dabi_render::draw_mesh(
                    ctx.device,
                    ctx.queue,
                    &mut encoder,
                    ctx.view,
                    ctx.format,
                    mesh,
                    mvp,
                    base_color,
                ),
            };
            draw_result.map_err(|error| {
                PlatformError::SurfaceCreateFailed(format!("runtime draw: {error}"))
            })?;
            ctx.queue.submit(std::iter::once(encoder.finish()));
            // Busy repaint while playing (time advances every
            // frame); while paused, translated events request
            // redraws instead (see the events closure).
            let playing = playback.playing;
            // Close the input frame at the END of the draw: the
            // edges consumed above fire exactly once per press.
            input.begin_frame();
            if playing {
                ctx.window.request_redraw();
            }
            Ok(())
        },
        move |event: &winit::event::WindowEvent, window: &Window| {
            if let Some(input_event) = dabi_input::translate::translate_window_event(event) {
                events_shared.borrow_mut().input.feed(input_event);
                // Ask for a redraw so the consumed input step
                // presents promptly (OS repeats keep a held key
                // advancing while paused).
                window.request_redraw();
            }
        },
        exit_flag_ref,
    )
    .map_err(|error| format!("window: {error}"))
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
    use super::{Mode, aspect_ratio, parse_args, window_title};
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
    fn aspect_ratio_guards_zero() {
        assert!((aspect_ratio(800, 600) - 4.0 / 3.0).abs() < 1e-6);
        assert!((aspect_ratio(0, 600) - 1.0 / 600.0).abs() < 1e-9);
        assert!((aspect_ratio(800, 0) - 800.0).abs() < 1e-3);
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
