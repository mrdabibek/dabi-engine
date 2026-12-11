//! Action 3D sample binary: deterministic sim, headless by default
//! and third-person windowed with `--window`.
//!
//! Usage (from the workspace root):
//! `cargo run -p action_3d -- [--headless | --window | --help]`
//!
//! With no arguments (or `--headless`) the binary runs
//! [`action_3d::run_simulation`] once — 180 fixed steps of the
//! kinematic capsule character controller driven by synthetic WASD
//! input, plus start/end Luau chunks on the script host's separate
//! world — prints the recorded trajectory every 30 steps and a
//! final `SIM_OK` summary, and exits 0. A failed sim check exits 1;
//! unknown arguments print usage and exit 2.
//!
//! `--window` opens a third-person view of the *same* [`action_3d::SimCore`]
//! (identical physics to the headless path by construction):
//! `dabi_platform::run_windowed_full` drives the loop; WASD moves,
//! `Space` jumps (live `dabi_input` state fed from the winit
//! translator), left-mouse drag orbits the camera around the
//! player, Esc/close exits. The runtime path is
//! IMPLEMENTED-UNVERIFIED: it compiles and shares the verified sim
//! core, but was deliberately not launched on a desktop during
//! development/testing.

use std::cell::{Cell, RefCell};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use action_3d::{SimCore, game_input_map};
use dabi_asset_types::MeshData;
use dabi_input::{InputEvent, InputState, MouseButton};
use dabi_math::{Mat4, Quat, Vec3};

const USAGE: &str = "usage: action_3d [--headless | --window | --help]";

/// Default orbit yaw (radians): `0` puts the camera behind the
/// player at `+Z`, looking along the `-Z` forward direction.
const DEFAULT_YAW: f32 = 0.0;
/// Default orbit pitch (radians above horizontal).
const DEFAULT_PITCH: f32 = 0.35;
/// Pitch clamp bound for mouse-drag orbit (radians).
const PITCH_LIMIT: f32 = 1.2;
/// Camera distance behind the player, in meters.
const CAMERA_DISTANCE: f32 = 8.0;
/// Mouse-drag orbit sensitivity, radians per pixel.
const DRAG_SENSITIVITY: f32 = 0.005;
/// Maximum fixed substeps per presented frame (spiral-of-death
/// guard: leftover accumulator is dropped past this).
const MAX_SUBSTEPS: u32 = 5;

/// Parsed command-line mode. Pure parsing (`parse_args`) is
/// unit-tested below.
#[derive(Debug, PartialEq)]
enum Mode {
    /// Run the headless simulation (the default).
    Headless,
    /// Open the third-person windowed view.
    Windowed,
    Help,
}

fn parse_args(args: &[String]) -> Result<Mode, ()> {
    match args {
        [] => Ok(Mode::Headless),
        [only] if only == "--headless" => Ok(Mode::Headless),
        [only] if only == "--window" => Ok(Mode::Windowed),
        [only] if only == "--help" || only == "-h" => Ok(Mode::Help),
        _ => Err(()),
    }
}

/// Run the headless simulation and print its trajectory plus
/// script logs. Returns `Err` with the sim's message on any failed
/// check.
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

/// Unit cube mesh (`±0.5` per axis, 24 vertices / 6 faces with
/// per-face normals, 36 indices), scaled per draw by the model
/// matrix. Shared by the ground, crates, and the player box proxy
/// in the windowed view. Pure — unit-tested below.
fn box_mesh(name: &str) -> MeshData {
    // (face normal, four corners CCW seen from outside) —
    // winding verified per face by the normal cross product.
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = u32::try_from(positions.len()).unwrap_or(0);
        positions.extend_from_slice(&corners);
        normals.extend(std::iter::repeat_n(normal, 4));
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    MeshData {
        name: name.to_owned(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        ..MeshData::default()
    }
}

/// Camera offset from its target for orbit angles `yaw`/`pitch`
/// at `distance`: `yaw = 0`, `pitch = 0` puts the camera at `+Z`
/// from the target (behind a `-Z`-forward player). Pure —
/// unit-tested below.
fn orbit_offset(yaw: f32, pitch: f32, distance: f32) -> Vec3 {
    let horizontal = distance * pitch.cos();
    Vec3::new(
        horizontal * yaw.sin(),
        distance * pitch.sin(),
        horizontal * yaw.cos(),
    )
}

/// Width/height aspect, guarding zero dimensions.
/// Pixel counts are far below 2^24, so the `f32` casts are exact.
#[allow(clippy::cast_precision_loss)]
fn aspect_ratio(width: u32, height: u32) -> f32 {
    width.max(1) as f32 / height.max(1) as f32
}

/// View-projection matrix for the orbit camera looking at
/// `target` from `target + orbit_offset(yaw, pitch, distance)`:
/// 45° vertical FOV perspective (`0.1..50`) times a right-handed
/// look-at view (`-Z` forward). Pure — unit-tested via
/// [`orbit_offset`] and projection of the target.
fn view_proj(target: Vec3, yaw: f32, pitch: f32, distance: f32, aspect: f32) -> Mat4 {
    let eye = target + orbit_offset(yaw, pitch, distance);
    // glam 0.34 has no `Mat4::look_at_rh` inherent method (it lives
    // at `glam::camera::rh::view::look_at_mat4`, which `dabi_math`
    // does not re-export): build the camera's local-to-world
    // matrix via `Transform3::looking_at` (`-Z` forward) and
    // invert it for the world-to-view matrix.
    let view = dabi_math::Transform3::looking_at(eye, target, Vec3::Y)
        .to_matrix()
        .inverse();
    let proj = dabi_math::perspective_rh(45f32.to_radians(), aspect, 0.1, 50.0);
    proj * view
}

/// Mutable `--window` state shared by the draw and events closures
/// (`Rc<RefCell<…>>`, single-threaded winit loop): the events
/// closure feeds `input` and tracks mouse-drag orbit; the draw
/// closure fixed-steps the core and records the scene.
struct WindowState {
    core: SimCore,
    input: InputState,
    yaw: f32,
    pitch: f32,
    mouse_down: bool,
    last_cursor: Option<[f64; 2]>,
    accumulator: f32,
    last_frame: Instant,
}

/// Scene values copied out of [`WindowState`] for one frame's
/// draws (so the shared borrow ends before encoding).
struct WindowScene {
    player_position: [f32; 3],
    crate_positions: [[f32; 3]; 3],
    yaw: f32,
    pitch: f32,
}

/// Advance the shared core by the elapsed wall time (clamped to
/// 0.1 s, at most [`MAX_SUBSTEPS`] fixed substeps, leftover
/// dropped), close the input frame, and copy the scene out.
fn advance_window(state: &mut WindowState) -> Result<WindowScene, dabi_platform::PlatformError> {
    let WindowState {
        core,
        input,
        yaw,
        pitch,
        accumulator,
        last_frame,
        ..
    } = state;
    let elapsed = last_frame.elapsed().as_secs_f32().min(0.1);
    *last_frame = Instant::now();
    *accumulator += elapsed;
    let mut substeps = 0_u32;
    let mut step_error: Option<String> = None;
    while *accumulator >= dabi_physics::FIXED_DT && substeps < MAX_SUBSTEPS {
        if let Err(error) = core.step(input) {
            step_error = Some(error);
            break;
        }
        *accumulator -= dabi_physics::FIXED_DT;
        substeps += 1;
    }
    if substeps >= MAX_SUBSTEPS {
        // Drop leftover time rather than spiralling.
        *accumulator = 0.0;
    }
    input.begin_frame();
    if let Some(error) = step_error {
        return Err(dabi_platform::PlatformError::SurfaceCreateFailed(format!(
            "sim step: {error}"
        )));
    }
    let player_position = core.player_position().map_err(|error| {
        dabi_platform::PlatformError::SurfaceCreateFailed(format!("player position: {error}"))
    })?;
    Ok(WindowScene {
        player_position,
        crate_positions: *core.crate_positions(),
        yaw: *yaw,
        pitch: *pitch,
    })
}

/// Feed one winit window event into the shared state: mouse-drag
/// orbit from `CursorMoved` (not translated by `dabi_input`) plus
/// the translated keyboard/mouse-button edge via
/// `dabi_input::translate`.
fn handle_window_event(state: &mut WindowState, event: &winit::event::WindowEvent) {
    if let winit::event::WindowEvent::CursorMoved { position, .. } = event
        && state.mouse_down
    {
        #[allow(clippy::cast_possible_truncation)]
        let (x, y) = (position.x as f32, position.y as f32);
        if let Some([prev_x, prev_y]) = state.last_cursor {
            #[allow(clippy::cast_possible_truncation)]
            let (dx, dy) = (x - prev_x as f32, y - prev_y as f32);
            state.yaw += dx * DRAG_SENSITIVITY;
            state.pitch = (state.pitch - dy * DRAG_SENSITIVITY).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        }
        state.last_cursor = Some([position.x, position.y]);
    }
    if let Some(input_event) = dabi_input::translate::translate_window_event(event) {
        match input_event {
            InputEvent::MousePressed(MouseButton::Left) => {
                state.mouse_down = true;
                // Re-baseline on press so the first move does not
                // jump the camera.
                state.last_cursor = None;
            }
            InputEvent::MouseReleased(MouseButton::Left) => {
                state.mouse_down = false;
                state.last_cursor = None;
            }
            _ => {}
        }
        state.input.feed(input_event);
    }
}

/// Build one frame's draw list (painter's order — no depth
/// buffer in the lambert pipeline): ground, crates, player box
/// proxy last so it wins overlaps.
fn scene_draws<'a>(
    scene: &WindowScene,
    cube: &'a MeshData,
    aspect: f32,
) -> [dabi_render::MeshDraw<'a>; 5] {
    let target = Vec3::from(scene.player_position) + Vec3::new(0.0, 0.5, 0.0);
    let view_projection = view_proj(target, scene.yaw, scene.pitch, CAMERA_DISTANCE, aspect);
    let model = |position: [f32; 3], scale: Vec3| {
        view_projection
            * Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, Vec3::from(position))
    };
    [
        dabi_render::MeshDraw {
            mesh: cube,
            // Ground body: centre y=-2, half-extents (20, 1, 20)
            // => full scale (40, 2, 40).
            mvp: model([0.0, -2.0, 0.0], Vec3::new(40.0, 2.0, 40.0)),
            base_color: [0.35, 0.45, 0.35, 1.0],
            skin: None,
        },
        dabi_render::MeshDraw {
            mesh: cube,
            mvp: model(scene.crate_positions[0], Vec3::ONE),
            base_color: [0.6, 0.4, 0.2, 1.0],
            skin: None,
        },
        dabi_render::MeshDraw {
            mesh: cube,
            mvp: model(scene.crate_positions[1], Vec3::ONE),
            base_color: [0.6, 0.4, 0.2, 1.0],
            skin: None,
        },
        dabi_render::MeshDraw {
            mesh: cube,
            mvp: model(scene.crate_positions[2], Vec3::ONE),
            base_color: [0.6, 0.4, 0.2, 1.0],
            skin: None,
        },
        dabi_render::MeshDraw {
            mesh: cube,
            // Player box proxy (0.6 x 1.6 x 0.6) at the capsule
            // centre, identity rotation: capsule orientation is
            // not visualized in v1.
            mvp: model(scene.player_position, Vec3::new(0.6, 1.6, 0.6)),
            base_color: [0.95, 0.8, 0.15, 1.0],
            skin: None,
        },
    ]
}

/// Windowed third-person path: the same [`SimCore`] as the
/// headless sim, driven by live input on a fixed-step accumulator
/// (elapsed clamped to 0.1 s, at most [`MAX_SUBSTEPS`] substeps
/// per frame, leftover dropped). Each frame steps the core with
/// `FIXED_DT` substeps, closes the input frame at draw end (the
/// gallery/editor cadence: clearing at draw start would erase
/// just-pressed edges fed since the last draw), then records
/// ground/crates/player-box draws through
/// `dabi_render::draw_meshes` and requests a redraw (busy repaint
/// v1: the character/physics advance every frame, so there is no
/// idle state to wait for).
///
/// Camera: mouse-drag orbit (left button; `yaw += dx * 0.005`,
/// `pitch -= dy * 0.005` clamped to `±`[`PITCH_LIMIT`]) around the
/// player at [`CAMERA_DISTANCE`]. Draw order is painter's (no
/// depth buffer in the lambert pipeline): ground, crates, player
/// last.
///
/// Runtime status: IMPLEMENTED-UNVERIFIED (not launched during
/// development/testing; see crate docs).
fn run_window() -> Result<(), String> {
    println!(
        "window: opening third-person view (WASD move, Space jump, drag to orbit, Esc/close to exit)"
    );
    let shared = Rc::new(RefCell::new(WindowState {
        core: SimCore::new()?,
        input: InputState::new(game_input_map()?),
        yaw: DEFAULT_YAW,
        pitch: DEFAULT_PITCH,
        mouse_down: false,
        last_cursor: None,
        accumulator: 0.0,
        last_frame: Instant::now(),
    }));
    let cube = box_mesh("action3d_cube");
    let exit_flag = Rc::new(Cell::new(false));
    let draw_shared = Rc::clone(&shared);
    let events_shared = Rc::clone(&shared);
    let exit_flag_ref: &Cell<bool> = &exit_flag;
    dabi_platform::run_windowed_full(
        "Dabi Action3D (windowed)",
        move |ctx: &dabi_platform::DrawContext| -> Result<(), dabi_platform::PlatformError> {
            let scene = advance_window(&mut draw_shared.borrow_mut())?;
            let draws = scene_draws(&scene, &cube, aspect_ratio(ctx.width, ctx.height));
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dabi action_3d encoder"),
                });
            dabi_render::draw_meshes(
                ctx.device,
                ctx.queue,
                &mut encoder,
                ctx.view,
                ctx.format,
                &draws,
            )
            .map_err(|error| {
                dabi_platform::PlatformError::SurfaceCreateFailed(format!("draw_meshes: {error}"))
            })?;
            ctx.queue.submit(std::iter::once(encoder.finish()));
            // Busy repaint v1: physics/character advance every
            // frame, so always request the next frame.
            ctx.window.request_redraw();
            Ok(())
        },
        move |event: &winit::event::WindowEvent, window: &winit::window::Window| {
            handle_window_event(&mut events_shared.borrow_mut(), event);
            window.request_redraw();
        },
        exit_flag_ref,
    )
    .map_err(|e| format!("window: {e}"))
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
            println!("  --window                  open the third-person windowed view");
            ExitCode::SUCCESS
        }
        Ok(Mode::Headless) => match run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("action_3d: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Mode::Windowed) => match run_window() {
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
    use super::{Mode, aspect_ratio, box_mesh, orbit_offset, parse_args, view_proj};
    use dabi_math::{Vec3, Vec4};

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_args_defaults_to_headless() {
        assert_eq!(parse_args(&[]), Ok(Mode::Headless));
        assert_eq!(parse_args(&args(&["--headless"])), Ok(Mode::Headless));
    }

    #[test]
    fn parse_args_window_mode() {
        assert_eq!(parse_args(&args(&["--window"])), Ok(Mode::Windowed));
    }

    #[test]
    fn parse_args_help_and_rejects_unknown() {
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless", "--help"])), Err(()));
        assert_eq!(parse_args(&args(&["--window", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["--window", "--headless"])), Err(()));
    }

    #[test]
    fn orbit_offset_at_yaw_zero_sits_behind_target() {
        // yaw=0, pitch=0: camera directly behind (+Z of) target.
        let offset = orbit_offset(0.0, 0.0, 8.0);
        assert_eq!(offset, Vec3::new(0.0, 0.0, 8.0));
        // Raised pitch lifts the camera; yaw=pi flips it to -Z.
        let raised = orbit_offset(0.0, 0.5, 8.0);
        assert!(raised.y > 0.0 && raised.z > 0.0 && raised.x.abs() < 1e-6);
        let flipped = orbit_offset(core::f32::consts::PI, 0.0, 8.0);
        assert!(flipped.z < -7.9 && flipped.x.abs() < 1e-6, "{flipped}");
        // Distance is preserved for arbitrary angles.
        let any = orbit_offset(0.7, 0.4, 8.0);
        assert!((any.length() - 8.0).abs() < 1e-4, "len {}", any.length());
    }

    #[test]
    fn view_proj_centres_target_at_any_orbit() {
        // The look-at target must project to NDC centre (x=y=0)
        // for the default and a dragged orbit alike.
        let target = Vec3::new(1.0, 0.3, -2.0);
        for (yaw, pitch) in [(0.0, 0.35), (0.7, 0.9), (-2.0, -0.4)] {
            let mvp = view_proj(target, yaw, pitch, 8.0, 4.0 / 3.0);
            let clip = mvp * Vec4::new(target.x, target.y, target.z, 1.0);
            assert!(
                clip.w > 0.0,
                "target must be in front (yaw={yaw} pitch={pitch})"
            );
            let ndc = clip.truncate() / clip.w;
            assert!(
                ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4,
                "target NDC must be centred, got {ndc} (yaw={yaw} pitch={pitch})"
            );
        }
    }

    #[test]
    fn box_mesh_is_unit_cube_with_24_verts() {
        let mesh = box_mesh("test_cube");
        assert_eq!(mesh.name, "test_cube");
        assert_eq!(mesh.positions.len(), 24);
        assert_eq!(mesh.normals.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        assert_eq!(mesh.bounds_min, [-0.5, -0.5, -0.5]);
        assert_eq!(mesh.bounds_max, [0.5, 0.5, 0.5]);
        for position in &mesh.positions {
            for component in position {
                assert!(
                    (*component - 0.5).abs() < 1e-6 || (*component + 0.5).abs() < 1e-6,
                    "corner component must be ±0.5: {position:?}"
                );
            }
        }
        for index in &mesh.indices {
            assert!(*index < 24, "index {index} out of range");
        }
        // Every face normal must be a unit axis vector, and the
        // winding must agree with it (cross of the first triangle
        // edge pair points along the normal).
        for face in 0..6 {
            let base = face * 4;
            let normal = mesh.normals[base];
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert!((length - 1.0).abs() < 1e-6, "face {face} normal {normal:?}");
            let a = Vec3::from(mesh.positions[base]);
            let b = Vec3::from(mesh.positions[base + 1]);
            let c = Vec3::from(mesh.positions[base + 2]);
            let wound = (b - a).cross(c - b);
            let expected = Vec3::from(normal);
            assert!(
                wound.dot(expected) > 0.0,
                "face {face} winding disagrees with normal {normal:?} (cross {wound})"
            );
        }
    }

    #[test]
    fn aspect_ratio_guards_zero() {
        assert!((aspect_ratio(800, 600) - 4.0 / 3.0).abs() < 1e-6);
        assert!((aspect_ratio(0, 600) - 1.0 / 600.0).abs() < 1e-9);
        assert!((aspect_ratio(800, 0) - 800.0).abs() < 1e-3);
    }
}
