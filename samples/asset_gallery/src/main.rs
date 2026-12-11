//! Asset Gallery sample (Tier-6 application binary).
//!
//! End-to-end Phase 1 evidence path: bytes of a real `.glb` file ->
//! `dabi_import::import_glb` -> canonical `MeshData` -> bounds-fit MVP ->
//! `dabi_render` offscreen render + readback -> PPM image (headless
//! default), or the same imported mesh drawn into a window via
//! `dabi_platform::run_windowed_full` + `dabi_render::draw_mesh`
//! (`--window`), where WASD/arrow keys orbit and `R` resets the
//! view (keyboard input via `dabi_input`'s winit translation).
//! The windowed runtime path is IMPLEMENTED-UNVERIFIED: it compiles and
//! shares the verified offscreen pipeline, but was deliberately not
//! launched on a desktop during development/testing.
//!
//! Usage (from the workspace root):
//! `cargo run -p asset_gallery -- [--window [input.glb] | [input.glb] [output.ppm]]`
//! Defaults: input `fixtures/glb/Box.glb`; headless output
//! `/tmp/opencode/asset_gallery_box.ppm`. Unknown flags exit with code 2.

use std::cell::{Cell, RefCell};
use std::process::ExitCode;
use std::rc::Rc;

use dabi_asset_types::MeshData;
use dabi_input::{Control, InputMap, InputState, KeyCode};
use dabi_math::{EulerRot, Mat4, Quat, Vec3};

/// Default orbit yaw (radians) for the headless fit and the
/// `--window` keyboard reset (the historical `fit_mvp` angle;
/// mirrors `dabi_editor::DEFAULT_YAW`).
const DEFAULT_YAW: f32 = 0.7;
/// Default orbit pitch (radians); mirrors `DEFAULT_YAW`.
const DEFAULT_PITCH: f32 = 0.5;
/// Pitch clamp bound for keyboard orbit (mirrors the editor's).
const PITCH_LIMIT: f32 = 1.4;
/// Per-frame keyboard-orbit step in radians (the editor's
/// 3.0 drag-pixel equivalents at 0.01 rad/px, inlined here since
/// the gallery has no drag orbit to share the scale with).
const KEYBOARD_ORBIT_STEP: f32 = 0.03;

/// Fit an arbitrary mesh into view: centre it, rotate YXZ
/// ([`DEFAULT_YAW`], [`DEFAULT_PITCH`]), scale its largest extent
/// to ~1.4 NDC units, place it in front of a perspective camera.
/// Pure function — unit-tested below. The headless path's fit.
fn fit_mvp(mesh: &MeshData, aspect: f32) -> Mat4 {
    fit_mvp_orbit(mesh, aspect, DEFAULT_YAW, DEFAULT_PITCH)
}

/// [`fit_mvp`] with explicit orbit angles (the `--window` path,
/// where keyboard input moves yaw/pitch between frames).
fn fit_mvp_orbit(mesh: &MeshData, aspect: f32, yaw: f32, pitch: f32) -> Mat4 {
    let center = Vec3::from(mesh.bounds_min).lerp(Vec3::from(mesh.bounds_max), 0.5);
    let extent = Vec3::from(mesh.bounds_max) - Vec3::from(mesh.bounds_min);
    let max_extent = extent.x.max(extent.y).max(extent.z).max(1e-6);
    let scale = 1.4 / max_extent;
    let rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let model = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, Vec3::ZERO)
        * Mat4::from_translation(-center);
    let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -2.4));
    let proj = dabi_math::perspective_rh(45f32.to_radians(), aspect, 0.1, 10.0);
    proj * view * model
}

/// Width/height aspect for `fit_mvp`, guarding zero dimensions.
/// Pixel counts are far below 2^24, so the `f32` casts are exact here.
#[allow(clippy::cast_precision_loss)]
fn aspect_ratio(width: u32, height: u32) -> f32 {
    width.max(1) as f32 / height.max(1) as f32
}

const DEFAULT_INPUT: &str = "fixtures/glb/Box.glb";
const DEFAULT_OUTPUT: &str = "/tmp/opencode/asset_gallery_box.ppm";
const USAGE: &str =
    "usage: asset_gallery [--window [input.glb] | [input.glb] [output.ppm] | --help]";

/// Parsed command-line mode. Pure parsing (`parse_args`) is unit-tested;
/// actually opening a window is not (see crate docs).
#[derive(Debug, PartialEq)]
enum Mode {
    Help,
    Headless { input: String, output: String },
    Window { input: String },
}

fn parse_args(args: &[String]) -> Result<Mode, ()> {
    match args {
        [] => Ok(Mode::Headless {
            input: DEFAULT_INPUT.to_owned(),
            output: DEFAULT_OUTPUT.to_owned(),
        }),
        [only] if only == "--help" || only == "-h" => Ok(Mode::Help),
        [only] if only == "--window" => Ok(Mode::Window {
            input: DEFAULT_INPUT.to_owned(),
        }),
        [flag, input] if flag == "--window" => {
            if input.starts_with('-') {
                Err(())
            } else {
                Ok(Mode::Window {
                    input: input.clone(),
                })
            }
        }
        [input, output] if !input.starts_with('-') && !output.starts_with('-') => {
            Ok(Mode::Headless {
                input: input.clone(),
                output: output.clone(),
            })
        }
        [input] if !input.starts_with('-') => Ok(Mode::Headless {
            input: input.clone(),
            output: DEFAULT_OUTPUT.to_owned(),
        }),
        _ => Err(()),
    }
}

/// Imports `input` and returns the first mesh plus its base color.
/// Shared by the headless and `--window` paths so both import (and
/// report) identically.
fn load_first_mesh(input: &str) -> Result<(MeshData, [f32; 4]), String> {
    let bytes = std::fs::read(input).map_err(|e| format!("read {input}: {e}"))?;
    let outcome = dabi_import::import_glb(&bytes).map_err(|e| format!("import: {e}"))?;
    let report = &outcome.report;
    println!(
        "import: meshes={} nodes={} vertices={} triangles={}",
        report.mesh_count, report.node_count, report.vertex_count, report.triangle_count
    );
    for d in &report.diagnostics {
        println!("diagnostic: {d}");
    }
    let base_color = outcome
        .scene
        .materials
        .first()
        .map_or([1.0, 1.0, 1.0, 1.0], |m| m.base_color_factor);
    let mesh = outcome
        .scene
        .meshes
        .first()
        .ok_or_else(|| "import produced no meshes".to_string())?
        .clone();
    println!(
        "render: mesh '{}' bounds {:?} .. {:?} base_color {:?}",
        mesh.name, mesh.bounds_min, mesh.bounds_max, base_color
    );
    Ok((mesh, base_color))
}

fn run(input: &str, output: &str) -> Result<(), String> {
    let (mesh, base_color) = load_first_mesh(input)?;

    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|e| format!("gpu device: {e}"))?;
    println!("adapter: {}", gpu.report().summary());
    let renderer = dabi_render::OffscreenRenderer::new(&gpu);
    let image = renderer
        .render_mesh(&mesh, fit_mvp(&mesh, 1.0), base_color, 256, 256)
        .map_err(|e| format!("render: {e}"))?;
    let clear = [63_u8, 97, 153, 255];
    let stats = image.non_clear_pixel_count(clear);
    println!(
        "render: 256x256 non_clear_pixels={} center={:?}",
        stats,
        image.pixel(128, 128)
    );
    std::fs::write(output, image.to_ppm_bytes()).map_err(|e| format!("write {output}: {e}"))?;
    println!(
        "wrote {output} ({} bytes)",
        image.width * image.height * 3 + 15
    );
    Ok(())
}

/// The gallery's default keyboard map: context `"gallery"`
/// (active) with the same orbit/reset bindings as the editor
/// (`orbit_left` bound to `ArrowLeft` and `A`, `orbit_right` to
/// `ArrowRight` and `D`, `orbit_up` to `ArrowUp` and `W`,
/// `orbit_down` to `ArrowDown` and `S`, `reset_view` to `R`),
/// built directly on `dabi_input` — samples do not depend on
/// the editor crate.
///
/// # Panics
/// Panics if a static binding fails on the fresh map — impossible
/// by construction (see the `expect` comments in the body).
fn gallery_default_map() -> InputMap {
    let mut map = InputMap::new();
    // Infallible by construction (fresh map, just-created context,
    // distinct controls per action); `expect` only fires if this
    // fn itself is broken.
    let ctx = map
        .add_context("gallery")
        .expect("fresh map: gallery context is new");
    for (action, code) in [
        ("orbit_left", KeyCode::ArrowLeft),
        ("orbit_left", KeyCode::A),
        ("orbit_right", KeyCode::ArrowRight),
        ("orbit_right", KeyCode::D),
        ("orbit_up", KeyCode::ArrowUp),
        ("orbit_up", KeyCode::W),
        ("orbit_down", KeyCode::ArrowDown),
        ("orbit_down", KeyCode::S),
        ("reset_view", KeyCode::R),
    ] {
        map.bind(ctx, action, Control::Key(code))
            .expect("fresh map: static gallery bindings do not conflict");
    }
    map.set_active_context("gallery")
        .expect("gallery context was just created");
    map
}

/// Apply one presented frame of keyboard orbit to `yaw`/`pitch`
/// from `input` (same rules as the editor's `apply_keyboard_orbit`:
/// held orbit keys step by [`KEYBOARD_ORBIT_STEP`], yaw wraps to
/// `[-π, π)`, pitch clamps to `±`[`PITCH_LIMIT`], and a
/// `reset_view` just-pressed edge restores the defaults last).
/// The caller closes the frame with `input.begin_frame()` after
/// consuming (the windowed draw closure does).
fn apply_keyboard_orbit(input: &InputState, yaw: &mut f32, pitch: &mut f32) {
    let mut dyaw = 0.0_f32;
    let mut dpitch = 0.0_f32;
    if input.is_down("orbit_left") {
        dyaw -= KEYBOARD_ORBIT_STEP;
    }
    if input.is_down("orbit_right") {
        dyaw += KEYBOARD_ORBIT_STEP;
    }
    if input.is_down("orbit_up") {
        dpitch += KEYBOARD_ORBIT_STEP;
    }
    if input.is_down("orbit_down") {
        dpitch -= KEYBOARD_ORBIT_STEP;
    }
    if dyaw != 0.0 {
        let two_pi = core::f32::consts::TAU;
        let pi = core::f32::consts::PI;
        *yaw = (*yaw + dyaw + pi).rem_euclid(two_pi) - pi;
    }
    if dpitch != 0.0 {
        *pitch = (*pitch + dpitch).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }
    if input.just_pressed("reset_view") {
        *yaw = DEFAULT_YAW;
        *pitch = DEFAULT_PITCH;
    }
}

/// Mutable `--window` orbit state shared by the draw and events
/// closures (`Rc<RefCell<…>>`, single-threaded winit loop): the
/// events closure feeds `input`, the draw closure consumes it.
struct WindowOrbit {
    input: InputState,
    yaw: f32,
    pitch: f32,
}

/// Windowed path: import like the headless path, then draw the mesh
/// every frame through `dabi_platform::run_windowed_full`. Each
/// frame recomputes the bounds-fit MVP for the current aspect and
/// the keyboard-orbit angles and calls `dabi_render::draw_mesh`
/// with the surface format; the platform presents after the
/// closure submits and returns `Ok`. The events closure feeds
/// translated winit events into the orbit input state and requests
/// a redraw for each translated event (this runner has no busy
/// repaint, so a held key advances on OS key-repeat redraws —
/// v1 limitation, documented here).
///
/// Runtime status: IMPLEMENTED-UNVERIFIED (not launched during
/// development/testing; see crate docs).
fn run_window(input: &str) -> Result<(), String> {
    let (mesh, base_color) = load_first_mesh(input)?;
    println!("window: opening viewport (Esc or close to exit; WASD/arrows orbit, R resets)");
    let shared = Rc::new(RefCell::new(WindowOrbit {
        input: InputState::new(gallery_default_map()),
        yaw: DEFAULT_YAW,
        pitch: DEFAULT_PITCH,
    }));
    let exit_flag = Rc::new(Cell::new(false));
    let draw_shared = Rc::clone(&shared);
    let events_shared = Rc::clone(&shared);
    let exit_flag_ref: &Cell<bool> = &exit_flag;
    dabi_platform::run_windowed_full(
        "Dabi Asset Gallery — Box",
        move |ctx: &dabi_platform::DrawContext| -> Result<(), dabi_platform::PlatformError> {
            // Consume this frame's keyboard orbit, then close the
            // frame (events fed since the last draw set the edges;
            // clearing at draw start would erase them unread —
            // same cadence as the editor).
            let (yaw, pitch) = {
                let mut orbit = draw_shared.borrow_mut();
                // Disjoint field split so input can be read while
                // yaw/pitch are written.
                let WindowOrbit { input, yaw, pitch } = &mut *orbit;
                apply_keyboard_orbit(input, yaw, pitch);
                input.begin_frame();
                (*yaw, *pitch)
            };
            let mvp = fit_mvp_orbit(&mesh, aspect_ratio(ctx.width, ctx.height), yaw, pitch);
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dabi asset_gallery encoder"),
                });
            dabi_render::draw_mesh(
                ctx.device,
                ctx.queue,
                &mut encoder,
                ctx.view,
                ctx.format,
                &mesh,
                mvp,
                base_color,
            )
            .map_err(|error| {
                dabi_platform::PlatformError::SurfaceCreateFailed(format!("draw_mesh: {error}"))
            })?;
            ctx.queue.submit(std::iter::once(encoder.finish()));
            Ok(())
        },
        move |event: &winit::event::WindowEvent, window: &winit::window::Window| {
            if let Some(input_event) = dabi_input::translate::translate_window_event(event) {
                events_shared.borrow_mut().input.feed(input_event);
                // No busy repaint in this runner: ask for a redraw
                // so the consumed orbit step presents promptly
                // (OS repeats keep a held key advancing).
                window.request_redraw();
            }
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
            ExitCode::SUCCESS
        }
        Ok(Mode::Headless { input, output }) => match run(&input, &output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("asset_gallery: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Mode::Window { input }) => match run_window(&input) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("asset_gallery: {e}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{InputState, Mode, aspect_ratio, fit_mvp, parse_args};
    use dabi_asset_types::MeshData;
    use dabi_math::Vec4;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn aspect_ratio_guards_zero() {
        assert!((aspect_ratio(800, 600) - 4.0 / 3.0).abs() < 1e-6);
        assert!((aspect_ratio(0, 600) - 1.0 / 600.0).abs() < 1e-9);
        assert!((aspect_ratio(800, 0) - 800.0).abs() < 1e-3);
    }

    #[test]
    fn parse_args_defaults_to_headless_box() {
        assert_eq!(
            parse_args(&[]),
            Ok(Mode::Headless {
                input: "fixtures/glb/Box.glb".to_owned(),
                output: "/tmp/opencode/asset_gallery_box.ppm".to_owned(),
            })
        );
        assert_eq!(
            parse_args(&args(&["custom.glb"])),
            Ok(Mode::Headless {
                input: "custom.glb".to_owned(),
                output: "/tmp/opencode/asset_gallery_box.ppm".to_owned(),
            })
        );
        assert_eq!(
            parse_args(&args(&["custom.glb", "out.ppm"])),
            Ok(Mode::Headless {
                input: "custom.glb".to_owned(),
                output: "out.ppm".to_owned(),
            })
        );
    }

    #[test]
    fn parse_args_window_mode() {
        assert_eq!(
            parse_args(&args(&["--window"])),
            Ok(Mode::Window {
                input: "fixtures/glb/Box.glb".to_owned()
            })
        );
        assert_eq!(
            parse_args(&args(&["--window", "custom.glb"])),
            Ok(Mode::Window {
                input: "custom.glb".to_owned()
            })
        );
    }

    #[test]
    fn parse_args_rejects_unknown_and_extra_flags() {
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--window", "--help"])), Err(()));
        assert_eq!(parse_args(&args(&["--window", "a.glb", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["a.glb", "b.ppm", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["--bogus", "a.glb"])), Err(()));
    }

    #[test]
    fn gallery_default_map_binds_orbit_and_reset_keys() {
        use dabi_input::{InputEvent, KeyCode};
        assert_eq!(
            InputState::new(super::gallery_default_map()).active_context_name(),
            Some("gallery")
        );
        for (key, action) in [
            (KeyCode::ArrowLeft, "orbit_left"),
            (KeyCode::A, "orbit_left"),
            (KeyCode::ArrowRight, "orbit_right"),
            (KeyCode::D, "orbit_right"),
            (KeyCode::ArrowUp, "orbit_up"),
            (KeyCode::W, "orbit_up"),
            (KeyCode::ArrowDown, "orbit_down"),
            (KeyCode::S, "orbit_down"),
        ] {
            let mut input = InputState::new(super::gallery_default_map());
            input.feed(InputEvent::KeyPressed(key));
            assert!(input.is_down(action), "{action} via {key:?}");
        }
        let mut input = InputState::new(super::gallery_default_map());
        input.feed(InputEvent::KeyPressed(KeyCode::R));
        assert!(input.just_pressed("reset_view"));
    }

    #[test]
    fn gallery_keyboard_orbit_moves_and_resets() {
        use dabi_input::{InputEvent, KeyCode};
        let mut input = InputState::new(super::gallery_default_map());
        let (mut yaw, mut pitch) = (super::DEFAULT_YAW, super::DEFAULT_PITCH);
        // One simulated presented frame (consume, then close).
        let frame = |input: &mut InputState, yaw: &mut f32, pitch: &mut f32| {
            super::apply_keyboard_orbit(input, yaw, pitch);
            input.begin_frame();
        };
        input.feed(InputEvent::KeyPressed(KeyCode::ArrowLeft));
        frame(&mut input, &mut yaw, &mut pitch);
        assert!((yaw - 0.67).abs() < 1e-6, "yaw {yaw}");
        frame(&mut input, &mut yaw, &mut pitch); // still held
        assert!((yaw - 0.64).abs() < 1e-6, "yaw {yaw}");
        input.feed(InputEvent::KeyReleased(KeyCode::ArrowLeft));
        input.feed(InputEvent::KeyPressed(KeyCode::W));
        frame(&mut input, &mut yaw, &mut pitch);
        assert!((pitch - 0.53).abs() < 1e-6, "pitch {pitch}");
        // Reset via R just-pressed edge, exactly once per press.
        yaw = 1.2;
        pitch = -0.3;
        input.feed(InputEvent::KeyReleased(KeyCode::W));
        input.feed(InputEvent::KeyPressed(KeyCode::R));
        frame(&mut input, &mut yaw, &mut pitch);
        assert_eq!((yaw, pitch), (super::DEFAULT_YAW, super::DEFAULT_PITCH));
        yaw = 1.0;
        frame(&mut input, &mut yaw, &mut pitch); // R held, edge consumed
        assert_eq!(yaw, 1.0);
    }

    #[test]
    fn fit_mvp_orbit_at_defaults_equals_fit_mvp() {
        let mesh = MeshData {
            name: "cube".into(),
            positions: vec![[0.0, 0.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min: [-0.5, -0.5, -0.5],
            bounds_max: [0.5, 0.5, 0.5],
            ..MeshData::default()
        };
        assert_eq!(
            super::fit_mvp_orbit(&mesh, 1.0, super::DEFAULT_YAW, super::DEFAULT_PITCH)
                .to_cols_array(),
            super::fit_mvp(&mesh, 1.0).to_cols_array()
        );
        // A different yaw must actually change the fit (wiring proof
        // that the window path's angles reach the matrix).
        assert_ne!(
            super::fit_mvp_orbit(&mesh, 1.0, 0.0, 0.0).to_cols_array(),
            super::fit_mvp(&mesh, 1.0).to_cols_array()
        );
    }

    #[test]
    fn fit_mvp_projects_mesh_centre_inside_ndc() {
        // Unit-cube mesh exactly like the Box fixture bounds.
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for x in [-0.5f32, 0.5] {
            for y in [-0.5f32, 0.5] {
                for z in [-0.5f32, 0.5] {
                    for (i, v) in [x, y, z].iter().enumerate() {
                        min[i] = min[i].min(*v);
                        max[i] = max[i].max(*v);
                    }
                }
            }
        }
        let mesh = MeshData {
            name: "cube".into(),
            positions: vec![[0.0, 0.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min: min,
            bounds_max: max,
            uvs: Vec::new(),
            material: None,
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
        };
        let mvp = fit_mvp(&mesh, 1.0);
        let clip = mvp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(clip.w > 0.0, "centre must be in front of camera");
        let ndc = clip.truncate() / clip.w;
        assert!(
            (-1.05..=1.05).contains(&ndc.x) && (-1.05..=1.05).contains(&ndc.y),
            "centre NDC must be near origin, got {ndc}"
        );
        // Corners stay reasonably in frame too (fitted, not exact).
        let corner = mvp * Vec4::new(0.5, 0.5, 0.5, 1.0);
        let cn = corner.truncate() / corner.w;
        assert!(cn.x.abs() < 1.6 && cn.y.abs() < 1.6, "corner NDC {cn}");
    }
}
