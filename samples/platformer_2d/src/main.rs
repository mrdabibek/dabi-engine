//! Platformer 2D sample binary: deterministic headless sim (default)
//! plus an optional windowed sprite view.
//!
//! Usage (from the workspace root):
//! `cargo run -p platformer_2d -- [--headless | --window | --help]`
//!
//! - **Default / `--headless`**: runs
//!   [`platformer_2d::run_simulation`] once (600 fixed steps of the
//!   tile-AABB sim in `lib.rs`, synthetic input, no window/GPU),
//!   prints the trajectory every 60 steps and a `SIM_OK` summary,
//!   exits 0. A failed sim check exits 1; bad args exit 2.
//! - **`--window`**: opens a window via
//!   `dabi_platform::run_windowed_full` and draws the live sim with
//!   `dabi_render`'s sprite pipeline (A/D + arrows move, Space /
//!   `ArrowUp` jump, Esc or close exits). This path **compiles and
//!   shares the verified sim, but was not launched** on a desktop
//!   during development: runtime status IMPLEMENTED-UNVERIFIED.
//!
//! # Sprite workaround (v1 API gap, documented — no engine edits)
//!
//! `dabi_render::SpriteRenderer::draw_sprite` begins its own
//! `LoadOp::Clear` pass on every call (v1, no batching), so drawing
//! each tile with a separate `draw_sprite` call into one frame would
//! clear all previously drawn tiles — only the last sprite would
//! survive. The window view therefore composites the whole scene
//! (tiles + goal-zone tint + player) into a single RGBA image on the
//! CPU each frame ([`composite_rgba`]), uploads it as one
//! [`SpriteTexture`], and issues exactly one `draw_sprite` per
//! frame. When a batched/multi-sprite API lands, this can return to
//! per-tile draws. The camera math is unaffected: the composite is
//! drawn as one quad spanning the whole map under an orthographic
//! projection that pans with the player (see [`view_mvp`]).

use std::cell::{Cell, RefCell};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use dabi_input::InputState;
use dabi_math::{Mat4, Transform2, Vec2, Vec3};
use dabi_render::{SpriteRenderer, SpriteTexture, sprite_mvp};
use platformer_2d::{FIXED_DT, PLAYER_HALF, Sim, TileMap, default_map, demo_sim};

/// Pixels per tile in the composited scene texture.
const TILE_PX: usize = 32;
/// Camera half-height in tile units (view height 9 = map height, so
/// vertically the camera is fixed; horizontally it pans for aspect
/// ratios narrower than the map).
const VIEW_HALF_HEIGHT: f32 = 4.5;
/// Maximum fixed steps advanced per presented frame (spiral-of-death
/// guard: excess accumulated time is dropped, documented v1 behaviour).
const MAX_STEPS_PER_FRAME: u32 = 5;

const USAGE: &str = "usage: platformer_2d [--headless | --window | --help]";

/// Parsed command-line mode. Pure parsing (`parse_args`) is
/// unit-tested below.
#[derive(Debug, PartialEq)]
enum Mode {
    /// Deterministic headless sim (default, no window/GPU).
    Headless,
    /// Windowed sprite view (IMPLEMENTED-UNVERIFIED at runtime).
    Window,
    Help,
}

fn parse_args(args: &[String]) -> Result<Mode, ()> {
    match args {
        [] => Ok(Mode::Headless),
        [only] if only == "--headless" => Ok(Mode::Headless),
        [only] if only == "--window" => Ok(Mode::Window),
        [only] if only == "--help" || only == "-h" => Ok(Mode::Help),
        _ => Err(()),
    }
}

/// Width/height aspect for the camera, guarding zero dimensions.
/// Pixel counts are far below 2^24, so the casts are exact here.
#[allow(clippy::cast_precision_loss)]
fn aspect_ratio(width: u32, height: u32) -> f32 {
    width.max(1) as f32 / height.max(1) as f32
}

/// `usize` size as `f32`. Map/window sizes are far below 2^24, so
/// the conversion is exact.
#[allow(clippy::cast_precision_loss)]
fn size_to_f32(value: usize) -> f32 {
    value as f32
}

/// Tile coordinate/float pixel value as `i32` via truncation toward
/// zero after flooring — matches the lib's tile indexing. Gameplay
/// values are small and bounded, so saturation never engages.
#[allow(clippy::cast_possible_truncation)]
fn floor_to_i32(value: f32) -> i32 {
    value.floor() as i32
}

/// Clamp a camera centre so the view stays inside `[0, total]`:
/// at least `half` from each edge, or centred when the view is at
/// least as large as the map.
fn clamp_center(value: f32, half: f32, total: f32) -> f32 {
    if half * 2.0 >= total {
        total * 0.5
    } else {
        value.clamp(half, total - half)
    }
}

/// Camera centre (tile units) for a player at `player_pos` in a
/// `map_w` x `map_h` map viewed at window `aspect` (width/height).
/// The view height is fixed ([`VIEW_HALF_HEIGHT`]); the half-width
/// follows the aspect. Pure — unit-tested below.
fn camera_center(map_w: f32, map_h: f32, player_pos: [f32; 2], aspect: f32) -> [f32; 2] {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let half_h = VIEW_HALF_HEIGHT.min(map_h * 0.5);
    let half_w = half_h * aspect;
    [
        clamp_center(player_pos[0], half_w, map_w),
        clamp_center(player_pos[1], half_h, map_h),
    ]
}

/// Full-view matrix for the windowed sprite draw:
/// `ortho * T(-camera) * model`, where `model` is
/// [`sprite_mvp`] of a `Transform2` centred on the map with scale
/// `(map_w, map_h)` (the unit sprite quad stretched over the whole
/// composited map texture).
///
/// Z convention (documented choice): `dabi_math::orthographic_rh`
/// is glam's OpenGL-style RH ortho expecting positive near/far
/// distances with view-space `-Z` forward, mapping `-near -> -1`
/// and `-far -> +1`. The sprite quad lives at `z = 0`, which no
/// positive near/far pair brackets symmetrically, so this sample
/// passes `near = -1, far = 1`: the matrix is still the standard
/// ortho form and maps `z = 0` to NDC `z = 0` (there is no depth
/// attachment, so only x/y clipping matters). Pinned by test.
fn view_mvp(map_w: f32, map_h: f32, aspect: f32, cam: [f32; 2]) -> Mat4 {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let half_h = VIEW_HALF_HEIGHT.min(map_h * 0.5);
    let half_w = half_h * aspect;
    let proj = dabi_math::orthographic_rh(-half_w, half_w, -half_h, half_h, -1.0, 1.0);
    let view = Mat4::from_translation(Vec3::new(-cam[0], -cam[1], 0.0));
    let model = sprite_mvp(&Transform2 {
        translation: Vec2::new(map_w * 0.5, map_h * 0.5),
        rotation: 0.0,
        scale: Vec2::new(map_w, map_h),
    });
    proj * view * model
}

/// Write one RGBA pixel (silently ignored when out of bounds, so the
/// compositor can clamp loosely). Image row 0 is the TOP row.
fn set_pixel(rgba: &mut [u8], width: usize, height: usize, x: i32, y_top: i32, color: [u8; 4]) {
    if x < 0 || y_top < 0 {
        return;
    }
    let (Ok(x), Ok(y_top)) = (usize::try_from(x), usize::try_from(y_top)) else {
        return;
    };
    if x >= width || y_top >= height {
        return;
    }
    let Some(slot) = rgba.get_mut((y_top * width + x) * 4..(y_top * width + x) * 4 + 4) else {
        return;
    };
    slot.copy_from_slice(&color);
}

/// Fill the half-open rect `[x0, x1) x [y_top0, y_top1)` in image
/// (top-origin) coordinates with `color`.
#[allow(clippy::too_many_arguments)]
fn fill_rect(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    x0: i32,
    y_top0: i32,
    x1: i32,
    y_top1: i32,
    color: [u8; 4],
) {
    for y in y_top0..y_top1 {
        for x in x0..x1 {
            set_pixel(rgba, width, height, x, y, color);
        }
    }
}

/// Composite the whole scene into one tight-packed RGBA image
/// (row 0 = top), `map.width * TILE_PX` by `map.height * TILE_PX`:
/// sky background (goal columns `tx >= 14` tinted green), solid
/// tiles as bordered brown blocks, and the player as a bordered
/// white rect of the true AABB size. This single texture is the
/// workaround for `draw_sprite`'s per-call clear (see crate docs);
/// the per-tile colours are authored here in code (no asset files).
/// Pure — unit-tested below.
#[allow(clippy::too_many_lines)]
fn composite_rgba(map: &TileMap, player_pos: [f32; 2]) -> Vec<u8> {
    let width = map.width * TILE_PX;
    let height = map.height * TILE_PX;
    let mut rgba = vec![0_u8; width * height * 4];

    // Background: sky, with the goal zone (tx >= 14) tinted green.
    for y_top in 0..height {
        for x in 0..width {
            let tx = x / TILE_PX;
            let color = if tx >= 14 {
                [24, 72, 44, 255]
            } else {
                [16, 26, 52, 255]
            };
            set_pixel(
                &mut rgba,
                width,
                height,
                i32::try_from(x).unwrap_or(i32::MAX),
                i32::try_from(y_top).unwrap_or(i32::MAX),
                color,
            );
        }
    }

    // Solid tiles: bordered blocks, bright top edge (texture row 0
    // of a tile is its world +Y edge).
    let tile_px_i32 = i32::try_from(TILE_PX).unwrap_or(i32::MAX);
    for ty in 0..i32::try_from(map.height).unwrap_or(i32::MAX) {
        for tx in 0..i32::try_from(map.width).unwrap_or(i32::MAX) {
            if !map.is_solid(tx, ty) {
                continue;
            }
            // World ty (0 = bottom) -> image top-origin tile row.
            let row_from_top = i32::try_from(map.height).unwrap_or(i32::MAX) - 1 - ty;
            let x0 = tx * tile_px_i32;
            let y0 = row_from_top * tile_px_i32;
            fill_rect(
                &mut rgba,
                width,
                height,
                x0,
                y0,
                x0 + tile_px_i32,
                y0 + tile_px_i32,
                [122, 88, 56, 255],
            );
            // Top highlight + dark border on the other three edges.
            fill_rect(
                &mut rgba,
                width,
                height,
                x0,
                y0,
                x0 + tile_px_i32,
                y0 + 3,
                [168, 128, 84, 255],
            );
            fill_rect(
                &mut rgba,
                width,
                height,
                x0,
                y0 + tile_px_i32 - 2,
                x0 + tile_px_i32,
                y0 + tile_px_i32,
                [74, 52, 34, 255],
            );
            fill_rect(
                &mut rgba,
                width,
                height,
                x0,
                y0,
                x0 + 2,
                y0 + tile_px_i32,
                [74, 52, 34, 255],
            );
            fill_rect(
                &mut rgba,
                width,
                height,
                x0 + tile_px_i32 - 2,
                y0,
                x0 + tile_px_i32,
                y0 + tile_px_i32,
                [74, 52, 34, 255],
            );
        }
    }

    // Player: white rect, true AABB size, dark border.
    let px_scale = size_to_f32(TILE_PX);
    let cx = floor_to_i32(player_pos[0] * px_scale);
    let cy_bottom = floor_to_i32(player_pos[1] * px_scale);
    let half_width_px = floor_to_i32(PLAYER_HALF[0] * px_scale);
    let half_height_px = floor_to_i32(PLAYER_HALF[1] * px_scale);
    let height_i32 = i32::try_from(height).unwrap_or(i32::MAX);
    // Convert bottom-origin player rect to top-origin image rows.
    let x0 = cx - half_width_px;
    let x1 = cx + half_width_px;
    let y_top1 = height_i32 - (cy_bottom - half_height_px);
    let y_top0 = height_i32 - (cy_bottom + half_height_px);
    fill_rect(
        &mut rgba,
        width,
        height,
        x0,
        y_top0,
        x1,
        y_top1,
        [242, 244, 248, 255],
    );
    fill_rect(
        &mut rgba,
        width,
        height,
        x0,
        y_top0,
        x1,
        y_top0 + 2,
        [30, 32, 40, 255],
    );
    fill_rect(
        &mut rgba,
        width,
        height,
        x0,
        y_top1 - 2,
        x1,
        y_top1,
        [30, 32, 40, 255],
    );
    fill_rect(
        &mut rgba,
        width,
        height,
        x0,
        y_top0,
        x0 + 2,
        y_top1,
        [30, 32, 40, 255],
    );
    fill_rect(
        &mut rgba,
        width,
        height,
        x1 - 2,
        y_top0,
        x1,
        y_top1,
        [30, 32, 40, 255],
    );

    rgba
}

/// Mutable `--window` state shared by the draw and events closures
/// (`Rc<RefCell<…>>`, single-threaded winit loop). The events
/// closure feeds `input`; the draw closure steps the sim, renders,
/// and closes the input frame with `begin_frame`.
struct WindowState {
    input: InputState,
    sim: Sim,
    accumulator: f32,
    last_frame: Option<Instant>,
    renderer: Option<SpriteRenderer>,
    /// Previous frame's texture, kept alive until replaced after the
    /// next submit (dropping the in-use texture is avoided).
    texture: Option<SpriteTexture>,
}

/// Run the headless simulation and print its trajectory summary.
/// Returns `Err` with the sim's message on any failed check.
fn run() -> Result<(), String> {
    let result = platformer_2d::run_simulation()?;
    for (index, pos) in result.trajectory.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let step = index as u32 * 60;
        println!("step {step} pos=({:.4},{:.4})", pos[0], pos[1]);
    }
    println!(
        "SIM_OK goal_reached={} grounded={} final=({:.4},{:.4}) max_y={:.4} steps={}",
        result.goal_reached,
        result.grounded,
        result.final_pos[0],
        result.final_pos[1],
        result.trajectory_max_y,
        result.steps
    );
    Ok(())
}

/// Windowed sprite view (IMPLEMENTED-UNVERIFIED — see crate docs).
/// Fixed-step accumulator on wall-clock frame dt (capped), sim
/// stepped before rendering, input frame closed with `begin_frame`
/// at draw end so events fed since the last draw are consumed by
/// this frame's steps first (the J2 ordering lesson).
fn run_window() -> Result<(), String> {
    let sim = demo_sim()?;
    println!("window: platformer_2d (A/D or arrows move, Space/ArrowUp jump, Esc or close exits)");
    let shared = Rc::new(RefCell::new(WindowState {
        input: InputState::new(default_map()),
        sim,
        accumulator: 0.0,
        last_frame: None,
        renderer: None,
        texture: None,
    }));
    let exit_flag = Rc::new(Cell::new(false));
    let draw_shared = Rc::clone(&shared);
    let events_shared = Rc::clone(&shared);
    let exit_flag_ref: &Cell<bool> = &exit_flag;
    dabi_platform::run_windowed_full(
        "Dabi Platformer 2D",
        move |ctx: &dabi_platform::DrawContext| -> Result<(), dabi_platform::PlatformError> {
            let mut state = draw_shared.borrow_mut();
            let WindowState {
                input,
                sim,
                accumulator,
                last_frame,
                renderer,
                texture,
            } = &mut *state;

            // Fixed-step advance from wall-clock dt (first frame: 0).
            let now = Instant::now();
            let dt = last_frame
                .map_or(0.0, |t| now.duration_since(t).as_secs_f32())
                .min(0.25);
            *last_frame = Some(now);
            *accumulator += dt;
            let mut steps = 0_u32;
            while *accumulator >= FIXED_DT && steps < MAX_STEPS_PER_FRAME {
                sim.step(input);
                *accumulator -= FIXED_DT;
                steps += 1;
            }
            if steps >= MAX_STEPS_PER_FRAME {
                *accumulator = 0.0; // drop backlog (spiral guard)
            }
            // Close the input frame AFTER the steps consumed it.
            input.begin_frame();

            let aspect = aspect_ratio(ctx.width, ctx.height);
            let map_w = size_to_f32(sim.map.width);
            let map_h = size_to_f32(sim.map.height);
            let cam = camera_center(map_w, map_h, sim.player.pos, aspect);
            let mvp = view_mvp(map_w, map_h, aspect, cam);

            // One composited texture + one draw_sprite per frame
            // (v1 clear-per-draw workaround; see crate docs).
            let rgba = composite_rgba(&sim.map, sim.player.pos);
            let tex_width = u32::try_from(sim.map.width * TILE_PX).unwrap_or(u32::MAX);
            let tex_height = u32::try_from(sim.map.height * TILE_PX).unwrap_or(u32::MAX);
            let tex =
                SpriteTexture::from_rgba8(ctx.device, ctx.queue, tex_width, tex_height, &rgba)
                    .map_err(|e| {
                        dabi_platform::PlatformError::SurfaceCreateFailed(format!(
                            "sprite texture: {e}"
                        ))
                    })?;
            let renderer = renderer.get_or_insert_with(|| {
                SpriteRenderer::new_for_format(ctx.device, ctx.queue, ctx.format)
            });
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("platformer_2d encoder"),
                });
            renderer
                .draw_sprite(
                    &mut encoder,
                    ctx.view,
                    &tex,
                    mvp,
                    [1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0],
                )
                .map_err(|e| {
                    dabi_platform::PlatformError::SurfaceCreateFailed(format!("draw_sprite: {e}"))
                })?;
            ctx.queue.submit(std::iter::once(encoder.finish()));
            *texture = Some(tex);
            // Continuous repaint: this runner only draws on
            // RedrawRequested, so request the next frame (the
            // surface FIFO present mode throttles it).
            ctx.window.request_redraw();
            Ok(())
        },
        move |event: &winit::event::WindowEvent, window: &winit::window::Window| {
            if let Some(input_event) = dabi_input::translate::translate_window_event(event) {
                events_shared.borrow_mut().input.feed(input_event);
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
            println!("  (no args) / --headless  run the deterministic headless sim");
            println!("  --window                  open the sprite view (not launched in CI/dev)");
            ExitCode::SUCCESS
        }
        Ok(Mode::Headless) => match run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("platformer_2d: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Mode::Window) => match run_window() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("platformer_2d: {e}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, TILE_PX, camera_center, composite_rgba, parse_args, size_to_f32, view_mvp};
    use dabi_math::Vec4;
    use platformer_2d::{SPAWN, TileMap};

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn pixel(rgba: &[u8], width: usize, x: usize, y_top: usize) -> [u8; 4] {
        let i = (y_top * width + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    }

    #[test]
    fn parse_args_defaults_to_headless_and_accepts_window() {
        assert_eq!(parse_args(&[]), Ok(Mode::Headless));
        assert_eq!(parse_args(&args(&["--headless"])), Ok(Mode::Headless));
        assert_eq!(parse_args(&args(&["--window"])), Ok(Mode::Window));
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(Mode::Help));
    }

    #[test]
    fn parse_args_rejects_unknown_and_extra() {
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--window", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless", "--window"])), Err(()));
        assert_eq!(parse_args(&args(&["level.txt"])), Err(()));
    }

    #[test]
    fn camera_centres_and_clamps_to_map() {
        // 16:9-ish window on a 16x9 map: half_w = 4.5 * 16/9 = 8 -&gt;
        // view as wide as the map, camera x fixed at centre.
        let cam = camera_center(16.0, 9.0, [1.5, 2.45], 16.0 / 9.0);
        assert!((cam[0] - 8.0).abs() < 1e-4, "cam {cam:?}");
        assert!((cam[1] - 4.5).abs() < 1e-4, "cam {cam:?}");
        // 4:3 window: half_w = 6, cam x follows player within [6, 10].
        let cam = camera_center(16.0, 9.0, [1.5, 2.45], 4.0 / 3.0);
        assert!((cam[0] - 6.0).abs() < 1e-4, "left clamp {cam:?}");
        let cam = camera_center(16.0, 9.0, [15.0, 7.45], 4.0 / 3.0);
        assert!((cam[0] - 10.0).abs() < 1e-4, "right clamp {cam:?}");
        assert!((cam[1] - 4.5).abs() < 1e-4, "y always centred {cam:?}");
        // Mid-map player: camera centres on the player.
        let cam = camera_center(16.0, 9.0, [8.0, 4.5], 4.0 / 3.0);
        assert!((cam[0] - 8.0).abs() < 1e-4 && (cam[1] - 4.5).abs() < 1e-4);
    }

    #[test]
    fn view_mvp_maps_camera_centre_to_ndc_origin_z_zero() {
        // Pins the documented ortho choice: near=-1, far=1 maps the
        // sprite plane z=0 to NDC z=0, camera centre to (0,0).
        let cam = camera_center(16.0, 9.0, [8.0, 4.5], 4.0 / 3.0);
        let mvp = view_mvp(16.0, 9.0, 4.0 / 3.0, cam);
        // The MVP acts on shader-quad local points (-0.5..=0.5); the
        // model component stretches the quad over the 16x9 map.
        // Local (0,0) is the map/camera centre (8, 4.5).
        let centre = mvp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(centre.w > 0.0);
        let ndc = centre.truncate() / centre.w;
        assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4, "centre ndc {ndc}");
        assert!(
            ndc.z.abs() < 1e-4,
            "z=0 plane must map to ndc z=0, got {}",
            ndc.z
        );
        // World x=14 (6 tiles = one half-width at 4:3 right of the
        // centre) is local x = (14-8)/16 = 0.375 -> ndc x=1.
        let right = mvp * Vec4::new(0.375, 0.0, 0.0, 1.0);
        let rn = right.truncate() / right.w;
        assert!((rn.x - 1.0).abs() < 1e-4, "right edge ndc x={}", rn.x);
        // Map bottom-left corner world (0,0) is local (-0.5,-0.5):
        // ndc x=(0-8)/6=-1.333, y=(0-4.5)/4.5=-1.
        let corner = mvp * Vec4::new(-0.5, -0.5, 0.0, 1.0);
        let cn = corner.truncate() / corner.w;
        assert!((cn.y + 1.0).abs() < 1e-4, "bottom ndc y={}", cn.y);
    }

    #[test]
    fn composite_has_tile_sky_goal_and_player_pixels() {
        let map = TileMap::from_ascii(&platformer_2d::LEVEL_ASCII).expect("level parses");
        let rgba = composite_rgba(&map, SPAWN);
        let width = map.width * TILE_PX;
        let height = map.height * TILE_PX;
        assert_eq!(rgba.len(), width * height * 4);
        // Sky at top-left.
        assert_eq!(pixel(&rgba, width, 4, 4), [16, 26, 52, 255]);
        // Solid floor tile interior: tx=0, ty=0 -> bottom-left block.
        let floor_px = pixel(&rgba, width, TILE_PX / 2, height - TILE_PX / 2);
        assert_eq!(floor_px, [122, 88, 56, 255], "floor interior");
        // Goal-zone sky tint at tx=15, ty=8 (top-right, above ledge).
        let goal_px = pixel(&rgba, width, width - TILE_PX / 2, TILE_PX / 2);
        assert_eq!(goal_px, [24, 72, 44, 255], "goal column tint");
        // Player centre: spawn (1.5, 5.0) -> px x=48, from-bottom y=160.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let cy_bottom = (SPAWN[1] * size_to_f32(TILE_PX)) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let cx = (SPAWN[0] * size_to_f32(TILE_PX)) as usize;
        let centre = pixel(&rgba, width, cx, height - 1 - cy_bottom);
        assert_eq!(centre, [242, 244, 248, 255], "player centre is white");
    }
}
