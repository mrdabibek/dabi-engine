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
//! # Batched GPU tile drawing (v1)
//!
//! The window view draws every solid tile plus the player as
//! individual sprites through `dabi_render`'s batched API
//! ([`SpriteRenderer::draw_sprites`]: one `LoadOp::Clear` pass, one
//! draw per [`SpriteDraw`]), using two tiny generated 8x8 textures
//! uploaded once at startup ([`tile_texture_rgba`] /
//! [`player_texture_rgba`] — no asset files, no per-frame upload).
//! Per frame the draw list is rebuilt as pure data
//! ([`build_draw_items`]: one item per solid tile — the topmost
//! tiles of the goal columns are gold-tinted — plus the player at
//! its true AABB size) and converted to `SpriteDraw`s under the
//! camera MVP ([`build_draws`]); both `Vec`s allocate once per
//! frame in v1 (documented in the README). The camera math is in
//! [`camera_center`] / [`camera_mvp`].

use std::cell::{Cell, RefCell};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use dabi_input::InputState;
use dabi_math::{Mat4, Transform2, Vec2, Vec3};
use dabi_render::{SpriteDraw, SpriteRenderer, SpriteTexture, sprite_mvp};
use platformer_2d::{FIXED_DT, GOAL_X, PLAYER_HALF, Sim, TileMap, default_map, demo_sim};

/// Side length (pixels) of the generated tile/player textures.
const TEX_PX: usize = 8;
/// Full-texture UV rect `[offset_x, offset_y, size_x, size_y]`.
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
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

/// Camera matrix (`projection * view`) for the windowed sprite
/// draws: `ortho * T(-camera)`, mapping world tile coordinates to
/// NDC. Each sprite's model matrix is composed on top of this by
/// the caller (see [`build_draws`]: `camera_mvp * sprite_mvp(..)`).
///
/// Z convention (documented choice): `dabi_math::orthographic_rh`
/// is glam's OpenGL-style RH ortho expecting positive near/far
/// distances with view-space `-Z` forward, mapping `-near -> -1`
/// and `-far -> +1`. The sprite quad lives at `z = 0`, which no
/// positive near/far pair brackets symmetrically, so this sample
/// passes `near = -1, far = 1`: the matrix is still the standard
/// ortho form and maps `z = 0` to NDC `z = 0` (there is no depth
/// attachment, so only x/y clipping matters). Pinned by test.
fn camera_mvp(map_h: f32, aspect: f32, cam: [f32; 2]) -> Mat4 {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let half_h = VIEW_HALF_HEIGHT.min(map_h * 0.5);
    let half_w = half_h * aspect;
    let proj = dabi_math::orthographic_rh(-half_w, half_w, -half_h, half_h, -1.0, 1.0);
    let view = Mat4::from_translation(Vec3::new(-cam[0], -cam[1], 0.0));
    proj * view
}

/// Write one texel of a generated (top-row-first) RGBA texture;
/// silently ignored when out of bounds, so the generators can index
/// loosely. Image row 0 is the TOP row (texture `v = 0`).
fn put_texel(rgba: &mut [u8], width: usize, x: usize, y_top: usize, color: [u8; 4]) {
    let Some(slot) = rgba.get_mut((y_top * width + x) * 4..(y_top * width + x) * 4 + 4) else {
        return;
    };
    slot.copy_from_slice(&color);
}

/// The 8x8 tile texture, generated in code (no asset files):
/// brown interior, bright top edge (row 0, the quad's +Y edge) and
/// a darker border on the other three edges. Tight-packed RGBA8,
/// row 0 = top. Pure — unit-tested below.
fn tile_texture_rgba() -> Vec<u8> {
    let mut rgba = vec![0_u8; TEX_PX * TEX_PX * 4];
    for y in 0..TEX_PX {
        for x in 0..TEX_PX {
            let color = if y == 0 {
                [168, 128, 84, 255]
            } else if x == 0 || x == TEX_PX - 1 || y == TEX_PX - 1 {
                [74, 52, 34, 255]
            } else {
                [122, 88, 56, 255]
            };
            put_texel(&mut rgba, TEX_PX, x, y, color);
        }
    }
    rgba
}

/// The 8x8 player texture, generated in code (no asset files):
/// bright yellow fill, dark border, two dark eyes (row 2) and a
/// small dark mouth (row 5). Tight-packed RGBA8, row 0 = top.
/// Pure — unit-tested below.
fn player_texture_rgba() -> Vec<u8> {
    let mut rgba = vec![0_u8; TEX_PX * TEX_PX * 4];
    for y in 0..TEX_PX {
        for x in 0..TEX_PX {
            let border = x == 0 || x == TEX_PX - 1 || y == 0 || y == TEX_PX - 1;
            let eye = y == 2 && (x == 2 || x == 5);
            let mouth = y == 5 && (x == 3 || x == 4);
            let color = if border || eye || mouth {
                [30, 32, 40, 255]
            } else {
                [250, 215, 64, 255]
            };
            put_texel(&mut rgba, TEX_PX, x, y, color);
        }
    }
    rgba
}

/// Which generated texture a [`DrawItem`] samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrawKind {
    /// A solid map tile (unit quad at the tile centre).
    Tile,
    /// The player (quad sized to the true AABB at the player centre).
    Player,
}

/// Pure per-sprite data for one frame's batched draw: world centre
/// `translation` and quad `scale` (tile units) plus `tint`. This is
/// deliberately GPU-free (no texture handles, no matrices) so the
/// draw-list building is unit-tested without a device;
/// [`build_draws`] turns items into [`SpriteDraw`]s.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DrawItem {
    kind: DrawKind,
    translation: [f32; 2],
    scale: [f32; 2],
    tint: [f32; 4],
}

/// Untinted tile tint (texture colours show verbatim).
const TILE_TINT: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Gold tint for the goal tiles (topmost solid tile of each goal
/// column, `tx >= floor(GOAL_X)`): multiplies the brown tile
/// texture toward gold in linear space.
const GOAL_TINT: [f32; 4] = [1.0, 0.84, 0.25, 1.0];
/// Untinted player tint.
const PLAYER_TINT: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// Build one frame's pure draw list: one [`DrawKind::Tile`] item per
/// solid map tile (all tiles, v1 — 16x9 at most) at the tile centre
/// with unit scale, gold-tinted ([`GOAL_TINT`]) when the tile is the
/// topmost solid tile of a goal column (`tx >= floor(GOAL_X)` — the
/// top platform tiles of the goal ledge), followed by one
/// [`DrawKind::Player`] item at `player_pos` (the player centre)
/// scaled to the true AABB size (`2 * PLAYER_HALF` = 0.6 x 0.9).
/// Pure — unit-tested below.
fn build_draw_items(map: &TileMap, player_pos: [f32; 2]) -> Vec<DrawItem> {
    let goal_min_tx = floor_to_i32(GOAL_X);
    // Topmost solid ty per column (only goal columns are consulted
    // below; indexed by tx, -1 = no solid tile in that column).
    let mut top_ty = vec![-1_i32; map.width];
    for ty_usize in 0..map.height {
        let ty = i32::try_from(ty_usize).unwrap_or(i32::MAX);
        for (tx_usize, top) in top_ty.iter_mut().enumerate() {
            let tx = i32::try_from(tx_usize).unwrap_or(i32::MAX);
            if tx >= goal_min_tx && map.is_solid(tx, ty) {
                *top = ty;
            }
        }
    }

    let solid_count = map.solid.iter().filter(|&&solid| solid).count();
    let mut items = Vec::with_capacity(solid_count + 1);
    for ty_usize in 0..map.height {
        for tx_usize in 0..map.width {
            let tx = i32::try_from(tx_usize).unwrap_or(i32::MAX);
            let ty = i32::try_from(ty_usize).unwrap_or(i32::MAX);
            if !map.is_solid(tx, ty) {
                continue;
            }
            let is_goal_top = tx >= goal_min_tx && top_ty.get(tx_usize) == Some(&ty);
            items.push(DrawItem {
                kind: DrawKind::Tile,
                translation: [size_to_f32(tx_usize) + 0.5, size_to_f32(ty_usize) + 0.5],
                scale: [1.0, 1.0],
                tint: if is_goal_top { GOAL_TINT } else { TILE_TINT },
            });
        }
    }
    items.push(DrawItem {
        kind: DrawKind::Player,
        translation: player_pos,
        scale: [PLAYER_HALF[0] * 2.0, PLAYER_HALF[1] * 2.0],
        tint: PLAYER_TINT,
    });
    items
}

/// Turn pure [`DrawItem`]s into one frame's [`SpriteDraw`]s: each
/// item's model is [`sprite_mvp`] of its translation/scale and its
/// `mvp` is `cam_mvp * model`; the texture is selected by
/// [`DrawItem::kind`]. The returned `Vec` allocates once per frame
/// (documented v1 cost). Caller order is preserved, so the player
/// (last item) draws on top of the tiles.
fn build_draws<'a>(
    items: &[DrawItem],
    tile_texture: &'a SpriteTexture,
    player_texture: &'a SpriteTexture,
    cam_mvp: Mat4,
) -> Vec<SpriteDraw<'a>> {
    items
        .iter()
        .map(|item| {
            let texture = match item.kind {
                DrawKind::Tile => tile_texture,
                DrawKind::Player => player_texture,
            };
            let model = sprite_mvp(&Transform2 {
                translation: Vec2::new(item.translation[0], item.translation[1]),
                rotation: 0.0,
                scale: Vec2::new(item.scale[0], item.scale[1]),
            });
            SpriteDraw {
                texture,
                mvp: cam_mvp * model,
                tint: item.tint,
                uv_rect: FULL_UV,
            }
        })
        .collect()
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
    /// Persistent generated tile texture (uploaded once, first frame).
    tile_texture: Option<SpriteTexture>,
    /// Persistent generated player texture (uploaded once, first frame).
    player_texture: Option<SpriteTexture>,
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

/// Uploads the generated 8x8 texture from `generate` into `slot`
/// when empty (first frame only; no-op afterwards, so the window
/// loop uploads its persistent tile/player textures exactly once).
fn ensure_generated_texture(
    slot: &mut Option<SpriteTexture>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    generate: fn() -> Vec<u8>,
) -> Result<(), dabi_platform::PlatformError> {
    if slot.is_some() {
        return Ok(());
    }
    let tex_px = u32::try_from(TEX_PX).unwrap_or(u32::MAX);
    let rgba = generate();
    *slot = Some(
        SpriteTexture::from_rgba8(device, queue, tex_px, tex_px, &rgba).map_err(|e| {
            dabi_platform::PlatformError::SurfaceCreateFailed(format!("{label} texture: {e}"))
        })?,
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
        tile_texture: None,
        player_texture: None,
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
                tile_texture,
                player_texture,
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
            let cam_mvp = camera_mvp(map_h, aspect, cam);

            let renderer = renderer.get_or_insert_with(|| {
                SpriteRenderer::new_for_format(ctx.device, ctx.queue, ctx.format)
            });
            // Persistent generated textures: uploaded once on the
            // first frame, never per frame (deterministic 8x8 RGBA
            // built in code; see crate docs).
            ensure_generated_texture(
                tile_texture,
                ctx.device,
                ctx.queue,
                "tile",
                tile_texture_rgba,
            )?;
            ensure_generated_texture(
                player_texture,
                ctx.device,
                ctx.queue,
                "player",
                player_texture_rgba,
            )?;
            let (Some(tile_texture_ref), Some(player_texture_ref)) =
                (tile_texture.as_ref(), player_texture.as_ref())
            else {
                return Err(dabi_platform::PlatformError::SurfaceCreateFailed(
                    "persistent sprite textures missing".to_owned(),
                ));
            };

            // One batched pass per frame: all solid tiles + player
            // as individual GPU sprite draws (goal tiles gold-tinted
            // via tint). The items/draws Vecs allocate once per
            // frame in v1 (documented; see crate docs).
            let items = build_draw_items(&sim.map, sim.player.pos);
            let draws = build_draws(&items, tile_texture_ref, player_texture_ref, cam_mvp);
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("platformer_2d encoder"),
                });
            renderer
                .draw_sprites(&mut encoder, ctx.view, &draws)
                .map_err(|e| {
                    dabi_platform::PlatformError::SurfaceCreateFailed(format!("draw_sprites: {e}"))
                })?;
            ctx.queue.submit(std::iter::once(encoder.finish()));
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
    use super::{
        DrawKind, GOAL_TINT, Mode, TEX_PX, TILE_TINT, build_draw_items, camera_center, camera_mvp,
        parse_args, player_texture_rgba, tile_texture_rgba,
    };
    use dabi_math::Vec4;
    use platformer_2d::{LEVEL_ASCII, SPAWN, TileMap};

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn pixel(rgba: &[u8], width: usize, x: usize, y_top: usize) -> [u8; 4] {
        let i = (y_top * width + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    }

    /// Component-wise approximate equality for `[f32; 2]` values
    /// (clippy `float_cmp` forbids `==` on float arrays).
    fn near2(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6
    }

    /// Component-wise approximate equality for `[f32; 4]` values.
    fn near4(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| (*x - y).abs() < 1e-6)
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
    fn camera_mvp_maps_camera_centre_to_ndc_origin_z_zero() {
        // Pins the documented ortho choice: near=-1, far=1 maps the
        // sprite plane z=0 to NDC z=0, camera centre to (0,0). The
        // camera MVP acts on WORLD points (per-sprite models are
        // composed by `build_draws`).
        let cam = camera_center(16.0, 9.0, [8.0, 4.5], 4.0 / 3.0);
        let mvp = camera_mvp(9.0, 4.0 / 3.0, cam);
        // World (8, 4.5) is the camera centre -> NDC origin, z=0.
        let centre = mvp * Vec4::new(8.0, 4.5, 0.0, 1.0);
        assert!(centre.w > 0.0);
        let ndc = centre.truncate() / centre.w;
        assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4, "centre ndc {ndc}");
        assert!(
            ndc.z.abs() < 1e-4,
            "z=0 plane must map to ndc z=0, got {}",
            ndc.z
        );
        // World x=14 (6 tiles = one half-width at 4:3 right of the
        // centre) -> ndc x=1.
        let right = mvp * Vec4::new(14.0, 4.5, 0.0, 1.0);
        let rn = right.truncate() / right.w;
        assert!((rn.x - 1.0).abs() < 1e-4, "right edge ndc x={}", rn.x);
        // Map bottom-left corner world (0,0):
        // ndc x=(0-8)/6=-1.333, y=(0-4.5)/4.5=-1.
        let corner = mvp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let cn = corner.truncate() / corner.w;
        assert!((cn.y + 1.0).abs() < 1e-4, "bottom ndc y={}", cn.y);
        assert!(
            (cn.x + 8.0 / 6.0).abs() < 1e-4,
            "left ndc x={} want -1.333",
            cn.x
        );
    }

    #[test]
    fn tile_texture_has_highlight_border_and_interior() {
        let rgba = tile_texture_rgba();
        assert_eq!(rgba.len(), TEX_PX * TEX_PX * 4);
        // Row 0 (top edge): bright highlight.
        assert_eq!(pixel(&rgba, TEX_PX, 4, 0), [168, 128, 84, 255]);
        // Interior brown.
        assert_eq!(pixel(&rgba, TEX_PX, 4, 4), [122, 88, 56, 255]);
        // Dark border on left/right/bottom edges.
        assert_eq!(pixel(&rgba, TEX_PX, 0, 4), [74, 52, 34, 255]);
        assert_eq!(pixel(&rgba, TEX_PX, 7, 4), [74, 52, 34, 255]);
        assert_eq!(pixel(&rgba, TEX_PX, 4, 7), [74, 52, 34, 255]);
    }

    #[test]
    fn player_texture_has_face_on_bright_fill() {
        let rgba = player_texture_rgba();
        assert_eq!(rgba.len(), TEX_PX * TEX_PX * 4);
        // Bright fill away from the face features.
        assert_eq!(pixel(&rgba, TEX_PX, 4, 4), [250, 215, 64, 255]);
        // Dark eyes (row 2, x=2 and x=5) and mouth (row 5, x=3..=4).
        assert_eq!(pixel(&rgba, TEX_PX, 2, 2), [30, 32, 40, 255], "left eye");
        assert_eq!(pixel(&rgba, TEX_PX, 5, 2), [30, 32, 40, 255], "right eye");
        assert_eq!(pixel(&rgba, TEX_PX, 3, 5), [30, 32, 40, 255], "mouth");
        // Dark border.
        assert_eq!(pixel(&rgba, TEX_PX, 0, 0), [30, 32, 40, 255]);
    }

    #[test]
    fn build_draw_items_covers_solid_tiles_goal_and_player() {
        let map = TileMap::from_ascii(&LEVEL_ASCII).expect("level parses");
        let items = build_draw_items(&map, SPAWN);
        let solid_count = map.solid.iter().filter(|&&solid| solid).count();
        assert_eq!(
            items.len(),
            solid_count + 1,
            "one item per solid tile plus the player"
        );
        // Exactly one player item, last (drawn on top), at the spawn
        // centre with the true AABB scale (0.6 x 0.9).
        let players: Vec<_> = items
            .iter()
            .filter(|item| item.kind == DrawKind::Player)
            .collect();
        assert_eq!(players.len(), 1, "exactly one player draw");
        let player = items.last().expect("non-empty draw list");
        assert_eq!(player.kind, DrawKind::Player, "player draws last (on top)");
        assert!(near2(player.translation, SPAWN), "player at spawn");
        assert!(
            (player.scale[0] - 0.6).abs() < 1e-6 && (player.scale[1] - 0.9).abs() < 1e-6,
            "player scale {} want true AABB (0.6, 0.9)",
            player.scale[0]
        );
        // Tile items: unit scale at tile centres. Floor tile (0,0)
        // centre (0.5, 0.5) present and untinted.
        let tiles: Vec<_> = items
            .iter()
            .filter(|item| item.kind == DrawKind::Tile)
            .collect();
        assert_eq!(tiles.len(), solid_count);
        assert!(
            tiles.iter().any(|item| near2(item.translation, [0.5, 0.5])
                && near2(item.scale, [1.0, 1.0])
                && near4(item.tint, TILE_TINT)),
            "floor tile (0,0) must be one untinted unit draw at (0.5, 0.5)"
        );
        // Goal tint: exactly the topmost tiles of the goal columns
        // (tx=14 and tx=15 on the ty=6 ledge) are gold; the floor
        // tile under tx=15 is NOT (it is not the column top).
        let gold: Vec<_> = tiles
            .iter()
            .filter(|item| near4(item.tint, GOAL_TINT))
            .collect();
        assert_eq!(gold.len(), 2, "only the two goal-column top tiles are gold");
        assert!(
            gold.iter().any(|item| near2(item.translation, [14.5, 6.5]))
                && gold.iter().any(|item| near2(item.translation, [15.5, 6.5])),
            "gold tiles must be the (14,6)/(15,6) ledge tops, got {:?}",
            gold.iter().map(|item| item.translation).collect::<Vec<_>>()
        );
        assert!(
            tiles
                .iter()
                .any(|item| near2(item.translation, [15.5, 0.5]) && near4(item.tint, TILE_TINT)),
            "floor tile (15,0) under the ledge must stay untinted"
        );
    }
}
