//! Dabi Studio binary: Phase 3 first editor slice.
//!
//! Modes:
//! - (no args) windowed shell on `dabi_platform::run_windowed_full`
//!   with manually integrated `egui-winit` events + `egui-wgpu`
//!   rendering over the platform clear pass (ADR-0008 Option 1).
//! - `--headless-smoke`: one real egui frame on a headless GPU device
//!   (see `dabi_editor::run_headless_smoke`); prints the summary line
//!   and exits 0 on success, 1 on failure. No window is created.
//! - `--help`: usage. Unknown args exit 2.
//!
//! Runtime status of the windowed path: IMPLEMENTED-UNVERIFIED. It
//! compiles, is clippy-clean, and shares the headless-verified egui /
//! renderer pieces, but no GUI window was launched during
//! development/testing (per task rule); a user-desktop run with a
//! screenshot is the spec §9 proof step, pending authorization.
//!
//! V1 limitations (documented in the lib crate docs): no docking yet
//! (single central panel), busy repaint (the draw callback re-requests
//! a redraw after every presented frame, on top of egui's per-frame
//! `request_repaint`), Esc-to-exit owned by the platform after event
//! forwarding, and only `ViewportCommand::Close` is acted on (all
//! other viewport commands are ignored in v1 — this shell never emits
//! any because it creates no additional viewports).

use std::cell::{Cell, RefCell};
use std::process::ExitCode;
use std::rc::Rc;

use dabi_platform::{DrawContext, PlatformError};
use winit::window::Window;

const USAGE: &str = "usage: dabi_editor [--headless-smoke | --help]";

/// Parsed command-line mode. Pure parsing (`parse_args`) is
/// unit-tested; actually opening a window is not (see crate docs).
#[derive(Debug, PartialEq)]
enum Mode {
    Window,
    HeadlessSmoke,
    Help,
}

fn parse_args(args: &[String]) -> Result<Mode, ()> {
    match args {
        [] => Ok(Mode::Window),
        [only] if only == "--headless-smoke" => Ok(Mode::HeadlessSmoke),
        [only] if only == "--help" || only == "-h" => Ok(Mode::Help),
        _ => Err(()),
    }
}

/// Windowed-host state behind `Rc<RefCell<…>>`: the winit event
/// callback and the draw callback are separate closures on the same
/// thread, and both need mutable access to the egui state/renderer
/// (created lazily on first event / first frame respectively).
struct EditorInner {
    editor: dabi_editor::EditorState,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    renderer: Option<egui_wgpu::Renderer>,
    /// Filled from the first frame's `DrawContext::report`.
    adapter_summary: String,
    viewport_info_initialized: bool,
}

impl EditorInner {
    fn new() -> Self {
        Self {
            editor: dabi_editor::EditorState::new(),
            egui_ctx: egui::Context::default(),
            egui_state: None,
            renderer: None,
            adapter_summary: String::new(),
            viewport_info_initialized: false,
        }
    }

    /// Create the `egui-winit` state on first use (egui-winit 0.38:
    /// `State::new(ctx, viewport_id, &dyn HasDisplayHandle,
    /// native_pixels_per_point, theme, max_texture_side)`).
    /// Single-window shell: the root viewport of the one winit window.
    fn ensure_egui_state(&mut self, window: &Window) {
        if self.egui_state.is_none() {
            self.egui_state = Some(egui_winit::State::new(
                self.egui_ctx.clone(),
                egui::ViewportId::ROOT,
                window,
                Some(window_pixels_per_point(window)),
                window.theme(),
                None,
            ));
        }
    }

    /// Create the `egui-wgpu` renderer on first frame, on the shared
    /// platform device/queue and the surface format (egui-wgpu 0.38:
    /// `Renderer::new(device, format, RendererOptions)`).
    fn ensure_renderer(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.renderer.is_none() {
            self.renderer = Some(egui_wgpu::Renderer::new(
                device,
                format,
                egui_wgpu::RendererOptions::default(),
            ));
        }
    }
}

/// Window scale factor as `f32` pixels-per-point (values are ~1.0-3.0,
/// well inside f32's exact-enough range for a scale factor).
#[allow(clippy::cast_possible_truncation)]
fn window_pixels_per_point(window: &Window) -> f32 {
    window.scale_factor() as f32
}

/// Apply every pending texture delta before painting (order does not
/// matter; same expectation upstream's painter carries).
#[allow(clippy::iter_over_hash_type)]
fn apply_texture_deltas(
    renderer: &mut egui_wgpu::Renderer,
    ctx: &DrawContext,
    delta: &mut egui::TexturesDelta,
) {
    for (id, deltas) in delta.set.drain() {
        for image_delta in &deltas {
            renderer.update_texture(ctx.device, ctx.queue, id, image_delta);
        }
    }
}

/// Free every texture the delta expired. Call only after submitting
/// the frame that may still reference them.
#[allow(clippy::iter_over_hash_type)]
fn free_expired_textures(renderer: &mut egui_wgpu::Renderer, delta: &mut egui::TexturesDelta) {
    for id in delta.free.drain() {
        renderer.free_texture(&id);
    }
}

/// V1 viewport-command handling: `Close` (from any viewport — only
/// ROOT exists in this shell) requests exit; every other command is
/// ignored (this shell never emits any: no extra viewports).
fn viewport_close_requested(
    viewport_output: &egui::OrderedViewportIdMap<egui::ViewportOutput>,
) -> bool {
    viewport_output.values().any(|viewport| {
        viewport
            .commands
            .iter()
            .any(|command| matches!(command, egui::ViewportCommand::Close))
    })
}

/// Encode one frame: upload egui buffers, run the clear pass with
/// `clear_color`, render egui over it in the same pass, submit.
/// (Presenting is the platform's job after the draw callback.)
fn encode_clear_and_egui(
    renderer: &mut egui_wgpu::Renderer,
    ctx: &DrawContext,
    paint_jobs: &[egui::ClippedPrimitive],
    screen_descriptor: &egui_wgpu::ScreenDescriptor,
    clear_color: wgpu::Color,
) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dabi_editor encoder"),
        });
    let user_command_buffers = renderer.update_buffers(
        ctx.device,
        ctx.queue,
        &mut encoder,
        paint_jobs,
        screen_descriptor,
    );
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi_editor clear+egui pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), paint_jobs, screen_descriptor);
    }
    ctx.queue.submit(std::iter::chain(
        user_command_buffers,
        std::iter::once(encoder.finish()),
    ));
}

/// One presented frame: egui pass → clear pass → egui render → submit.
/// Returns `Err` only on internal invariant failure (state/renderer
/// missing right after lazy init), which the platform turns into a
/// loop exit with that error.
fn draw_frame(
    shared: &Rc<RefCell<EditorInner>>,
    ctx: &DrawContext,
    exit_flag: &Cell<bool>,
) -> Result<(), PlatformError> {
    let mut inner = shared.borrow_mut();
    if inner.adapter_summary.is_empty() {
        inner.adapter_summary = ctx.report.summary();
    }
    inner.ensure_egui_state(ctx.window);
    inner.ensure_renderer(ctx.device, ctx.format);

    let EditorInner {
        editor,
        egui_ctx,
        egui_state,
        renderer,
        adapter_summary,
        viewport_info_initialized,
    } = &mut *inner;

    // Refresh viewport info, then take this frame's accumulated input.
    let raw_input = {
        let Some(state) = egui_state.as_mut() else {
            return Err(PlatformError::WindowFailed(
                "egui-winit state missing after init".to_owned(),
            ));
        };
        let is_init = !*viewport_info_initialized;
        let info = state
            .egui_input_mut()
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default();
        egui_winit::update_viewport_info(info, egui_ctx, ctx.window, is_init);
        *viewport_info_initialized = true;
        state.take_egui_input(ctx.window)
    };

    let output = egui_ctx.run_pass(raw_input, |inner_ctx| {
        dabi_editor::draw_editor_ui(inner_ctx, editor, adapter_summary);
    });
    editor.frame_count += 1;
    editor.clamp_clear_color();
    // Read the (possibly just-moved) sliders for this frame's clear.
    let clear_color = editor.wgpu_clear_color();

    let egui::FullOutput {
        platform_output,
        mut textures_delta,
        shapes,
        pixels_per_point,
        viewport_output,
    } = output;

    let close_requested = viewport_close_requested(&viewport_output);

    // Cursor / clipboard / IME application for this frame's output.
    if let Some(state) = egui_state.as_mut() {
        state.handle_platform_output(ctx.window, platform_output);
    }

    let Some(renderer) = renderer.as_mut() else {
        return Err(PlatformError::WindowFailed(
            "egui-wgpu renderer missing after init".to_owned(),
        ));
    };

    let pixels_per_point = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        window_pixels_per_point(ctx.window)
    };

    apply_texture_deltas(renderer, ctx, &mut textures_delta);

    let paint_jobs = egui_ctx.tessellate(shapes, pixels_per_point);
    let screen_descriptor = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [ctx.width, ctx.height],
        pixels_per_point,
    };

    encode_clear_and_egui(renderer, ctx, &paint_jobs, &screen_descriptor, clear_color);

    free_expired_textures(renderer, &mut textures_delta);

    // Busy repaint (v1): keep redrawing; the Fifo present paces it.
    ctx.window.request_redraw();

    if close_requested {
        exit_flag.set(true);
    }
    Ok(())
}

/// Windowed shell. Event forwarding happens before platform handling
/// (platform docs): egui-winit sees every event first; Esc/close exit
/// stays platform-owned afterwards.
fn run_window() -> Result<(), String> {
    let shared = Rc::new(RefCell::new(EditorInner::new()));
    let exit_flag = Rc::new(Cell::new(false));

    let events_shared = Rc::clone(&shared);
    let draw_shared = Rc::clone(&shared);
    let draw_exit_flag = Rc::clone(&exit_flag);

    dabi_platform::run_windowed_full(
        "Dabi Studio — Phase 3 shell",
        move |ctx: &DrawContext| draw_frame(&draw_shared, ctx, &draw_exit_flag),
        move |event: &winit::event::WindowEvent, window: &Window| {
            let mut inner = events_shared.borrow_mut();
            inner.ensure_egui_state(window);
            if let Some(state) = inner.egui_state.as_mut() {
                let response = state.on_window_event(window, event);
                if response.repaint {
                    window.request_redraw();
                }
            }
        },
        &exit_flag,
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
            ExitCode::SUCCESS
        }
        Ok(Mode::HeadlessSmoke) => match dabi_editor::run_headless_smoke() {
            Ok(summary) => {
                println!("headless-smoke: {summary}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("headless-smoke: {error}");
                ExitCode::FAILURE
            }
        },
        Ok(Mode::Window) => match run_window() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("dabi_editor: {error}");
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
    fn parse_args_modes() {
        assert_eq!(parse_args(&[]), Ok(Mode::Window));
        assert_eq!(
            parse_args(&args(&["--headless-smoke"])),
            Ok(Mode::HeadlessSmoke)
        );
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(Mode::Help));
    }

    #[test]
    fn parse_args_rejects_unknown() {
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--window"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless-smoke", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["file.glb"])), Err(()));
    }
}
