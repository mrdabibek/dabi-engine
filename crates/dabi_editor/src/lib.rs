//! Dabi Studio editor shell logic (top tier, Phase 3 first slice).
//! See `PROGRESS.md` and `docs/adr/0008-editor-stack.md`.
//!
//! What is real in this slice (no placeholder UI):
//! - [`EditorState`]: the clear color actually used by the host's clear
//!   pass, the presented-frame counter, and an adapter-info toggle.
//! - [`draw_editor_ui`]: one central panel with the real adapter summary
//!   (passed in from `dabi_platform`), RGB sliders bound to
//!   [`EditorState::clear_color`], the frame counter, and a working
//!   "Reset clear color" button.
//! - [`run_headless_smoke`]: one real egui frame on a real headless GPU
//!   device (`Renderer::new` → `run_pass` → tessellate → texture upload →
//!   render into an offscreen texture → submitted-work completion).
//!
//! Host contract for [`draw_editor_ui`]: call it from a
//! `Context::run_pass` callback (or between `begin_pass`/`end_pass`),
//! **not** from inside the `Context::run_ui` callback — it uses
//! `Context::root_ui` to show its `CentralPanel`, and `root_ui` panics
//! while the root `Ui` is already borrowed by `run_ui` (egui 0.38,
//! `src/context.rs` `root_ui` docs). `run_pass` is documented in egui
//! 0.38 as "the same as `run_ui`, except the callback is given the
//! `Context`".
//!
//! Explicitly deferred (documented, not stubbed):
//! - **Docking**: no `egui_dock` in v1. The shell proves the
//!   single-window host loop first; docking integration (with its
//!   MIT-only license recorded) is the next slice.
//! - **Busy repaint**: [`draw_editor_ui`] calls `ctx.request_repaint()`
//!   every frame and the windowed host re-requests a redraw after each
//!   presented frame, so the v1 shell repaints continuously (capped by
//!   the surface's `Fifo` present). Repaint-delay routing
//!   (`repaint_delay` → winit) arrives with the docking/viewport slice.
//! - **Esc** remains owned by `dabi_platform` after event forwarding
//!   (see `run_windowed_full`): egui consuming Esc does not stop exit
//!   in this shell.
//! - **Surface format**: the platform picks the first sRGB surface
//!   format and the `egui_wgpu::Renderer` is built with that format
//!   (egui-wgpu's linear-framebuffer path for sRGB formats). This is the
//!   one chosen path for v1 (ADR-0008 decision 4); no second format
//!   policy is inherited accidentally.
//!
//! The windowed runtime path (in `main.rs`) is
//! IMPLEMENTED-UNVERIFIED: it compiles and shares the headless-verified
//! pieces, but no GUI window was launched during development/testing.

#![forbid(unsafe_code)]

/// Default clear color (RGB, linear-ish editor units 0..=1): the same
/// dark blue `dabi_platform`'s clear window uses (0.05 / 0.12 / 0.32).
pub const DEFAULT_CLEAR_COLOR: [f32; 3] = [0.05, 0.12, 0.32];

/// Editor shell state. Pure data + `wgpu` color conversion; the GPU /
/// window objects live in the binary (`main.rs`), not here.
#[derive(Debug, Clone)]
pub struct EditorState {
    /// Clear color components (R, G, B), kept in 0..=1 by
    /// [`Self::clamp_clear_color`] (applied at the end of
    /// [`draw_editor_ui`] and by the hosts after each frame).
    pub clear_color: [f32; 3],
    /// Frames presented so far. Incremented by the host after each
    /// `run_pass` (windowed draw callback / headless smoke), not by
    /// [`draw_editor_ui`] itself, so the label shows the count of
    /// *previously* presented frames.
    pub frame_count: u64,
    /// Whether the adapter summary label is shown.
    pub show_adapter_info: bool,
}

impl Default for EditorState {
    fn default() -> Self {
        Self::new()
    }
}

/// Clamp one color component to 0..=1. `NaN` (e.g. typed into a slider
/// text field) becomes `0.0` — documented behavior, tested below.
/// Infinities clamp to the nearest bound via `f32::clamp`.
fn clamped_component(component: f32) -> f32 {
    if component.is_nan() {
        0.0
    } else {
        component.clamp(0.0, 1.0)
    }
}

impl EditorState {
    /// Fresh state: platform default clear color, no frames yet,
    /// adapter info shown.
    #[must_use]
    pub fn new() -> Self {
        Self {
            clear_color: DEFAULT_CLEAR_COLOR,
            frame_count: 0,
            show_adapter_info: true,
        }
    }

    /// Clamp every clear-color component into 0..=1 (`NaN` → `0.0`).
    pub fn clamp_clear_color(&mut self) {
        for component in &mut self.clear_color {
            *component = clamped_component(*component);
        }
    }

    /// Restore the default clear color (the "Reset clear color"
    /// button calls exactly this).
    pub fn reset_clear_color(&mut self) {
        self.clear_color = DEFAULT_CLEAR_COLOR;
    }

    /// The clear color as a `wgpu::Color` with alpha 1.0. Components
    /// are clamped on a copy (same rule as [`Self::clamp_clear_color`])
    /// so an out-of-range value can never reach the clear pass.
    #[must_use]
    pub fn wgpu_clear_color(&self) -> wgpu::Color {
        wgpu::Color {
            r: f64::from(clamped_component(self.clear_color[0])),
            g: f64::from(clamped_component(self.clear_color[1])),
            b: f64::from(clamped_component(self.clear_color[2])),
            a: 1.0,
        }
    }
}

/// Draw the Phase-3 shell UI for one frame: a single central panel with
/// the heading, the real adapter summary (when
/// [`EditorState::show_adapter_info`]), RGB sliders bound to
/// `state.clear_color`, the frame counter, and the reset button.
/// Calls `ctx.request_repaint()` (busy-repaint v1, see crate docs) and
/// clamps `state.clear_color` before returning.
///
/// Must be called from a `Context::run_pass` callback (see crate docs
/// for the host contract).
pub fn draw_editor_ui(ctx: &egui::Context, state: &mut EditorState, adapter_summary: &str) {
    ctx.request_repaint();
    ctx.root_ui(|ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.heading("Dabi Studio — Phase 3 shell");
            if state.show_adapter_info {
                ui.label(adapter_summary);
            }
            ui.separator();
            ui.add(egui::Slider::new(&mut state.clear_color[0], 0.0..=1.0).text("clear R"));
            ui.add(egui::Slider::new(&mut state.clear_color[1], 0.0..=1.0).text("clear G"));
            ui.add(egui::Slider::new(&mut state.clear_color[2], 0.0..=1.0).text("clear B"));
            state.clamp_clear_color();
            if ui.button("Reset clear color").clicked() {
                state.reset_clear_color();
            }
            ui.label(format!("frame: {}", state.frame_count));
        });
    });
}

/// Apply every pending texture delta before painting (egui-wgpu
/// painter order) and return how many `ImageDelta`s were applied.
/// Iteration order over the delta map does not matter (same
/// expectation upstream's painter carries).
#[allow(clippy::iter_over_hash_type)]
fn apply_texture_deltas(
    renderer: &mut egui_wgpu::Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    delta: &mut egui::TexturesDelta,
) -> usize {
    let mut applied: usize = 0;
    for (id, deltas) in delta.set.drain() {
        for image_delta in &deltas {
            renderer.update_texture(device, queue, id, image_delta);
            applied += 1;
        }
    }
    applied
}

/// Free every texture the delta expired. Must be called only after
/// the frame using them has been submitted (they may be in flight).
#[allow(clippy::iter_over_hash_type)]
fn free_expired_textures(renderer: &mut egui_wgpu::Renderer, delta: &mut egui::TexturesDelta) {
    for id in delta.free.drain() {
        renderer.free_texture(&id);
    }
}

/// Block until the GPU finishes all submitted work. In wgpu 30 the
/// `on_submitted_work_done` callback fires from `Device::poll`, so
/// poll (blocking) after registering it — the same wait loop
/// `dabi_render`'s readback uses.
fn wait_for_gpu_completion(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    queue.on_submitted_work_done(move || {
        done_tx.send(()).ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| format!("render submit: device poll failed: {error:?}"))?;
    done_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .map_err(|error| format!("render submit: timed out waiting for GPU completion: {error}"))
}

/// Run one real egui frame headlessly on a real GPU device and return a
/// one-line summary of the form:
/// `frames=1 shapes=N paint_jobs=M textures_updated=K renderer_ok=true adapter=<summary>`
/// where `shapes` is the clipped-shape count before tessellation,
/// `paint_jobs` the tessellated primitive count, and
/// `textures_updated` the number of `ImageDelta`s applied via
/// `Renderer::update_texture` (the font atlas on frame 1).
///
/// Steps, all real GPU work: request a headless device via
/// `dabi_platform`, build `egui_wgpu::Renderer::new(device,
/// Rgba8UnormSrgb, RendererOptions::default())` (egui-wgpu 0.38 API,
/// `renderer.rs:278`), run one [`draw_editor_ui`] frame through
/// `Context::run_pass` with an 800x600 `RawInput` at time 0, apply the
/// texture deltas, tessellate, `update_buffers`, render into an
/// 800x600 offscreen texture behind a clear pass with the state's
/// clear color, submit, free expired textures, and wait for
/// submitted-work completion.
///
/// Errors are strings prefixed with the failing stage (`adapter: …`,
/// `render submit: …`, …) so callers/tests can distinguish "no GPU on
/// this host" from a real failure.
pub fn run_headless_smoke() -> Result<String, String> {
    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("adapter: {error}"))?;
    let adapter_summary = gpu.report().summary();
    let device = gpu.device();
    let queue = gpu.queue();

    let mut renderer = egui_wgpu::Renderer::new(
        device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        egui_wgpu::RendererOptions::default(),
    );
    let ctx = egui::Context::default();
    let mut state = EditorState::new();

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        time: Some(0.0),
        ..Default::default()
    };
    let output = ctx.run_pass(raw_input, |inner_ctx| {
        draw_editor_ui(inner_ctx, &mut state, &adapter_summary);
    });
    state.frame_count += 1;
    state.clamp_clear_color();

    let egui::FullOutput {
        platform_output: _,
        mut textures_delta,
        shapes,
        pixels_per_point,
        viewport_output: _,
    } = output;
    let shape_count = shapes.len();
    let pixels_per_point = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };

    let textures_updated = apply_texture_deltas(&mut renderer, device, queue, &mut textures_delta);

    let paint_jobs = ctx.tessellate(shapes, pixels_per_point);
    let paint_job_count = paint_jobs.len();
    let screen_descriptor = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [800, 600],
        pixels_per_point,
    };

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi_editor smoke target"),
        size: wgpu::Extent3d {
            width: 800,
            height: 600,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi_editor smoke encoder"),
    });
    let user_command_buffers =
        renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_descriptor);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi_editor smoke pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(state.wgpu_clear_color()),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), &paint_jobs, &screen_descriptor);
    }
    queue.submit(std::iter::chain(
        user_command_buffers,
        std::iter::once(encoder.finish()),
    ));

    free_expired_textures(&mut renderer, &mut textures_delta);
    wait_for_gpu_completion(device, queue)?;

    // `textures_delta` must be fully drained by now (its Drop impl
    // debug-asserts in egui 0.38); drop it explicitly for clarity.
    drop(textures_delta);

    Ok(format!(
        "frames={} shapes={} paint_jobs={} textures_updated={} renderer_ok=true adapter={}",
        state.frame_count, shape_count, paint_job_count, textures_updated, adapter_summary
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_state_uses_platform_clear_color() {
        let state = EditorState::new();
        // Same dark blue as dabi_platform's CLEAR_COLOR (0.05/0.12/0.32).
        assert!((state.clear_color[0] - 0.05).abs() < 1e-6);
        assert!((state.clear_color[1] - 0.12).abs() < 1e-6);
        assert!((state.clear_color[2] - 0.32).abs() < 1e-6);
        assert_eq!(state.frame_count, 0);
        assert!(state.show_adapter_info);
        assert_eq!(EditorState::default().clear_color, DEFAULT_CLEAR_COLOR);
    }

    #[test]
    fn clamp_clear_color_clamps_and_nan_to_zero() {
        let mut state = EditorState::new();
        state.clear_color = [2.0, -1.0, f32::NAN];
        state.clamp_clear_color();
        assert_eq!(state.clear_color, [1.0, 0.0, 0.0]);

        state.clear_color = [f32::INFINITY, f32::NEG_INFINITY, 0.5];
        state.clamp_clear_color();
        assert_eq!(state.clear_color, [1.0, 0.0, 0.5]);

        state.clear_color = [0.25, 0.5, 0.75];
        state.clamp_clear_color();
        assert_eq!(state.clear_color, [0.25, 0.5, 0.75]);
    }

    #[test]
    fn reset_restores_default_clear_color() {
        let mut state = EditorState::new();
        state.clear_color = [0.9, 0.1, 0.0];
        state.reset_clear_color();
        assert_eq!(state.clear_color, DEFAULT_CLEAR_COLOR);
    }

    #[test]
    fn wgpu_clear_color_is_opaque_and_clamped() {
        let mut state = EditorState::new();
        state.clear_color = [2.0, f32::NAN, 0.25];
        let color = state.wgpu_clear_color();
        assert_eq!(
            color,
            wgpu::Color {
                r: 1.0,
                g: 0.0,
                b: 0.25,
                a: 1.0
            }
        );
        // wgpu_clear_color clamps on a copy; the state is untouched.
        assert_eq!(state.clear_color[0], 2.0);
        assert!(state.clear_color[1].is_nan());
    }

    #[test]
    fn draw_editor_ui_runs_without_gpu_and_clamps() {
        // Pure UI pass (no device/window): proves draw_editor_ui
        // executes, produces shapes, and clamps out-of-range state.
        let ctx = egui::Context::default();
        let mut state = EditorState::new();
        state.clear_color = [2.0, -1.0, f32::NAN];
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(inner_ctx, &mut state, "Test Adapter (fake) backend=test");
        });
        // The UI really produced shapes (heading/sliders/labels).
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        // Deltas must be cleared before drop (egui 0.38 Drop assert).
        output.drop_without_applying_deltas();
        // egui's Slider itself sanitizes its value (NaN observed →
        // range max), and draw_editor_ui clamps afterwards; the pure
        // NaN→0.0 rule is pinned by clamp_clear_color_clamps_and_nan_to_zero.
        assert_eq!(state.clear_color[0], 1.0);
        assert_eq!(state.clear_color[1], 0.0);
        assert!(
            (0.0..=1.0).contains(&state.clear_color[2]),
            "B must be in range after the UI pass, got {}",
            state.clear_color[2]
        );
        // The host increments the counter, not the UI function.
        assert_eq!(state.frame_count, 0);
    }

    #[test]
    fn headless_smoke_reports_renderer_ok_or_no_adapter() {
        // Documented GPU-skip semantics (same pattern as the repo's
        // other GPU tests): on a host with a GPU this must be Ok with
        // a real summary; only a missing adapter may produce Err.
        match run_headless_smoke() {
            Ok(summary) => {
                assert!(summary.contains("renderer_ok=true"), "summary: {summary}");
                assert!(summary.contains("frames=1"), "summary: {summary}");
                assert!(summary.contains("shapes="), "summary: {summary}");
                assert!(summary.contains("textures_updated="), "summary: {summary}");
            }
            Err(error) => {
                assert!(
                    error.contains("adapter"),
                    "unexpected smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                );
            }
        }
    }
}
