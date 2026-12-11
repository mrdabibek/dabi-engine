//! Dabi Studio editor shell logic (top tier, Phase 3 first slice).
//! See `PROGRESS.md` and `docs/adr/0008-editor-stack.md`.
//!
//! What is real in this slice (no placeholder UI):
//! - [`EditorState`]: the clear color actually used by the host's clear
//!   pass, the presented-frame counter, an adapter-info toggle, the
//!   viewport orbit angles (`yaw`/`pitch`), and an optional model-load
//!   error shown in the UI.
//! - [`draw_editor_ui`]: one `egui_dock` dock area (see
//!   [`initial_dock_state`]) with two real tabs — **Viewport** (the
//!   rendered mesh image with drag-to-orbit when the host supplies a
//!   viewport texture id, otherwise an "unavailable" label, plus any
//!   model-load error) and **Inspector** (the heading, the real adapter
//!   summary passed in from `dabi_platform`, RGB sliders bound to
//!   [`EditorState::clear_color`], the frame counter, and a working
//!   "Reset clear color" button). See [`apply_orbit_drag`] /
//!   [`orbit_mvp`] for the viewport orbit.
//! - [`load_model`]: GLB-only v1 model loading (other formats arrive
//!   worker-converted to GLB; see `dabi_import_worker`) returning the
//!   first mesh plus its material base color.
//! - [`run_headless_smoke`]: one real egui frame on a real headless GPU
//!   device (`Renderer::new` → `run_pass` → tessellate → texture upload →
//!   render into an offscreen texture → submitted-work completion).
//!
//! Host contract for [`draw_editor_ui`]: call it from a
//! `Context::run_pass` callback (or between `begin_pass`/`end_pass`),
//! **not** from inside the `Context::run_ui` callback — it uses
//! `Context::root_ui` to host its `DockArea` (`DockArea::show_inside`
//! needs a `Ui` filling the window), and `root_ui` panics while the
//! root `Ui` is already borrowed by `run_ui` (egui 0.38,
//! `src/context.rs` `root_ui` docs). `run_pass` is documented in egui
//! 0.38 as "the same as `run_ui`, except the callback is given the
//! `Context`".
//!
//! Explicitly deferred (documented, not stubbed):
//! - **Viewport size/orbit**: the windowed viewport texture is a
//!   fixed 640x480 (displayed at 480x360) re-rendered only when the
//!   orbit angles change (per-change cost: new texture + pipeline via
//!   `dabi_render::draw_mesh` + egui texture registration — see
//!   `main.rs`); orbiting is drag-only in v1 (no wheel zoom/pan).
//! - **Docking (real, in-memory only)**: [`EditorState::dock_state`]
//!   starts as [`initial_dock_state`] — Viewport and Inspector as tabs
//!   of one leaf (Viewport active first); users can drag/split/undock
//!   tabs via `egui_dock` 0.23 (its MIT-only license is recorded in
//!   ADR-0008). The layout is **not persisted**: a restart returns to
//!   the initial state. Closing a tab removes it from the dock state
//!   (`TabViewer::on_close` → `Close`, the `egui_dock` 0.23 name for the
//!   close hook) and there is **no reopen UI in v1** — a closed tab
//!   stays closed until restart. The former central-panel heading now
//!   lives at the top of the Inspector tab.
//! - **Busy repaint**: [`draw_editor_ui`] calls `ctx.request_repaint()`
//!   every frame and the windowed host re-requests a redraw after each
//!   presented frame, so the v1 shell repaints continuously (capped by
//!   the surface's `Fifo` present). Repaint-delay routing
//!   (`repaint_delay` → winit) is deferred to a later slice.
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

use std::path::Path;

use dabi_asset_types::MeshData;
use dabi_math::{EulerRot, Mat4, Quat, Vec3};

/// Default viewport orbit yaw (radians), matching the sample fit
/// rotation's Y angle (`samples/asset_gallery` `fit_mvp`).
pub const DEFAULT_YAW: f32 = 0.7;
/// Default viewport orbit pitch (radians), matching the sample fit
/// rotation's X angle (`samples/asset_gallery` `fit_mvp`).
pub const DEFAULT_PITCH: f32 = 0.5;
/// Pitch clamp bound for [`apply_orbit_drag`] (radians, ~80°).
pub const PITCH_LIMIT: f32 = 1.4;

/// Default clear color (RGB, linear-ish editor units 0..=1): the same
/// dark blue `dabi_platform`'s clear window uses (0.05 / 0.12 / 0.32).
pub const DEFAULT_CLEAR_COLOR: [f32; 3] = [0.05, 0.12, 0.32];

/// Dock tab identity for the Phase-3 shell. A plain enum (not UI
/// state): `egui_dock` stores these values in its `DockState` tree and
/// [`EditorViewer`] renders content by matching on them. `Hash` is
/// needed for `egui::Id::unique(tab)` in the `TabViewer::id` impl,
/// `Clone` for `DockState`'s derived `Clone`, and `PartialEq` for
/// tab lookup APIs such as `DockState::find_tab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditorTab {
    /// Mesh viewport (image + drag orbit, or unavailable label).
    Viewport,
    /// Heading, adapter summary, clear-color sliders, frame counter.
    Inspector,
}

/// Fresh dock layout: both tabs in the main surface's root leaf, in
/// the order `[Viewport, Inspector]`. `egui_dock`'s `Tree::new` makes
/// tab index 0 active, so the Viewport content shows first and the
/// Inspector is one tab click (or drag/split) away. In-memory only:
/// nothing persists this layout across restarts (v1 documented
/// limitation, see crate docs).
#[must_use]
pub fn initial_dock_state() -> egui_dock::DockState<EditorTab> {
    egui_dock::DockState::new(vec![EditorTab::Viewport, EditorTab::Inspector])
}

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
    /// Viewport orbit yaw in radians (YXZ Y angle), default
    /// [`DEFAULT_YAW`]. Kept in `[-π, π)` by [`apply_orbit_drag`].
    pub yaw: f32,
    /// Viewport orbit pitch in radians (YXZ X angle), default
    /// [`DEFAULT_PITCH`]. Kept in `[-1.4, 1.4]` by [`apply_orbit_drag`].
    pub pitch: f32,
    /// Model-load failure text, shown in the UI when the host set it
    /// (windowed host sets it when `load_model` fails). `None` when
    /// the model loaded (or in headless contexts without a model).
    pub load_error: Option<String>,
    /// Dock layout (tabs/splits/windows), mutated by `egui_dock` while
    /// [`draw_editor_ui`] runs. Starts as [`initial_dock_state`]; a
    /// tab the user closes is removed here and cannot be reopened in
    /// v1 (no reopen UI; restart restores both tabs).
    pub dock_state: egui_dock::DockState<EditorTab>,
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
    /// adapter info shown, default orbit angles, no load error.
    #[must_use]
    pub fn new() -> Self {
        Self {
            clear_color: DEFAULT_CLEAR_COLOR,
            frame_count: 0,
            show_adapter_info: true,
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            load_error: None,
            dock_state: initial_dock_state(),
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

/// Apply a drag delta (egui points) to the viewport orbit angles.
///
/// `yaw += dx * 0.01`, wrapped into `[-π, π)` via
/// `rem_euclid(2π)` after a `+π` shift (so `+π` maps to the equivalent
/// `-π`; both are in the documented range). `pitch` becomes
/// `(pitch + dy * 0.01)` clamped to `[-1.4, 1.4]` ([`PITCH_LIMIT`]).
/// Pure: no GPU/UI access; unit-tested for clamp bounds and yaw wrap.
pub fn apply_orbit_drag(state: &mut EditorState, dx: f32, dy: f32) {
    let two_pi = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    state.yaw = (state.yaw + dx * 0.01 + pi).rem_euclid(two_pi) - pi;
    state.pitch = (state.pitch + dy * 0.01).clamp(-PITCH_LIMIT, PITCH_LIMIT);
}

/// Fit `mesh` into view for the given orbit angles, mirroring the
/// sample `fit_mvp` formula (`samples/asset_gallery`): centre the
/// mesh bounds at the origin, scale the largest extent (floored at
/// `1e-6`) to `1.4`, rotate YXZ `(yaw, pitch, 0)`, then place it in
/// front of a perspective camera (`view` translates `z` by `-2.4`;
/// `perspective_rh` 45° vertical FOV, near `0.1`, far `10.0`).
///
/// `aspect` is width/height and must be positive/finite (callers pass
/// `1.0` for square targets or `width/height` for the viewport).
#[must_use]
pub fn orbit_mvp(mesh: &MeshData, yaw: f32, pitch: f32, aspect: f32) -> Mat4 {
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

/// A model loaded for the viewport: its first canonical mesh plus the
/// base color to draw it with.
#[derive(Debug, Clone)]
pub struct LoadedModel {
    /// First mesh of the imported scene.
    pub mesh: MeshData,
    /// Base color factor resolved from the mesh's material (see
    /// [`load_model`]).
    pub base_color: [f32; 4],
}

/// Load `path` as a GLB model for the viewport (v1: GLB only; other
/// formats are expected to arrive as worker-converted GLB via
/// `dabi_import_worker`).
///
/// Reads the file, imports it with [`dabi_import::import_glb`], and
/// returns the first mesh. The base color is resolved from that
/// mesh's material binding: `mesh.material` indexes the scene's
/// materials, and that material's `base_color_factor` is used; when
/// the mesh has no material or the index is out of range, the
/// documented fallback is opaque white `[1.0, 1.0, 1.0, 1.0]`.
///
/// Errors are strings: `read <path>: …` for I/O failures,
/// `import <path>: …` for import failures, and exactly `"no meshes"`
/// when the import produced no mesh.
pub fn load_model(path: &Path) -> Result<LoadedModel, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let outcome = dabi_import::import_glb(&bytes)
        .map_err(|error| format!("import {}: {error}", path.display()))?;
    let mesh = outcome
        .scene
        .meshes
        .first()
        .ok_or_else(|| "no meshes".to_owned())?;
    let base_color = mesh
        .material
        .and_then(|index| outcome.scene.materials.get(index))
        .map_or([1.0, 1.0, 1.0, 1.0], |material| material.base_color_factor);
    Ok(LoadedModel {
        mesh: mesh.clone(),
        base_color,
    })
}

/// Per-frame viewer handed to `egui_dock`: tab content mutates
/// [`Self::state`] while the dock layout itself lives in
/// [`EditorState::dock_state`] (see [`draw_editor_ui`] for how the
/// overlapping borrows are resolved). Built fresh each frame inside
/// [`draw_editor_ui`]; `adapter_summary` is cloned from the host's
/// `&str` parameter per frame (acceptable v1 cost: one short string).
pub struct EditorViewer<'a> {
    /// Editor state mutated by tab content (sliders, orbit, reset).
    pub state: &'a mut EditorState,
    /// Real adapter summary from `dabi_platform`'s report, owned for
    /// the frame (see type docs).
    pub adapter_summary: String,
    /// Registered viewport texture, when the host has one.
    pub viewport_texture: Option<egui::TextureId>,
}

impl egui_dock::TabViewer for EditorViewer<'_> {
    type Tab = EditorTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        // `Id::unique` is egui 0.38's non-deprecated replacement for
        // `Id::new` (deterministic hash of the source, stable across
        // frames for the same tab).
        egui::Id::unique(*tab)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        match *tab {
            EditorTab::Viewport => "Viewport".into(),
            EditorTab::Inspector => "Inspector".into(),
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match *tab {
            EditorTab::Viewport => {
                if let Some(error) = &self.state.load_error {
                    ui.label(egui::RichText::new(error.clone()).color(egui::Color32::RED));
                }
                match self.viewport_texture {
                    Some(id) => {
                        let response = ui.add(
                            egui::Image::new((id, egui::vec2(480.0, 360.0)))
                                .sense(egui::Sense::drag()),
                        );
                        let delta = response.drag_delta();
                        if delta != egui::Vec2::ZERO {
                            apply_orbit_drag(self.state, delta.x, delta.y);
                        }
                    }
                    None => {
                        ui.label("Viewport texture unavailable");
                    }
                }
            }
            EditorTab::Inspector => {
                ui.heading("Dabi Studio — Phase 3 shell");
                if self.state.show_adapter_info {
                    ui.label(self.adapter_summary.as_str());
                }
                ui.separator();
                ui.add(
                    egui::Slider::new(&mut self.state.clear_color[0], 0.0..=1.0).text("clear R"),
                );
                ui.add(
                    egui::Slider::new(&mut self.state.clear_color[1], 0.0..=1.0).text("clear G"),
                );
                ui.add(
                    egui::Slider::new(&mut self.state.clear_color[2], 0.0..=1.0).text("clear B"),
                );
                self.state.clamp_clear_color();
                if ui.button("Reset clear color").clicked() {
                    self.state.reset_clear_color();
                }
                ui.label(format!("frame: {}", self.state.frame_count));
            }
        }
    }

    /// `egui_dock` 0.23's close hook (there is no `clear()` method in
    /// this version's `TabViewer` trait — source
    /// `widgets/tab_viewer.rs`): accept the close, so the tab is
    /// removed from the dock state. No state cleanup is needed (tab
    /// content is stateless views over [`EditorViewer::state`]), and
    /// no reopen UI exists in v1 (crate-docs limitation).
    fn on_close(
        &mut self,
        _tab: &mut Self::Tab,
    ) -> egui_dock::widgets::tab_viewer::OnCloseResponse {
        egui_dock::widgets::tab_viewer::OnCloseResponse::Close
    }
}

/// Draw the Phase-3 shell UI for one frame as a `egui_dock` dock area
/// with the two [`EditorTab`] tabs (see [`EditorViewer`] for tab
/// content). The dock id is set explicitly to
/// `Id::unique("dabi_main_dock")` — a deterministic hash stable
/// across frames — rather than relying on `DockArea::new`'s default
/// `Id::unique("egui_dock::DockArea")`, keeping this area's identity
/// distinct if a second dock area ever appears.
/// Calls `ctx.request_repaint()` (busy-repaint v1, see crate docs) and
/// clamps `state.clear_color` before returning — the clamp runs
/// whether or not the Inspector tab is the active one this frame, so
/// slider sanitization is never skipped for a hidden Inspector.
///
/// Must be called from a `Context::run_pass` callback (see crate docs
/// for the host contract).
pub fn draw_editor_ui(
    ctx: &egui::Context,
    state: &mut EditorState,
    adapter_summary: &str,
    viewport_texture: Option<egui::TextureId>,
) {
    ctx.request_repaint();
    ctx.root_ui(|ui| {
        // The viewer holds `&mut EditorState` while `DockArea` holds
        // `&mut DockState` — overlapping borrows of the same state.
        // Take the dock state out for the `show_inside` call (with an
        // empty placeholder) and put the mutated layout back after
        // the viewer is dropped.
        let mut dock_state =
            std::mem::replace(&mut state.dock_state, egui_dock::DockState::new(Vec::new()));
        {
            let mut viewer = EditorViewer {
                state: &mut *state,
                adapter_summary: adapter_summary.to_owned(),
                viewport_texture,
            };
            egui_dock::DockArea::new(&mut dock_state)
                .id(egui::Id::unique("dabi_main_dock"))
                .style(egui_dock::Style::from_egui(ui.style().as_ref()))
                .show_inside(ui, &mut viewer);
        }
        state.dock_state = dock_state;
    });
    state.clamp_clear_color();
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

/// Render `loaded` offscreen at 256x256 at the default orbit and
/// count pixels differing from the clear bytes `[63, 97, 153, 255]`
/// (the sRGB encoding of `dabi_render`'s clear color, as used by
/// `asset_gallery`). Exercises the `new_from_handles` constructor.
fn viewport_nonclear_count(
    loaded: &LoadedModel,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<usize, String> {
    let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
    mesh_renderer
        .render_mesh(
            &loaded.mesh,
            orbit_mvp(&loaded.mesh, DEFAULT_YAW, DEFAULT_PITCH, 1.0),
            loaded.base_color,
            256,
            256,
        )
        .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
        .map_err(|error| format!("viewport render: {error}"))
}

/// Run one real egui frame headlessly on a real GPU device and return a
/// one-line summary of the form:
/// `frames=1 shapes=N paint_jobs=M textures_updated=K renderer_ok=true viewport_nonclear=N adapter=<summary>`
/// where `shapes` is the clipped-shape count before tessellation,
/// `paint_jobs` the tessellated primitive count,
/// `textures_updated` the number of `ImageDelta`s applied via
/// `Renderer::update_texture` (the font atlas on frame 1), and
/// `viewport_nonclear` the non-clear pixel count of the model rendered
/// at the default orbit (see below).
///
/// Steps, all real GPU work: load the model at `model_path` via
/// [`load_model`]; request a headless device via `dabi_platform`;
/// render the model offscreen at 256x256 with
/// `OffscreenRenderer::render_mesh` at [`orbit_mvp`] of the default
/// yaw/pitch and count pixels differing from the clear bytes
/// `[63, 97, 153, 255]` (the sRGB encoding of `dabi_render`'s clear
/// color, as used by `asset_gallery`); build `egui_wgpu::Renderer::new(device,
/// Rgba8UnormSrgb, RendererOptions::default())` (egui-wgpu 0.38 API,
/// `renderer.rs:278`), run one [`draw_editor_ui`] frame (with no
/// viewport texture) through `Context::run_pass` with an 800x600
/// `RawInput` at time 0, apply the texture deltas, tessellate,
/// `update_buffers`, render into an 800x600 offscreen texture behind
/// a clear pass with the state's clear color, submit, free expired
/// textures, and wait for submitted-work completion.
///
/// Errors are strings prefixed with the failing stage (`load model: …`,
/// `adapter: …`, `viewport render: …`, `render submit: …`, …) so
/// callers/tests can distinguish "no GPU on this host"/"model missing"
/// from a real failure. Load failure returns `Err` before any GPU work.
pub fn run_headless_smoke(model_path: &Path) -> Result<String, String> {
    let loaded = load_model(model_path).map_err(|error| format!("load model: {error}"))?;

    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("adapter: {error}"))?;
    let adapter_summary = gpu.report().summary();
    let device = gpu.device();
    let queue = gpu.queue();

    // Viewport proof: real offscreen mesh render at the default orbit.
    let viewport_nonclear = viewport_nonclear_count(&loaded, device, queue)?;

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
        draw_editor_ui(inner_ctx, &mut state, &adapter_summary, None);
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
        "frames={} shapes={} paint_jobs={} textures_updated={} renderer_ok=true viewport_nonclear={} adapter={}",
        state.frame_count,
        shape_count,
        paint_job_count,
        textures_updated,
        viewport_nonclear,
        adapter_summary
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
        assert_eq!(state.yaw, DEFAULT_YAW);
        assert_eq!(state.yaw, 0.7);
        assert_eq!(state.pitch, DEFAULT_PITCH);
        assert_eq!(state.pitch, 0.5);
        assert_eq!(state.load_error, None);
    }

    #[test]
    fn initial_dock_state_contains_both_tabs_in_order() {
        // `DockState::iter_all_tabs` is `egui_dock` 0.23's public tab
        // enumeration API (`dock_state/mod.rs` in the crate source).
        let dock_state = initial_dock_state();
        let tabs: Vec<EditorTab> = dock_state.iter_all_tabs().map(|(_, tab)| *tab).collect();
        assert_eq!(tabs, vec![EditorTab::Viewport, EditorTab::Inspector]);
    }

    #[test]
    fn editor_state_default_has_initial_dock_state() {
        for state in [EditorState::new(), EditorState::default()] {
            let tabs: Vec<EditorTab> = state
                .dock_state
                .iter_all_tabs()
                .map(|(_, tab)| *tab)
                .collect();
            assert_eq!(tabs, vec![EditorTab::Viewport, EditorTab::Inspector]);
        }
    }

    #[test]
    fn apply_orbit_drag_moves_and_clamps_pitch() {
        let mut state = EditorState::new();
        apply_orbit_drag(&mut state, 100.0, -50.0);
        assert!((state.yaw - 1.7).abs() < 1e-6, "yaw {}", state.yaw);
        assert!((state.pitch - 0.0).abs() < 1e-6, "pitch {}", state.pitch);

        // Pitch clamps at both bounds and stays there.
        state.pitch = 1.4;
        apply_orbit_drag(&mut state, 0.0, 100.0);
        assert_eq!(state.pitch, 1.4);
        state.pitch = -1.4;
        apply_orbit_drag(&mut state, 0.0, -100.0);
        assert_eq!(state.pitch, -1.4);
        // Large dy from inside still clamps to exactly the bound.
        state.pitch = 0.5;
        apply_orbit_drag(&mut state, 0.0, 10_000.0);
        assert_eq!(state.pitch, PITCH_LIMIT);
        state.pitch = 0.5;
        apply_orbit_drag(&mut state, 0.0, -10_000.0);
        assert_eq!(state.pitch, -PITCH_LIMIT);
    }

    #[test]
    fn apply_orbit_drag_wraps_yaw_at_pi_boundary() {
        use core::f32::consts::{PI, TAU};
        let mut state = EditorState::new();

        // Crossing +PI wraps to the equivalent negative angle.
        state.yaw = 3.0;
        apply_orbit_drag(&mut state, 20.0, 0.0); // +0.2 -> 3.2 - 2PI
        let expected = 3.2 - TAU;
        assert!((state.yaw - expected).abs() < 1e-6, "yaw {}", state.yaw);
        assert!((-PI..=PI).contains(&state.yaw));

        // Crossing -PI wraps to the equivalent positive angle.
        state.yaw = -3.0;
        apply_orbit_drag(&mut state, -20.0, 0.0); // -0.2 -> -3.2 + 2PI
        let expected = -3.2 + TAU;
        assert!((state.yaw - expected).abs() < 1e-6, "yaw {}", state.yaw);
        assert!((-PI..=PI).contains(&state.yaw));

        // Exactly +PI with no drag stays in range (maps to -PI, same angle).
        state.yaw = PI;
        apply_orbit_drag(&mut state, 0.0, 0.0);
        assert!((-PI..=PI).contains(&state.yaw), "yaw {}", state.yaw);
        assert!(
            (state.yaw.abs() - PI).abs() < 1e-6,
            "yaw at boundary must be ±PI, got {}",
            state.yaw
        );

        // Just below +PI pushed over wraps to just above -PI.
        state.yaw = PI - 0.001;
        apply_orbit_drag(&mut state, 20.0, 0.0);
        assert!((-PI..=PI).contains(&state.yaw), "yaw {}", state.yaw);
        // PI - 0.001 + 0.2 - 2PI == -PI + 0.199.
        let expected = PI - 0.001 + 0.2 - TAU;
        assert!(
            (state.yaw - expected).abs() < 1e-6,
            "wrapped yaw {expected}, got {}",
            state.yaw
        );
        assert!(
            state.yaw < -2.9,
            "wrapped yaw must be near -PI, got {}",
            state.yaw
        );
    }

    #[test]
    fn orbit_mvp_projects_centre_inside_ndc_grid() {
        // Offset-bounds mesh so the centre/translation path is exercised:
        // bounds [1,2,3]..[3,4,5], centre [2,3,4], extent 2 per axis.
        let mesh = MeshData {
            name: "offset cube".to_owned(),
            positions: vec![[2.0, 3.0, 4.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min: [1.0, 2.0, 3.0],
            bounds_max: [3.0, 4.0, 5.0],
            ..MeshData::default()
        };
        for (yaw, pitch) in [(0.0, 0.0), (0.7, 0.5), (-1.2, -0.9), (3.0, 1.4)] {
            let mvp = orbit_mvp(&mesh, yaw, pitch, 1.0);
            let clip = mvp * dabi_math::Vec4::new(2.0, 3.0, 4.0, 1.0);
            assert!(clip.w > 0.0, "centre must be in front for ({yaw}, {pitch})");
            let ndc = clip.truncate() / clip.w;
            assert!(
                (-1.05..=1.05).contains(&ndc.x) && (-1.05..=1.05).contains(&ndc.y),
                "centre NDC must be inside for ({yaw}, {pitch}), got {ndc}"
            );
        }
    }

    fn box_glb_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb")
    }

    #[test]
    fn load_model_reads_real_box_glb() {
        let loaded = load_model(&box_glb_path()).expect("real Box.glb must load");
        assert_eq!(loaded.mesh.name, "Mesh");
        assert_eq!(loaded.mesh.positions.len(), 24);
        assert_eq!(loaded.mesh.indices.len(), 36);
        assert_eq!(loaded.mesh.triangle_count(), 12);
        assert_eq!(loaded.mesh.material, Some(0));
        assert_eq!(loaded.mesh.bounds_min, [-0.5, -0.5, -0.5]);
        assert_eq!(loaded.mesh.bounds_max, [0.5, 0.5, 0.5]);
        // Box material "Red" baseColorFactor [0.8, 0, 0, 1] (GLB JSON
        // checked): component-wise near the f32 literals.
        let expected = [0.8f32, 0.0, 0.0, 1.0];
        for (actual, want) in loaded.base_color.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-6,
                "base_color {:?} vs {expected:?}",
                loaded.base_color
            );
        }
    }

    #[test]
    fn load_model_missing_file_is_err() {
        let missing = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/glb/__missing_for_test__.glb");
        let error = load_model(&missing).expect_err("missing file must be Err");
        assert_ne!(error, "");
        assert!(
            error.contains("__missing_for_test__.glb") || error.contains("read"),
            "error should name the read failure: {error}"
        );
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
            draw_editor_ui(
                inner_ctx,
                &mut state,
                "Test Adapter (fake) backend=test",
                None,
            );
        });
        // The UI really produced shapes (heading/sliders/labels).
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        // Deltas must be cleared before drop (egui 0.38 Drop assert).
        output.drop_without_applying_deltas();
        // draw_editor_ui clamps after the DockArea show regardless of
        // the active tab (this pass shows the Viewport tab, so the
        // Inspector sliders are not even drawn); the pure NaN→0.0 rule
        // is pinned by clamp_clear_color_clamps_and_nan_to_zero.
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
    fn draw_editor_ui_with_viewport_texture_runs_without_gpu() {
        // Pure UI pass with a (backend-unknown) user texture id: proves
        // the Some branch executes and produces shapes headlessly. The
        // id is not backed by a real GPU texture here — egui paints an
        // error placeholder and still tessellates; the real registered
        // texture path is the windowed host (UNVERIFIED) plus the
        // headless mesh render proof below.
        let ctx = egui::Context::default();
        let mut state = EditorState::new();
        state.load_error = Some("fake load error for test".to_owned());
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                &mut state,
                "Test Adapter (fake) backend=test",
                Some(egui::TextureId::User(999_001)),
            );
        });
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        output.drop_without_applying_deltas();
        // No drag input in this pass: orbit angles untouched.
        assert_eq!(state.yaw, DEFAULT_YAW);
        assert_eq!(state.pitch, DEFAULT_PITCH);
    }

    /// Headless proof of the windowed viewport registration path:
    /// render the Box mesh into a real `render_mesh_texture` texture,
    /// register its (sRGB) view with `egui_wgpu::Renderer`, draw one
    /// egui frame showing it, and assert a Validation error scope
    /// captured nothing. egui-wgpu 0.38 docs state native textures
    /// "must have format `Rgba8Unorm`"; this test proves the spec'd
    /// `Rgba8UnormSrgb` texture (sample type Float/filterable in
    /// egui-wgpu's bind-group layout) is accepted on this backend.
    /// The actual windowed present path remains UNVERIFIED (no GUI).
    // Long on purpose: the whole register→frame→submit pipeline is
    // walked once, inline, so the proof reads top-to-bottom.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn headless_viewport_texture_registers_and_renders() {
        use std::future::Future;
        let loaded = load_model(&box_glb_path()).expect("real Box.glb must load");
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping viewport registration test (no GPU): {error}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();

        let mut renderer = egui_wgpu::Renderer::new(
            device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            egui_wgpu::RendererOptions::default(),
        );
        let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let texture = mesh_renderer
            .render_mesh_texture(
                &loaded.mesh,
                orbit_mvp(&loaded.mesh, DEFAULT_YAW, DEFAULT_PITCH, 640.0 / 480.0),
                loaded.base_color,
                640,
                480,
            )
            .expect("viewport texture must render");
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let texture_id = renderer.register_native_texture(device, &view, wgpu::FilterMode::Linear);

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
            draw_editor_ui(
                inner_ctx,
                &mut state,
                "Test Adapter (fake) backend=test",
                Some(texture_id),
            );
        });

        let egui::FullOutput {
            platform_output: _,
            mut textures_delta,
            shapes,
            pixels_per_point,
            viewport_output: _,
        } = output;
        let pixels_per_point = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
            pixels_per_point
        } else {
            1.0
        };
        apply_texture_deltas(&mut renderer, device, queue, &mut textures_delta);
        let paint_jobs = ctx.tessellate(shapes, pixels_per_point);
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [800, 600],
            pixels_per_point,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi_editor viewport test target"),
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
            label: Some("dabi_editor viewport test encoder"),
        });
        let user_command_buffers =
            renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_descriptor);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi_editor viewport test pass"),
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
        wait_for_gpu_completion(device, queue).expect("submitted frame must complete");
        drop(textures_delta);

        // Drive the error-scope pop future to completion (same manual
        // poll loop dabi_render uses; pop futures are ready on
        // wgpu-core backends).
        let mut pop_future = std::pin::pin!(scope.pop());
        let waker = std::task::Waker::noop();
        let mut poll_ctx = std::task::Context::from_waker(waker);
        let mut iterations = 0_u32;
        let validation_error = loop {
            match pop_future.as_mut().poll(&mut poll_ctx) {
                std::task::Poll::Ready(error) => break error,
                std::task::Poll::Pending => {
                    iterations += 1;
                    assert!(iterations < 1000, "error scope pop never resolved");
                    device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .expect("device poll");
                }
            }
        };
        assert!(
            validation_error.is_none(),
            "no validation error expected, got: {validation_error:?}"
        );
        // Keep the registered texture alive until after the frame;
        // dropping it here mirrors the windowed host's replacement.
        renderer.free_texture(&texture_id);
    }

    #[test]
    fn headless_smoke_reports_renderer_ok_or_no_adapter() {
        // Documented GPU-skip semantics (same pattern as the repo's
        // other GPU tests): on a host with a GPU this must be Ok with
        // a real summary including the viewport proof; only a missing
        // adapter/device may produce Err (a model-load failure is a
        // real failure and panics here).
        match run_headless_smoke(&box_glb_path()) {
            Ok(summary) => {
                assert!(summary.contains("renderer_ok=true"), "summary: {summary}");
                assert!(summary.contains("viewport_nonclear="), "summary: {summary}");
                assert!(summary.contains("frames=1"), "summary: {summary}");
                assert!(summary.contains("shapes="), "summary: {summary}");
                assert!(summary.contains("textures_updated="), "summary: {summary}");
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping headless smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
    }
}
