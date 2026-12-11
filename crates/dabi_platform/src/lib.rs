//! Dabi Engine platform (Tier 1): windowing and GPU capability detection.
//!
//! Phase 1 slice scope (honest): adapter enumeration, headless device
//! creation, a clear-only window demo, and a reusable callback-driven
//! windowed runner ([`run_windowed`], [`run_windowed_full`] with event
//! forwarding + caller exit flag for editor integrations). Mesh
//! drawing itself lives in
//! higher tiers; callers (e.g. samples) wire it in through the draw
//! callback. This Tier-1 crate does not depend on `dabi_render`.
//!
//! APIs were verified against the pinned sources of `wgpu` 30.0.2 and
//! `winit` 0.30.13 in the local cargo registry (workspace rolled back
//! 31.0.1 → 30.0.2 on 2026-12-11 for egui compatibility, ADR-0008; on
//! wgpu 30 the sRGB test is `TextureFormat::is_srgb()` instead of 31's
//! `has_srgb_suffix()`):
//! `InstanceDescriptor::new_without_display_handle()`,
//! `Instance::enumerate_adapters` / `request_adapter` returning futures,
//! `Adapter::request_device` returning a future of `(Device, Queue)`,
//! `Queue::present`, and
//! `ApplicationHandler` with `ActiveEventLoop::create_window`.
//!
//! `CurrentSurfaceTexture` has no `OutOfMemory` variant
//! (checked in `wgpu/src/api/surface_texture.rs`). Out-of-memory or
//! validation failures while acquiring a surface frame surface as
//! `CurrentSurfaceTexture::Validation` (or a lost device), which this
//! crate treats as fatal: the error is stashed, the event loop exits,
//! `run_clear_window`/`run_windowed` returns it as
//! `PlatformError::SurfaceCreateFailed`, and the `gpu_probe` example
//! maps that to exit code 1. `Lost` and
//! `Outdated` frames are handled by reconfiguring the surface;
//! `Timeout` and `Occluded` frames are skipped.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::sync::Arc;

use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

/// Errors returned by `dabi_platform`.
#[derive(Debug, thiserror::Error)]
pub enum PlatformError {
    /// No usable GPU adapter was found.
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    /// Creating a logical `wgpu` device failed.
    #[error("device request failed: {0}")]
    DeviceRequestFailed(String),
    /// Creating or configuring a window surface failed.
    #[error("surface creation failed: {0}")]
    SurfaceCreateFailed(String),
    /// Creating the window or event loop failed.
    #[error("window creation failed: {0}")]
    WindowFailed(String),
}

/// Human-readable description of one discovered GPU adapter.
///
/// Fields are filled honestly from `wgpu` (`AdapterInfo`, `Features`,
/// and `Limits`); nothing is fabricated. `is_surface_compatible` is
/// `false` for headless enumeration (there is no surface to test
/// against) and the real `Adapter::is_surface_supported` result in
/// windowed mode.
#[derive(Clone, Debug)]
pub struct AdapterReport {
    /// Adapter name from `AdapterInfo::name`.
    pub adapter_name: String,
    /// Adapter device type, e.g. `DiscreteGpu` (Debug of `DeviceType`).
    pub adapter_type: String,
    /// Backend name, e.g. `vulkan`, `metal`, `dx12`, `gl`.
    pub backend: String,
    /// Driver string from `AdapterInfo` (`driver`, falling back to
    /// `driver_info` when the driver name is empty).
    pub driver: String,
    /// Whether the adapter can present to the tested surface.
    pub is_surface_compatible: bool,
    /// `Limits::max_texture_dimension_2d` of the adapter.
    pub max_texture_dimension_2d: u32,
    /// Whether `Features::TIMESTAMP_QUERY` is available.
    pub supports_timestamp_queries: bool,
}

impl AdapterReport {
    pub(crate) fn from_adapter_info(
        info: &wgpu::AdapterInfo,
        features: wgpu::Features,
        limits: &wgpu::Limits,
        is_surface_compatible: bool,
    ) -> Self {
        let driver = if info.driver.is_empty() {
            info.driver_info.clone()
        } else {
            info.driver.clone()
        };
        Self {
            adapter_name: info.name.clone(),
            adapter_type: format!("{:?}", info.device_type),
            backend: info.backend.to_str().to_owned(),
            driver,
            is_surface_compatible,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            supports_timestamp_queries: features.contains(wgpu::Features::TIMESTAMP_QUERY),
        }
    }

    pub(crate) fn from_adapter(adapter: &wgpu::Adapter, is_surface_compatible: bool) -> Self {
        Self::from_adapter_info(
            &adapter.get_info(),
            adapter.features(),
            &adapter.limits(),
            is_surface_compatible,
        )
    }

    /// One-line human-readable summary of this adapter.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "{} ({}) backend={} driver={} surface_compatible={} max_texture_dimension_2d={} timestamp_queries={}",
            self.adapter_name,
            self.adapter_type,
            self.backend,
            self.driver,
            self.is_surface_compatible,
            self.max_texture_dimension_2d,
            self.supports_timestamp_queries,
        )
    }
}

/// A logical GPU device, its queue, and the report of the adapter it
/// was created from.
pub struct GpuDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    report: AdapterReport,
}

impl GpuDevice {
    /// The `wgpu` device.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The `wgpu` queue paired with `device()`.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Report describing the adapter this device was created from.
    #[must_use]
    pub fn report(&self) -> &AdapterReport {
        &self.report
    }
}

/// Create the [`wgpu::Instance`] every setup path funnels through.
///
/// On wasm this is `wgpu::util::new_instance_with_webgpu_detection`
/// (wgpu 30.0.2 `src/util/init.rs`): it is **async** because WebGPU
/// support can only be established by actually requesting an adapter
/// through a JS promise (`is_browser_webgpu_supported`). With
/// `BROWSER_WEBGPU` left in the descriptor and `navigator.gpu`
/// present but unusable, a synchronous instance would only ever
/// create WebGPU adapters and the WebGL2 fallback would never engage
/// (the trap probed in `docs/research/web-wasm-probe.md` §6.2).
/// Non-wasm targets keep the synchronous descriptor unchanged.
#[allow(clippy::unused_async)] // only the wasm branch awaits (detection)
async fn create_instance() -> wgpu::Instance {
    #[cfg(target_family = "wasm")]
    {
        wgpu::util::new_instance_with_webgpu_detection(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        )
        .await
    }
    #[cfg(not(target_family = "wasm"))]
    {
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
    }
}

/// Required device limits for an adapter on `backend`.
///
/// The GL backend (desktop OpenGL / WebGL2 in the browser) rejects
/// [`wgpu::Limits::default()`] — WebGL2 has no compute units, so e.g.
/// `max_compute_workgroups_per_dimension = 65535` is out of range
/// (probed verbatim in `docs/research/web-wasm-probe.md` §6.2). GL
/// therefore gets [`wgpu::Limits::downlevel_webgl2_defaults()`]
/// (wgpu-types 30.0.2 `src/limits.rs`); every other backend keeps
/// the previous `Limits::default()` request, so non-GL desktop
/// behavior is unchanged.
fn limits_for_backend(backend: wgpu::Backend) -> wgpu::Limits {
    if backend == wgpu::Backend::Gl {
        wgpu::Limits::downlevel_webgl2_defaults()
    } else {
        wgpu::Limits::default()
    }
}

/// [`limits_for_backend`] for a concrete adapter's info.
fn limits_for_adapter(info: &wgpu::AdapterInfo) -> wgpu::Limits {
    limits_for_backend(info.backend)
}

async fn device_from_adapter(
    adapter: &wgpu::Adapter,
    is_surface_compatible: bool,
) -> Result<GpuDevice, PlatformError> {
    let report = AdapterReport::from_adapter(adapter, is_surface_compatible);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("dabi device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits_for_adapter(&adapter.get_info()),
            ..Default::default()
        })
        .await
        .map_err(|error| PlatformError::DeviceRequestFailed(error.to_string()))?;
    Ok(GpuDevice {
        device,
        queue,
        report,
    })
}

/// Enumerate all available GPU adapters across all `wgpu` backends.
///
/// Returns an empty vector (not an error) on a machine without a GPU.
/// The returned reports have `is_surface_compatible == false` because
/// headless enumeration has no surface to test against.
pub fn enumerate_adapters() -> Result<Vec<AdapterReport>, PlatformError> {
    // On non-wasm the instance future resolves immediately. On wasm
    // this synchronous API cannot await WebGPU detection (and its
    // `pollster` park cannot complete against JS-promise futures);
    // wasm callers must use [`request_headless_device`] from a
    // `spawn_local` task or [`spawn_windowed_wasm`]. Documented, not
    // silently faked.
    let instance = pollster::block_on(create_instance());
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    Ok(adapters
        .iter()
        .map(|adapter| AdapterReport::from_adapter(adapter, false))
        .collect())
}

/// Request a device from the first enumerated adapter, using default
/// features and default limits.
///
/// Returns `PlatformError::NoAdapter` when no adapter exists.
pub async fn request_headless_device() -> Result<GpuDevice, PlatformError> {
    let instance = create_instance().await;
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    let adapter = adapters
        .into_iter()
        .next()
        .ok_or(PlatformError::NoAdapter)?;
    device_from_adapter(&adapter, false).await
}

fn pick_srgb_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    formats.iter().copied().find(wgpu::TextureFormat::is_srgb)
}

fn pick_present_mode(modes: &[wgpu::PresentMode]) -> Option<wgpu::PresentMode> {
    if modes.contains(&wgpu::PresentMode::Fifo) {
        Some(wgpu::PresentMode::Fifo)
    } else {
        modes.first().copied()
    }
}

/// Per-frame context passed to the [`run_windowed`] draw callback.
///
/// All fields are borrowed only for the duration of one callback call;
/// a callback must not retain them (the lifetimes enforce this). The
/// callback may record draws into `view` (typically via its own command
/// encoder) and must submit that work itself, but it must **not**
/// present: the platform presents the acquired surface frame after the
/// callback returns `Ok`. Returning `Err` skips the present, exits the
/// loop, and makes [`run_windowed`] return that error.
pub struct DrawContext<'a> {
    /// Logical device owning the surface.
    pub device: &'a wgpu::Device,
    /// Queue paired with `device`.
    pub queue: &'a wgpu::Queue,
    /// View of the current surface texture to draw into.
    pub view: &'a wgpu::TextureView,
    /// Surface width in pixels (non-zero when the callback runs).
    pub width: u32,
    /// Surface height in pixels (non-zero when the callback runs).
    pub height: u32,
    /// Configured surface format (the first sRGB format offered).
    pub format: wgpu::TextureFormat,
    /// Report of the adapter this frame's device was created from
    /// (populated from the adapter at surface setup; the same data
    /// `GpuDevice::report` carries in headless mode).
    pub report: &'a AdapterReport,
    /// The window being drawn into.
    pub window: &'a Window,
}

/// Solid dark-blue clear color used by the windowed demo.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.12,
    b: 0.32,
    a: 1.0,
};

/// Encodes and submits only the clear pass. Presenting is the caller's
/// job ([`run_windowed`] presents after its callback returns `Ok`).
fn draw_clear(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi clear encoder"),
    });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi clear pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
    queue.submit(std::iter::once(encoder.finish()));
}

enum FrameOutcome {
    Draw(wgpu::SurfaceTexture, bool),
    Skip,
    Reconfigure,
    FatalValidation,
}

/// GPU setup pre-created by [`spawn_windowed_wasm`]'s async task and
/// injected into [`WindowedApp`] before the winit loop starts.
///
/// `resumed()` on wasm cannot `pollster::block_on` adapter/device
/// futures (they resolve through JS promises needing event-loop
/// turns on the single browser main thread — see the wasm entry
/// docs), so the instance/adapter/device are created there instead
/// and consumed here once the window (and thus the surface) exists.
/// The `adapter` is kept alive for the surface-capability query in
/// `resumed()`; the `instance` is the one the surface is created
/// from, matching the adapter's origin.
#[cfg(target_family = "wasm")]
struct PrecreatedGpu {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    // Created from the canvas in the async setup and reused as-is
    // in `resumed()` (see `create_precreated_gpu` for why the
    // surface must exist before the adapter can be requested).
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    report: AdapterReport,
}

struct WindowedApp<'a, F, E> {
    title: String,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    surface_format: Option<wgpu::TextureFormat>,
    present_mode: Option<wgpu::PresentMode>,
    alpha_mode: Option<wgpu::CompositeAlphaMode>,
    adapter_report: Option<AdapterReport>,
    error: Option<PlatformError>,
    draw: Option<F>,
    events: Option<E>,
    exit_flag: &'a Cell<bool>,
    /// Page-shell `<canvas>` handed to winit via
    /// `WindowAttributesExtWebSys::with_canvas` in `resumed()`
    /// (wasm-only; `None` on every other target means winit creates
    /// the window itself).
    #[cfg(target_family = "wasm")]
    canvas: Option<web_sys::HtmlCanvasElement>,
    /// Async-precreated GPU setup consumed by the first `resumed()`
    /// (wasm-only, see [`PrecreatedGpu`]).
    #[cfg(target_family = "wasm")]
    precreated: Option<PrecreatedGpu>,
    /// The instance that produced the precreated surface/adapter/
    /// device, kept alive for the app's lifetime (wasm-only).
    #[cfg(target_family = "wasm")]
    instance: Option<wgpu::Instance>,
}

impl<'a, F, E> WindowedApp<'a, F, E>
where
    F: FnMut(&DrawContext) -> Result<(), PlatformError>,
    E: FnMut(&WindowEvent, &Window),
{
    fn new(title: &str, draw: F, events: E, exit_flag: &'a Cell<bool>) -> Self {
        Self {
            title: title.to_owned(),
            window: None,
            surface: None,
            device: None,
            queue: None,
            surface_format: None,
            present_mode: None,
            alpha_mode: None,
            adapter_report: None,
            error: None,
            draw: Some(draw),
            events: Some(events),
            exit_flag,
            #[cfg(target_family = "wasm")]
            canvas: None,
            #[cfg(target_family = "wasm")]
            precreated: None,
            #[cfg(target_family = "wasm")]
            instance: None,
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: PlatformError) {
        // On wasm the app is owned by winit's `spawn_app` closure, so
        // a stashed error can never be returned to a caller after the
        // loop exits; log it instead of dropping it silently.
        #[cfg(target_family = "wasm")]
        eprintln!("dabi_platform: {error:?}");
        if self.error.is_none() {
            self.error = Some(error);
        }
        event_loop.exit();
    }

    fn configure(&self, size: PhysicalSize<u32>) {
        let (Some(surface), Some(device), Some(format), Some(present_mode), Some(alpha_mode)) = (
            self.surface.as_ref(),
            self.device.as_ref(),
            self.surface_format,
            self.present_mode,
            self.alpha_mode,
        ) else {
            return;
        };
        surface.configure(
            device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width: size.width.max(1),
                height: size.height.max(1),
                present_mode,
                desired_maximum_frame_latency: 2,
                alpha_mode,
                view_formats: Vec::new(),
            },
        );
    }

    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        if self.error.is_some() {
            return;
        }
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let outcome = {
            let Some(surface) = self.surface.as_ref() else {
                return;
            };
            match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame) => FrameOutcome::Draw(frame, false),
                wgpu::CurrentSurfaceTexture::Suboptimal(frame) => FrameOutcome::Draw(frame, true),
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    FrameOutcome::Skip
                }
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    FrameOutcome::Reconfigure
                }
                wgpu::CurrentSurfaceTexture::Validation => FrameOutcome::FatalValidation,
            }
        };

        match outcome {
            FrameOutcome::Draw(frame, suboptimal) => {
                let Some(format) = self.surface_format else {
                    return;
                };
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                // Take the callback out so it can run while `self.device`/
                // `self.queue` are borrowed for the `DrawContext`.
                let Some(mut draw) = self.draw.take() else {
                    return;
                };
                let draw_result = {
                    let (Some(device), Some(queue), Some(report), Some(window)) = (
                        self.device.as_ref(),
                        self.queue.as_ref(),
                        self.adapter_report.as_ref(),
                        self.window.as_ref(),
                    ) else {
                        self.draw = Some(draw);
                        return;
                    };
                    let window: &Window = window;
                    let ctx = DrawContext {
                        device,
                        queue,
                        view: &view,
                        width: size.width,
                        height: size.height,
                        format,
                        report,
                        window,
                    };
                    draw(&ctx)
                };
                self.draw = Some(draw);
                match draw_result {
                    Ok(()) => {
                        if let Some(queue) = self.queue.as_ref() {
                            queue.present(frame);
                        }
                        if suboptimal {
                            self.configure(size);
                        }
                        if self.exit_flag.get() {
                            event_loop.exit();
                        }
                    }
                    Err(error) => {
                        self.fail(event_loop, error);
                    }
                }
            }
            FrameOutcome::Skip => {}
            FrameOutcome::Reconfigure => {
                self.configure(size);
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            FrameOutcome::FatalValidation => {
                self.fail(
                    event_loop,
                    PlatformError::SurfaceCreateFailed(
                        "surface validation error while acquiring a frame".to_owned(),
                    ),
                );
            }
        }
    }
}

impl<F, E> ApplicationHandler for WindowedApp<'_, F, E>
where
    F: FnMut(&DrawContext) -> Result<(), PlatformError>,
    E: FnMut(&WindowEvent, &Window),
{
    // Length is the desktop/wasm setup convergence: both target
    // setups funnel into the shared surface-config tail below, and
    // splitting them further would scatter that tail.
    #[allow(clippy::too_many_lines)]
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.error.is_some() {
            return;
        }

        #[allow(unused_mut)] // mutated only by the wasm canvas branch below
        let mut window_attributes = Window::default_attributes()
            .with_title(self.title.clone())
            .with_inner_size(PhysicalSize::new(800, 600));
        // Wasm: back the winit window with the page shell's canvas
        // (winit 0.30.13 `platform::web::WindowAttributesExtWebSys::
        // with_canvas`, taking `Option<HtmlCanvasElement>`).
        #[cfg(target_family = "wasm")]
        if let Some(canvas) = self.canvas.take() {
            use winit::platform::web::WindowAttributesExtWebSys;
            window_attributes = window_attributes.with_canvas(Some(canvas));
        }
        let window = match event_loop.create_window(window_attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                self.fail(event_loop, PlatformError::WindowFailed(error.to_string()));
                return;
            }
        };

        // GPU setup converges here: desktop/Android resolve via
        // `pollster::block_on` exactly as before; wasm consumes the
        // async-precreated setup (see `PrecreatedGpu`) and only then
        // creates the surface from its instance.
        let (surface, adapter, device, queue, report) = {
            #[cfg(not(target_family = "wasm"))]
            {
                let instance = pollster::block_on(create_instance());
                let surface = match instance.create_surface(Arc::clone(&window)) {
                    Ok(surface) => surface,
                    Err(error) => {
                        self.fail(
                            event_loop,
                            PlatformError::SurfaceCreateFailed(error.to_string()),
                        );
                        return;
                    }
                };

                let adapter = match pollster::block_on(instance.request_adapter(
                    &wgpu::RequestAdapterOptions {
                        compatible_surface: Some(&surface),
                        ..Default::default()
                    },
                )) {
                    Ok(adapter) => adapter,
                    Err(error) => {
                        eprintln!(
                            "dabi_platform: no adapter compatible with the window surface: {error}"
                        );
                        self.fail(event_loop, PlatformError::NoAdapter);
                        return;
                    }
                };

                let is_surface_compatible = adapter.is_surface_supported(&surface);
                let gpu = match pollster::block_on(device_from_adapter(
                    &adapter,
                    is_surface_compatible,
                )) {
                    Ok(gpu) => gpu,
                    Err(error) => {
                        self.fail(event_loop, error);
                        return;
                    }
                };
                eprintln!("dabi_platform: {}", gpu.report().summary());
                let report = gpu.report().clone();
                let GpuDevice { device, queue, .. } = gpu;
                (surface, adapter, device, queue, report)
            }
            #[cfg(target_family = "wasm")]
            {
                let Some(precreated) = self.precreated.take() else {
                    self.fail(
                        event_loop,
                        PlatformError::WindowFailed(
                            "wasm window resumed without precreated GPU setup; \
                             enter through spawn_windowed_wasm"
                                .to_owned(),
                        ),
                    );
                    return;
                };
                let PrecreatedGpu {
                    instance,
                    adapter,
                    surface,
                    device,
                    queue,
                    mut report,
                } = precreated;
                // Keep the instance that produced the surface/adapter/device
                // alive for the app's lifetime (stored wasm-only).
                self.instance = Some(instance);
                // The adapter was requested without a surface (the
                // window did not exist yet in the async setup), so
                // compatibility is only decidable now.
                if !adapter.is_surface_supported(&surface) {
                    eprintln!(
                        "dabi_platform: precreated adapter is not compatible with the window surface"
                    );
                    self.fail(event_loop, PlatformError::NoAdapter);
                    return;
                }
                report.is_surface_compatible = true;
                eprintln!("dabi_platform: {}", report.summary());
                (surface, adapter, device, queue, report)
            }
        };

        let capabilities = surface.get_capabilities(&adapter);
        let Some(format) = pick_srgb_format(&capabilities.formats) else {
            self.fail(
                event_loop,
                PlatformError::SurfaceCreateFailed(format!(
                    "no sRGB surface format in capabilities: {:?}",
                    capabilities.formats
                )),
            );
            return;
        };
        let Some(present_mode) = pick_present_mode(&capabilities.present_modes) else {
            self.fail(
                event_loop,
                PlatformError::SurfaceCreateFailed(
                    "no present mode in surface capabilities".to_owned(),
                ),
            );
            return;
        };
        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        self.surface_format = Some(format);
        self.present_mode = Some(present_mode);
        self.alpha_mode = Some(alpha_mode);
        self.adapter_report = Some(report);
        self.device = Some(device);
        self.queue = Some(queue);
        self.surface = Some(surface);
        self.window = Some(Arc::clone(&window));

        let size = window.inner_size();
        self.configure(size);
        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(window) = self.window.as_ref()
            && window.id() != window_id
        {
            return;
        }

        // Forward the event first (documented order): the caller's
        // handler (e.g. egui-winit) sees every event before any
        // platform-owned handling below. Consequences in v1: Esc and
        // CloseRequested still exit the loop even when the caller
        // consumed the event (Esc-to-exit is platform-owned), and a
        // `Resized` event reaches the caller before the surface is
        // reconfigured.
        if let (Some(window), Some(mut events)) = (self.window.as_ref(), self.events.take()) {
            events(&event, window);
            self.events = Some(events);
        }
        if self.exit_flag.get() {
            event_loop.exit();
            return;
        }

        match event {
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    self.configure(size);
                }
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => self.redraw(event_loop),
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => event_loop.exit(),
            _ => {}
        }
    }
}

/// Run a windowed loop titled `title`, invoking `draw` once per frame.
///
/// This runner owns surface configuration (first sRGB format,
/// `Fifo` present mode preferred when offered), redraws on
/// `RedrawRequested` and after `Resized`, and exits cleanly (`Ok`) on
/// Esc or window close. Surface `Lost`/`Outdated` frames are recovered
/// by reconfiguring; `Timeout`/`Occluded` frames are skipped; a
/// `Suboptimal` frame is drawn and presented before reconfiguring.
/// Zero-sized windows are never drawn. A fatal surface validation
/// error (the `wgpu` 31 path for out-of-memory during frame
/// acquisition) is returned as `PlatformError::SurfaceCreateFailed`
/// after the loop exits.
///
/// Contract for `draw`: it must **not** present. It receives a
/// [`DrawContext`] for the current frame, should record and submit its
/// work before returning, and the platform presents the frame only
/// after it returns `Ok`. If `draw` returns `Err`, the error is
/// stashed, the loop exits, the frame is not presented, and
/// `run_windowed` returns that error.
pub fn run_windowed<F>(title: &str, draw: F) -> Result<(), PlatformError>
where
    F: FnMut(&DrawContext) -> Result<(), PlatformError>,
{
    let exit_flag = Cell::new(false);
    run_windowed_full(title, draw, |_event, _window| {}, &exit_flag)
}

/// Run a windowed loop like [`run_windowed`], additionally forwarding
/// every window event to `events` and honoring `exit_flag`.
///
/// Event order (documented, v1): for each `WindowEvent` aimed at the
/// host window, `events(event, window)` runs **first**; only then does
/// the platform apply its own handling (surface reconfigure on
/// `Resized`, draw on `RedrawRequested`, exit on Esc / close). Esc
/// handling is platform-owned: Esc exits the loop even if `events`
/// consumed the event (e.g. egui-winit reporting it consumed). After
/// forwarding each event, and after each completed redraw/present, the
/// platform checks `exit_flag`: if it is `true` the loop exits with
/// `Ok` (before any remaining platform handling of that event). This
/// lets a caller request exit from either the event handler or the
/// draw callback (e.g. an egui `ViewportCommand::Close` seen while
/// painting) without owning the event loop.
///
/// `exit_flag` is borrowed for the whole run; the caller keeps it
/// (typically in an `Rc<Cell<bool>>` also captured by the callbacks)
/// and the loop may return `Ok` while it is still set.
pub fn run_windowed_full<F, E>(
    title: &str,
    draw: F,
    events: E,
    exit_flag: &Cell<bool>,
) -> Result<(), PlatformError>
where
    F: FnMut(&DrawContext) -> Result<(), PlatformError>,
    E: FnMut(&WindowEvent, &Window),
{
    let event_loop =
        EventLoop::new().map_err(|error| PlatformError::WindowFailed(error.to_string()))?;
    run_windowed_on_loop(event_loop, title, draw, events, exit_flag)
}

/// Run [`run_windowed_full`] semantics on a caller-supplied `winit`
/// event loop instead of creating one.
///
/// Desktop callers use [`run_windowed_full`], which builds the loop
/// itself. The Android entry point cannot: on Android the loop must be
/// built from the `AndroidApp` handed to `android_main` (see
/// [`run_windowed_full_android`]), so this extraction is the shared
/// tail both paths funnel through — stashed platform error wins over
/// the raw `run_app` error, identical to the pre-refactor behaviour.
fn run_windowed_on_loop<F, E>(
    event_loop: EventLoop<()>,
    title: &str,
    draw: F,
    events: E,
    exit_flag: &Cell<bool>,
) -> Result<(), PlatformError>
where
    F: FnMut(&DrawContext) -> Result<(), PlatformError>,
    E: FnMut(&WindowEvent, &Window),
{
    let mut app = WindowedApp::new(title, draw, events, exit_flag);
    match event_loop.run_app(&mut app) {
        Ok(()) => {}
        Err(error) => {
            if let Some(stashed) = app.error.take() {
                return Err(stashed);
            }
            return Err(PlatformError::WindowFailed(error.to_string()));
        }
    }
    match app.error.take() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Run the windowed loop on Android from the `AndroidApp` delivered to
/// `android_main`.
///
/// This is [`run_windowed_full`] with the event loop sourced from
/// `app` via winit's `EventLoopBuilderExtAndroid::with_android_app`
/// (winit 0.30.13 `src/platform/android.rs`) instead of
/// `EventLoop::new()`, which cannot work on Android (no `AndroidApp`
/// is associated). Draw/event/exit semantics are identical — same
/// [`WindowedApp`] handler, same error precedence — because both
/// paths funnel through `run_windowed_on_loop`.
#[cfg(target_os = "android")]
pub fn run_windowed_full_android<F, E>(
    app: winit::platform::android::activity::AndroidApp,
    title: &str,
    draw: F,
    events: E,
    exit_flag: &Cell<bool>,
) -> Result<(), PlatformError>
where
    F: FnMut(&DrawContext) -> Result<(), PlatformError>,
    E: FnMut(&WindowEvent, &Window),
{
    use winit::platform::android::EventLoopBuilderExtAndroid;
    let event_loop = EventLoop::builder()
        .with_android_app(app)
        .build()
        .map_err(|error| PlatformError::WindowFailed(error.to_string()))?;
    run_windowed_on_loop(event_loop, title, draw, events, exit_flag)
}

/// Create instance + surface + adapter + device with real
/// `.await`s (no `pollster::block_on` — its thread-park loop can
/// never complete against JS-promise futures on the browser's
/// single main thread).
///
/// The surface is created from the canvas **first**: wgpu-hal's
/// GLES-web backend only exposes adapters with a surface hint —
/// `enumerate_adapters(None)` returns an empty vec
/// (`wgpu-hal-30.0.2/src/gles/web.rs`), so a surface-less request
/// finds no WebGL2 adapter at all (hit live in the first headless
/// run: `No available adapters.`). The surface is carried into
/// `resumed()` and reused as the window's surface, so the canvas
/// gets exactly one WebGL context, created here.
#[cfg(target_family = "wasm")]
async fn create_precreated_gpu(
    canvas: web_sys::HtmlCanvasElement,
) -> Result<PrecreatedGpu, PlatformError> {
    let instance = create_instance().await;
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|error| {
            eprintln!("dabi_platform: wasm surface creation failed: {error}");
            PlatformError::SurfaceCreateFailed(error.to_string())
        })?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|error| {
            eprintln!("dabi_platform: no adapter available on wasm: {error}");
            PlatformError::NoAdapter
        })?;
    let is_surface_compatible = adapter.is_surface_supported(&surface);
    let gpu = device_from_adapter(&adapter, is_surface_compatible).await?;
    let GpuDevice {
        device,
        queue,
        report,
    } = gpu;
    Ok(PrecreatedGpu {
        instance,
        adapter,
        surface,
        device,
        queue,
        report,
    })
}

/// Spawn the windowed loop on wasm (ADR-0013), backed by the page
/// shell's `canvas` element.
///
/// Entry contract, verified against the winit 0.30.13 sources
/// (`src/platform/web.rs`, `src/platform_impl/web/event_loop/`):
/// `EventLoop::run_app` on web **never returns** — its runner throws
/// a JS exception to unwind (documented at `event_loop.rs`); the
/// supported non-throwing entry is
/// `EventLoopExtWebSys::spawn_app(app)`, which takes the handler by
/// value, requires it `'static`, returns immediately, and lets the
/// browser's own event loop drive redraws. This function therefore:
///
/// 1. `wasm_bindgen_futures::spawn_local`s an async task that
///    awaits instance detection + adapter + device
///    ([`create_precreated_gpu`]) — no `pollster::block_on` anywhere
///    on this path;
/// 2. builds the same [`WindowedApp`] the desktop runner uses, with
///    the canvas stored for `WindowAttributesExtWebSys::with_canvas`
///    and the precreated GPU injected for `resumed()` to consume;
/// 3. hands the app to `EventLoop::new().spawn_app(app)`.
///
/// `exit_flag` is taken as an owned `Rc<Cell<bool>>` (not the desktop
/// `&Cell<bool>)` because `spawn_app` requires a `'static` handler:
/// the `Rc` is deliberately leaked (`Box::leak`) so the app can hold
/// a `&'static Cell<bool>` for the page lifetime — one bounded leak
/// per spawn, documented rather than hidden. Draw/event semantics,
/// Esc/close handling, and error stashing/logging (`fail` logs on
/// wasm, since a `spawn_app`-owned app's stashed error is
/// unreachable after exit) otherwise match [`run_windowed_full`].
///
/// Failures before `spawn_app` (no adapter, device request failed,
/// event-loop creation failed) are reported on `console.error` via
/// `eprintln!` and no window loop starts.
#[cfg(target_family = "wasm")]
pub fn spawn_windowed_wasm<F, E>(
    canvas: web_sys::HtmlCanvasElement,
    title: &str,
    draw: F,
    events: E,
    exit_flag: std::rc::Rc<Cell<bool>>,
) where
    F: FnMut(&DrawContext) -> Result<(), PlatformError> + 'static,
    E: FnMut(&WindowEvent, &Window) + 'static,
{
    let title = title.to_owned();
    wasm_bindgen_futures::spawn_local(async move {
        use winit::platform::web::EventLoopExtWebSys;
        let precreated = match create_precreated_gpu(canvas.clone()).await {
            Ok(precreated) => precreated,
            Err(error) => {
                eprintln!("dabi_platform: wasm GPU setup failed: {error:?}");
                return;
            }
        };
        // Deliberate, bounded leak (see docs): `spawn_app` needs a
        // `'static` handler, and the exit flag must outlive the app.
        let leaked_flag: &'static std::rc::Rc<Cell<bool>> = Box::leak(Box::new(exit_flag));
        let exit_flag: &'static Cell<bool> = leaked_flag;
        let mut app = WindowedApp::new(&title, draw, events, exit_flag);
        app.canvas = Some(canvas);
        app.precreated = Some(precreated);
        match EventLoop::new() {
            Ok(event_loop) => event_loop.spawn_app(app),
            Err(error) => {
                eprintln!("dabi_platform: wasm event loop creation failed: {error}");
            }
        }
    });
}

/// Run a clear-only window titled `title`.
///
/// Behavior is identical to the original clear-window demo: the window
/// clears to a solid dark-blue color, Esc or closing exits cleanly
/// (`Ok`), and surface loss/validation handling matches
/// [`run_windowed`]. Implemented by delegating to `run_windowed` with a
/// callback that encodes and submits only the clear pass; the platform
/// then presents, exactly as the pre-refactor loop did.
pub fn run_clear_window(title: &str) -> Result<(), PlatformError> {
    run_windowed(title, |ctx| {
        draw_clear(ctx.device, ctx.queue, ctx.view);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_report() -> AdapterReport {
        AdapterReport {
            adapter_name: "Fake GPU 3000".to_owned(),
            adapter_type: "DiscreteGpu".to_owned(),
            backend: "vulkan".to_owned(),
            driver: "fakedriver 1.0".to_owned(),
            is_surface_compatible: true,
            max_texture_dimension_2d: 8192,
            supports_timestamp_queries: true,
        }
    }

    #[test]
    fn summary_contains_adapter_name() {
        let summary = fixture_report().summary();
        assert!(summary.contains("Fake GPU 3000"), "summary was: {summary}");
        assert!(summary.contains("vulkan"), "summary was: {summary}");
    }

    #[test]
    fn error_display_is_non_empty() {
        let errors = [
            PlatformError::NoAdapter,
            PlatformError::DeviceRequestFailed("boom".to_owned()),
            PlatformError::SurfaceCreateFailed("boom".to_owned()),
            PlatformError::WindowFailed("boom".to_owned()),
        ];
        for error in &errors {
            let text = error.to_string();
            assert!(!text.is_empty(), "empty Display for {error:?}");
            assert!(text.len() > 10, "suspiciously short Display: {text}");
        }
    }

    #[test]
    fn pick_srgb_format_prefers_srgb() {
        let formats = [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ];
        assert_eq!(
            pick_srgb_format(&formats),
            Some(wgpu::TextureFormat::Bgra8UnormSrgb)
        );
        assert_eq!(pick_srgb_format(&[wgpu::TextureFormat::Rgba8Unorm]), None);
        assert_eq!(pick_srgb_format(&[]), None);
    }

    #[test]
    fn pick_present_mode_prefers_fifo() {
        assert_eq!(
            pick_present_mode(&[wgpu::PresentMode::Mailbox, wgpu::PresentMode::Fifo,]),
            Some(wgpu::PresentMode::Fifo)
        );
        assert_eq!(
            pick_present_mode(&[wgpu::PresentMode::Mailbox]),
            Some(wgpu::PresentMode::Mailbox)
        );
        assert_eq!(pick_present_mode(&[]), None);
    }

    #[test]
    fn limits_for_backend_gl_uses_webgl2_defaults() {
        // The probed WebGL2 trap: Limits::default() is rejected by
        // the GL backend (no compute units), downlevel is accepted.
        assert_eq!(
            limits_for_backend(wgpu::Backend::Gl),
            wgpu::Limits::downlevel_webgl2_defaults()
        );
        assert_eq!(
            limits_for_adapter(&wgpu::AdapterInfo::new(
                wgpu::DeviceType::Cpu,
                wgpu::Backend::Gl
            )),
            wgpu::Limits::downlevel_webgl2_defaults()
        );
    }

    #[test]
    fn limits_for_backend_non_gl_keeps_default() {
        for backend in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Metal,
            wgpu::Backend::Dx12,
            wgpu::Backend::BrowserWebGpu,
            wgpu::Backend::Noop,
        ] {
            assert_eq!(
                limits_for_backend(backend),
                wgpu::Limits::default(),
                "backend {backend:?} must keep Limits::default()"
            );
        }
    }

    #[test]
    fn clear_color_is_solid_dark_blue() {
        let color = CLEAR_COLOR;
        assert!(color.b > color.g && color.g > color.r);
        assert_eq!(color.a, 1.0);
    }

    #[test]
    fn from_adapter_info_maps_fields() {
        let mut info = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan);
        info.name = "Test Adapter".to_owned();
        info.driver = "testdriver".to_owned();
        let features = wgpu::Features::TIMESTAMP_QUERY;
        let limits = wgpu::Limits::default();

        let report = AdapterReport::from_adapter_info(&info, features, &limits, true);

        assert_eq!(report.adapter_name, "Test Adapter");
        assert_eq!(report.adapter_type, "DiscreteGpu");
        assert_eq!(report.backend, "vulkan");
        assert_eq!(report.driver, "testdriver");
        assert!(report.is_surface_compatible);
        assert_eq!(
            report.max_texture_dimension_2d,
            limits.max_texture_dimension_2d
        );
        assert_eq!(report.max_texture_dimension_2d, 8192);
        assert!(report.supports_timestamp_queries);
    }

    #[test]
    fn from_adapter_info_falls_back_to_driver_info() {
        let mut info = wgpu::AdapterInfo::new(wgpu::DeviceType::Cpu, wgpu::Backend::Gl);
        info.name = "Soft Renderer".to_owned();
        info.driver = String::new();
        info.driver_info = "softpipe 23.0".to_owned();

        let report = AdapterReport::from_adapter_info(
            &info,
            wgpu::Features::empty(),
            &wgpu::Limits::default(),
            false,
        );

        assert_eq!(report.driver, "softpipe 23.0");
        assert_eq!(report.adapter_type, "Cpu");
        assert_eq!(report.backend, "gl");
        assert!(!report.supports_timestamp_queries);
    }
}
