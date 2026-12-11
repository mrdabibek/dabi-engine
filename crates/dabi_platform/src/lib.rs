//! Dabi Engine platform (Tier 1): windowing and GPU capability detection.
//!
//! Phase 1 slice scope (honest): adapter enumeration, headless device
//! creation, and a clear-only window demo. There is no render graph and
//! no mesh rendering yet.
//!
//! APIs were verified against the pinned sources of `wgpu` 31.0.1 and
//! `winit` 0.30.13 in the local cargo registry (see the crate report):
//! `InstanceDescriptor::new_without_display_handle()`,
//! `Instance::enumerate_adapters` / `request_adapter` returning futures,
//! `Adapter::request_device` returning a future of `(Device, Queue)`,
//! `TextureFormat::has_srgb_suffix()`, `Queue::present`, and
//! `ApplicationHandler` with `ActiveEventLoop::create_window`.
//!
//! `wgpu` 31 `CurrentSurfaceTexture` has no `OutOfMemory` variant
//! (checked in `wgpu/src/api/surface_texture.rs`). Out-of-memory or
//! validation failures while acquiring a surface frame surface as
//! `CurrentSurfaceTexture::Validation` (or a lost device), which this
//! crate treats as fatal: the error is stashed, the event loop exits,
//! `run_clear_window` returns it as `PlatformError::SurfaceCreateFailed`,
//! and the `gpu_probe` example maps that to exit code 1. `Lost` and
//! `Outdated` frames are handled by reconfiguring the surface;
//! `Timeout` and `Occluded` frames are skipped.

#![forbid(unsafe_code)]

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

fn new_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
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
            required_limits: wgpu::Limits::default(),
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
    let instance = new_instance();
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
    let instance = new_instance();
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    let adapter = adapters
        .into_iter()
        .next()
        .ok_or(PlatformError::NoAdapter)?;
    device_from_adapter(&adapter, false).await
}

fn pick_srgb_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    formats
        .iter()
        .copied()
        .find(wgpu::TextureFormat::has_srgb_suffix)
}

fn pick_present_mode(modes: &[wgpu::PresentMode]) -> Option<wgpu::PresentMode> {
    if modes.contains(&wgpu::PresentMode::Fifo) {
        Some(wgpu::PresentMode::Fifo)
    } else {
        modes.first().copied()
    }
}

/// Solid dark-blue clear color used by the windowed demo.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.12,
    b: 0.32,
    a: 1.0,
};

fn draw_clear(device: &wgpu::Device, queue: &wgpu::Queue, frame: wgpu::SurfaceTexture) {
    let view = frame
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi clear encoder"),
    });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi clear pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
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
    queue.present(frame);
}

enum FrameOutcome {
    Draw(wgpu::SurfaceTexture, bool),
    Skip,
    Reconfigure,
    FatalValidation,
}

struct ClearWindowApp {
    title: String,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    surface_format: Option<wgpu::TextureFormat>,
    present_mode: Option<wgpu::PresentMode>,
    alpha_mode: Option<wgpu::CompositeAlphaMode>,
    error: Option<PlatformError>,
}

impl ClearWindowApp {
    fn new(title: &str) -> Self {
        Self {
            title: title.to_owned(),
            window: None,
            surface: None,
            device: None,
            queue: None,
            surface_format: None,
            present_mode: None,
            alpha_mode: None,
            error: None,
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: PlatformError) {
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
                let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref())
                else {
                    return;
                };
                draw_clear(device, queue, frame);
                if suboptimal {
                    self.configure(size);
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

impl ApplicationHandler for ClearWindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.error.is_some() {
            return;
        }

        let window = match event_loop.create_window(
            Window::default_attributes()
                .with_title(self.title.clone())
                .with_inner_size(PhysicalSize::new(800, 600)),
        ) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                self.fail(event_loop, PlatformError::WindowFailed(error.to_string()));
                return;
            }
        };

        let instance = new_instance();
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

        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })) {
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
        let gpu = match pollster::block_on(device_from_adapter(&adapter, is_surface_compatible)) {
            Ok(gpu) => gpu,
            Err(error) => {
                self.fail(event_loop, error);
                return;
            }
        };
        eprintln!("dabi_platform: {}", gpu.report().summary());
        let GpuDevice { device, queue, .. } = gpu;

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

/// Run a clear-only window titled `title`.
///
/// The window clears to a solid dark-blue color. Esc or closing the
/// window exits cleanly (`Ok`). Surface `Lost`/`Outdated` frames are
/// recovered by reconfiguring; `Timeout`/`Occluded` frames are
/// skipped. A fatal surface validation error (the `wgpu` 31 path for
/// out-of-memory during frame acquisition) is returned as
/// `PlatformError::SurfaceCreateFailed` after the loop exits.
pub fn run_clear_window(title: &str) -> Result<(), PlatformError> {
    let event_loop =
        EventLoop::new().map_err(|error| PlatformError::WindowFailed(error.to_string()))?;
    let mut app = ClearWindowApp::new(title);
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
