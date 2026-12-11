//! Dabi Engine renderer (Tier 3): first offscreen render slice.
//!
//! Phase 1 scope (honest): an unlit / lambert-lite single-mesh renderer with
//! CPU readback, plus [`draw_mesh`] which records the same fixed pipeline
//! into a caller-supplied encoder/view (offscreen target or window
//! surface). This is **not** PBR: there are no textures, no light
//! objects, no depth buffer, and no material assets yet. A mesh is drawn
//! with one fixed pipeline whose only inputs are an `MVP` matrix and a
//! base color, supplied through a single uniform buffer per draw.
//! Both paths share the single embedded `WGSL` and uniform layout via
//! `create_mesh_pipeline`. [`draw_mesh`] creates its pipeline and its
//! vertex/index/uniform buffers on every call — a known Phase-1
//! per-frame allocation limitation; a pipeline/buffer cache is later
//! work.
//!
//! # Verified `wgpu` 31.0.1 APIs
//!
//! These were read in the local registry sources of `wgpu` 31.0.1 /
//! `wgpu-types` 31.0.1 before coding (they differ from older tutorials):
//!
//! * `Device::poll` takes `wgpu::PollType` (the `wgt::PollType` alias in
//!   `wgpu/src/api/queue.rs`); there is no `Maintain` enum any more.
//!   `PollType::wait_indefinitely()` blocks until the most recent
//!   submission completes and its callbacks have run
//!   (`wgpu-types/src/lib.rs`). That is what makes the synchronous
//!   [`OffscreenRenderer::render_mesh`] readback possible without a
//!   `pollster` dependency in library code.
//! * `CommandEncoder::copy_texture_to_buffer` takes
//!   `TexelCopyTextureInfo` / `TexelCopyBufferInfo` (`wgpu/src/api/
//!   command_encoder.rs`), and `bytes_per_row` must be a multiple of
//!   `COPY_BYTES_PER_ROW_ALIGNMENT` (256) unless the
//!   `UNRESTRICTED_BYTES_PER_ROW` feature is enabled
//!   (`wgpu-types/src/texture.rs`, `TexelCopyBufferLayout::bytes_per_row`
//!   docs; constant in `wgpu-types/src/lib.rs`).
//! * `TextureFormat::Rgba8UnormSrgb` is the render-target format; it is
//!   the sRGB variant of `Rgba8Unorm` (`wgpu-types/src/texture.rs`).
//! * `Buffer::map_async` is callback-based and `Device::poll` drives the
//!   callback (`wgpu/src/api/buffer.rs` docs), so `render_mesh` submits,
//!   maps, polls with `PollType::wait_indefinitely()`, then reads the
//!   mapped range. On the WebGPU backend `PollType::Wait` returns
//!   `PollError::CantWait`; this synchronous API therefore needs a
//!   `wgpu`-core backend (Vulkan/Metal/D3D12/GL), which is the Phase 1
//!   target. That limitation surfaces as
//!   [`RenderError::ReadbackFailed`], never as a hang in this code path:
//!   the poll loop propagates the poll error instead of spinning.

#![forbid(unsafe_code)]

use std::num::NonZeroU64;
use std::sync::mpsc;
use std::sync::mpsc::TryRecvError;

use dabi_asset_types::MeshData;
use dabi_platform::GpuDevice;

/// Re-exported `glam` matrix type (via `dabi_math`), used for the `MVP`.
pub use dabi_math::Mat4;

/// Dark-blue clear color, matching the `dabi_platform` clear-window demo.
///
/// The exact bytes this produces in an `Rgba8UnormSrgb` target are the
/// GPU's sRGB encoding of these components; callers that compare images
/// against "clear" should take the clear pixel from an empty-mesh render
/// (as the example and integration tests do) instead of guessing bytes.
pub const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.12,
    b: 0.32,
    a: 1.0,
};

/// Render-target format for this slice.
const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Errors returned by `dabi_render`.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    /// The mesh cannot be drawn: normals length mismatch (non-empty
    /// normals must parallel positions), a non-finite position or
    /// normal component, an index count that is not a multiple of 3,
    /// or an index that does not address a vertex.
    #[error("invalid mesh: {0}")]
    InvalidMesh(&'static str),
    /// Zero (or above-the-device-limit, or overflowing) image size.
    #[error("invalid image size {width}x{height}")]
    InvalidSize {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
    },
    /// GPU readback (submit / poll / map / unpack) failed.
    #[error("readback failed: {0}")]
    ReadbackFailed(String),
}

/// A tightly packed RGBA8 image produced by
/// [`OffscreenRenderer::render_mesh`].
///
/// `rgba` has exactly `width * height * 4` bytes (row padding from the
/// GPU copy is removed during readback), row-major, top row first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tight-packed RGBA bytes, 4 per pixel.
    pub rgba: Vec<u8>,
}

impl RenderedImage {
    /// Pixel at `(x, y)` (origin top-left), or `None` when out of bounds
    /// or when `rgba` is shorter than `width * height * 4` (only possible
    /// for a hand-constructed image; renderer output is always exact).
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let width_usize = usize::try_from(self.width).ok()?;
        let index =
            (usize::try_from(y).ok()? * width_usize + usize::try_from(x).ok()?).checked_mul(4)?;
        let bytes = self.rgba.get(index..index.checked_add(4)?)?;
        Some([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// Number of pixels that differ from `clear` (RGBA, four bytes).
    #[must_use]
    pub fn non_clear_pixel_count(&self, clear: [u8; 4]) -> usize {
        self.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| **pixel != clear)
            .count()
    }

    /// Encodes the image as a binary PPM (`P6`, maxval 255, RGB).
    ///
    /// Iterates whole RGBA pixels in `rgba`; a trailing partial pixel in
    /// a hand-constructed image is dropped rather than panicking.
    #[must_use]
    pub fn to_ppm_bytes(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let capacity = header.len().saturating_add(self.rgba.len() / 4 * 3);
        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(header.as_bytes());
        for pixel in self.rgba.as_chunks::<4>().0 {
            out.extend_from_slice(&pixel[..3]);
        }
        out
    }
}

/// Interleaved position+normal vertex; matches `@location(0/1)` in the
/// shader and [`VERTEX_LAYOUT`] below. `#[repr(C)]` + `Pod` gives the
/// exact byte layout the pipeline declares (stride 24, normal at 12).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}

const _: () = assert!(core::mem::size_of::<Vertex>() == 24);

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: core::mem::offset_of!(Vertex, normal) as wgpu::BufferAddress,
        shader_location: 1,
    },
];

const VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: core::mem::size_of::<Vertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &VERTEX_ATTRIBUTES,
};

/// The single uniform block: `mvp` (column-major, as `WGSL`
/// `mat4x4<f32>` expects and as `Mat4::to_cols_array` produces) followed
/// by `base_color`. 80 bytes total.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    mvp: [f32; 16],
    base_color: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<Uniforms>() == 80);

/// `min_binding_size` for the uniform entry: the `NonZeroU64` obtained
/// from the compile-time-known uniform size (80 bytes, asserted above).
const UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(80) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Embedded `WGSL` for the lambert-lite pipeline.
///
/// Scope: one fixed directional term, no textures, no light objects, no
/// `PBR`. A zero-length normal (importers substitute all-zero normals
/// when a source omits them) falls back to `+Z` instead of normalizing a
/// zero vector. `wgpu` validates this source when the pipeline is
/// created by `create_mesh_pipeline` (shared by
/// [`OffscreenRenderer::new`] and [`draw_mesh`]); invalid `WGSL` is reported by
/// `wgpu` validation at that point (this crate's shader is a fixed,
/// valid string, so that path is exercised by the pipeline creation
/// itself succeeding/failing loudly in `wgpu` logs, not by user input).
const SHADER_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    base_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = uniforms.mvp * vec4<f32>(input.position, 1.0);
    out.normal = input.normal;
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let n_len = length(input.normal);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), input.normal / n_len, n_len > 0.0);
    let light_dir = normalize(vec3<f32>(0.3, 0.7, 0.6));
    let diffuse = max(dot(n, light_dir), 0.25);
    return vec4<f32>(diffuse * uniforms.base_color.rgb, uniforms.base_color.a);
}
";

/// Aligns `width * 4` up to a multiple of
/// `COPY_BYTES_PER_ROW_ALIGNMENT` (256 bytes), the required
/// `bytes_per_row` granularity for texture-to-buffer copies.
/// Returns `None` on overflow.
fn aligned_bytes_per_row(width: u32) -> Option<u32> {
    let row_bytes = u64::from(width).checked_mul(4)?;
    let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let aligned = row_bytes.checked_add(alignment - 1)? / alignment * alignment;
    u32::try_from(aligned).ok()
}

/// Validates `mesh` for drawing. Shared by the offscreen path
/// ([`OffscreenRenderer::render_mesh`], via `build_vertices`) and by
/// [`draw_mesh`], so both reject exactly the same meshes.
fn validate_mesh(mesh: &MeshData) -> Result<(), RenderError> {
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(RenderError::InvalidMesh(
            "index count must be a multiple of 3",
        ));
    }
    if !mesh.normals.is_empty() && mesh.normals.len() != mesh.positions.len() {
        return Err(RenderError::InvalidMesh(
            "normals length must equal positions length or be empty",
        ));
    }
    if mesh
        .indices
        .iter()
        .any(|&index| usize::try_from(index).map_or(true, |i| i >= mesh.positions.len()))
    {
        return Err(RenderError::InvalidMesh(
            "index out of bounds for positions",
        ));
    }
    if mesh
        .positions
        .iter()
        .any(|p| p.iter().any(|c| !c.is_finite()))
    {
        return Err(RenderError::InvalidMesh("positions must be finite"));
    }
    if mesh
        .normals
        .iter()
        .any(|n| n.iter().any(|c| !c.is_finite()))
    {
        return Err(RenderError::InvalidMesh("normals must be finite"));
    }
    Ok(())
}

/// Validates `mesh` (via [`validate_mesh`]) and interleaves
/// positions+normals for upload.
///
/// Empty `normals` means "unknown": every vertex gets a `+Z` normal
/// (documented fallback, matching the shader's zero-normal fallback).
fn build_vertices(mesh: &MeshData) -> Result<Vec<Vertex>, RenderError> {
    validate_mesh(mesh)?;
    let normal_at =
        |i: usize| -> [f32; 3] { mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]) };
    let vertices = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, position)| Vertex {
            position: *position,
            normal: normal_at(i),
        })
        .collect();
    Ok(vertices)
}

/// GPU resources for one draw call inside `render_mesh`.
struct DrawData {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    index_count: u32,
}

/// The shared lambert-lite pipeline plus its uniform bind-group layout.
///
/// Single source of truth for both draw paths: the offscreen renderer
/// builds one of these for [`TARGET_FORMAT`] at construction, while
/// [`draw_mesh`] builds one per call for the caller's target `format`
/// (offscreen `Rgba8UnormSrgb` or a surface format). Both use the one
/// embedded [`SHADER_WGSL`] and the one [`Uniforms`] layout.
struct MeshPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

fn create_mesh_pipeline(device: &wgpu::Device, format: wgpu::TextureFormat) -> MeshPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dabi lambert-lite shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi uniforms layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(UNIFORM_BUFFER_SIZE),
            },
            count: None,
        }],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi lambert-lite layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi lambert-lite pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(VERTEX_LAYOUT)],
        },
        // Triangle list; cull_mode None (double-sided) for Phase 1 so
        // winding order of imported/synthetic meshes cannot make a
        // mesh vanish. No depth attachment/stencil in this slice.
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    MeshPipeline {
        pipeline,
        bind_group_layout,
    }
}

fn upload_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &'static str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    // In-memory slice lengths always fit in `u64` on supported targets.
    let size = u64::try_from(bytes.len()).expect("buffer length fits u64");
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

/// Uploads vertex/index/uniform buffers and builds the bind group for
/// one draw. Shared by the offscreen path and [`draw_mesh`]; `vertices`
/// must already have passed [`validate_mesh`] (via `build_vertices`).
#[allow(clippy::too_many_arguments)]
fn prepare_draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    vertices: &[Vertex],
    indices: &[u32],
    mvp: Mat4,
    base_color: [f32; 4],
) -> Result<DrawData, RenderError> {
    let index_count = u32::try_from(indices.len())
        .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
    let vertex_buffer = upload_buffer(
        device,
        queue,
        "dabi vertices",
        bytemuck::cast_slice(vertices),
        wgpu::BufferUsages::VERTEX,
    );
    let index_buffer = upload_buffer(
        device,
        queue,
        "dabi indices",
        bytemuck::cast_slice(indices),
        wgpu::BufferUsages::INDEX,
    );
    let uniforms = Uniforms {
        mvp: mvp.to_cols_array(),
        base_color,
    };
    let uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi uniforms",
        bytemuck::bytes_of(&uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi uniforms"),
        layout: bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniform_buffer,
                offset: 0,
                size: Some(UNIFORM_BUFFER_SIZE),
            }),
        }],
    });
    Ok(DrawData {
        vertex_buffer,
        index_buffer,
        bind_group,
        index_count,
    })
}

/// Offscreen renderer holding one lambert-lite pipeline.
///
/// Created from a [`GpuDevice`]; the `wgpu` device/queue handles are
/// cloned, so the originating `GpuDevice` may be dropped afterwards.
pub struct OffscreenRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    mesh_pipeline: MeshPipeline,
}

impl OffscreenRenderer {
    /// Creates the renderer and its pipeline on `gpu`'s device.
    ///
    /// The pipeline comes from the shared `create_mesh_pipeline` (the
    /// same `WGSL`/uniform layout [`draw_mesh`] uses), specialised to
    /// the offscreen [`TARGET_FORMAT`]. The fixed embedded `WGSL` is
    /// validated by `wgpu` during pipeline creation. In `wgpu` 31
    /// `create_render_pipeline` returns a handle directly (no
    /// `Result`), so shader/validation errors surface via `wgpu`'s
    /// error reporting rather than a returned error here.
    #[must_use]
    pub fn new(gpu: &GpuDevice) -> Self {
        let device = gpu.device().clone();
        let queue = gpu.queue().clone();
        let mesh_pipeline = create_mesh_pipeline(&device, TARGET_FORMAT);
        Self {
            device,
            queue,
            mesh_pipeline,
        }
    }

    fn validate_size(&self, width: u32, height: u32) -> Result<(), RenderError> {
        let invalid = || RenderError::InvalidSize { width, height };
        if width == 0 || height == 0 {
            return Err(invalid());
        }
        let limits = self.device.limits();
        if width > limits.max_texture_dimension_2d || height > limits.max_texture_dimension_2d {
            return Err(invalid());
        }
        // The padded readback size must not overflow either.
        let padded = aligned_bytes_per_row(width)
            .and_then(|bytes| u64::from(bytes).checked_mul(u64::from(height)));
        if padded.is_none() {
            return Err(invalid());
        }
        Ok(())
    }

    fn prepare_draw(
        &self,
        vertices: &[Vertex],
        indices: &[u32],
        mvp: Mat4,
        base_color: [f32; 4],
    ) -> Result<DrawData, RenderError> {
        prepare_draw(
            &self.device,
            &self.queue,
            &self.mesh_pipeline.bind_group_layout,
            vertices,
            indices,
            mvp,
            base_color,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_and_submit(
        &self,
        view: &wgpu::TextureView,
        draw: Option<&DrawData>,
        output: &wgpu::Texture,
        readback: &wgpu::Buffer,
        bytes_per_row: u32,
        width: u32,
        height: u32,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi offscreen encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi offscreen pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(draw) = draw {
                pass.set_pipeline(&self.mesh_pipeline.pipeline);
                pass.set_bind_group(0, &draw.bind_group, &[]);
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..draw.index_count, 0, 0..1);
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn readback(
        &self,
        buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        loop {
            match receiver.try_recv() {
                Ok(Ok(())) => break,
                Ok(Err(error)) => {
                    return Err(RenderError::ReadbackFailed(format!(
                        "buffer mapping failed: {error}"
                    )));
                }
                Err(TryRecvError::Empty) => {
                    self.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(|error| {
                            RenderError::ReadbackFailed(format!(
                                "device poll failed while waiting for readback: {error}"
                            ))
                        })?;
                }
                Err(TryRecvError::Disconnected) => {
                    return Err(RenderError::ReadbackFailed(
                        "readback callback channel disconnected".to_owned(),
                    ));
                }
            }
        }

        let width_usize = usize::try_from(width)
            .map_err(|_| RenderError::ReadbackFailed("image width overflow".to_owned()))?;
        let height_usize = usize::try_from(height)
            .map_err(|_| RenderError::ReadbackFailed("image height overflow".to_owned()))?;
        let bytes_per_row = aligned_bytes_per_row(width).ok_or_else(|| {
            RenderError::ReadbackFailed("aligned bytes-per-row overflow".to_owned())
        })?;
        let padded_row = usize::try_from(bytes_per_row).map_err(|_| {
            RenderError::ReadbackFailed("aligned bytes-per-row overflow".to_owned())
        })?;
        let row_bytes = width_usize
            .checked_mul(4)
            .ok_or_else(|| RenderError::ReadbackFailed("row size overflow".to_owned()))?;

        let view = buffer.get_mapped_range(..).map_err(|error| {
            RenderError::ReadbackFailed(format!("mapped range unavailable: {error:?}"))
        })?;
        let capacity = row_bytes
            .checked_mul(height_usize)
            .ok_or_else(|| RenderError::ReadbackFailed("image size overflow".to_owned()));
        let capacity = match capacity {
            Ok(capacity) => capacity,
            Err(error) => {
                drop(view);
                buffer.unmap();
                return Err(error);
            }
        };
        let mut rgba = Vec::with_capacity(capacity);
        let rows = view
            .chunks(padded_row)
            .take(height_usize)
            .map(|row| row.get(..row_bytes))
            .collect::<Option<Vec<&[u8]>>>();
        let rows = match rows {
            Some(rows) if rows.len() == height_usize => rows,
            _ => {
                drop(view);
                buffer.unmap();
                return Err(RenderError::ReadbackFailed(
                    "mapped readback shorter than padded image".to_owned(),
                ));
            }
        };
        for row in rows {
            rgba.extend_from_slice(row);
        }
        drop(view);
        buffer.unmap();
        Ok(rgba)
    }

    /// Renders `mesh` offscreen and reads the result back on the CPU.
    ///
    /// Synchronous: submits the work, then blocks in
    /// `Device::poll(PollType::wait_indefinitely())` (the `wgpu` 31
    /// replacement for the removed `Maintain::Wait`) until the mapping
    /// callback fires. See the crate docs for the backend limitation.
    ///
    /// An empty mesh (or a mesh with no indices) produces a pure
    /// [`CLEAR_COLOR`] image. `width`/`height` are in pixels and must be
    /// non-zero (and within the device texture limit).
    pub fn render_mesh(
        &self,
        mesh: &MeshData,
        mvp: Mat4,
        base_color: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
        self.validate_size(width, height)?;
        let vertices = build_vertices(mesh)?;

        let bytes_per_row =
            aligned_bytes_per_row(width).ok_or(RenderError::InvalidSize { width, height })?;
        let padded_size = u64::from(bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or(RenderError::InvalidSize { width, height })?;

        let output = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi offscreen target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dabi readback"),
            size: padded_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let draw = if vertices.is_empty() || mesh.indices.is_empty() {
            None
        } else {
            Some(self.prepare_draw(&vertices, &mesh.indices, mvp, base_color)?)
        };

        self.encode_and_submit(
            &view,
            draw.as_ref(),
            &output,
            &readback,
            bytes_per_row,
            width,
            height,
        );

        let rgba = self.readback(&readback, width, height)?;
        Ok(RenderedImage {
            width,
            height,
            rgba,
        })
    }
}

/// Records a draw of `mesh` into the caller-supplied `encoder` for the
/// target `view`.
///
/// This is the surface/offscreen-target counterpart of
/// [`OffscreenRenderer::render_mesh`]: it uses the same shared
/// `create_mesh_pipeline` pipeline (single embedded `WGSL`, single
/// [`Uniforms`] layout) and the same [`validate_mesh`] validation, but
/// it does not create a target texture, submit, or read back.
///
/// Contract and Phase-1 limitations:
///
/// * `format` must match `view`'s texture format (e.g.
///   `Rgba8UnormSrgb` for an offscreen target, or the surface format
///   reported by `dabi_platform`'s draw context for a window). A
///   mismatch is a `wgpu` validation error at submit time, not a
///   returned error here.
/// * The pipeline, vertex/index/uniform buffers, and bind group are
///   created on **every call** (no pipeline/buffer cache yet) — a known
///   Phase-1 per-frame allocation inefficiency.
/// * A render pass is begun with `LoadOp::Clear(CLEAR_COLOR)` /
///   `StoreOp::Store`. An empty (or index-less) mesh records only that
///   clear pass, matching `render_mesh`'s clear-only behaviour.
/// * This function does **not** submit `encoder` and never presents;
///   the caller owns the encoder, submits it, and (for a window)
///   presents afterwards.
#[allow(clippy::too_many_arguments)]
pub fn draw_mesh(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    mesh: &MeshData,
    mvp: Mat4,
    base_color: [f32; 4],
) -> Result<(), RenderError> {
    let vertices = build_vertices(mesh)?;
    let mesh_pipeline = create_mesh_pipeline(device, format);
    let draw = if vertices.is_empty() || mesh.indices.is_empty() {
        None
    } else {
        Some(prepare_draw(
            device,
            queue,
            &mesh_pipeline.bind_group_layout,
            &vertices,
            &mesh.indices,
            mvp,
            base_color,
        )?)
    };
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi mesh pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(draw) = draw.as_ref() {
            pass.set_pipeline(&mesh_pipeline.pipeline);
            pass.set_bind_group(0, &draw.bind_group, &[]);
            pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle_mesh() -> MeshData {
        MeshData {
            name: "test triangle".to_owned(),
            positions: vec![[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.0, 0.8, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
            bounds_min: [-0.8, -0.8, 0.0],
            bounds_max: [0.8, 0.8, 0.0],
        }
    }

    #[test]
    fn clear_color_is_solid_dark_blue() {
        let color = CLEAR_COLOR;
        assert!(color.b > color.g && color.g > color.r);
        assert_eq!(color.a, 1.0);
    }

    #[test]
    fn build_vertices_interleaves_and_defaults_normals() {
        let mut mesh = triangle_mesh();
        mesh.normals.clear();
        let vertices = build_vertices(&mesh).expect("valid mesh");
        assert_eq!(vertices.len(), 3);
        assert_eq!(vertices[0].position, [-0.8, -0.8, 0.0]);
        assert_eq!(vertices[0].normal, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn build_vertices_rejects_normals_length_mismatch() {
        let mut mesh = triangle_mesh();
        mesh.normals = vec![[0.0, 0.0, 1.0]];
        assert!(matches!(
            build_vertices(&mesh),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn validate_mesh_accepts_triangle_and_rejects_bad_normals() {
        // Shared by render_mesh (via build_vertices) and draw_mesh.
        assert!(validate_mesh(&triangle_mesh()).is_ok());
        let mut mesh = triangle_mesh();
        mesh.normals = vec![[0.0, 0.0, 1.0]; 2];
        assert!(matches!(
            validate_mesh(&mesh),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn build_vertices_rejects_partial_index_triple() {
        let mut mesh = triangle_mesh();
        mesh.indices = vec![0, 1];
        assert!(matches!(
            build_vertices(&mesh),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn build_vertices_rejects_out_of_bounds_index() {
        let mut mesh = triangle_mesh();
        mesh.indices = vec![0, 1, 3];
        assert!(matches!(
            build_vertices(&mesh),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn build_vertices_rejects_non_finite_position() {
        let mut mesh = triangle_mesh();
        mesh.positions[1] = [f32::NAN, 0.0, 0.0];
        assert!(matches!(
            build_vertices(&mesh),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn build_vertices_accepts_empty_mesh() {
        let vertices = build_vertices(&MeshData::default()).expect("empty mesh is clear-only");
        assert_eq!(vertices, [] as [Vertex; 0]);
    }

    #[test]
    fn aligned_bytes_per_row_rounds_up_to_256() {
        assert_eq!(aligned_bytes_per_row(1), Some(256));
        assert_eq!(aligned_bytes_per_row(64), Some(256));
        assert_eq!(aligned_bytes_per_row(65), Some(512));
        assert_eq!(aligned_bytes_per_row(256), Some(1024));
    }

    #[test]
    fn rendered_image_helpers() {
        let image = RenderedImage {
            width: 2,
            height: 1,
            rgba: vec![10, 20, 30, 255, 10, 20, 30, 255],
        };
        assert_eq!(image.pixel(0, 0), Some([10, 20, 30, 255]));
        assert_eq!(image.pixel(1, 0), Some([10, 20, 30, 255]));
        assert_eq!(image.pixel(2, 0), None);
        assert_eq!(image.pixel(0, 1), None);
        assert_eq!(image.non_clear_pixel_count([10, 20, 30, 255]), 0);
        assert_eq!(image.non_clear_pixel_count([0, 0, 0, 255]), 2);
        let expected: Vec<u8> = b"P6\n2 1\n255\n\x0a\x14\x1e\x0a\x14\x1e".to_vec();
        assert_eq!(image.to_ppm_bytes(), expected);
    }

    #[test]
    fn error_display_is_non_empty() {
        let errors = [
            RenderError::InvalidMesh("bad mesh"),
            RenderError::InvalidSize {
                width: 0,
                height: 64,
            },
            RenderError::ReadbackFailed("boom".to_owned()),
        ];
        for error in &errors {
            let text = error.to_string();
            assert!(!text.is_empty(), "empty Display for {error:?}");
            assert!(text.len() > 10, "suspiciously short Display: {text}");
        }
    }
}
