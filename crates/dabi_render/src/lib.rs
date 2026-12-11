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
//! `create_mesh_pipeline_from`. [`draw_mesh`] creates its pipeline and its
//! vertex/index/uniform buffers on every call — a known Phase-1
//! per-frame allocation limitation; a pipeline/buffer cache is later
//! work.
//!
//! GPU skinning slice: a second, coexisting pipeline
//! ([`SKINNED_WGSL`] / [`create_skinned_pipeline_from`]) whose vertex
//! stage blends up to four joint matrices per vertex
//! (`Σ wᵢ · skin_matrices[jᵢ]`, weights used verbatim) from a
//! read-only storage buffer bound at `@group(0) @binding(1)` — a
//! runtime-sized `array<mat4x4<f32>>`, so the buffer is sized by the
//! caller's joint-matrix slice, capped at [`MAX_JOINTS`] (256) with
//! CPU validation of every joint index/weight before upload. The
//! original lambert-lite pipeline, its `WGSL`, and its 24-byte
//! position+normal vertex layout are unchanged (non-skinned renders
//! are byte-identical); skinned draws go through [`draw_mesh_skinned`]
//! / [`OffscreenRenderer::render_mesh_skinned`] /
//! [`OffscreenRenderer::render_skinned_texture`], with their own
//! magenta fallback ([`SKINNED_FALLBACK_WGSL`]) whose vertex inputs
//! match the skinned buffers. Verified against the local `wgpu`
//! 30.0.2 registry sources: `BufferBindingType::Storage { read_only }`
//! (`wgpu-types/src/binding.rs`), runtime-sized storage arrays
//! (`array<vec4<f32>>` example in the same file), and
//! `VertexFormat::Uint32x4` (used in `wgpu/src/backend/webgpu.rs`).
//!
//! Multi-mesh slice (additive): [`MeshDraw`] batches drawn through
//! [`draw_meshes`] / [`OffscreenRenderer::render_meshes_offscreen`] /
//! [`OffscreenRenderer::render_meshes_texture`] record one clear then
//! load the target for every later draw (via the additive
//! [`draw_mesh_with_load`] / [`draw_mesh_skinned_with_load`], which
//! [`draw_mesh`] / [`draw_mesh_skinned`] delegate to with `Clear`), so
//! several meshes accumulate in one texture/encoder in caller order
//! (painter's order; there is still no depth buffer).
//!
//! 2D sprite slice (additive, v1 single-quad draws): a textured quad
//! drawn through [`SpriteRenderer`] / [`SpriteTexture`] (single draw
//! via [`SpriteRenderer::draw_sprite`], or many draws in one pass via
//! [`SpriteRenderer::draw_sprites`] / [`SpriteRenderer::render_sprites`]
//! taking `&[SpriteDraw]`). The quad is
//! **generated in the vertex shader** from `@builtin(vertex_index)`
//! (unit quad centred on the origin, `-0.5..=0.5` positions, `0..=1`
//! UVs, two triangles = 6 vertices), so sprite draws need no vertex
//! or index buffers at all in v1; the caller supplies the model-view-
//! projection (see [`sprite_mvp`] for a `Transform2` → `Mat4`
//! conversion), a tint, and a UV rectangle (offset + size in `0..=1`
//! texture space, for atlas sub-rects). The pipeline has the same
//! checked-compilation + magenta-fallback contract as the mesh
//! pipelines ([`SPRITE_WGSL`] / [`SPRITE_FALLBACK_WGSL`], whose I/O
//! matches the shader-generated quad). The batched path records
//! **one** `Clear(CLEAR_COLOR)` pass and then one draw per
//! [`SpriteDraw`], in caller order (later `REPLACE` writes win where
//! quads overlap — there is no depth buffer, no texture sorting, and
//! no atlas merging yet); an empty batch still records that clear
//! pass. The single-draw [`SpriteRenderer::draw_sprite`] keeps its
//! historical behaviour (its own `Clear(CLEAR_COLOR)` pass per call,
//! like [`draw_mesh`]) for back-compatibility — repeated `draw_sprite`
//! calls into one encoder would clear each other, so multi-sprite
//! targets should use the batched API. Known remaining v1
//! limitations: one uniform buffer + bind group is still created per
//! draw (batched or not), and no mipmaps (single-level
//! `Rgba8UnormSrgb` textures, linear filtering without mip
//! sampling). Blending is selected per renderer ([`SpriteBlend`]):
//! the default `Replace` writes tint alpha as-is; the additive
//! `Alpha` variant (ADR-0012 Decision 5 prerequisite for `dabi_ui`
//! glyph atlases) alpha-blends, back-compatibly.
//!
//! Shader validation / fallback (spec §7, Phase 1 gate slice): every
//! pipeline is built from a shader module compiled through
//! `compile_shader_checked`, which merges **both** wgpu diagnostic
//! channels — a `Validation` error scope around creation and
//! `ShaderModule::get_compilation_info`. `wgpu` documents that the
//! error scope does *not* carry detailed shader-creation errors, so
//! compilation info is authoritative for `WGSL` errors; the scope
//! channel catches pipeline-descriptor validation instead. If the
//! candidate source has errors, [`build_pipeline_with_fallback`]
//! rebuilds the pipeline from `FALLBACK_WGSL` (opaque magenta) —
//! magenta is used only when no valid variant exists for that
//! pipeline creation. **Limitation:** this slice proves
//! detection + magenta at pipeline-creation time only; "keep previous
//! known-good shader on edit" (editor hot-reload) is still future work
//! (see `docs/research/shader-error-fallback-design.md`).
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
//! * `Device::push_error_scope(ErrorFilter::Validation)` +
//!   `ErrorScopeGuard::pop()` and `ShaderModule::get_compilation_info()`
//!   both return futures (`wgpu/src/api/device.rs`,
//!   `wgpu/src/api/shader_module.rs`). Verified in the local
//!   `wgpu_core` backend source (`wgpu/src/backend/wgpu_core.rs`):
//!   `pop_error_scope` is `Box::pin(ready(pop_error_scope_checked(..)))`
//!   and `get_compilation_info` is
//!   `Box::pin(ready(compilation_info().clone()))` — already-ready
//!   futures, so no executor/`pollster` dependency is needed in
//!   library code. `poll_future_blocking` polls once and, only if
//!   still pending, drives `Device::poll(PollType::wait_indefinitely())`
//!   (the same loop as the readback path). On the WebGPU backend that
//!   poll returns `PollError::CantWait`; the helper then returns
//!   `None` instead of hanging and the caller records a diagnostic
//!   error (which selects the magenta fallback) — the same backend
//!   caveat as the readback path above.

#![forbid(unsafe_code)]

use std::future::Future;
use std::num::NonZeroU64;
use std::sync::mpsc;
use std::sync::mpsc::TryRecvError;
use std::task::{Context, Poll};

use dabi_asset_types::MeshData;
use dabi_platform::GpuDevice;

/// Re-exported `glam` matrix type (via `dabi_math`), used for the `MVP`.
pub use dabi_math::Mat4;
/// Re-exported 2D transform (via `dabi_math`), converted to a sprite
/// `MVP` by [`sprite_mvp`].
pub use dabi_math::Transform2;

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
    /// A sprite texture cannot be created from the given inputs
    /// (zero dimensions, a size that overflows, or an RGBA byte
    /// length that is not exactly `width * height * 4`).
    #[error("invalid texture: {0}")]
    InvalidTexture(&'static str),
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

/// Diagnostics collected while compiling a shader candidate.
///
/// Messages come from `ShaderModule::get_compilation_info` (formatted
/// `line:col: message` when a source location is available; the
/// column is `wgpu`'s 1-based byte column from `SourceLocation`,
/// which editors must convert if they need character columns) plus
/// any `wgpu::Error` captured by a `Validation` error scope (see
/// `compile_shader_checked` for which channel catches what).
/// `Info`-type compilation messages are surfaced in `warnings` so
/// they are never silently hidden.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShaderDiagnostics {
    /// Error-severity messages (compilation errors and captured
    /// validation errors), formatted as documented above.
    pub errors: Vec<String>,
    /// Warning/info-severity compilation messages.
    pub warnings: Vec<String>,
}

impl ShaderDiagnostics {
    /// `true` when compilation/validation produced at least one error.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// Formats one `CompilationMessage` as
    /// `line_number:line_position: message`, or just `message` when
    /// the message carries no source location.
    fn format_compilation_message(message: &wgpu::CompilationMessage) -> String {
        match &message.location {
            Some(location) => format!(
                "{}:{}: {}",
                location.line_number, location.line_position, message.message
            ),
            None => message.message.clone(),
        }
    }

    fn record_compilation_message(&mut self, message: &wgpu::CompilationMessage) {
        let formatted = Self::format_compilation_message(message);
        match message.message_type {
            wgpu::CompilationMessageType::Error => self.errors.push(formatted),
            wgpu::CompilationMessageType::Warning | wgpu::CompilationMessageType::Info => {
                self.warnings.push(formatted);
            }
        }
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

/// Maximum number of joint matrices accepted by the skinned path
/// ([`MAX_JOINTS`]): the storage buffer is uploaded per draw sized to
/// the caller's slice, but joint counts above this cap are rejected
/// on the CPU before any upload (v1 bound; Fox uses 24).
pub const MAX_JOINTS: usize = 256;

/// Interleaved position+normal+joints+weights vertex for the skinned
/// pipeline; matches `@location(0..3)` in [`SKINNED_WGSL`] and
/// [`SKINNED_VERTEX_LAYOUT`] below (stride 56, joints at 24, weights
/// at 40). `joints` are validated indices into the caller's
/// joint-matrix slice; `weights` are used verbatim (not renormalized).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinnedVertex {
    position: [f32; 3],
    normal: [f32; 3],
    joints: [u32; 4],
    weights: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<SkinnedVertex>() == 56);

const SKINNED_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: core::mem::offset_of!(SkinnedVertex, normal) as wgpu::BufferAddress,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32x4,
        offset: core::mem::offset_of!(SkinnedVertex, joints) as wgpu::BufferAddress,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: core::mem::offset_of!(SkinnedVertex, weights) as wgpu::BufferAddress,
        shader_location: 3,
    },
];

const SKINNED_VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: core::mem::size_of::<SkinnedVertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &SKINNED_VERTEX_ATTRIBUTES,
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
/// zero vector. The source is validated by `compile_shader_checked`
/// when the pipeline is created (shared by [`OffscreenRenderer::new`]
/// and [`draw_mesh`] via [`build_pipeline_with_fallback`]); on any
/// error diagnostic the magenta [`FALLBACK_WGSL`] pipeline is used
/// instead and the diagnostics are stored on the renderer.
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

/// Magenta fallback `WGSL`, same vertex/fragment I/O and uniform
/// layout as [`SHADER_WGSL`] (position+normal in, `@group(0)
/// @binding(0)` uniforms). The vertex stage applies the same `MVP`,
/// so a fallback mesh is transformed like the real one; the fragment
/// stage ignores lighting/base color and outputs opaque magenta
/// `vec4(1.0, 0.0, 1.0, 1.0)`. Used only when the candidate shader
/// failed validation and no valid variant exists for that pipeline
/// creation (spec §7; magenta must never hide diagnostics — the
/// candidate's diagnostics are stored by the caller).
const FALLBACK_WGSL: &str = r"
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
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
";

/// Embedded `WGSL` for the GPU-skinning pipeline: the same
/// lambert-lite fragment stage as [`SHADER_WGSL`], but the vertex
/// stage blends the position/normal by up to four joint matrices
/// (`skin = Σ wᵢ · skin_matrices[jᵢ]`, weights verbatim) read from a
/// read-only storage buffer (`@group(0) @binding(1)`, runtime-sized
/// `array<mat4x4<f32>>` — sized by the uploaded buffer, whose length
/// the CPU capped at [`MAX_JOINTS`]). `SHADER_WGSL` above is left
/// untouched so the non-skinned path stays byte-identical.
const SKINNED_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    base_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> skin_matrices: array<mat4x4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) joints: vec4<u32>,
    @location(3) weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var skin = input.weights.x * skin_matrices[input.joints.x];
    skin += input.weights.y * skin_matrices[input.joints.y];
    skin += input.weights.z * skin_matrices[input.joints.z];
    skin += input.weights.w * skin_matrices[input.joints.w];
    var out: VertexOutput;
    let skinned_position = skin * vec4<f32>(input.position, 1.0);
    out.position = uniforms.mvp * skinned_position;
    out.normal = (skin * vec4<f32>(input.normal, 0.0)).xyz;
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

/// Magenta fallback for the skinned pipeline: same vertex inputs as
/// [`SKINNED_WGSL`] (position+normal+joints+weights, so it can be fed
/// the skinned vertex buffers) and the same `@group(0)` bindings
/// (the storage buffer is declared but ignored — the `MVP` applies
/// to the unskinned position); the fragment stage outputs opaque
/// magenta. Used only when the skinned candidate failed validation
/// (see [`build_skinned_pipeline_with_fallback`]).
const SKINNED_FALLBACK_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    base_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> skin_matrices: array<mat4x4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) joints: vec4<u32>,
    @location(3) weights: vec4<f32>,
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
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
";

/// The sprite uniform block: `mvp` (column-major, as WGSL
/// `mat4x4<f32>` expects) followed by `tint` and `uv_rect`
/// (`offset_xy`, `size_xy` in `0..=1` texture space). 96 bytes total.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SpriteUniforms {
    mvp: [f32; 16],
    tint: [f32; 4],
    uv_rect: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<SpriteUniforms>() == 96);

/// `min_binding_size` for the sprite uniform entry (96 bytes,
/// asserted above).
const SPRITE_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(96) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Embedded `WGSL` for the 2D sprite pipeline.
///
/// The quad is generated in the vertex stage from
/// `@builtin(vertex_index)`: six vertices (two triangles) with
/// positions in `-0.5..=0.5` (centred on the origin, unit size) and
/// UVs in `0..=1`, where UV `(0, 0)` is the texture's first uploaded
/// row (top-left of the image) mapped to the quad's `+Y` edge, so an
/// axis-aligned sprite appears upright. There are deliberately **no
/// vertex inputs** (`@location` attributes): sprite draws need no
/// vertex/index buffers in v1. Bindings: `@group(0) @binding(0)`
/// uniforms (`mvp`/`tint`/`uv_rect`), `@binding(1)` sampled texture,
/// `@binding(2)` filtering sampler. The fragment stage samples
/// `uv_rect.xy + uv * uv_rect.zw` and multiplies by `tint` (both
/// operands are in linear space: the `Rgba8UnormSrgb` texture
/// decodes on sample and an `Rgba8UnormSrgb` target re-encodes, so a
/// `0.5` tint factor lands at sRGB `~0.735`, not byte `0.5`).
/// Validated by `compile_shader_checked` via
/// [`create_sprite_pipeline_from`]; on error the magenta
/// [`SPRITE_FALLBACK_WGSL`] pipeline is used instead.
pub const SPRITE_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    tint: vec4<f32>,
    uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5), vec2<f32>(-0.5, -0.5),
        vec2<f32>(0.5, 0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, -0.5),
    );
    let uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    var out: VertexOutput;
    out.position = uniforms.mvp * vec4<f32>(positions[vertex_index], 0.0, 1.0);
    out.uv = uvs[vertex_index];
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let uv = uniforms.uv_rect.xy + input.uv * uniforms.uv_rect.zw;
    return textureSample(tex, samp, uv) * uniforms.tint;
}
";

/// Magenta fallback for the sprite pipeline: same shader-generated
/// quad and same `@group(0)` bindings as [`SPRITE_WGSL`] (the
/// texture/sampler are declared but unused, so the fallback can be
/// fed the sprite bind groups without a layout mismatch); the
/// fragment stage outputs opaque magenta. Used only when the sprite
/// candidate failed validation (see
/// `build_sprite_pipeline_with_fallback`).
pub const SPRITE_FALLBACK_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    tint: vec4<f32>,
    uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5), vec2<f32>(-0.5, -0.5),
        vec2<f32>(0.5, 0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, -0.5),
    );
    let uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    var out: VertexOutput;
    out.position = uniforms.mvp * vec4<f32>(positions[vertex_index], 0.0, 1.0);
    out.uv = uvs[vertex_index];
    return out;
}

@fragment
fn fs_main(_input: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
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

/// Validates the mesh-side skinning data of `mesh` (shared by
/// [`validate_skinned_mesh`] and [`build_skinned_vertices`]): the
/// mesh must pass [`validate_mesh`], carry skinning data
/// (`joint_indices` non-empty, i.e. `mesh.has_skinning()`), have
/// `joint_indices`/`joint_weights` parallel to `positions`, and have
/// only finite weight components.
fn validate_skinned_mesh_data(mesh: &MeshData) -> Result<(), RenderError> {
    validate_mesh(mesh)?;
    if !mesh.has_skinning() {
        return Err(RenderError::InvalidMesh(
            "mesh has no skinning data (joint_indices is empty)",
        ));
    }
    if mesh.joint_indices.len() != mesh.positions.len() {
        return Err(RenderError::InvalidMesh(
            "joint_indices length must equal positions length",
        ));
    }
    if mesh.joint_weights.len() != mesh.joint_indices.len() {
        return Err(RenderError::InvalidMesh(
            "joint_weights length must equal joint_indices length",
        ));
    }
    if mesh
        .joint_weights
        .iter()
        .any(|w| w.iter().any(|c| !c.is_finite()))
    {
        return Err(RenderError::InvalidMesh("joint weights must be finite"));
    }
    Ok(())
}

/// Validates `mesh` + `joint_matrices` for a skinned draw: mesh-side
/// checks (see [`validate_skinned_mesh_data`]) plus the matrix slice
/// must be non-empty, at most [`MAX_JOINTS`] entries, all finite, and
/// every joint index referenced by the mesh must address an entry.
fn validate_skinned_mesh(mesh: &MeshData, joint_matrices: &[Mat4]) -> Result<(), RenderError> {
    validate_skinned_mesh_data(mesh)?;
    if joint_matrices.is_empty() {
        return Err(RenderError::InvalidMesh(
            "joint_matrices must be non-empty for a skinned mesh",
        ));
    }
    if joint_matrices.len() > MAX_JOINTS {
        return Err(RenderError::InvalidMesh(
            "joint_matrices length exceeds MAX_JOINTS (256)",
        ));
    }
    if joint_matrices
        .iter()
        .any(|m| m.to_cols_array().iter().any(|c| !c.is_finite()))
    {
        return Err(RenderError::InvalidMesh("joint matrices must be finite"));
    }
    if mesh.joint_indices.iter().any(|joints| {
        joints
            .iter()
            .any(|&index| usize::from(index) >= joint_matrices.len())
    }) {
        return Err(RenderError::InvalidMesh(
            "joint index out of bounds for joint_matrices",
        ));
    }
    Ok(())
}

/// Validates `mesh` (via [`validate_skinned_mesh_data`]) and
/// interleaves position+normal+joints+weights for the skinned
/// pipeline upload. Normal fallback matches [`build_vertices`]
/// (empty `normals` → `+Z` per vertex).
fn build_skinned_vertices(mesh: &MeshData) -> Result<Vec<SkinnedVertex>, RenderError> {
    validate_skinned_mesh_data(mesh)?;
    let normal_at =
        |i: usize| -> [f32; 3] { mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]) };
    let vertices = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, position)| SkinnedVertex {
            position: *position,
            normal: normal_at(i),
            // Lengths were validated parallel to `positions` above;
            // `get`+fallback keeps this panic-free regardless.
            joints: mesh
                .joint_indices
                .get(i)
                .map_or([0_u32; 4], |joints| joints.map(u32::from)),
            weights: mesh.joint_weights.get(i).copied().unwrap_or_default(),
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
/// embedded [`SHADER_WGSL`] (or [`FALLBACK_WGSL`] on validation
/// failure) and the one [`Uniforms`] layout.
struct MeshPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// The shared sprite pipeline plus its three-entry bind-group layout
/// (mirrors [`MeshPipeline`]): built once by [`SpriteRenderer`] and
/// reused by every sprite draw (only the uniform buffer and bind
/// group are per-draw in v1, and the quad needs no vertex buffers).
struct SpritePipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Drives one `wgpu` future to completion in synchronous code without
/// an executor dependency: polls it, and while it is pending drives
/// `device.poll(PollType::wait_indefinitely())` (the same wait loop
/// the readback path uses).
///
/// Verified in wgpu 31.0.1's `wgpu_core` backend: the error-scope
/// `pop()` and `get_compilation_info()` futures are `ready(..)`
/// futures, so the first poll already succeeds there and
/// `device.poll` is never reached. Returns `None` only when the
/// future is still pending *and* `device.poll` fails (e.g. WebGPU's
/// `PollError::CantWait`, where this synchronous API cannot wait) —
/// callers turn that into a diagnostic error instead of hanging.
fn poll_future_blocking<F>(device: &wgpu::Device, future: F) -> Option<F::Output>
where
    F: Future,
{
    let mut future = std::pin::pin!(future);
    let waker = std::task::Waker::noop();
    let mut context = Context::from_waker(waker);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return Some(output),
            Poll::Pending => {
                if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
                    return None;
                }
            }
        }
    }
}

/// Compiles `wgsl` and merges both wgpu diagnostic channels into
/// [`ShaderDiagnostics`].
///
/// Channel 1 — `Validation` error scope around
/// `create_shader_module`: per wgpu 31 docs, *detailed shader
/// creation errors are not returned via this channel*; it captures
/// validation-class errors raised by the creation call itself.
/// Channel 2 — `ShaderModule::get_compilation_info`: authoritative
/// for `WGSL` errors (parse/type errors), each message mapped by
/// severity and formatted `line:col: message` where a location is
/// available. Neither channel alone is sufficient (design note,
/// Risks), so both are always checked. A channel whose future
/// cannot be driven to completion on this backend (see
/// `poll_future_blocking`) records an error rather than silently
/// accepting the shader.
///
/// The scope guard is `!Send`/`!Sync` and scopes are thread-local
/// with `std`; this helper pushes, creates and pops on the calling
/// thread and never holds a scope across calls.
fn compile_shader_checked(
    device: &wgpu::Device,
    wgsl: &str,
) -> (wgpu::ShaderModule, ShaderDiagnostics) {
    let mut diagnostics = ShaderDiagnostics::default();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dabi checked shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    match poll_future_blocking(device, scope.pop()) {
        Some(Some(error)) => {
            diagnostics
                .errors
                .push(format!("validation error: {error}"));
        }
        Some(None) => {}
        None => diagnostics
            .errors
            .push("validation error scope could not be resolved on this backend".to_owned()),
    }
    match poll_future_blocking(device, shader.get_compilation_info()) {
        Some(info) => {
            for message in &info.messages {
                diagnostics.record_compilation_message(message);
            }
        }
        None => diagnostics
            .errors
            .push("shader compilation info could not be resolved on this backend".to_owned()),
    }
    (shader, diagnostics)
}

/// Builds the mesh pipeline for `format` from `wgsl`, without any
/// fallback substitution: the returned diagnostics are exactly what
/// `compile_shader_checked` found for the shader plus any validation
/// error captured by a scope around `create_render_pipeline`
/// (pipeline-descriptor errors, e.g. a missing entry point, are not
/// visible to compilation info).
pub(crate) fn create_mesh_pipeline_from(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (MeshPipeline, ShaderDiagnostics) {
    create_pipeline_from_inner(device, format, wgsl, false)
}

/// Builds the skinned mesh pipeline for `format` from `wgsl` (see
/// [`create_mesh_pipeline_from`] for the diagnostics contract):
/// `@group(0) @binding(0)` uniforms as in the plain pipeline, plus
/// `@binding(1)` read-only storage (vertex stage only) for the joint
/// matrices, and the 56-byte [`SKINNED_VERTEX_LAYOUT`].
pub(crate) fn create_skinned_pipeline_from(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (MeshPipeline, ShaderDiagnostics) {
    create_pipeline_from_inner(device, format, wgsl, true)
}

fn create_pipeline_from_inner(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
    skinned: bool,
) -> (MeshPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, wgsl);

    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(UNIFORM_BUFFER_SIZE),
        },
        count: None,
    }];
    if skinned {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                // Runtime-sized WGSL array: no fixed minimum; the
                // uploaded buffer length (≤ MAX_JOINTS matrices,
                // CPU-validated) is the bound.
                min_binding_size: None,
            },
            count: None,
        });
    }
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(if skinned {
            "dabi skinned uniforms layout"
        } else {
            "dabi uniforms layout"
        }),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(if skinned {
            "dabi skinned lambert-lite layout"
        } else {
            "dabi lambert-lite layout"
        }),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let vertex_layout = if skinned {
        SKINNED_VERTEX_LAYOUT
    } else {
        VERTEX_LAYOUT
    };
    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if skinned {
            "dabi skinned lambert-lite pipeline"
        } else {
            "dabi lambert-lite pipeline"
        }),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout)],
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
    match poll_future_blocking(device, pipeline_scope.pop()) {
        Some(Some(error)) => {
            diagnostics
                .errors
                .push(format!("pipeline validation error: {error}"));
        }
        Some(None) => {}
        None => diagnostics.errors.push(
            "pipeline validation error scope could not be resolved on this backend".to_owned(),
        ),
    }

    (
        MeshPipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
}

/// Builds the mesh pipeline for `wgsl`, substituting the magenta
/// [`FALLBACK_WGSL`] pipeline when the candidate fails validation.
///
/// Returns `(pipeline, diagnostics, used_fallback)`. `diagnostics`
/// are the candidate's (with any fallback-pipeline errors appended
/// if the fallback itself also failed — an engine defect that must
/// stay visible, never hidden behind magenta). `used_fallback` is
/// `true` exactly when the returned pipeline came from
/// `FALLBACK_WGSL` because the candidate had errors.
///
/// This is per-pipeline-creation only: there is no retained
/// known-good variant across edits yet, so magenta appears whenever
/// a creation is handed invalid `WGSL` (spec §7's "keep previous
/// known-good on edit" is future editor hot-reload work).
pub(crate) fn build_pipeline_with_fallback(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (MeshPipeline, ShaderDiagnostics, bool) {
    let (pipeline, diagnostics) = create_mesh_pipeline_from(device, format, wgsl);
    if !diagnostics.has_errors() {
        return (pipeline, diagnostics, false);
    }
    let (fallback_pipeline, fallback_diagnostics) =
        create_mesh_pipeline_from(device, format, FALLBACK_WGSL);
    let mut diagnostics = diagnostics;
    diagnostics.errors.extend(fallback_diagnostics.errors);
    diagnostics.warnings.extend(fallback_diagnostics.warnings);
    (fallback_pipeline, diagnostics, true)
}

/// Builds the skinned pipeline for `wgsl`, substituting the magenta
/// [`SKINNED_FALLBACK_WGSL`] pipeline when the candidate fails
/// validation. Same contract as [`build_pipeline_with_fallback`],
/// except the fallback declares the same skinned vertex inputs and
/// storage binding (ignored by its vertex stage), so it can be fed
/// the skinned buffers/bind groups without a layout mismatch.
pub(crate) fn build_skinned_pipeline_with_fallback(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (MeshPipeline, ShaderDiagnostics, bool) {
    let (pipeline, diagnostics) = create_skinned_pipeline_from(device, format, wgsl);
    if !diagnostics.has_errors() {
        return (pipeline, diagnostics, false);
    }
    let (fallback_pipeline, fallback_diagnostics) =
        create_skinned_pipeline_from(device, format, SKINNED_FALLBACK_WGSL);
    let mut diagnostics = diagnostics;
    diagnostics.errors.extend(fallback_diagnostics.errors);
    diagnostics.warnings.extend(fallback_diagnostics.warnings);
    (fallback_pipeline, diagnostics, true)
}

/// Builds the sprite pipeline for `format` from `wgsl`, without any
/// fallback substitution (sprite counterpart of
/// [`create_mesh_pipeline_from`]): same checked-compilation contract
/// (shader compilation info + validation scope around module and
/// pipeline creation), a three-entry bind-group layout
/// (`@binding(0)` uniforms vertex+fragment, `@binding(1)` sampled
/// float texture filterable, `@binding(2)` filtering sampler, both
/// fragment-only), and **no vertex buffers** — the vertex stage
/// generates the quad from `@builtin(vertex_index)`.
pub(crate) fn create_sprite_pipeline_from(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
    blend: SpriteBlend,
) -> (SpritePipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, wgsl);

    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(SPRITE_UNIFORM_BUFFER_SIZE),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ];
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi sprite layout"),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi sprite layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi sprite pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        // Triangle list; cull_mode None like the mesh pipelines so
        // the shader-generated quad cannot be wound away by a
        // mirrored caller MVP. No depth attachment/stencil.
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
                blend: Some(blend.wgpu_state()),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    match poll_future_blocking(device, pipeline_scope.pop()) {
        Some(Some(error)) => {
            diagnostics
                .errors
                .push(format!("pipeline validation error: {error}"));
        }
        Some(None) => {}
        None => diagnostics.errors.push(
            "pipeline validation error scope could not be resolved on this backend".to_owned(),
        ),
    }

    (
        SpritePipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
}

/// Builds the sprite pipeline for `wgsl`, substituting the magenta
/// [`SPRITE_FALLBACK_WGSL`] pipeline when the candidate fails
/// validation. Same contract as [`build_pipeline_with_fallback`],
/// except the fallback declares the same shader-generated quad and
/// texture/sampler bindings (declared but unused), so it can be fed
/// the sprite bind groups without a layout mismatch. `pub(crate)`
/// so the fallback path stays testable with injected bad `WGSL`
/// (the mesh builders' pattern).
pub(crate) fn build_sprite_pipeline_with_fallback(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
    blend: SpriteBlend,
) -> (SpritePipeline, ShaderDiagnostics, bool) {
    let (pipeline, diagnostics) = create_sprite_pipeline_from(device, format, wgsl, blend);
    if !diagnostics.has_errors() {
        return (pipeline, diagnostics, false);
    }
    // The fallback pipeline carries the same blend as the candidate
    // so a fallback renderer blends exactly like the real one.
    let (fallback_pipeline, fallback_diagnostics) =
        create_sprite_pipeline_from(device, format, SPRITE_FALLBACK_WGSL, blend);
    let mut diagnostics = diagnostics;
    diagnostics.errors.extend(fallback_diagnostics.errors);
    diagnostics.warnings.extend(fallback_diagnostics.warnings);
    (fallback_pipeline, diagnostics, true)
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

/// Uploads skinned vertex/index/uniform buffers plus the joint-matrix
/// storage buffer and builds the two-binding bind group for one
/// skinned draw. `vertices`/`joint_matrices` must already have passed
/// [`validate_skinned_mesh`] (via the callers).
#[allow(clippy::too_many_arguments)]
fn prepare_skinned_draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    vertices: &[SkinnedVertex],
    indices: &[u32],
    mvp: Mat4,
    base_color: [f32; 4],
    joint_matrices: &[Mat4],
) -> Result<DrawData, RenderError> {
    let index_count = u32::try_from(indices.len())
        .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
    let vertex_buffer = upload_buffer(
        device,
        queue,
        "dabi skinned vertices",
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
    // Column-major f32s, exactly as WGSL `mat4x4<f32>` expects and as
    // the shader's runtime-sized array consumes them.
    let mut skin_data = Vec::with_capacity(joint_matrices.len() * 16);
    for matrix in joint_matrices {
        skin_data.extend_from_slice(&matrix.to_cols_array());
    }
    let skin_buffer = upload_buffer(
        device,
        queue,
        "dabi skin matrices",
        bytemuck::cast_slice(&skin_data),
        wgpu::BufferUsages::STORAGE,
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi skinned uniforms"),
        layout: bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: Some(UNIFORM_BUFFER_SIZE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &skin_buffer,
                    offset: 0,
                    size: None,
                }),
            },
        ],
    });
    Ok(DrawData {
        vertex_buffer,
        index_buffer,
        bind_group,
        index_count,
    })
}

/// Validates an offscreen target size against the device limits
/// (non-zero, within `max_texture_dimension_2d`, padded readback
/// size must not overflow). Shared by [`OffscreenRenderer`] and
/// [`SpriteRenderer`] so both reject exactly the same sizes.
fn validate_image_size(device: &wgpu::Device, width: u32, height: u32) -> Result<(), RenderError> {
    let invalid = || RenderError::InvalidSize { width, height };
    if width == 0 || height == 0 {
        return Err(invalid());
    }
    let limits = device.limits();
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

/// Maps `buffer` synchronously and unpacks it into tight-packed
/// RGBA rows of `width * height * 4` bytes (row padding from the
/// GPU copy removed). The shared readback tail of the offscreen
/// mesh path and the sprite path; extracted verbatim from the
/// original `OffscreenRenderer::readback` body so the mesh renders
/// (and the golden baseline) are byte-identical.
fn readback_buffer(
    device: &wgpu::Device,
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
                device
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
    let bytes_per_row = aligned_bytes_per_row(width)
        .ok_or_else(|| RenderError::ReadbackFailed("aligned bytes-per-row overflow".to_owned()))?;
    let padded_row = usize::try_from(bytes_per_row)
        .map_err(|_| RenderError::ReadbackFailed("aligned bytes-per-row overflow".to_owned()))?;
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

/// Shared offscreen readback tail: appends the texture-to-buffer
/// copy for `texture` (`width`x`height`) to `encoder`, submits it
/// on `queue`, maps the readback buffer and returns the
/// tight-packed image. Used by the mesh offscreen path
/// (`render_draw_to_image`) and by [`SpriteRenderer::render_sprite`]
/// so both produce their bytes through the exact same copy
/// parameters (256-byte-aligned rows, tight unpack above).
///
/// Callers must have validated the size ([`validate_image_size`])
/// and finished recording their render pass into `encoder` before
/// calling; this helper submits the finished command buffer.
fn readback_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<RenderedImage, RenderError> {
    let bytes_per_row =
        aligned_bytes_per_row(width).ok_or(RenderError::InvalidSize { width, height })?;
    let padded_size = u64::from(bytes_per_row)
        .checked_mul(u64::from(height))
        .ok_or(RenderError::InvalidSize { width, height })?;

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dabi readback"),
        size: padded_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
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
    queue.submit(std::iter::once(encoder.finish()));

    let rgba = readback_buffer(device, &readback, width, height)?;
    Ok(RenderedImage {
        width,
        height,
        rgba,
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
    used_fallback_shader: bool,
    shader_diagnostics: ShaderDiagnostics,
    /// Coexisting GPU-skinning pipeline (same target format); built
    /// alongside the plain pipeline so both draw paths share one
    /// renderer/device.
    skinned_pipeline: MeshPipeline,
    skinned_used_fallback_shader: bool,
    skinned_shader_diagnostics: ShaderDiagnostics,
}

impl OffscreenRenderer {
    /// Creates the renderer and its pipeline on `gpu`'s device.
    ///
    /// The pipeline comes from the shared
    /// `build_pipeline_with_fallback` (the same `WGSL`/uniform layout
    /// [`draw_mesh`] uses), specialised to the offscreen
    /// [`TARGET_FORMAT`]. The embedded `WGSL` is compiled checked
    /// (error scope + compilation info); if it ever failed validation
    /// the magenta fallback pipeline would be used and observable via
    /// [`shader_fallback_active`](Self::shader_fallback_active) /
    /// [`shader_diagnostics`](Self::shader_diagnostics) — with the
    /// current fixed valid source neither trips.
    #[must_use]
    pub fn new(gpu: &GpuDevice) -> Self {
        Self::new_from_handles(gpu.device(), gpu.queue())
    }

    /// Creates the renderer and its pipeline from raw `wgpu` handles
    /// (cloned), for hosts that own a `Device`/`Queue` pair directly
    /// rather than a [`GpuDevice`] — e.g. the editor's windowed host,
    /// whose `DrawContext` exposes the shared platform device/queue.
    ///
    /// The handles must belong to the same device instance; the
    /// originating [`GpuDevice`]/caller may drop its own handles
    /// afterwards (the clones here keep it alive).
    #[must_use]
    pub fn new_from_handles(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let device = device.clone();
        let queue = queue.clone();
        let (mesh_pipeline, shader_diagnostics, used_fallback_shader) =
            build_pipeline_with_fallback(&device, TARGET_FORMAT, SHADER_WGSL);
        let (skinned_pipeline, skinned_shader_diagnostics, skinned_used_fallback_shader) =
            build_skinned_pipeline_with_fallback(&device, TARGET_FORMAT, SKINNED_WGSL);
        Self {
            device,
            queue,
            mesh_pipeline,
            used_fallback_shader,
            shader_diagnostics,
            skinned_pipeline,
            skinned_used_fallback_shader,
            skinned_shader_diagnostics,
        }
    }

    /// `true` when this renderer's pipeline is the magenta fallback
    /// because the real shader failed validation at creation time.
    #[must_use]
    pub fn shader_fallback_active(&self) -> bool {
        self.used_fallback_shader
    }

    /// Diagnostics from compiling this renderer's shader. Never
    /// hidden by fallback: when magenta is active these carry the
    /// candidate's errors/warnings.
    #[must_use]
    pub fn shader_diagnostics(&self) -> &ShaderDiagnostics {
        &self.shader_diagnostics
    }

    /// `true` when this renderer's skinned pipeline is the magenta
    /// fallback because the skinned shader failed validation at
    /// creation time (the plain pipeline is unaffected).
    #[must_use]
    pub fn skinned_shader_fallback_active(&self) -> bool {
        self.skinned_used_fallback_shader
    }

    /// Diagnostics from compiling this renderer's skinned shader.
    /// Never hidden by fallback (see [`Self::shader_diagnostics`]).
    #[must_use]
    pub fn skinned_shader_diagnostics(&self) -> &ShaderDiagnostics {
        &self.skinned_shader_diagnostics
    }

    fn validate_size(&self, width: u32, height: u32) -> Result<(), RenderError> {
        validate_image_size(&self.device, width, height)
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
    fn prepare_skinned_draw(
        &self,
        vertices: &[SkinnedVertex],
        indices: &[u32],
        mvp: Mat4,
        base_color: [f32; 4],
        joint_matrices: &[Mat4],
    ) -> Result<DrawData, RenderError> {
        prepare_skinned_draw(
            &self.device,
            &self.queue,
            &self.skinned_pipeline.bind_group_layout,
            vertices,
            indices,
            mvp,
            base_color,
            joint_matrices,
        )
    }

    /// Shared offscreen tail of [`Self::render_mesh`] and
    /// [`Self::render_mesh_skinned`]: renders `draw` (or a clear-only
    /// pass when `None`) with `pipeline` into a fresh target, copies
    /// it back, and returns the tight-packed image. Callers validate
    /// size (and mesh) before calling.
    fn render_draw_to_image(
        &self,
        pipeline: &wgpu::RenderPipeline,
        draw: Option<&DrawData>,
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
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
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());

        // Same recording order as before the `readback_texture`
        // extraction (render pass, then texture-to-buffer copy in
        // the same encoder, then submit), so mesh renders are
        // byte-identical; only the readback-buffer creation moved
        // into the shared helper.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi offscreen encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi offscreen pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &draw.bind_group, &[]);
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..draw.index_count, 0, 0..1);
            }
        }

        readback_texture(&self.device, &self.queue, encoder, &output, width, height)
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

        let draw = if vertices.is_empty() || mesh.indices.is_empty() {
            None
        } else {
            Some(self.prepare_draw(&vertices, &mesh.indices, mvp, base_color)?)
        };

        self.render_draw_to_image(&self.mesh_pipeline.pipeline, draw.as_ref(), width, height)
    }

    /// Renders the skinned `mesh` offscreen and reads the result back
    /// on the CPU (skinned counterpart of [`Self::render_mesh`],
    /// sharing its readback tail).
    ///
    /// `joint_matrices` are applied in the vertex shader as
    /// `Σ wᵢ · joint_matrices[jᵢ]` (weights verbatim), uploaded to a
    /// storage buffer every call. Validation (all before any GPU
    /// work): size as in [`Self::render_mesh`], then
    /// [`validate_skinned_mesh`] — the mesh must carry skinning data,
    /// `joint_matrices` must be non-empty, at most [`MAX_JOINTS`]
    /// entries, all finite, and every referenced joint index must be
    /// `< joint_matrices.len()`.
    ///
    /// A skinned mesh with no indices produces a pure
    /// [`CLEAR_COLOR`] image (clear-only pass, as in `render_mesh`).
    pub fn render_mesh_skinned(
        &self,
        mesh: &MeshData,
        joint_matrices: &[Mat4],
        mvp: Mat4,
        base_color: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
        self.validate_size(width, height)?;
        validate_skinned_mesh(mesh, joint_matrices)?;
        let vertices = build_skinned_vertices(mesh)?;

        let draw = if vertices.is_empty() || mesh.indices.is_empty() {
            None
        } else {
            Some(self.prepare_skinned_draw(
                &vertices,
                &mesh.indices,
                mvp,
                base_color,
                joint_matrices,
            )?)
        };

        self.render_draw_to_image(
            &self.skinned_pipeline.pipeline,
            draw.as_ref(),
            width,
            height,
        )
    }

    /// Renders a batch of [`MeshDraw`]s offscreen into one target and
    /// reads the result back (multi-mesh counterpart of
    /// [`Self::render_mesh`]): the draws are recorded through
    /// [`draw_meshes`] (first draw clears, the rest load) into a fresh
    /// `Rgba8UnormSrgb` target, then copied back exactly like
    /// `render_mesh`'s readback tail. An empty batch produces a pure
    /// [`CLEAR_COLOR`] image. Size validation as in `render_mesh`;
    /// per-draw validation as in [`draw_meshes`] (all draws validated
    /// before any recording). Per-draw pipeline/buffer creation cost
    /// is [`draw_meshes`]'s, inherited here.
    pub fn render_meshes_offscreen(
        &self,
        draws: &[MeshDraw<'_>],
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
        self.validate_size(width, height)?;
        for draw in draws {
            match draw.skin {
                Some(joint_matrices) => validate_skinned_mesh(draw.mesh, joint_matrices)?,
                None => validate_mesh(draw.mesh)?,
            }
        }
        let output = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi offscreen multi-mesh target"),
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
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi offscreen multi-mesh encoder"),
            });
        draw_meshes(
            &self.device,
            &self.queue,
            &mut encoder,
            &view,
            TARGET_FORMAT,
            draws,
        )?;
        readback_texture(&self.device, &self.queue, encoder, &output, width, height)
    }

    /// Renders `mesh` into a freshly created GPU texture and returns
    /// that texture (no CPU readback).
    ///
    /// The texture is `Rgba8UnormSrgb` ([`TARGET_FORMAT`]) with
    /// `RENDER_ATTACHMENT | TEXTURE_BINDING` usage: the mesh is drawn
    /// into its default view via the shared [`draw_mesh`] path (with
    /// its `Clear(CLEAR_COLOR)` load op), the encoder is submitted on
    /// this renderer's queue, and the texture is handed back.
    ///
    /// Contract:
    ///
    /// * The **caller owns the returned texture** and decides its
    ///   lifetime (e.g. keeping it alive as an egui native texture
    ///   until it is replaced/freed). There is no readback and no
    ///   `COPY_SRC` usage.
    /// * The texture is created on **this renderer's device**; it must
    ///   only be used with that device (submitting/binding it on a
    ///   different device is a `wgpu` validation error). Pair with
    ///   [`Self::new_from_handles`] when the host owns the device.
    /// * Validation beyond [`draw_mesh`]'s mesh validation is the
    ///   size check mirrored from [`Self::render_mesh`]
    ///   ([`Self::validate_size`]): zero dimensions (and sizes beyond
    ///   device limits / overflow) return
    ///   [`RenderError::InvalidSize`] before any texture is created.
    /// * Cost note: via [`draw_mesh`], every call recreates the mesh
    ///   pipeline and the vertex/index/uniform buffers (no cache in
    ///   this slice) plus the target texture. Callers that re-render
    ///   per orbit change pay that per change (see the editor's
    ///   documented per-change cost).
    pub fn render_mesh_texture(
        &self,
        mesh: &MeshData,
        mvp: Mat4,
        base_color: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<wgpu::Texture, RenderError> {
        self.validate_size(width, height)?;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi viewport texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi viewport encoder"),
            });
        draw_mesh(
            &self.device,
            &self.queue,
            &mut encoder,
            &view,
            TARGET_FORMAT,
            mesh,
            mvp,
            base_color,
        )?;
        self.queue.submit(std::iter::once(encoder.finish()));

        Ok(texture)
    }

    /// Skinned counterpart of [`Self::render_mesh_texture`]: renders
    /// `mesh` with `joint_matrices` (see [`Self::render_mesh_skinned`]
    /// for the validation contract) into a freshly created GPU
    /// texture via [`draw_mesh_skinned`] and returns that texture
    /// (no CPU readback). Same ownership/device contract and
    /// per-call pipeline/buffer recreation cost as
    /// `render_mesh_texture`, plus a per-call joint-matrix storage
    /// buffer upload.
    pub fn render_skinned_texture(
        &self,
        mesh: &MeshData,
        joint_matrices: &[Mat4],
        mvp: Mat4,
        base_color: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<wgpu::Texture, RenderError> {
        self.validate_size(width, height)?;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi skinned viewport texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi skinned viewport encoder"),
            });
        draw_mesh_skinned(
            &self.device,
            &self.queue,
            &mut encoder,
            &view,
            TARGET_FORMAT,
            mesh,
            mvp,
            base_color,
            joint_matrices,
        )?;
        self.queue.submit(std::iter::once(encoder.finish()));

        Ok(texture)
    }

    /// Renders a batch of [`MeshDraw`]s into a freshly created GPU
    /// texture and returns that texture (multi-mesh counterpart of
    /// [`Self::render_mesh_texture`], no CPU readback): the draws go
    /// through [`draw_meshes`] (first draw clears, the rest load) into
    /// one `Rgba8UnormSrgb` texture with
    /// `RENDER_ATTACHMENT | TEXTURE_BINDING` usage. Same ownership,
    /// device, validation, and per-call cost contract as
    /// `render_mesh_texture` (which see). An empty batch produces a
    /// pure clear-colour texture. This is the editor viewport's
    /// multi-mesh path: one texture per refresh carrying every mesh
    /// node, instead of one texture per mesh.
    pub fn render_meshes_texture(
        &self,
        draws: &[MeshDraw<'_>],
        width: u32,
        height: u32,
    ) -> Result<wgpu::Texture, RenderError> {
        self.validate_size(width, height)?;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi multi-mesh viewport texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi multi-mesh viewport encoder"),
            });
        draw_meshes(
            &self.device,
            &self.queue,
            &mut encoder,
            &view,
            TARGET_FORMAT,
            draws,
        )?;
        self.queue.submit(std::iter::once(encoder.finish()));

        Ok(texture)
    }
}

/// A single-level RGBA8 sprite texture uploaded to the GPU.
///
/// Created by [`SpriteTexture::from_rgba8`]: an `Rgba8UnormSrgb`
/// texture (single mip level in v1 — no mip chain is uploaded, so
/// the linear-filtering sampler minifies by bilinear filtering of
/// level 0 only) with a default texture view and a filtering
/// sampler (`Linear` mag/min, `ClampToEdge` on all axes). Row 0 of
/// `rgba` is the top row of the image (texture `v = 0`), matching
/// the sprite quad's UV assignment in [`SPRITE_WGSL`].
#[derive(Debug)]
pub struct SpriteTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// Texture width in pixels.
    pub width: u32,
    /// Texture height in pixels.
    pub height: u32,
}

impl SpriteTexture {
    /// Uploads tight-packed RGBA8 `rgba` (`width * height * 4`
    /// bytes, row 0 = top row) into a new GPU texture on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidTexture`] when `width` or
    /// `height` is zero, when the expected byte length overflows,
    /// or when `rgba.len() != width * height * 4` — all validated
    /// on the CPU before any GPU resource is created. The texture
    /// has exactly one mip level; `queue.write_texture` uploads
    /// the single level at the origin.
    pub fn from_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<Self, RenderError> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidTexture(
                "texture dimensions must be non-zero",
            ));
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(RenderError::InvalidTexture(
                "texture size overflows addressable memory",
            ))?;
        if rgba.len() != expected {
            return Err(RenderError::InvalidTexture(
                "rgba length must equal width * height * 4",
            ));
        }
        let row_bytes = width.checked_mul(4).ok_or(RenderError::InvalidTexture(
            "texture row size overflows u32",
        ))?;

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi sprite texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dabi sprite sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // wgpu 30.0.2 names (registry source `queue.rs` /
        // `wgpu-types/src/texture.rs`): `TexelCopyTextureInfo` /
        // `TexelCopyBufferLayout`; `write_texture` has no
        // 256-byte row alignment requirement (unlike
        // `copy_texture_to_buffer`), so tight rows are fine.
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(Self {
            texture,
            view,
            sampler,
            width,
            height,
        })
    }

    /// The texture view bound at `@group(0) @binding(1)` when the
    /// texture is drawn.
    #[must_use]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The filtering sampler bound at `@group(0) @binding(2)`.
    #[must_use]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// The underlying GPU texture.
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
}

/// Converts a 2D [`Transform2`] into the `Mat4` `MVP` a sprite draw
/// expects: the `Transform2` affine `Mat3` embedded in 4D with
/// `z = 0` and `w = 1` rows/columns (the sprite quad lives in the
/// `z = 0` plane, positions `-0.5..=0.5`; any projection the caller
/// needs is composed into the result by the caller, e.g.
/// `projection * sprite_mvp(&transform)`).
///
/// For a homogeneous point `p`, `sprite_mvp(t) * (p, 0, 1)` has
/// `(x, y) == t.transform_point(p)` and `z == 0`, `w == 1`.
#[must_use]
pub fn sprite_mvp(transform2: &Transform2) -> Mat4 {
    let cols = transform2.to_matrix().to_cols_array();
    Mat4::from_cols_array(&[
        cols[0], cols[1], 0.0, 0.0, cols[3], cols[4], 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, cols[6],
        cols[7], 0.0, 1.0,
    ])
}

/// One sprite in a batched draw
/// ([`SpriteRenderer::draw_sprites`] /
/// [`SpriteRenderer::render_sprites`]): everything a single
/// shader-generated quad needs, with no vertex data. Draws are
/// recorded in slice order into one clear pass (see the crate-level
/// sprite notes for the v1 per-draw allocation cost and the
/// no-sorting/no-atlas limitation).
#[derive(Debug, Clone, Copy)]
pub struct SpriteDraw<'a> {
    /// Texture sampled by this draw (must have been created on the
    /// same device as the renderer).
    pub texture: &'a SpriteTexture,
    /// Model-view-projection transforming the unit quad
    /// (`-0.5..=0.5`, centred on the origin) into clip space —
    /// compose projections yourself, e.g. `projection * sprite_mvp(..)`
    /// (see [`sprite_mvp`]).
    pub mvp: Mat4,
    /// Per-draw tint multiplied with the sampled texel in linear
    /// space (`[r, g, b, a]`).
    pub tint: [f32; 4],
    /// UV rectangle `[offset_x, offset_y, size_x, size_y]` in
    /// `0..=1` texture space (atlas sub-rects).
    pub uv_rect: [f32; 4],
}

/// Blend mode for a [`SpriteRenderer`]'s pipeline (ADR-0012
/// Decision 5: the `Alpha` variant is the prerequisite that lets
/// `dabi_ui` glyph-atlas masks composite over a background instead
/// of overwriting it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpriteBlend {
    /// `wgpu::BlendState::REPLACE` (source `One`, destination
    /// `Zero`, `Add` for color and alpha): the fragment output,
    /// tint alpha included, overwrites the target. This is the
    /// historical default — [`SpriteRenderer::new`] and
    /// [`SpriteRenderer::new_for_format`] use it, so existing
    /// renders are byte-identical.
    #[default]
    Replace,
    /// `wgpu::BlendState::ALPHA_BLENDING` (verified in the
    /// `wgpu-types` 30.0.2 registry source, `src/render.rs`):
    /// color blends `SrcAlpha` / `OneMinusSrcAlpha` (`Add`), and
    /// alpha blends `OVER` (`One` / `OneMinusSrcAlpha`, `Add`) —
    /// standard non-premultiplied alpha compositing, so over an
    /// opaque destination the resulting alpha stays opaque.
    Alpha,
}

impl SpriteBlend {
    fn wgpu_state(self) -> wgpu::BlendState {
        match self {
            Self::Replace => wgpu::BlendState::REPLACE,
            Self::Alpha => wgpu::BlendState::ALPHA_BLENDING,
        }
    }
}

/// 2D sprite renderer holding one sprite pipeline.
///
/// The `wgpu` device/queue handles are cloned at construction
/// (like [`OffscreenRenderer::new_from_handles`]), so the
/// originating handles may be dropped afterwards; the pipeline is
/// built once with checked compilation + magenta fallback, and
/// only the uniform buffer and bind group are created per draw in
/// v1 (the batched [`Self::draw_sprites`] records many draws in one
/// pass but still allocates those per draw — see the crate-level
/// sprite notes). The quad itself is shader-generated, so draws
/// need no vertex buffers.
pub struct SpriteRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    pipeline: SpritePipeline,
    blend: SpriteBlend,
    used_fallback_shader: bool,
    shader_diagnostics: ShaderDiagnostics,
}

impl SpriteRenderer {
    /// Creates the renderer for the offscreen [`TARGET_FORMAT`]
    /// (`Rgba8UnormSrgb`) from raw `wgpu` handles (cloned), for
    /// hosts that own a `Device`/`Queue` pair directly. Use
    /// [`Self::new_for_format`] for a window surface format.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::new_for_format(device, queue, TARGET_FORMAT)
    }

    /// Creates the renderer and its sprite pipeline for target
    /// `format` (must match the views passed to
    /// [`Self::draw_sprite`] / [`Self::draw_sprites`]; a mismatch is a `wgpu` validation
    /// error at submit time, not a returned error). The pipeline
    /// comes from `build_sprite_pipeline_with_fallback` over the
    /// embedded [`SPRITE_WGSL`]; if it ever failed validation the
    /// magenta [`SPRITE_FALLBACK_WGSL`] pipeline would be used and
    /// observable via [`Self::shader_fallback_active`] /
    /// [`Self::shader_diagnostics`].
    #[must_use]
    pub fn new_for_format(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_with_blend(device, queue, format, SpriteBlend::Replace)
    }

    /// Creates the renderer and its sprite pipeline for target
    /// `format` with the given blend mode (see [`SpriteBlend`]).
    /// [`Self::new`] / [`Self::new_for_format`] delegate here with
    /// [`SpriteBlend::Replace`], so their behaviour is unchanged;
    /// pass [`SpriteBlend::Alpha`] for alpha-composited draws (e.g.
    /// `dabi_ui` glyph atlases). The magenta fallback pipeline, if
    /// the real shader ever failed validation, carries the same
    /// blend mode.
    #[must_use]
    pub fn new_with_blend(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        blend: SpriteBlend,
    ) -> Self {
        let device = device.clone();
        let queue = queue.clone();
        let (pipeline, shader_diagnostics, used_fallback_shader) =
            build_sprite_pipeline_with_fallback(&device, format, SPRITE_WGSL, blend);
        Self {
            device,
            queue,
            format,
            pipeline,
            blend,
            used_fallback_shader,
            shader_diagnostics,
        }
    }

    /// The blend mode this renderer's pipeline was built with.
    #[must_use]
    pub fn blend(&self) -> SpriteBlend {
        self.blend
    }

    /// `true` when this renderer's pipeline is the magenta
    /// fallback because the real sprite shader failed validation
    /// at creation time.
    #[must_use]
    pub fn shader_fallback_active(&self) -> bool {
        self.used_fallback_shader
    }

    /// Alias of [`Self::shader_fallback_active`].
    #[must_use]
    pub fn fallback_active(&self) -> bool {
        self.shader_fallback_active()
    }

    /// Diagnostics from compiling this renderer's sprite shader.
    /// Never hidden by fallback: when magenta is active these
    /// carry the candidate's errors/warnings.
    #[must_use]
    pub fn shader_diagnostics(&self) -> &ShaderDiagnostics {
        &self.shader_diagnostics
    }

    /// Alias of [`Self::shader_diagnostics`].
    #[must_use]
    pub fn diagnostics(&self) -> &ShaderDiagnostics {
        self.shader_diagnostics()
    }

    /// The render-target format this renderer's pipeline was
    /// built for.
    #[must_use]
    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Records one sprite draw inside an already-begun render pass
    /// (whose load op the caller chose): uploads a fresh uniform
    /// buffer, builds the bind group from this renderer's pipeline
    /// layout, then sets pipeline + bind group and draws the
    /// shader-generated quad (`0..6`, 1 instance; no vertex buffers
    /// exist to upload). Shared by [`Self::draw_sprite`] (own clear
    /// pass, historical behaviour) and [`Self::draw_sprites`] (one
    /// clear pass, many draws) so both record identical per-draw
    /// commands.
    #[allow(clippy::too_many_arguments)]
    fn write_sprite_pass(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        texture: &SpriteTexture,
        mvp: Mat4,
        tint: [f32; 4],
        uv_rect: [f32; 4],
    ) {
        let uniforms = SpriteUniforms {
            mvp: mvp.to_cols_array(),
            tint,
            uv_rect,
        };
        let uniform_buffer = upload_buffer(
            &self.device,
            &self.queue,
            "dabi sprite uniforms",
            bytemuck::bytes_of(&uniforms),
            wgpu::BufferUsages::UNIFORM,
        );
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dabi sprite bind group"),
            layout: &self.pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buffer,
                        offset: 0,
                        size: Some(SPRITE_UNIFORM_BUFFER_SIZE),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(texture.sampler()),
                },
            ],
        });
        pass.set_pipeline(&self.pipeline.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        // Shader-generated quad: 6 vertices, 1 instance, no
        // vertex buffers bound (the pipeline declares none).
        pass.draw(0..6, 0..1);
    }

    /// Records one textured sprite draw into the caller-supplied
    /// `encoder` for the target `view` (does not submit).
    ///
    /// The pass begins with `LoadOp::Clear(CLEAR_COLOR)` /
    /// `StoreOp::Store` (like [`draw_mesh`]), so repeated calls
    /// into one encoder clear between sprites — for several sprites
    /// in one frame/target use [`Self::draw_sprites`] instead. This
    /// per-call-clear behaviour is retained unchanged for
    /// back-compatibility. There is no depth attachment; draw order
    /// alone resolves overlap.
    ///
    /// * `view`'s format must equal [`Self::target_format`].
    /// * `texture` must have been created on the same device as
    ///   this renderer (binding a foreign-device texture is a
    ///   `wgpu` validation error at submit time).
    /// * `mvp` transforms the unit quad (`-0.5..=0.5`, centred on
    ///   the origin) into clip space — compose projections
    ///   yourself, e.g. via [`sprite_mvp`]. `tint` multiplies the
    ///   sampled texels (linear space). `uv_rect` is
    ///   `[offset_x, offset_y, size_x, size_y]` in `0..=1` texture
    ///   space. Non-finite components are the caller's
    ///   responsibility (like `mvp`/`base_color` in [`draw_mesh`]).
    /// * Cost: one uniform buffer upload and one bind group are
    ///   created per call (the pipeline is reused); no vertex
    ///   buffers exist to upload.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_sprite(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        texture: &SpriteTexture,
        mvp: Mat4,
        tint: [f32; 4],
        uv_rect: [f32; 4],
    ) -> Result<(), RenderError> {
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi sprite pass"),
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
            self.write_sprite_pass(&mut pass, texture, mvp, tint, uv_rect);
        }
        Ok(())
    }

    /// Records many textured sprite draws into the caller-supplied
    /// `encoder` for the target `view` in **one** render pass (does
    /// not submit).
    ///
    /// The single pass begins with `LoadOp::Clear(CLEAR_COLOR)` /
    /// `StoreOp::Store`; each [`SpriteDraw`] in `draws` then records
    /// (in slice order) a fresh uniform-buffer upload + bind group,
    /// `set_pipeline`, `set_bind_group(0, ..)`, and `draw(0..6, 0..1)`
    /// of the shader-generated quad. An **empty** `draws` slice still
    /// records the clear pass (with no draws), so the target is
    /// cleared exactly as a frame with no sprites should be.
    /// Unlike [`Self::draw_sprite`] (own clear pass per call), the
    /// draws here compose in caller order where quads overlap (with
    /// the default [`SpriteBlend::Replace`] later writes win; with
    /// [`SpriteBlend::Alpha`] later draws blend over earlier ones;
    /// no depth attachment and no texture sorting in v1).
    ///
    /// * `view`'s format must equal [`Self::target_format`], and
    ///   every draw's texture must have been created on the same
    ///   device as this renderer (see [`Self::draw_sprite`]).
    /// * `mvp`/`tint`/`uv_rect` per draw mean the same as in
    ///   [`Self::draw_sprite`]; non-finite components are the
    ///   caller's responsibility.
    /// * Cost: one uniform buffer upload and one bind group are
    ///   created **per draw** (the pipeline is reused) — the batch
    ///   saves the repeated clear passes, not the per-draw uploads.
    pub fn draw_sprites(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        draws: &[SpriteDraw<'_>],
    ) -> Result<(), RenderError> {
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi sprite batch pass"),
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
            for draw in draws {
                self.write_sprite_pass(&mut pass, draw.texture, draw.mvp, draw.tint, draw.uv_rect);
            }
        }
        Ok(())
    }

    /// Renders one sprite offscreen and reads the result back on
    /// the CPU (synchronous convenience over [`Self::draw_sprite`]
    /// plus the shared [`readback_texture`] tail — the same tail
    /// `render_mesh` uses).
    ///
    /// `width`/`height` are target pixels (validated as in
    /// `render_mesh`: non-zero and within device limits, else
    /// [`RenderError::InvalidSize`]). The offscreen target uses
    /// this renderer's [`Self::target_format`]; readback assumes a
    /// 4-byte-per-pixel format like the default `Rgba8UnormSrgb`.
    /// A degenerate `mvp` (e.g. all zeros) draws nothing and
    /// yields a pure [`CLEAR_COLOR`] image.
    #[allow(clippy::too_many_arguments)]
    pub fn render_sprite(
        &self,
        texture: &SpriteTexture,
        mvp: Mat4,
        tint: [f32; 4],
        uv_rect: [f32; 4],
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
        validate_image_size(&self.device, width, height)?;

        let output = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi sprite offscreen target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi sprite offscreen encoder"),
            });
        self.draw_sprite(&mut encoder, &view, texture, mvp, tint, uv_rect)?;

        readback_texture(&self.device, &self.queue, encoder, &output, width, height)
    }

    /// Renders a batch of sprites offscreen in one pass and reads
    /// the result back on the CPU (synchronous convenience over
    /// [`Self::draw_sprites`] plus the shared `readback_texture`
    /// tail — the same tail `render_mesh` and
    /// [`Self::render_sprite`] use; the `Clear(CLEAR_COLOR)` load op
    /// is inside the [`Self::draw_sprites`] pass).
    ///
    /// `width`/`height` are target pixels (validated as in
    /// `render_mesh`: non-zero and within device limits, else
    /// [`RenderError::InvalidSize`]). The offscreen target uses
    /// this renderer's [`Self::target_format`]; readback assumes a
    /// 4-byte-per-pixel format like the default `Rgba8UnormSrgb`.
    /// An empty `draws` slice yields a pure [`CLEAR_COLOR`] image
    /// (the clear-only pass still records), and degenerate per-draw
    /// `mvp`s simply draw nothing for that quad.
    pub fn render_sprites(
        &self,
        draws: &[SpriteDraw<'_>],
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
        validate_image_size(&self.device, width, height)?;

        let output = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi sprite batch offscreen target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi sprite batch offscreen encoder"),
            });
        self.draw_sprites(&mut encoder, &view, draws)?;

        readback_texture(&self.device, &self.queue, encoder, &output, width, height)
    }
}

/// One mesh draw in a multi-mesh batch ([`draw_meshes`] /
/// [`OffscreenRenderer::render_meshes_offscreen`] /
/// [`OffscreenRenderer::render_meshes_texture`]): the mesh and its
/// per-draw inputs. `skin` is `Some` exactly when the mesh must go
/// through the GPU-skinning pipeline (the caller computed the joint
/// matrices for that mesh, e.g. from its node's `skin`); the slice is
/// borrowed, so owned skin matrices (editor/runtime scene logic) live
/// in the caller's computed draws until the batch is recorded.
#[derive(Debug, Clone, Copy)]
pub struct MeshDraw<'a> {
    /// Mesh to draw.
    pub mesh: &'a MeshData,
    /// Model-view-projection for this mesh.
    pub mvp: Mat4,
    /// Linear RGBA base colour for this mesh.
    pub base_color: [f32; 4],
    /// GPU skin matrices when skinned, else `None` (plain pipeline).
    pub skin: Option<&'a [Mat4]>,
}

/// Records a draw of `mesh` into the caller-supplied `encoder` for the
/// target `view`.
///
/// This is the surface/offscreen-target counterpart of
/// [`OffscreenRenderer::render_mesh`]: it uses the same shared
/// `build_pipeline_with_fallback` pipeline (single embedded `WGSL`,
/// single [`Uniforms`] layout, checked compilation with magenta
/// fallback) and the same [`validate_mesh`] validation, but
/// it does not create a target texture, submit, or read back.
/// Diagnostics/fallback state are not returned by this free
/// function (the pipeline is already the fallback when needed);
/// [`OffscreenRenderer`] is the path that stores them.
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
    draw_mesh_with_load(
        device,
        queue,
        encoder,
        view,
        format,
        mesh,
        mvp,
        base_color,
        wgpu::LoadOp::Clear(CLEAR_COLOR),
    )
}

/// Records a draw of `mesh` like [`draw_mesh`], but with the caller
/// choosing the render pass `load` operation instead of always
/// clearing. Additive for multi-mesh batches: [`draw_meshes`] passes
/// `Clear(CLEAR_COLOR)` for the first draw and `Load` for the rest, so
/// later meshes do not erase earlier ones. Same per-call
/// pipeline/buffer creation and validation as [`draw_mesh`]; an empty
/// (or index-less) mesh records only the pass with `load`.
#[allow(clippy::too_many_arguments)]
pub fn draw_mesh_with_load(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    mesh: &MeshData,
    mvp: Mat4,
    base_color: [f32; 4],
    load: wgpu::LoadOp<wgpu::Color>,
) -> Result<(), RenderError> {
    let vertices = build_vertices(mesh)?;
    let (mesh_pipeline, _diagnostics, _used_fallback) =
        build_pipeline_with_fallback(device, format, SHADER_WGSL);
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
                    load,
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

/// Records a GPU-skinned draw of `mesh` into the caller-supplied
/// `encoder` for the target `view` (skinned counterpart of
/// [`draw_mesh`]; does not submit).
///
/// Uses the coexisting skinned pipeline (see crate docs) built per
/// call with checked compilation + magenta fallback, and the same
/// validation as [`OffscreenRenderer::render_mesh_skinned`]
/// ([`validate_skinned_mesh`]) before recording. The render pass
/// begins with `LoadOp::Clear(CLEAR_COLOR)`; an index-less skinned
/// mesh records only that clear.
#[allow(clippy::too_many_arguments)]
pub fn draw_mesh_skinned(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    mesh: &MeshData,
    mvp: Mat4,
    base_color: [f32; 4],
    joint_matrices: &[Mat4],
) -> Result<(), RenderError> {
    draw_mesh_skinned_with_load(
        device,
        queue,
        encoder,
        view,
        format,
        mesh,
        mvp,
        base_color,
        joint_matrices,
        wgpu::LoadOp::Clear(CLEAR_COLOR),
    )
}

/// Records a GPU-skinned draw like [`draw_mesh_skinned`], but with the
/// caller choosing the render pass `load` operation (skinned
/// counterpart of [`draw_mesh_with_load`]; [`draw_meshes`] uses `Load`
/// for every draw after the first). Same per-call pipeline/buffer
/// creation and validation as [`draw_mesh_skinned`].
#[allow(clippy::too_many_arguments)]
pub fn draw_mesh_skinned_with_load(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    mesh: &MeshData,
    mvp: Mat4,
    base_color: [f32; 4],
    joint_matrices: &[Mat4],
    load: wgpu::LoadOp<wgpu::Color>,
) -> Result<(), RenderError> {
    validate_skinned_mesh(mesh, joint_matrices)?;
    let vertices = build_skinned_vertices(mesh)?;
    let (skinned_pipeline, _diagnostics, _used_fallback) =
        build_skinned_pipeline_with_fallback(device, format, SKINNED_WGSL);
    let draw = if vertices.is_empty() || mesh.indices.is_empty() {
        None
    } else {
        Some(prepare_skinned_draw(
            device,
            queue,
            &skinned_pipeline.bind_group_layout,
            &vertices,
            &mesh.indices,
            mvp,
            base_color,
            joint_matrices,
        )?)
    };
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi skinned mesh pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(draw) = draw.as_ref() {
            pass.set_pipeline(&skinned_pipeline.pipeline);
            pass.set_bind_group(0, &draw.bind_group, &[]);
            pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }
    }
    Ok(())
}

/// Records a batch of [`MeshDraw`]s into the caller-supplied
/// `encoder` for the target `view`, in slice order: the first draw
/// begins its pass with `LoadOp::Clear(CLEAR_COLOR)` and every later
/// draw with `LoadOp::Load`, so meshes accumulate in one target
/// instead of each clearing the previous ones (no depth buffer, so
/// later draws win where they overlap — same painter's-order rule as
/// the sprite batch). An empty batch records only the clear pass.
/// Does not submit.
///
/// Every draw is validated on the CPU before anything is recorded
/// ([`validate_mesh`] for plain draws, [`validate_skinned_mesh`] for
/// skinned ones), so an invalid mesh anywhere in the batch returns
/// `Err` with the encoder untouched. Per-draw pipeline and
/// vertex/index/uniform buffers are still created per draw (the
/// Phase-1 per-call cost of [`draw_mesh`], documented there).
#[allow(clippy::too_many_arguments)]
pub fn draw_meshes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    draws: &[MeshDraw<'_>],
) -> Result<(), RenderError> {
    for draw in draws {
        match draw.skin {
            Some(joint_matrices) => validate_skinned_mesh(draw.mesh, joint_matrices)?,
            None => validate_mesh(draw.mesh)?,
        }
    }
    if draws.is_empty() {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi mesh batch clear pass"),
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
        return Ok(());
    }
    for (index, draw) in draws.iter().enumerate() {
        let load = if index == 0 {
            wgpu::LoadOp::Clear(CLEAR_COLOR)
        } else {
            wgpu::LoadOp::Load
        };
        match draw.skin {
            Some(joint_matrices) => draw_mesh_skinned_with_load(
                device,
                queue,
                encoder,
                view,
                format,
                draw.mesh,
                draw.mvp,
                draw.base_color,
                joint_matrices,
                load,
            )?,
            None => draw_mesh_with_load(
                device,
                queue,
                encoder,
                view,
                format,
                draw.mesh,
                draw.mvp,
                draw.base_color,
                load,
            )?,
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
            uvs: Vec::new(),
            material: None,
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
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
    fn diagnostics_default_has_no_errors() {
        let diagnostics = ShaderDiagnostics::default();
        assert!(!diagnostics.has_errors());
        assert_eq!(diagnostics.errors, Vec::<String>::new());
        assert_eq!(diagnostics.warnings, Vec::<String>::new());
    }

    #[test]
    fn diagnostics_warnings_alone_are_not_errors() {
        let diagnostics = ShaderDiagnostics {
            errors: Vec::new(),
            warnings: vec!["3:5: careful".to_owned()],
        };
        assert!(!diagnostics.has_errors());
        let with_error = ShaderDiagnostics {
            errors: vec!["1:1: broken".to_owned()],
            warnings: Vec::new(),
        };
        assert!(with_error.has_errors());
    }

    #[test]
    fn compilation_message_formats_line_and_column() {
        let message = wgpu::CompilationMessage {
            message: "broken syntax".to_owned(),
            message_type: wgpu::CompilationMessageType::Error,
            location: Some(wgpu::SourceLocation {
                line_number: 3,
                line_position: 5,
                offset: 10,
                length: 2,
            }),
        };
        assert_eq!(
            ShaderDiagnostics::format_compilation_message(&message),
            "3:5: broken syntax"
        );
        let without_location = wgpu::CompilationMessage {
            message: "no location".to_owned(),
            message_type: wgpu::CompilationMessageType::Warning,
            location: None,
        };
        assert_eq!(
            ShaderDiagnostics::format_compilation_message(&without_location),
            "no location"
        );
    }

    #[test]
    fn compilation_messages_map_by_severity() {
        let mut diagnostics = ShaderDiagnostics::default();
        for (message_type, text) in [
            (wgpu::CompilationMessageType::Error, "err"),
            (wgpu::CompilationMessageType::Warning, "warn"),
            (wgpu::CompilationMessageType::Info, "info"),
        ] {
            diagnostics.record_compilation_message(&wgpu::CompilationMessage {
                message: text.to_owned(),
                message_type,
                location: None,
            });
        }
        assert_eq!(diagnostics.errors, ["err"]);
        assert_eq!(diagnostics.warnings, ["warn", "info"]);
        assert!(diagnostics.has_errors());
    }

    #[test]
    fn fallback_wgsl_has_same_entry_points_and_magenta() {
        assert!(FALLBACK_WGSL.contains("fn vs_main"));
        assert!(FALLBACK_WGSL.contains("fn fs_main"));
        assert!(FALLBACK_WGSL.contains("@location(0) position: vec3<f32>"));
        assert!(FALLBACK_WGSL.contains("@location(1) normal: vec3<f32>"));
        assert!(FALLBACK_WGSL.contains("vec4<f32>(1.0, 0.0, 1.0, 1.0)"));
    }

    /// `None` means "no adapter on this machine; skip the GPU tests"
    /// (same gate as the integration tests).
    fn request_test_gpu() -> Option<GpuDevice> {
        match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => Some(gpu),
            Err(dabi_platform::PlatformError::NoAdapter) => {
                eprintln!("skipping GPU shader-fallback test: no adapter available");
                None
            }
            Err(error) => panic!("headless device request failed unexpectedly: {error}"),
        }
    }

    /// Deliberately invalid `WGSL`, injected through the `wgsl`
    /// parameter (the production `SHADER_WGSL` const is never mutated).
    const BAD_WGSL: &str = "@fragment fn main() -> @location(0) vec4<f32> { return broken; }";

    #[test]
    fn good_wgsl_builds_without_fallback() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (_pipeline, diagnostics, used_fallback) =
            build_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, SHADER_WGSL);
        eprintln!("good WGSL diagnostics: {diagnostics:?}");
        assert!(!used_fallback, "valid WGSL must not use the fallback");
        assert!(
            !diagnostics.has_errors(),
            "valid WGSL reported errors: {:?}",
            diagnostics.errors
        );
    }

    #[test]
    fn bad_wgsl_builds_with_magenta_fallback() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (_pipeline, diagnostics, used_fallback) =
            build_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, BAD_WGSL);
        // Evidence for which channel caught the injected error: the
        // `validation error:` / `pipeline validation error:` prefixes
        // come from the error scopes, `line:col:` entries (or bare
        // messages) come from `get_compilation_info`.
        eprintln!(
            "injected bad WGSL diagnostics — errors={:?} warnings={:?}",
            diagnostics.errors, diagnostics.warnings
        );
        assert!(used_fallback, "invalid WGSL must use the fallback");
        assert!(
            diagnostics.has_errors(),
            "invalid WGSL must produce error diagnostics"
        );
        assert_ne!(diagnostics.errors, Vec::<String>::new());
    }

    /// Renders `mesh` once with an explicitly supplied pipeline and
    /// reads back a 64x64 image (test-only helper for the fallback
    /// pipeline, which `OffscreenRenderer` never builds itself).
    fn render_once_with_pipeline(
        gpu: &GpuDevice,
        pipeline: &MeshPipeline,
        mesh: &MeshData,
    ) -> RenderedImage {
        let device = gpu.device().clone();
        let queue = gpu.queue().clone();
        let vertices = build_vertices(mesh).expect("valid test mesh");
        let draw = prepare_draw(
            &device,
            &queue,
            &pipeline.bind_group_layout,
            &vertices,
            &mesh.indices,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
        )
        .expect("draw preparation");
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi fallback test target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let bytes_per_row = aligned_bytes_per_row(64).expect("aligned row size fits");
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dabi fallback test readback"),
            size: u64::from(bytes_per_row) * 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dabi fallback test encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi fallback test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &draw.bind_group, &[]);
            pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(64),
                },
            },
            wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let rgba = readback_buffer(gpu.device(), &readback, 64, 64).expect("readback");
        RenderedImage {
            width: 64,
            height: 64,
            rgba,
        }
    }

    #[test]
    fn fallback_pipeline_renders_opaque_magenta() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (pipeline, _diagnostics, used_fallback) =
            build_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, BAD_WGSL);
        assert!(used_fallback);
        let image = render_once_with_pipeline(&gpu, &pipeline, &triangle_mesh());
        assert_eq!(
            image.pixel(32, 32),
            Some([255, 0, 255, 255]),
            "fallback centre pixel must be opaque magenta"
        );
    }

    fn skinned_triangle_mesh() -> MeshData {
        let mut mesh = triangle_mesh();
        mesh.name = "skinned test triangle".to_owned();
        mesh.joint_indices = vec![[0, 0, 0, 0]; 3];
        mesh.joint_weights = vec![[1.0, 0.0, 0.0, 0.0]; 3];
        mesh
    }

    #[test]
    fn skinned_wgsl_declares_joints_weights_and_storage() {
        for wgsl in [SKINNED_WGSL, SKINNED_FALLBACK_WGSL] {
            assert!(wgsl.contains("@location(2) joints: vec4<u32>"), "{wgsl}");
            assert!(wgsl.contains("@location(3) weights: vec4<f32>"), "{wgsl}");
        }
        assert!(
            SKINNED_WGSL.contains("var<storage, read> skin_matrices: array<mat4x4<f32>>"),
            "skinned WGSL must read joint matrices from storage"
        );
        assert!(SKINNED_FALLBACK_WGSL.contains("vec4<f32>(1.0, 0.0, 1.0, 1.0)"));
        // The plain pipeline stays untouched by the skinned slice.
        assert!(!SHADER_WGSL.contains("skin_matrices"));
        assert!(!SHADER_WGSL.contains("@location(2)"));
    }

    #[test]
    fn build_skinned_vertices_interleaves_skin_fields() {
        let mut mesh = skinned_triangle_mesh();
        mesh.joint_indices[0] = [2, 0, 0, 0];
        mesh.joint_weights[0] = [0.25, 0.75, 0.0, 0.0];
        let vertices = build_skinned_vertices(&mesh).expect("valid skinned mesh");
        assert_eq!(vertices.len(), 3);
        assert_eq!(vertices[0].position, [-0.8, -0.8, 0.0]);
        assert_eq!(vertices[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(vertices[0].joints, [2, 0, 0, 0]);
        assert_eq!(vertices[0].weights, [0.25, 0.75, 0.0, 0.0]);
        assert_eq!(vertices[1].joints, [0, 0, 0, 0]);
        assert_eq!(vertices[1].weights, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn validate_skinned_mesh_rejects_bad_inputs() {
        let identity = [Mat4::IDENTITY];
        // No skinning data on the mesh.
        assert!(matches!(
            validate_skinned_mesh(&triangle_mesh(), &identity),
            Err(RenderError::InvalidMesh(_))
        ));
        assert!(matches!(
            build_skinned_vertices(&triangle_mesh()),
            Err(RenderError::InvalidMesh(_))
        ));
        let mesh = skinned_triangle_mesh();
        // Empty matrix slice.
        assert!(matches!(
            validate_skinned_mesh(&mesh, &[]),
            Err(RenderError::InvalidMesh(_))
        ));
        // Above the MAX_JOINTS cap.
        let too_many = vec![Mat4::IDENTITY; MAX_JOINTS + 1];
        assert!(matches!(
            validate_skinned_mesh(&mesh, &too_many),
            Err(RenderError::InvalidMesh(_))
        ));
        // Non-finite matrix.
        let mut nan_cols = Mat4::IDENTITY.to_cols_array();
        nan_cols[5] = f32::NAN;
        assert!(matches!(
            validate_skinned_mesh(&mesh, &[Mat4::from_cols_array(&nan_cols)]),
            Err(RenderError::InvalidMesh(_))
        ));
        // Joint index beyond the matrix slice.
        let mut bad_index = skinned_triangle_mesh();
        bad_index.joint_indices = vec![[1, 0, 0, 0]; 3];
        assert!(matches!(
            validate_skinned_mesh(&bad_index, &identity),
            Err(RenderError::InvalidMesh(_))
        ));
        // Weights length / finiteness.
        let mut short_weights = skinned_triangle_mesh();
        short_weights.joint_weights = vec![[1.0, 0.0, 0.0, 0.0]];
        assert!(matches!(
            validate_skinned_mesh(&short_weights, &identity),
            Err(RenderError::InvalidMesh(_))
        ));
        let mut nan_weights = skinned_triangle_mesh();
        nan_weights.joint_weights = vec![[f32::NAN, 0.0, 0.0, 0.0]; 3];
        assert!(matches!(
            validate_skinned_mesh(&nan_weights, &identity),
            Err(RenderError::InvalidMesh(_))
        ));
        // Happy path.
        assert!(validate_skinned_mesh(&mesh, &identity).is_ok());
        assert_eq!(MAX_JOINTS, 256);
    }

    #[test]
    fn skinned_good_wgsl_builds_without_fallback() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (_pipeline, diagnostics, used_fallback) =
            build_skinned_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, SKINNED_WGSL);
        eprintln!("good skinned WGSL diagnostics: {diagnostics:?}");
        assert!(
            !used_fallback,
            "valid skinned WGSL must not use the fallback"
        );
        assert!(
            !diagnostics.has_errors(),
            "valid skinned WGSL reported errors: {:?}",
            diagnostics.errors
        );
    }

    /// Renders `mesh` once with an explicitly supplied skinned
    /// pipeline (test-only helper for the skinned fallback, which
    /// `OffscreenRenderer` never builds itself).
    fn render_once_with_skinned_pipeline(
        gpu: &GpuDevice,
        pipeline: &MeshPipeline,
        mesh: &MeshData,
    ) -> RenderedImage {
        let device = gpu.device().clone();
        let queue = gpu.queue().clone();
        let vertices = build_skinned_vertices(mesh).expect("valid test mesh");
        let draw = prepare_skinned_draw(
            &device,
            &queue,
            &pipeline.bind_group_layout,
            &vertices,
            &mesh.indices,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            &[Mat4::IDENTITY],
        )
        .expect("skinned draw preparation");
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi skinned fallback test target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let bytes_per_row = aligned_bytes_per_row(64).expect("aligned row size fits");
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dabi skinned fallback test readback"),
            size: u64::from(bytes_per_row) * 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dabi skinned fallback test encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi skinned fallback test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &draw.bind_group, &[]);
            pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(64),
                },
            },
            wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let rgba = readback_buffer(gpu.device(), &readback, 64, 64).expect("readback");
        RenderedImage {
            width: 64,
            height: 64,
            rgba,
        }
    }

    #[test]
    fn skinned_bad_wgsl_builds_fallback_and_renders_magenta() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (pipeline, diagnostics, used_fallback) =
            build_skinned_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, BAD_WGSL);
        eprintln!(
            "injected bad skinned WGSL diagnostics — errors={:?} warnings={:?}",
            diagnostics.errors, diagnostics.warnings
        );
        assert!(used_fallback, "invalid skinned WGSL must use the fallback");
        assert!(
            diagnostics.has_errors(),
            "invalid skinned WGSL must produce error diagnostics"
        );
        let image = render_once_with_skinned_pipeline(&gpu, &pipeline, &skinned_triangle_mesh());
        assert_eq!(
            image.pixel(32, 32),
            Some([255, 0, 255, 255]),
            "skinned fallback centre pixel must be opaque magenta"
        );
    }

    #[test]
    fn identity_skin_matches_unskinned_render_bytes() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let renderer = OffscreenRenderer::new(&gpu);
        assert!(
            !renderer.skinned_shader_fallback_active(),
            "real skinned WGSL must not fall back: {:?}",
            renderer.skinned_shader_diagnostics()
        );
        assert!(
            !renderer.skinned_shader_diagnostics().has_errors(),
            "skinned WGSL must have no error diagnostics: {:?}",
            renderer.skinned_shader_diagnostics()
        );
        let mesh = skinned_triangle_mesh();
        let unskinned = renderer
            .render_mesh(&mesh, Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], 64, 64)
            .expect("unskinned render");
        let skinned = renderer
            .render_mesh_skinned(
                &mesh,
                &[Mat4::IDENTITY],
                Mat4::IDENTITY,
                [1.0, 1.0, 1.0, 1.0],
                64,
                64,
            )
            .expect("identity-skinned render");
        assert_eq!(
            skinned.rgba, unskinned.rgba,
            "identity skinning must reproduce the unskinned render byte-for-byte"
        );

        // A +0.5x joint translation must visibly move the triangle.
        let translated = renderer
            .render_mesh_skinned(
                &mesh,
                &[Mat4::from_translation(dabi_math::Vec3::new(0.5, 0.0, 0.0))],
                Mat4::IDENTITY,
                [1.0, 1.0, 1.0, 1.0],
                64,
                64,
            )
            .expect("translated-skinned render");
        let differing = unskinned
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(translated.rgba.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        let clear = unskinned.pixel(0, 0).expect("corner pixel");
        let count_plain = unskinned.non_clear_pixel_count(clear);
        let count_shifted = translated.non_clear_pixel_count(clear);
        eprintln!(
            "skinned translation evidence: differing_pixels={differing}, nonclear plain={count_plain}, shifted={count_shifted}"
        );
        assert!(count_plain > 0, "unskinned triangle must cover pixels");
        assert!(count_shifted > 0, "translated triangle must cover pixels");
        assert!(
            differing > 0,
            "translated skinning must change pixels (nonclear {count_plain} vs {count_shifted})"
        );

        // Public-API validation errors.
        let mut bad_index = skinned_triangle_mesh();
        bad_index.joint_indices = vec![[7, 0, 0, 0]; 3];
        let result = renderer.render_mesh_skinned(
            &bad_index,
            &[Mat4::IDENTITY],
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            64,
            64,
        );
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "joint index >= matrices len must be InvalidMesh, got {result:?}"
        );
        let result = renderer.render_mesh_skinned(
            &triangle_mesh(),
            &[Mat4::IDENTITY],
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            64,
            64,
        );
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "non-skinned mesh via skinned path must be InvalidMesh, got {result:?}"
        );
    }

    #[test]
    fn render_skinned_texture_validates_and_creates_texture() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let renderer = OffscreenRenderer::new_from_handles(gpu.device(), gpu.queue());
        let mesh = skinned_triangle_mesh();
        for (width, height) in [(0, 64), (64, 0)] {
            let result = renderer.render_skinned_texture(
                &mesh,
                &[Mat4::IDENTITY],
                Mat4::IDENTITY,
                [1.0, 0.0, 0.0, 1.0],
                width,
                height,
            );
            assert!(
                matches!(result, Err(RenderError::InvalidSize { .. })),
                "size {width}x{height} must be InvalidSize, got {result:?}",
            );
        }
        let mut bad = skinned_triangle_mesh();
        bad.joint_indices = vec![[3, 0, 0, 0]; 3];
        let result = renderer.render_skinned_texture(
            &bad,
            &[Mat4::IDENTITY],
            Mat4::IDENTITY,
            [1.0, 0.0, 0.0, 1.0],
            64,
            64,
        );
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "out-of-range joint index must be InvalidMesh, got {result:?}"
        );
        let texture = renderer
            .render_skinned_texture(
                &mesh,
                &[Mat4::IDENTITY],
                Mat4::IDENTITY,
                [0.8, 0.0, 0.0, 1.0],
                64,
                48,
            )
            .expect("valid skinned mesh must render into a texture");
        assert_eq!(texture.width(), 64);
        assert_eq!(texture.height(), 48);
        assert_eq!(texture.format(), TARGET_FORMAT);
    }

    #[test]
    fn render_mesh_texture_validates_size_and_creates_texture() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        // Constructed from raw handles (the windowed-host path).
        let renderer = OffscreenRenderer::new_from_handles(gpu.device(), gpu.queue());
        let mesh = triangle_mesh();

        // Zero dimensions mirror render_mesh's InvalidSize.
        for (width, height) in [(0, 64), (64, 0), (0, 0)] {
            let result = renderer.render_mesh_texture(
                &mesh,
                Mat4::IDENTITY,
                [1.0, 0.0, 0.0, 1.0],
                width,
                height,
            );
            assert!(
                matches!(result, Err(RenderError::InvalidSize { .. })),
                "size {width}x{height} must be InvalidSize, got {result:?}",
            );
        }

        // Invalid mesh still surfaces draw_mesh's InvalidMesh.
        let mut bad = triangle_mesh();
        bad.indices = vec![0, 1, 7];
        let result =
            renderer.render_mesh_texture(&bad, Mat4::IDENTITY, [1.0, 0.0, 0.0, 1.0], 64, 64);
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "out-of-bounds index must be InvalidMesh, got {result:?}"
        );

        let texture = renderer
            .render_mesh_texture(&mesh, Mat4::IDENTITY, [0.8, 0.0, 0.0, 1.0], 64, 48)
            .expect("valid mesh must render into a texture");
        assert_eq!(texture.width(), 64);
        assert_eq!(texture.height(), 48);
        assert_eq!(texture.format(), TARGET_FORMAT);
    }

    #[test]
    fn render_meshes_offscreen_draws_both_meshes_and_empty_batch_clears() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let renderer = OffscreenRenderer::new_from_handles(gpu.device(), gpu.queue());
        let clear_image = renderer
            .render_mesh(&MeshData::default(), Mat4::IDENTITY, [1.0; 4], 64, 64)
            .expect("empty render gives the clear pixel");
        let clear = clear_image.pixel(0, 0).expect("corner pixel");

        // Empty batch: pure clear.
        let empty = renderer
            .render_meshes_offscreen(&[], 64, 64)
            .expect("empty batch must render");
        assert_eq!(empty.non_clear_pixel_count(clear), 0);

        // Two disjoint triangles: if the second draw cleared again,
        // the first (left) triangle would vanish.
        let mut left = triangle_mesh();
        left.positions = vec![[-0.9, -0.5, 0.0], [-0.1, -0.5, 0.0], [-0.5, 0.5, 0.0]];
        let mut right = triangle_mesh();
        right.positions = vec![[0.1, -0.5, 0.0], [0.9, -0.5, 0.0], [0.5, 0.5, 0.0]];
        let draws = [
            MeshDraw {
                mesh: &left,
                mvp: Mat4::IDENTITY,
                base_color: [1.0, 0.0, 0.0, 1.0],
                skin: None,
            },
            MeshDraw {
                mesh: &right,
                mvp: Mat4::IDENTITY,
                base_color: [0.0, 0.0, 1.0, 1.0],
                skin: None,
            },
        ];
        let image = renderer
            .render_meshes_offscreen(&draws, 64, 64)
            .expect("two-mesh batch must render");
        let left_centre = image.pixel(16, 32).expect("left pixel");
        let right_centre = image.pixel(48, 32).expect("right pixel");
        assert_ne!(left_centre, clear, "left triangle must be drawn");
        assert_ne!(
            right_centre, clear,
            "right triangle must be drawn (not cleared away)"
        );
        assert_ne!(
            left_centre, right_centre,
            "draws must keep their own colours"
        );

        // One invalid mesh anywhere rejects the whole batch.
        let mut bad = triangle_mesh();
        bad.indices = vec![0, 1, 7];
        let bad_draws = [
            MeshDraw {
                mesh: &left,
                mvp: Mat4::IDENTITY,
                base_color: [1.0, 0.0, 0.0, 1.0],
                skin: None,
            },
            MeshDraw {
                mesh: &bad,
                mvp: Mat4::IDENTITY,
                base_color: [0.0, 1.0, 0.0, 1.0],
                skin: None,
            },
        ];
        let result = renderer.render_meshes_offscreen(&bad_draws, 64, 64);
        assert!(
            matches!(result, Err(RenderError::InvalidMesh(_))),
            "invalid second mesh must be InvalidMesh, got {result:?}"
        );
        // Zero size mirrors render_mesh's InvalidSize.
        let result = renderer.render_meshes_offscreen(&draws, 0, 64);
        assert!(matches!(result, Err(RenderError::InvalidSize { .. })));
    }

    #[test]
    fn sprite_wgsl_generates_quad_without_vertex_inputs() {
        for wgsl in [SPRITE_WGSL, SPRITE_FALLBACK_WGSL] {
            assert!(wgsl.contains("@builtin(vertex_index)"), "{wgsl}");
            assert!(wgsl.contains("array<vec2<f32>, 6>"), "{wgsl}");
            assert!(
                wgsl.contains("var tex: texture_2d<f32>"),
                "sprite WGSL must declare the sampled texture: {wgsl}"
            );
            assert!(
                wgsl.contains("var samp: sampler"),
                "sprite WGSL must declare the sampler: {wgsl}"
            );
            // No mesh-style vertex attributes: the quad is
            // shader-generated, so no vertex buffers are bound.
            assert!(!wgsl.contains("@location(0) position"), "{wgsl}");
        }
        assert!(SPRITE_WGSL.contains("textureSample(tex, samp, uv)"));
        assert!(SPRITE_FALLBACK_WGSL.contains("vec4<f32>(1.0, 0.0, 1.0, 1.0)"));
    }

    #[test]
    fn sprite_mvp_matches_transform2_points() {
        use dabi_math::{Vec2, Vec3};
        let transform = Transform2 {
            translation: Vec2::new(10.0, -3.0),
            rotation: core::f32::consts::FRAC_PI_2,
            scale: Vec2::new(2.0, 0.5),
        };
        let mvp = sprite_mvp(&transform);
        for point in [
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::new(-0.5, 0.5),
            Vec2::new(3.0, -2.0),
        ] {
            let expected = transform.transform_point(point);
            let actual = mvp.transform_point3(Vec3::new(point.x, point.y, 0.0));
            assert!(
                (actual.x - expected.x).abs() <= 1e-5 && (actual.y - expected.y).abs() <= 1e-5,
                "sprite_mvp point {point:?}: actual ({}, {}), expected {expected:?}",
                actual.x,
                actual.y
            );
            assert_eq!(actual.z, 0.0);
        }
        assert_eq!(sprite_mvp(&Transform2::IDENTITY), Mat4::IDENTITY);
    }

    #[test]
    fn sprite_good_wgsl_builds_without_fallback() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (_pipeline, diagnostics, used_fallback) = build_sprite_pipeline_with_fallback(
            gpu.device(),
            TARGET_FORMAT,
            SPRITE_WGSL,
            SpriteBlend::Replace,
        );
        eprintln!("good sprite WGSL diagnostics: {diagnostics:?}");
        assert!(
            !used_fallback,
            "valid sprite WGSL must not use the fallback"
        );
        assert!(
            !diagnostics.has_errors(),
            "valid sprite WGSL reported errors: {:?}",
            diagnostics.errors
        );
    }

    #[test]
    fn sprite_bad_wgsl_builds_fallback_and_renders_magenta() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (pipeline, diagnostics, used_fallback) = build_sprite_pipeline_with_fallback(
            gpu.device(),
            TARGET_FORMAT,
            BAD_WGSL,
            SpriteBlend::Replace,
        );
        eprintln!(
            "injected bad sprite WGSL diagnostics — errors={:?} warnings={:?}",
            diagnostics.errors, diagnostics.warnings
        );
        assert!(used_fallback, "invalid sprite WGSL must use the fallback");
        assert!(
            diagnostics.has_errors(),
            "invalid sprite WGSL must produce error diagnostics"
        );
        // Render through the fallback pipeline (constructed
        // directly: same-module test can set the private fields)
        // to prove it draws the shader-generated quad in magenta.
        let renderer = SpriteRenderer {
            device: gpu.device().clone(),
            queue: gpu.queue().clone(),
            format: TARGET_FORMAT,
            pipeline,
            blend: SpriteBlend::Replace,
            used_fallback_shader: used_fallback,
            shader_diagnostics: diagnostics,
        };
        assert!(renderer.fallback_active());
        let texture = SpriteTexture::from_rgba8(
            gpu.device(),
            gpu.queue(),
            2,
            2,
            &[
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        )
        .expect("fallback test texture");
        let image = renderer
            .render_sprite(
                &texture,
                Mat4::IDENTITY,
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                64,
                64,
            )
            .expect("fallback sprite render");
        assert_eq!(
            image.pixel(32, 32),
            Some([255, 0, 255, 255]),
            "sprite fallback centre pixel must be opaque magenta"
        );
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
            RenderError::InvalidTexture("bad texture"),
        ];
        for error in &errors {
            let text = error.to_string();
            assert!(!text.is_empty(), "empty Display for {error:?}");
            assert!(text.len() > 10, "suspiciously short Display: {text}");
        }
    }
}
