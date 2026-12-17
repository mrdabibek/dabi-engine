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
//! (`SKINNED_WGSL` / `create_skinned_pipeline_from`) whose vertex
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
//! magenta fallback (`SKINNED_FALLBACK_WGSL`) whose vertex inputs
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
//! glyph atlases) alpha-blends, back-compatibly. Sprite animation
//! clips (additive, v1) sample such a UV rect by time:
//! [`SpriteAnimClip`] / [`SpriteAnimMode`] are pure CPU data with
//! [`SpriteAnimClip::frame_at`] (no per-frame duration weighting and
//! no frame events — see the type docs for the exact index math);
//! callers feed the returned rect into [`SpriteDraw::uv_rect`] (or
//! [`SpriteRenderer::draw_sprite`]) themselves.
//!
//! CPU particle slice (additive, v1): [`ParticleSystem`] simulates
//! [`Particle`]s on the CPU (semi-implicit Euler, exponential drag,
//! linear alpha fade-out, deterministic seeded
//! [`ParticleSystem::emit_burst`]) and renders them as
//! camera-facing billboard sprites through the unchanged batched
//! sprite path ([`ParticleSystem::build_draws`] /
//! [`render_particles_offscreen`]). No new pipeline: existing
//! sprite/mesh renders are byte-identical.
//!
//! Metallic-roughness PBR slice (additive, non-skinned v1): a
//! Cook-Torrance direct-lighting pipeline ([`PBR_WGSL`] /
//! [`PbrRenderer`] / [`PbrMeshDraw`]) coexisting with the lambert
//! path above, which is unchanged (so the golden renders are
//! unaffected). Two fixed directional lights and a hemisphere
//! ambient are constants in the shader (see [`PBR_WGSL`]), plus
//! gradient-environment image-based lighting v1: diffuse and
//! specular IBL sampled from a procedural 64x32 `Rgba16Float`
//! equirect gradient sky generated by [`PbrRenderer`] at
//! construction (no external HDR asset; single mip, no PMREM
//! prefilter — roughness blur is approximated by a scalar in the
//! shader), scaled by the renderer-global
//! [`PbrRenderer::set_env_intensity`]. Directional shadow
//! mapping v1 (key light only) renders a 2048x2048 depth map
//! from the fixed key-light rig ([`light_view_proj`]) with a
//! depth-only pipeline ([`SHADOW_WGSL`]) before the colour
//! pass; the PBR fragment stage PCF-filters (3x3
//! `textureSampleCompare`) that map against the key light
//! only (the fill light stays unshadowed in v1). There is no
//! normal mapping or skinning in this slice, and material
//! metallic/roughness/exposure are per-draw parameters
//! ([`PbrMaterial`]), not scene/material data yet.
//! Linear radiance is multiplied by the per-material exposure and
//! passed through an ACES filmic tonemapping approximation (see
//! [`PBR_WGSL`]) before the `Rgba8UnormSrgb` target encodes it.
//! Finite metallic/roughness outside `0..=1` are clamped at
//! upload; non-finite values and a negative/non-finite exposure
//! are rejected.
//!
//! Clustered Forward+ lighting slice (additive, v1): the standalone
//! [`render_clustered_pbr_offscreen`] helper pairs the same
//! Cook-Torrance GGX/Smith/Fresnel direct-light math and ACES
//! filmic tonemapping with a CPU-built, GPU-consumed light cluster
//! grid ([`build_clusters`] / [`ClusteredLightGrid`] /
//! [`CLUSTERED_PBR_WGSL`]). It draws one world-space mesh (no model
//! matrix, textures, skinning or depth buffer) with up to
//! [`MAX_CLUSTERED_POINT_LIGHTS`] (64) radius-bounded point lights
//! plus at most one optional directional light; the material is
//! fixed to a white dielectric (`metallic = 0.0`,
//! `roughness = 0.9`, `exposure = 1.0`). The view is divided into a
//! [`ClusterConfig`] grid of screen tiles (`tiles_x` x `tiles_y`,
//! default `16` x `9`) and logarithmic depth slices
//! (`slices_z`, default `24`) spanning fixed cluster near/far
//! planes [`CLUSTER_NEAR`] (`0.1`) and [`CLUSTER_FAR`] (`100.0`):
//! a view depth `d` maps to slice
//! `floor(ln(clamp(d, near, far)) * slice_scale + slice_bias)`
//! clamped to `0..slices_z - 1`, where
//! `slice_scale = slices_z / ln(far / near)` and
//! `slice_bias = -slice_scale * ln(near)`; screen tile indices are
//! `floor((ndc * 0.5 + 0.5) * tiles)` clamped to
//! `0..tiles - 1` (in the shader fed from pixel coordinates as
//! `floor(pixel.x * tiles_x / width)` and
//! `floor((height - pixel.y) * tiles_y / height)`, Y counted up from
//! the bottom NDC edge to match the CPU builder). The CPU builder and WGSL use
//! the same formulas and the same slice-major cluster index
//! `(slice * tiles_y + tile_y) * tiles_x + tile_x`, exchanging flat
//! read-only storage buffers (`cluster_meta` `array<vec2<u32>>` of
//! `(offset, count)`, `light_indices` `array<u32>`, and `light_data`
//! `array<vec4<f32>>` holding `(position, radius)` /
//! `(colour, intensity)` pairs). Point-light attenuation is
//! `clamp(1 - (d / radius)^2, 0, 1)^2` multiplied by
//! `intensity * color`; there is no point-light shadowing (and no
//! shadowing of the optional directional light) and no IBL or
//! ambient term in this v1 path, so unlit drawn fragments are black
//! after ACES. Cluster membership is conservative (a light is
//! referenced by every cluster its projected AABB/depth range
//! overlaps), references are sorted ascending by light index, and
//! exceeding [`MAX_CLUSTER_LIGHT_REFS`] returns
//! [`RenderError::ClusterOverflow`] instead of truncating. The
//! existing PBR pipeline and its tests are unchanged.
//!
//! Deferred shading slice (additive, v1): [`render_deferred_offscreen`]
//! renders a multi-object scene into an MRT G-buffer and then shades it
//! in a separate fullscreen light pass (no runtime toggle in the
//! existing scene renderer yet — callers opt in by calling this helper).
//! The G-buffer pass draws `&[DeferredDraw]` (each with an
//! `Arc<MeshData>`, a model `Mat4`, and a per-draw
//! [`DeferredMaterial`]) into two `Rgba8Unorm` colour attachments —
//! `@location(0)` = linear albedo RGB + metallic A, `@location(1)` =
//! encoded world normal `xyz * 0.5 + 0.5` + roughness A — plus a
//! `Depth32Float` depth buffer (depth write/test `Less`, clear `1.0`).
//! The light pass draws a vertex-buffer-free fullscreen triangle; it
//! loads the G-buffer texels with `textureLoad`, reconstructs world
//! position from the depth texel via `inverse(view_proj) * clip(ndc.xy,
//! depth, 1)` (depth is WebGPU clip-space `z/w` in `0..=1`), and applies
//! the same Cook-Torrance GGX/Smith/Fresnel direct-light BRDF and ACES
//! filmic tonemapping as [`PBR_WGSL`] for at most one optional
//! directional light plus up to [`MAX_DEFERRED_POINT_LIGHTS`] (16)
//! radius-bounded point lights (same `clamp(1 - (d/r)^2, 0, 1)^2`
//! attenuation as the clustered path), written to the
//! `Rgba8UnormSrgb` target. Background texels (`depth >= 1.0`) emit the
//! linear [`CLEAR_COLOR`] components, which sRGB-encode to the same
//! bytes as a clear pass; an empty `draws` slice takes a clear-only
//! fast path. Limits, stated honestly: 8-bit `Rgba8Unorm` G-buffer
//! precision (documented), max 16 point lights + 1 directional light,
//! no shadows, no IBL/ambient, no transparency, no normal maps/textures,
//! no MSAA, fixed exposure [`DEFERRED_PBR_EXPOSURE`] (`1.0`), normal
//! transform uses the inverse-transpose of the draw's model matrix,
//! finite material values are clamped (base colour to `0..=1`,
//! metallic to `0..=1`, roughness to `0.045..=1`), and the pipelines,
//! bind groups and per-draw vertex/index/uniform buffers are recreated
//! on every call (v1 per-call cost, no persistent cache). Validation is
//! exposed CPU-only through [`validate_deferred_scene`] (and
//! [`DeferredDraw::validate`] / [`DeferredMaterial::validate`]).
//!
//! Instancing / CPU frustum culling / automatic LOD selection slice
//! (additive, v1): [`LodChain`] / [`LodLevel`] validate 1..=4 owned
//! mesh levels (`Arc<MeshData>`) with strictly increasing finite
//! positive `max_distance` thresholds, and [`select_lod`] picks the
//! first level whose `max_distance >= distance` (`NaN`, `-infinity`
//! and non-positive distances select level 0; `+infinity` or beyond
//! the last threshold selects the last level). [`InstancedSet`] pairs
//! a chain with [`Instance`] draws (`transform: Mat4`, linear RGBA
//! `tint`); [`cull_and_bucket`] deterministically culls on the CPU by
//! testing the eight transformed corners of the selected level's AABB
//! against the six WebGPU clip-space half-spaces (conservative: boxes
//! straddling a plane are kept) and groups visible instances into
//! per-LOD buckets by Euclidean distance from `camera_pos` to the
//! transformed union-bounds center. [`render_instanced_offscreen`]
//! draws those buckets with [`INSTANCED_WGSL`] as one instanced
//! `draw_indexed` per non-empty LOD level using step-mode-`Instance`
//! vertex attributes (transform columns at `@location(2..=5)`, tint at
//! `@location(6)`) and returns [`RenderStats`]. Limits, stated
//! honestly: CPU frustum culling only (no Hi-Z occlusion queries / GPU
//! culling), no indirect draw, no impostors, fixed lambert directional
//! shading with per-instance tint (not PBR, no IBL/shadows/depth
//! buffer), only visible instances uploaded, and the pipeline plus
//! per-drawn-LOD vertex/index/instance/uniform buffers are recreated
//! on every call (v1 per-call cost, no persistent cache).
//!
//! Shader validation / fallback (spec §7, Phase 1 gate slice): every
//! pipeline is built from a shader module compiled through
//! `compile_shader_checked`, which merges **both** wgpu diagnostic
//! channels — a `Validation` error scope around creation and
//! `ShaderModule::get_compilation_info`. `wgpu` documents that the
//! error scope does *not* carry detailed shader-creation errors, so
//! compilation info is authoritative for `WGSL` errors; the scope
//! channel catches pipeline-descriptor validation instead. If the
//! candidate source has errors, `build_pipeline_with_fallback`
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
use std::sync::Arc;
use std::sync::mpsc;
use std::sync::mpsc::TryRecvError;
use std::task::{Context, Poll};

use dabi_asset_types::MeshData;
use dabi_math::{Transform3, Vec3, orthographic_rh};
use dabi_platform::GpuDevice;

/// Re-exported `glam` matrix type (via `dabi_math`), used for the `MVP`.
pub use dabi_math::Mat4;
/// Re-exported 2D transform (via `dabi_math`), converted to a sprite
/// `MVP` by [`sprite_mvp`].
pub use dabi_math::Transform2;

/// CPU particle system (v1): [`Particle`] pool simulated on the CPU
/// ([`ParticleSystem`]) and drawn as camera-facing billboards
/// through the batched sprite path — see the `particles` module.
pub mod particles;
pub use particles::{Particle, ParticleSystem, render_particles_offscreen};

/// Procedural heightfield terrain mesh generation (v1, single
/// mesh): deterministic seeded value-noise heights, upward-wound
/// indices, computed normals, planar UVs — see the `terrain`
/// module for the exact formula and scope limits (no chunks /
/// LOD / sculpt-paint / collision export yet).
pub mod terrain;
pub use terrain::{
    MAX_TERRAIN_OCTAVES, MAX_TERRAIN_RESOLUTION, TerrainConfig, generate_terrain, height_at,
    terrain_uv,
};

/// The array bundle returned by [`build_terrain_mesh`]:
/// `(positions, normals, indices, uvs)`, each parallel to the
/// others per-vertex (indices address positions/normals/uvs).
pub type TerrainMeshArrays = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>, Vec<[f32; 2]>);

/// Tuple-shaped terrain mesh builder for `spec`:
/// `(positions, normals, indices, uvs)` ([`TerrainMeshArrays`]).
///
/// Deterministic thin wrapper over [`generate_terrain`] (same seed +
/// spec yields bit-identical arrays; see the `terrain` module for the
/// exact noise formula, grid, winding, normal, and UV conventions,
/// plus its validation rules — invalid specs fail with the same
/// [`RenderError::InvalidMesh`]). Prefer [`generate_terrain`] when a
/// full [`MeshData`] (bounds, name, material) is needed; this form is
/// for callers that assemble their own mesh record from the arrays.
pub fn build_terrain_mesh(spec: &TerrainConfig) -> Result<TerrainMeshArrays, RenderError> {
    let mesh = generate_terrain(spec)?;
    Ok((mesh.positions, mesh.normals, mesh.indices, mesh.uvs))
}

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
    /// A sprite animation clip cannot be used: its frame list is
    /// empty, its frame rate is not positive and finite, or a frame
    /// UV rectangle has a non-finite component (see
    /// [`SpriteAnimClip::validate`]).
    #[error("invalid sprite animation clip: {0}")]
    InvalidSpriteAnim(&'static str),
    /// A shader graph cannot be validated or compiled to `WGSL`:
    /// duplicate or unknown node ids, unknown ports, port type
    /// mismatches, a cycle, multiple edges into one input, a missing
    /// required input, a missing or multiple `Surface` root node, a
    /// texture binding outside the declared texture count, or a
    /// non-finite constant (see [`ShaderGraph::validate`]).
    #[error("invalid shader graph: {0}")]
    InvalidShaderGraph(String),
    /// A point-light or directional-light input to the clustered
    /// Forward+ path is invalid: more than
    /// [`MAX_CLUSTERED_POINT_LIGHTS`] point lights, a non-finite
    /// component, a non-positive/non-finite radius, a negative
    /// intensity/colour, or a zero/non-finite directional travel
    /// direction (see [`validate_point_lights`] and
    /// [`PointLight::validate`]).
    #[error("invalid lights: {0}")]
    InvalidLights(&'static str),
    /// A [`ClusterConfig`] or a clustering input is invalid: a zero
    /// or oversized grid axis, a grid whose cluster count exceeds
    /// [`MAX_CLUSTER_CLUSTERS`], a zero target extent, or a
    /// non-finite `view_proj`/`camera_pos`.
    #[error("invalid cluster configuration: {0}")]
    InvalidClusterConfig(&'static str),
    /// The clustered Forward+ light reference list would exceed
    /// [`MAX_CLUSTER_LIGHT_REFS`] entries; the request is rejected
    /// rather than truncated.
    #[error("clustered light references exceed limit {limit}")]
    ClusterOverflow {
        /// Maximum allowed reference count (`MAX_CLUSTER_LIGHT_REFS`).
        limit: usize,
    },
    /// Checked compilation or pipeline validation of a renderer's
    /// embedded shader failed (only used by paths without a magenta
    /// fallback pipeline).
    #[error("shader compilation failed: {0}")]
    ShaderCompile(String),
    /// An instancing, culling or LOD input is invalid: a LOD chain
    /// must have 1..=[`MAX_LOD_LEVELS`] levels with finite, strictly
    /// increasing positive `max_distance` values and non-empty valid
    /// meshes with finite ordered bounds; instance transforms/tints,
    /// the render `view_proj` and `camera_pos` must be finite.
    #[error("invalid instancing input: {0}")]
    InvalidInstancing(&'static str),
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
/// pipeline; matches `@location(0..3)` in `SKINNED_WGSL` and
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
/// and [`draw_mesh`] via `build_pipeline_with_fallback`); on any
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
/// `SKINNED_WGSL` (position+normal+joints+weights, so it can be fed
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
/// `create_sprite_pipeline_from`; on error the magenta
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

/// Key ("sun") light **travel** direction: the way the light
/// propagates, exactly as written in [`PBR_WGSL`]
/// (`vec3<f32>(-0.45, -1.0, -0.35)`; the shader's to-light
/// direction is `L = -normalize(KEY_LIGHT_DIR)`). This Rust
/// constant and the WGSL literal are the same fixed rig
/// written twice (WGSL has no import of Rust constants); they
/// must be edited together — the `pbr_wgsl_declares_...` unit
/// test pins both spellings. Not normalized as stored; use
/// [`key_light_dir_normalized`] (normalized ≈
/// `(-0.391, -0.869, -0.304)`).
pub const KEY_LIGHT_DIR: [f32; 3] = [-0.45, -1.0, -0.35];

/// Fill light travel direction, mirroring the
/// `vec3<f32>(0.6, -0.4, 0.5)` literal in [`PBR_WGSL`] (see
/// [`KEY_LIGHT_DIR`] for the shared-rig rule). The fill light
/// is never shadowed in v1 (key light only), so no CPU rig
/// consumes this yet; it is exported as part of the documented
/// fixed-light rig.
pub const FILL_LIGHT_DIR: [f32; 3] = [0.6, -0.4, 0.5];

/// Key light radiance, mirroring
/// `vec3<f32>(1.0, 1.0, 1.0) * 3.0` in [`PBR_WGSL`] (see
/// [`KEY_LIGHT_DIR`] for the shared-rig rule).
pub const KEY_LIGHT_RADIANCE: [f32; 3] = [3.0, 3.0, 3.0];

/// Fill light radiance, mirroring
/// `vec3<f32>(0.4, 0.45, 0.55) * 0.8` in [`PBR_WGSL`] (see
/// [`KEY_LIGHT_DIR`] for the shared-rig rule).
pub const FILL_LIGHT_RADIANCE: [f32; 3] = [0.4 * 0.8, 0.45 * 0.8, 0.55 * 0.8];

/// The key light travel direction, normalized (see
/// [`KEY_LIGHT_DIR`]). The vector is a non-zero literal, so
/// the normalization is always finite.
#[must_use]
pub fn key_light_dir_normalized() -> [f32; 3] {
    Vec3::from_array(KEY_LIGHT_DIR).normalize().to_array()
}

/// Half-extent (meters) of the square orthographic shadow
/// frustum used by [`light_view_proj`] in
/// [`PbrRenderer`]'s shadow pass: the key-light shadow map
/// covers the world square `-8..=8` (in light view space)
/// around the origin. Fixed v1 bound (no cascades, no
/// per-scene fitting): receivers outside the frustum are
/// lit (the shader's out-of-frustum guard returns a shadow
/// factor of `1.0` there).
pub const SHADOW_EXTENT: f32 = 8.0;

/// Edge length (texels) of the square shadow map texture
/// owned by [`PbrRenderer`].
pub const SHADOW_MAP_SIZE: u32 = 2048;

/// World → key-light clip matrix for the shadow rig:
/// orthographic projection of half-extent `shadow_extent`
/// (see [`SHADOW_EXTENT`]) through a light camera placed at
/// `-normalize(KEY_LIGHT_DIR) * 20.0` (i.e. 20 m from the
/// origin opposite the travel direction, looking along the
/// travel direction at the origin) with world `+Y` up (not
/// parallel to the view direction: the travel direction's
/// normalized `y` is ≈ `-0.87`).
///
/// The view matrix is
/// `Transform3::looking_at(eye, origin, +Y).to_matrix().inverse()`
/// (the `looking_at` transform is local-to-world, so its
/// matrix inverse is the world-to-view matrix). The
/// projection is [`orthographic_rh`] with `near = 1.0`,
/// `far = 40.0` — the origin is at distance 20, so scene
/// points within roughly `±19` m of the origin along the
/// light axis stay inside the depth range — composed with a
/// `z` remap (`z' = 0.5·z + 0.5·w`) mapping the OpenGL-style
/// NDC `z ∈ [-1, 1]` of `orthographic_rh` to the WebGPU
/// clip/depth range `z ∈ [0, 1]`; without the remap the
/// depth attachment would clip everything nearer than the
/// frustum midpoint. The origin therefore maps to NDC
/// `(0, 0, ≈0.487)`.
///
/// A non-finite or non-positive `shadow_extent` falls back
/// to [`SHADOW_EXTENT`] (documented here so a bad caller
/// value cannot poison every draw's uniforms with NaNs).
#[must_use]
pub fn light_view_proj(shadow_extent: f32) -> Mat4 {
    let extent = if shadow_extent.is_finite() && shadow_extent > 0.0 {
        shadow_extent
    } else {
        SHADOW_EXTENT
    };
    let travel = Vec3::from_array(KEY_LIGHT_DIR).normalize();
    let eye = -travel * 20.0;
    let view = Transform3::looking_at(eye, Vec3::ZERO, Vec3::Y)
        .to_matrix()
        .inverse();
    // OpenGL-style z [-1, 1] -> WebGPU z [0, 1] (see docs):
    // columns are (x, 0, 0, 0), (0, y, 0, 0), (0, 0, 0.5, 0),
    // (0, 0, 0.5, 1) in column-major `to_cols_array` order.
    let depth_remap = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.5, 0.0, //
        0.0, 0.0, 0.5, 1.0,
    ]);
    let projection = depth_remap * orthographic_rh(-extent, extent, -extent, extent, 1.0, 40.0);
    projection * view
}

/// Interleaved position+normal+uv vertex for the PBR pipeline;
/// matches `@location(0/1/2)` in [`PBR_WGSL`] and
/// [`PBR_VERTEX_LAYOUT`] below (stride 32, normal at 12, uv at 24).
/// Meshes without UVs feed `[0.0, 0.0]` UVs (see
/// `build_pbr_vertices`): the attribute always exists, so the
/// pipeline layout never changes per mesh, but such a draw never
/// *uses* the UVs (see [`PbrMaterial::texture`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct PbrVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

const _: () = assert!(core::mem::size_of::<PbrVertex>() == 32);

const PBR_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: core::mem::offset_of!(PbrVertex, normal) as wgpu::BufferAddress,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: core::mem::offset_of!(PbrVertex, uv) as wgpu::BufferAddress,
        shader_location: 2,
    },
];

const PBR_VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: core::mem::size_of::<PbrVertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &PBR_VERTEX_ATTRIBUTES,
};

/// The PBR uniform block, in WGSL field order: `mvp`, `model` and
/// `normal_matrix` (three `mat4x4<f32>`, 64 bytes each, column-major
/// as `Mat4::to_cols_array` produces; the shader uses the upper 3x3
/// of `normal_matrix`), then `cam_pos` (`xyz` = world-space camera
/// position, `w` unused), `base_color_factor`, `params`
/// (`x` = metallic, `y` = roughness, `z` = use-texture flag
/// `0.0`/`1.0`, `w` = exposure), `env_params`
/// (`x` = renderer-global IBL intensity from
/// [`PbrRenderer::set_env_intensity`], `yzw` unused padding, always
/// `0.0`), `light_mvp` (world → key-light clip, from
/// [`light_view_proj`]) and `shadow_params`
/// (`x` = shadows enabled `0.0`/`1.0`, `y` = shadow intensity
/// `0..=1` from [`PbrRenderer::set_shadow_intensity`], `zw`
/// unused padding, always `0.0`). Every field is 16-byte
/// aligned in both the Rust `#[repr(C)]` layout and WGSL's
/// uniform layout, so the block is 336 bytes total (asserted
/// below).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct PbrUniforms {
    mvp: [f32; 16],
    model: [f32; 16],
    normal_matrix: [f32; 16],
    cam_pos: [f32; 4],
    base_color_factor: [f32; 4],
    params: [f32; 4],
    env_params: [f32; 4],
    light_mvp: [f32; 16],
    shadow_params: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<PbrUniforms>() == 336);

/// `min_binding_size` for the PBR uniform entry (336 bytes,
/// asserted above).
const PBR_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(336) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Embedded `WGSL` for the metallic-roughness PBR pipeline (v1,
/// non-skinned; skinned PBR is deferred — skinned draws keep using
/// the lambert-lite skinned pipeline).
///
/// Vertex stage: `position`/`normal`/`uv` at `@location(0/1/2)`;
/// world normal = upper 3x3 of `normal_matrix` (the caller supplies
/// the inverse-transpose), world position via `model`, clip
/// position via `mvp`. Bindings: `@group(0) @binding(0)` uniforms
/// (`PbrUniforms`), `@binding(1)` sampled texture, `@binding(2)`
/// filtering sampler, `@binding(3)` the environment texture
/// (64x32 `Rgba16Float` equirect gradient, see
/// `build_env_gradient_bytes`), `@binding(4)` its filtering
/// sampler (repeat on U for the equirect seam, clamp on V),
/// `@binding(5)` the 2048x2048 `Depth32Float` shadow map
/// (`texture_depth_2d`), and `@binding(6)` its comparison
/// sampler (`LessEqual`). The vertex stage also emits
/// `light_pos = light_mvp * model * position` for the shadow
/// lookup. The
/// texture is sampled (and multiplied into
/// `base_color_factor`) only when `params.z > 0.5`, which the CPU
/// sets only when the material has a texture *and* the mesh has UVs
/// (see [`PbrMaterial::texture`]); a sampled `Rgba8UnormSrgb`
/// texture decodes to linear automatically (same convention as the
/// sprite path).
///
/// Fragment stage (Cook-Torrance direct lighting, structure after
/// the `LearnOpenGL` PBR tutorial, written fresh; `π` = PI): with
/// `N` the normalized world normal (zero-length falls back to
/// `+Z`, as in the lambert shader), `V = normalize(cam_pos -
/// world_pos)`, `albedo` = base color (times texel when textured),
/// `metallic`/`roughness` clamped to `0..=1` (roughness also
/// floored at `0.045` in-shader for GGX stability):
/// `F0 = mix(0.04, albedo, metallic)`; per light with to-light
/// direction `L` and `H = normalize(V + L)`, `D` = GGX distribution
/// (`alpha = roughness²`), `G` = Smith-Schlick-GGX
/// (`k = roughness² / 2`, `G = G1(NdotV) * G1(NdotL)`), `F` =
/// Fresnel-Schlick (`F0 + (1 - F0) * (1 - HdotV)^5`):
/// `specular = D * G * F / (4 * NdotV * NdotL)`,
/// `diffuse = ((1 - F) * (1 - metallic)) * albedo / π`, and the
/// light contributes `(diffuse + specular) * radiance * NdotL`
/// (zero when `NdotL <= 0`). Ambient is a hemisphere irradiance
/// `mix(0.08, 0.25, N.y * 0.5 + 0.5)` (ground/sky greys) times
/// `albedo / π * (1 - metallic)` — diffuse only. On top of that,
/// gradient-environment IBL v1 adds, with directions mapped to
/// equirect UV by `dir_to_env_uv` (`u = atan2(z, x)/2π + 0.5`,
/// `v = acos(y)/π`, so `v = 0` is the zenith row of the uploaded
/// texture and `v = 0.5` the horizon): specular IBL
/// `env_spec * FresnelSchlick(NdotV, F0) * (1 - 0.7·roughness) *
/// env_intensity` sampled along `R = reflect(-V, N)` (the
/// roughness scalar approximates prefilter blur — single-mip env,
/// no PMREM), and diffuse IBL
/// `env_irr(N) * albedo * (1 - metallic) * env_intensity / (2π)`
/// (the `0.5/π` factor is the documented v1 approximation of the
/// cosine-weighted hemisphere integral over the gradient sky).
/// `env_intensity` is `env_params.x`, the renderer-global set by
/// [`PbrRenderer::set_env_intensity`] (default `1.0`; `0.0`
/// disables IBL entirely, restoring the pre-IBL direct-only
/// look). Lights are fixed constants, not scene
/// objects: the key light travels along `(-0.45, -1.0, -0.35)`
/// (so `L = -normalize(...)`, i.e. from up/right/front) with
/// radiance `vec3(1) * 3.0`; the fill travels along
/// `(0.6, -0.4, 0.5)` with radiance `vec3(0.4, 0.45, 0.55) * 0.8`.
/// Those literals are the WGSL spellings of the Rust rig
/// constants [`KEY_LIGHT_DIR`] / [`FILL_LIGHT_DIR`] /
/// [`KEY_LIGHT_RADIANCE`] / [`FILL_LIGHT_RADIANCE`] (the single
/// documented source of truth, written in both languages).
/// Shadows v1: the key light's contribution is multiplied by
/// a 3x3-PCF `textureSampleCompare` factor against the
/// shadow map recorded by [`SHADOW_WGSL`] (comparison
/// `LessEqual`, reference depth biased by `0.002` in-shader,
/// on top of the depth pipeline's constant/slope depth bias;
/// shadow UVs outside `[0, 1]` or depths outside `[0, 1]`
/// return factor `1.0`, i.e. lit), blended by
/// `shadow_params.x * shadow_params.y` (enabled × intensity,
/// see [`PbrRenderer::set_shadows_enabled`] /
/// [`PbrRenderer::set_shadow_intensity`]). The fill light,
/// hemisphere ambient and IBL are unshadowed in v1.
/// Tonemapping: the linear lighting sum is multiplied by the
/// per-material exposure (`params.w`, see [`PbrMaterial::exposure`])
/// and passed through `aces_filmic` — the ACES filmic fitted
/// approximation (Stephen Hill's fit, as popularised by Krzysztof
/// Narkowicz): an input colour matrix, the rational per-channel
/// curve `(x * (2.51x + 0.03)) / (x * (2.43x + 0.59) + 0.14)`
/// clamped to `0..=1`, then an output colour matrix. This is the
/// well-known approximation only, **not** the full ACES stack.
/// The tonemapped (display-referred approximation) result is
/// written to the `Rgba8UnormSrgb` target, which then applies its
/// sRGB encode; alpha passes through untonemapped. The magenta
/// fallback is deliberately **not** tonemapped (its exact
/// `vec4(1.0, 0.0, 1.0, 1.0)` output is asserted by tests).
/// Validated by `compile_shader_checked` via
/// `create_pbr_pipeline_from`; on error the magenta
/// [`PBR_FALLBACK_WGSL`] pipeline is used instead.
pub const PBR_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    cam_pos: vec4<f32>,
    base_color_factor: vec4<f32>,
    params: vec4<f32>,
    env_params: vec4<f32>,
    light_mvp: mat4x4<f32>,
    shadow_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var env_tex: texture_2d<f32>;
@group(0) @binding(4) var env_samp: sampler;
@group(0) @binding(5) var shadow_tex: texture_depth_2d;
@group(0) @binding(6) var shadow_samp: sampler_comparison;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) light_pos: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = uniforms.mvp * vec4<f32>(input.position, 1.0);
    out.world_normal = (uniforms.normal_matrix * vec4<f32>(input.normal, 0.0)).xyz;
    out.world_pos = (uniforms.model * vec4<f32>(input.position, 1.0)).xyz;
    out.uv = input.uv;
    out.light_pos = uniforms.light_mvp * uniforms.model * vec4<f32>(input.position, 1.0);
    return out;
}

const PI: f32 = 3.141592653589793;

// GGX distribution: D = a^2 / (PI * (NdotH^2 * (a^2 - 1) + 1)^2)
// with a = roughness^2.
fn distribution_ggx(ndh: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Schlick-GGX geometry term for one direction:
// G1(x) = x / (x * (1 - k) + k) with k = roughness^2 / 2.
fn geometry_schlick_ggx(ndx: f32, roughness: f32) -> f32 {
    let k = roughness * roughness * 0.5;
    return ndx / (ndx * (1.0 - k) + k);
}

// Fresnel-Schlick: F = F0 + (1 - F0) * (1 - cosTheta)^5.
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m5 = m * m * m * m * m;
    return f0 + (vec3<f32>(1.0) - f0) * m5;
}

// Equirect UV for a world direction: u wraps the equator
// (atan2(z, x) / 2pi + 0.5, sampled with a Repeat-U sampler so
// the seam is invisible) and v = acos(y) / pi, so v = 0 is the
// zenith (first uploaded row) and v = 0.5 the horizon.
fn dir_to_env_uv(dir: vec3<f32>) -> vec2<f32> {
    let u = atan2(dir.z, dir.x) / 6.2831853 + 0.5;
    let v = acos(clamp(dir.y, -1.0, 1.0)) / 3.14159265;
    return vec2<f32>(u, v);
}

// One directional light: (diffuse + specular) * radiance * NdotL
// with diffuse = (1 - F) * (1 - metallic) * albedo / PI and
// specular = D * G * F / max(4 * NdotV * NdotL, eps).
fn direct_light(
    l_dir: vec3<f32>,
    radiance: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndl = max(dot(n, l_dir), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l_dir);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 0.0);
    let d = distribution_ggx(ndh, roughness);
    let g = geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let specular = (d * g * f) / max(4.0 * ndv * ndl, 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;
    return (diffuse + specular) * radiance * ndl;
}

// Key-light shadow factor: 3x3 PCF over the shadow map.
// light_pos is clip space in the key-light rig (ortho, w = 1,
// depth already remapped to [0, 1] by light_view_proj on the
// CPU); NDC y is up while texture v grows downward from the
// first row, hence the v flip. Points outside the shadow
// frustum (uv or depth outside [0, 1]) are lit (factor 1) —
// with a ClampToEdge sampler an unguarded lookup would clamp
// to the frustum edge and wrongly darken them. The reference
// depth is biased by 0.002 (on top of the depth pipeline's
// DepthBiasState) so a surface does not shadow itself.
fn key_shadow_factor(light_pos: vec4<f32>) -> f32 {
    let light_ndc = light_pos.xyz / light_pos.w;
    let shadow_uv = vec2<f32>(light_ndc.x * 0.5 + 0.5, 0.5 - light_ndc.y * 0.5);
    let shadow_depth = light_ndc.z;
    if (shadow_uv.x < 0.0 || shadow_uv.x > 1.0 || shadow_uv.y < 0.0 || shadow_uv.y > 1.0
        || shadow_depth < 0.0 || shadow_depth > 1.0) {
        return 1.0;
    }
    let texel = vec2<f32>(1.0 / 2048.0);
    let biased_depth = shadow_depth - 0.002;
    var sum = 0.0;
    for (var dx = -1; dx <= 1; dx++) {
        for (var dy = -1; dy <= 1; dy++) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            sum += textureSampleCompare(shadow_tex, shadow_samp, shadow_uv + offset, biased_depth);
        }
    }
    return sum / 9.0;
}

// ACES filmic tonemapping, fitted approximation (Stephen Hill's
// fit, as popularised by Krzysztof Narkowicz): input colour
// matrix, rational per-channel curve clamped to 0..=1, output
// colour matrix. Approximation only — NOT the full ACES stack
// (no scene-referred AP0/AP1 pipeline beyond these fitted
// matrices). Matrices are written in WGSL column order so that
// `mat * colour` applies the printed matrix rows; both matrices
// have unit row sums, so neutral grey stays neutral.
fn aces_filmic(color: vec3<f32>) -> vec3<f32> {
    let input_mat = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777),
    );
    let output_mat = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602),
    );
    let x = input_mat * color;
    let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    let clamped = clamp(y, vec3<f32>(0.0), vec3<f32>(1.0));
    return output_mat * clamped;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let n_len = length(input.world_normal);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), input.world_normal / n_len, n_len > 0.0);
    n = normalize(n);
    let metallic = clamp(uniforms.params.x, 0.0, 1.0);
    let roughness = clamp(max(uniforms.params.y, 0.045), 0.0, 1.0);
    var albedo = uniforms.base_color_factor.rgb;
    var alpha = uniforms.base_color_factor.a;
    if (uniforms.params.z > 0.5) {
        let sampled = textureSample(tex, samp, input.uv);
        albedo = sampled.rgb * uniforms.base_color_factor.rgb;
        alpha = sampled.a * uniforms.base_color_factor.a;
    }
    let to_cam = uniforms.cam_pos.xyz - input.world_pos;
    let v_len = length(to_cam);
    var v = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / v_len, v_len > 0.0);
    v = normalize(v);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    // Fixed v1 lights: the constants below are travel directions
    // (the way the light propagates); L = -normalize(travel).
    let key_l = -normalize(vec3<f32>(-0.45, -1.0, -0.35));
    let key_radiance = vec3<f32>(1.0, 1.0, 1.0) * 3.0;
    let fill_l = -normalize(vec3<f32>(0.6, -0.4, 0.5));
    let fill_radiance = vec3<f32>(0.4, 0.45, 0.55) * 0.8;
    // Key light only is shadowed (v1): its contribution is
    // scaled by mix(1, pcf, enabled * intensity) so disabling
    // shadows (or intensity 0) reproduces the unshadowed look
    // exactly; the fill light below stays unshadowed.
    let shadow_strength = clamp(uniforms.shadow_params.x * uniforms.shadow_params.y, 0.0, 1.0);
    var shadow_factor = 1.0;
    if (shadow_strength > 0.0) {
        let pcf = key_shadow_factor(input.light_pos);
        shadow_factor = mix(1.0, pcf, shadow_strength);
    }
    var lo = direct_light(key_l, key_radiance, n, v, albedo, metallic, roughness, f0) * shadow_factor;
    lo += direct_light(fill_l, fill_radiance, n, v, albedo, metallic, roughness, f0);
    // Hemisphere ambient, diffuse only (ambient specular skipped).
    let hemi = mix(vec3<f32>(0.08), vec3<f32>(0.25), clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    lo += (hemi * albedo / PI) * (1.0 - metallic);
    // Gradient-environment IBL v1 (see the PBR_WGSL rustdoc for
    // the equations and the documented approximations): specular
    // along the reflection vector, diffuse along the normal.
    let env_intensity = uniforms.env_params.x;
    let ndv = max(dot(n, v), 0.0);
    let radiance = reflect(-v, n);
    let env_spec = textureSample(env_tex, env_samp, dir_to_env_uv(radiance)).rgb;
    let fresnel_env = fresnel_schlick(ndv, f0);
    let spec_ibl = env_spec * fresnel_env * (1.0 - roughness * 0.7) * env_intensity;
    let env_diffuse_irr = textureSample(env_tex, env_samp, dir_to_env_uv(n)).rgb;
    let diffuse_ibl = env_diffuse_irr * albedo * (1.0 - metallic) * env_intensity * (1.0 / PI) * 0.5;
    lo += diffuse_ibl + spec_ibl;
    // Per-material exposure (params.w), then ACES filmic
    // tonemapping; the sRGB target encodes after this.
    let exposure = uniforms.params.w;
    let mapped = aces_filmic(lo * exposure);
    return vec4<f32>(mapped, alpha);
}
";

/// Magenta fallback for the PBR pipeline: same vertex inputs
/// (position+normal+uv), same `@group(0)` bindings (uniforms,
/// texture, sampler, environment texture, environment sampler,
/// shadow map, shadow comparison sampler)
/// and the same uniform layout as [`PBR_WGSL`], so it can be fed
/// the PBR vertex buffers and bind groups without a layout
/// mismatch. All sampled terms are multiplied by `0.0`
/// purely to keep the texture/sampler bindings alive in the
/// compiled shader (unused bindings would be optimized out and
/// the fallback pipeline's layout would then reject the full PBR
/// bind groups); the fragment output is opaque magenta
/// `vec4(1.0, 0.0, 1.0, 1.0)`, exact because the sampled terms are
/// multiplied by zero. Used only when the PBR candidate failed
/// validation (see `build_pbr_pipeline_with_fallback`).
pub const PBR_FALLBACK_WGSL: &str = r"
struct Uniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    cam_pos: vec4<f32>,
    base_color_factor: vec4<f32>,
    params: vec4<f32>,
    env_params: vec4<f32>,
    light_mvp: mat4x4<f32>,
    shadow_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var env_tex: texture_2d<f32>;
@group(0) @binding(4) var env_samp: sampler;
@group(0) @binding(5) var shadow_tex: texture_depth_2d;
@group(0) @binding(6) var shadow_samp: sampler_comparison;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) light_pos: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = uniforms.mvp * vec4<f32>(input.position, 1.0);
    out.world_normal = (uniforms.normal_matrix * vec4<f32>(input.normal, 0.0)).xyz;
    out.world_pos = (uniforms.model * vec4<f32>(input.position, 1.0)).xyz;
    out.uv = input.uv;
    out.light_pos = uniforms.light_mvp * uniforms.model * vec4<f32>(input.position, 1.0);
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(tex, samp, input.uv);
    let env_sampled = textureSample(env_tex, env_samp, input.uv);
    let shadow_sampled =
        textureSampleCompare(shadow_tex, shadow_samp, vec2<f32>(0.5), 0.0);
    let magenta = vec4<f32>(1.0, 0.0, 1.0, 1.0);
    return magenta * (1.0 + sampled.r * 0.0 + env_sampled.r * 0.0 + shadow_sampled * 0.0);
}
";

/// Per-draw uniform block for the shadow depth pass: the
/// world → key-light clip matrix ([`light_view_proj`]) and the
/// draw's model matrix (128 bytes, column-major as
/// `Mat4::to_cols_array` produces).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowUniforms {
    view_proj: [f32; 16],
    model: [f32; 16],
}

const _: () = assert!(core::mem::size_of::<ShadowUniforms>() == 128);

/// `min_binding_size` for the shadow uniform entry (128 bytes).
const SHADOW_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(128) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Embedded `WGSL` for the depth-only shadow pass: transforms
/// the PBR vertex position (the same 32-byte
/// `PBR_VERTEX_LAYOUT` buffers as the colour pass, so the
/// unused `normal`/`uv` inputs are declared but ignored) into
/// key-light clip space. There is no fragment stage
/// (`fragment: None` in the pipeline): the rasterizer writes
/// only depth into the shadow map attachment. Validated by
/// `compile_shader_checked` via `create_shadow_pipeline_from`
/// (there is no magenta fallback for a depth-only pass; its
/// diagnostics are merged into the renderer's diagnostics).
pub const SHADOW_WGSL: &str = r"
struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> @builtin(position) vec4<f32> {
    return uniforms.view_proj * uniforms.model * vec4<f32>(input.position, 1.0);
}
";

/// The renderer-owned key-light shadow map: one
/// 2048x2048 `Depth32Float` texture (single mip), its default
/// view, and its comparison sampler
/// (`CompareFunction::LessEqual`, Linear mag/min,
/// `ClampToEdge` on every axis; the fragment shader guards
/// out-of-frustum lookups itself because clamping alone
/// would darken edge texels — see `key_shadow_factor` in
/// [`PBR_WGSL`]).
#[derive(Debug)]
struct ShadowMap {
    // Held for its GPU lifetime alongside the view (mirrors
    // `EnvMap::texture`); never read directly.
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// Creates the `ShadowMap` on `device`: a
/// [`SHADOW_MAP_SIZE`]² `Depth32Float` texture usable as both
/// the depth attachment of the shadow pass and a depth
/// texture binding of the colour pass.
fn create_shadow_map(device: &wgpu::Device) -> ShadowMap {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi pbr shadow map"),
        size: wgpu::Extent3d {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("dabi pbr shadow sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    ShadowMap {
        texture,
        view,
        sampler,
    }
}

/// Encodes an `f32` as IEEE-754 binary16 bits (round-to-nearest-even
/// for the mantissa; values beyond the finite binary16 range become
/// infinity, subnormal-magnitude values round into binary16
/// subnormals).
///
/// Hand-written because `dabi_render` has no `half` dependency and
/// the gradient sky it feeds only needs small finite values
/// (`0.14..=2.42`, all normal binary16 numbers); the conversion is
/// nevertheless complete for finite inputs (overflow to infinity
/// follows round-to-nearest: a finite input whose rounded mantissa
/// carries into the exponent `0x1f` yields the infinity pattern)
/// and unit-tested against exact bit patterns (`0.0 = 0x0000`,
/// `1.0 = 0x3C00`, `2.5 = 0x4100`, `-1.0 = 0xBC00`, infinities,
/// the smallest binary16 subnormal and the largest finite value).
/// NaN inputs map to a quiet NaN pattern (sign preserved, all
/// mantissa bits set); no NaN can reach this helper from the
/// constant gradient, whose inputs are finite by construction.
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    // The masked 8-bit field always fits in i32.
    let exp_field = i32::try_from((bits >> 23) & 0xff).expect("8-bit exponent field fits i32");
    let frac = bits & 0x007f_ffff;
    if exp_field == 0xff {
        // Infinity or NaN.
        return if frac != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let exp = exp_field - 127;
    if exp_field == 0 {
        // Zero (frac == 0), or an f32 subnormal (< 2^-126), which is
        // far below the smallest binary16 subnormal (2^-24) and so
        // rounds to a signed zero.
        return sign;
    }
    if exp >= 16 {
        // Overflow: magnitude >= 2^16 exceeds the finite binary16
        // range and rounds to infinity.
        return sign | 0x7c00;
    }
    if exp >= -14 {
        // Normal binary16 result. Rounding the dropped 13 mantissa
        // bits round-to-nearest-even may carry into (or past) the
        // exponent field; adding to the assembled bits does exactly
        // that, including turning the largest finite value's round-up
        // into the infinity pattern.
        // exp is in -14..=15 here, so exp + 15 fits in u16.
        let exp_bits = u16::try_from(exp + 15).expect("biased binary16 exponent fits u16");
        let mut result = sign | (exp_bits << 10) | ((frac >> 13) as u16);
        let dropped = frac & 0x1fff;
        let halfway = 0x1000;
        if dropped > halfway || (dropped == halfway && result & 1 != 0) {
            result += 1;
        }
        return result;
    }
    // Subnormal binary16 result (exp in -24..=-15; exp < -24 was
    // caught by the shift bound below and rounds to a signed zero,
    // with the exact-halfway case rounding to even zero).
    // exp <= -15 in this branch, so -exp - 1 is positive.
    let shift = u32::try_from(-exp - 1).expect("subnormal shift is positive");
    if shift >= 25 {
        return sign;
    }
    let mantissa = frac | 0x0080_0000;
    let mut result = mantissa >> shift;
    let dropped_mask = (1_u32 << shift) - 1;
    let dropped = mantissa & dropped_mask;
    let halfway = 1_u32 << (shift - 1);
    if dropped > halfway || (dropped == halfway && result & 1 != 0) {
        result += 1;
    }
    // A round-up here can reach 0x0400, the smallest-normal bit
    // pattern, which is exactly the correct encoding; the rounded
    // mantissa is at most 0x0400, so it fits in u16.
    sign | u16::try_from(result).expect("rounded subnormal mantissa fits u16")
}

/// Width of the procedural gradient environment texture.
const ENV_WIDTH: u32 = 64;
/// Height of the procedural gradient environment texture.
const ENV_HEIGHT: u32 = 32;

/// Linear HDR gradient stops of the procedural studio sky v1
/// (no external HDR asset): zenith, horizon, and ground colours,
/// already scaled (`rgb * factor` as documented in
/// `build_env_gradient_bytes`).
const ENV_ZENITH: [f32; 3] = [0.45 * 2.2, 0.60 * 2.2, 1.10 * 2.2];
const ENV_HORIZON: [f32; 3] = [0.85 * 1.1, 0.88 * 1.1, 0.95 * 1.1];
const ENV_GROUND: [f32; 3] = [0.32 * 0.7, 0.26 * 0.7, 0.20 * 0.7];

/// `smoothstep(edge0, edge1, x)`: `t = clamp((x-e0)/(e1-e0), 0, 1)`,
/// then `t*t*(3-2t)`. Callers pass `edge0 < edge1` constants.
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Colour of the gradient sky at elevation factor `e`
/// (`1.0` = zenith, `0.5` = horizon, `0.0` = ground): smoothstep
/// blends `ENV_GROUND -> ENV_HORIZON` below the horizon and
/// `ENV_HORIZON -> ENV_ZENITH` above it. Inputs are the finite
/// row-centre elevations from [`build_env_gradient_bytes`], so the
/// result is always finite.
fn env_gradient_color(e: f32) -> [f32; 3] {
    if e >= 0.5 {
        let u = smoothstep(0.5, 1.0, e);
        [
            ENV_HORIZON[0] + (ENV_ZENITH[0] - ENV_HORIZON[0]) * u,
            ENV_HORIZON[1] + (ENV_ZENITH[1] - ENV_HORIZON[1]) * u,
            ENV_HORIZON[2] + (ENV_ZENITH[2] - ENV_HORIZON[2]) * u,
        ]
    } else {
        let u = smoothstep(0.0, 0.5, e);
        [
            ENV_GROUND[0] + (ENV_HORIZON[0] - ENV_GROUND[0]) * u,
            ENV_GROUND[1] + (ENV_HORIZON[1] - ENV_GROUND[1]) * u,
            ENV_GROUND[2] + (ENV_HORIZON[2] - ENV_GROUND[2]) * u,
        ]
    }
}

/// Builds the CPU bytes of the 64x32 `Rgba16Float` equirect
/// gradient sky uploaded by [`PbrRenderer`] at construction:
/// little-endian binary16 channels (`f32_to_f16_bits`, written via
/// `to_le_bytes`), row 0 = zenith (texture `v = 0`, matching the
/// shader's `v = acos(y)/π`), row 31 = ground. Every column of a
/// row shares the row colour (the sky depends only on elevation),
/// so the equirect U seam is invisible even before the sampler's
/// Repeat-U wrap. Row `r` samples the elevation of its texel
/// centre, `e = 1 - (r + 0.5)/32` (`1` zenith .. `0` ground), and
/// the stops in [`env_gradient_color`] are the HDR values
/// zenith `rgb(0.45, 0.60, 1.10) * 2.2`, horizon
/// `rgb(0.85, 0.88, 0.95) * 1.1`, ground `rgb(0.32, 0.26, 0.20) *
/// 0.7`. Alpha is `1.0` everywhere (the shader reads `.rgb` only).
fn build_env_gradient_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity((ENV_WIDTH * ENV_HEIGHT * 8) as usize);
    // Row-centre elevations `1 - (row + 0.5)/32`, stepped exactly
    // (every value is a binary fraction with denominator 64).
    let mut e = 1.0 - 0.5 / 32.0;
    for _row in 0..ENV_HEIGHT {
        let color = env_gradient_color(e);
        e -= 1.0 / 32.0;
        let texel = [
            f32_to_f16_bits(color[0]),
            f32_to_f16_bits(color[1]),
            f32_to_f16_bits(color[2]),
            f32_to_f16_bits(1.0),
        ];
        for _ in 0..ENV_WIDTH {
            for channel in texel {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
        }
    }
    bytes
}

/// The renderer-owned procedural environment map: one 64x32
/// `Rgba16Float` texture (single mip), its default view, and its
/// dedicated filtering sampler (Linear mag/min, `Repeat` on U so
/// the equirect seam wraps, `ClampToEdge` on V/W).
///
/// `Rgba16Float` is chosen over `Rgba32Float` because binary16
/// filtering is core in WebGPU/wgpu: verified in the wgpu-types
/// 31.0.1 registry source (`src/texture/format.rs`),
/// `TextureFormat::sample_type` returns
/// `TextureSampleType::Float { filterable: true }` for
/// `Rgba16Float` unconditionally, whereas `Rgba32Float` is only
/// filterable when the `FLOAT32_FILTERABLE` device feature is
/// enabled (many adapters lack it). The `filterable: true`
/// bind-group entry therefore needs no device feature.
#[derive(Debug)]
struct EnvMap {
    // Held for its GPU lifetime alongside the view (mirrors
    // `SpriteTexture::texture`); never read directly.
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// Creates the `EnvMap` on `device`/`queue`: encodes the
/// gradient bytes with [`f32_to_f16_bits`] and uploads them as a
/// single-mip `Rgba16Float` texture (`64*8 = 512` bytes per row,
/// no copy-alignment padding needed for `write_texture`).
fn create_env_map(device: &wgpu::Device, queue: &wgpu::Queue) -> EnvMap {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi pbr env gradient"),
        size: wgpu::Extent3d {
            width: ENV_WIDTH,
            height: ENV_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("dabi pbr env sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        // Single mip level in v1: the mipmap filter is inert.
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let bytes = build_env_gradient_bytes();
    let row_bytes = ENV_WIDTH * 8;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row_bytes),
            rows_per_image: Some(ENV_HEIGHT),
        },
        wgpu::Extent3d {
            width: ENV_WIDTH,
            height: ENV_HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    EnvMap {
        texture,
        view,
        sampler,
    }
}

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

/// Validates `mesh` (via `validate_mesh`) and interleaves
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
/// `validate_skinned_mesh` and [`build_skinned_vertices`]): the
/// mesh must pass `validate_mesh`, carry skinning data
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

/// Validates the UV data of `mesh` for a PBR draw: empty `uvs`
/// (no UVs) is fine, otherwise `uvs` must parallel `positions`
/// (the `MeshData` importer invariant) with only finite components.
fn validate_pbr_uvs(mesh: &MeshData) -> Result<(), RenderError> {
    if !mesh.uvs.is_empty() && mesh.uvs.len() != mesh.positions.len() {
        return Err(RenderError::InvalidMesh(
            "uvs length must equal positions length or be empty",
        ));
    }
    if mesh.uvs.iter().any(|uv| uv.iter().any(|c| !c.is_finite())) {
        return Err(RenderError::InvalidMesh("uvs must be finite"));
    }
    Ok(())
}

/// Validates a [`PbrMaterial`] and returns its `(metallic,
/// roughness, exposure)` for upload: metallic/roughness clamped
/// to `0..=1`, exposure passed through verbatim. Decision
/// (documented in [`PbrMaterial`]): finite out-of-range
/// metallic/roughness values are clamped — future material
/// fields may arrive unvalidated, and clamping is the glTF-style
/// tolerant behaviour — while non-finite metallic/roughness, a
/// non-finite `base_color_factor` component, or an exposure that
/// is non-finite or negative (`0.0` is allowed: it renders black,
/// since `ACES(0) = 0`), are rejected with
/// [`RenderError::InvalidMesh`].
fn validate_pbr_material(material: &PbrMaterial<'_>) -> Result<(f32, f32, f32), RenderError> {
    if !material.metallic.is_finite() || !material.roughness.is_finite() {
        return Err(RenderError::InvalidMesh(
            "metallic and roughness must be finite",
        ));
    }
    if !material.exposure.is_finite() || material.exposure < 0.0 {
        return Err(RenderError::InvalidMesh(
            "exposure must be finite and non-negative",
        ));
    }
    if material.base_color_factor.iter().any(|c| !c.is_finite()) {
        return Err(RenderError::InvalidMesh("base_color_factor must be finite"));
    }
    Ok((
        material.metallic.clamp(0.0, 1.0),
        material.roughness.clamp(0.0, 1.0),
        material.exposure,
    ))
}

/// Validates one [`PbrMeshDraw`] before anything is recorded:
/// `validate_mesh`, [`validate_pbr_uvs`], the material
/// ([`validate_pbr_material`]), and finiteness of the three
/// matrices and the camera position (mirroring the skinned path's
/// finite-joint-matrix rejection).
fn validate_pbr_draw(draw: &PbrMeshDraw<'_>) -> Result<(), RenderError> {
    validate_mesh(draw.mesh)?;
    validate_pbr_uvs(draw.mesh)?;
    validate_pbr_material(draw.material)?;
    let matrices_finite = [draw.mvp, draw.model, draw.normal_matrix]
        .iter()
        .all(|m| m.to_cols_array().iter().all(|c| c.is_finite()));
    if !matrices_finite || draw.camera_position.iter().any(|c| !c.is_finite()) {
        return Err(RenderError::InvalidMesh(
            "pbr draw matrices and camera position must be finite",
        ));
    }
    Ok(())
}

/// Validates `mesh` (via `validate_mesh` + [`validate_pbr_uvs`])
/// and interleaves position+normal+uv for the PBR pipeline upload.
/// Normal fallback matches [`build_vertices`] (empty `normals` →
/// `+Z` per vertex). A mesh without UVs feeds `[0.0, 0.0]` UVs:
/// the `@location(2)` attribute always exists (so one pipeline
/// layout serves every mesh), but the draw then never samples
/// them — texture use requires `mesh.has_uvs()` (see
/// [`PbrMaterial::texture`]).
fn build_pbr_vertices(mesh: &MeshData) -> Result<Vec<PbrVertex>, RenderError> {
    validate_mesh(mesh)?;
    validate_pbr_uvs(mesh)?;
    let normal_at =
        |i: usize| -> [f32; 3] { mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]) };
    let uv_at = |i: usize| -> [f32; 2] { mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]) };
    let vertices = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, position)| PbrVertex {
            position: *position,
            normal: normal_at(i),
            uv: uv_at(i),
        })
        .collect();
    Ok(vertices)
}

/// Builds the `PbrUniforms` block for a validated `draw` from its
/// clamped `(metallic, roughness)`, validated `exposure`
/// (`params.w`), and the renderer's current `env_intensity`
/// (`env_params.x`; validated by
/// [`PbrRenderer::set_env_intensity`], so finite and `>= 0.0`),
/// plus the renderer's cached `light_mvp` ([`light_view_proj`])
/// and `shadow_params` (`x` = enabled `0.0`/`1.0`, `y` =
/// intensity `0..=1`; both validated by the renderer setters).
/// The use-texture flag is `1.0` only when the material carries a
/// texture *and* the mesh has UVs (see [`PbrMaterial::texture`]).
#[allow(clippy::too_many_arguments)]
fn build_pbr_uniforms(
    draw: &PbrMeshDraw<'_>,
    metallic: f32,
    roughness: f32,
    exposure: f32,
    env_intensity: f32,
    light_mvp: Mat4,
    shadows_enabled: bool,
    shadow_intensity: f32,
) -> PbrUniforms {
    let use_texture = if draw.material.texture.is_some() && draw.mesh.has_uvs() {
        1.0
    } else {
        0.0
    };
    PbrUniforms {
        mvp: draw.mvp.to_cols_array(),
        model: draw.model.to_cols_array(),
        normal_matrix: draw.normal_matrix.to_cols_array(),
        cam_pos: [
            draw.camera_position[0],
            draw.camera_position[1],
            draw.camera_position[2],
            0.0,
        ],
        base_color_factor: draw.material.base_color_factor,
        params: [metallic, roughness, use_texture, exposure],
        env_params: [env_intensity, 0.0, 0.0, 0.0],
        light_mvp: light_mvp.to_cols_array(),
        shadow_params: [
            if shadows_enabled { 1.0 } else { 0.0 },
            shadow_intensity,
            0.0,
            0.0,
        ],
    }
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
/// builds one of these for `TARGET_FORMAT` at construction, while
/// [`draw_mesh`] builds one per call for the caller's target `format`
/// (offscreen `Rgba8UnormSrgb` or a surface format). Both use the one
/// embedded [`SHADER_WGSL`] (or [`FALLBACK_WGSL`] on validation
/// failure) and the one `Uniforms` layout.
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

use std::collections::{BTreeSet, HashMap};

/// Stable identifier of a node in a [`ShaderGraph`].
///
/// Ids are assigned by [`ShaderGraph::add_node`] (largest existing id
/// plus one, starting at `0`); the generated `WGSL` variable for a
/// node is named `n<id>` (for example `n0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// The `WGSL` type of a shader-graph value or port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderType {
    /// Scalar `f32`.
    F32,
    /// `vec2<f32>`.
    F32x2,
    /// `vec3<f32>`.
    F32x3,
    /// `vec4<f32>`.
    F32x4,
    /// `bool`. Constants of this type exist in v1, but no v1
    /// operator consumes a `bool` input (a future conditional node
    /// will); wiring one into a numeric port is a type mismatch.
    Bool,
}

impl ShaderType {
    /// The `WGSL` spelling of this type (`f32`, `vec2<f32>`,
    /// `vec3<f32>`, `vec4<f32>`, or `bool`).
    #[must_use]
    pub const fn wgsl_name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F32x2 => "vec2<f32>",
            Self::F32x3 => "vec3<f32>",
            Self::F32x4 => "vec4<f32>",
            Self::Bool => "bool",
        }
    }
}

/// Formats one `f32` as a `WGSL` float literal: the Rust `Display`
/// spelling of the value, with `.0` appended when `Display` yields a
/// bare integer (`1` becomes `1.0`, so the literal keeps its float
/// type in `WGSL`). Callers validate finiteness first (see
/// [`ShaderGraph::validate`]), so `inf`/`NaN` spellings never reach
/// generated code.
fn shader_graph_format_f32(value: f32) -> String {
    let text = format!("{value}");
    if text.contains('.') || text.contains('e') || text.contains("inf") || text.contains("NaN") {
        text
    } else {
        format!("{text}.0")
    }
}

/// A constant shader-graph value: a typed `WGSL` literal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShaderValue {
    /// Scalar `f32`, e.g. `0.5`.
    F32(f32),
    /// `vec2<f32>`, e.g. `vec2<f32>(0.25, 0.75)`.
    F32x2([f32; 2]),
    /// `vec3<f32>`, e.g. `vec3<f32>(0.25, 0.5, 0.75)`.
    F32x3([f32; 3]),
    /// `vec4<f32>`, e.g. `vec4<f32>(1.0, 0.5, 0.25, 1.0)`.
    F32x4([f32; 4]),
    /// `bool` (`true` / `false`).
    Bool(bool),
}

impl ShaderValue {
    /// The [`ShaderType`] of this value.
    #[must_use]
    pub const fn ty(&self) -> ShaderType {
        match self {
            Self::F32(_) => ShaderType::F32,
            Self::F32x2(_) => ShaderType::F32x2,
            Self::F32x3(_) => ShaderType::F32x3,
            Self::F32x4(_) => ShaderType::F32x4,
            Self::Bool(_) => ShaderType::Bool,
        }
    }

    /// The `WGSL` literal spelling of this value (floats formatted
    /// by the `shader_graph_format_f32` helper).
    #[must_use]
    pub fn wgsl_literal(&self) -> String {
        match self {
            Self::F32(value) => shader_graph_format_f32(*value),
            Self::F32x2(values) => format!(
                "vec2<f32>({}, {})",
                shader_graph_format_f32(values[0]),
                shader_graph_format_f32(values[1])
            ),
            Self::F32x3(values) => format!(
                "vec3<f32>({}, {}, {})",
                shader_graph_format_f32(values[0]),
                shader_graph_format_f32(values[1]),
                shader_graph_format_f32(values[2])
            ),
            Self::F32x4(values) => format!(
                "vec4<f32>({}, {}, {}, {})",
                shader_graph_format_f32(values[0]),
                shader_graph_format_f32(values[1]),
                shader_graph_format_f32(values[2]),
                shader_graph_format_f32(values[3])
            ),
            Self::Bool(value) => value.to_string(),
        }
    }

    /// `true` when every float component is finite (`bool` is
    /// always finite).
    fn is_finite(&self) -> bool {
        match self {
            Self::F32(value) => value.is_finite(),
            Self::F32x2(values) => values.iter().all(|value| value.is_finite()),
            Self::F32x3(values) => values.iter().all(|value| value.is_finite()),
            Self::F32x4(values) => values.iter().all(|value| value.is_finite()),
            Self::Bool(_) => true,
        }
    }
}

/// Surface input port: albedo (`vec3<f32>`, required).
pub const SURFACE_PORT_ALBEDO: u8 = 0;
/// Surface input port: roughness (`f32`, optional, defaults to
/// [`SurfaceOutputs::V1`] `roughness_default`).
pub const SURFACE_PORT_ROUGHNESS: u8 = 1;
/// Surface input port: metallic (`f32`, optional, defaults to
/// [`SurfaceOutputs::V1`] `metallic_default`).
pub const SURFACE_PORT_METALLIC: u8 = 2;
/// Surface input port: emissive (`vec3<f32>`, optional, defaults to
/// `vec3<f32>(0.0, 0.0, 0.0)`).
pub const SURFACE_PORT_EMISSIVE: u8 = 3;
/// Surface input port: normal (`vec3<f32>`, optional, defaults to
/// the fragment `input.normal`).
pub const SURFACE_PORT_NORMAL: u8 = 4;

/// The typed surface ports of shader-graph v1: the material outputs
/// the single [`ShaderNodeKind::Surface`] root accepts, named for
/// what a future PBR integration will consume them as. In legacy
/// v1 output the generated fragment returns `albedo + emissive`
/// only; roughness/metallic/normal are emitted as (unused)
/// `_`-prefixed variables so graphs can author them today. The
/// PBR output mode ([`generate_fragment_pbr`]) instead consumes
/// all five ports in its lighting model, without a graph-format
/// change. The
/// albedo/emissive ports additionally accept `vec4<f32>` sources
/// (generated code takes `.rgb`), so a
/// [`ShaderNodeKind::TextureSample`] output can feed them
/// directly; these fields name the normalized `vec3<f32>` type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceOutputs {
    /// Albedo port type (required input).
    pub albedo: ShaderType,
    /// Roughness port type (optional input).
    pub roughness: ShaderType,
    /// Metallic port type (optional input).
    pub metallic: ShaderType,
    /// Emissive port type (optional input).
    pub emissive: ShaderType,
    /// Normal port type (optional input).
    pub normal: ShaderType,
    /// Roughness emitted when the roughness port is unwired.
    pub roughness_default: f32,
    /// Metallic emitted when the metallic port is unwired.
    pub metallic_default: f32,
}

impl SurfaceOutputs {
    /// The v1 surface-port table: `vec3` albedo/emissive/normal,
    /// `f32` roughness (default `0.5`) and metallic (default `0.0`).
    pub const V1: Self = Self {
        albedo: ShaderType::F32x3,
        roughness: ShaderType::F32,
        metallic: ShaderType::F32,
        emissive: ShaderType::F32x3,
        normal: ShaderType::F32x3,
        roughness_default: 0.5,
        metallic_default: 0.0,
    };
}

/// The kind of a [`ShaderNode`]: a closed node set (v1). Every kind
/// except [`ShaderNodeKind::Surface`] has exactly one output on
/// port `0`; input ports are numbered from `0`:
///
/// | Kind | Inputs (port: type) | Output |
/// |---|---|---|
/// | `Constant { value }` | — | the value's type |
/// | `TextureSample { texture_index }` | `0`: `vec2` uv | `vec4` |
/// | `Fresnel` | `0`: `vec3` normal, `1`: `vec3` view dir, `2`: `f32` power | `f32` |
/// | `Add` / `Multiply` | `0`, `1`: same numeric type | that type |
/// | `Mix` | `0`, `1`: same numeric type, `2`: `f32` factor | input `0` type |
/// | `Clamp` | `0`, `1`, `2`: same numeric type (value, min, max) | that type |
/// | `Dot` | `0`, `1`: same `vec2`/`vec3`/`vec4` type | `f32` |
/// | `Normalize` | `0`: `vec2`/`vec3`/`vec4` | that type |
/// | `Time` | — (uniform) | `f32` seconds |
/// | `Normal` / `ViewDir` / `Uv` | — (fragment input fields) | `vec3` / `vec3` / `vec2` |
/// | `Surface` | see [`SurfaceOutputs`] | none (root) |
///
/// "Numeric" above means `f32`/`vec2`/`vec3`/`vec4`, never `bool`
/// (see [`ShaderGraph::validate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShaderNodeKind {
    /// A constant literal ([`ShaderValue`]); no inputs.
    Constant {
        /// The constant value and its type.
        value: ShaderValue,
    },
    /// Samples one pipeline-provided texture/sampler pair at the
    /// wired UV. The graph references the pair by
    /// `texture_index` (it owns no textures): generated bindings
    /// are `@group(0) @binding(2 * texture_index)` (texture) and
    /// `@binding(2 * texture_index + 1)` (sampler) — see
    /// [`generate_fragment`] for the full allocation scheme.
    TextureSample {
        /// Index into the graph's declared texture count
        /// ([`ShaderGraph::texture_count`]).
        texture_index: u32,
    },
    /// Schlick-style fresnel factor `pow(clamp(1 - dot(N, V)), power)`
    /// (both directions normalized in the generated code); input
    /// `2` is the exponent (typically a `Constant` `f32`).
    Fresnel,
    /// Component-wise `a + b` (inputs `0` and `1`, same numeric type).
    Add,
    /// Component-wise `a * b` (inputs `0` and `1`, same numeric type).
    Multiply,
    /// Linear interpolation `mix(a, b, t)` (input `2` is an `f32`).
    Mix,
    /// `clamp(value, min, max)` (inputs `0`, `1`, `2`, same numeric type).
    Clamp,
    /// Dot product of two same-typed vectors (output `f32`).
    Dot,
    /// Normalized copy of a vector input.
    Normalize,
    /// Seconds from the generated `GraphUniforms` uniform block
    /// (declared only when a `Time` node exists). No input.
    Time,
    /// Fragment normal: the generated `GraphIn.normal` field
    /// (`@location(0)`). No input.
    Normal,
    /// View direction: the generated `GraphIn.view_dir` field
    /// (`@location(1)`). No input.
    ViewDir,
    /// Texture coordinates: the generated `GraphIn.uv` field
    /// (`@location(2)`). No input.
    Uv,
    /// Root node (exactly one per graph): collects the surface
    /// ports (see [`SurfaceOutputs`]). Albedo (port
    /// [`SURFACE_PORT_ALBEDO`]) is required; roughness, metallic,
    /// emissive, and normal are optional with the generated
    /// defaults documented on [`SurfaceOutputs`]. A `Surface` node
    /// has no output port.
    Surface,
}

/// One node of a [`ShaderGraph`]: a stable [`NodeId`] plus its kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShaderNode {
    /// Stable node id (assigned by [`ShaderGraph::add_node`]).
    pub id: NodeId,
    /// What this node computes.
    pub kind: ShaderNodeKind,
}

/// One typed edge of a [`ShaderGraph`]: output port
/// `from.1` of node `from.0` feeds input port `to.1` of node
/// `to.0`. In v1 every output is on port `0` (single-output nodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderEdge {
    /// `(source node, output port)`; the port is always `0` in v1.
    pub from: (NodeId, u8),
    /// `(target node, input port)`.
    pub to: (NodeId, u8),
}

impl ShaderEdge {
    /// Builds an edge from `(node, port)` to `(node, port)`.
    #[must_use]
    pub const fn new(from: (NodeId, u8), to: (NodeId, u8)) -> Self {
        Self { from, to }
    }
}

/// A typed shader node graph (v1 data model): nodes plus typed
/// edges, compiled to a fragment shader by [`generate_fragment`].
///
/// Build through [`Self::add_node`] / [`Self::add_edge`] (the
/// builder assigns ids) or with struct literals, then call
/// [`Self::validate`] / [`generate_fragment`] before use. `nodes`
/// and `edges` are public for editors/serializers; validation does
/// not trust them (hand-built graphs with duplicate ids, unknown
/// ports, or cycles are rejected like builder-made ones).
///
/// `texture_count` is the declared number of pipeline-provided
/// texture/sampler pairs: a [`ShaderNodeKind::TextureSample`] is
/// valid only with `texture_index < texture_count`, and the
/// generated binding allocation reserves `2 * texture_count`
/// slots before the optional time uniform (see
/// [`generate_fragment`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ShaderGraph {
    /// All nodes, in authoring order (codegen reorders them
    /// topologically; emission order is by dependency, named by id).
    pub nodes: Vec<ShaderNode>,
    /// All typed edges (fan-out is allowed; at most one edge per
    /// input port).
    pub edges: Vec<ShaderEdge>,
    /// Declared pipeline-provided texture/sampler pair count.
    pub texture_count: u32,
}

impl ShaderGraph {
    /// An empty graph declaring `texture_count` texture/sampler
    /// pairs (e.g. `ShaderGraph::with_texture_count(1)` for one
    /// sampled texture).
    #[must_use]
    pub fn with_texture_count(texture_count: u32) -> Self {
        Self {
            texture_count,
            ..Self::default()
        }
    }

    /// Appends a node of `kind`, assigning the next id (largest
    /// existing id plus one, `0` for the first node) and returning
    /// it, so builder-made ids can never duplicate.
    ///
    /// # Panics
    ///
    /// Panics only if an existing node already carries
    /// [`NodeId`]`(u32::MAX)` — unreachable for any graph that fits
    /// in memory, and the guard against silently reusing an id.
    pub fn add_node(&mut self, kind: ShaderNodeKind) -> NodeId {
        let next = self
            .nodes
            .iter()
            .map(|node| node.id.0)
            .max()
            .map_or(0, |max| {
                max.checked_add(1)
                    .expect("shader graph node id overflows u32")
            });
        let id = NodeId(next);
        self.nodes.push(ShaderNode { id, kind });
        id
    }

    /// Appends one typed edge (validated by [`Self::validate`];
    /// this builder does not check it, so an authoring tool can
    /// build incrementally and validate once at the end).
    pub fn add_edge(&mut self, edge: ShaderEdge) {
        self.edges.push(edge);
    }

    /// Checks the graph is well-formed and compilable:
    ///
    /// * node ids are unique;
    /// * exactly one [`ShaderNodeKind::Surface`] root exists;
    /// * every [`ShaderValue`] component is finite, and every
    ///   `TextureSample.texture_index` is `< texture_count` (with
    ///   its generated bindings fitting in `u32`);
    /// * every edge names existing nodes and existing ports (an
    ///   output port only on non-`Surface` nodes, always port `0`
    ///   in v1; input ports within the target kind's port count);
    /// * at most one edge feeds any input port;
    /// * the graph is acyclic (a topological order exists);
    /// * every required input is wired (all inputs except the
    ///   optional `Surface` ports — see [`SurfaceOutputs`]);
    /// * port types match exactly (output type = input type, with
    ///   the homogeneous rules of [`ShaderNodeKind`]: `Add`/`Multiply`/
    ///   `Mix`/`Clamp` operands share one numeric type, `Dot`
    ///   operands share one vector type, `Normalize` takes a
    ///   vector, and `bool` is rejected by every operator).
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidShaderGraph`] describing the
    /// first violated rule (checked in the order above, edges in
    /// authoring order, so the error is deterministic).
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), RenderError> {
        let index_by_id = shader_graph_index_by_id(self)?;
        let surface_count = self
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, ShaderNodeKind::Surface))
            .count();
        if surface_count != 1 {
            return Err(shader_graph_invalid(format!(
                "shader graph must contain exactly one Surface node, found {surface_count}"
            )));
        }
        for node in &self.nodes {
            match &node.kind {
                ShaderNodeKind::Constant { value } => {
                    if !value.is_finite() {
                        return Err(shader_graph_invalid(format!(
                            "node {}: constant value must be finite",
                            node.id.0
                        )));
                    }
                }
                ShaderNodeKind::TextureSample { texture_index } => {
                    if *texture_index >= self.texture_count {
                        return Err(shader_graph_invalid(format!(
                            "node {}: texture_index {texture_index} is outside the declared texture_count {}",
                            node.id.0, self.texture_count
                        )));
                    }
                    if texture_index
                        .checked_mul(2)
                        .and_then(|binding| binding.checked_add(1))
                        .is_none()
                    {
                        return Err(shader_graph_invalid(format!(
                            "node {}: texture_index {texture_index} bindings overflow u32",
                            node.id.0
                        )));
                    }
                }
                ShaderNodeKind::Time if self.texture_count.checked_mul(2).is_none() => {
                    return Err(shader_graph_invalid(format!(
                        "node {}: time uniform binding overflows u32 for texture_count {}",
                        node.id.0, self.texture_count
                    )));
                }
                _ => {}
            }
        }
        let input_sources = shader_graph_input_sources(self, &index_by_id)?;
        // Cycle check before required-input/type checks so a cyclic
        // graph reports the cycle itself, not a missing-input
        // consequence of the cycle.
        let topo_order = shader_graph_topo_order(self, &index_by_id)?;
        for node in &self.nodes {
            let input_count = shader_graph_input_count(&node.kind);
            for port in 0..input_count {
                if shader_graph_input_required(&node.kind, port)
                    && !input_sources.contains_key(&(node.id, port))
                {
                    return Err(shader_graph_invalid(format!(
                        "node {}: required input port {port} is not wired",
                        node.id.0
                    )));
                }
            }
        }
        let resolved =
            shader_graph_resolved_outputs(self, &index_by_id, &topo_order, &input_sources);
        let input_type = |node_id: NodeId, port: u8| -> Option<ShaderType> {
            input_sources
                .get(&(node_id, port))
                .and_then(|source| resolved.get(source).copied())
        };
        let type_error = |node_id: NodeId, what: &str| {
            shader_graph_invalid(format!("node {}: {what}", node_id.0))
        };
        for node in &self.nodes {
            match &node.kind {
                ShaderNodeKind::Constant { .. }
                | ShaderNodeKind::Time
                | ShaderNodeKind::Normal
                | ShaderNodeKind::ViewDir
                | ShaderNodeKind::Uv => {}
                ShaderNodeKind::TextureSample { .. } => {
                    if input_type(node.id, 0) != Some(ShaderType::F32x2) {
                        return Err(type_error(
                            node.id,
                            "TextureSample uv input must be vec2<f32>",
                        ));
                    }
                }
                ShaderNodeKind::Fresnel => {
                    if input_type(node.id, 0) != Some(ShaderType::F32x3) {
                        return Err(type_error(
                            node.id,
                            "Fresnel normal input must be vec3<f32>",
                        ));
                    }
                    if input_type(node.id, 1) != Some(ShaderType::F32x3) {
                        return Err(type_error(node.id, "Fresnel view input must be vec3<f32>"));
                    }
                    if input_type(node.id, 2) != Some(ShaderType::F32) {
                        return Err(type_error(node.id, "Fresnel power input must be f32"));
                    }
                }
                ShaderNodeKind::Add | ShaderNodeKind::Multiply => {
                    let Some(first) = input_type(node.id, 0) else {
                        continue;
                    };
                    if !shader_graph_is_numeric(first) {
                        return Err(type_error(
                            node.id,
                            "Add/Multiply inputs must be numeric (f32 or a float vector)",
                        ));
                    }
                    if input_type(node.id, 1) != Some(first) {
                        return Err(type_error(
                            node.id,
                            "Add/Multiply second input must match the first input type",
                        ));
                    }
                }
                ShaderNodeKind::Mix => {
                    let Some(first) = input_type(node.id, 0) else {
                        continue;
                    };
                    if !shader_graph_is_numeric(first) {
                        return Err(type_error(
                            node.id,
                            "Mix inputs must be numeric (f32 or a float vector)",
                        ));
                    }
                    if input_type(node.id, 1) != Some(first) {
                        return Err(type_error(
                            node.id,
                            "Mix second input must match the first input type",
                        ));
                    }
                    if input_type(node.id, 2) != Some(ShaderType::F32) {
                        return Err(type_error(node.id, "Mix factor input must be f32"));
                    }
                }
                ShaderNodeKind::Clamp => {
                    let Some(first) = input_type(node.id, 0) else {
                        continue;
                    };
                    if !shader_graph_is_numeric(first) {
                        return Err(type_error(
                            node.id,
                            "Clamp inputs must be numeric (f32 or a float vector)",
                        ));
                    }
                    if input_type(node.id, 1) != Some(first)
                        || input_type(node.id, 2) != Some(first)
                    {
                        return Err(type_error(
                            node.id,
                            "Clamp min/max inputs must match the value input type",
                        ));
                    }
                }
                ShaderNodeKind::Dot => {
                    let Some(first) = input_type(node.id, 0) else {
                        continue;
                    };
                    if !shader_graph_is_vector(first) {
                        return Err(type_error(
                            node.id,
                            "Dot inputs must be float vectors (vec2<f32>, vec3<f32>, or vec4<f32>)",
                        ));
                    }
                    if input_type(node.id, 1) != Some(first) {
                        return Err(type_error(
                            node.id,
                            "Dot second input must match the first input type",
                        ));
                    }
                }
                ShaderNodeKind::Normalize => match input_type(node.id, 0) {
                    Some(ty) if shader_graph_is_vector(ty) => {}
                    _ => {
                        return Err(type_error(
                            node.id,
                            "Normalize input must be a float vector (vec2<f32>, vec3<f32>, or vec4<f32>)",
                        ));
                    }
                },
                ShaderNodeKind::Surface => {
                    // Albedo/emissive accept vec4 as well as vec3
                    // (the generated code takes `.rgb`), so a
                    // TextureSample output can feed them directly.
                    let checks = [
                        (SURFACE_PORT_ALBEDO, ShaderType::F32x3, true),
                        (SURFACE_PORT_ROUGHNESS, ShaderType::F32, false),
                        (SURFACE_PORT_METALLIC, ShaderType::F32, false),
                        (SURFACE_PORT_EMISSIVE, ShaderType::F32x3, true),
                        (SURFACE_PORT_NORMAL, ShaderType::F32x3, false),
                    ];
                    for (port, expected, allow_vec4) in checks {
                        let Some(wired) = input_type(node.id, port) else {
                            continue;
                        };
                        let accepted =
                            wired == expected || (allow_vec4 && wired == ShaderType::F32x4);
                        if !accepted {
                            return Err(type_error(
                                node.id,
                                &format!(
                                    "Surface input port {port} must be {}",
                                    expected.wgsl_name()
                                ),
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Builds the PBR `WGSL` fragment shader for this graph (see
    /// the free [`generate_fragment_pbr`] function, which has the
    /// identical contract; this method form simply forwards
    /// `self` to it).
    ///
    /// # Errors
    ///
    /// Returns every [`Self::validate`] error unchanged, plus the
    /// same internal-lookup errors as [`generate_fragment_pbr`].
    pub fn generate_fragment_pbr(&self) -> Result<String, RenderError> {
        shader_graph_generate_fragment(self, ShaderGraphOutputMode::Pbr)
    }
}

/// Which surface-output evaluation the shader-graph codegen emits.
///
/// `LegacyAlbedoEmissive` is the original v1 output (byte-stable:
/// `generate_fragment` delegates with this mode). `Pbr` consumes
/// the roughness/metallic/normal ports in a one-light
/// Cook-Torrance model (see [`generate_fragment_pbr`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShaderGraphOutputMode {
    LegacyAlbedoEmissive,
    Pbr,
}

/// Fixed v1 graph-PBR light direction **toward** the light (`L` in
/// the lighting equations on [`generate_fragment_pbr`]), already
/// normalized. This is a shader-graph-mode rig constant (mirrored
/// by the runtime light uniform uploaded by
/// [`render_shader_graph_offscreen_pbr`]), not the scene key
/// light: it deliberately points along `+Z` ("from the camera" for
/// the usual `+Z`-looking test setups) so a flat `+Z` normal is
/// fully lit at the centre of the frame.
pub const SHADER_GRAPH_PBR_LIGHT_DIR: [f32; 3] = [0.0, 0.0, 1.0];

/// Fixed v1 graph-PBR light radiance (`vec3` RGB multiplied into
/// the direct-light term), mirroring the radiated intensity of
/// [`KEY_LIGHT_RADIANCE`] as a single neutral-white directional
/// light. Uploaded by [`render_shader_graph_offscreen_pbr`] in
/// the light uniform block described on [`generate_fragment_pbr`].
pub const SHADER_GRAPH_PBR_LIGHT_COLOR: [f32; 3] = [3.0, 3.0, 3.0];

/// Fixed v1 graph-PBR exposure multiplied into the linear HDR
/// colour before the in-shader ACES fitted curve (see
/// [`generate_fragment_pbr`]). The `1.0` literal in generated
/// `WGSL` is the spelling of this constant; keep them in sync.
pub const SHADER_GRAPH_PBR_EXPOSURE: f32 = 1.0;

/// Builds the v1 `WGSL` fragment shader for a validated graph.
///
/// The output is deterministic (the same graph always yields the
/// identical string): a header line, the used bindings sorted by
/// index, one `let n<id>: <type> = <expr>;` per non-`Surface` node
/// in topological order (ties by ascending node id), then the
/// surface defaults and `return vec4<f32>(albedo + emissive, 1.0);`.
/// Binding allocation in `@group(0)`: texture `i` at `@binding(2i)`
/// and its sampler at `@binding(2i + 1)` for every *used* `i`
/// (declared-but-unused pairs are not emitted), and — only when a
/// [`ShaderNodeKind::Time`] node exists — the `GraphUniforms`
/// time uniform at `@binding(2 * texture_count)`, after all
/// declared texture/sampler slots. Float literals use Rust
/// `Display` with a `.0` suffix when needed to stay float-typed
/// (see `shader_graph_format_f32`).
///
/// V1 limits (honest scope): the emitted fragment shader declares
/// a fixed `GraphIn` input struct (`@location(0)` normal,
/// `@location(1)` `view_dir`, `@location(2)` `uv`) and
/// `@fragment fn main`; there is no generated vertex stage — the
/// fixed passthrough feeding `GraphIn` lives in
/// [`render_shader_graph_offscreen`], which honours the binding
/// allocation above and is the (v1) integration path for generated
/// graphs. This is still not wired into the existing hand-written
/// pipelines (e.g. PBR), and no visual editor exists.
/// Roughness/metallic/normal surface ports are validated,
/// defaulted, and emitted as unused `_`-prefixed variables; only
/// albedo (+ emissive) affect the returned color.
///
/// Mode selection: this function always emits the legacy
/// albedo+emissive output above (byte-stable goldens). The PBR
/// output mode is [`generate_fragment_pbr`], which shares the
/// validation/node-emission internals and additionally consumes
/// the roughness/metallic/normal ports.
///
/// # Errors
///
/// Returns every [`ShaderGraph::validate`] error unchanged, plus
/// [`RenderError::InvalidShaderGraph`] if an internal lookup fails
/// after validation (unreachable for a validated graph; reported
/// rather than panicking).
pub fn generate_fragment(graph: &ShaderGraph) -> Result<String, RenderError> {
    shader_graph_generate_fragment(graph, ShaderGraphOutputMode::LegacyAlbedoEmissive)
}

/// Builds the PBR-mode `WGSL` fragment shader for a validated
/// graph: same `GraphIn` inputs, the same graph-node `let`
/// bindings in the same topological order, and the same
/// `@group(0)` texture/sampler/time allocation as
/// [`generate_fragment`], but the [`ShaderNodeKind::Surface`]
/// ports are consumed by a hand-written one-light Cook-Torrance
/// lighting template emitted in place of the legacy
/// `vec4(albedo + emissive, 1)` return.
///
/// # Lighting model (v1, fixed)
///
/// One directional light, no shadows, no ambient/IBL terms: the
/// light direction-to-light `L` (normalized) and radiance are read
/// from the generated `GraphLightUniforms` uniform (see the
/// binding delta below; uploaded by
/// [`render_shader_graph_offscreen_pbr`] from
/// [`SHADER_GRAPH_PBR_LIGHT_DIR`] / [`SHADER_GRAPH_PBR_LIGHT_COLOR`],
/// i.e. `L = (0, 0, 1)` and radiance `vec3(3, 3, 3)`).
/// `N` is the normalized wired `normal` port (or `input.normal`
/// when unwired; a zero-length normal falls back to `+Z`), `V` is
/// the normalized `input.view_dir` (zero-length falls back to
/// `+Z`), `roughness` is clamped to `0.045..=1` and `metallic` to
/// `0..=1` (defaults from [`SurfaceOutputs::V1`] when unwired),
/// and `H = normalize(V + L)`. With `F0 = mix(0.04, albedo,
/// metallic)`: `D` is the GGX distribution
/// (`alpha = roughness²`), `G` is Smith-Schlick-GGX
/// (`k = alpha / 2`, product of the `NdotV` and `NdotL` terms),
/// `F` is Fresnel-Schlick at `HdotV`, `specular = D·G·F /
/// max(4·NdotV·NdotL, 0.001)`, `diffuse = (1 − F)·(1 − metallic)·
/// albedo / π`, and the light contributes
/// `(diffuse + specular)·radiance·NdotL` (`0` when
/// `NdotL <= 0`). Emissive is added to that linear HDR sum, the
/// result is multiplied by the fixed exposure
/// [`SHADER_GRAPH_PBR_EXPOSURE`] (`1.0`) and passed through the
/// ACES fitted curve of Krzysztof Narkowicz,
/// `x·(2.51x + 0.03) / (x·(2.43x + 0.59) + 0.14)` clamped to
/// `0..=1` per channel (the per-channel curve only — unlike
/// [`PBR_WGSL`]'s Hill fit this v1 graph template omits the
/// input/output colour matrices). The tonemapped colour is
/// written to the `Rgba8UnormSrgb` offscreen target, whose
/// hardware sRGB encode follows, as in the other offscreen paths.
///
/// # Binding layout delta (PBR mode only)
///
/// Legacy `@group(0)` allocation is unchanged (textures at
/// `@binding(2i)`/`(2i + 1)`, optional time uniform at
/// `@binding(2 * texture_count)`), and PBR mode reserves one
/// further slot immediately after it:
/// `@binding(2 * texture_count + (1 if a `Time` node exists else
/// 0))` holds `GraphLightUniforms { light_dir: vec4, light_color:
/// vec4 }` (32 bytes; `.w` fields are unused padding uploaded as
/// `0.0`). The vertex-stage `@group(1)` uniform is untouched and
/// stays vertex-only, so no cross-stage visibility change is
/// needed. When PBR mode is off, no light binding is emitted (the
/// legacy output is byte-identical to before this mode existed).
///
/// # Errors
///
/// Returns every [`ShaderGraph::validate`] error unchanged, plus
/// [`RenderError::InvalidShaderGraph`] if an internal lookup
/// fails after validation or if the reserved light binding index
/// overflows `u32` for an extreme `texture_count` (unreachable
/// for validated graphs of sane size; reported rather than
/// panicking).
pub fn generate_fragment_pbr(graph: &ShaderGraph) -> Result<String, RenderError> {
    shader_graph_generate_fragment(graph, ShaderGraphOutputMode::Pbr)
}

/// The `@group(0)` binding of the PBR light uniform: directly
/// after the declared texture/sampler slots and the optional
/// time slot (see [`generate_fragment_pbr`]).
fn shader_graph_pbr_light_binding(
    graph: &ShaderGraph,
    uses_time: bool,
) -> Result<u32, RenderError> {
    let after_textures = graph.texture_count.checked_mul(2).ok_or_else(|| {
        shader_graph_invalid(format!(
            "shader graph PBR light uniform binding overflows u32 for texture_count {}",
            graph.texture_count
        ))
    });
    match after_textures {
        Ok(binding) if uses_time => binding.checked_add(1).ok_or_else(|| {
            shader_graph_invalid(format!(
                "shader graph PBR light uniform binding overflows u32 for texture_count {}",
                graph.texture_count
            ))
        }),
        result => result,
    }
}

/// The fixed PBR lighting tail emitted after the surface-output
/// `let` bindings in PBR mode: Cook-Torrance direct lighting from
/// the `graph_light` uniform plus the ACES fitted curve (see
/// [`generate_fragment_pbr`] for the equations). Written as a
/// plain template (no interpolation) so the golden test pins it
/// byte-exactly.
const SHADER_GRAPH_PBR_LIGHTING_WGSL: &str = r"    let pbr_pi: f32 = 3.141592653589793;
    let pbr_exposure: f32 = 1.0;
    let pbr_n_len = length(normal_override);
    let pbr_n = normalize(select(vec3<f32>(0.0, 0.0, 1.0), normal_override / pbr_n_len, pbr_n_len > 0.0));
    let pbr_v_len = length(input.view_dir);
    let pbr_v = normalize(select(vec3<f32>(0.0, 0.0, 1.0), input.view_dir / pbr_v_len, pbr_v_len > 0.0));
    let pbr_l = normalize(graph_light.light_dir.xyz);
    let pbr_radiance = graph_light.light_color.xyz;
    let pbr_roughness = clamp(max(roughness, 0.045), 0.0, 1.0);
    let pbr_metallic = clamp(metallic, 0.0, 1.0);
    let pbr_ndl = max(dot(pbr_n, pbr_l), 0.0);
    let pbr_ndv = max(dot(pbr_n, pbr_v), 0.0);
    var pbr_lo: vec3<f32> = vec3<f32>(0.0);
    if (pbr_ndl > 0.0) {
        let pbr_h_sum = pbr_v + pbr_l;
        let pbr_h_len = length(pbr_h_sum);
        let pbr_h = normalize(select(pbr_n, pbr_h_sum / pbr_h_len, pbr_h_len > 0.0));
        let pbr_ndh = max(dot(pbr_n, pbr_h), 0.0);
        let pbr_hdv = max(dot(pbr_h, pbr_v), 0.0);
        let pbr_alpha = pbr_roughness * pbr_roughness;
        let pbr_alpha2 = pbr_alpha * pbr_alpha;
        let pbr_d_denom = pbr_ndh * pbr_ndh * (pbr_alpha2 - 1.0) + 1.0;
        let pbr_d = pbr_alpha2 / (pbr_pi * pbr_d_denom * pbr_d_denom);
        let pbr_k = pbr_alpha * 0.5;
        let pbr_g = (pbr_ndv / (pbr_ndv * (1.0 - pbr_k) + pbr_k)) * (pbr_ndl / (pbr_ndl * (1.0 - pbr_k) + pbr_k));
        let pbr_f0 = mix(vec3<f32>(0.04), albedo, pbr_metallic);
        let pbr_f_m = clamp(1.0 - pbr_hdv, 0.0, 1.0);
        let pbr_f = pbr_f0 + (vec3<f32>(1.0) - pbr_f0) * (pbr_f_m * pbr_f_m * pbr_f_m * pbr_f_m * pbr_f_m);
        let pbr_spec = (pbr_d * pbr_g * pbr_f) / max(4.0 * pbr_ndv * pbr_ndl, 0.001);
        let pbr_kd = (vec3<f32>(1.0) - pbr_f) * (1.0 - pbr_metallic);
        let pbr_diffuse = pbr_kd * albedo / pbr_pi;
        pbr_lo = (pbr_diffuse + pbr_spec) * pbr_radiance * pbr_ndl;
    }
    let pbr_hdr = (pbr_lo + emissive) * pbr_exposure;
    // ACES fitted curve (Narkowicz): x*(2.51x+0.03)/(x*(2.43x+0.59)+0.14), clamped to 0..=1.
    let pbr_mapped = clamp((pbr_hdr * (2.51 * pbr_hdr + 0.03)) / (pbr_hdr * (2.43 * pbr_hdr + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(pbr_mapped, 1.0);
}
";

/// Shared codegen core behind [`generate_fragment`] (legacy mode)
/// and [`generate_fragment_pbr`] (PBR mode). The legacy branch is
/// byte-identical to the pre-PBR generator; every PBR-only
/// addition is gated on `mode == ShaderGraphOutputMode::Pbr`.
#[allow(clippy::too_many_lines)]
fn shader_graph_generate_fragment(
    graph: &ShaderGraph,
    mode: ShaderGraphOutputMode,
) -> Result<String, RenderError> {
    use std::fmt::Write as _;

    graph.validate()?;
    let index_by_id = shader_graph_index_by_id(graph)?;
    let input_sources = shader_graph_input_sources(graph, &index_by_id)?;
    let topo_order = shader_graph_topo_order(graph, &index_by_id)?;
    let resolved = shader_graph_resolved_outputs(graph, &index_by_id, &topo_order, &input_sources);
    let used_texture_indices: BTreeSet<u32> = graph
        .nodes
        .iter()
        .filter_map(|node| match node.kind {
            ShaderNodeKind::TextureSample { texture_index } => Some(texture_index),
            _ => None,
        })
        .collect();
    let uses_time = graph
        .nodes
        .iter()
        .any(|node| matches!(node.kind, ShaderNodeKind::Time));
    let surface_id = graph
        .nodes
        .iter()
        .find(|node| matches!(node.kind, ShaderNodeKind::Surface))
        .map(|node| node.id)
        .ok_or_else(|| shader_graph_invalid("validated graph lost its Surface node".to_owned()))?;
    let pbr_mode = mode == ShaderGraphOutputMode::Pbr;
    let mut wgsl = String::from(if pbr_mode {
        "// Generated by dabi_render shader graph v1 (PBR).\n"
    } else {
        "// Generated by dabi_render shader graph v1.\n"
    });
    if !used_texture_indices.is_empty() || uses_time || pbr_mode {
        for texture_index in &used_texture_indices {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({}) var tex{texture_index}: texture_2d<f32>;",
                texture_index * 2
            );
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({}) var samp{texture_index}: sampler;",
                texture_index * 2 + 1
            );
        }
        if uses_time {
            wgsl.push_str("\nstruct GraphUniforms {\n    time: f32,\n};\n\n");
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({}) var<uniform> graph_uniforms: GraphUniforms;",
                graph.texture_count * 2
            );
        }
        if pbr_mode {
            // One-light uniforms in the first group-0 slot after
            // the texture/sampler pairs and the optional time
            // uniform (see generate_fragment_pbr docs).
            let light_binding = shader_graph_pbr_light_binding(graph, uses_time)?;
            wgsl.push_str(
                "\nstruct GraphLightUniforms {\n    light_dir: vec4<f32>,\n    light_color: vec4<f32>,\n};\n\n",
            );
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({light_binding}) var<uniform> graph_light: GraphLightUniforms;"
            );
        }
        wgsl.push('\n');
    }
    wgsl.push_str(
        "struct GraphIn {\n    @location(0) normal: vec3<f32>,\n    @location(1) view_dir: vec3<f32>,\n    @location(2) uv: vec2<f32>,\n};\n\n@fragment\nfn main(input: GraphIn) -> @location(0) vec4<f32> {\n",
    );
    let node_by_id = |id: &NodeId| -> Result<&ShaderNode, RenderError> {
        index_by_id
            .get(id)
            .map(|&index| &graph.nodes[index])
            .ok_or_else(|| shader_graph_invalid(format!("validated graph lost node {}", id.0)))
    };
    for id in &topo_order {
        let node = node_by_id(id)?;
        if matches!(node.kind, ShaderNodeKind::Surface) {
            continue;
        }
        let var = |port: u8| shader_graph_input_var(&input_sources, *id, port);
        let expr = match &node.kind {
            ShaderNodeKind::Constant { value } => value.wgsl_literal(),
            ShaderNodeKind::TextureSample { texture_index } => format!(
                "textureSample(tex{texture_index}, samp{texture_index}, {})",
                var(0)?
            ),
            ShaderNodeKind::Fresnel => format!(
                "pow(clamp(1.0 - dot(normalize({}), normalize({})), 0.0, 1.0), {})",
                var(0)?,
                var(1)?,
                var(2)?
            ),
            ShaderNodeKind::Add => format!("({} + {})", var(0)?, var(1)?),
            ShaderNodeKind::Multiply => format!("({} * {})", var(0)?, var(1)?),
            ShaderNodeKind::Mix => {
                format!("mix({}, {}, {})", var(0)?, var(1)?, var(2)?)
            }
            ShaderNodeKind::Clamp => {
                format!("clamp({}, {}, {})", var(0)?, var(1)?, var(2)?)
            }
            ShaderNodeKind::Dot => format!("dot({}, {})", var(0)?, var(1)?),
            ShaderNodeKind::Normalize => format!("normalize({})", var(0)?),
            ShaderNodeKind::Time => "graph_uniforms.time".to_owned(),
            ShaderNodeKind::Normal => "input.normal".to_owned(),
            ShaderNodeKind::ViewDir => "input.view_dir".to_owned(),
            ShaderNodeKind::Uv => "input.uv".to_owned(),
            ShaderNodeKind::Surface => continue,
        };
        let output_type = resolved.get(id).copied().ok_or_else(|| {
            shader_graph_invalid(format!(
                "validated graph lost the output type of node {}",
                id.0
            ))
        })?;
        let _ = writeln!(
            wgsl,
            "    let n{}: {} = {expr};",
            id.0,
            output_type.wgsl_name()
        );
    }
    let surface_var = |port: u8| {
        input_sources
            .get(&(surface_id, port))
            .map(|source| format!("n{}", source.0))
    };
    // Color ports accept vec4 sources (e.g. TextureSample): take
    // `.rgb` so the annotated vec3 lets below always type-check.
    let surface_color_var = |port: u8| {
        input_sources.get(&(surface_id, port)).map(|source| {
            let var = format!("n{}", source.0);
            if resolved.get(source) == Some(&ShaderType::F32x4) {
                format!("{var}.rgb")
            } else {
                var
            }
        })
    };
    let albedo = surface_color_var(SURFACE_PORT_ALBEDO).ok_or_else(|| {
        shader_graph_invalid("validated graph lost its Surface albedo input".to_owned())
    })?;
    let roughness = surface_var(SURFACE_PORT_ROUGHNESS)
        .unwrap_or_else(|| shader_graph_format_f32(SurfaceOutputs::V1.roughness_default));
    let metallic = surface_var(SURFACE_PORT_METALLIC)
        .unwrap_or_else(|| shader_graph_format_f32(SurfaceOutputs::V1.metallic_default));
    let emissive = surface_color_var(SURFACE_PORT_EMISSIVE)
        .unwrap_or_else(|| "vec3<f32>(0.0, 0.0, 0.0)".to_owned());
    let normal = surface_var(SURFACE_PORT_NORMAL).unwrap_or_else(|| "input.normal".to_owned());
    let _ = writeln!(
        wgsl,
        "    let albedo: {} = {albedo};",
        SurfaceOutputs::V1.albedo.wgsl_name()
    );
    if pbr_mode {
        let _ = writeln!(
            wgsl,
            "    let roughness: {} = {roughness};",
            SurfaceOutputs::V1.roughness.wgsl_name()
        );
        let _ = writeln!(
            wgsl,
            "    let metallic: {} = {metallic};",
            SurfaceOutputs::V1.metallic.wgsl_name()
        );
        let _ = writeln!(
            wgsl,
            "    let emissive: {} = {emissive};",
            SurfaceOutputs::V1.emissive.wgsl_name()
        );
        let _ = writeln!(
            wgsl,
            "    let normal_override: {} = {normal};",
            SurfaceOutputs::V1.normal.wgsl_name()
        );
        // One-light Cook-Torrance template (see
        // generate_fragment_pbr for the equations): graph values
        // arrive as the lets above; everything after is fixed.
        wgsl.push_str(SHADER_GRAPH_PBR_LIGHTING_WGSL);
    } else {
        let _ = writeln!(
            wgsl,
            "    let emissive: {} = {emissive};",
            SurfaceOutputs::V1.emissive.wgsl_name()
        );
        let _ = writeln!(
            wgsl,
            "    let _roughness: {} = {roughness};",
            SurfaceOutputs::V1.roughness.wgsl_name()
        );
        let _ = writeln!(
            wgsl,
            "    let _metallic: {} = {metallic};",
            SurfaceOutputs::V1.metallic.wgsl_name()
        );
        let _ = writeln!(
            wgsl,
            "    let _normal: {} = {normal};",
            SurfaceOutputs::V1.normal.wgsl_name()
        );
        wgsl.push_str("    return vec4<f32>(albedo + emissive, 1.0);\n}\n");
    }
    Ok(wgsl)
}

/// Wraps a shader-graph validation message.
fn shader_graph_invalid(message: String) -> RenderError {
    RenderError::InvalidShaderGraph(message)
}

/// Whether `ty` is a numeric shader type (`f32` or a float vector,
/// never `bool`).
fn shader_graph_is_numeric(ty: ShaderType) -> bool {
    matches!(
        ty,
        ShaderType::F32 | ShaderType::F32x2 | ShaderType::F32x3 | ShaderType::F32x4
    )
}

/// Whether `ty` is a float vector type.
fn shader_graph_is_vector(ty: ShaderType) -> bool {
    matches!(
        ty,
        ShaderType::F32x2 | ShaderType::F32x3 | ShaderType::F32x4
    )
}

/// Number of input ports of a node kind.
fn shader_graph_input_count(kind: &ShaderNodeKind) -> u8 {
    match kind {
        ShaderNodeKind::Constant { .. }
        | ShaderNodeKind::Time
        | ShaderNodeKind::Normal
        | ShaderNodeKind::ViewDir
        | ShaderNodeKind::Uv => 0,
        ShaderNodeKind::TextureSample { .. } | ShaderNodeKind::Normalize => 1,
        ShaderNodeKind::Add | ShaderNodeKind::Multiply | ShaderNodeKind::Dot => 2,
        ShaderNodeKind::Fresnel | ShaderNodeKind::Mix | ShaderNodeKind::Clamp => 3,
        ShaderNodeKind::Surface => 5,
    }
}

/// Whether input `port` of `kind` must be wired. Only the optional
/// `Surface` ports (see [`SurfaceOutputs`]) may be left unwired.
fn shader_graph_input_required(kind: &ShaderNodeKind, port: u8) -> bool {
    !matches!(kind, ShaderNodeKind::Surface) || port == SURFACE_PORT_ALBEDO
}

/// Maps each node id to its index in `graph.nodes`, rejecting
/// duplicate ids (possible only for hand-built graphs; the builder
/// assigns ids).
fn shader_graph_index_by_id(graph: &ShaderGraph) -> Result<HashMap<NodeId, usize>, RenderError> {
    let mut index_by_id = HashMap::with_capacity(graph.nodes.len());
    for (index, node) in graph.nodes.iter().enumerate() {
        if index_by_id.insert(node.id, index).is_some() {
            return Err(shader_graph_invalid(format!(
                "duplicate shader node id {}",
                node.id.0
            )));
        }
    }
    Ok(index_by_id)
}

/// Maps each wired `(target node, input port)` to its source node,
/// validating edge endpoints: existing nodes, an existing output
/// port on the source (port `0`, and none on `Surface`), an
/// existing input port on the target, and at most one edge per
/// input port.
fn shader_graph_input_sources(
    graph: &ShaderGraph,
    index_by_id: &HashMap<NodeId, usize>,
) -> Result<HashMap<(NodeId, u8), NodeId>, RenderError> {
    let mut input_sources: HashMap<(NodeId, u8), NodeId> = HashMap::new();
    for edge in &graph.edges {
        let Some(&from_index) = index_by_id.get(&edge.from.0) else {
            return Err(shader_graph_invalid(format!(
                "edge from unknown node {}",
                edge.from.0.0
            )));
        };
        let Some(&to_index) = index_by_id.get(&edge.to.0) else {
            return Err(shader_graph_invalid(format!(
                "edge to unknown node {}",
                edge.to.0.0
            )));
        };
        let from_kind = &graph.nodes[from_index].kind;
        if matches!(from_kind, ShaderNodeKind::Surface) {
            return Err(shader_graph_invalid(format!(
                "node {}: Surface node has no output port",
                edge.from.0.0
            )));
        }
        if edge.from.1 != 0 {
            return Err(shader_graph_invalid(format!(
                "node {}: unknown output port {}",
                edge.from.0.0, edge.from.1
            )));
        }
        let to_kind = &graph.nodes[to_index].kind;
        if edge.to.1 >= shader_graph_input_count(to_kind) {
            return Err(shader_graph_invalid(format!(
                "node {}: unknown input port {}",
                edge.to.0.0, edge.to.1
            )));
        }
        if input_sources.insert(edge.to, edge.from.0).is_some() {
            return Err(shader_graph_invalid(format!(
                "node {}: multiple edges into input port {}",
                edge.to.0.0, edge.to.1
            )));
        }
    }
    Ok(input_sources)
}

/// Kahn topological order (dependencies first), breaking ties by
/// ascending [`NodeId`] so the result — and therefore the generated
/// `WGSL` — is deterministic. Fails when the remaining nodes form
/// a cycle. Assumes edge endpoints were already validated by
/// [`shader_graph_input_sources`].
fn shader_graph_topo_order(
    graph: &ShaderGraph,
    index_by_id: &HashMap<NodeId, usize>,
) -> Result<Vec<NodeId>, RenderError> {
    let mut indegree = vec![0_usize; graph.nodes.len()];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); graph.nodes.len()];
    for edge in &graph.edges {
        let (Some(&from_index), Some(&to_index)) =
            (index_by_id.get(&edge.from.0), index_by_id.get(&edge.to.0))
        else {
            continue;
        };
        dependents[from_index].push(to_index);
        indegree[to_index] += 1;
    }
    let mut ready: BTreeSet<(NodeId, usize)> = graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(index, _)| indegree[*index] == 0)
        .map(|(index, node)| (node.id, index))
        .collect();
    let mut order = Vec::with_capacity(graph.nodes.len());
    while let Some(&(id, index)) = ready.iter().next() {
        ready.remove(&(id, index));
        order.push(id);
        for &dependent in &dependents[index] {
            indegree[dependent] -= 1;
            if indegree[dependent] == 0 {
                ready.insert((graph.nodes[dependent].id, dependent));
            }
        }
    }
    if order.len() != graph.nodes.len() {
        return Err(shader_graph_invalid(
            "shader graph contains a cycle".to_owned(),
        ));
    }
    Ok(order)
}

/// Resolves the output type of every non-`Surface` node in
/// topological order (homogeneous kinds take their input `0`
/// type). Assumes required inputs are wired and the graph is
/// acyclic (see [`ShaderGraph::validate`]).
fn shader_graph_resolved_outputs(
    graph: &ShaderGraph,
    index_by_id: &HashMap<NodeId, usize>,
    topo_order: &[NodeId],
    input_sources: &HashMap<(NodeId, u8), NodeId>,
) -> HashMap<NodeId, ShaderType> {
    let mut resolved: HashMap<NodeId, ShaderType> = HashMap::new();
    for id in topo_order {
        let Some(&index) = index_by_id.get(id) else {
            continue;
        };
        let input0_type = input_sources
            .get(&(*id, 0))
            .and_then(|source| resolved.get(source).copied());
        let output_type = match &graph.nodes[index].kind {
            ShaderNodeKind::Constant { value } => Some(value.ty()),
            ShaderNodeKind::TextureSample { .. } => Some(ShaderType::F32x4),
            ShaderNodeKind::Fresnel | ShaderNodeKind::Dot | ShaderNodeKind::Time => {
                Some(ShaderType::F32)
            }
            ShaderNodeKind::Normal | ShaderNodeKind::ViewDir => Some(ShaderType::F32x3),
            ShaderNodeKind::Uv => Some(ShaderType::F32x2),
            ShaderNodeKind::Add
            | ShaderNodeKind::Multiply
            | ShaderNodeKind::Mix
            | ShaderNodeKind::Clamp
            | ShaderNodeKind::Normalize => input0_type,
            ShaderNodeKind::Surface => None,
        };
        if let Some(output_type) = output_type {
            resolved.insert(*id, output_type);
        }
    }
    resolved
}

/// The generated variable name (`n<id>`) feeding `(target, port)`.
fn shader_graph_input_var(
    input_sources: &HashMap<(NodeId, u8), NodeId>,
    target: NodeId,
    port: u8,
) -> Result<String, RenderError> {
    input_sources
        .get(&(target, port))
        .map(|source| format!("n{}", source.0))
        .ok_or_else(|| {
            shader_graph_invalid(format!(
                "node {}: required input port {port} is not wired",
                target.0
            ))
        })
}

/// Interleaved vertex for [`render_shader_graph_offscreen`]:
/// position, normal and UV, matching `@location(0/1/2)` of the
/// fixed vertex stage (stride 32, normal at 12, uv at 24 — the
/// same byte layout as the private PBR vertex). Positions are
/// world-space (the caller supplies the full `view_proj`); normals
/// are passed to the generated fragment stage as-is (no normal
/// matrix in v1 — see [`render_shader_graph_offscreen`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GraphVertex {
    /// World-space position (`vec3<f32>`), transformed by the
    /// caller's `view_proj` in the vertex stage.
    pub position: [f32; 3],
    /// Normal, forwarded verbatim to the fragment `GraphIn.normal`
    /// (not transformed by a normal matrix in v1).
    pub normal: [f32; 3],
    /// Texture coordinates, forwarded to `GraphIn.uv`.
    pub uv: [f32; 2],
}

const _: () = assert!(core::mem::size_of::<GraphVertex>() == 32);

const GRAPH_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: core::mem::offset_of!(GraphVertex, normal) as wgpu::BufferAddress,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: core::mem::offset_of!(GraphVertex, uv) as wgpu::BufferAddress,
        shader_location: 2,
    },
];

const GRAPH_VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: core::mem::size_of::<GraphVertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &GRAPH_VERTEX_ATTRIBUTES,
};

/// The `@group(1) @binding(0)` vertex-stage uniform block:
/// `view_proj` (column-major) plus `camera_pos` (`xyz`, `w` unused
/// padding to the `vec3`'s 16-byte uniform alignment). 80 bytes,
/// matching the WGSL struct in [`SHADER_GRAPH_VERTEX_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderGraphVertexUniforms {
    view_proj: [f32; 16],
    camera_pos: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ShaderGraphVertexUniforms>() == 80);

const SHADER_GRAPH_VERTEX_UNIFORM_SIZE: wgpu::BufferSize = match NonZeroU64::new(80) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// The `@group(0)` time uniform emitted by [`generate_fragment`]
/// (`GraphUniforms { time }`, 4 bytes) when the graph has a
/// [`ShaderNodeKind::Time`] node.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderGraphTimeUniform {
    time: f32,
}

const _: () = assert!(core::mem::size_of::<ShaderGraphTimeUniform>() == 4);

const SHADER_GRAPH_TIME_UNIFORM_SIZE: wgpu::BufferSize = match NonZeroU64::new(4) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// The `@group(0)` PBR light uniform emitted by
/// [`generate_fragment_pbr`] (`GraphLightUniforms`, two `vec4`s,
/// 32 bytes): `light_dir.xyz` is the direction toward the single
/// fixed light ([`SHADER_GRAPH_PBR_LIGHT_DIR`], `.w` unused
/// padding `0.0`) and `light_color.xyz` its radiance
/// ([`SHADER_GRAPH_PBR_LIGHT_COLOR`], `.w` unused padding `0.0`).
/// Uploaded only in PBR mode, at the binding computed by the
/// codegen helper (after textures and the optional time slot).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderGraphLightUniform {
    light_dir: [f32; 4],
    light_color: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ShaderGraphLightUniform>() == 32);

const SHADER_GRAPH_LIGHT_UNIFORM_SIZE: wgpu::BufferSize = match NonZeroU64::new(32) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Fixed vertex stage paired with the generated fragment shader by
/// [`render_shader_graph_offscreen`].
///
/// Outputs must match the generated `GraphIn` exactly: the
/// `@builtin(position)` clip position plus `@location(0)` normal,
/// `@location(1)` `view_dir`, `@location(2)` `uv` varyings. The
/// normal is forwarded as-is (no normal matrix in v1);
/// `view_dir` is `normalize(camera_pos - world_pos)` computed here
/// (a zero-length offset falls back to `+Z`, mirroring the lambert
/// stage's zero-normal fallback, instead of normalizing zero).
/// The uniforms live in their own group (`@group(1) @binding(0)`)
/// so they can never collide with the generated fragment's
/// `@group(0)` texture/time allocation.
const SHADER_GRAPH_VERTEX_WGSL: &str = r"
struct GraphVertexUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
};

@group(1) @binding(0) var<uniform> graph_vertex_uniforms: GraphVertexUniforms;

struct GraphVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) view_dir: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
) -> GraphVertexOutput {
    var output: GraphVertexOutput;
    output.position = graph_vertex_uniforms.view_proj * vec4<f32>(position, 1.0);
    output.normal = normal;
    let to_camera = graph_vertex_uniforms.camera_pos - position;
    output.view_dir = select(
        vec3<f32>(0.0, 0.0, 1.0),
        normalize(to_camera),
        length(to_camera) > 0.0,
    );
    output.uv = uv;
    return output;
}
";

/// One texture/sampler pair supplied to
/// [`render_shader_graph_offscreen`] for a
/// [`ShaderNodeKind::TextureSample`] binding. Entries are indexed
/// by `texture_index`: `textures[i]` is bound at the generated
/// `@group(0) @binding(2i)` (view) and `@binding(2i + 1)` (sampler).
#[derive(Debug, Clone, Copy)]
pub struct ShaderGraphTexture<'a> {
    /// Sampled texture view (2D float texture, e.g.
    /// [`SpriteTexture::view`]).
    pub view: &'a wgpu::TextureView,
    /// Filtering sampler paired with `view` (e.g.
    /// [`SpriteTexture::sampler`]).
    pub sampler: &'a wgpu::Sampler,
}

/// Everything one [`render_shader_graph_offscreen`] call needs
/// besides the graph itself. See that function for the binding
/// layout and validation rules.
pub struct ShaderGraphDraw<'a> {
    /// Non-indexed triangle vertices (count must be a multiple of
    /// 3); drawn as a single non-indexed triangle-list draw.
    pub vertices: &'a [GraphVertex],
    /// World → clip transform applied by the fixed vertex stage
    /// (column-major, as `Mat4::to_cols_array` produces).
    pub view_proj: Mat4,
    /// World-space camera position; the vertex stage computes
    /// `GraphIn.view_dir = normalize(camera_pos - world_pos)`.
    pub camera_pos: [f32; 3],
    /// Time uploaded to the fragment `GraphUniforms` uniform when
    /// the graph has a [`ShaderNodeKind::Time`] node (ignored
    /// otherwise, but must still be finite).
    pub time: f32,
    /// Texture/sampler pairs indexed by `texture_index`; every
    /// index the graph actually samples must be present (unused
    /// entries are not bound).
    pub textures: &'a [ShaderGraphTexture<'a>],
    /// Offscreen target width in pixels (non-zero, within device
    /// limits, as in [`OffscreenRenderer::render_mesh`]).
    pub width: u32,
    /// Offscreen target height in pixels (same rules as `width`).
    pub height: u32,
}

/// Renders a [`ShaderGraph`] offscreen through a real pipeline and
/// reads the result back, pairing the fragment shader from
/// [`generate_fragment`] with the fixed vertex stage in
/// `SHADER_GRAPH_VERTEX_WGSL`.
///
/// This is the v1 integration path for generated shader graphs
/// (the existing hand-written pipelines — lambert-lite, skinned,
/// sprite, PBR — are unchanged and uninvolved). The two stages
/// meet at the generated `GraphIn` contract: the vertex stage
/// emits `@builtin(position)` plus `@location(0)` `normal`
/// (`vec3`, forwarded as-is — no normal matrix in v1),
/// `@location(1)` `view_dir` (`vec3`, computed per-vertex as
/// `normalize(camera_pos - world_pos)` and interpolated), and
/// `@location(2)` `uv` (`vec2`), exactly the fragment inputs
/// [`generate_fragment`] declares. The fragment returns
/// `vec4(albedo + emissive, 1.0)` as generated — there is **no**
/// lighting/PBR evaluation in this path (the generated
/// roughness/metallic/normal surface outputs are unused
/// variables in the fragment shader, as documented on
/// [`generate_fragment`]). For PBR evaluation of the same graph
/// use [`render_shader_graph_offscreen_pbr`] (mode selection:
/// this function is always the legacy output).
///
/// # Bind-group layout
///
/// Two groups, built explicitly (never auto-layout) so the
/// allocation is stable:
///
/// * `@group(0)` — exactly the generated fragment allocation:
///   for each *used* texture `i`, `@binding(2i)` is the
///   `textures[i].view` (`texture_2d<f32>`) and `@binding(2i + 1)`
///   is its filtering sampler; when the graph has a
///   [`ShaderNodeKind::Time`] node, `@binding(2 * texture_count)`
///   is the `GraphUniforms { time }` uniform uploaded from
///   [`ShaderGraphDraw::time`]. A graph using neither binds an
///   empty group 0.
/// * `@group(1) @binding(0)` — the vertex-stage uniform
///   (`view_proj` + `camera_pos`, 80 bytes), vertex-stage only.
///   Keeping it in its own group means it can never collide with
///   the fragment's group-0 numbering.
///
/// The pipeline renders non-indexed triangles (no index buffer,
/// no depth attachment, double-sided) into a fresh
/// `Rgba8UnormSrgb` target of `width`×`height` cleared to
/// [`CLEAR_COLOR`], then reads it back through the same shared
/// tail as [`OffscreenRenderer::render_mesh`], so pixel bytes
/// follow the same sRGB conventions as the other offscreen paths.
///
/// # Cost (v1)
///
/// Everything is rebuilt per call: shader modules (checked via
/// `compile_shader_checked`), pipeline, bind-group layouts,
/// bind groups, vertex/uniform buffers and the target texture.
/// There is no caching yet (mirrors the documented Phase-1
/// per-call allocation limitation of [`draw_mesh`]); a cache keyed
/// by graph identity is future work.
///
/// # Errors
///
/// Validation happens before any GPU work is submitted:
/// [`RenderError::InvalidSize`] for a bad target size,
/// [`RenderError::InvalidMesh`] for an empty vertex list, a vertex
/// count that is not a multiple of 3, or a non-finite vertex /
/// `view_proj` / `camera_pos` / `time` component, and
/// [`RenderError::InvalidShaderGraph`] when the graph fails
/// [`ShaderGraph::validate`] (via [`generate_fragment`]), when a
/// sampled `texture_index` has no entry in
/// [`ShaderGraphDraw::textures`], or when either shader stage or
/// the pipeline fails checked compilation/validation (there is no
/// magenta fallback here — a graph shader that does not compile
/// is an error, mirroring the generated-WGSL contract).
pub fn render_shader_graph_offscreen(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    graph: &ShaderGraph,
    draw: &ShaderGraphDraw<'_>,
) -> Result<RenderedImage, RenderError> {
    render_shader_graph_offscreen_mode(
        device,
        queue,
        graph,
        draw,
        ShaderGraphOutputMode::LegacyAlbedoEmissive,
    )
}

/// Renders a [`ShaderGraph`] offscreen in PBR output mode: the
/// same fixed vertex stage, target and readback as
/// [`render_shader_graph_offscreen`], but the fragment shader
/// comes from [`generate_fragment_pbr`] (one fixed directional
/// light, Cook-Torrance direct lighting, emissive added in linear
/// space, then the in-shader ACES fitted curve at exposure `1.0`
/// — see that function for the full lighting model, its limits
/// (one light, no shadows/IBL/ambient in graph mode), and the
/// constants involved).
///
/// # Bind-group layout delta
///
/// Identical to [`render_shader_graph_offscreen`] except that
/// `@group(0)` gains one fragment-visible uniform entry,
/// `GraphLightUniforms` (32 bytes, see the codegen docs for the
/// binding index: after the texture/sampler pairs and the
/// optional time uniform), uploaded from
/// [`SHADER_GRAPH_PBR_LIGHT_DIR`] / [`SHADER_GRAPH_PBR_LIGHT_COLOR`]
/// (`.w` padding `0.0`). `@group(1)` remains the vertex-only
/// camera uniform block (80 bytes), unchanged. The legacy entry
/// point above is unaffected (no light binding is ever declared
/// or bound in legacy mode).
///
/// # Errors
///
/// Exactly as [`render_shader_graph_offscreen`], except graph
/// validation/codegen errors come from [`generate_fragment_pbr`]
/// (including its light-binding overflow check).
pub fn render_shader_graph_offscreen_pbr(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    graph: &ShaderGraph,
    draw: &ShaderGraphDraw<'_>,
) -> Result<RenderedImage, RenderError> {
    render_shader_graph_offscreen_mode(device, queue, graph, draw, ShaderGraphOutputMode::Pbr)
}

/// Shared render core behind [`render_shader_graph_offscreen`]
/// (legacy mode) and [`render_shader_graph_offscreen_pbr`] (PBR
/// mode). The legacy branch builds the same pipeline, layouts
/// and bind groups as the pre-PBR implementation; PBR mode only
/// swaps the generated fragment and adds the one group-0 light
/// uniform entry/buffer described on the wrapper.
#[allow(clippy::too_many_lines)]
fn render_shader_graph_offscreen_mode(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    graph: &ShaderGraph,
    draw: &ShaderGraphDraw<'_>,
    mode: ShaderGraphOutputMode,
) -> Result<RenderedImage, RenderError> {
    validate_image_size(device, draw.width, draw.height)?;
    if draw.vertices.is_empty() {
        return Err(RenderError::InvalidMesh(
            "shader graph draw vertices must be non-empty",
        ));
    }
    if !draw.vertices.len().is_multiple_of(3) {
        return Err(RenderError::InvalidMesh(
            "shader graph draw vertex count must be a multiple of 3",
        ));
    }
    let vertices_finite = draw.vertices.iter().all(|vertex| {
        vertex
            .position
            .iter()
            .chain(vertex.normal.iter())
            .chain(vertex.uv.iter())
            .all(|component| component.is_finite())
    });
    let params_finite = draw
        .view_proj
        .to_cols_array()
        .iter()
        .all(|component| component.is_finite())
        && draw
            .camera_pos
            .iter()
            .all(|component| component.is_finite())
        && draw.time.is_finite();
    if !vertices_finite || !params_finite {
        return Err(RenderError::InvalidMesh(
            "shader graph draw vertices, view_proj, camera_pos and time must be finite",
        ));
    }
    let vertex_count = u32::try_from(draw.vertices.len())
        .map_err(|_| RenderError::InvalidMesh("shader graph vertex count exceeds u32 range"))?;

    // Codegen validates the graph; an invalid graph fails here,
    // before any shader compilation or buffer creation.
    let fragment_wgsl = shader_graph_generate_fragment(graph, mode)?;
    let used_texture_indices: BTreeSet<u32> = graph
        .nodes
        .iter()
        .filter_map(|node| match node.kind {
            ShaderNodeKind::TextureSample { texture_index } => Some(texture_index),
            _ => None,
        })
        .collect();
    let uses_time = graph
        .nodes
        .iter()
        .any(|node| matches!(node.kind, ShaderNodeKind::Time));
    let pbr_mode = mode == ShaderGraphOutputMode::Pbr;
    // PBR mode only: the group-0 light uniform sits after the
    // texture/sampler slots and the optional time slot (the
    // codegen already enforced the same index when emitting the
    // declaration; recomputing it here keeps layout and shader
    // in lockstep through one helper).
    let light_binding = if pbr_mode {
        Some(shader_graph_pbr_light_binding(graph, uses_time)?)
    } else {
        None
    };
    for &texture_index in &used_texture_indices {
        let supplied =
            usize::try_from(texture_index).is_ok_and(|index| index < draw.textures.len());
        if !supplied {
            return Err(shader_graph_invalid(format!(
                "shader graph samples texture {texture_index} but only {} texture(s) were supplied",
                draw.textures.len()
            )));
        }
    }

    let (fragment_shader, fragment_diagnostics) = compile_shader_checked(device, &fragment_wgsl);
    if fragment_diagnostics.has_errors() {
        return Err(shader_graph_invalid(format!(
            "generated fragment shader failed to compile: {}",
            fragment_diagnostics.errors.join("; ")
        )));
    }
    let (vertex_shader, vertex_diagnostics) =
        compile_shader_checked(device, SHADER_GRAPH_VERTEX_WGSL);
    if vertex_diagnostics.has_errors() {
        return Err(shader_graph_invalid(format!(
            "shader graph vertex shader failed to compile: {}",
            vertex_diagnostics.errors.join("; ")
        )));
    }

    // Group 0: the generated fragment allocation (see fn docs).
    let mut fragment_entries: Vec<wgpu::BindGroupLayoutEntry> = Vec::new();
    for &texture_index in &used_texture_indices {
        fragment_entries.push(wgpu::BindGroupLayoutEntry {
            binding: texture_index * 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        fragment_entries.push(wgpu::BindGroupLayoutEntry {
            binding: texture_index * 2 + 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
    }
    if uses_time {
        fragment_entries.push(wgpu::BindGroupLayoutEntry {
            binding: graph.texture_count * 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(SHADER_GRAPH_TIME_UNIFORM_SIZE),
            },
            count: None,
        });
    }
    if let Some(binding) = light_binding {
        // PBR mode only: the generated GraphLightUniforms block,
        // reserved after the texture/sampler slots and the
        // optional time slot (see generate_fragment_pbr docs).
        fragment_entries.push(wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(SHADER_GRAPH_LIGHT_UNIFORM_SIZE),
            },
            count: None,
        });
    }
    let fragment_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dabi shader graph fragment layout"),
            entries: &fragment_entries,
        });

    // Group 1: vertex-stage camera uniforms (own group, no
    // collision with the fragment allocation above).
    let vertex_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dabi shader graph vertex layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(SHADER_GRAPH_VERTEX_UNIFORM_SIZE),
                },
                count: None,
            }],
        });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi shader graph layout"),
        bind_group_layouts: &[
            Some(&fragment_bind_group_layout),
            Some(&vertex_bind_group_layout),
        ],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi shader graph pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &vertex_shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(GRAPH_VERTEX_LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &fragment_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: TARGET_FORMAT,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let pipeline_error = match poll_future_blocking(device, pipeline_scope.pop()) {
        Some(Some(error)) => Some(format!("pipeline validation error: {error}")),
        Some(None) => None,
        None => {
            Some("pipeline validation error scope could not be resolved on this backend".to_owned())
        }
    };
    if let Some(message) = pipeline_error {
        return Err(shader_graph_invalid(format!(
            "shader graph pipeline failed to create: {message}"
        )));
    }

    let vertex_buffer = upload_buffer(
        device,
        queue,
        "dabi shader graph vertices",
        bytemuck::cast_slice(draw.vertices),
        wgpu::BufferUsages::VERTEX,
    );
    let vertex_uniforms = ShaderGraphVertexUniforms {
        view_proj: draw.view_proj.to_cols_array(),
        camera_pos: [
            draw.camera_pos[0],
            draw.camera_pos[1],
            draw.camera_pos[2],
            0.0,
        ],
    };
    let vertex_uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi shader graph vertex uniforms",
        bytemuck::bytes_of(&vertex_uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let vertex_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi shader graph vertex uniforms"),
        layout: &vertex_bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &vertex_uniform_buffer,
                offset: 0,
                size: Some(SHADER_GRAPH_VERTEX_UNIFORM_SIZE),
            }),
        }],
    });

    let time_uniform_buffer = uses_time.then(|| {
        upload_buffer(
            device,
            queue,
            "dabi shader graph time uniform",
            bytemuck::bytes_of(&ShaderGraphTimeUniform { time: draw.time }),
            wgpu::BufferUsages::UNIFORM,
        )
    });
    let light_uniform_buffer = light_binding.map(|_| {
        upload_buffer(
            device,
            queue,
            "dabi shader graph light uniform",
            bytemuck::bytes_of(&ShaderGraphLightUniform {
                light_dir: [
                    SHADER_GRAPH_PBR_LIGHT_DIR[0],
                    SHADER_GRAPH_PBR_LIGHT_DIR[1],
                    SHADER_GRAPH_PBR_LIGHT_DIR[2],
                    0.0,
                ],
                light_color: [
                    SHADER_GRAPH_PBR_LIGHT_COLOR[0],
                    SHADER_GRAPH_PBR_LIGHT_COLOR[1],
                    SHADER_GRAPH_PBR_LIGHT_COLOR[2],
                    0.0,
                ],
            }),
            wgpu::BufferUsages::UNIFORM,
        )
    });
    let mut fragment_bind_entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::new();
    for &texture_index in &used_texture_indices {
        let texture = draw
            .textures
            .get(usize::try_from(texture_index).unwrap_or(usize::MAX))
            .ok_or_else(|| {
                shader_graph_invalid(format!(
                    "shader graph samples texture {texture_index} but only {} texture(s) were supplied",
                    draw.textures.len()
                ))
            })?;
        fragment_bind_entries.push(wgpu::BindGroupEntry {
            binding: texture_index * 2,
            resource: wgpu::BindingResource::TextureView(texture.view),
        });
        fragment_bind_entries.push(wgpu::BindGroupEntry {
            binding: texture_index * 2 + 1,
            resource: wgpu::BindingResource::Sampler(texture.sampler),
        });
    }
    if let Some(time_buffer) = &time_uniform_buffer {
        fragment_bind_entries.push(wgpu::BindGroupEntry {
            binding: graph.texture_count * 2,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: time_buffer,
                offset: 0,
                size: Some(SHADER_GRAPH_TIME_UNIFORM_SIZE),
            }),
        });
    }
    if let (Some(binding), Some(light_buffer)) = (light_binding, &light_uniform_buffer) {
        fragment_bind_entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: light_buffer,
                offset: 0,
                size: Some(SHADER_GRAPH_LIGHT_UNIFORM_SIZE),
            }),
        });
    }
    let fragment_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi shader graph fragment bindings"),
        layout: &fragment_bind_group_layout,
        entries: &fragment_bind_entries,
    });

    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi shader graph offscreen target"),
        size: wgpu::Extent3d {
            width: draw.width,
            height: draw.height,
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

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi shader graph offscreen encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi shader graph offscreen pass"),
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
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &fragment_bind_group, &[]);
        pass.set_bind_group(1, &vertex_bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        pass.draw(0..vertex_count, 0..1);
    }

    readback_texture(device, queue, encoder, &output, draw.width, draw.height)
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
/// `SKINNED_FALLBACK_WGSL` pipeline when the candidate fails
/// validation. Same contract as `build_pipeline_with_fallback`,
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
/// validation. Same contract as `build_pipeline_with_fallback`,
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

/// The shared PBR pipeline plus its seven-entry bind-group layout
/// (mirrors [`SpritePipeline`]): built once by [`PbrRenderer`] and
/// reused by every PBR draw (only the vertex/index/uniform buffers
/// and bind group are per-draw in v1).
struct PbrPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// The seven `@group(0)` layout entries of the PBR pipeline, in
/// binding order (see [`create_pbr_pipeline_from`]).
fn pbr_bind_group_entries() -> [wgpu::BindGroupLayoutEntry; 7] {
    [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(PBR_UNIFORM_BUFFER_SIZE),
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
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        },
    ]
}

/// Builds the PBR pipeline for `format` from `wgsl`, without any
/// fallback substitution (PBR counterpart of
/// [`create_mesh_pipeline_from`]): same checked-compilation
/// contract (shader compilation info + validation scope around
/// module and pipeline creation), a seven-entry bind-group layout
/// (`@binding(0)` uniforms vertex+fragment at
/// [`PBR_UNIFORM_BUFFER_SIZE`] bytes, `@binding(1)` sampled float
/// texture filterable, `@binding(2)` filtering sampler, `@binding(3)`
/// the `Rgba16Float` environment texture filterable (core-filterable,
/// see `EnvMap`), `@binding(4)` its filtering sampler, `@binding(5)`
/// the `Depth32Float` shadow texture (sample type `Depth`, see
/// `ShadowMap`), `@binding(6)` its comparison sampler; textures
/// and samplers fragment-only), and the 32-byte
/// [`PBR_VERTEX_LAYOUT`].
/// Blending is `REPLACE`, like the mesh pipelines (PBR v1 draws are
/// opaque; alpha is written from the material/texture as-is).
pub(crate) fn create_pbr_pipeline_from(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (PbrPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, wgsl);

    let entries = pbr_bind_group_entries();
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi pbr layout"),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi pbr layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi pbr pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(PBR_VERTEX_LAYOUT)],
        },
        // Triangle list; cull_mode None like the mesh pipelines so
        // winding order cannot make a mesh vanish. No depth
        // attachment/stencil in this slice.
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
        PbrPipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
}

/// Builds the PBR pipeline for `wgsl`, substituting the magenta
/// [`PBR_FALLBACK_WGSL`] pipeline when the candidate fails
/// validation. Same contract as `build_pipeline_with_fallback`,
/// except the fallback declares the same position+normal+uv vertex
/// inputs and the same texture/sampler bindings (kept alive by a
/// `* 0.0`-weighted sample), so it can be fed the PBR vertex
/// buffers and bind groups without a layout mismatch.
/// `pub(crate)` so the fallback path stays testable with injected
/// bad `WGSL` (the mesh/sprite builders' pattern).
pub(crate) fn build_pbr_pipeline_with_fallback(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (PbrPipeline, ShaderDiagnostics, bool) {
    let (pipeline, diagnostics) = create_pbr_pipeline_from(device, format, wgsl);
    if !diagnostics.has_errors() {
        return (pipeline, diagnostics, false);
    }
    let (fallback_pipeline, fallback_diagnostics) =
        create_pbr_pipeline_from(device, format, PBR_FALLBACK_WGSL);
    let mut diagnostics = diagnostics;
    diagnostics.errors.extend(fallback_diagnostics.errors);
    diagnostics.warnings.extend(fallback_diagnostics.warnings);
    (fallback_pipeline, diagnostics, true)
}

/// The depth-only shadow pipeline plus its one-entry
/// bind-group layout: built once by [`PbrRenderer`] and reused
/// by every shadow-pass draw (vertex/index/uniform buffers and
/// the bind group are per-draw in v1, like the colour pass).
struct ShadowPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Builds the depth-only shadow pipeline from `wgsl`, without
/// fallback substitution (there is no colour output to make
/// magenta): same checked-compilation contract as
/// [`create_pbr_pipeline_from`] (compilation info + validation
/// scope around module and pipeline creation), a one-entry
/// layout (`@binding(0)` uniforms, vertex stage only, at
/// [`SHADOW_UNIFORM_BUFFER_SIZE`] bytes), and the 32-byte
/// [`PBR_VERTEX_LAYOUT`] (the shadow vertex shader declares
/// the same three inputs as the colour shader).
///
/// Pipeline state, all documented choices for shadow-map v1:
///
/// * `fragment: None` — a depth-only pass; the rasterizer
///   writes depth into the `Depth32Float` attachment only.
/// * `cull_mode: Some(Face::Front)` — render back faces into
///   the shadow map, the standard acne reduction: a closed
///   mesh's stored depth is its far side as seen from the
///   light, so its own front surface always compares lit.
///   Limitation: an open single-sided sheet whose front face
///   (`Ccw`) faces the light writes no depth and casts no
///   shadow; closed/double geometry is unaffected.
/// * depth bias `constant: 2, slope_scale: 1.0, clamp: 0.0`
///   (`DepthBiasState`), on top of the fragment shader's
///   `0.002` reference-depth bias and the `LessEqual`
///   comparison sampler.
/// * `depth_compare: Less` with depth writes enabled, no
///   stencil (the format has no stencil aspect).
pub(crate) fn create_shadow_pipeline_from(
    device: &wgpu::Device,
    wgsl: &str,
) -> (ShadowPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, wgsl);

    let entries = [wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(SHADOW_UNIFORM_BUFFER_SIZE),
        },
        count: None,
    }];
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi shadow layout"),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi shadow layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi shadow pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(PBR_VERTEX_LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: Some(wgpu::Face::Front),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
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
        ShadowPipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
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
/// must already have passed `validate_mesh` (via `build_vertices`).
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
/// `validate_skinned_mesh` (via the callers).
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

/// Uploads PBR vertex/index/uniform buffers and builds the
/// seven-binding bind group for one draw. `vertices` must already
/// have passed [`validate_pbr_uvs`] (via `build_pbr_vertices`) and
/// `uniforms` must come from `build_pbr_uniforms` on a validated
/// draw; `texture` is the material's texture or the renderer's
/// 1x1 white fallback (always bound, so the bind group is valid
/// whether or not the shader samples this draw), `env_map` is
/// the renderer's procedural gradient environment (always bound
/// likewise; its contribution is scaled by `env_params.x`), and
/// `shadow_map` is the renderer's key-light shadow map (always
/// bound likewise; sampled only when `shadow_params.x > 0`).
#[allow(clippy::too_many_arguments)]
fn prepare_pbr_draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    vertices: &[PbrVertex],
    indices: &[u32],
    uniforms: &PbrUniforms,
    texture: &SpriteTexture,
    env_map: &EnvMap,
    shadow_map: &ShadowMap,
) -> Result<DrawData, RenderError> {
    let index_count = u32::try_from(indices.len())
        .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
    let vertex_buffer = upload_buffer(
        device,
        queue,
        "dabi pbr vertices",
        bytemuck::cast_slice(vertices),
        wgpu::BufferUsages::VERTEX,
    );
    let index_buffer = upload_buffer(
        device,
        queue,
        "dabi pbr indices",
        bytemuck::cast_slice(indices),
        wgpu::BufferUsages::INDEX,
    );
    let uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi pbr uniforms",
        bytemuck::bytes_of(uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi pbr bind group"),
        layout: bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: Some(PBR_UNIFORM_BUFFER_SIZE),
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
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&env_map.view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&env_map.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&shadow_map.view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&shadow_map.sampler),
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

/// Uploads shadow-pass vertex/index/uniform buffers and builds
/// the one-binding shadow bind group for one draw. `vertices`
/// must already have passed [`validate_pbr_uvs`] (via
/// `build_pbr_vertices`); the uniform block is
/// `{ view_proj: light_view_proj, model: draw.model }`. The
/// vertex/index buffers are second uploads of the same mesh
/// data the colour pass uploads (v1 per-draw allocation, like
/// every other path here). Returns the shared [`DrawData`]
/// shape (its `bind_group` is the shadow-layout group).
#[allow(clippy::too_many_arguments)]
fn prepare_shadow_draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    vertices: &[PbrVertex],
    indices: &[u32],
    view_proj: Mat4,
    model: Mat4,
) -> Result<DrawData, RenderError> {
    let index_count = u32::try_from(indices.len())
        .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
    let vertex_buffer = upload_buffer(
        device,
        queue,
        "dabi shadow vertices",
        bytemuck::cast_slice(vertices),
        wgpu::BufferUsages::VERTEX,
    );
    let index_buffer = upload_buffer(
        device,
        queue,
        "dabi shadow indices",
        bytemuck::cast_slice(indices),
        wgpu::BufferUsages::INDEX,
    );
    let uniforms = ShadowUniforms {
        view_proj: view_proj.to_cols_array(),
        model: model.to_cols_array(),
    };
    let uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi shadow uniforms",
        bytemuck::bytes_of(&uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi shadow bind group"),
        layout: bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniform_buffer,
                offset: 0,
                size: Some(SHADOW_UNIFORM_BUFFER_SIZE),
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
    /// `TARGET_FORMAT`. The embedded `WGSL` is compiled checked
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
    /// `validate_skinned_mesh` — the mesh must carry skinning data,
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
    /// The texture is `Rgba8UnormSrgb` (`TARGET_FORMAT`) with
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
    ///   (`Self::validate_size`): zero dimensions (and sizes beyond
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

/// Playback mode of a [`SpriteAnimClip`] once the sampled step
/// reaches past the last frame (see [`SpriteAnimClip::frame_at`]
/// for the exact index math).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpriteAnimMode {
    /// Play frames `0 .. len`, then hold the last frame forever.
    #[default]
    Once,
    /// Play frames `0 .. len`, then wrap to frame 0 (the step index
    /// is taken modulo the frame count).
    Loop,
    /// Play `0 .. len-1`, then mirror back `len-2 ..= 1`, repeating
    /// with period `2 * (len - 1)` steps (end frames are not
    /// duplicated at the turning points). A one-frame clip always
    /// shows frame 0, as in every mode.
    PingPong,
}

/// A sprite animation clip (v1): an ordered list of atlas UV
/// rectangles sampled by playback time at a constant frame rate.
///
/// Each frame is exactly the [`SpriteDraw::uv_rect`] representation:
/// `[offset_x, offset_y, size_x, size_y]` in `0..=1` texture space
/// for atlas sub-rects (so the left half of an atlas is
/// `[0.0, 0.0, 0.5, 1.0]` and the right half `[0.5, 0.0, 0.5, 1.0]`
/// — offset + size, **not** min/max corners). Feed
/// [`Self::frame_at`] output straight into [`SpriteDraw::uv_rect`]
/// or [`SpriteRenderer::draw_sprite`]; this type owns no texture,
/// renderer, or clock.
///
/// Semantics and limits (v1, deliberate): every frame lasts
/// `1.0 / fps` seconds (no per-frame duration weighting), there are
/// no frame events/callbacks, and time is an explicit `f32` seconds
/// parameter (no wall clock, no accumulated state — sampling is a
/// pure function of `t`, see [`Self::frame_at`]). Build clips
/// through [`Self::new`] (validating) or set the fields directly
/// and call [`Self::validate`] before use; unvalidated invalid
/// clips sample to `None` instead of panicking.
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteAnimClip {
    /// Ordered frame UV rectangles, each
    /// `[offset_x, offset_y, size_x, size_y]` exactly as
    /// [`SpriteDraw::uv_rect`]. Must be non-empty for runtime use
    /// ([`Self::validate`]).
    pub frames: Vec<[f32; 4]>,
    /// Playback rate in frames per second; must be positive and
    /// finite ([`Self::validate`]).
    pub fps: f32,
    /// What happens once the sampled step passes the last frame.
    pub mode: SpriteAnimMode,
}

impl SpriteAnimClip {
    /// Builds a clip and validates it (see [`Self::validate`]).
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidSpriteAnim`] when `frames` is
    /// empty, `fps` is not positive and finite, or any frame
    /// component is non-finite.
    pub fn new(frames: Vec<[f32; 4]>, fps: f32, mode: SpriteAnimMode) -> Result<Self, RenderError> {
        let clip = Self { frames, fps, mode };
        clip.validate()?;
        Ok(clip)
    }

    /// Checks this clip is usable for runtime sampling: non-empty
    /// `frames`, positive finite `fps`, and finite components in
    /// every frame rect. Finite rect components outside `0..=1`
    /// (mirroring [`SpriteDraw`] draws, where the sampler clamps)
    /// and zero/negative sizes are **not** rejected here — like
    /// `uv_rect` on a draw, they are the caller's atlas choice.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidSpriteAnim`] describing the
    /// first violated rule.
    pub fn validate(&self) -> Result<(), RenderError> {
        if self.frames.is_empty() {
            return Err(RenderError::InvalidSpriteAnim(
                "sprite animation clip frames must be non-empty",
            ));
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(RenderError::InvalidSpriteAnim(
                "sprite animation clip fps must be positive and finite",
            ));
        }
        if self
            .frames
            .iter()
            .any(|frame| frame.iter().any(|c| !c.is_finite()))
        {
            return Err(RenderError::InvalidSpriteAnim(
                "sprite animation clip frame rect components must be finite",
            ));
        }
        Ok(())
    }

    /// Frame index sampled at playback time `t` seconds, computed
    /// in `f64` as `step = floor(t * fps)` with `t <= 0.0` clamped
    /// to step 0, then mapped by mode (`Once`: clamp to the last
    /// frame; `Loop`: `step % len`; `PingPong`: mirror with period
    /// `2 * (len - 1)`, turning points not duplicated). One-frame
    /// clips return `Some(0)` in every mode.
    ///
    /// Returns `None` — never panics — when the clip is empty, when
    /// `fps` is not positive and finite, or when `t` is non-finite
    /// (`NaN` / `±∞`). Pure and deterministic: the same
    /// `(clip, t)` always yields the same index.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss
    )]
    pub fn frame_index_at(&self, t: f32) -> Option<usize> {
        let len = self.frames.len();
        if len == 0 || !t.is_finite() || !self.fps.is_finite() || self.fps <= 0.0 {
            return None;
        }
        if t <= 0.0 || len == 1 {
            return Some(0);
        }
        // Step counts stay exact in f64 well past any real clip
        // length: `t` and `fps` are f32, so their product is finite.
        let step = (f64::from(t) * f64::from(self.fps)).floor();
        let len_f = len as f64;
        let index = match self.mode {
            SpriteAnimMode::Once => step.min(len_f - 1.0),
            SpriteAnimMode::Loop => step % len_f,
            SpriteAnimMode::PingPong => {
                let period = 2.0 * (len_f - 1.0);
                let pos = step % period;
                if pos < len_f { pos } else { period - pos }
            }
        };
        // `index` is integral and inside `0..len` by construction
        // in every mode above, so the truncation/sign casts are
        // value-preserving here.
        Some(index as usize)
    }

    /// UV rectangle (`[offset_x, offset_y, size_x, size_y]`, as in
    /// [`SpriteDraw::uv_rect`]) of the frame sampled at playback
    /// time `t` seconds — see [`Self::frame_index_at`] for the
    /// exact index math and the `None` cases (empty clip, invalid
    /// `fps`, non-finite `t`).
    #[must_use]
    pub fn frame_at(&self, t: f32) -> Option<[f32; 4]> {
        let index = self.frame_index_at(t)?;
        self.frames.get(index).copied()
    }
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
    /// Creates the renderer for the offscreen `TARGET_FORMAT`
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
    /// plus the shared `readback_texture` tail — the same tail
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

/// Per-draw PBR material parameters for [`PbrMeshDraw`] (a
/// function parameter at this layer; the editor/runtime hosts
/// derive them per draw from `dabi_asset_types::MaterialData`
/// (`base_color_factor`, `metallic_factor`, `roughness_factor`,
/// `base_color_texture`) — see `dabi_editor`/`dabi_runtime`'s
/// live-material-params helpers).
///
/// Validation at draw time (see `validate_pbr_material`): finite
/// `metallic`/`roughness` outside `0..=1` are **clamped** into
/// range at upload (documented decision — importers already
/// validate `base_color_factor` to `0..=1`, but future
/// metallic/roughness fields arrive unvalidated, and clamping is
/// the tolerant glTF-style behaviour); non-finite
/// metallic/roughness (or a non-finite `base_color_factor`
/// component) reject the whole draw batch with
/// [`RenderError::InvalidMesh`]. The shader additionally floors
/// roughness at `0.045` for GGX stability. `exposure` must be
/// finite and `>= 0.0` (`0.0` is allowed and renders black);
/// negative or non-finite exposure likewise rejects the batch.
/// [`Default`] is a white dielectric (`metallic 0.0`,
/// `roughness 1.0`) at unit exposure with no texture.
#[derive(Debug, Clone, Copy)]
pub struct PbrMaterial<'a> {
    /// Linear RGBA base-color factor: multiplies the sampled
    /// texel when a texture is used (see `texture`), and supplies
    /// the alpha otherwise (written as-is; blending is REPLACE).
    pub base_color_factor: [f32; 4],
    /// Metallic factor `0.0` (dielectric) ..= `1.0` (metal),
    /// clamped at upload when finite and out of range.
    pub metallic: f32,
    /// Roughness factor `0.0` (mirror-smooth) ..= `1.0` (fully
    /// rough), clamped at upload when finite and out of range
    /// (and floored at `0.045` in the shader).
    pub roughness: f32,
    /// Exposure multiplier applied to the linear lighting sum
    /// before ACES filmic tonemapping in the shader (`params.w`;
    /// see [`PBR_WGSL`]). Must be finite and `>= 0.0`: `1.0` is
    /// neutral, `0.0` renders black (`ACES(0) = 0`), larger values
    /// brighten with the ACES shoulder compressing highlights;
    /// negative or non-finite values reject the draw batch. This
    /// is per-material exposure in this slice, not a scene-global
    /// exposure. ([`Default`] gives `1.0`.)
    pub exposure: f32,
    /// Optional base-color texture (must have been created on the
    /// same device as the renderer). Sampled — multiplied into
    /// `base_color_factor`, sRGB-decoded on sample — only when
    /// `Some` **and** the drawn mesh `has_uvs()`; with no mesh UVs
    /// the factor alone shades the mesh (the zero-padded UV
    /// attribute exists but is not sampled), so a textured draw of
    /// a UV-less mesh renders exactly like the untextured one.
    pub texture: Option<&'a SpriteTexture>,
}

impl Default for PbrMaterial<'_> {
    /// White dielectric at unit exposure with no texture:
    /// `base_color_factor = [1.0, 1.0, 1.0, 1.0]`, `metallic = 0.0`,
    /// `roughness = 1.0`, `exposure = 1.0`, `texture = None`.
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            exposure: 1.0,
            texture: None,
        }
    }
}

/// Normal matrix for a model/world matrix: the inverse-transpose of
/// `model`, with only the upper 3x3 kept (embedded in a `Mat4` whose
/// translation column/row are the identity basis `(0, 0, 0, 1)` / row,
/// so `(normal_matrix * vec4(normal, 0)).xyz` in the shader is the
/// correct world-space normal direction).
///
/// Under non-uniform scale this differs from naively transforming the
/// normal by `model` itself: e.g. scale `(2, 1, 1)` maps the normal
/// `(1, 1, 0)/√2` to `(0.5, 1, 0)/√2`-proportional direction
/// `(0.354, 0.707, 0)` here, versus `(1.414, 0.707, 0)` for the naive
/// transform (unit-tested with those exact values).
///
/// Singular models (e.g. a zero scale axis, where `model` has no
/// inverse) fall back to [`Mat4::IDENTITY`], documented here and
/// unit-tested: normals then pass through untransformed instead of
/// poisoning the draw with infinities/NaNs from a singular inverse.
/// The same fallback applies when `model` or its inverse-transpose
/// contains a non-finite component.
#[must_use]
pub fn normal_matrix(model: &Mat4) -> Mat4 {
    let Some(inverse) = model.try_inverse() else {
        return Mat4::IDENTITY;
    };
    let transposed = inverse.transpose();
    let cols = transposed.to_cols_array();
    if cols.iter().any(|component| !component.is_finite()) {
        return Mat4::IDENTITY;
    }
    // Embed the upper 3x3: columns 0..2 keep their xyz (w = 0), the
    // translation column/row become the identity basis.
    Mat4::from_cols_array(&[
        cols[0], cols[1], cols[2], 0.0, //
        cols[4], cols[5], cols[6], 0.0, //
        cols[8], cols[9], cols[10], 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ])
}

/// One non-skinned mesh in a PBR batch ([`PbrRenderer::draw_meshes_pbr`]
/// / [`PbrRenderer::render_meshes_pbr_offscreen`]): the mesh and
/// every per-draw input the PBR shader needs. Skinned PBR is
/// deferred (documented limitation): there is deliberately no
/// skin field — skinned meshes keep using the lambert-lite
/// skinned pipeline.
#[derive(Debug, Clone, Copy)]
pub struct PbrMeshDraw<'a> {
    /// Mesh to draw (validated by `validate_pbr_draw`).
    pub mesh: &'a MeshData,
    /// Model-view-projection for this mesh (clip space).
    pub mvp: Mat4,
    /// Model/world matrix: transforms positions to world space for
    /// the view-direction computation (`model * position`).
    pub model: Mat4,
    /// Normal matrix: only the upper 3x3 is used in the shader, so
    /// supply the inverse-transpose of `model`'s rotation/scale
    /// (for a rigid `model` that is its rotation part, as a
    /// `mat4x4`); a zero-length transformed normal falls back to
    /// world `+Z` in the shader.
    pub normal_matrix: Mat4,
    /// World-space camera position (`xyz`); the shader computes
    /// `V = normalize(camera_position - world_pos)` per fragment.
    pub camera_position: [f32; 3],
    /// Per-draw material parameters.
    pub material: &'a PbrMaterial<'a>,
}

/// Metallic-roughness PBR renderer holding one PBR pipeline
/// (non-skinned v1; see [`PBR_WGSL`] for the lighting model and
/// its limitations: fixed lights, gradient-environment IBL v1
/// from the owned procedural sky, key-light-only shadows v1
/// (fixed `±8` m frustum around the origin, no cascades, no
/// normal maps; skinned draws are not part of this pipeline
/// and stay on the unshadowed lambert path); ACES
/// filmic tonemapping with per-material exposure applied).
///
/// The `wgpu` device/queue handles are cloned at construction
/// (like [`SpriteRenderer`]), so the originating handles may be
/// dropped afterwards; the pipeline is built once with checked
/// compilation + magenta fallback, while per draw the
/// vertex/index/uniform buffers and bind group are uploaded
/// fresh (the same v1 per-draw allocation pattern as the mesh
/// paths). An owned 1x1 white [`SpriteTexture`] is bound whenever
/// a draw has no material texture, so every bind group is valid
/// whether or not the shader samples a texture for that draw,
/// and the owned `EnvMap` gradient sky is bound on every draw
/// (scaled by the renderer-global intensity, see
/// [`Self::set_env_intensity`]). The owned `ShadowMap` and
/// depth-only shadow pipeline are likewise bound/recorded on
/// every batch (see [`Self::set_shadows_enabled`]).
pub struct PbrRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    pipeline: PbrPipeline,
    shadow_pipeline: ShadowPipeline,
    used_fallback_shader: bool,
    shader_diagnostics: ShaderDiagnostics,
    white_texture: SpriteTexture,
    env_map: EnvMap,
    shadow_map: ShadowMap,
    /// Cached [`light_view_proj`]`(SHADOW_EXTENT)` for the
    /// fixed rig (constant for the renderer's lifetime).
    light_mvp: Mat4,
    /// Renderer-global IBL intensity in a `Cell` because draws
    /// take `&self` (single-threaded draw calls are documented on
    /// [`Self::set_env_intensity`]).
    env_intensity: std::cell::Cell<f32>,
    /// Renderer-global shadow enable in a `Cell` (same reason
    /// as `env_intensity`); default `true`.
    shadows_enabled: std::cell::Cell<bool>,
    /// Renderer-global shadow intensity in a `Cell` (same
    /// reason); default `1.0`, clamped to `0..=1` at set time.
    shadow_intensity: std::cell::Cell<f32>,
}

impl PbrRenderer {
    /// Creates the renderer for the offscreen `TARGET_FORMAT`
    /// (`Rgba8UnormSrgb`) from raw `wgpu` handles (cloned). Use
    /// [`Self::new_for_format`] for a window surface format.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::new_for_format(device, queue, TARGET_FORMAT)
    }

    /// Creates the renderer and its PBR pipeline for target
    /// `format` (must match the views passed to
    /// [`Self::draw_meshes_pbr`]; a mismatch is a `wgpu` validation
    /// error at submit time, not a returned error). The pipeline
    /// comes from `build_pbr_pipeline_with_fallback` over the
    /// embedded [`PBR_WGSL`]; if it ever failed validation the
    /// magenta [`PBR_FALLBACK_WGSL`] pipeline would be used and
    /// observable via [`Self::fallback_active`] /
    /// [`Self::diagnostics`]. Also creates the owned 1x1 white
    /// fallback texture bound for texture-less draws, the
    /// owned procedural gradient `EnvMap` sky (with the default
    /// IBL intensity `1.0`, see [`Self::set_env_intensity`]), and
    /// the owned `ShadowMap` + depth-only shadow pipeline
    /// (shadows default on at intensity `1.0`, see
    /// [`Self::set_shadows_enabled`]; shadow-shader diagnostics
    /// are merged into [`Self::diagnostics`]).
    ///
    /// # Panics
    ///
    /// Panics only if creating the constant 1x1 white fallback
    /// texture fails its own validation, which constant valid
    /// inputs (`1x1`, exactly 4 RGBA bytes) make unreachable.
    #[must_use]
    pub fn new_for_format(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        let device = device.clone();
        let queue = queue.clone();
        let (pipeline, mut shader_diagnostics, used_fallback_shader) =
            build_pbr_pipeline_with_fallback(&device, format, PBR_WGSL);
        let (shadow_pipeline, shadow_diagnostics) =
            create_shadow_pipeline_from(&device, SHADOW_WGSL);
        shader_diagnostics.errors.extend(shadow_diagnostics.errors);
        shader_diagnostics
            .warnings
            .extend(shadow_diagnostics.warnings);
        // Constant 1x1 white inputs: `from_rgba8` cannot reject
        // these (non-zero dims, exact RGBA length), so this expect
        // is unreachable barring a bug in that validation itself.
        let white_texture = SpriteTexture::from_rgba8(&device, &queue, 1, 1, &[255, 255, 255, 255])
            .expect("constant 1x1 white texture inputs are valid");
        let env_map = create_env_map(&device, &queue);
        let shadow_map = create_shadow_map(&device);
        Self {
            device,
            queue,
            format,
            pipeline,
            shadow_pipeline,
            used_fallback_shader,
            shader_diagnostics,
            white_texture,
            env_map,
            shadow_map,
            light_mvp: light_view_proj(SHADOW_EXTENT),
            env_intensity: std::cell::Cell::new(1.0),
            shadows_enabled: std::cell::Cell::new(true),
            shadow_intensity: std::cell::Cell::new(1.0),
        }
    }

    /// Sets the renderer-global gradient-environment IBL
    /// intensity (`env_params.x` in every draw's uniforms;
    /// `1.0` neutral, `0.0` disables IBL entirely and restores
    /// the pre-IBL direct-lighting look, larger values brighten
    /// the ambient/reflected term before tonemapping). This is a
    /// renderer-global v1 control, not per-material.
    ///
    /// Only finite values `>= 0.0` are accepted: a negative or
    /// non-finite (`NaN`, infinite) value is **ignored** and the
    /// previous intensity is kept (see [`Self::env_intensity`]).
    ///
    /// Takes `&mut self` even though the value lives in a `Cell`
    /// (draws take `&self`): the `&mut` receiver documents and
    /// enforces that intensity changes are not raced against
    /// in-flight `&self` draws on another thread — draw calls are
    /// single-threaded in this slice.
    pub fn set_env_intensity(&mut self, value: f32) {
        if value.is_finite() && value >= 0.0 {
            self.env_intensity.set(value);
        }
    }

    /// The current renderer-global IBL intensity (see
    /// [`Self::set_env_intensity`]; always finite and `>= 0.0`).
    #[must_use]
    pub fn env_intensity(&self) -> f32 {
        self.env_intensity.get()
    }

    /// Enables or disables key-light shadow mapping for every
    /// draw (`shadow_params.x`). Enabled (the default) records
    /// the depth-only shadow pass before each colour pass and
    /// PCF-shadows the key light; disabled skips the shadow
    /// pass entirely and reproduces the pre-shadow look
    /// exactly. Takes `&mut self` for the same reason as
    /// [`Self::set_env_intensity`].
    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        self.shadows_enabled.set(enabled);
    }

    /// Whether key-light shadows are enabled (see
    /// [`Self::set_shadows_enabled`]; default `true`).
    #[must_use]
    pub fn shadows_enabled(&self) -> bool {
        self.shadows_enabled.get()
    }

    /// Sets the renderer-global shadow intensity
    /// (`shadow_params.y`; `1.0` full shadow, `0.0` no shadow
    /// effect, in between blends the key light between its
    /// shadowed and lit values). This is a renderer-global v1
    /// control, not per-material. Finite values are clamped
    /// to `0..=1`; a non-finite value is **ignored** and the
    /// previous intensity is kept (see
    /// [`Self::shadow_intensity`]). Takes `&mut self` for the
    /// same reason as [`Self::set_env_intensity`].
    pub fn set_shadow_intensity(&mut self, value: f32) {
        if value.is_finite() {
            self.shadow_intensity.set(value.clamp(0.0, 1.0));
        }
    }

    /// The current renderer-global shadow intensity (see
    /// [`Self::set_shadow_intensity`]; always in `0..=1`).
    #[must_use]
    pub fn shadow_intensity(&self) -> f32 {
        self.shadow_intensity.get()
    }

    /// `true` when this renderer's pipeline is the magenta
    /// fallback because the real PBR shader failed validation at
    /// creation time.
    #[must_use]
    pub fn fallback_active(&self) -> bool {
        self.used_fallback_shader
    }

    /// Alias of [`Self::fallback_active`] (the mesh renderers'
    /// accessor name).
    #[must_use]
    pub fn shader_fallback_active(&self) -> bool {
        self.fallback_active()
    }

    /// Diagnostics from compiling this renderer's PBR shader.
    /// Never hidden by fallback: when magenta is active these
    /// carry the candidate's errors/warnings.
    #[must_use]
    pub fn diagnostics(&self) -> &ShaderDiagnostics {
        &self.shader_diagnostics
    }

    /// Alias of [`Self::diagnostics`] (the mesh renderers'
    /// accessor name).
    #[must_use]
    pub fn shader_diagnostics(&self) -> &ShaderDiagnostics {
        self.diagnostics()
    }

    /// The render-target format this renderer's pipeline was
    /// built for.
    #[must_use]
    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Uploads the buffers/bind group for one already-validated
    /// draw (shared tail of the batch recording loop).
    fn prepare_one(
        &self,
        draw: &PbrMeshDraw<'_>,
        vertices: &[PbrVertex],
    ) -> Result<DrawData, RenderError> {
        // `draw` passed `validate_pbr_draw` before recording, so
        // the material re-validation here (pure, cheap) stages the
        // clamped factors for upload and cannot fail in practice;
        // its error is still propagated rather than unwrapped.
        let (metallic, roughness, exposure) = validate_pbr_material(draw.material)?;
        let uniforms = build_pbr_uniforms(
            draw,
            metallic,
            roughness,
            exposure,
            self.env_intensity(),
            self.light_mvp,
            self.shadows_enabled(),
            self.shadow_intensity(),
        );
        let texture = draw.material.texture.unwrap_or(&self.white_texture);
        prepare_pbr_draw(
            &self.device,
            &self.queue,
            &self.pipeline.bind_group_layout,
            vertices,
            &draw.mesh.indices,
            &uniforms,
            texture,
            &self.env_map,
            &self.shadow_map,
        )
    }

    /// Records the depth-only shadow pass for an
    /// already-validated batch into `encoder`: clears the
    /// owned shadow map to depth `1.0` (fully lit), then draws
    /// every non-empty draw with the shadow pipeline (per-draw
    /// `{light_mvp, model}` uniforms). PBR draws are unskinned
    /// by construction (`PbrMeshDraw` has no skin field), so
    /// the depth pass needs no skinning; skinned meshes stay
    /// on the lambert path and never enter either PBR pass.
    fn record_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draws: &[PbrMeshDraw<'_>],
    ) -> Result<(), RenderError> {
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi pbr shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for draw in draws {
                if draw.mesh.positions.is_empty() || draw.mesh.indices.is_empty() {
                    continue;
                }
                let vertices = build_pbr_vertices(draw.mesh)?;
                let data = prepare_shadow_draw(
                    &self.device,
                    &self.queue,
                    &self.shadow_pipeline.bind_group_layout,
                    &vertices,
                    &draw.mesh.indices,
                    self.light_mvp,
                    draw.model,
                )?;
                pass.set_pipeline(&self.shadow_pipeline.pipeline);
                pass.set_bind_group(0, &data.bind_group, &[]);
                pass.set_vertex_buffer(0, data.vertex_buffer.slice(..));
                pass.set_index_buffer(data.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..data.index_count, 0, 0..1);
            }
        }
        Ok(())
    }

    /// Records a batch of [`PbrMeshDraw`]s into the caller-supplied
    /// `encoder` for the target `view` (does not submit): when
    /// shadows are enabled, the depth-only shadow pass
    /// (`record_shadow_pass`) is recorded first, then
    /// the colour pass below.
    ///
    /// The single colour pass begins with `LoadOp::Clear(CLEAR_COLOR)` /
    /// `StoreOp::Store`; each draw then uploads its
    /// vertex/index/uniform buffers + bind group and draws indexed,
    /// in slice order (no depth buffer, so later draws win where
    /// they overlap — painter's order, as in the mesh/sprite
    /// batches). An **empty** `draws` slice (or a draw whose mesh
    /// has no indices) still records the clear pass / skips only
    /// that draw. Every draw is validated on the CPU before
    /// anything is recorded (`validate_pbr_draw`: mesh, UVs,
    /// material — finite metallic/roughness clamped to `0..=1`,
    /// non-finite rejected; exposure finite and `>= 0.0` required
    /// — and finite matrices/camera), so an invalid draw anywhere
    /// in the batch returns `Err` with the encoder untouched.
    ///
    /// * `view`'s format must equal [`Self::target_format`], and
    ///   every material texture must have been created on the same
    ///   device as this renderer.
    /// * Cost: pipeline reused; buffers/bind group per draw (v1).
    pub fn draw_meshes_pbr(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        draws: &[PbrMeshDraw<'_>],
    ) -> Result<(), RenderError> {
        for draw in draws {
            validate_pbr_draw(draw)?;
        }
        if self.shadows_enabled()
            && draws
                .iter()
                .any(|draw| !draw.mesh.positions.is_empty() && !draw.mesh.indices.is_empty())
        {
            self.record_shadow_pass(encoder, draws)?;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi pbr batch pass"),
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
                if draw.mesh.positions.is_empty() || draw.mesh.indices.is_empty() {
                    // Clear-only / skipped draw (as in `render_mesh`).
                    continue;
                }
                // Validated above, so this rebuild cannot fail on
                // mesh/UV grounds; the error is propagated, not
                // unwrapped, regardless.
                let vertices = build_pbr_vertices(draw.mesh)?;
                let data = self.prepare_one(draw, &vertices)?;
                pass.set_pipeline(&self.pipeline.pipeline);
                pass.set_bind_group(0, &data.bind_group, &[]);
                pass.set_vertex_buffer(0, data.vertex_buffer.slice(..));
                pass.set_index_buffer(data.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..data.index_count, 0, 0..1);
            }
        }
        Ok(())
    }

    /// Renders a batch of [`PbrMeshDraw`]s offscreen in one pass
    /// and reads the result back on the CPU (synchronous
    /// convenience over [`Self::draw_meshes_pbr`] plus the shared
    /// `readback_texture` tail — the same tail `render_mesh` and
    /// the sprite paths use).
    ///
    /// `width`/`height` are target pixels (validated as in
    /// `render_mesh`: non-zero and within device limits, else
    /// [`RenderError::InvalidSize`]). The offscreen target uses
    /// this renderer's [`Self::target_format`]; readback assumes a
    /// 4-byte-per-pixel format like the default `Rgba8UnormSrgb`.
    /// An empty `draws` slice yields a pure [`CLEAR_COLOR`] image
    /// (the clear-only pass still records). Per-draw validation is
    /// [`Self::draw_meshes_pbr`]'s, applied before any recording.
    pub fn render_meshes_pbr_offscreen(
        &self,
        draws: &[PbrMeshDraw<'_>],
        width: u32,
        height: u32,
    ) -> Result<RenderedImage, RenderError> {
        validate_image_size(&self.device, width, height)?;

        let output = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi pbr offscreen target"),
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
                label: Some("dabi pbr offscreen encoder"),
            });
        self.draw_meshes_pbr(&mut encoder, &view, draws)?;

        readback_texture(&self.device, &self.queue, encoder, &output, width, height)
    }

    /// Renders a batch of [`PbrMeshDraw`]s into a freshly created GPU
    /// texture and returns that texture (no CPU readback):
    /// [`OffscreenRenderer::render_meshes_texture`]'s PBR counterpart
    /// for [`PbrRenderer`], used by hosts that display the result as
    /// an image (the editor viewport texture) instead of reading
    /// pixels back. The texture uses this renderer's
    /// [`Self::target_format`] (offscreen `TARGET_FORMAT` for
    /// [`Self::new`], the surface format for
    /// [`Self::new_for_format`]) with
    /// `RENDER_ATTACHMENT | TEXTURE_BINDING` usage, and the draws go
    /// through [`Self::draw_meshes_pbr`] in one submitted pass. An
    /// empty batch produces a pure clear-colour texture.
    ///
    /// `width`/`height` are validated exactly as in
    /// [`Self::render_meshes_pbr_offscreen`] (non-zero and within
    /// device limits, else [`RenderError::InvalidSize`] before any
    /// texture is created). Per-draw validation is
    /// [`Self::draw_meshes_pbr`]'s, applied before any recording;
    /// on error no texture is returned (the created target is
    /// simply dropped).
    pub fn render_meshes_pbr_texture(
        &self,
        draws: &[PbrMeshDraw<'_>],
        width: u32,
        height: u32,
    ) -> Result<wgpu::Texture, RenderError> {
        validate_image_size(&self.device, width, height)?;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi pbr viewport texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dabi pbr viewport encoder"),
            });
        self.draw_meshes_pbr(&mut encoder, &view, draws)?;
        self.queue.submit(std::iter::once(encoder.finish()));

        Ok(texture)
    }
}

// ===========================================================================
// Clustered Forward+ lighting (v1)
// ===========================================================================

/// Maximum number of point lights accepted by the clustered Forward+
/// path. The GPU `light_data` storage buffer holds two `vec4<f32>`
/// per light and is always padded to this many entries (2048 bytes =
/// 64 * 2 * 16).
pub const MAX_CLUSTERED_POINT_LIGHTS: usize = 64;

/// Near plane (metres) of the fixed clustered logarithmic depth
/// range. Clustering spans [`CLUSTER_NEAR`]..[`CLUSTER_FAR`]. The
/// clustered path expects a standard perspective `view_proj` (as
/// produced by `dabi_math::perspective_rh`) whose clip-space `w`
/// equals view-forward depth (`w = -z_view`): the CPU builder reads
/// corner `w`s and the vertex shader forwards `clip.w` as the
/// fragment's view depth.
pub const CLUSTER_NEAR: f32 = 0.1;
/// Far plane (metres) of the fixed clustered logarithmic depth range.
pub const CLUSTER_FAR: f32 = 100.0;
/// Default number of screen tiles along X for [`ClusterConfig`].
pub const DEFAULT_CLUSTER_TILES_X: u32 = 16;
/// Default number of screen tiles along Y for [`ClusterConfig`].
pub const DEFAULT_CLUSTER_TILES_Y: u32 = 9;
/// Default number of logarithmic depth slices for [`ClusterConfig`].
pub const DEFAULT_CLUSTER_SLICES_Z: u32 = 24;
/// Largest accepted value of any [`ClusterConfig`] axis.
pub const MAX_CLUSTER_AXIS: u32 = 256;
/// Largest accepted total cluster count
/// (`tiles_x * tiles_y * slices_z`).
pub const MAX_CLUSTER_CLUSTERS: u32 = 1 << 20;
/// Maximum number of light references a [`ClusteredLightGrid`] may
/// contain; exceeding it makes [`build_clusters`] return
/// [`RenderError::ClusterOverflow`] instead of truncating.
pub const MAX_CLUSTER_LIGHT_REFS: usize = 1 << 20;
/// Fixed metallic factor of the clustered Forward+ helper material.
pub const CLUSTERED_PBR_METALLIC: f32 = 0.0;
/// Fixed roughness factor of the clustered Forward+ helper material.
pub const CLUSTERED_PBR_ROUGHNESS: f32 = 0.9;
/// Fixed exposure multiplier of the clustered Forward+ helper material.
pub const CLUSTERED_PBR_EXPOSURE: f32 = 1.0;

/// One radius-bounded point light for the clustered Forward+ path.
///
/// Range is bounded by `radius`: the shader uses linear-squared
/// falloff `clamp(1 - (d / radius)^2, 0, 1)^2`, so the light
/// contributes zero at distance `>= radius` (no infinite tail).
/// Validation ([`Self::validate`]) rejects non-finite fields, a
/// non-positive/non-finite radius, negative colour components and a
/// negative intensity with [`RenderError::InvalidLights`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLight {
    /// World-space position (metres, right-handed Y-up, `-Z` forward).
    pub position: [f32; 3],
    /// Influence radius in metres; must be finite and `> 0.0`.
    pub radius: f32,
    /// Linear RGB colour; each component must be finite and
    /// non-negative (values above `1.0` are allowed).
    pub color: [f32; 3],
    /// Radiant intensity multiplier; must be finite and
    /// non-negative. The shader multiplies `color * intensity`
    /// before attenuation.
    pub intensity: f32,
}

impl PointLight {
    /// Validates this light's fields, returning
    /// [`RenderError::InvalidLights`] for non-finite position,
    /// colour or intensity, a non-finite or non-positive radius,
    /// negative colour components, or a negative intensity.
    pub fn validate(&self) -> Result<(), RenderError> {
        if self.position.iter().any(|c| !c.is_finite()) {
            return Err(RenderError::InvalidLights(
                "point light position must be finite",
            ));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(RenderError::InvalidLights(
                "point light radius must be finite and positive",
            ));
        }
        if self.color.iter().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(RenderError::InvalidLights(
                "point light color must be finite and non-negative",
            ));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(RenderError::InvalidLights(
                "point light intensity must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Validates a point-light slice for the clustered Forward+ path:
/// at most [`MAX_CLUSTERED_POINT_LIGHTS`] entries and every light
/// passes [`PointLight::validate`]. Any failure returns
/// [`RenderError::InvalidLights`].
pub fn validate_point_lights(lights: &[PointLight]) -> Result<(), RenderError> {
    if lights.len() > MAX_CLUSTERED_POINT_LIGHTS {
        return Err(RenderError::InvalidLights(
            "at most 64 point lights are supported",
        ));
    }
    for light in lights {
        light.validate()?;
    }
    Ok(())
}

/// GPU-ready point light: exactly 32 bytes, matching two
/// `vec4<f32>` entries in the WGSL `light_data` storage array:
/// `light_data[2 * i] = (position.xyz, radius)` and
/// `light_data[2 * i + 1] = (color.rgb, intensity)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPointLight {
    /// World-space position `xyz`.
    pub position: [f32; 3],
    /// Influence radius in metres (`light_data[2*i].w`).
    pub radius: f32,
    /// Linear RGB colour (`light_data[2*i+1].xyz`).
    pub color: [f32; 3],
    /// Intensity multiplier (`light_data[2*i+1].w`).
    pub intensity: f32,
}

const _: () = assert!(core::mem::size_of::<GpuPointLight>() == 32);

impl From<PointLight> for GpuPointLight {
    fn from(light: PointLight) -> Self {
        Self {
            position: light.position,
            radius: light.radius,
            color: light.color,
            intensity: light.intensity,
        }
    }
}

/// Cluster grid dimensions for the clustered Forward+ builder and
/// shader: screen tiles in X/Y and logarithmic depth slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterConfig {
    /// Number of screen-space tiles along X (`1..=MAX_CLUSTER_AXIS`).
    pub tiles_x: u32,
    /// Number of screen-space tiles along Y (`1..=MAX_CLUSTER_AXIS`).
    pub tiles_y: u32,
    /// Number of logarithmic view-depth slices (`1..=MAX_CLUSTER_AXIS`).
    pub slices_z: u32,
}

impl ClusterConfig {
    /// Default `16 x 9` screen tiles with `24` logarithmic depth
    /// slices (`16 * 9 * 24 = 3456` clusters).
    pub const DEFAULT: Self = Self {
        tiles_x: DEFAULT_CLUSTER_TILES_X,
        tiles_y: DEFAULT_CLUSTER_TILES_Y,
        slices_z: DEFAULT_CLUSTER_SLICES_Z,
    };

    /// Validates the grid: every axis must be in
    /// `1..=MAX_CLUSTER_AXIS` and `tiles_x * tiles_y * slices_z`
    /// must not exceed `MAX_CLUSTER_CLUSTERS`. Returns the total
    /// cluster count on success; invalid grids return
    /// [`RenderError::InvalidClusterConfig`].
    pub fn validate(&self) -> Result<u32, RenderError> {
        if self.tiles_x == 0 || self.tiles_y == 0 || self.slices_z == 0 {
            return Err(RenderError::InvalidClusterConfig(
                "cluster grid dimensions must be non-zero",
            ));
        }
        if self.tiles_x > MAX_CLUSTER_AXIS
            || self.tiles_y > MAX_CLUSTER_AXIS
            || self.slices_z > MAX_CLUSTER_AXIS
        {
            return Err(RenderError::InvalidClusterConfig(
                "cluster grid dimension exceeds MAX_CLUSTER_AXIS (256)",
            ));
        }
        let count = self
            .tiles_x
            .checked_mul(self.tiles_y)
            .and_then(|n| n.checked_mul(self.slices_z));
        match count {
            Some(count) if count <= MAX_CLUSTER_CLUSTERS => Ok(count),
            _ => Err(RenderError::InvalidClusterConfig(
                "cluster grid exceeds MAX_CLUSTER_CLUSTERS (1048576)",
            )),
        }
    }
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Conservative cluster-coordinate range for one point light:
/// inclusive tile X/Y ranges and inclusive logarithmic depth-slice
/// range. Produced by the private per-light projection helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClusterTileRange {
    tile_x_min: u32,
    tile_x_max: u32,
    tile_y_min: u32,
    tile_y_max: u32,
    slice_min: u32,
    slice_max: u32,
}

/// One per-cluster light-reference range: `count` global light
/// indices starting at `offset` in [`ClusteredLightGrid::light_indices`].
/// `#[repr(C)]` + `Pod` so the slice uploads directly as WGSL
/// `array<vec2<u32>>` (8-byte stride).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterRefRange {
    /// Start index into [`ClusteredLightGrid::light_indices`].
    pub offset: u32,
    /// Number of light indices for this cluster (`0` = unlit).
    pub count: u32,
}

const _: () = assert!(core::mem::size_of::<ClusterRefRange>() == 8);

/// Flat header of a [`ClusteredLightGrid`]: grid dimensions, target
/// extent, fixed depth range, and the precomputed logarithmic slice
/// constants shared with the WGSL shader.
///
/// Formula (identical in [`ClusteredGridHeader::slice_for_depth`]
/// and `CLUSTERED_PBR_WGSL`): with
/// `slice_scale = slices_z / ln(far / near)` and
/// `slice_bias = -slice_scale * ln(near)`, the slice of a view depth
/// `d` is
/// `clamp(floor(ln(clamp(d, near, far)) * slice_scale + slice_bias), 0, slices_z - 1)`.
/// Screen tile indices are
/// `clamp(floor((ndc * 0.5 + 0.5) * tiles), 0, tiles - 1)` for X and
/// Y (Y up), so the shader computes the same from pixel coordinates
/// as `floor(pixel.x * tiles_x / width)` and
/// `floor((height - pixel.y) * tiles_y / height)` (flipping the
/// top-down framebuffer row). Cluster index is
/// `(slice * tiles_y + tile_y) * tiles_x + tile_x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusteredGridHeader {
    /// Screen tiles along X.
    pub tiles_x: u32,
    /// Screen tiles along Y (index 0 is the bottom NDC `y = -1` row).
    pub tiles_y: u32,
    /// Logarithmic depth slices along view depth.
    pub slices_z: u32,
    /// Target width in pixels (fragment tile mapping uses
    /// `floor(pixel.x * tiles_x / width)`).
    pub width: u32,
    /// Target height in pixels (fragment tile mapping uses
    /// `floor((height - pixel.y) * tiles_y / height)`).
    pub height: u32,
    /// Near depth of the clustering domain ([`CLUSTER_NEAR`]).
    pub near: f32,
    /// Far depth of the clustering domain ([`CLUSTER_FAR`]).
    pub far: f32,
    /// `slices_z / ln(far / near)`.
    pub slice_scale: f32,
    /// `-slice_scale * ln(near)`.
    pub slice_bias: f32,
    /// World-space camera position recorded from the builder input.
    pub camera_pos: [f32; 3],
}

impl ClusteredGridHeader {
    /// Screen tile `(tile_x, tile_y)` containing viewport NDC
    /// `(ndc_x, ndc_y)` (NDC x/y in `-1..=1`, Y up):
    /// `floor((ndc * 0.5 + 0.5) * tiles)` clamped to `0..tiles - 1`.
    /// Matches the WGSL tile lookup at pixel centres, where
    /// `ndc.x = (pixel.x / width) * 2 - 1` gives
    /// `floor(pixel.x * tiles_x / width)` and
    /// `ndc.y = 1 - (pixel.y / height) * 2` gives
    /// `floor((height - pixel.y) * tiles_y / height)`.
    #[must_use]
    pub fn tile_for_ndc(&self, ndc_x: f32, ndc_y: f32) -> (u32, u32) {
        let tile_x = tile_from_unit_coord(ndc_x * 0.5 + 0.5, self.tiles_x);
        let tile_y = tile_from_unit_coord(ndc_y * 0.5 + 0.5, self.tiles_y);
        (tile_x, tile_y)
    }

    /// Logarithmic depth slice containing view-linear `depth`:
    /// `clamp(floor(ln(clamp(depth, near, far)) * slice_scale + slice_bias), 0, slices_z - 1)`.
    /// Matches the WGSL slice formula exactly (documented in the
    /// struct docs). Degenerate manually constructed headers
    /// (`slices_z == 0` or invalid near/far constants) return `0`.
    #[must_use]
    pub fn slice_for_depth(&self, depth: f32) -> u32 {
        if self.slices_z == 0 {
            return 0;
        }
        if !self.near.is_finite()
            || !self.far.is_finite()
            || self.near <= 0.0
            || self.far <= self.near
        {
            return 0;
        }
        let clamped = depth.clamp(self.near, self.far).max(self.near);
        let ideal = (clamped.ln() * self.slice_scale + self.slice_bias).floor();
        // f32::max with NaN yields the non-NaN `near`; clamp to
        // `0..=slices_z - 1` before the integer conversion.
        let last = u32_to_f32(self.slices_z.saturating_sub(1));
        f32_to_u32_clamped(ideal.max(0.0).min(last))
    }

    /// Cluster index for `(tile_x, tile_y, slice)`:
    /// `(slice * tiles_y + tile_y) * tiles_x + tile_x`, or `None`
    /// when any coordinate is out of bounds.
    #[must_use]
    pub fn cluster_index(&self, tile_x: u32, tile_y: u32, slice: u32) -> Option<usize> {
        if tile_x >= self.tiles_x || tile_y >= self.tiles_y || slice >= self.slices_z {
            return None;
        }
        let grid_x = usize::try_from(self.tiles_x).ok()?;
        let grid_y = usize::try_from(self.tiles_y).ok()?;
        let tx = usize::try_from(tile_x).ok()?;
        let ty = usize::try_from(tile_y).ok()?;
        let sz = usize::try_from(slice).ok()?;
        sz.checked_mul(grid_y)?
            .checked_add(ty)?
            .checked_mul(grid_x)?
            .checked_add(tx)
    }
}

/// Flat, POD-friendly clustered light grid returned by
/// [`build_clusters`] and consumed by
/// [`render_clustered_pbr_offscreen`]. All fields are deterministic
/// functions of the builder inputs (fixed corner/light loop order,
/// no hash-map iteration, light indices ascending within every
/// cluster).
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteredLightGrid {
    /// Grid header and shared log-slice constants.
    pub header: ClusteredGridHeader,
    /// One `(offset, count)` range per cluster in slice-major
    /// cluster-index order; uploaded as `array<vec2<u32>>`
    /// (`cluster_meta`, 8 bytes per cluster).
    pub clusters: Vec<ClusterRefRange>,
    /// Concatenated global light indices (into [`Self::light_data`]
    /// and the input `lights` slice), ascending within each cluster;
    /// uploaded as `array<u32>` (`light_indices`).
    pub light_indices: Vec<u32>,
    /// One 32-byte [`GpuPointLight`] per input light in input order;
    /// the GPU helper pads this to
    /// [`MAX_CLUSTERED_POINT_LIGHTS`] entries before upload.
    pub light_data: Vec<GpuPointLight>,
}

/// Debug/statistics summary returned by
/// [`ClusteredLightGrid::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClusteredGridStats {
    /// Total number of clusters in the grid (`tiles_x * tiles_y * slices_z`).
    pub cluster_count: usize,
    /// Total number of light references across all clusters
    /// (`light_indices.len()`).
    pub total_references: usize,
    /// Largest reference count in any single cluster (`0` when there
    /// are no references).
    pub max_references_per_cluster: u32,
    /// Number of input lights referenced by no cluster (culled as
    /// outside the depth range or frustum tiles).
    pub lights_culled: u32,
}

impl ClusteredLightGrid {
    /// Computes the debug summary: cluster count, total references,
    /// maximum references in any cluster, and number of culled
    /// (unreferenced) input lights.
    #[must_use]
    pub fn stats(&self) -> ClusteredGridStats {
        let max_references_per_cluster = self
            .clusters
            .iter()
            .map(|cluster| cluster.count)
            .max()
            .unwrap_or(0);
        let mut referenced = vec![false; self.light_data.len()];
        for &light_index in &self.light_indices {
            if let Ok(index) = usize::try_from(light_index)
                && let Some(slot) = referenced.get_mut(index)
            {
                *slot = true;
            }
        }
        let culled = referenced.iter().filter(|&&hit| !hit).count();
        let lights_culled = u32::try_from(culled).unwrap_or(u32::MAX);
        ClusteredGridStats {
            cluster_count: self.clusters.len(),
            total_references: self.light_indices.len(),
            max_references_per_cluster,
            lights_culled,
        }
    }

    /// Light indices referenced by cluster `(tile_x, tile_y, slice)`
    /// in ascending order, or `None` when the coordinate is out of
    /// bounds or the stored range is malformed.
    #[must_use]
    pub fn cluster_light_indices(&self, tile_x: u32, tile_y: u32, slice: u32) -> Option<&[u32]> {
        let cluster_index = self.header.cluster_index(tile_x, tile_y, slice)?;
        let range = *self.clusters.get(cluster_index)?;
        let start = usize::try_from(range.offset).ok()?;
        let count = usize::try_from(range.count).ok()?;
        let end = start.checked_add(count)?;
        self.light_indices.get(start..end)
    }
}

/// `u32 -> f32` helper for the small cluster axes/device extents
/// used by the clustered path (values here are `<= MAX_CLUSTER_AXIS`
/// or within the device texture limit, well below `2^24`, so the
/// conversion is exact).
#[allow(clippy::cast_precision_loss)]
fn u32_to_f32(value: u32) -> f32 {
    value as f32
}

/// Saturating `f64 -> u32` conversion for values already clamped
/// into a finite non-negative `u32` range by the caller.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_u32_clamped(value: f64) -> u32 {
    value as u32
}

/// Saturating `f32 -> u32` conversion for values already clamped
/// into a finite non-negative `u32` range by the caller.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f32_to_u32_clamped(value: f32) -> u32 {
    value as u32
}

/// `f64 -> f32` conversion for depth values already clamped into the
/// cluster near/far range (`0.1..=100.0`), where only precision is
/// reduced.
#[allow(clippy::cast_possible_truncation)]
fn depth_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Maps a unit-screen coordinate `u in 0..=1` (NDC mapped to
/// `[0, 1]`) to a tile index in `0..tiles - 1`:
/// `clamp(floor(u * tiles), 0, tiles - 1)`.
fn tile_from_unit_coord(u: f32, tiles: u32) -> u32 {
    if tiles == 0 {
        return 0;
    }
    let last = u32_to_f32(tiles.saturating_sub(1));
    let ideal = (u * u32_to_f32(tiles)).floor();
    f32_to_u32_clamped(ideal.clamp(0.0, last))
}

/// Maps an NDC coordinate in the conservative `f64` projection to a
/// tile index in `0..tiles - 1` using the same formula as
/// [`ClusteredGridHeader::tile_for_ndc`].
fn ndc_to_tile(ndc: f64, tiles: u32) -> u32 {
    if tiles == 0 {
        return 0;
    }
    let last = f64::from(tiles.saturating_sub(1));
    let ideal = ((ndc * 0.5 + 0.5) * f64::from(tiles)).floor();
    f64_to_u32_clamped(ideal.clamp(0.0, last))
}

/// Computes the conservative cluster tile/slice range for one point
/// light from the 8 corners of its world-space bounding cube (centre
/// +/- radius on each axis), transformed by `view_proj` in `f64`.
///
/// * Depth range: `clip.w` of the corners bounds the light's
///   view-forward depth range under the standard perspective
///   convention (`w = -z_view`; linear in world position, so its
///   extrema over the bounding cube are corner values).
/// * XY tile range: for corners with `w > 0`, NDC `(x/w, y/w)`
///   extrema over the cube are corner values (fractional-linear
///   extrema over a polytope with positive denominator); if any
///   corner has `w <= 0` the cube crosses the camera/near plane and
///   the tile range conservatively spans every screen tile.
/// * Culled (`None`) when entirely behind/outside the near/far
///   domain or entirely outside the NDC X/Y frustum.
#[allow(clippy::similar_names)]
fn light_cluster_range(
    light: &PointLight,
    view_proj: &Mat4,
    header: &ClusteredGridHeader,
) -> Option<ClusterTileRange> {
    let columns = view_proj.to_cols_array().map(f64::from);
    let center_x = f64::from(light.position[0]);
    let center_y = f64::from(light.position[1]);
    let center_z = f64::from(light.position[2]);
    let radius = f64::from(light.radius);

    let mut min_ndc_x = f64::INFINITY;
    let mut max_ndc_x = f64::NEG_INFINITY;
    let mut min_ndc_y = f64::INFINITY;
    let mut max_ndc_y = f64::NEG_INFINITY;
    let mut min_w = f64::INFINITY;
    let mut max_w = f64::NEG_INFINITY;
    let mut crosses_camera_plane = false;
    for sx in [-1.0_f64, 1.0] {
        for sy in [-1.0_f64, 1.0] {
            for sz in [-1.0_f64, 1.0] {
                let px = center_x + sx * radius;
                let py = center_y + sy * radius;
                let pz = center_z + sz * radius;
                let clip_x = columns[0] * px + columns[4] * py + columns[8] * pz + columns[12];
                let clip_y = columns[1] * px + columns[5] * py + columns[9] * pz + columns[13];
                let clip_w = columns[3] * px + columns[7] * py + columns[11] * pz + columns[15];
                min_w = min_w.min(clip_w);
                max_w = max_w.max(clip_w);
                if clip_w > 0.0 {
                    let ndc_x = clip_x / clip_w;
                    let ndc_y = clip_y / clip_w;
                    min_ndc_x = min_ndc_x.min(ndc_x);
                    max_ndc_x = max_ndc_x.max(ndc_x);
                    min_ndc_y = min_ndc_y.min(ndc_y);
                    max_ndc_y = max_ndc_y.max(ndc_y);
                } else {
                    crosses_camera_plane = true;
                }
            }
        }
    }

    let near = f64::from(header.near);
    let far = f64::from(header.far);
    if !min_w.is_finite() || !max_w.is_finite() || max_w < near || min_w > far {
        // Entirely behind/closer than near, or beyond far.
        return None;
    }

    let (tile_x_min, tile_x_max, tile_y_min, tile_y_max) = if crosses_camera_plane {
        (
            0,
            header.tiles_x.saturating_sub(1),
            0,
            header.tiles_y.saturating_sub(1),
        )
    } else {
        if min_ndc_x > 1.0 || max_ndc_x < -1.0 || min_ndc_y > 1.0 || max_ndc_y < -1.0 {
            // Entirely outside the NDC frustum on at least one axis.
            return None;
        }
        (
            ndc_to_tile(min_ndc_x, header.tiles_x),
            ndc_to_tile(max_ndc_x, header.tiles_x),
            ndc_to_tile(min_ndc_y, header.tiles_y),
            ndc_to_tile(max_ndc_y, header.tiles_y),
        )
    };

    let depth_min = depth_f64_to_f32(min_w.clamp(near, far));
    let depth_max = depth_f64_to_f32(max_w.clamp(near, far));
    let slice_min = header.slice_for_depth(depth_min);
    let slice_max = header.slice_for_depth(depth_max);
    Some(ClusterTileRange {
        tile_x_min,
        tile_x_max,
        tile_y_min,
        tile_y_max,
        slice_min,
        slice_max,
    })
}

/// Builds the clustered Forward+ light grid on the CPU (pure,
/// deterministic, headless-testable).
///
/// Inputs: up to [`MAX_CLUSTERED_POINT_LIGHTS`] validated
/// [`PointLight`]s, a standard perspective `view_proj` (see
/// [`CLUSTER_NEAR`]), a finite `camera_pos` (validated and recorded
/// in the header), target pixel `width`/`height` (non-zero), and a
/// validated [`ClusterConfig`].
///
/// Algorithm: for each light in input order, take the 8 corners of
/// its world-space bounding cube `center +/- radius` and transform
/// them by `view_proj`. The corner `clip.w` extremes bound its
/// view-forward depth range; when all corners have `w > 0`, the
/// corner NDC `(x/w, y/w)` extremes bound its projected footprint
/// (a cube crossing the camera plane conservatively spans every
/// screen tile). The light index is appended to every cluster in
/// the resulting inclusive `(tile_x, tile_y, slice)` range; depth
/// slices use the documented logarithmic formula from
/// [`ClusteredGridHeader`] (identical to the WGSL shader). Because
/// lights are visited in input order, each cluster's reference list
/// is ascending; flattening follows slice-major cluster-index order.
///
/// Errors (all CPU-side, before any GPU work): [`RenderError::InvalidSize`]
/// for zero target dimensions, [`RenderError::InvalidClusterConfig`]
/// for invalid grid config or non-finite `view_proj`/`camera_pos`,
/// [`RenderError::InvalidLights`] for invalid lights / more than 64
/// lights, and [`RenderError::ClusterOverflow`] when more than
/// [`MAX_CLUSTER_LIGHT_REFS`] references would be produced (the
/// request is rejected, never truncated).
#[allow(clippy::too_many_lines)]
pub fn build_clusters(
    lights: &[PointLight],
    view_proj: &Mat4,
    camera_pos: Vec3,
    width: u32,
    height: u32,
    config: &ClusterConfig,
) -> Result<ClusteredLightGrid, RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidSize { width, height });
    }
    let cluster_count = config.validate()?;
    if view_proj.to_cols_array().iter().any(|c| !c.is_finite())
        || camera_pos.to_array().iter().any(|c| !c.is_finite())
    {
        return Err(RenderError::InvalidClusterConfig(
            "view_proj and camera_pos must be finite",
        ));
    }
    validate_point_lights(lights)?;

    let slice_scale = u32_to_f32(config.slices_z) / (CLUSTER_FAR / CLUSTER_NEAR).ln();
    let slice_bias = -slice_scale * CLUSTER_NEAR.ln();
    let header = ClusteredGridHeader {
        tiles_x: config.tiles_x,
        tiles_y: config.tiles_y,
        slices_z: config.slices_z,
        width,
        height,
        near: CLUSTER_NEAR,
        far: CLUSTER_FAR,
        slice_scale,
        slice_bias,
        camera_pos: camera_pos.to_array(),
    };
    let cluster_count_usize = usize::try_from(cluster_count)
        .map_err(|_| RenderError::InvalidClusterConfig("cluster count exceeds usize range"))?;
    let mut per_cluster: Vec<Vec<u32>> = vec![Vec::new(); cluster_count_usize];
    let mut total_refs: usize = 0;

    for (light_index, light) in lights.iter().enumerate() {
        let Some(range) = light_cluster_range(light, view_proj, &header) else {
            continue;
        };
        let light_index_u32 = u32::try_from(light_index)
            .map_err(|_| RenderError::InvalidLights("light index exceeds u32 range"))?;
        for slice in range.slice_min..=range.slice_max {
            for tile_y in range.tile_y_min..=range.tile_y_max {
                for tile_x in range.tile_x_min..=range.tile_x_max {
                    let cluster_index = header.cluster_index(tile_x, tile_y, slice).ok_or(
                        RenderError::InvalidClusterConfig("computed cluster index out of bounds"),
                    )?;
                    let Some(list) = per_cluster.get_mut(cluster_index) else {
                        return Err(RenderError::InvalidClusterConfig(
                            "computed cluster index out of bounds",
                        ));
                    };
                    if total_refs >= MAX_CLUSTER_LIGHT_REFS {
                        return Err(RenderError::ClusterOverflow {
                            limit: MAX_CLUSTER_LIGHT_REFS,
                        });
                    }
                    list.push(light_index_u32);
                    total_refs += 1;
                }
            }
        }
    }

    let mut clusters = Vec::with_capacity(cluster_count_usize);
    let mut light_indices = Vec::with_capacity(total_refs);
    for list in per_cluster {
        let offset =
            u32::try_from(light_indices.len()).map_err(|_| RenderError::ClusterOverflow {
                limit: MAX_CLUSTER_LIGHT_REFS,
            })?;
        let count = u32::try_from(list.len()).map_err(|_| {
            RenderError::InvalidClusterConfig("cluster reference count exceeds u32 range")
        })?;
        light_indices.extend(list);
        clusters.push(ClusterRefRange { offset, count });
    }
    let light_data = lights.iter().copied().map(GpuPointLight::from).collect();

    Ok(ClusteredLightGrid {
        header,
        clusters,
        light_indices,
        light_data,
    })
}

/// Uniform block for `CLUSTERED_PBR_WGSL` (176 bytes; every field is
/// 16-byte aligned in both `#[repr(C)]` and WGSL uniform layout):
/// `view_proj` (world -> clip for the single world-space mesh),
/// `cam_pos` (`xyz` = camera position, `w` padding), `params`
/// (`x` = metallic, `y` = roughness, `z` = exposure, `w` =
/// directional enabled flag `0.0`/`1.0`), `dir_dir` (`xyz` =
/// directional light travel direction, `w` padding), `dir_color`
/// (`xyz` = directional linear radiance, `w` padding),
/// `cluster_dims` (`tiles_x`, `tiles_y`, `slices_z`, `0`),
/// `cluster_log` (`slice_scale`, `slice_bias`, `near`, `far`), and
/// `cluster_screen` (`width`, `height` as `f32`, `0`, `0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ClusteredUniforms {
    view_proj: [f32; 16],
    cam_pos: [f32; 4],
    params: [f32; 4],
    dir_dir: [f32; 4],
    dir_color: [f32; 4],
    cluster_dims: [u32; 4],
    cluster_log: [f32; 4],
    cluster_screen: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ClusteredUniforms>() == 176);

/// `min_binding_size` for the clustered Forward+ uniform entry
/// (176 bytes, asserted above).
const CLUSTERED_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(176) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Embedded `WGSL` for the clustered Forward+ PBR pipeline (v1,
/// single world-space mesh draw).
///
/// Bindings (`@group(0)`): `@binding(0)` uniform block
/// `ClusteredUniforms` (176 bytes, vertex + fragment);
/// `@binding(1)` read-only storage `cluster_meta: array<vec2<u32>>`
/// (`(offset, count)` per cluster, cluster index
/// `(slice * tiles_y + tile_y) * tiles_x + tile_x`); `@binding(2)`
/// read-only storage `light_indices: array<u32>` (global indices
/// into the light array); `@binding(3)` read-only storage
/// `light_data: array<vec4<f32>>` with two `vec4`s per light:
/// `(position.xyz, radius)` and `(color.rgb, intensity)` (padded to
/// [`MAX_CLUSTERED_POINT_LIGHTS`] = 64 lights / 2048 bytes by the
/// render helper).
///
/// Vertex stage: `position`/`normal`/`uv` at `@location(0/1/2)`
/// (same 32-byte `PbrVertex` layout as the PBR path), world
/// position is the input position (no model matrix), clip position
/// is `view_proj * position`, and `view_depth = clip.w` (forward
/// depth under the standard perspective convention documented on
/// [`CLUSTER_NEAR`]) is forwarded to the fragment stage.
///
/// Fragment stage: tile X/Y are computed from
/// `@builtin(position).xy` pixel coordinates as
/// `clamp(floor(pixel.x * tiles_x / width), 0, tiles_x - 1)` and
/// `clamp(floor((height - pixel.y) * tiles_y / height), 0, tiles_y - 1)`
/// (Y is flipped because framebuffer row 0 is the top of the screen
/// while CPU tile Y counts up with NDC `+Y`); the
/// cluster slice is
/// `clamp(floor(ln(clamp(view_depth, near, far)) * slice_scale + slice_bias), 0, slices_z - 1)`
/// — the exact CPU formulas from [`ClusteredGridHeader`] — and the
/// cluster index is used to read `(offset, count)` from
/// `cluster_meta`. The loop over `count` references indexes
/// `light_indices` and then `light_data`, proving multi-light
/// per-cluster indexing.
///
/// The BRDF and tonemapping functions are copied from [`PBR_WGSL`]
/// (Cook-Torrance GGX distribution, Schlick-GGX geometry,
/// Fresnel-Schlick, ACES filmic fitted approximation). Material is
/// fixed: white dielectric albedo `vec3(1.0)`, metallic
/// `CLUSTERED_PBR_METALLIC` (`0.0`), roughness
/// `CLUSTERED_PBR_ROUGHNESS` (`0.9`, floored at `0.045` in-shader),
/// exposure `CLUSTERED_PBR_EXPOSURE` (`1.0`), alpha `1.0`. The
/// optional directional light (enabled by `params.w > 0.5`) uses
/// travel direction `-normalize(dir_dir.xyz)` and radiance
/// `dir_color.rgb`. Each referenced point light contributes
/// `direct_light(...)` with direction `normalize(position -
/// world_pos)`, radiance `color * intensity * atten`, and
/// `atten = clamp(1 - (d / radius)^2, 0, 1)^2`, only when `d < radius`
/// (the light's cluster reference is conservative, so the radius
/// test is authoritative). There is no ambient term, no IBL and no
/// point/directional shadowing in v1: unlit drawn fragments map to
/// black through ACES. The linear lighting sum times exposure goes
/// through `aces_filmic` and writes to the `Rgba8UnormSrgb` target,
/// which applies the sRGB encode.
pub const CLUSTERED_PBR_WGSL: &str = r"
struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    params: vec4<f32>,
    dir_dir: vec4<f32>,
    dir_color: vec4<f32>,
    cluster_dims: vec4<u32>,
    cluster_log: vec4<f32>,
    cluster_screen: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> cluster_meta: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> light_indices: array<u32>;
@group(0) @binding(3) var<storage, read> light_data: array<vec4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) view_depth: f32,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let clip = uniforms.view_proj * vec4<f32>(input.position, 1.0);
    out.position = clip;
    out.world_pos = input.position;
    out.world_normal = input.normal;
    out.view_depth = clip.w;
    return out;
}

const PI: f32 = 3.141592653589793;

// GGX distribution: D = a^2 / (PI * (NdotH^2 * (a^2 - 1) + 1)^2)
// with a = roughness^2 (copied from PBR_WGSL).
fn distribution_ggx(ndh: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Schlick-GGX geometry term for one direction (copied from PBR_WGSL).
fn geometry_schlick_ggx(ndx: f32, roughness: f32) -> f32 {
    let k = roughness * roughness * 0.5;
    return ndx / (ndx * (1.0 - k) + k);
}

// Fresnel-Schlick (copied from PBR_WGSL).
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m5 = m * m * m * m * m;
    return f0 + (vec3<f32>(1.0) - f0) * m5;
}

// One light's (diffuse + specular) * radiance * NdotL (copied from
// PBR_WGSL).
fn direct_light(
    l_dir: vec3<f32>,
    radiance: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndl = max(dot(n, l_dir), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l_dir);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 0.0);
    let d = distribution_ggx(ndh, roughness);
    let g = geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let specular = (d * g * f) / max(4.0 * ndv * ndl, 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;
    return (diffuse + specular) * radiance * ndl;
}

// ACES filmic fitted approximation (copied from PBR_WGSL; Stephen
// Hill's fit as popularised by Krzysztof Narkowicz — approximation
// only, not the full ACES stack).
fn aces_filmic(color: vec3<f32>) -> vec3<f32> {
    let input_mat = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777),
    );
    let output_mat = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602),
    );
    let x = input_mat * color;
    let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    let clamped = clamp(y, vec3<f32>(0.0), vec3<f32>(1.0));
    return output_mat * clamped;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let n_len = length(input.world_normal);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), input.world_normal / n_len, n_len > 0.0);
    n = normalize(n);
    let metallic = clamp(uniforms.params.x, 0.0, 1.0);
    let roughness = clamp(max(uniforms.params.y, 0.045), 0.0, 1.0);
    let albedo = vec3<f32>(1.0);
    let to_cam = uniforms.cam_pos.xyz - input.world_pos;
    let v_len = length(to_cam);
    var v = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / v_len, v_len > 0.0);
    v = normalize(v);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    var lo = vec3<f32>(0.0);
    if (uniforms.params.w > 0.5) {
        let travel = uniforms.dir_dir.xyz;
        let travel_len = length(travel);
        var dir_l = vec3<f32>(0.0, 0.0, 1.0);
        if (travel_len > 0.0) {
            dir_l = -travel / travel_len;
        }
        lo += direct_light(
            dir_l,
            uniforms.dir_color.rgb,
            n,
            v,
            albedo,
            metallic,
            roughness,
            f0,
        );
    }

    // Cluster lookup: pixel -> tile (Y flipped: framebuffer row 0
    // is the top, NDC +Y; CPU tile Y counts up from the bottom),
    // view_depth -> log slice, then the shared slice-major cluster
    // index.
    let dims = uniforms.cluster_dims;
    let tile_x_f = floor(input.position.x * f32(dims.x) / uniforms.cluster_screen.x);
    let tile_y_f = floor(
        (uniforms.cluster_screen.y - input.position.y) * f32(dims.y) / uniforms.cluster_screen.y,
    );
    let tile_x = u32(clamp(tile_x_f, 0.0, f32(dims.x - 1u)));
    let tile_y = u32(clamp(tile_y_f, 0.0, f32(dims.y - 1u)));
    let depth = clamp(input.view_depth, uniforms.cluster_log.z, uniforms.cluster_log.w);
    let slice_f = floor(log(depth) * uniforms.cluster_log.x + uniforms.cluster_log.y);
    let slice_z = u32(clamp(slice_f, 0.0, f32(dims.z - 1u)));
    let cluster_index = (slice_z * dims.y + tile_y) * dims.x + tile_x;

    let cluster_range = cluster_meta[cluster_index];
    let start = cluster_range.x;
    let count = cluster_range.y;
    for (var ref_i = 0u; ref_i < count; ref_i = ref_i + 1u) {
        let light_index = light_indices[start + ref_i];
        let pos_radius = light_data[light_index * 2u];
        let color_intensity = light_data[light_index * 2u + 1u];
        let to_light = pos_radius.xyz - input.world_pos;
        let distance = length(to_light);
        let radius = pos_radius.w;
        if (distance < radius) {
            let light_dir = select(
                n,
                to_light * (1.0 / max(distance, 0.00001)),
                distance > 0.00001,
            );
            let ratio = distance / radius;
            let falloff = clamp(1.0 - ratio * ratio, 0.0, 1.0);
            let radiance = color_intensity.rgb * color_intensity.w * falloff * falloff;
            lo += direct_light(
                light_dir,
                radiance,
                n,
                v,
                albedo,
                metallic,
                roughness,
                f0,
            );
        }
    }

    let exposure = uniforms.params.z;
    let mapped = aces_filmic(lo * exposure);
    return vec4<f32>(mapped, 1.0);
}
";

/// Shared clustered Forward+ pipeline plus its four-entry
/// `@group(0)` bind-group layout (uniform + three read-only storage
/// buffers), mirroring the crate's other pipeline structs.
struct ClusteredPbrPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Builds the clustered PBR pipeline for `format` from `wgsl` with
/// the crate's checked-compilation contract (shader compilation info
/// and validation scope around module and pipeline creation): a
/// four-entry layout (`@binding(0)` uniform vertex+fragment at
/// [`CLUSTERED_UNIFORM_BUFFER_SIZE`] bytes, `@bindings(1..=3)`
/// fragment-only read-only storage buffers for `cluster_meta`,
/// `light_indices`, `light_data` with runtime-sized arrays and no
/// minimum binding size), and the 32-byte [`PBR_VERTEX_LAYOUT`].
/// Triangle list, `cull_mode: None`, blend `REPLACE`.
fn create_clustered_pbr_pipeline_from(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (ClusteredPbrPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, wgsl);

    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(CLUSTERED_UNIFORM_BUFFER_SIZE),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi clustered pbr layout"),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi clustered pbr layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi clustered pbr pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(PBR_VERTEX_LAYOUT)],
        },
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
        ClusteredPbrPipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
}

/// Validates the optional directional light tuple
/// `(travel_direction, linear_radiance)` for
/// [`render_clustered_pbr_offscreen`]: direction components must be
/// finite with non-zero length, radiance components finite and
/// non-negative. Returns [`RenderError::InvalidLights`] on failure.
fn validate_directional(directional: Option<([f32; 3], [f32; 3])>) -> Result<(), RenderError> {
    let Some((direction, radiance)) = directional else {
        return Ok(());
    };
    if direction.iter().any(|c| !c.is_finite()) {
        return Err(RenderError::InvalidLights(
            "directional direction must be finite",
        ));
    }
    let length_squared: f64 = direction
        .iter()
        .map(|&component| {
            let value = f64::from(component);
            value * value
        })
        .sum();
    if !length_squared.is_finite() || length_squared <= 0.0 {
        return Err(RenderError::InvalidLights(
            "directional direction must be non-zero",
        ));
    }
    if radiance.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(RenderError::InvalidLights(
            "directional radiance must be finite and non-negative",
        ));
    }
    Ok(())
}

/// Renders one world-space mesh offscreen with clustered Forward+
/// PBR lighting and reads the result back on the CPU (synchronous,
/// mirroring [`render_shader_graph_offscreen_pbr`]).
///
/// Scope (v1): single mesh draw in world space (no model matrix, no
/// depth buffer, no textures/normal maps/skinning), up to
/// [`MAX_CLUSTERED_POINT_LIGHTS`] (64) radius-bounded point lights
/// plus at most one optional directional light. Uses the default
/// cluster grid [`ClusterConfig::DEFAULT`] (`16 x 9 x 24`), fixed
/// depth range [`CLUSTER_NEAR`]..[`CLUSTER_FAR`], and
/// [`CLUSTERED_PBR_WGSL`] (same BRDF/ACES math as [`PBR_WGSL`],
/// fixed white dielectric material constants
/// [`CLUSTERED_PBR_METALLIC`] / [`CLUSTERED_PBR_ROUGHNESS`] /
/// [`CLUSTERED_PBR_EXPOSURE`], no ambient/IBL, no shadows).
///
/// `view_proj` must be a standard perspective projection (see
/// [`CLUSTER_NEAR`]: clip `w` = view-forward depth) and
/// `camera_pos` the matching world-space camera position; both must
/// be finite. `directional` is `Some((travel_direction,
/// linear_radiance))`, where `travel_direction` points the way the
/// light propagates (the shader shades with
/// `L = -normalize(travel_direction)`, the same convention as
/// `PBR_WGSL`'s key/fill rigs). The CPU grid is built with
/// [`build_clusters`] before any GPU work; the uploaded storage
/// buffers are `cluster_meta` (one `(offset, count)` pair per
/// cluster), `light_indices` (padded with one zero word when empty),
/// and `light_data` (padded to 64 lights / 2048 bytes).
///
/// An empty mesh (no vertices or no indices) produces a pure
/// [`CLEAR_COLOR`] image via a clear-only pass; `width`/`height` are
/// validated as in the other offscreen helpers.
///
/// # Errors
///
/// [`RenderError::InvalidSize`] for zero/oversized target dimensions,
/// [`RenderError::InvalidLights`] for invalid point/directional
/// lights or more than 64 point lights,
/// [`RenderError::InvalidClusterConfig`] for non-finite
/// `view_proj`/`camera_pos`, [`RenderError::ClusterOverflow`] when
/// the light references exceed [`MAX_CLUSTER_LIGHT_REFS`],
/// [`RenderError::InvalidMesh`] for an invalid mesh (via
/// `build_pbr_vertices`), and [`RenderError::ShaderCompile`] if
/// the checked embedded shader/pipeline fails validation (there is
/// no magenta fallback on this standalone path).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn render_clustered_pbr_offscreen(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &MeshData,
    view_proj: Mat4,
    camera_pos: [f32; 3],
    lights: &[PointLight],
    directional: Option<([f32; 3], [f32; 3])>,
    width: u32,
    height: u32,
) -> Result<RenderedImage, RenderError> {
    validate_image_size(device, width, height)?;
    let grid = build_clusters(
        lights,
        &view_proj,
        Vec3::from_array(camera_pos),
        width,
        height,
        &ClusterConfig::DEFAULT,
    )?;
    validate_directional(directional)?;
    let vertices = build_pbr_vertices(mesh)?;

    let (pipeline, diagnostics) =
        create_clustered_pbr_pipeline_from(device, TARGET_FORMAT, CLUSTERED_PBR_WGSL);
    if diagnostics.has_errors() {
        return Err(RenderError::ShaderCompile(format!(
            "clustered pbr shader failed validation: {}",
            diagnostics.errors.join("; ")
        )));
    }

    let (directional_enabled, direction, directional_color) = match directional {
        Some((direction, color)) => (1.0_f32, direction, color),
        None => (0.0_f32, [0.0; 3], [0.0; 3]),
    };
    let uniforms = ClusteredUniforms {
        view_proj: view_proj.to_cols_array(),
        cam_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 0.0],
        params: [
            CLUSTERED_PBR_METALLIC,
            CLUSTERED_PBR_ROUGHNESS,
            CLUSTERED_PBR_EXPOSURE,
            directional_enabled,
        ],
        dir_dir: [direction[0], direction[1], direction[2], 0.0],
        dir_color: [
            directional_color[0],
            directional_color[1],
            directional_color[2],
            0.0,
        ],
        cluster_dims: [
            grid.header.tiles_x,
            grid.header.tiles_y,
            grid.header.slices_z,
            0,
        ],
        cluster_log: [
            grid.header.slice_scale,
            grid.header.slice_bias,
            grid.header.near,
            grid.header.far,
        ],
        cluster_screen: [u32_to_f32(width), u32_to_f32(height), 0.0, 0.0],
    };

    let uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi clustered pbr uniforms",
        bytemuck::bytes_of(&uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let cluster_meta_buffer = upload_buffer(
        device,
        queue,
        "dabi clustered pbr metadata",
        bytemuck::cast_slice(&grid.clusters),
        wgpu::BufferUsages::STORAGE,
    );
    // Runtime-sized storage arrays must bind a non-zero buffer; one
    // unused zero word is bound when the grid has no references.
    let padded_indices: Vec<u32> = if grid.light_indices.is_empty() {
        vec![0]
    } else {
        grid.light_indices.clone()
    };
    let light_index_buffer = upload_buffer(
        device,
        queue,
        "dabi clustered pbr light indices",
        bytemuck::cast_slice(&padded_indices),
        wgpu::BufferUsages::STORAGE,
    );
    let empty_gpu_light = GpuPointLight {
        position: [0.0; 3],
        radius: 0.0,
        color: [0.0; 3],
        intensity: 0.0,
    };
    let mut padded_lights = vec![empty_gpu_light; MAX_CLUSTERED_POINT_LIGHTS];
    let copy_len = grid.light_data.len().min(MAX_CLUSTERED_POINT_LIGHTS);
    padded_lights[..copy_len].copy_from_slice(&grid.light_data[..copy_len]);
    let light_data_buffer = upload_buffer(
        device,
        queue,
        "dabi clustered pbr light data",
        bytemuck::cast_slice(&padded_lights),
        wgpu::BufferUsages::STORAGE,
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi clustered pbr bind group"),
        layout: &pipeline.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: Some(CLUSTERED_UNIFORM_BUFFER_SIZE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &cluster_meta_buffer,
                    offset: 0,
                    size: None,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &light_index_buffer,
                    offset: 0,
                    size: None,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &light_data_buffer,
                    offset: 0,
                    size: None,
                }),
            },
        ],
    });

    let has_draw = !vertices.is_empty() && !mesh.indices.is_empty();
    let draw_buffers = if has_draw {
        let vertex_buffer = upload_buffer(
            device,
            queue,
            "dabi clustered pbr vertices",
            bytemuck::cast_slice(&vertices),
            wgpu::BufferUsages::VERTEX,
        );
        let mesh_index_buffer = upload_buffer(
            device,
            queue,
            "dabi clustered pbr indices",
            bytemuck::cast_slice(&mesh.indices),
            wgpu::BufferUsages::INDEX,
        );
        let index_count = u32::try_from(mesh.indices.len())
            .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
        Some((vertex_buffer, mesh_index_buffer, index_count))
    } else {
        None
    };

    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi clustered pbr offscreen target"),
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

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi clustered pbr offscreen encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi clustered pbr offscreen pass"),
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
        if let Some((vertex_buffer, mesh_index_buffer, index_count)) = &draw_buffers {
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(mesh_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..*index_count, 0, 0..1);
        }
    }

    readback_texture(device, queue, encoder, &output, width, height)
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
/// single `Uniforms` layout, checked compilation with magenta
/// fallback) and the same `validate_mesh` validation, but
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
/// (`validate_skinned_mesh`) before recording. The render pass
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
/// (`validate_mesh` for plain draws, `validate_skinned_mesh` for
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

// ---------------------------------------------------------------------
// Instancing, CPU frustum culling and automatic LOD selection (v1)
// ---------------------------------------------------------------------

/// Maximum number of LOD levels accepted in a [`LodChain`] (v1 bound:
/// chains with `1..=MAX_LOD_LEVELS` levels are valid).
pub const MAX_LOD_LEVELS: usize = 4;

/// One LOD level of a [`LodChain`]: the mesh drawn while the
/// instance's distance from the camera does not exceed `max_distance`.
///
/// The mesh is held as `Arc<MeshData>` so cloning a chain or sharing
/// it across [`InstancedSet`]s does not copy vertex/index arrays.
#[derive(Debug, Clone)]
pub struct LodLevel {
    /// Inclusive upper distance bound (meters; finite and `> 0`) for
    /// this level: [`select_lod`] picks the first level whose
    /// `max_distance >= distance`.
    pub max_distance: f32,
    /// Mesh geometry drawn at this level. Must be non-empty (positions
    /// and indices) with finite, ordered bounds; enforced by
    /// [`LodChain::new`] / [`LodChain::validate`].
    pub mesh: std::sync::Arc<MeshData>,
}

impl LodLevel {
    /// Convenience constructor wrapping `mesh` in an `Arc`.
    #[must_use]
    pub fn new(max_distance: f32, mesh: MeshData) -> Self {
        Self {
            max_distance,
            mesh: std::sync::Arc::new(mesh),
        }
    }
}

/// Automatic level-of-detail chain: 1..=[`MAX_LOD_LEVELS`] levels with
/// strictly increasing, finite, positive `max_distance` thresholds.
///
/// Construction via [`LodChain::new`] validates every level up front
/// (level count, thresholds, non-empty valid meshes with finite ordered
/// bounds) and caches the union of all levels' local bounds. The
/// local-space union-bounds center is the reference point whose
/// world-space distance from the camera drives [`LodChain::select_lod`]
/// / [`cull_and_bucket`], so the LOD choice does not depend on which
/// level is currently selected. Level 0 is the closest LOD; the last
/// level also applies to every distance beyond its `max_distance`.
#[derive(Debug, Clone)]
pub struct LodChain {
    levels: Vec<LodLevel>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    center: Vec3,
}

impl LodChain {
    /// Builds and validates a LOD chain from `levels`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidInstancing`] when `levels` is empty
    /// or longer than [`MAX_LOD_LEVELS`], when a `max_distance` is not
    /// finite/positive or is not strictly increasing, when a level mesh
    /// has no positions or indices, or when its `bounds_min` /
    /// `bounds_max` are non-finite or `min > max`; malformed meshes
    /// (bad index count/range, non-finite positions/normals, normals
    /// length mismatch) return [`RenderError::InvalidMesh`].
    pub fn new(levels: Vec<LodLevel>) -> Result<Self, RenderError> {
        let (bounds_min, bounds_max) = validate_lod_levels(&levels)?;
        let center = (Vec3::from_array(bounds_min) + Vec3::from_array(bounds_max)) * 0.5;
        Ok(Self {
            levels,
            bounds_min,
            bounds_max,
            center,
        })
    }

    /// Re-runs the chain validation rules on the stored levels (a chain
    /// built through [`Self::new`] always passes).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::new`].
    pub fn validate(&self) -> Result<(), RenderError> {
        validate_lod_levels(&self.levels).map(|_| ())
    }

    /// The LOD levels in ascending distance order.
    #[must_use]
    pub fn levels(&self) -> &[LodLevel] {
        &self.levels
    }

    /// Number of LOD levels (always `1..=MAX_LOD_LEVELS` for a valid chain).
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Always `false` for a validated chain (a valid chain has at least
    /// one level); provided for slice-like ergonomics alongside
    /// [`Self::len`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Union of every level's local-space AABB: `(bounds_min, bounds_max)`.
    #[must_use]
    pub fn local_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds_min, self.bounds_max)
    }

    /// Midpoint of the union local bounds (the local reference point
    /// whose transformed world position is measured against the camera
    /// for LOD distance selection).
    #[must_use]
    pub fn local_center(&self) -> Vec3 {
        self.center
    }

    /// Selects a LOD level index for `distance`; see [`select_lod`] for
    /// the exact rule.
    #[must_use]
    pub fn select_lod(&self, distance: f32) -> usize {
        select_lod(self, distance)
    }
}

/// Validates a slice of LOD levels and returns the union of their local
/// AABBs. Shared by [`LodChain::new`] and [`LodChain::validate`].
fn validate_lod_levels(levels: &[LodLevel]) -> Result<([f32; 3], [f32; 3]), RenderError> {
    if levels.is_empty() {
        return Err(RenderError::InvalidInstancing(
            "LOD chain must have at least one level",
        ));
    }
    if levels.len() > MAX_LOD_LEVELS {
        return Err(RenderError::InvalidInstancing(
            "LOD chain exceeds MAX_LOD_LEVELS (4)",
        ));
    }
    let mut previous_max = 0.0_f32;
    let mut union_min = [f32::INFINITY; 3];
    let mut union_max = [f32::NEG_INFINITY; 3];
    for (index, level) in levels.iter().enumerate() {
        if !level.max_distance.is_finite() || level.max_distance <= 0.0 {
            return Err(RenderError::InvalidInstancing(
                "LOD max_distance must be finite and positive",
            ));
        }
        if index > 0 && level.max_distance <= previous_max {
            return Err(RenderError::InvalidInstancing(
                "LOD max_distance must be strictly increasing",
            ));
        }
        previous_max = level.max_distance;
        let mesh = &level.mesh;
        if mesh.positions.is_empty() {
            return Err(RenderError::InvalidInstancing(
                "LOD mesh must have at least one position",
            ));
        }
        if mesh.indices.is_empty() {
            return Err(RenderError::InvalidInstancing(
                "LOD mesh must have at least one index",
            ));
        }
        validate_mesh(mesh)?;
        if mesh.bounds_min.iter().any(|c| !c.is_finite())
            || mesh.bounds_max.iter().any(|c| !c.is_finite())
        {
            return Err(RenderError::InvalidInstancing(
                "LOD mesh bounds must be finite",
            ));
        }
        for axis in 0..3 {
            if mesh.bounds_min[axis] > mesh.bounds_max[axis] {
                return Err(RenderError::InvalidInstancing(
                    "LOD mesh bounds_min must not exceed bounds_max",
                ));
            }
            union_min[axis] = union_min[axis].min(mesh.bounds_min[axis]);
            union_max[axis] = union_max[axis].max(mesh.bounds_max[axis]);
        }
    }
    Ok((union_min, union_max))
}

/// Selects a level index for `distance`: the smallest index whose
/// `max_distance >= distance`, else the last level.
///
/// Exact rule (pinned for determinism):
///
/// * `NaN`, `-infinity`, and any `distance <= 0.0` select level `0`;
/// * a finite `distance` equal to a level's `max_distance` selects that
///   level (inclusive boundary);
/// * `+infinity` or any finite distance beyond the last `max_distance`
///   selects the last level.
#[must_use]
pub fn select_lod(chain: &LodChain, distance: f32) -> usize {
    if distance.is_nan() || distance <= 0.0 {
        return 0;
    }
    for (index, level) in chain.levels.iter().enumerate() {
        if distance <= level.max_distance {
            return index;
        }
    }
    chain.levels.len().saturating_sub(1)
}

/// One instanced draw: a local-to-world transform and a linear RGBA
/// tint multiplied with the fixed lambert lighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance {
    /// Local-to-world transform (column-major [`Mat4`]), applied to mesh
    /// positions and normals (`mat3(transform)` for normals — see
    /// [`INSTANCED_WGSL`] for the non-uniform-scale caveat).
    pub transform: Mat4,
    /// Linear RGBA tint used as the draw's base color (default opaque
    /// white). Components are used verbatim and must be finite.
    pub tint: [f32; 4],
}

impl Default for Instance {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            tint: [1.0; 4],
        }
    }
}

impl Instance {
    /// Builds an instance from `transform` and `tint`.
    #[must_use]
    pub const fn new(transform: Mat4, tint: [f32; 4]) -> Self {
        Self { transform, tint }
    }
}

/// Validates one instance's finite transform/tint requirement. Shared
/// by [`InstancedSet::validate`] and [`render_instanced_offscreen`].
fn validate_instance(instance: &Instance) -> Result<(), RenderError> {
    if instance
        .transform
        .to_cols_array()
        .iter()
        .any(|component| !component.is_finite())
    {
        return Err(RenderError::InvalidInstancing(
            "instance transform must be finite",
        ));
    }
    if instance.tint.iter().any(|component| !component.is_finite()) {
        return Err(RenderError::InvalidInstancing(
            "instance tint must be finite",
        ));
    }
    Ok(())
}

/// A LOD chain plus the instances drawn with it.
///
/// The chain is validated at construction ([`LodChain::new`]);
/// instance transforms/tints and the render-time `view_proj` /
/// `camera_pos` are validated by [`Self::validate`] and
/// [`render_instanced_offscreen`].
#[derive(Debug, Clone)]
pub struct InstancedSet {
    /// LOD chain shared by every instance.
    pub lod_chain: LodChain,
    /// Instances in input order (visibility and bucket order preserve
    /// this order).
    pub instances: Vec<Instance>,
}

impl InstancedSet {
    /// Builds a set from a validated chain and `instances`.
    #[must_use]
    pub fn new(lod_chain: LodChain, instances: Vec<Instance>) -> Self {
        Self {
            lod_chain,
            instances,
        }
    }

    /// Validates the chain and every instance transform/tint.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidInstancing`] for an invalid chain
    /// or an instance with a non-finite transform/tint component;
    /// malformed LOD meshes surface as [`RenderError::InvalidMesh`].
    pub fn validate(&self) -> Result<(), RenderError> {
        self.lod_chain.validate()?;
        for instance in &self.instances {
            validate_instance(instance)?;
        }
        Ok(())
    }
}

/// Result of [`cull_and_bucket`]: visible instances grouped by LOD
/// level (`buckets.len() == chain.len()`, input order preserved within
/// each bucket).
#[derive(Debug, Clone, PartialEq)]
pub struct CulledInstances {
    /// One bucket per LOD level; `buckets[level]` holds the visible
    /// instances assigned to that level (each copied with its transform
    /// and tint).
    pub buckets: Vec<Vec<Instance>>,
    /// Number of input instances considered (before culling).
    pub instances_total: usize,
    /// Total visible instances across all buckets.
    pub instances_visible: usize,
}

impl CulledInstances {
    /// The visible instances assigned to `level`, or `None` when
    /// `level >= buckets.len()`.
    #[must_use]
    pub fn bucket(&self, level: usize) -> Option<&[Instance]> {
        self.buckets.get(level).map(Vec::as_slice)
    }

    /// `true` when no instance passed culling.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances_visible == 0
    }
}

/// Conservative eight-corner AABB test against the six WebGPU
/// clip-space half-spaces (`-w <= x <= w`, `-w <= y <= w`,
/// `0 <= z <= w`).
///
/// Returns `true` only when all eight transformed corners lie strictly
/// outside a single half-space, which proves the whole convex box is
/// outside that plane. Boundaries are inclusive (a corner exactly on a
/// plane keeps the box) and boxes straddling a plane or enclosing the
/// camera are kept, so the test never culls a primitive whose corners
/// are inside. CPU frustum culling only — there is no occlusion test.
fn aabb_outside_frustum(mvp: &Mat4, min: [f32; 3], max: [f32; 3]) -> bool {
    let mut clip_corners = [[0.0_f32; 4]; 8];
    let xs = [min[0], max[0]];
    let ys = [min[1], max[1]];
    let zs = [min[2], max[2]];
    let mut corner_index = 0;
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let clip = *mvp * dabi_math::Vec4::new(x, y, z, 1.0);
                clip_corners[corner_index] = [clip.x, clip.y, clip.z, clip.w];
                corner_index += 1;
            }
        }
    }
    let outside_left = clip_corners.iter().all(|c| c[0] + c[3] < 0.0);
    let outside_right = clip_corners.iter().all(|c| c[3] - c[0] < 0.0);
    let outside_bottom = clip_corners.iter().all(|c| c[1] + c[3] < 0.0);
    let outside_top = clip_corners.iter().all(|c| c[3] - c[1] < 0.0);
    let outside_near = clip_corners.iter().all(|c| c[2] < 0.0);
    let outside_far = clip_corners.iter().all(|c| c[3] - c[2] < 0.0);
    outside_left || outside_right || outside_bottom || outside_top || outside_near || outside_far
}

/// Deterministic pure-CPU frustum culling + LOD bucketing for `set`.
///
/// For each instance:
///
/// 1. The LOD distance is the Euclidean distance from `camera_pos` to
///    the instance transform applied to the chain's union-bounds local
///    center ([`LodChain::local_center`]).
/// 2. [`select_lod`] maps that distance to a level index.
/// 3. The selected level mesh's local AABB (`bounds_min`/
///    `bounds_max`) is transformed by the instance transform; its eight
///    corners are tested conservatively against the six WebGPU
///    clip-space half-spaces of `view_proj` (`-w <= x <= w`,
///    `-w <= y <= w`, `0 <= z <= w`). If all eight corners lie strictly
///    outside any one plane the instance is culled; otherwise it is
///    kept (boundaries inclusive, conservative — no occlusion/Hi-Z
///    queries).
/// 4. Visible instances are appended to `buckets[level]` in input
///    order, preserving their transform and tint.
///
/// Non-finite `view_proj`/`camera_pos` are not rejected here (this
/// function returns no `Result`): NaN comparisons keep instances
/// (conservative) and NaN distances select level 0. The GPU helper
/// [`render_instanced_offscreen`] validates finiteness before calling.
#[must_use]
pub fn cull_and_bucket(
    set: &InstancedSet,
    view_proj: &Mat4,
    camera_pos: [f32; 3],
) -> CulledInstances {
    let chain = &set.lod_chain;
    let levels = chain.levels();
    let mut buckets: Vec<Vec<Instance>> = vec![Vec::new(); levels.len()];
    let camera = Vec3::from_array(camera_pos);
    let mut instances_visible = 0_usize;
    for &instance in &set.instances {
        let world_center = instance.transform.transform_point3(chain.center);
        let distance = (world_center - camera).length();
        let level = chain.select_lod(distance);
        let mvp = *view_proj * instance.transform;
        let mesh = &levels[level].mesh;
        if !aabb_outside_frustum(&mvp, mesh.bounds_min, mesh.bounds_max) {
            buckets[level].push(instance);
            instances_visible += 1;
        }
    }
    CulledInstances {
        buckets,
        instances_total: set.instances.len(),
        instances_visible,
    }
}

/// Statistics returned with the image from [`render_instanced_offscreen`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RenderStats {
    /// Total instances in the input [`InstancedSet`] (before CPU culling).
    pub instances_total: u32,
    /// Instances that passed CPU frustum culling and were drawn.
    pub instances_drawn: u32,
    /// Per LOD level: number of instances drawn with that level's mesh
    /// (`per_lod_drawn.len() == chain.len()`).
    pub per_lod_drawn: Vec<u32>,
    /// Number of instanced draw calls recorded: one `draw_indexed` per
    /// non-empty LOD bucket (`0` when no instance was visible).
    pub draw_calls: u32,
}

/// Uniform block for the instanced pipeline: `view_proj` only (64
/// bytes, column-major as WGSL `mat4x4<f32>` expects).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct InstancedUniforms {
    view_proj: [f32; 16],
}

const _: () = assert!(core::mem::size_of::<InstancedUniforms>() == 64);

/// `min_binding_size` for the instanced uniform entry (64 bytes,
/// asserted above).
const INSTANCED_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(64) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Per-instance GPU vertex data: transform columns (64 bytes) followed
/// by tint (16 bytes), 80 bytes total.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuInstance {
    transform: [f32; 16],
    tint: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<GpuInstance>() == 80);

/// Instance-step vertex attributes: the four columns of `transform`
/// (`@location(2..=5)`) and `tint` (`@location(6)`), following the mesh
/// vertex attributes at `@location(0)` (position) and `@location(1)`
/// (normal).
const INSTANCED_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 0,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 32,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 48,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: core::mem::offset_of!(GpuInstance, tint) as wgpu::BufferAddress,
        shader_location: 6,
    },
];

const INSTANCED_VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: core::mem::size_of::<GpuInstance>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &INSTANCED_VERTEX_ATTRIBUTES,
};

/// Embedded `WGSL` for the instanced render path.
///
/// Vertex stage inputs: mesh `position`/`normal` at `@location(0/1)`
/// plus per-instance transform columns at `@location(2..=5)` and
/// `tint` at `@location(6)` (step mode `Instance`). The transform
/// column vectors build `model = mat4x4(model_0, model_1, model_2,
/// model_3)`; world position is `model * position`, clip position is
/// `uniforms.view_proj * world_position`, and the world normal is
/// `(model * vec4(normal, 0.0)).xyz` — i.e. the upper 3x3 of the
/// instance transform, normalized in the fragment stage (not the
/// inverse-transpose, so non-uniform scale/shear rotates normals
/// approximately).
///
/// Fragment stage: the same fixed directional lambert term as the
/// crate's lambert-lite shader (`light_dir = normalize(vec3(0.3, 0.7,
/// 0.6))`, `diffuse = max(dot(n, light_dir), 0.25)`, zero-length
/// normal falls back to `+Z`) multiplied by the per-instance linear
/// `tint.rgb`, with `tint.a` passed through to alpha. Not PBR; no
/// textures, IBL, shadows or depth buffer. Compiled/validated through
/// `compile_shader_checked` in `create_instanced_pipeline_from`.
pub const INSTANCED_WGSL: &str = r"
struct Uniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) model_0: vec4<f32>,
    @location(3) model_1: vec4<f32>,
    @location(4) model_2: vec4<f32>,
    @location(5) model_3: vec4<f32>,
    @location(6) tint: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) tint: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let model = mat4x4<f32>(input.model_0, input.model_1, input.model_2, input.model_3);
    let world_position = model * vec4<f32>(input.position, 1.0);
    var out: VertexOutput;
    out.position = uniforms.view_proj * world_position;
    out.normal = (model * vec4<f32>(input.normal, 0.0)).xyz;
    out.tint = input.tint;
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let n_len = length(input.normal);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), input.normal / n_len, n_len > 0.0);
    let light_dir = normalize(vec3<f32>(0.3, 0.7, 0.6));
    let diffuse = max(dot(n, light_dir), 0.25);
    return vec4<f32>(diffuse * input.tint.rgb, input.tint.a);
}
";

/// Shared instanced pipeline plus its one-entry `@group(0)` bind-group
/// layout (uniform `view_proj`), mirroring the crate's other pipeline
/// structs.
struct InstancedPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Builds the instanced pipeline for `format` from `wgsl` with the
/// crate's checked-compilation contract (shader compilation info and
/// validation scope around module and pipeline creation): a one-entry
/// layout (`@binding(0)` uniform at [`INSTANCED_UNIFORM_BUFFER_SIZE`]
/// bytes), two vertex buffer slots (the 24-byte mesh
/// [`VERTEX_LAYOUT`] at slot 0 and the 80-byte step-mode-`Instance`
/// [`INSTANCED_VERTEX_LAYOUT`] at slot 1), triangle list, `cull_mode:
/// None`, blend `REPLACE`.
fn create_instanced_pipeline_from(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    wgsl: &str,
) -> (InstancedPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, wgsl);

    let entries = [wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(INSTANCED_UNIFORM_BUFFER_SIZE),
        },
        count: None,
    }];
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi instanced layout"),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi instanced pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi instanced pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(VERTEX_LAYOUT), Some(INSTANCED_VERTEX_LAYOUT)],
        },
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
        InstancedPipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
}

/// Per-drawn-LOD GPU buffers kept alive until the readback submission
/// completes: that level's mesh vertex/index buffers and the visible
/// bucket's per-instance buffer.
struct InstancedDrawBuffers {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    index_count: u32,
    instance_count: u32,
}

/// Computes [`RenderStats`] from a [`CulledInstances`] result
/// (validating that counts fit in `u32`).
fn instanced_render_stats(culled: &CulledInstances) -> Result<RenderStats, RenderError> {
    let count_u32 = |value: usize| {
        u32::try_from(value)
            .map_err(|_| RenderError::InvalidInstancing("instance count exceeds u32 range"))
    };
    let instances_total = count_u32(culled.instances_total)?;
    let mut per_lod_drawn = Vec::with_capacity(culled.buckets.len());
    let mut instances_drawn = 0_u32;
    let mut draw_calls = 0_u32;
    for bucket in &culled.buckets {
        let count = count_u32(bucket.len())?;
        per_lod_drawn.push(count);
        instances_drawn =
            instances_drawn
                .checked_add(count)
                .ok_or(RenderError::InvalidInstancing(
                    "instance count exceeds u32 range",
                ))?;
        if count > 0 {
            draw_calls = draw_calls
                .checked_add(1)
                .ok_or(RenderError::InvalidInstancing(
                    "draw call count exceeds u32 range",
                ))?;
        }
    }
    Ok(RenderStats {
        instances_total,
        instances_drawn,
        per_lod_drawn,
        draw_calls,
    })
}

/// Renders an [`InstancedSet`] offscreen with real GPU instancing, CPU
/// frustum culling and per-LOD bucket draws, plus synchronous CPU
/// readback (same readback tail as the other offscreen helpers).
///
/// Pipeline: [`INSTANCED_WGSL`] — fixed lambert-style directional
/// shading of `instance.tint.rgb` (not PBR, no IBL/shadows/depth
/// buffer), with mesh vertices/normals transformed by each instance's
/// `Mat4` and tint supplied through a step-mode-`Instance` vertex
/// buffer (`@location(2..=5)` transform columns, `@location(6)`
/// tint). Pipeline and shader are compiled with the crate's checked
/// compilation contract; validation failure returns
/// [`RenderError::ShaderCompile`] (no magenta fallback on this
/// standalone path).
///
/// Culling/LOD: the CPU runs [`cull_and_bucket`] before any GPU buffer
/// is created for instances, so only visible instances are uploaded
/// (culled instances produce no buffer bytes and no draw). Each
/// non-empty LOD bucket records exactly one instanced `draw_indexed` of
/// that level's mesh (`draw_calls == number of non-empty buckets`), in
/// ascending LOD order; empty buckets record nothing. An empty set or a
/// set whose instances are all culled still records one clear pass and
/// returns a pure [`CLEAR_COLOR`] image with zero draw calls.
///
/// # Errors
///
/// [`RenderError::InvalidSize`] for zero/oversized target dimensions,
/// [`RenderError::InvalidInstancing`] for non-finite `view_proj` or
/// `camera_pos`, a non-finite instance transform/tint, an invalid LOD
/// chain, or an instance count exceeding `u32`,
/// [`RenderError::InvalidMesh`] for a malformed LOD mesh,
/// [`RenderError::ShaderCompile`] if the embedded shader/pipeline fails
/// validation, and [`RenderError::ReadbackFailed`] for GPU readback
/// failures.
///
/// Cost (v1, documented honestly): the pipeline, uniform buffer/bind
/// group, and per-drawn-LOD vertex/index/instance buffers are created
/// on every call (no persistent cache); there are no indirect draws,
/// GPU culling, or Hi-Z occlusion queries yet.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn render_instanced_offscreen(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    set: &InstancedSet,
    view_proj: Mat4,
    camera_pos: [f32; 3],
    width: u32,
    height: u32,
) -> Result<(RenderedImage, RenderStats), RenderError> {
    validate_image_size(device, width, height)?;
    set.validate()?;
    if view_proj
        .to_cols_array()
        .iter()
        .any(|component| !component.is_finite())
    {
        return Err(RenderError::InvalidInstancing("view_proj must be finite"));
    }
    if camera_pos.iter().any(|component| !component.is_finite()) {
        return Err(RenderError::InvalidInstancing("camera_pos must be finite"));
    }

    let culled = cull_and_bucket(set, &view_proj, camera_pos);
    let stats = instanced_render_stats(&culled)?;

    let (pipeline, diagnostics) =
        create_instanced_pipeline_from(device, TARGET_FORMAT, INSTANCED_WGSL);
    if diagnostics.has_errors() {
        return Err(RenderError::ShaderCompile(format!(
            "instanced shader failed validation: {}",
            diagnostics.errors.join("; ")
        )));
    }

    let (bind_group, draw_buffers): (Option<wgpu::BindGroup>, Vec<InstancedDrawBuffers>) =
        if stats.draw_calls > 0 {
            let uniforms = InstancedUniforms {
                view_proj: view_proj.to_cols_array(),
            };
            let uniform_buffer = upload_buffer(
                device,
                queue,
                "dabi instanced uniforms",
                bytemuck::bytes_of(&uniforms),
                wgpu::BufferUsages::UNIFORM,
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dabi instanced bind group"),
                layout: &pipeline.bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buffer,
                        offset: 0,
                        size: Some(INSTANCED_UNIFORM_BUFFER_SIZE),
                    }),
                }],
            });
            let mut draw_buffers = Vec::new();
            for (level_index, bucket) in culled.buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let mesh = &set.lod_chain.levels[level_index].mesh;
                let vertices = build_vertices(mesh)?;
                let vertex_buffer = upload_buffer(
                    device,
                    queue,
                    "dabi instanced vertices",
                    bytemuck::cast_slice(&vertices),
                    wgpu::BufferUsages::VERTEX,
                );
                let index_buffer = upload_buffer(
                    device,
                    queue,
                    "dabi instanced indices",
                    bytemuck::cast_slice(&mesh.indices),
                    wgpu::BufferUsages::INDEX,
                );
                let gpu_instances: Vec<GpuInstance> = bucket
                    .iter()
                    .map(|instance| GpuInstance {
                        transform: instance.transform.to_cols_array(),
                        tint: instance.tint,
                    })
                    .collect();
                let instance_buffer = upload_buffer(
                    device,
                    queue,
                    "dabi instanced instances",
                    bytemuck::cast_slice(&gpu_instances),
                    wgpu::BufferUsages::VERTEX,
                );
                let index_count = u32::try_from(mesh.indices.len())
                    .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
                let instance_count = u32::try_from(bucket.len()).map_err(|_| {
                    RenderError::InvalidInstancing("visible instance count exceeds u32 range")
                })?;
                draw_buffers.push(InstancedDrawBuffers {
                    vertex_buffer,
                    index_buffer,
                    instance_buffer,
                    index_count,
                    instance_count,
                });
            }
            (Some(bind_group), draw_buffers)
        } else {
            (None, Vec::new())
        };

    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi instanced offscreen target"),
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

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi instanced offscreen encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi instanced offscreen pass"),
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
        if let Some(bind_group) = &bind_group {
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            for draw in &draw_buffers {
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, draw.instance_buffer.slice(..));
                pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..draw.index_count, 0, 0..draw.instance_count);
            }
        }
    }

    let image = readback_texture(device, queue, encoder, &output, width, height)?;
    Ok((image, stats))
}

// ---------------------------------------------------------------------------
// Deferred shading slice (additive, v1): MRT G-buffer + fullscreen light pass
// ---------------------------------------------------------------------------

/// Maximum number of radius-bounded point lights accepted by
/// [`render_deferred_offscreen`]. The light-pass uniform block has a
/// fixed `array<vec4<f32>, 32>` (two `vec4`s per light: position+radius,
/// colour+intensity); requesting more than 16 lights returns
/// [`RenderError::InvalidLights`] instead of truncating.
pub const MAX_DEFERRED_POINT_LIGHTS: usize = 16;

/// Fixed exposure multiplier used by the deferred light pass (the v1
/// material uniform has no per-draw exposure field).
pub const DEFERRED_PBR_EXPOSURE: f32 = 1.0;

/// Format of G-buffer target 0 (linear albedo RGB + metallic A):
/// [`wgpu::TextureFormat::Rgba8Unorm`] (8 bits per channel, linear
/// values; no sRGB decode on `textureLoad`).
pub const DEFERRED_GBUFFER_ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Format of G-buffer target 1 (encoded world normal `xyz * 0.5 + 0.5`,
/// plus roughness A): [`wgpu::TextureFormat::Rgba8Unorm`] (8 bits per
/// channel; normals are decoded to `v * 2 - 1` and renormalised in the
/// light pass).
pub const DEFERRED_GBUFFER_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Per-draw material for the deferred G-buffer pass (linear RGB, no
/// textures in v1). Non-finite values are rejected by
/// [`Self::validate`]; finite values are clamped when packed into the
/// G-buffer/uniform (`base_color` components to `0..=1`, `metallic` to
/// `0..=1`, `roughness` to `0.045..=1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeferredMaterial {
    /// Linear RGB albedo (clamped to `0..=1` on upload).
    pub base_color: [f32; 3],
    /// Surface roughness; finite values are clamped to `0.045..=1`
    /// (matching `PBR_WGSL`'s floor).
    pub roughness: f32,
    /// Metalness; finite values are clamped to `0..=1`.
    pub metallic: f32,
}

impl DeferredMaterial {
    /// Rejects non-finite `base_color`, `roughness` or `metallic`
    /// components with [`RenderError::InvalidMesh`]. Finite values
    /// outside their ranges are accepted and clamped at upload.
    pub fn validate(&self) -> Result<(), RenderError> {
        if self.base_color.iter().any(|c| !c.is_finite()) {
            return Err(RenderError::InvalidMesh(
                "deferred material base_color must be finite",
            ));
        }
        if !self.roughness.is_finite() || !self.metallic.is_finite() {
            return Err(RenderError::InvalidMesh(
                "deferred material roughness and metallic must be finite",
            ));
        }
        Ok(())
    }
}

/// One mesh draw into the deferred G-buffer: the shared mesh, its model
/// transform and its material. The mesh must be non-empty and pass
/// `validate_mesh`; the transform must be finite and invertible (its
/// inverse-transpose drives the normal matrix).
#[derive(Debug, Clone)]
pub struct DeferredDraw {
    /// Mesh to rasterise into the G-buffer.
    pub mesh: Arc<MeshData>,
    /// Model matrix (world = transform * local position); finite and
    /// invertible.
    pub transform: Mat4,
    /// Per-draw material packed into the G-buffer.
    pub material: DeferredMaterial,
}

impl DeferredDraw {
    /// Validates the draw before any GPU work: the mesh must pass
    /// `validate_mesh` and have non-empty positions and indices, the
    /// transform must be finite and invertible, and the material must
    /// pass [`DeferredMaterial::validate`]. All failures return
    /// [`RenderError::InvalidMesh`].
    pub fn validate(&self) -> Result<(), RenderError> {
        validate_mesh(&self.mesh)?;
        if self.mesh.positions.is_empty() || self.mesh.indices.is_empty() {
            return Err(RenderError::InvalidMesh(
                "deferred draw mesh must have positions and indices",
            ));
        }
        if self
            .transform
            .to_cols_array()
            .iter()
            .any(|component| !component.is_finite())
        {
            return Err(RenderError::InvalidMesh(
                "deferred draw transform must be finite",
            ));
        }
        let inverse = self.transform.inverse();
        if inverse
            .to_cols_array()
            .iter()
            .any(|component| !component.is_finite())
        {
            return Err(RenderError::InvalidMesh(
                "deferred draw transform must be invertible",
            ));
        }
        self.material.validate()
    }
}

/// Pure CPU validation for [`render_deferred_offscreen`], callable
/// without a GPU device. Checks target dimensions (non-zero and
/// non-overflowing readback row size, [`RenderError::InvalidSize`]),
/// point-light count (at most [`MAX_DEFERRED_POINT_LIGHTS`]) and each
/// light via [`PointLight::validate`] plus the optional directional
/// light ([`RenderError::InvalidLights`]), `view_proj`/`camera_pos`
/// finiteness and invertibility of `view_proj`
/// ([`RenderError::InvalidMesh`]), and every draw via
/// [`DeferredDraw::validate`] ([`RenderError::InvalidMesh`]).
///
/// [`render_deferred_offscreen`] calls this before touching the GPU,
/// then applies the extra device-limit check through
/// `validate_image_size`.
///
/// # Errors
///
/// As listed above; errors reuse the existing [`RenderError`]
/// variants (`InvalidSize`, `InvalidLights`, `InvalidMesh`).
#[allow(clippy::too_many_arguments)]
pub fn validate_deferred_scene(
    draws: &[DeferredDraw],
    view_proj: Mat4,
    camera_pos: [f32; 3],
    directional: Option<([f32; 3], [f32; 3])>,
    point_lights: &[PointLight],
    width: u32,
    height: u32,
) -> Result<(), RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidSize { width, height });
    }
    let readback_bytes = aligned_bytes_per_row(width)
        .and_then(|bytes| u64::from(bytes).checked_mul(u64::from(height)));
    if readback_bytes.is_none() {
        return Err(RenderError::InvalidSize { width, height });
    }
    if point_lights.len() > MAX_DEFERRED_POINT_LIGHTS {
        return Err(RenderError::InvalidLights(
            "at most 16 point lights are supported",
        ));
    }
    for light in point_lights {
        light.validate()?;
    }
    validate_directional(directional)?;
    if view_proj
        .to_cols_array()
        .iter()
        .any(|component| !component.is_finite())
    {
        return Err(RenderError::InvalidMesh(
            "deferred view_proj must be finite",
        ));
    }
    if camera_pos.iter().any(|component| !component.is_finite()) {
        return Err(RenderError::InvalidMesh(
            "deferred camera_pos must be finite",
        ));
    }
    if view_proj
        .inverse()
        .to_cols_array()
        .iter()
        .any(|component| !component.is_finite())
    {
        return Err(RenderError::InvalidMesh(
            "deferred view_proj must be invertible",
        ));
    }
    for draw in draws {
        draw.validate()?;
    }
    Ok(())
}

/// G-buffer vertex-stage shared uniform block: the caller's world ->
/// clip matrix (64 bytes, column-major).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct DeferredViewUniforms {
    view_proj: [f32; 16],
}

const _: () = assert!(core::mem::size_of::<DeferredViewUniforms>() == 64);

/// `min_binding_size` for the G-buffer view uniform (64 bytes).
const DEFERRED_VIEW_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(64) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// G-buffer per-draw uniform block (160 bytes, every field 16-byte
/// aligned in Rust and WGSL uniform layout): `model` (world = model *
/// local), `normal_matrix` (inverse-transpose of `model`, upper 3x3
/// used via `mat4 * vec4(normal, 0)`), `base_metal` (linear albedo RGB,
/// metallic), `material` (`x` = roughness, `yzw` padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct DeferredDrawUniforms {
    model: [f32; 16],
    normal_matrix: [f32; 16],
    base_metal: [f32; 4],
    material: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<DeferredDrawUniforms>() == 160);

/// `min_binding_size` for the G-buffer per-draw uniform (160 bytes).
const DEFERRED_DRAW_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(160) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Light-pass uniform block (656 bytes): `inv_view_proj` (inverse of
/// the caller's `view_proj`), `camera_pos` (`xyz`, `w` padding),
/// `screen` (`width`, `height` as `f32`, `0`, `0`), `dir_dir` (travel
/// direction `xyz`, `w` = directional enabled `0.0`/`1.0`), `dir_color`
/// (linear radiance `xyz`, `w` padding), `light_count` (`x` = active
/// point lights, `yzw` zero) and `lights` (32 `vec4`s: per light
/// `(position.xyz, radius)` then `(color.rgb, intensity)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct DeferredLightUniforms {
    inv_view_proj: [f32; 16],
    camera_pos: [f32; 4],
    screen: [f32; 4],
    dir_dir: [f32; 4],
    dir_color: [f32; 4],
    light_count: [u32; 4],
    lights: [[f32; 4]; MAX_DEFERRED_POINT_LIGHTS * 2],
}

const _: () = assert!(core::mem::size_of::<DeferredLightUniforms>() == 656);

/// `min_binding_size` for the light-pass uniform (656 bytes).
const DEFERRED_LIGHT_UNIFORM_BUFFER_SIZE: wgpu::BufferSize = match NonZeroU64::new(656) {
    Some(size) => size,
    None => NonZeroU64::MIN,
};

/// Embedded `WGSL` for the deferred G-buffer pass (MRT, depth-tested).
///
/// Bindings: `@group(0) @binding(0)` uniform `ViewUniforms` (64 bytes,
/// shared `view_proj`, vertex-only); `@group(1) @binding(0)` uniform
/// `DrawUniforms` (160 bytes, per-draw `model`, `normal_matrix`,
/// `base_metal`, `material`, vertex + fragment). Vertex inputs
/// `@location(0)` position and `@location(1)` normal use the crate's
/// 24-byte `Vertex` / `VERTEX_LAYOUT` (the same `build_vertices`
/// validation and `+Z` empty-normal fallback as the lambert path).
///
/// Fragment outputs two colour targets: `@location(0)` =
/// `(clamp(albedo), clamp(metallic))` and `@location(1)` =
/// `(normalize(world_normal) * 0.5 + 0.5, clamp(roughness, 0.045, 1.0))`.
/// Both targets are `Rgba8Unorm`; the pass writes depth with
/// `CompareFunction::Less` into a `Depth32Float` attachment cleared to
/// `1.0`, so closer draws occlude farther ones independent of draw
/// order.
pub const DEFERRED_GBUFFER_WGSL: &str = r"
struct ViewUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> view: ViewUniforms;

struct DrawUniforms {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_metal: vec4<f32>,
    material: vec4<f32>,
};

@group(1) @binding(0) var<uniform> draw: DrawUniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = draw.model * vec4<f32>(input.position, 1.0);
    out.position = view.view_proj * world_pos;
    out.world_normal = (draw.normal_matrix * vec4<f32>(input.normal, 0.0)).xyz;
    return out;
}

struct FragmentOutput {
    @location(0) albedo_metal: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
};

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
    let n_len = length(input.world_normal);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), input.world_normal / n_len, n_len > 0.0);
    n = normalize(n);
    let albedo = clamp(draw.base_metal.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(draw.base_metal.a, 0.0, 1.0);
    let roughness = clamp(draw.material.x, 0.045, 1.0);
    var out: FragmentOutput;
    out.albedo_metal = vec4<f32>(albedo, metallic);
    out.normal_rough = vec4<f32>(n * 0.5 + vec3<f32>(0.5), roughness);
    return out;
}
";

/// Embedded `WGSL` for the deferred fullscreen light pass.
///
/// Bindings: `@group(0) @binding(0)` uniform `LightUniforms` (656
/// bytes), `@binding(1)` G-buffer albedo+metallic `texture_2d<f32>`,
/// `@binding(2)` G-buffer normal+roughness `texture_2d<f32>`,
/// `@binding(3)` `texture_depth_2d` depth buffer. No sampler is needed:
/// all three textures are read with `textureLoad` at the fragment's
/// integer pixel coordinate.
///
/// The vertex stage emits a vertex-buffer-free fullscreen triangle from
/// `@builtin(vertex_index)`. The fragment stage loads the depth texel;
/// `depth >= 1.0` (the cleared value) returns the linear
/// [`CLEAR_COLOR`] RGB so background pixels match a clear pass after
/// sRGB encoding. Otherwise it decodes albedo/metallic and the
/// quantised normal/roughness, reconstructs the world position with
/// `inverse(view_proj) * vec4(ndc.x, ndc.y, depth, 1)` normalised by
/// `w` (`ndc` from the fragment pixel's screen UV; `depth` is WebGPU
/// clip-space `z/w` in `0..=1`), and evaluates the same Cook-Torrance
/// GGX/Smith/Fresnel `direct_light` and `aces_filmic` functions as
/// [`PBR_WGSL`]. At most one optional directional light
/// (`L = -normalize(dir_dir.xyz)`, radiance `dir_color.rgb`) plus
/// `light_count.x <= 16` point lights (radius-bounded attenuation
/// `clamp(1 - (d / radius)^2, 0, 1)^2` times `color * intensity`, same
/// as [`CLUSTERED_PBR_WGSL`]). Fixed exposure [`DEFERRED_PBR_EXPOSURE`]
/// (`1.0`); no ambient, IBL or shadows in v1. Unlit drawn fragments map
/// to black through ACES.
pub const DEFERRED_LIGHT_WGSL: &str = r"
struct LightUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    screen: vec4<f32>,
    dir_dir: vec4<f32>,
    dir_color: vec4<f32>,
    light_count: vec4<u32>,
    lights: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<uniform> uniforms: LightUniforms;
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VertexOutput;
    out.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    return out;
}

const PI: f32 = 3.141592653589793;
const CLEAR_COLOR_LINEAR: vec3<f32> = vec3<f32>(0.05, 0.12, 0.32);

// GGX distribution: D = a^2 / (PI * (NdotH^2 * (a^2 - 1) + 1)^2)
// with a = roughness^2 (copied from PBR_WGSL).
fn distribution_ggx(ndh: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Schlick-GGX geometry term for one direction (copied from PBR_WGSL).
fn geometry_schlick_ggx(ndx: f32, roughness: f32) -> f32 {
    let k = roughness * roughness * 0.5;
    return ndx / (ndx * (1.0 - k) + k);
}

// Fresnel-Schlick (copied from PBR_WGSL).
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m5 = m * m * m * m * m;
    return f0 + (vec3<f32>(1.0) - f0) * m5;
}

// One light's (diffuse + specular) * radiance * NdotL (copied from
// PBR_WGSL).
fn direct_light(
    l_dir: vec3<f32>,
    radiance: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndl = max(dot(n, l_dir), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l_dir);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 0.0);
    let d = distribution_ggx(ndh, roughness);
    let g = geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let specular = (d * g * f) / max(4.0 * ndv * ndl, 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;
    return (diffuse + specular) * radiance * ndl;
}

// ACES filmic fitted approximation (copied from PBR_WGSL; Stephen
// Hill's fit as popularised by Krzysztof Narkowicz — approximation
// only, not the full ACES stack).
fn aces_filmic(color: vec3<f32>) -> vec3<f32> {
    let input_mat = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777),
    );
    let output_mat = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602),
    );
    let x = input_mat * color;
    let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    let clamped = clamp(y, vec3<f32>(0.0), vec3<f32>(1.0));
    return output_mat * clamped;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let max_pixel = vec2<i32>(
        i32(uniforms.screen.x) - 1,
        i32(uniforms.screen.y) - 1,
    );
    let pixel = clamp(
        vec2<i32>(i32(input.position.x), i32(input.position.y)),
        vec2<i32>(0, 0),
        max_pixel,
    );
    let depth = textureLoad(depth_tex, pixel, 0);
    if (depth >= 1.0) {
        return vec4<f32>(CLEAR_COLOR_LINEAR, 1.0);
    }

    let albedo_metal = textureLoad(albedo_tex, pixel, 0);
    let normal_rough = textureLoad(normal_tex, pixel, 0);
    let albedo = albedo_metal.rgb;
    let metallic = clamp(albedo_metal.a, 0.0, 1.0);
    let roughness = clamp(max(normal_rough.a, 0.045), 0.0, 1.0);
    let encoded_n = normal_rough.xyz * 2.0 - vec3<f32>(1.0);
    let n_len = length(encoded_n);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), encoded_n / n_len, n_len > 0.0);
    n = normalize(n);

    let uv = input.position.xy / vec2<f32>(uniforms.screen.x, uniforms.screen.y);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world_h = uniforms.inv_view_proj * vec4<f32>(ndc.x, ndc.y, depth, 1.0);
    let world_pos = world_h.xyz / world_h.w;

    let to_cam = uniforms.camera_pos.xyz - world_pos;
    let v_len = length(to_cam);
    var v = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / v_len, v_len > 0.0);
    v = normalize(v);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    var lo = vec3<f32>(0.0);
    if (uniforms.dir_dir.w > 0.5) {
        let travel = uniforms.dir_dir.xyz;
        let travel_len = length(travel);
        var dir_l = vec3<f32>(0.0, 0.0, 1.0);
        if (travel_len > 0.0) {
            dir_l = -travel / travel_len;
        }
        lo += direct_light(
            dir_l,
            uniforms.dir_color.rgb,
            n,
            v,
            albedo,
            metallic,
            roughness,
            f0,
        );
    }

    let light_count = uniforms.light_count.x;
    for (var i = 0u; i < light_count; i = i + 1u) {
        let pos_radius = uniforms.lights[i * 2u];
        let color_intensity = uniforms.lights[i * 2u + 1u];
        let to_light = pos_radius.xyz - world_pos;
        let distance = length(to_light);
        let radius = pos_radius.w;
        if (distance < radius) {
            let light_dir = select(
                n,
                to_light * (1.0 / max(distance, 0.00001)),
                distance > 0.00001,
            );
            let ratio = distance / radius;
            let falloff = clamp(1.0 - ratio * ratio, 0.0, 1.0);
            let radiance = color_intensity.rgb * color_intensity.w * falloff * falloff;
            lo += direct_light(
                light_dir,
                radiance,
                n,
                v,
                albedo,
                metallic,
                roughness,
                f0,
            );
        }
    }

    let mapped = aces_filmic(lo * 1.0);
    return vec4<f32>(mapped, 1.0);
}
";

/// G-buffer pipeline plus its two bind-group layouts: `@group(0)` is
/// the shared view uniform and `@group(1)` is the per-draw uniform.
struct DeferredGbufferPipeline {
    pipeline: wgpu::RenderPipeline,
    view_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
}

/// Light-pass pipeline plus its single bind-group layout (uniform +
/// albedo/normal/depth textures).
struct DeferredLightPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Builds the deferred G-buffer pipeline from `DEFERRED_GBUFFER_WGSL`
/// with the crate's checked-compilation contract: two colour targets
/// (`DEFERRED_GBUFFER_ALBEDO_FORMAT`, `DEFERRED_GBUFFER_NORMAL_FORMAT`,
/// blend `REPLACE`), a `Depth32Float` depth attachment (write enabled,
/// compare `Less`), the 24-byte `VERTEX_LAYOUT`, triangle list,
/// `cull_mode: None`, and two `@group(0)`/`@group(1)` uniform layouts.
fn create_deferred_gbuffer_pipeline(
    device: &wgpu::Device,
) -> (DeferredGbufferPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, DEFERRED_GBUFFER_WGSL);

    let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi deferred gbuffer view layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(DEFERRED_VIEW_UNIFORM_BUFFER_SIZE),
            },
            count: None,
        }],
    });
    let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi deferred gbuffer draw layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(DEFERRED_DRAW_UNIFORM_BUFFER_SIZE),
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi deferred gbuffer pipeline layout"),
        bind_group_layouts: &[Some(&view_layout), Some(&draw_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi deferred gbuffer pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(VERTEX_LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: DEFERRED_GBUFFER_ALBEDO_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: DEFERRED_GBUFFER_NORMAL_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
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
        DeferredGbufferPipeline {
            pipeline,
            view_layout,
            draw_layout,
        },
        diagnostics,
    )
}

/// Builds the deferred fullscreen light pipeline from
/// `DEFERRED_LIGHT_WGSL` with the crate's checked-compilation contract:
/// no vertex buffers, one `Rgba8UnormSrgb` target, no depth attachment,
/// and a four-entry `@group(0)` layout (uniform 656 bytes + albedo
/// `texture_2d<f32>` + normal `texture_2d<f32>` + depth
/// `texture_depth_2d`, fragment-only).
fn create_deferred_light_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (DeferredLightPipeline, ShaderDiagnostics) {
    let (shader, mut diagnostics) = compile_shader_checked(device, DEFERRED_LIGHT_WGSL);

    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(DEFERRED_LIGHT_UNIFORM_BUFFER_SIZE),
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
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
    ];
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dabi deferred light layout"),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dabi deferred light pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dabi deferred light pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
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
        DeferredLightPipeline {
            pipeline,
            bind_group_layout,
        },
        diagnostics,
    )
}

/// Per-draw GPU resources for the G-buffer pass (vertex/index buffers,
/// per-draw uniform bind group, index count).
struct DeferredDrawResources {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    index_count: u32,
}

/// Renders a multi-object scene offscreen with a two-pass deferred
/// shading pipeline (MRT G-buffer pass + fullscreen light pass) and
/// reads the result back on the CPU (synchronous, mirroring
/// [`render_clustered_pbr_offscreen`]).
///
/// Inputs:
/// * `draws` — scene draws (`Arc<MeshData>`, model `Mat4`, per-draw
///   [`DeferredMaterial`]); empty slice renders the pure [`CLEAR_COLOR`]
///   image through a clear-only fast path. Every non-empty draw must
///   pass [`DeferredDraw::validate`] (non-empty valid mesh, finite
///   invertible transform, finite material).
/// * `view_proj` — world -> clip matrix; must be finite and invertible
///   (the light pass reconstructs world positions with its inverse and
///   treats the stored depth as WebGPU clip-space `z/w` in `0..=1`;
///   e.g. the OpenGL-style projection from `perspective_rh` is valid
///   for geometry with `z_ndc >= 0`).
/// * `camera_pos` — matching world-space camera position (finite).
/// * `directional` — `Some((travel_direction, linear_radiance))`, where
///   `travel_direction` points the way the light propagates (the shader
///   shades with `L = -normalize(travel_direction)`, same convention as
///   the clustered helper); must be finite, non-zero direction with
///   finite non-negative radiance.
/// * `point_lights` — up to [`MAX_DEFERRED_POINT_LIGHTS`] (16)
///   [`PointLight`]s validated with [`PointLight::validate`]; the light
///   pass evaluates every light directly (no cluster grid) with the
///   same radius falloff as the clustered path.
/// * `width`, `height` — offscreen target dimensions (validated like
///   the other offscreen helpers).
///
/// Pipeline (all resources recreated per call — documented v1 cost):
/// 1. G-buffer pass: clears two `Rgba8Unorm` targets (albedo+metallic,
///    normal+roughness) and a `Depth32Float` depth buffer to `1.0`,
///    then draws each draw with `CompareFunction::Less` depth testing
///    so near geometry occludes far geometry regardless of draw order
///    (per-draw `@group(1)` uniform buffer + bind group).
/// 2. Light pass: fullscreen triangle reading the G-buffer via
///    `textureLoad`, reconstructing world position from depth through
///    `inverse(view_proj)`, evaluating the copied PBR direct-light BRDF
///    for the directional and point lights, ACES-tonemapping, and
///    writing to the `Rgba8UnormSrgb` output (background
///    `depth >= 1.0` emits the linear [`CLEAR_COLOR`] components so
///    background bytes match a clear pass).
///
/// # Errors
///
/// [`RenderError::InvalidSize`] for zero/oversized target dimensions,
/// [`RenderError::InvalidLights`] for invalid point/directional lights
/// or more than [`MAX_DEFERRED_POINT_LIGHTS`] point lights,
/// [`RenderError::InvalidMesh`] for invalid meshes, empty draw meshes,
/// non-finite/singular transforms or `view_proj`, non-finite
/// `camera_pos`, or non-finite material values (see
/// [`validate_deferred_scene`]), and [`RenderError::ShaderCompile`] if
/// the checked embedded shaders/pipelines fail validation (there is no
/// magenta fallback on this standalone path).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn render_deferred_offscreen(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    draws: &[DeferredDraw],
    view_proj: Mat4,
    camera_pos: [f32; 3],
    directional: Option<([f32; 3], [f32; 3])>,
    point_lights: &[PointLight],
    width: u32,
    height: u32,
) -> Result<RenderedImage, RenderError> {
    validate_deferred_scene(
        draws,
        view_proj,
        camera_pos,
        directional,
        point_lights,
        width,
        height,
    )?;
    validate_image_size(device, width, height)?;

    let target_extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi deferred offscreen target"),
        size: target_extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());

    if draws.is_empty() {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dabi deferred clear-only encoder"),
        });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi deferred clear-only pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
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
        }
        return readback_texture(device, queue, encoder, &output, width, height);
    }

    let (gbuffer_pipeline, gbuffer_diagnostics) = create_deferred_gbuffer_pipeline(device);
    let (light_pipeline, light_diagnostics) = create_deferred_light_pipeline(device, TARGET_FORMAT);
    if gbuffer_diagnostics.has_errors() || light_diagnostics.has_errors() {
        let mut errors = gbuffer_diagnostics.errors;
        errors.extend(light_diagnostics.errors);
        return Err(RenderError::ShaderCompile(format!(
            "deferred shader failed validation: {}",
            errors.join("; ")
        )));
    }

    let gbuffer_texture = |label: &'static str, format: wgpu::TextureFormat| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: target_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let albedo_texture = gbuffer_texture(
        "dabi deferred albedo target",
        DEFERRED_GBUFFER_ALBEDO_FORMAT,
    );
    let normal_texture = gbuffer_texture(
        "dabi deferred normal target",
        DEFERRED_GBUFFER_NORMAL_FORMAT,
    );
    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi deferred depth target"),
        size: target_extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let albedo_view = albedo_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

    let view_uniforms = DeferredViewUniforms {
        view_proj: view_proj.to_cols_array(),
    };
    let view_uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi deferred view uniforms",
        bytemuck::bytes_of(&view_uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let view_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi deferred view bind group"),
        layout: &gbuffer_pipeline.view_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &view_uniform_buffer,
                offset: 0,
                size: Some(DEFERRED_VIEW_UNIFORM_BUFFER_SIZE),
            }),
        }],
    });

    let mut draw_resources = Vec::with_capacity(draws.len());
    for draw in draws {
        let vertices = build_vertices(&draw.mesh)?;
        let index_count = u32::try_from(draw.mesh.indices.len())
            .map_err(|_| RenderError::InvalidMesh("index count exceeds u32 range"))?;
        let vertex_buffer = upload_buffer(
            device,
            queue,
            "dabi deferred vertices",
            bytemuck::cast_slice(&vertices),
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = upload_buffer(
            device,
            queue,
            "dabi deferred indices",
            bytemuck::cast_slice(&draw.mesh.indices),
            wgpu::BufferUsages::INDEX,
        );
        let base_color = draw.material.base_color.map(|c| c.clamp(0.0, 1.0));
        let draw_uniforms = DeferredDrawUniforms {
            model: draw.transform.to_cols_array(),
            normal_matrix: draw.transform.inverse().transpose().to_cols_array(),
            base_metal: [
                base_color[0],
                base_color[1],
                base_color[2],
                draw.material.metallic.clamp(0.0, 1.0),
            ],
            material: [draw.material.roughness.clamp(0.045, 1.0), 0.0, 0.0, 0.0],
        };
        let draw_uniform_buffer = upload_buffer(
            device,
            queue,
            "dabi deferred draw uniforms",
            bytemuck::bytes_of(&draw_uniforms),
            wgpu::BufferUsages::UNIFORM,
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dabi deferred draw bind group"),
            layout: &gbuffer_pipeline.draw_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_uniform_buffer,
                    offset: 0,
                    size: Some(DEFERRED_DRAW_UNIFORM_BUFFER_SIZE),
                }),
            }],
        });
        draw_resources.push(DeferredDrawResources {
            vertex_buffer,
            index_buffer,
            bind_group,
            index_count,
        });
    }

    let (dir_dir, dir_color) = match directional {
        Some((direction, radiance)) => (
            [direction[0], direction[1], direction[2], 1.0],
            [radiance[0], radiance[1], radiance[2], 0.0],
        ),
        None => ([0.0; 4], [0.0; 4]),
    };
    let mut light_data = [[0.0_f32; 4]; MAX_DEFERRED_POINT_LIGHTS * 2];
    for (index, light) in point_lights
        .iter()
        .enumerate()
        .take(MAX_DEFERRED_POINT_LIGHTS)
    {
        if let Some(pair) = light_data.get_mut(index * 2..index * 2 + 2) {
            pair[0] = [
                light.position[0],
                light.position[1],
                light.position[2],
                light.radius,
            ];
            pair[1] = [
                light.color[0],
                light.color[1],
                light.color[2],
                light.intensity,
            ];
        }
    }
    let light_count = u32::try_from(point_lights.len())
        .map_err(|_| RenderError::InvalidLights("point light count exceeds u32 range"))?;
    let light_uniforms = DeferredLightUniforms {
        inv_view_proj: view_proj.inverse().to_cols_array(),
        camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 0.0],
        screen: [u32_to_f32(width), u32_to_f32(height), 0.0, 0.0],
        dir_dir,
        dir_color,
        light_count: [light_count, 0, 0, 0],
        lights: light_data,
    };
    let light_uniform_buffer = upload_buffer(
        device,
        queue,
        "dabi deferred light uniforms",
        bytemuck::bytes_of(&light_uniforms),
        wgpu::BufferUsages::UNIFORM,
    );
    let light_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dabi deferred light bind group"),
        layout: &light_pipeline.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &light_uniform_buffer,
                    offset: 0,
                    size: Some(DEFERRED_LIGHT_UNIFORM_BUFFER_SIZE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&albedo_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi deferred offscreen encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi deferred gbuffer pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &albedo_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &normal_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&gbuffer_pipeline.pipeline);
        pass.set_bind_group(0, &view_bind_group, &[]);
        for resources in &draw_resources {
            pass.set_bind_group(1, &resources.bind_group, &[]);
            pass.set_vertex_buffer(0, resources.vertex_buffer.slice(..));
            pass.set_index_buffer(resources.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..resources.index_count, 0, 0..1);
        }
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi deferred light pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output_view,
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
        pass.set_pipeline(&light_pipeline.pipeline);
        pass.set_bind_group(0, &light_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    readback_texture(device, queue, encoder, &output, width, height)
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
    fn pbr_wgsl_declares_mesh_bindings_and_fallback_keeps_them_alive() {
        for wgsl in [PBR_WGSL, PBR_FALLBACK_WGSL] {
            assert!(
                wgsl.contains("@group(0) @binding(0) var<uniform> uniforms: Uniforms;"),
                "{wgsl}"
            );
            assert!(wgsl.contains("var tex: texture_2d<f32>"), "{wgsl}");
            assert!(wgsl.contains("var samp: sampler"), "{wgsl}");
            assert!(
                wgsl.contains("@group(0) @binding(3) var env_tex: texture_2d<f32>;"),
                "{wgsl}"
            );
            assert!(
                wgsl.contains("@group(0) @binding(4) var env_samp: sampler;"),
                "{wgsl}"
            );
            assert!(wgsl.contains("env_params: vec4<f32>"), "{wgsl}");
            assert!(wgsl.contains("light_mvp: mat4x4<f32>"), "{wgsl}");
            assert!(wgsl.contains("shadow_params: vec4<f32>"), "{wgsl}");
            assert!(
                wgsl.contains("@group(0) @binding(5) var shadow_tex: texture_depth_2d;"),
                "{wgsl}"
            );
            assert!(
                wgsl.contains("@group(0) @binding(6) var shadow_samp: sampler_comparison;"),
                "{wgsl}"
            );
            assert!(wgsl.contains("@location(0) position: vec3<f32>"), "{wgsl}");
            assert!(wgsl.contains("@location(1) normal: vec3<f32>"), "{wgsl}");
            assert!(wgsl.contains("@location(2) uv: vec2<f32>"), "{wgsl}");
        }
        // The real shader carries the Cook-Torrance terms and both
        // fixed light travel directions.
        for needle in [
            "distribution_ggx",
            "geometry_schlick_ggx",
            "fresnel_schlick",
            "vec3<f32>(-0.45, -1.0, -0.35)",
            "vec3<f32>(0.6, -0.4, 0.5)",
            "textureSample(tex, samp, input.uv)",
            "textureSample(env_tex, env_samp, dir_to_env_uv(radiance))",
            "textureSample(env_tex, env_samp, dir_to_env_uv(n))",
            "reflect(-v, n)",
            "uniforms.env_params.x",
            "aces_filmic",
            "2.51 * x + 0.03",
            "2.43 * x + 0.59",
            "uniforms.params.w",
            "aces_filmic(lo * exposure)",
            "textureSampleCompare(shadow_tex, shadow_samp, shadow_uv + offset, biased_depth)",
            "uniforms.shadow_params.x * uniforms.shadow_params.y",
            "@location(3) light_pos: vec4<f32>",
        ] {
            assert!(PBR_WGSL.contains(needle), "PBR WGSL must contain {needle}");
        }
        // The fallback output is exact magenta and samples both
        // textures weighted by 0.0 so the bindings stay alive; it is
        // deliberately NOT tonemapped (error colour must be exact).
        assert!(PBR_FALLBACK_WGSL.contains("vec4<f32>(1.0, 0.0, 1.0, 1.0)"));
        assert!(PBR_FALLBACK_WGSL.contains("sampled.r * 0.0"));
        assert!(PBR_FALLBACK_WGSL.contains("env_sampled.r * 0.0"));
        assert!(PBR_FALLBACK_WGSL.contains("shadow_sampled * 0.0"));
        assert!(!PBR_FALLBACK_WGSL.contains("aces_filmic"));
        // Byte layouts the pipeline declares (also compile-time
        // asserted at the definitions).
        assert_eq!(core::mem::size_of::<PbrVertex>(), 32);
        assert_eq!(core::mem::size_of::<PbrUniforms>(), 336);
        assert_eq!(core::mem::size_of::<ShadowUniforms>(), 128);
    }

    #[test]
    fn f32_to_f16_bits_exact_patterns() {
        // Exact bit patterns (IEEE-754 binary16), including the
        // four required values; infinities and both binary16
        // range extremes pin the overflow/subnormal paths.
        for (value, expected) in [
            (0.0_f32, 0x0000_u16),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (2.5, 0x4100),
            (-1.0, 0xBC00),
            (0.5, 0x3800),
            (f32::INFINITY, 0x7C00),
            (f32::NEG_INFINITY, 0xFC00),
            // Largest finite binary16 (65504) and smallest
            // binary16 subnormal (2^-24).
            (65504.0, 0x7BFF),
            (5.960_464_5e-8, 0x0001),
            // Half of the smallest subnormal ties to even zero.
            (2.980_232_2e-8, 0x0000),
        ] {
            assert_eq!(
                f32_to_f16_bits(value),
                expected,
                "f32_to_f16_bits({value}) must be {expected:#06x}"
            );
        }
    }

    #[test]
    fn env_gradient_color_stops_and_bytes_shape() {
        // Exact documented HDR stops at zenith/horizon/ground.
        assert_eq!(env_gradient_color(1.0), ENV_ZENITH);
        assert_eq!(env_gradient_color(0.5), ENV_HORIZON);
        assert_eq!(env_gradient_color(0.0), ENV_GROUND);
        // The stop constants themselves are the documented
        // rgb * factor values.
        assert_eq!(ENV_ZENITH, [0.45 * 2.2, 0.60 * 2.2, 1.10 * 2.2]);
        assert_eq!(ENV_HORIZON, [0.85 * 1.1, 0.88 * 1.1, 0.95 * 1.1]);
        assert_eq!(ENV_GROUND, [0.32 * 0.7, 0.26 * 0.7, 0.20 * 0.7]);
        // Uploaded bytes: 64*32 texels * 4 channels * 2 bytes,
        // alpha channel (1.0 -> 0x3C00, little-endian 00 3C) of
        // every texel, and row-constant columns (equirect seam is
        // invisible by construction).
        let bytes = build_env_gradient_bytes();
        assert_eq!(bytes.len(), 64 * 32 * 8);
        let texel = |index: usize| -> [u8; 8] {
            bytes[index * 8..index * 8 + 8]
                .try_into()
                .expect("texel slice")
        };
        for index in 0..(64 * 32) {
            assert_eq!(&texel(index)[6..8], [0x00, 0x3C], "alpha of texel {index}");
        }
        assert_eq!(texel(0), texel(63), "zenith row must be column-constant");
        assert_eq!(
            texel(31 * 64),
            texel(31 * 64 + 17),
            "ground row must be column-constant"
        );
        // Zenith blue channel exceeds horizon blue, which exceeds
        // ground blue (decoded back through the encoder's inverse
        // ordering: only the stored bit patterns are compared via
        // the gradient stops, so compare the blue f16 patterns of
        // the top, middle, and bottom rows directly).
        let blue_bits = |row: usize| u16::from_le_bytes([texel(row * 64)[4], texel(row * 64)[5]]);
        assert!(
            blue_bits(0) > blue_bits(16),
            "zenith blue must exceed horizon blue"
        );
        assert!(
            blue_bits(16) > blue_bits(31),
            "horizon blue must exceed ground blue"
        );
    }

    #[test]
    fn build_pbr_vertices_pads_uv_and_uses_present_uv() {
        // No UVs: zero-padded (the attribute must always exist).
        let vertices = build_pbr_vertices(&triangle_mesh()).expect("valid mesh without uvs");
        assert_eq!(vertices.len(), 3);
        assert_eq!(vertices[0].position, [-0.8, -0.8, 0.0]);
        assert_eq!(vertices[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(vertices[0].uv, [0.0, 0.0]);
        // Present UVs are interleaved per vertex.
        let mut mesh = triangle_mesh();
        mesh.uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
        let vertices = build_pbr_vertices(&mesh).expect("valid mesh with uvs");
        assert_eq!(vertices[0].uv, [0.0, 0.0]);
        assert_eq!(vertices[1].uv, [1.0, 0.0]);
        assert_eq!(vertices[2].uv, [0.5, 1.0]);
    }

    #[test]
    fn build_pbr_vertices_rejects_bad_uvs() {
        // Non-empty but not parallel to positions.
        let mut short = triangle_mesh();
        short.uvs = vec![[0.0, 0.0]];
        assert!(matches!(
            build_pbr_vertices(&short),
            Err(RenderError::InvalidMesh(_))
        ));
        // Non-finite UV component.
        let mut nan = triangle_mesh();
        nan.uvs = vec![[0.0, 0.0], [f32::NAN, 0.0], [0.0, 1.0]];
        assert!(matches!(
            build_pbr_vertices(&nan),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn validate_pbr_material_clamps_finite_and_rejects_non_finite() {
        let material = |metallic: f32, roughness: f32, exposure: f32| PbrMaterial {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic,
            roughness,
            exposure,
            texture: None,
        };
        // In range: exact pass-through (exposure verbatim).
        assert_eq!(
            validate_pbr_material(&material(0.25, 0.75, 1.0)).expect("in-range material"),
            (0.25, 0.75, 1.0)
        );
        // Finite out of range: clamped (documented decision);
        // exposure is never clamped.
        assert_eq!(
            validate_pbr_material(&material(2.0, -1.0, 2.5)).expect("finite material clamps"),
            (1.0, 0.0, 2.5)
        );
        assert_eq!(
            validate_pbr_material(&material(-0.5, 7.0, 0.0)).expect("finite material clamps"),
            (0.0, 1.0, 0.0)
        );
        // Non-finite metallic/roughness: rejected.
        for (metallic, roughness) in [
            (f32::NAN, 0.5),
            (0.5, f32::NAN),
            (f32::INFINITY, 0.5),
            (0.5, f32::NEG_INFINITY),
        ] {
            assert!(
                matches!(
                    validate_pbr_material(&material(metallic, roughness, 1.0)),
                    Err(RenderError::InvalidMesh(_))
                ),
                "metallic={metallic} roughness={roughness} must be rejected"
            );
        }
        // Exposure: 0.0 is allowed (black frame); negative or
        // non-finite exposure is rejected.
        assert_eq!(
            validate_pbr_material(&material(0.0, 0.5, 0.0)).expect("zero exposure is allowed"),
            (0.0, 0.5, 0.0)
        );
        for exposure in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    validate_pbr_material(&material(0.0, 0.5, exposure)),
                    Err(RenderError::InvalidMesh(_))
                ),
                "exposure={exposure} must be rejected"
            );
        }
        // Non-finite base-color factor component: rejected.
        let mut bad_factor = material(0.0, 0.5, 1.0);
        bad_factor.base_color_factor[1] = f32::NAN;
        assert!(matches!(
            validate_pbr_material(&bad_factor),
            Err(RenderError::InvalidMesh(_))
        ));
    }

    #[test]
    fn pbr_material_default_is_white_dielectric_unit_exposure() {
        let material = PbrMaterial::default();
        assert_eq!(material.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(material.metallic, 0.0);
        assert_eq!(material.roughness, 1.0);
        assert_eq!(material.exposure, 1.0);
        assert!(material.texture.is_none());
        assert_eq!(
            validate_pbr_material(&material).expect("default material validates"),
            (0.0, 1.0, 1.0)
        );
    }

    #[test]
    fn normal_matrix_non_uniform_scale_deviates_from_naive() {
        use dabi_math::Vec3;
        // Scale (2, 1, 1) + translation: the inverse-transpose is
        // diag(0.5, 1, 1) (translation dropped), so the normal
        // (1, 1, 0)/√2 ≈ (0.7071, 0.7071, 0) maps to
        // (0.3536, 0.7071, 0) — ratio y/x = 2.0 — whereas the naive
        // model * normal gives (1.4142, 0.7071, 0) — ratio 0.5. The
        // two directions differ by ~37°, which is exactly why the
        // inverse-transpose exists.
        let model = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 1.0, 1.0),
            dabi_math::Quat::IDENTITY,
            Vec3::new(10.0, 20.0, 30.0),
        );
        let normals = normal_matrix(&model);
        let inverse_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        let normal = Vec3::new(inverse_sqrt2, inverse_sqrt2, 0.0);
        let transformed = normals.transform_vector3(normal);
        assert!(
            (transformed.x - 0.5 * inverse_sqrt2).abs() < 1e-6,
            "normal_matrix x: got {}, want {}",
            transformed.x,
            0.5 * inverse_sqrt2
        );
        assert!(
            (transformed.y - inverse_sqrt2).abs() < 1e-6,
            "normal_matrix y: got {}, want {}",
            transformed.y,
            inverse_sqrt2
        );
        assert!(transformed.z.abs() < 1e-6);
        // Naive model transform, for the pinned contrast: x doubles.
        let naive = model.transform_vector3(normal);
        assert!((naive.x - 2.0 * inverse_sqrt2).abs() < 1e-6);
        assert!((naive.y - inverse_sqrt2).abs() < 1e-6);
        // The embedded matrix carries no translation: column 3 is the
        // identity basis and transforming a direction ignores it.
        let cols = normals.to_cols_array();
        assert_eq!([cols[3], cols[7], cols[11], cols[15]], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!([cols[12], cols[13], cols[14]], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn normal_matrix_singular_model_falls_back_to_identity() {
        use dabi_math::Vec3;
        // Zero X scale: no inverse exists, so the documented fallback
        // is the identity (normals pass through untransformed) rather
        // than infinities from a singular inverse.
        let singular = Mat4::from_scale(Vec3::new(0.0, 1.0, 1.0));
        assert_eq!(normal_matrix(&singular), Mat4::IDENTITY);
        // Identity model: inverse-transpose is the identity.
        assert_eq!(normal_matrix(&Mat4::IDENTITY), Mat4::IDENTITY);
        // Pure translation: upper 3x3 is the identity, translation
        // dropped — also the identity matrix.
        let translated = Mat4::from_translation(Vec3::new(5.0, -3.0, 2.0));
        assert_eq!(normal_matrix(&translated), Mat4::IDENTITY);
    }

    #[test]
    fn pbr_good_wgsl_builds_without_fallback() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (_pipeline, diagnostics, used_fallback) =
            build_pbr_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, PBR_WGSL);
        eprintln!("good PBR WGSL diagnostics: {diagnostics:?}");
        assert!(!used_fallback, "valid PBR WGSL must not use the fallback");
        assert!(
            !diagnostics.has_errors(),
            "valid PBR WGSL reported errors: {:?}",
            diagnostics.errors
        );
    }

    #[test]
    fn pbr_bad_wgsl_builds_fallback_and_renders_magenta() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (pipeline, diagnostics, used_fallback) =
            build_pbr_pipeline_with_fallback(gpu.device(), TARGET_FORMAT, BAD_WGSL);
        eprintln!(
            "injected bad PBR WGSL diagnostics — errors={:?} warnings={:?}",
            diagnostics.errors, diagnostics.warnings
        );
        assert!(used_fallback, "invalid PBR WGSL must use the fallback");
        assert!(
            diagnostics.has_errors(),
            "invalid PBR WGSL must produce error diagnostics"
        );
        // Render through the fallback pipeline (constructed
        // directly: same-module test can set the private fields)
        // to prove the full PBR bind group (uniform + white
        // fallback texture/sampler) is accepted by it and the
        // mesh renders magenta.
        let white_texture =
            SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 1, 1, &[255, 255, 255, 255])
                .expect("white fallback texture");
        let (shadow_pipeline, _shadow_diagnostics) =
            create_shadow_pipeline_from(gpu.device(), SHADOW_WGSL);
        let renderer = PbrRenderer {
            device: gpu.device().clone(),
            queue: gpu.queue().clone(),
            format: TARGET_FORMAT,
            pipeline,
            shadow_pipeline,
            used_fallback_shader: used_fallback,
            shader_diagnostics: diagnostics,
            white_texture,
            env_map: create_env_map(gpu.device(), gpu.queue()),
            shadow_map: create_shadow_map(gpu.device()),
            light_mvp: light_view_proj(SHADOW_EXTENT),
            env_intensity: std::cell::Cell::new(1.0),
            shadows_enabled: std::cell::Cell::new(true),
            shadow_intensity: std::cell::Cell::new(1.0),
        };
        assert!(renderer.fallback_active() && renderer.shader_fallback_active());
        assert!(renderer.diagnostics().has_errors());
        let mesh = triangle_mesh();
        let material = PbrMaterial {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.9,
            exposure: 1.0,
            texture: None,
        };
        let draw = PbrMeshDraw {
            mesh: &mesh,
            mvp: Mat4::IDENTITY,
            model: Mat4::IDENTITY,
            normal_matrix: Mat4::IDENTITY,
            camera_position: [0.0, 0.0, 5.0],
            material: &material,
        };
        let image = renderer
            .render_meshes_pbr_offscreen(&[draw], 64, 64)
            .expect("fallback PBR render");
        assert_eq!(
            image.pixel(32, 32),
            Some([255, 0, 255, 255]),
            "PBR fallback centre pixel must be opaque magenta"
        );
    }

    #[test]
    fn pbr_renderer_real_shader_has_no_fallback() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let renderer = PbrRenderer::new(gpu.device(), gpu.queue());
        assert!(!renderer.fallback_active() && !renderer.shader_fallback_active());
        assert!(
            !renderer.diagnostics().has_errors(),
            "real PBR WGSL must have no error diagnostics: {:?}",
            renderer.diagnostics()
        );
        assert_eq!(renderer.target_format(), TARGET_FORMAT);
    }

    #[test]
    fn light_rig_consts_match_wgsl_and_light_view_proj_maps_origin() {
        use dabi_math::Vec3;
        // CPU consts and WGSL literals are the same documented rig.
        assert_eq!(KEY_LIGHT_DIR, [-0.45, -1.0, -0.35]);
        assert_eq!(FILL_LIGHT_DIR, [0.6, -0.4, 0.5]);
        assert_eq!(KEY_LIGHT_RADIANCE, [3.0, 3.0, 3.0]);
        assert_eq!(FILL_LIGHT_RADIANCE, [0.4 * 0.8, 0.45 * 0.8, 0.55 * 0.8]);
        assert!(PBR_WGSL.contains("vec3<f32>(-0.45, -1.0, -0.35)"));
        assert!(PBR_WGSL.contains("vec3<f32>(0.6, -0.4, 0.5)"));
        assert!(PBR_WGSL.contains("vec3<f32>(1.0, 1.0, 1.0) * 3.0"));
        assert!(PBR_WGSL.contains("vec3<f32>(0.4, 0.45, 0.55) * 0.8"));
        // Normalized travel direction: unit length, parallel to
        // the raw constant (cross product ~ 0).
        let normalized = Vec3::from_array(key_light_dir_normalized());
        assert!((normalized.length() - 1.0).abs() < 1e-6);
        let raw = Vec3::from_array(KEY_LIGHT_DIR);
        assert!(normalized.cross(raw).length() < 1e-6);
        assert!(normalized.y < 0.0 && normalized.x < 0.0 && normalized.z < 0.0);

        // Origin sits at the frustum centre (distance 20 of
        // near 1 / far 40 -> remapped depth 0.5 * (1 - 1/39)).
        let view_proj = light_view_proj(SHADOW_EXTENT);
        let to_ndc = |point: Vec3| {
            let clip = view_proj * point.extend(1.0);
            (clip.truncate() / clip.w, clip.w)
        };
        let (origin_ndc, origin_w) = to_ndc(Vec3::ZERO);
        assert!((origin_w - 1.0).abs() < 1e-6, "ortho w must be 1");
        assert!(origin_ndc.x.abs() < 1e-4 && origin_ndc.y.abs() < 1e-4);
        assert!(
            (origin_ndc.z - 0.487_179_5).abs() < 1e-4,
            "origin depth must be ~0.487 (20m of 1..40 remapped), got {}",
            origin_ndc.z
        );
        // Toward the light is nearer (smaller depth); downstream
        // along the travel direction to distance 40 lands on the
        // far plane (depth ~1, still in [0, 1] after the remap).
        let toward_light = to_ndc(-normalized * 5.0).0;
        assert!(toward_light.z < origin_ndc.z && toward_light.z >= 0.0);
        let farthest = to_ndc(normalized * 20.0).0;
        assert!(
            (farthest.z - 1.0).abs() < 1e-3,
            "point 20m downstream must sit at the far plane, got {}",
            farthest.z
        );
        // Invalid extents fall back to SHADOW_EXTENT exactly.
        assert_eq!(light_view_proj(0.0), light_view_proj(SHADOW_EXTENT));
        assert_eq!(light_view_proj(f32::NAN), light_view_proj(SHADOW_EXTENT));
        assert_eq!(light_view_proj(-1.0), light_view_proj(SHADOW_EXTENT));
    }

    #[test]
    fn shadow_good_wgsl_builds_without_errors_and_toggles_clamp() {
        let Some(gpu) = request_test_gpu() else {
            return;
        };
        let (_pipeline, diagnostics) = create_shadow_pipeline_from(gpu.device(), SHADOW_WGSL);
        eprintln!("good shadow WGSL diagnostics: {diagnostics:?}");
        assert!(
            !diagnostics.has_errors(),
            "valid shadow WGSL reported errors: {:?}",
            diagnostics.errors
        );
        assert!(SHADOW_WGSL.contains("@builtin(position) vec4<f32>"));

        let mut renderer = PbrRenderer::new(gpu.device(), gpu.queue());
        assert!(renderer.shadows_enabled(), "shadows must default on");
        assert_eq!(renderer.shadow_intensity(), 1.0);
        renderer.set_shadows_enabled(false);
        assert!(!renderer.shadows_enabled());
        renderer.set_shadows_enabled(true);
        assert!(renderer.shadows_enabled());
        // Finite intensities clamp into 0..=1; non-finite ignored.
        renderer.set_shadow_intensity(2.0);
        assert_eq!(renderer.shadow_intensity(), 1.0);
        renderer.set_shadow_intensity(-0.5);
        assert_eq!(renderer.shadow_intensity(), 0.0);
        renderer.set_shadow_intensity(0.5);
        assert_eq!(renderer.shadow_intensity(), 0.5);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            renderer.set_shadow_intensity(bad);
            assert_eq!(
                renderer.shadow_intensity(),
                0.5,
                "non-finite shadow intensity must be ignored"
            );
        }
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
