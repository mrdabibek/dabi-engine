# ADR 0004 — Offscreen-first render seed for Phase 1

Status: Accepted for Phase 1 (2026-12-11); offscreen runtime VERIFIED by lead
2026-12-11 (synthetic + imported Box.glb renders on RTX 3070/Vulkan, golden
baselines #1/#2). Shader-error magenta fallback remains PLANNED — see
`docs/research/shader-error-fallback-design.md`.
Scope/gates: spec §7 (rendering, shader system line 277, capability tiers),
§12.2 line 418 (GPU golden images), §13 Phase 1 gate (rendered imported
mesh, golden image, shader-error fallback). Builds on ADR-0003.
Protocol detail: `docs/research/golden-render-protocol.md`.

## Context

Phase 1's gate is a *rendered imported mesh* with a *golden image* — real
pixels from a real adapter, not a window that compiles. Verified so far on
this host (lead-run, 2026-12-11): `gpu_probe --headless` exit 0 enumerates
NVIDIA GeForce RTX 3070 Laptop GPU (DiscreteGpu, backend=vulkan, driver
NVIDIA, max_texture_dimension_2d=32768, timestamp_queries=true) and AMD
Radeon Graphics (backend=gl, Mesa, max_texture_dimension_2d=16384), and a
device was requested successfully on the NVIDIA/Vulkan adapter. The windowed
clear window compiles but is IMPLEMENTED-UNVERIFIED — deliberately not
launched on the user desktop (`PROGRESS.md`). So the next slice must decide
where rendering is proven first: behind a window (untestable without
launching someone's desktop session) or offscreen with readback (assertable
in a test). This ADR also pins the seed shader's scope and face-culling
choice so the slice does not drift into Phase 9 territory by accident.

## Evidence (retrieval date 2026-12-11)

| Item | Value | Source |
|---|---|---|
| Readback alignment | `COPY_BYTES_PER_ROW_ALIGNMENT = 256`; `bytes_per_row` must be a multiple of 256 for `copy_texture_to_buffer` unless `UNRESTRICTED_BYTES_PER_ROW` is enabled; buffer must be manually padded | https://docs.rs/wgpu/31.0.1/wgpu/constant.COPY_BYTES_PER_ROW_ALIGNMENT.html and …/struct.TexelCopyBufferLayout.html — fetched OK |
| Readback usages | `BufferUsages::MAP_READ` allows `map_async` + `get_mapped_range`, pair-able only with `COPY_DST` absent `MAPPABLE_PRIMARY_BUFFERS`; `COPY_DST` allows a `copy_texture_to_buffer` destination; texture needs `RENDER_ATTACHMENT \| COPY_SRC` | https://docs.rs/wgpu/31.0.1/wgpu/struct.BufferUsages.html, …/struct.TextureUsages.html, …/struct.CommandEncoder.html — fetched OK |
| Cull control | `PrimitiveState.cull_mode: Option<Face>` (plus `front_face: FrontFace`) in wgpu 31.0.1; `None` is the no-cull setting | https://docs.rs/wgpu/31.0.1/wgpu/struct.PrimitiveState.html — fetched OK (field shape; semantics as used in Decision 3) |
| Spec shader policy (line 277) | "Keep previous known-good shader on invalid edits; show compiler diagnostics, use magenta fallback only when no valid variant exists." | Master spec §7 |
| Spec golden policy (line 418) | "GPU: golden images for named scenes, fixed cameras/lighting/resolution/seed, adapter-specific tolerances … Never regenerate baselines merely to make regressions pass; review visual diff and reason." | Master spec §12.2 |
| Spec Desktop-High PBR (line 272) | Clustered lighting, deferred option, metallic-roughness PBR, IBL + BRDF LUT, normal maps, AO, emissive, HDR intermediates, ACES/AgX tonemapping — a later-phase capability tier | Master spec §7 |

## Decision

1. **Offscreen-first.** The Phase 1 render slice renders to an offscreen
   texture (`RENDER_ATTACHMENT | COPY_SRC`), copies it back with
   `copy_texture_to_buffer` into a `MAP_READ | COPY_DST` staging buffer at
   256-byte-aligned `bytes_per_row`, unpacks tight rows, and compares
   against a PPM golden (protocol note linked above). Windowed viewport
   integration comes *after* this path is lead-verified, presenting the
   same pipeline to a surface. No window launch is needed to prove pixels.
2. **WGSL lambert-lite seed shader — explicitly not PBR.** The seed shader
   is limited to a simple diffuse term (fixed directional light ×
   `max(dot(normal, light_dir), 0)` style lambert-lite over vertex/base
   colour). It has no specular/metallic-roughness model, no IBL, BRDF LUT,
   normal maps, AO, emissive, textures-as-PBR-inputs, HDR intermediates, or
   tonemapping. Those are spec §7 Desktop-High items for a later phase;
   nothing here claims them, and the seed must not be named or described as
   "PBR". If imported geometry lacks usable normals, that is reported as a
   limitation of the seed input contract, not papered over.
3. **`cull_mode = None` for Phase 1.** Both faces rasterise. Rationale:
   the first slice's risks are import correctness (bounds, transforms,
   index/vertex layout) and the golden path itself; adding a winding
   assumption (`front_face` vs imported winding after any coordinate
   conversion) on top would make an invisible mesh ambiguous — bad import
   or bad culling? — and stall the gate. Cost accepted for the seed only:
   overdraw, and winding bugs stay hidden. **Revisit trigger:** once the
   golden path is verified and imported winding is pinned by test, enable
   `Some(Face::Back)` with the matching `front_face`, with a negative test
   (reversed winding renders differently), before any editor-viewport
   correctness claim. Double-sided materials later become an explicit
   per-material decision, not this global default.
4. **Golden path is PPM-first.** Tight RGBA unpack → binary PPM P6
   interchange (no encoder dependency), in-memory RGBA comparison
   authoritative (PPM drops alpha), exact match for clear pixels,
   per-backend object tolerances TBD from first real render data
   (protocol note). PNG only later, when an encoder dependency is chosen.
5. **Shader-error fallback is PLANNED work, adopted as policy now.**
   Spec §7: keep previous known-good shader on invalid edits, show compiler
   diagnostics, and use magenta fallback **only when no valid variant
   exists** — magenta is a last resort that must never hide diagnostics.
   Honest current gap: in the present code, invalid WGSL surfaces as a wgpu
   pipeline error; there is no keep-known-good logic and no magenta
   fallback yet. Phase 1's seed shader is fixed at compile time, which
   bounds (but does not remove) the risk; implementing the fallback is
   Phase 1 gate work tracked as PLANNED, not a reason to claim it done.

## Alternatives considered

- **Windowed-first (rejected for Phase 1).** A windowed viewport first
  cannot be exercised headlessly: it needs a display session, cannot assert
  presented pixels in a test, and the existing clear window was deliberately
  not launched on the user desktop (IMPLEMENTED-UNVERIFIED). It also
  entangles the first render with surface format/present-mode variance.
  Revisit immediately after the offscreen path verifies — windowed becomes
  presentation of an already-proven pipeline.
- **Native Vulkan via `ash` (rejected Phase 1).** See ADR-0003: ties the
  slice to one backend, forfeits wgpu's Metal/D3D12/GL/WebGPU targets, and
  burns the portability budget Phase 1 needs. Future native tier remains a
  candidate via a new ADR if a verified need appears.
- **Full PBR seed now (rejected/deferred).** Spec §7 Desktop-High PBR needs
  material/texture/IBL/HDR infrastructure the seed does not have; building
  it now would delay the actual Phase 1 gate (imported mesh, golden image)
  and invite tier dishonesty. Lambert-lite proves the path; PBR arrives in
  its own phase with its own evidence.
- **Culling from day one (rejected for the seed).** `Some(Face::Back)`
  requires imported winding and `front_face` to agree before the first
  render has ever been seen; a mismatch yields a blank golden with no
  localisation. Deferred to the Decision 3 revisit trigger.
- **PNG goldens now (deferred, not rejected).** Requires choosing/verifying
  an encoder dependency for zero Phase 1 benefit over PPM; revisit when an
  image encoder is adopted for product reasons.

## Consequences and risks

- **Testable from the first render:** a failing golden produces an actual
  PPM diff on a headless host — the Phase 1 gate becomes assertable rather
  than eyeballed (but see the adapter matrix: only NVIDIA/Vulkan is
  device-verified today; GL goldens wait for a GL device).
- **Driver variance is structural:** per-adapter-backend baselines and
  manifest-recorded driver/toolchain are mandatory; a driver update is a
  baseline review, never a silent regeneration (spec §12.2).
- **Readback cost is test-only:** `MAP_READ` staging stalls the queue; the
  seed must not leak this pattern into the per-frame windowed path.
- **Cull-none hides winding bugs** until the revisit trigger fires; the
  limitation is recorded here and in the adapter matrix notes so nobody
  mistakes seed visibility for winding correctness.
- **Lambert-lite must not be relabelled:** any doc/UI calling the seed
  "PBR" is a defect against this ADR and spec §7 tier honesty.
- **Shader fallback gap remains open** until implemented: invalid WGSL =
  pipeline error today. Diagnostics visibility is a Phase 1 gate item,
  tracked PLANNED in the adapter matrix.

## Revisit triggers

- Offscreen slice lands and is lead-verified (or fails): update adapter
  matrix + golden protocol with real format/tolerance data; if readback
  fails on Vulkan/NVIDIA, revisit this ADR before proceeding.
- Imported winding pinned by test, or backface artefacts/perf measured:
  enable backface culling per Decision 3.
- Material system/textures arrive: supersede lambert-lite scope (still not
  "PBR" until the Desktop-High feature list is actually implemented).
- Shader editing/hot-reload work starts: implement keep-known-good +
  diagnostics + magenta-last-resort per spec §7.
- Second adapter/backend verified (GL device, or any non-Linux host):
  add its golden baseline set and matrix rows; consider the native-tier
  question only via ADR-0003's trigger.
