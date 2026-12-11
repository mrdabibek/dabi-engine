# Research note — Phase 1 golden-render protocol (PROPOSED)

Status: **PROPOSED protocol** — written 2026-12-11, before any golden render
has run. No baseline image exists yet; no tolerance number below is measured.
Decision record: `docs/adr/0004-render-seed.md`. Capability status:
`docs/compatibility/adapter-matrix.md`. Spec basis: §12.2 line 418
("GPU: golden images for named scenes, fixed cameras/lighting/resolution/seed,
adapter-specific tolerances … Never regenerate baselines merely to make
regressions pass; review visual diff and reason").

Host evidence cited here is **lead-run, supplied by the Phase 1 lead**
(this note's author did not re-run the probe): `gpu_probe --headless` exit 0
on this host enumerated NVIDIA GeForce RTX 3070 Laptop GPU (DiscreteGpu,
backend=vulkan, driver NVIDIA, max_texture_dimension_2d=32768,
timestamp_queries=true) and AMD Radeon Graphics (backend=gl, Mesa,
max_texture_dimension_2d=16384); a device was requested successfully on the
first (NVIDIA/Vulkan) adapter. That proves enumeration/device on this host,
not offscreen rendering or readback — those remain PLANNED until the
offscreen slice lands and the lead verifies real output.

## Fetched sources (all fetched 2026-12-11, wgpu 31.0.1)

| # | URL | Result | Fact actually seen |
|---|---|---|---|
| 1 | https://docs.rs/wgpu/31.0.1/wgpu/constant.COPY_BYTES_PER_ROW_ALIGNMENT.html | Fetched OK | `pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256`. Description: "Buffer-texture copies must have `bytes_per_row` aligned to this number, unless `Features::UNRESTRICTED_BYTES_PER_ROW` is enabled." Does not apply to `Queue::write_texture`, only to `copy_buffer_to_texture()` / `copy_texture_to_buffer()`. |
| 2 | https://docs.rs/wgpu/31.0.1/wgpu/struct.TexelCopyBufferLayout.html | Fetched OK | `bytes_per_row: Option<u32>` — "Must be a multiple of 256 for `CommandEncoder::copy_texture_to_buffer` … unless `Features::UNRESTRICTED_BYTES_PER_ROW` is enabled. You must manually pad the buffer as if the image width is a multiple of 256." Worked examples seen: 256×256 RGBA8 → 1024; 32×16×8 RGBA8 → 128 padded to 256. `rows_per_image` is required if there are multiple images. |
| 3 | https://docs.rs/wgpu/31.0.1/wgpu/struct.BufferUsages.html | Fetched OK | `MAP_READ`: "Allow a buffer to be mapped for reading using `Buffer::map_async` + `Buffer::get_mapped_range`." If `Features::MAPPABLE_PRIMARY_BUFFERS` isn't enabled, the only other usage such a buffer may have is `COPY_DST`. `COPY_DST`: allows the buffer as destination of `CommandEncoder::copy_texture_to_buffer` (among others). |
| 4 | https://docs.rs/wgpu/31.0.1/wgpu/struct.TextureUsages.html | Fetched OK | `COPY_SRC`: "Allows a texture to be the source in a `CommandEncoder::copy_texture_to_buffer` … operation." `RENDER_ATTACHMENT`: "Allows a texture to be an output attachment of a render pass." |
| 5 | https://docs.rs/wgpu/31.0.1/wgpu/struct.CommandEncoder.html | Fetched OK | `copy_texture_to_buffer(source: TexelCopyTextureInfo, destination: TexelCopyBufferInfo, copy_size: Extent3d)` — "Copy data from a texture to a buffer." Adjacent `map_buffer_on_submit` docs seen: a buffer is mapped on submission, callback runs after GPU work completes, and while mapped the buffer cannot be used by other commands (GPU/CPU exclusive access). |
| 6 | https://docs.rs/wgpu/31.0.1/wgpu/struct.BufferDescriptor.html and …/struct.ImageCopyBuffer.html | **404** (initial guesses) | Neither name exists in 31.0.1; buffer descriptors are a type alias and the copy-layout type is `TexelCopyBufferLayout` (found via the crate index, rows 1–2). Recorded so nobody re-tries the guessed URLs. |

Alignment verdict: **256-byte `bytes_per_row` alignment VERIFIED** for
`copy_texture_to_buffer` (rows 1–2). Phase 1 will not enable
`UNRESTRICTED_BYTES_PER_ROW` to dodge it — padding is cheap at golden-image
sizes and the padded path is the portable one.

## Pipeline (how a Phase 1 golden image will be produced)

1. **Fixed scene/camera.** Named scene, fixed camera (position, orientation,
   FOV, near/far), fixed render size, fixed clear colour, fixed seed for any
   randomness, fixed light direction/intensity for the lambert-lite seed
   shader (ADR-0004). Nothing wall-clock- or animation-time-dependent.
2. **Offscreen target.** Render into an offscreen texture whose usages
   include `RENDER_ATTACHMENT | COPY_SRC` (semantics verified, row 4) so it
   can be both drawn to and read back. The exact texture format is recorded
   in the manifest (step 6); the protocol below is written for a 4-bytes-
   per-pixel RGBA8 target, and any other format must re-derive the row math
   and be re-recorded — NOT VERIFIED which format the in-flight slice picks.
3. **Staging buffer.** `bytes_per_row = align_up(width × 4, 256)` for RGBA8
   (the multiple-of-256 rule, rows 1–2). Buffer size =
   `bytes_per_row × height`. Usages `MAP_READ | COPY_DST`
   (`COPY_DST` permits it as a `copy_texture_to_buffer` destination and the
   `MAP_READ` page allows exactly that pairing when
   `MAPPABLE_PRIMARY_BUFFERS` is off, row 3).
4. **Copy + map.** Record render pass, then
   `CommandEncoder::copy_texture_to_buffer` (row 5) with the padded layout,
   submit, and map the staging buffer for reading (`map_async` /
   `get_mapped_range`, row 3). Readback stalls are acceptable for a golden
   test; this is not a per-frame path.
5. **Tight unpack.** From the mapped bytes, copy only `width × 4` bytes per
   row from offset `y × bytes_per_row`, discarding the padding. Padding is
   not image data and must never enter a baseline or a comparison. Validate
   the mapped length covers `bytes_per_row × height` before unpacking.
6. **PPM interchange.** Write a binary PPM (P6): header
   `P6\n<width> <height>\n255\n` followed by tight RGB triplets, rows in
   texture order (first row first). PPM is chosen because it needs **no
   encoder dependency**: it can be written/parsed by hand in tests and
   inspected with ordinary image tools. Its known loss: **alpha is dropped**.
   Therefore the in-memory tight-RGBA comparison (step 7) is authoritative
   and PPM is for inspection/interchange; the alpha channel must be checked
   before conversion, not assumed. PNG replaces PPM later, only when an
   encoder dependency has been chosen and verified — switching formats is a
   reviewed baseline change, never a silent one.
7. **Compare.** Parse the baseline PPM, unpack the fresh render the same
   way, and compare per the tolerance policy below, reporting max per-channel
   difference, mismatch count/extent, and first mismatch coordinates, and
   writing the actual render out for visual diff on failure.

## Tolerance policy — PROPOSED (numbers TBD after first real render)

| Pixel class | Proposed rule | Status |
|---|---|---|
| Clear/background | **Exact match required** in every channel (including alpha, checked in-memory before PPM conversion). A clear-colour change is a real change, not driver noise. | PROPOSED — to be confirmed against first real render data |
| Rendered-object interior | Per-channel absolute tolerance **TBD**: set only after the first real offscreen render exists, separately per backend (Vulkan baseline ≠ GL baseline ≠ cross-backend comparison). Until then, any mismatch fails and is reported with its magnitude. | PROPOSED, value NOT VERIFIED |
| Object edges / rasterised boundary | Same TBD rule, tracked separately in the failure report — edge pixels are where drivers legitimately differ most, and they must not be used to quietly widen the interior tolerance. | PROPOSED |
| Alpha (opaque seed scene) | Exact match required in-memory (expected 1.0 everywhere for the opaque phase-1 seed); PPM cannot represent it (see step 6). | PROPOSED |

Spec §12.2 also names SSIM/PSNR and semantic checks. For Phase 1 the
proposal is deliberately simpler: per-channel absolute difference + mismatch
count + a semantic sanity check (e.g. rendered-object pixel count > 0 and
inside the expected frame region). SSIM/PSNR are **not adopted** until a
metric implementation exists and is verified; quoting them now would be a
fabricated number.

**Baseline regeneration rule (from spec §12.2, binding):** never regenerate
baselines merely to make a regression pass. Regeneration requires an
explicit, deliberate action by a developer, a reviewed visual diff with a
stated reason (intended scene/shader change, or a deliberate driver/adapter
baseline change with the manifest updated), and a commit that shows the
diff. There is no such regeneration mechanism yet — creating one is part of
the offscreen slice, and its default must be "compare", not "overwrite".

## Naming, location, manifest

- Location: `fixtures/golden/` (to be created by the offscreen slice).
- File name: `fixtures/golden/<scene>_<adapter-backend>_<size>.ppm`,
  e.g. `fixtures/golden/glb_mesh_nvidia-rtx3070_vulkan_256x256.ppm`.
  `<scene>` is the named scene id; `<adapter-backend>` is a lowercase slug
  of the adapter name plus the backend token as reported by the probe
  (e.g. `nvidia-rtx3070_vulkan`, `amd-radeon_gl`); `<size>` is
  `<width>x<height>`. The filename is a human locator only — the manifest
  is authoritative.
- Manifest (PROPOSED `fixtures/golden/manifest.json`; encoding may change
  when the slice lands, fields may not silently shrink). One entry per
  baseline with at least: scene id, file name, width/height, texture
  format, clear colour, camera + seed + light parameters, adapter name /
  vendor / device / device_type / driver / driver_info / backend
  (verbatim probe fields), wgpu version, Rust toolchain, host OS/arch,
  date generated, tolerance rule applied, and the reason for the baseline.

## Determinism factors and driver variance

Fixed by protocol: camera, size, clear colour, seed, light, scene contents,
and (recorded in the manifest) texture format and any multisample/sampling
state, because those change edge pixels. Residual risk is driver/adapter
variance: Vulkan vs GL backends, NVIDIA proprietary vs Mesa, rounding in
colour conversion, depth precision, and rasterisation rules at edges can
all move object/edge pixels while clear pixels stay exact. Mitigation is
structural, not hopeful: separate baselines per adapter-backend, exact
clear pixels as the canary, and tolerance values derived from observed
first-render data per backend — never one global tolerance tuned until
failures disappear. A driver update on the same adapter is a baseline
review event (manifest driver field changes), not a silent overwrite.

## NOT VERIFIED (explicit)

- Offscreen render-to-texture + readback at runtime on any adapter —
  in progress by a sibling slice; PLANNED here until lead-verified.
- Which texture format the slice uses, and therefore whether the RGBA8 row
  math above is the final form.
- Every tolerance number (interior/edge) — TBD after first real render data.
- That clear pixels are in fact bit-exact across a driver update (proposed
  rule, untested).
- PPM parser/writer code, manifest file, regeneration mechanism — none exist yet.
- Any GL-backend golden: the AMD/Mesa adapter is enumeration-verified only;
  no GL device/render has been requested (see adapter matrix).
