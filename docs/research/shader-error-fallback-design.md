# Shader-error fallback design (Phase 1 gate item, PLANNED)

Status: PLANNED — design note only, no code implemented. Date: 2026-12-11.
Scope: remaining Phase 1 gate item "shader-error fallback" (spec §13 Phase 1
gate). Policy source: spec §7 as adopted in `docs/adr/0004-render-seed.md`
Decision 5. This note records the proposed mechanism and which wgpu 31.0.1
facts were verified from docs.rs on 2026-12-11; everything not in the
"Verified from docs.rs" table below is NOT VERIFIED.

## Current state (VERIFIED from repo, 2026-12-11)

- `crates/dabi_render/src/lib.rs` (`OffscreenRenderer::new`, lines 327-395):
  the seed shader is a fixed embedded WGSL string compiled via
  `Device::create_shader_module`, and the pipeline via
  `Device::create_render_pipeline`. The in-code comment (lines 330-333)
  states that in wgpu 31 `create_render_pipeline` returns a handle directly
  (no `Result`), so shader/validation errors surface via wgpu's error
  reporting rather than a returned error. There is no keep-known-good logic
  and no magenta fallback.
- A repo grep on 2026-12-11 for `push_error_scope`, `on_uncaptured_error`,
  `get_compilation_info`, and `magenta` found no implementation in code —
  only documentation hits (`PROGRESS.md`, ADR-0004, adapter matrix) and the
  `create_render_pipeline` call above. So: invalid WGSL today surfaces as a
  wgpu validation/pipeline error with no fallback rendering.
- Risk is bounded but not removed: the Phase 1 seed shader is fixed at
  compile time (ADR-0004 Decision 5), so the gap bites only once shaders
  become authored/edited at runtime.

## Policy (spec §7, via ADR-0004)

> "Keep previous known-good shader on invalid edits; show compiler
> diagnostics, use magenta fallback only when no valid variant exists."
> (Master spec §7, line 277, quoted in ADR-0004.)

Consequences the design must honour:

1. An invalid edit must not blank or break rendering while a previously
   validated variant exists — the known-good pipeline stays bound.
2. Diagnostics must always be surfaced (editor/console), including when the
   known-good variant is kept and when magenta is used. Magenta must never
   hide diagnostics (ADR-0004 Decision 5).
3. Magenta is last-resort only: no valid variant has ever existed for that
   material/shader id (e.g. first-ever load of an invalid shader).

## Verified from docs.rs — wgpu 31.0.1 (fetched 2026-12-11)

| # | Claim | Source (URL, version) |
|---|---|---|
| V1 | `Device::create_render_pipeline(&desc) -> RenderPipeline` and `Device::create_shader_module(desc) -> ShaderModule` return handles directly; neither signature returns a `Result`. Pipeline/shader creation failure therefore cannot be observed from a return value. | https://docs.rs/wgpu/31.0.1/wgpu/struct.Device.html (wgpu 31.0.1) |
| V2 | `Device::push_error_scope(filter: ErrorFilter) -> ErrorScopeGuard` pushes a scope on the device's error-scope stack; all operations on the device or its resources have errors captured by the scope until popped. Scopes must be popped in reverse order; with the `std` feature the stack is thread-local (global without `std`); each error goes to the innermost scope matching its filter; dropping a guard without `pop()` pops the scope and drops captured errors. | https://docs.rs/wgpu/31.0.1/wgpu/struct.Device.html#method.push_error_scope (wgpu 31.0.1) |
| V3 | `ErrorFilter` variants: `OutOfMemory` (catch only out-of-memory), `Validation` (catch only validation errors), `Internal` (catch only internal errors). | https://docs.rs/wgpu/31.0.1/wgpu/enum.ErrorFilter.html (wgpu 31.0.1) |
| V4 | `ErrorScopeGuard::pop(self) -> impl Future<Output = Option<Error>>`. The pop takes effect immediately and the future need not be awaited before doing work outside the scope. Crucially: "Detailed shader creation errors are not returned via this function; they can be inspected via `ShaderModule::get_compilation_info`." The guard is neither `Send` nor `Sync`. | https://docs.rs/wgpu/31.0.1/wgpu/struct.ErrorScopeGuard.html (wgpu 31.0.1) |
| V5 | `Device::on_uncaptured_error(handler)` sets a callback "called for all errors that are not handled in error scopes"; detailed shader creation errors are likewise not provided to the handler and are available via `ShaderModule::get_compilation_info`. | https://docs.rs/wgpu/31.0.1/wgpu/struct.Device.html#method.on_uncaptured_error (wgpu 31.0.1) |
| V6 | `wgpu::Error` has `Validation { source, description }`, `OutOfMemory { source }`, `Internal { source, description }` variants. | https://docs.rs/wgpu/31.0.1/wgpu/enum.Error.html (wgpu 31.0.1) |
| V7 | `ShaderModule::get_compilation_info(&self) -> impl Future<Output = CompilationInfo>`; `CompilationInfo { messages: Vec<CompilationMessage> }`; `CompilationMessage { message: String, message_type, location: Option<SourceLocation> }` with `message_type` ∈ {`Error`, `Warning`, `Info`}. `SourceLocation { line_number (1-based), line_position (1-based, in UTF-8 bytes), offset (0-based bytes), length (bytes) }`. | https://docs.rs/wgpu/31.0.1/wgpu/struct.ShaderModule.html, …/struct.CompilationInfo.html, …/struct.CompilationMessage.html, …/enum.CompilationMessageType.html, …/struct.SourceLocation.html (wgpu 31.0.1) |

Fetched but not relied on (404, recorded for honesty):
`struct.ErrorFilter.html` and `struct.Error.html` do not exist (both are
enums in 31.0.1 — see V3/V6 correct URLs).

## Proposed mechanism (PLANNED — no code)

### Per-material/shader pipeline status tracking

Keep, per material/shader id, a status record (owned by the render layer):

- `active`: the currently bound pipeline — either the last validated
  candidate pipeline ("known-good") or the shared magenta fallback.
- `known_good: Option<pipeline + shader module + source hash>`: last
  candidate that passed validation; retained across failed edits.
- `diagnostics`: last candidate's messages mapped to an editor-facing
  diagnostic list (severity from `message_type`, location from
  `SourceLocation` — see V7; `line_position`/`offset`/`length` are in
  UTF-8 bytes, so an editor converting to character columns must convert,
  per V7's own warning).

### Candidate validation flow (on shader edit/load)

1. Create candidate `ShaderModule` from the new source (V1: handle only).
2. Push a `Validation` error scope (V2/V3), create the candidate
   `RenderPipeline`, then `pop()` the scope (V4). Await the pop future for
   `Option<Error>` (`Error::Validation` per V6 ⇒ candidate rejected).
3. Await `get_compilation_info()` on the candidate module (V7) and collect
   messages; any `Error`-type message also rejects the candidate — this is
   the only channel for detailed shader-creation diagnostics (V4/V5).
4. Only if both channels are clean: atomically replace `active` and
   `known_good` with the candidate, clear diagnostics (or keep warnings).
5. If rejected and `known_good` exists: keep `active = known_good`, store
   diagnostics, surface them in the editor. Rendering continues unchanged.
6. If rejected and no `known_good` has ever existed: `active = magenta
   fallback`, store diagnostics, surface them in the editor.

### Magenta fallback pipeline

A single pre-built unlit pipeline whose fragment stage outputs magenta
`(1.0, 0.0, 1.0, 1.0)`, sharing the seed's attributes/target format so any
mesh bound to the failed material still draws. It is created once at
renderer init and must itself be validated through the same flow at startup
(fail-fast if even magenta cannot be built — that is an engine defect, not
a user-shader error). Whether one shared magenta pipeline suffices for
every material's vertex layout/bindings is a design question for the
implementing slice (see NOT VERIFIED below).

### Editor diagnostics surface

Diagnostics from step 3 are stored per shader id and exposed through the
editor's console/log surface (Phase 3 editor; until then a log line is the
honest interim). Diagnostics are shown in both fallback branches (known-good
kept, and magenta) per policy point 2.

## Risks and constraints

- **Infallible handles (V1):** there is no `Result` to branch on; correctness
  depends entirely on doing steps 2+3 for every candidate. Skipping the
  error scope silently accepts invalid pipelines (they fail at draw time or
  produce validation spam via the uncaptured-error handler, V5).
- **Two diagnostic channels, neither sufficient alone:** the error scope
  reports validation-class failure but explicitly not detailed shader
  creation errors (V4); `get_compilation_info` gives shader messages (V7)
  but says nothing about pipeline-descriptor validation (bad layout/bindings
  vs shader). Both must be checked.
- **Thread-local scope stack (V2, V4):** with `std`, scopes are per-thread
  and the guard is `!Send`/`!Sync`, and pops must be LIFO. Candidate
  creation+pop must therefore happen on the owning render thread (or be
  serialized), and a forgotten `pop()` (guard dropped) silently discards
  the captured error — a failed candidate would look valid except for
  `get_compilation_info`. Discipline: always `pop()` and always check both
  channels; never hold a scope across frame boundaries.
- **Async futures (V4, V7):** both `pop()` and `get_compilation_info()`
  return futures. The pop "takes effect immediately" (V4), so work outside
  the scope may proceed before awaiting — but promoting a candidate to
  `active` must wait for both futures to resolve clean. How these futures
  are driven in the frame loop (task system vs direct executor) is for the
  implementing slice.
- **Magenta hiding bugs:** if magenta is ever shown while a known-good
  variant existed, that is a policy violation; the status record must make
  the branch taken observable in diagnostics/UI.

## NOT VERIFIED (no claim — needs a probe or the implementing slice)

- Runtime behaviour of the above on this host/backend: no code implements
  any of it yet; all of this section is design intent, not evidence.
- Whether `ErrorFilter::Validation` alone catches invalid-WGSL pipeline
  creation on the Vulkan/NVIDIA backend used for Phase 1, and whether
  `get_compilation_info` messages appear before or after pipeline creation
  errors — docs state the channels (V4/V7) but not their ordering/timing on
  a specific backend.
- Whether `get_compilation_info` on a *valid* module can still carry
  `Warning`/`Info` messages (assumed yes from V7's type design; untested).
- Whether a single shared magenta pipeline can cover all material vertex
  layouts/bind-group layouts, or per-layout variants are needed.
- Behaviour without the `std` feature (global scope stack, V2) — irrelevant
  unless a `no_std` render consumer appears.
- Whether the uncaptured-error handler (V5) should be installed at all, and
  what it should do with non-shader validation errors during normal frames.
- Any performance cost of error scopes / double channel checks (expected
  negligible at edit time, not per frame — unmeasured).

## Decision

Adopt the mechanism above as the PLANNED implementation route for the
Phase 1 shader-error fallback gate item: per-shader status tracking with
retained known-good, dual-channel validation (error scope +
`get_compilation_info`), magenta only when no valid variant exists, and
diagnostics always surfaced. No code is changed by this note; status stays
PLANNED in `docs/compatibility/adapter-matrix.md` until a slice implements
it and lead-verifies an invalid-edit test on a real adapter.
