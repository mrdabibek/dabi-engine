# ADR 0013 — Web target: WebGPU-first wasm runtime with WebGL2 reduced-compatibility fallback, cooked-content profile

Status: **ACCEPTED** (2026-12-11, lead decision on G11 probe evidence in
`docs/research/web-wasm-probe.md`: wasm32 check matrix, winit
default-feature mini-probe, headless-Chromium WebGL2 clear-color
screenshot PASS, headless WebGPU BLOCKED host-side). Lead accepts the
cooked-content profile + limits-negotiation/async-entry prerequisites as
scoped in the first slice below.
Scope/gates: spec §11 line 374 (Web WASM/WebGPU + reduced
compatibility mode; browser restrictions on threading/audio/
filesystem/GPU — do not bypass or fake), §4 line 125 (wgpu+winit;
WebGPU primary on web, reduced WebGL2 fallback when feasible, no
identical-capabilities claim), §4 line 129–130 (browser audio needs
platform handling; validate web toolchain/JIT restrictions, never
assume identical builds).
Evidence anchors: `crates/dabi_platform/src/lib.rs` (`run_windowed_full`
line 674, `pollster::block_on` lines 509/524, `Limits::default()`
line 179, Android entry-split precedent line 736);
`crates/dabi_runtime/src/lib.rs` (byte-based `load_scene_from_pak`
line 276, `load_scene_from_glb_bytes` line 242, fs-based
`load_scene_any` line 198, Android embedded-demo entry);
`crates/dabi_jobs/src/lib.rs:56,417` (std::thread pool).
Prior ADRs: 0008 (wgpu pinned 30.0.2 — this ADR does not float it),
0010 (scripting: mlua native profile, luau-rs future candidate),
0011 (audio: cpal opt-in + silent fallback).

## Context

- **Compile feasibility is proven, runtime feasibility is split.**
  With zero workspace changes, `cargo check --target
  wasm32-unknown-unknown --locked` passes for leaf crates,
  `dabi_physics`, `dabi_render`, `dabi_platform`, and `dabi_audio`
  (incl. `cpal`). It fails for `dabi_import` (ufbx C:
  `'assert.h' file not found`) and `dabi_script` (mlua/Luau C++:
  `'climits'/'string.h' file not found`) — host `clang` has no wasm
  sysroot — and `dabi_runtime` inherits the ufbx failure
  transitively. winit 0.30.13 needs **no** web feature: its wasm
  backend is unconditional target deps, and a default-feature
  mini-crate checked clean (research §3–§4).
- **A real browser rendered through wgpu — via the fallback, not
  WebGPU.** Headless Chromium 158 (SwiftShader): `navigator.gpu`
  present but `requestAdapter()` = null under five flag sets, while
  raw WebGL2 works. A scratch clear-color app built on wgpu 30.0.2 +
  `webgl` feature + `new_instance_with_webgpu_detection` +
  `adapter.limits()` presented the exact expected clear color over
  the full 800×600 canvas (480,000 px, research §5.3). WebGPU
  execution is therefore **BLOCKED in headless on this host**, not
  disproven; the WebGL2 path is executable evidence today.
- **Two wgpu-30 web traps were hit and fixed in the scratch app**
  (research §6.2): (1) a descriptor containing `BROWSER_WEBGPU`
  (the default) with `navigator.gpu` present creates WebGPU-only
  instances — the fallback never engages unless
  `new_instance_with_webgpu_detection` drops the flag after a real
  adapter probe; (2) `Limits::default()` is rejected by the WebGL2
  backend (`max_compute_workgroups_per_dimension … allowed 0`).
  `dabi_platform` currently does both (default descriptor via
  `new_without_display_handle`, `Limits::default()` at line 179).
- **`dabi_platform`'s setup shape cannot run in a browser as
  written.** `resumed()` resolves adapter/device with
  `pollster::block_on`, which parks the thread; wgpu web futures
  resolve through JS promises needing event-loop turns on the single
  main thread. The web entry must await asynchronously and configure
  the surface on resolution (exact runtime failure of the current
  shape was not executed — mechanism is source-verified, research
  §6.3). The Android `run_windowed_full_android` split is the
  in-repo precedent for a target-specific entry funneling into the
  same runner.
- **Browser restrictions are structural, not flags to flip**
  (spec §11): no filesystem (assets arrive via `fetch()` bytes),
  audio behind user-gesture/AudioContext policy, worker threads
  behind atomics builds + COOP/COEP cross-origin-isolation headers.
  `dabi_jobs` pools `std::thread` workers; the slice-1 web profile
  is therefore single-threaded.

## Decision (PROPOSED)

### 1. Backend order: WebGPU primary, WebGL2 fallback, honestly detected

Build wgpu 30.0.2 for wasm **with** the `webgl` feature enabled
target-scoped (`[target.'cfg(target_family = "wasm")'.dependencies]`
in `dabi_platform`, mirroring its Android activity-feature pattern —
desktop feature sets unchanged). Instance creation on web uses
`wgpu::util::new_instance_with_webgpu_detection` so a browser with a
real WebGPU adapter gets WebGPU, and a browser where
`requestAdapter()` yields none falls back to the GL/WebGL2 backend.
No capability claim is carried across backends (spec §4): WebGL2 has
no compute — feature/limit negotiation already exists in
`AdapterReport`; device requests use `adapter.limits()` (GL floor:
`Limits::downlevel_webgl2_defaults()`), never bare
`Limits::default()` on web.

### 2. Platform entry: async web setup fused into the existing runner

Add a `cfg(target_family = "wasm")` entry beside
`run_windowed_full_android`: same `WindowedApp` handler and draw/
events/exit semantics, but adapter+device+ surface configuration
happen in a `spawn_local` async block (no `pollster::block_on` on
wasm); the canvas comes from the page shell via
`WindowAttributesExtWebSys::with_canvas` (winit 0.30.13
`platform::web`). `EventLoop::new()` stays the desktop/Android
shape; the web entry must be verified against winit's web event-loop
lifecycle in the slice (compile is proven; execution is not —
research §8).

### 3. Content profile: cooked bytes over fetch(), no importers/scripting in slice 1

The web runtime loads a `.dabipak` (desktop-cooked, per the export
model) fetched as URL bytes into the existing
`load_scene_from_pak` — no filesystem, no importer in the wasm
binary. Consequences, made explicit rather than hidden:

- `dabi_import` (ufbx) and `dabi_script` (mlua) are feature/target-
  gated **off** for wasm in slice 1; `dabi_runtime`'s GLB-bytes and
  fs paths stay desktop/Android. A wasi-sdk/emscripten sysroot
  probe for the C/C++ crates is a separate future decision; until
  then mlua-on-web remains BLOCKED (research §3, G6 §9).
- Scripting on web, when scheduled, swaps behind the existing
  `dabi_script` facade to the pure-Rust luau-rs candidate (G6 probe:
  wasm check PASS, execution unprobed) under its own probe — never a
  silent mlua substitution.
- Audio slice 1 is the existing silent `NullSink` fallback (cpal's
  wasm compile is proven; AudioContext behavior is not). A WebAudio
  sink is a follow-up probe, per spec §4's browser-audio handling.

### 4. Threading: single-threaded web profile until COOP/COEP serving exists

Slice 1 runs `dabi_jobs` as a 1-worker/inline pool on wasm. A
threaded build (atomics target features + `Cross-Origin-Opener-Policy:
same-origin` / `Cross-Origin-Embedder-Policy: require-corp` headers
on the serving side) is a later slice gated on a headers-serving
headless test. Serving without the headers must not claim threads.

### 5. Toolchain & shell

Pin `wasm-bindgen-cli =0.2.130` (matches the resolved
`wasm-bindgen` 0.2.130) for the bindgen step generating the JS glue
from the cdylib; `index.html` shell is engine-shipped static content
(canvas + status + module import). Trunk (absent on the probe host;
0.22.2 latest at census) is an optional ergonomic wrapper to decide
in the slice — the probe proved bindgen+static shell sufficient.
`dabi doctor` gains the web prerequisites (wasm target installed,
bindgen CLI version) in the slice, per spec §11.

## First slice (acceptance shape)

1. `dabi_platform` wasm entry per Decisions 1–2 (desktop/Android
   byte-unchanged; workspace fmt/clippy/test/check gate green).
2. `dabi_runtime` wasm cdylib loading a desktop-cooked `.dabipak`
   via `fetch()` bytes → `load_scene_from_pak`, drawing through the
   existing `player_callbacks` closures (Decision 3 gating).
3. Page shell + bindgen step (Decision 5); jobs single-threaded,
   audio silent (Decisions 3–4).
4. **Gate (CI-spirit, headless):** serve the shell, headless
   Chromium `--use-angle=swiftshader --enable-unsafe-swiftshader`,
   screenshot pixel assertion = expected clear/render majority color
   over ≥ the canvas area, `--dump-dom` status OK — the exact shape
   proven in research §5.3 — **plus** a named WebGPU run (real
   browser/GPU) recorded as its own gate, BLOCKED until hardware
   evidence exists. No perf/size claims from debug or SwiftShader
   artifacts (spec §12.1).

## Alternatives considered

- **WebGPU-only (no `webgl` feature):** simplest, matches "WebGPU
  primary" — rejected for slice 1: headless/CI evidence today is
  WebGL2-only (research §5.3), and spec §4 asks for the reduced
  fallback "when feasible"; the probe shows it is.
- **wasi-sdk/emscripten sysroot now** to keep ufbx+mlua in the wasm
  binary: heavier toolchain than the slice needs; cooked-content
  export already removes the import need. Revisit only if in-browser
  GLB import becomes a product requirement.
- **Trunk as the build driver in slice 1:** rejected as a
  *requirement* (absent on host, unproven here, bindgen suffices);
  adopting it later is additive ergonomics.
- **Bypassing winit with a raw-canvas platform layer (as the scratch
  probe did):** rejected — `dabi_platform`'s `ApplicationHandler`
  runner, input forwarding and exit-flag semantics are the product
  surface; the web entry should extend, not fork, them (Android
  precedent).

## Consequences / deferred

- Web slice 1 ships no in-browser FBX/GLB import, no Luau scripting,
  no audible audio, no worker threads — each is a named follow-up
  probe/slice above, recorded BLOCKED/NOT VERIFIED in research §8
  rather than implied.
- wgpu stays pinned at 30.0.2 (ADR-0008); the `webgl` feature pull
  (wgpu-core/hal, glow) affects wasm builds only via target-scoping.
- Release artifact size and any WebGPU performance statement require
  release builds on named hardware (spec §12.1) — explicitly out of
  this slice's evidence.

## Addendum (2026-12-12) — Terrain through the web pak path: web loader VERIFIED, `dabi export` writer BLOCKED

Evidence gathered while extending `tools/build_web.sh --verify` with a
third (terrain-pak) headless phase:

- **Pak/scene addressing (exact):** the page URL is
  `/?scene=<pak-url>` where `<pak-url>` is a `fetch()` relative URL
  (e.g. `terrain.dabipak`); `crates/dabi_runtime/src/lib.rs`
  `scene_url_from_search` (line 730) parses `location.search`,
  `fetch_pak_scene` (line 2034) fetches the bytes, and
  `load_scene_from_pak` (line 700) resolves the scene either via the
  `export.json` manifest entry (`scene_key`) or, for handwritten packs
  with no manifest entry, by scanning for the first v1 `SceneFile`
  payload with meshes or a terrain spec.
- **Web loader expands terrain (VERIFIED against a handwritten pack):**
  a terrain-only `SceneFile` (empty `scene`, `TerrainSpec` defaults
  with `base_color [0.4, 0.8, 0.3, 1.0]`) packed as a single-entry
  scan pack (v1 layout per `crates/dabi_assets/src/pack.rs`) loaded in
  headless Chromium over HTTP as `?scene=terrain.dabipak`, logged
  `loaded terrain.dabipak (1 meshes)`, and rendered terrain pixels on
  the WebGL2/SwiftShader path (the wasm entry logs no adapter string;
  backend is WebGL2 by the `--use-angle=swiftshader` flags + the ADR
  probe above — never WebGPU headless on this host). Measured at
  800x600 screenshot size: clear 78.36%, non-clear 103,863 px
  (21.64%; native terrain demo 16,137/65,536 = 24.62% at 256x256),
  pale-green (`g>r+5, g>=b, g>80`) 63,852 px, red 0. Mechanism:
  `loaded_from_scene_file` (line 3012) expands `file.terrain` via
  `append_terrain_to_scene` before `finish_loaded`.
- **`dabi export` drops `TerrainSpec` (BLOCKED, the actual break):**
  exporting that same terrain-only project with
  `dabi export --target desktop` produced a pak whose scene payload
  has `"terrain"` absent and `meshes=0` (verified by unpacking the
  pak index/payloads, SHA-256 per entry). Cause:
  `crates/dabi_cli/src/lib.rs` `run_export_core` loads the start
  scene with `dabi_scene::load_scene` (line 2117, returns only
  `CanonicalScene`; `crates/dabi_scene/src/lib.rs:251-253` discards
  `.terrain`) and serializes with `dabi_scene::scene_to_json`
  (line 2166 in `run_export_core`;
  `crates/dabi_scene/src/lib.rs:117-120` wraps it in
  `SceneFile::new`, i.e. `terrain: None`, omitted on write). The
  exported terrain-only pak then fails the runtime's guided load
  with `"no meshes"` and the wasm entry falls back to the embedded
  demo (`crates/dabi_runtime/src/lib.rs:2152-2160`). In the extended
  `tools/build_web.sh --verify` run (2026-12-12): embedded PASS,
  pak PASS, terrain FAIL on all 3 attempts (pale-green 0 px,
  red 101,865 px = embedded fallback, console
  `failed to load scene: ...: no meshes`), script exit 1.
- **Required fix (lead follow-up, not done in the tools slice):**
  `run_export_core` should load the envelope
  (`dabi_scene::load_scene_file_envelope`,
  `crates/dabi_scene/src/lib.rs:268`) and serialize the envelope
  (`dabi_scene::scene_file_to_json`, line 132) so `TerrainSpec`
  survives into the pack; texture/audio cooking still reads the
  inner scene. Until then the `build_web.sh` terrain phase FAILS
  LOUDLY on the preserved-terrain assertion even though the browser
  loader path is proven — by design, so the gate cannot go green on
  a handwritten pak while the user-facing export path is broken.
