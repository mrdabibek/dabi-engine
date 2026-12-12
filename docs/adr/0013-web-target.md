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

## Addendum (2026-12-12) — Headless WebGPU probe: adapter PRESENT under `--enable-unsafe-webgpu`, runtime render through it NOT verified (black canvas; raw swapchain backing fails)

Evidence gathered by a Chromium capability probe plus real-runtime
attempts under WebGPU flags on this host (Chromium 158.0.8127.88,
`/usr/bin/chromium`; probe pages served from loopback, every browser
run bounded). This supersedes the "headless WebGPU adapter is null"
wording in the Context section above for the *capability* question
only — it does not supersede the **render** verdict, which remains
WebGL2-fallback. (The terrain export break above is also fixed in-tree
now — `run_export_core` loads the envelope at
`crates/dabi_cli/src/lib.rs:2122` and serializes it at `:2172` — and the
accompanying full `tools/build_web.sh --verify` run passed all three
phases, terrain included, on attempt 1; see the script section below.)

- **Runtime intent (read-only, exact): the wasm runtime DOES attempt
  WebGPU first — flag experiments are not moot.**
  `crates/dabi_runtime/src/lib.rs` `wasm_start` (line 2199) →
  `wasm_main` (line 2222) → `dabi_platform::spawn_windowed_wasm`
  (line 2280). In `crates/dabi_platform/src/lib.rs`, wasm instance
  creation is `create_instance` (lines 178–185):
  `wgpu::util::new_instance_with_webgpu_detection(InstanceDescriptor::new_without_display_handle())`
  — wgpu 30.0.2's async detection actually requests an adapter through
  JS and only drops `BROWSER_WEBGPU` when none answers. The wasm setup
  then creates the canvas surface first and calls `request_adapter`
  (lines 943–949) with `power_preference: None`,
  `compatible_surface: Some(&surface)`, `force_fallback_adapter: false`,
  `apply_limit_buckets: false`; device limits are backend-negotiated
  (`limits_for_backend`, lines 202–208: GL →
  `downlevel_webgl2_defaults()`, other backends → `Limits::default()`).
  The `webgl` feature is enabled target-scoped on wasm
  (`crates/dabi_platform/Cargo.toml:32-33`), i.e. WebGL2 is the compiled
  fallback, not the primary request. Caveat: the `backend=` summary
  logged via `eprintln!` (`dabi_platform` line 694) does **not** surface
  in the Chromium console on wasm (passing WebGL2 runs lack it too), so
  the backend actually used headless is inferred from flags plus
  presence/absence of wgpu-hal's `"No available adapters."` console
  line — never from a logged backend string.
- **Capability matrix (probe page: `navigator.gpu.requestAdapter()` +
  `adapter.info`, `--headless=new --no-sandbox --dump-dom
  --virtual-time-budget=15000`, 800×600).** `navigator.gpu` exists in
  every case; only adapter resolution varies:

  | Extra flags | `requestAdapter()` | `adapter.info` |
  | --- | --- | --- |
  | (none — default headless) | `null` (+ console `"No available adapters."`) | — |
  | `--enable-unsafe-webgpu` | present | vendor `google`, architecture `swiftshader`, device/description `null` (masked) |
  | `--use-angle=vulkan --enable-unsafe-webgpu` | present (3/4 reruns; 1/4 dumps landed `PENDING` before the async resolve) | same masked SwiftShader info |
  | `--use-angle=swiftshader --enable-unsafe-webgpu` | present (3/3 reruns; first matrix attempt captured no console line) | same masked SwiftShader info |
  | `--enable-features=Vulkan --enable-unsafe-webgpu` | present | same masked SwiftShader info |
  | `--use-webgpu-adapter=swiftshader --enable-unsafe-webgpu` | present | same masked SwiftShader info; **no** unknown-flag warning in stderr |
  | `--enable-webgpu-developer-features --enable-unsafe-webgpu` | present | vendor `google`, architecture `swiftshader`, **device `0xc0de`, description `SwiftShader_Device_(Subzero)`** |

  `maxTextureDimension2D=8192`, subgroup size 4/4 in all present cases.
  `--enable-unsafe-webgpu` alone is sufficient; the
  developer-features flag only unmasks device/description. No tried
  flag produced an unknown-flag warning.
- **Real runtime under WebGPU flags: FAILS to render (VERIFIED-negative).**
  Serving the `dist-web` bundle built by `tools/build_web.sh` and
  loading `/` (embedded demo) headless at 800×600 with the best combo
  (`--enable-unsafe-webgpu --enable-webgpu-developer-features`), with
  `--enable-unsafe-webgpu` alone, with `--use-angle=vulkan` added, and
  with `--use-angle=swiftshader --enable-unsafe-swiftshader` added —
  2 attempts each — every screenshot is an unrendered canvas: clear
  0 px (0.00%), red 0 px, non-clear 100%, dominant color black
  (0,0,0) 439,989 px (the shell's canvas CSS background), console
  showing only `dabi_runtime wasm: no ?scene= param; loading embedded
  demo` (notably **without** the `"No available adapters."` line the
  fallback path emits, consistent with detection now succeeding) and
  no JS errors. The no-flags control in the same probe rendered the
  embedded demo normally (clear 156,685 px / 32.64%, red 79,704 px),
  and the script's pinned WebGL2/SwiftShader run measured clear
  153,750 px (32.03%), red 100,881 px — WebGPU-flagged runs are not
  that render. **Never claim WebGPU rendered from adapter presence;
  pixels + adapter were not both observed.**
- **Mechanism isolated with a raw WebGPU page (independent of the
  runtime):** `adapter=present`, `requestDevice()` OK, canvas context
  OK, preferred format `rgba8unorm` — then `getCurrentTexture()` fails
  headless on every tried flag set (with/without virtual-time):
  GPU-process `SharedImage` errors (`Could not find
  SharedImageBackingFactory … WebGPUSwapBufferProvider_…`,
  `CreateSharedImage: could not create backing`) and JS
  `OperationError: A valid external Instance reference no longer
  exists.`; screenshot shows no clear color. I.e. headless Chromium
  158 on this host can create a Dawn/SwiftShader WebGPU device but
  cannot back a WebGPU swapchain for presentation/screenshot. The
  runtime's exact stall point is not observable from console
  (`eprintln!` is invisible on wasm, above); a black canvas is
  consistent with a pre-`spawn_app` stall in `create_precreated_gpu`
  (`dabi_platform` line 933) and/or a surface configure/present
  failure — diagnosing which line is pointless until the raw
  swapchain works.
- **Decision: stay WebGL2-fallback for all verified rendering.**
  `tools/build_web.sh` verify phases are unchanged
  (`--use-angle=swiftshader --enable-unsafe-swiftshader`). The script
  gains an informational `webgpu_probe` section (best flags above;
  prints `webgpu_probe: adapter=<present|null|unknown> flags="..."`)
  that runs after the three render phases, reuses the live server,
  cleans up its probe page, and **never** affects the exit status.
  Flip it to a hard gate only when BOTH (a) the probe shows
  `adapter=present` AND (b) a WebGPU-flagged embedded render passes
  the same pixel gates as `verify_phase` (backend actually WebGPU,
  not merely an adapter existing) — the code comment says so.
- **Follow-ups (no runtime code changed in this slice):** (1) re-run
  the probe when a Chromium drops whose headless WebGPU swapchain
  SharedImage backing works (acceptance: the raw clear page
  screenshots its clear color), then re-attempt the runtime under the
  same flags; (2) if the canvas is still black then, instrument the
  wasm adapter path to log the backend summary via the web console
  (`console.log_1`, as `dabi_runtime` already does for scene loads)
  instead of `eprintln!`, and localize the stall between
  `create_precreated_gpu` (line 933) and surface configure (line 699);
  (3) a named-device WebGPU run (real browser/GPU) remains the gate
  for any WebGPU execution claim per Decision/Gate above — a future
  headless SwiftShader render would still not be a perf or
  capability claim (spec §12.1).
