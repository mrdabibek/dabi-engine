# Research — Web/wasm target feasibility probe (Phase 6 de-risk, Agent G11)

Retrieval date for every external claim: **2026-12-11**.
Rule: versions/behaviors below are only what was actually run or fetched on
that date — host commands (verbatim logs in `/tmp/opencode/web-probe/logs/`),
the locally installed registry manifests of the workspace pins
(`wgpu 30.0.2`, `winit 0.30.13`, `pollster 1.0.3`), the crates.io API, and
headless Chromium runs against scratch apps in `/tmp/opencode/web-probe/`
(`mini-winit/`, `mini-wgpu/`, `www/`; sources + logs kept). **No workspace
code was changed by this probe**; all workspace checks ran with `--locked`
and `Cargo.lock` stayed unmodified (verified by `git status` at the end —
the one dirty file during the probe, `crates/dabi_editor/src/lib.rs`, is
parallel-agent work, untouched here). One tool install was performed,
into the scratch tree only: `wasm-bindgen-cli 0.2.130` under
`/tmp/opencode/web-probe/cli-root/` ( §5.1).

Scope anchors (read before probing):

- Spec §11 line 374: "Web WASM/WebGPU and reduced compatibility mode …
  browser restrictions affect threading, networking, audio, filesystem
  and GPU capabilities. Do not bypass or fake them"; line 378: `doctor`
  reports missing prerequisites.
- Spec §4 line 125: "`wgpu` + `winit` … WebGPU primary on web, reduced
  WebGL2 fallback when feasible. No claim of identical capabilities
  across these backends."
- `crates/dabi_platform/src/lib.rs`: the desktop runner
  `run_windowed_full` (line 674) builds `EventLoop::new()` (line 685)
  and `run_windowed_on_loop` drives `ApplicationHandler`; it also has
  the Android sibling `run_windowed_full_android` (line 736) — the
  target-conditional-entry pattern a web entry would mirror.
  `resumed()` obtains adapter/device via `pollster::block_on`
  (lines 509, 524) and `device_from_adapter` requests
  `Limits::default()` (line 179). Both matter on web (§6.3).
- `crates/dabi_runtime/src/lib.rs`: `load_scene_from_glb_bytes`
  (line 242) and `load_scene_from_pak` (line 276) are already
  byte-based (no filesystem), while `load_scene_any` (line 198) reads
  `std::fs`. The Android entry embeds GLB bytes (`embedded_demo_scene`)
  and runs the same `player_callbacks` closures — the shape a web
  entry would reuse, fed by `fetch()` instead of `include_bytes!`.
- Prior probes: `docs/research/android-target-probe.md` §3 probe 5
  (wasm32 leaf crates PASS); `docs/research/luau-mlua-probe.md` §9
  (mlua wasm FAIL `'climits'/'string.h' file not found`, no sysroot;
  luau-rs wasm type-check PASS).

**Verdict: GO for a Phase-6 web *compile + WebGL2-fallback runtime*
first slice; WebGPU execution in headless Chromium on this host is
BLOCKED (host/browser, not code — §5.3), and three compile-time
blockers plus two runtime-shape blockers must be designed around
(§6): (1) `dabi_import`/ufbx and `dabi_script`/mlua fail the wasm
check for want of a C/C++ sysroot, which transitively blocks
`dabi_runtime`; (2) `dabi_platform` compiles for wasm as-is but its
`pollster::block_on` + `Limits::default()` device path cannot run
correctly in a browser as written. Everything else probed — including
`dabi_render`, `dabi_physics`, `dabi_audio` with `cpal` — type-checks
for `wasm32-unknown-unknown` today with zero workspace changes.**

## 1. Host verification (verbatim, 2026-12-11)

| Item | Observed |
|---|---|
| rustc / cargo | `1.100.1 (20ddd0171 2026-11-25)` / `1.100.1` |
| rustup targets installed | `aarch64-linux-android`, **`wasm32-unknown-unknown`** (verified present, as G7 left it — no install needed), `x86_64-unknown-linux-gnu` |
| `wasm-bindgen`, `trunk`, `wasm-opt` | all **absent** from PATH at probe start (`which` miss ×3) |
| `emcc` | absent; `clang`/`clang++` present (`/usr/bin`) — the sysroot-less cross-compile that fails in §3 |
| browsers | `/usr/bin/chromium` → **Chromium 158.0.8127.88 (Arch Linux)**; `/usr/bin/firefox` → **161.0**; `chromium-browser`, `google-chrome(-stable)` absent |
| python3 / PIL | present; Pillow import OK (used for §5.3 pixel counts) |

Headless runs used `--headless=new` only (no GUI window on the user
desktop), served from `python3 -m http.server 8791` over the scratch
`www/` dir, killed after the runs.

## 2. Census (crates.io API + registry manifests, 2026-12-11)

| Crate | Latest stable | `rust_version` | License | Note |
|---|---|---|---|---|
| `wasm-bindgen` | **0.2.130** (2026-10-30) | 1.81 | MIT OR Apache-2.0 | satisfied by rustc 1.100.1; already the resolved version in the workspace lock (via wgpu/winit wasm deps) |
| `wasm-bindgen-cli` | **0.2.130** (matching) | 1.86 | MIT OR Apache-2.0 | version must match the `wasm-bindgen` crate; installed into scratch root in §5.1 |
| `web-sys` | **0.3.107** | 1.81 | MIT OR Apache-2.0 | already resolved in lock; only needed directly if engine code touches DOM/canvas APIs itself |
| `js-sys` | 0.3.107 | 1.81 | MIT OR Apache-2.0 | transitive (wgpu/winit) |
| `wgpu` | 31.0.1 upstream; **workspace pin 30.0.2** stays (ADR-0008 egui coupling) | 1.87 (31.x) | MIT OR Apache-2.0 | features read from the 30.0.2 registry manifest, below |
| `winit` | **0.30.13** stable (= workspace pin); 0.31 is beta only | 1.88 (stable-line field) | Apache-2.0 | no web feature exists-opt-in; see below |
| `trunk` | 0.22.2 | 1.96.1 | MIT/Apache-2.0 | absent on host; **not installed** — bindgen CLI + hand-written `index.html` sufficed for the probe (§5); trunk remains an ergonomics choice for the slice, pin to re-verify then |

`wgpu 30.0.2` features (registry `Cargo.toml`, verbatim-relevant):

```text
default = ['std', 'parking_lot', 'dx12', 'metal', 'gles', 'vulkan', 'wgsl', 'webgpu']
web     = ['dep:wasm-bindgen', 'dep:js-sys', 'dep:web-sys', 'wgpu-types/web']
webgpu  = ['web', 'naga?/wgsl-out', 'dep:wasm-bindgen-futures', 'web-sys/Document', …]
webgl   = ['web', 'wgpu-core/webgl', 'dep:wgpu-hal', 'dep:smallvec']   # NOT in default
gles    = ['wgpu-core?/gles']
```

So on wasm today the workspace wgpu compiles **WebGPU-only** (default
`webgpu`); the WebGL2 fallback is one additive feature (`webgl` →
`wgpu-core` + `wgpu-hal`/glow GLES-over-WebGL2) that the first slice
would enable target-scoped (§7, ADR-0013). Wasm-target deps in the
manifest pin `wasm-bindgen 0.2.127` / `web-sys 0.3.104` floors;
resolution lands on 0.2.130 / 0.3.107 in this lock.

`winit 0.30.13` features (registry manifest): `default = [rwh_06, x11,
wayland, wayland-dlopen, wayland-csd-adwaita]` plus opt-ins
`android-game-activity`, `android-native-activity`, `mint`, `rwh_04/05`,
`serde`, wayland variants. **There is no `web` feature to enable** —
the wasm support is unconditional target deps
(`cfg(target_family = "wasm")`: `js-sys`, `wasm-bindgen`,
`wasm-bindgen-futures`, `web-time`, `web-sys` with a feature list
including `HtmlCanvasElement`; plus atomics-target `atomic-waker`/
`concurrent-queue`). The web platform module
(`src/platform/web.rs`) offers `WindowExtWebSys::canvas()` and
`WindowAttributesExtWebSys::with_canvas()` — either supply a canvas
(an engine-owned `<canvas id=…>` in the page shell) or let winit
create one and retrieve it. Probe §4 confirms the default-feature
build compiles for wasm unchanged.

## 3. Build matrix — `cargo check --target wasm32-unknown-unknown --locked`

All runs from the workspace root, 600 s timeout each; logs in
`/tmp/opencode/web-probe/logs/{leaf,physics,render,platform,import,
script,runtime,audio,audio_cpal}.log`. First errors verbatim (core
lines); successes cite the `Finished` line.

| # | Crate(s) | Result | Evidence |
|---|---|---|---|
| a | `dabi_core dabi_math dabi_ecs dabi_asset_types dabi_anim dabi_commands dabi_jobs` (one command) | **PASS** (exit 0, 4.19 s) | `Checking dabi_jobs/dabi_commands/dabi_asset_types/dabi_math/dabi_anim … Finished dev profile` |
| b1 | `dabi_physics` | **PASS** (exit 0, 18.35 s) | `Checking rapier3d v0.36.1 … Checking dabi_physics … Finished` (pure-Rust Rapier as expected) |
| b2 | `dabi_render` | **PASS** (exit 0, 23.20 s) | compiles `wasm-bindgen v0.2.130`, `web-sys v0.3.107`, `winit v0.30.13`, `wgpu v30.0.2`, then `Checking dabi_platform … dabi_render … Finished` |
| b3 | `dabi_platform` | **PASS** (exit 0, 0.19 s, cached from b2) | `Finished dev profile` — contrary to the pre-probe expectation, no missing-feature/sysroot failure: winit 0.30.13's wasm backend is unconditional (§2). Compile-only; runtime shape is §6.3 |
| b4 | `dabi_import` | **FAIL** (exit 101) | ufbx C cross-compile, verbatim below |
| b5 | `dabi_script` | **FAIL** (exit 101) | mlua-sys/Luau C++ cross-compile, verbatim below (re-confirms G6 §9 on this host today) |
| b6 | `dabi_runtime` (lib) | **FAIL** (exit 101) | **not** the platform: the ufbx build script via `dabi_import` (transitive). In the same run `dabi_scene_types`, `dabi_anim`, `dabi_scene`, `web-sys` already showed clean `Checking` lines before the abort |
| + | `dabi_audio` (default), `dabi_audio --features cpal` | **PASS** both (1.63 s / 7.08 s) | cpal 0.18.2 compiles for wasm (its web backend); runtime behaviour (AudioContext gesture policy) unprobed — §6.4 |

b4 first error (verbatim core):

```text
warning: ufbx@0.11.7: ufbx/ufbx.h:106:12: fatal error: 'assert.h' file not found
error: failed to run custom build command for `ufbx v0.11.7`
error occurred in cc-rs: command did not execute successfully …: "clang" … "--target=wasm32-unknown-unknown" … "-c" "ufbx/ufbx.c"
```

Root cause: `cc` drives host `clang --target=wasm32-unknown-unknown`
with no sysroot/libc headers on this host (no `emcc`, no wasi-sdk) —
the same shape as Android probe 3a but with no NDK-style wrapper to
point at. Re-verified identical on re-run inside b6.

b5 first errors (verbatim core):

```text
cargo:warning=…/luau/Ast/include/Luau/Location.h:4:10: fatal error: 'climits' file not found
cargo:warning=…/luau/Common/include/Luau/Common.h:4:10: fatal error: 'string.h' file not found
error: failed to run custom build command for `mlua-sys v0.14.0`
error occurred in cc-rs: … "clang++" "…" "--target=wasm32-unknown-unknown" "-std=c++17" …
```

Exactly the G6 §9 failure, reproduced — mlua-on-wasm stays BLOCKED
pending a wasi-sdk/emscripten sysroot probe; luau-rs (pure Rust,
wasm check PASS in G6) remains the only probed candidate behind the
`dabi_script` facade.

## 4. Mini-probe — winit 0.30.13 on wasm (scratch, §2c)

`/tmp/opencode/web-probe/mini-winit/`: `winit = "=0.30.13"`,
`wgpu = "=30.0.2"` (workspace pins, default features), a minimal
`ApplicationHandler` mirroring `dabi_platform`'s shape.

```text
$ cargo check --manifest-path /tmp/opencode/web-probe/mini-winit/Cargo.toml --target wasm32-unknown-unknown
    Checking winit v0.30.13 … Checking wgpu v30.0.2 … Checking mini-winit …
    Finished dev profile in 35.31s        EXIT:0
```

Outcome: **winit compiles for wasm with default features; there is no
web feature to flip** (the desktop `x11`/`wayland` defaults are
target-gated away on wasm). This run was check-only — a winit window
was not executed in a browser (§6.3 is about `dabi_platform`'s
specific async shape, not winit's).

## 5. Headless browser run (scratch wgpu clear app)

### 5.1 Tooling decision

`wasm-bindgen-cli` absent, `trunk` absent, `wasm-opt` absent. Per the
timebox rule: installed the pinned CLI into the scratch tree only —

```text
$ cargo install wasm-bindgen-cli --version 0.2.130 --locked --root /tmp/opencode/web-probe/cli-root
    Finished release profile in 53.55s
    Installed package wasm-bindgen-cli v0.2.130 (…/cli-root/bin/wasm-bindgen …)
$ …/cli-root/bin/wasm-bindgen --version
wasm-bindgen 0.2.130
```

53 s ≪ 10 min ⇒ proceed. No trunk install needed: `wasm-bindgen
--target web` + a hand-written `index.html` produced the runnable
bundle. (Release-size note: debug `mini_wgpu.wasm` was 17–18 MiB
unstripped — not a size claim for any future slice; `--release`
numbers are unprobed.)

### 5.2 The scratch app

`/tmp/opencode/web-probe/mini-wgpu/` (cdylib): wgpu 30.0.2 clear to
linear `(0.1, 0.9, 0.2, 1.0)` on an 800×600 `<canvas id="c">`, status
written into `#status` for `--dump-dom` diagnosis. Two build variants
were run (WebGPU-first, then WebGL2 fallback), because the first
diagnosed a real wgpu-30 web-instance trap (§6.2).

### 5.3 Results

**WebGPU variant** (default features = `webgpu`): builds; in headless
Chromium the JS runs to completion and reports, verbatim:

```text
ERR request_adapter: No suitable graphics adapter found; noop support not compiled in, vulkan support not compiled in, metal support not compiled in, dx12 support not compiled in, gl support not compiled in, webgpu found no adapters
```

A browser-level check page (`www/gpu-check.html`, raw JS, no Rust)
under four flag sets (`--use-angle=swiftshader`,
`--use-angle=swiftshader-webgl`, default, and
`--enable-features=Vulkan,WebGPUDeveloperFeatures,AllowSwiftShaderFallback
--disable-vulkan-surface`, all with `--enable-unsafe-swiftshader`)
agreed on every run:

```text
webgl2=WebGL 2.0 (OpenGL ES 3.0 Chromium) renderer=WebKit WebGL | webgpu adapter=NONE
```

i.e. `navigator.gpu` exists but `requestAdapter()` returns null in
headless Chromium 158 on this host under every tried flag set
(including the task-suggested `--use-gl=swiftshader`, which Chromium
rejected outright: `Requested GL implementation (gl=none,angle=none)
not found`). **WebGPU execution here is BLOCKED host-side; it is not
evidence against the code path, and no WebGPU screenshot claim is
made.**

**WebGL2 fallback variant** (`wgpu` + `webgl` feature;
`wgpu::util::new_instance_with_webgpu_detection`; device limits from
`adapter.limits()` — both changes were forced by real errors, §6.2):
headless Chromium (same flags, `--use-angle=swiftshader
--enable-unsafe-swiftshader`) reported:

```text
OK adapter=ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver) backend=gl driver= format=Rgba8UnormSrgb
```

Screenshot `/tmp/opencode/web-probe/shot-webgl.png` (820×700 window),
analyzed with Pillow (`logs/png-analysis.log`):

```text
size (820, 700)
distinct 211
(89, 243, 124) 480000 83.62%
(17, 17, 17) 88332 15.39%
pixel center (89, 243, 124)
```

480,000 px = exactly the 800×600 canvas. The color is the probe's
clear `(0.1, 0.9, 0.2)` after linear→sRGB conversion for the
`Rgba8UnormSrgb` surface (0.1→89, 0.9→243, 0.2→124 — verified
arithmetically). **PASS criteria met (fallback path): canvas-majority
pixel is the expected clear color, whole-canvas coverage.**

Software-rendering caveat (spec §12.1): SwiftShader pixels prove the
pipeline executes and presents; they are not GPU performance or
hardware evidence of any kind.

## 6. Blockers & traps found (for ADR-0013)

1. **C sysroots (compile):** `dabi_import` (ufbx C) and `dabi_script`
   (mlua/Luau C++) need a wasm C/C++ sysroot this host lacks (§3).
   `dabi_runtime` inherits the ufbx failure transitively. Options:
   (a) wasi-sdk/emscripten sysroot probe (heavy, future), or
   (b) feature/target-gate the import/script deps off for wasm and
   ship **cooked content only** — the runtime already loads
   `.dabipak` from bytes (`load_scene_from_pak`), and export-cook
   happens on desktop anyway. Recommendation: (b) for slice 1.
2. **wgpu-30 web instance trap (runtime, probed):** with
   `Backends::BROWSER_WEBGPU` in the descriptor (the default) and
   `navigator.gpu` present, the instance can *only* create WebGPU
   adapters ("If this is set and a `navigator.gpu` object is present,
   this instance will only be able to create WebGPU adapters" –
   `wgpu-types` instance docs) — so a WebGL2 fallback silently never
   engages. The supported shape is
   `wgpu::util::new_instance_with_webgpu_detection(desc).await`
   (probes for a real adapter, drops the flag if absent), used in §5.3.
   Related first error when limits were wrong:
   `request_device: Limit 'max_compute_workgroups_per_dimension' value 65535 is better than allowed 0`
   — WebGL2 has no compute units.
3. **`dabi_platform` async shape (runtime, by-construction):**
   `resumed()` does `pollster::block_on(request_adapter…)` and
   `block_on(request_device…)` (lib.rs:509/524). pollster's
   `block_on` parks the thread (`thread::park` loop, pollster
   1.0.3 source); wgpu's web futures resolve via JS promises, which
   need event-loop turns on the single browser main thread. As
   written this cannot complete on web (deadlock/panic — exact
   failure **not executed**, so unprobed as a runtime fact, but the
   mechanism is source-verified). Slice work: `#[cfg(target_family =
   "wasm")]` spawn-local async setup that configures the surface
   when the adapter promise resolves, mirroring the Android
   entry-split precedent. Also, `device_from_adapter` requests
   `Limits::default()` (lib.rs:179), which the WebGL2 backend
   rejects (§6.2 verbatim) — web needs `adapter.limits()` (or
   `Limits::downlevel_webgl2_defaults()` when the backend is GL).
   The scratch app only succeeded after both changes; the first
   (default-limits) attempt failed exactly that way.
4. **Audio (runtime, compile-PASS only):** `dabi_audio --features cpal`
   type-checks for wasm, but nothing here probed an `AudioContext`:
   browsers require a user gesture to start/resume audio, and cpal's
   wasm sink semantics are unverified. Slice 1: silent `NullSink`
   (already the runtime's fallback shape); a WebAudio sink is a
   separate probe. The offline mixer/decode path itself is pure Rust
   and checked fine (§3 `+` row, default features).
5. **Threading (runtime):** `dabi_jobs` pools `std::thread`
   workers (`crates/dabi_jobs/src/lib.rs:56,417`). The plain
   `wasm32-unknown-unknown` build has no atomics/SharedArrayBuffer;
   multi-worker pools need the atomics target-feature build **and**
   cross-origin-isolated serving (`Cross-Origin-Opener-Policy:
   same-origin` + `Cross-Origin-Embedder-Policy: require-corp`) —
   headers a static file server does not send by default (this
   probe's `python3 -m http.server` sent none, and slice-1 serving
   must not pretend otherwise). Slice 1 on web: single-threaded
   (pool of 1 / inline scope execution); threaded web is a later
   slice gated on a headers-serving test. Runtime behaviour of the
   pool on wasm was not executed — status below.
6. **Filesystem:** no `std::fs` content loads in a browser.
   `load_scene_any`'s path-based branches are desktop-only; the web
   entry must use the existing byte APIs (`load_scene_from_pak`,
   `load_scene_from_glb_bytes` — the latter still needs the ufbx
   blocker in §6.1 resolved or gated) fed by `fetch()` URL bytes.

## 7. Recommended first slice (input to ADR-0013)

1. **Toolchain pins:** `wasm-bindgen-cli =0.2.130` (must match the
   resolved `wasm-bindgen`); wasm-bindgen generation step documented
   (trunk evaluation optional, not required — §5.1 did without it).
2. **`dabi_platform` web entry:** target-scoped
   `wgpu` `webgl` feature for `cfg(target_family = "wasm")` (Android
   activity-feature precedent, desktop builds unaffected);
   `new_instance_with_webgpu_detection`; async (spawn-local) adapter/
   device setup replacing `pollster::block_on` on wasm only; limits
   via `adapter.limits()` (GL: `downlevel_webgl2_defaults()` floor);
   canvas via `with_canvas` from the page shell. Desktop/Android
   paths byte-unchanged (workspace gate re-run).
3. **Runtime wasm profile:** cooked-content-only — `.dabipak` bytes
   via `fetch()` → existing `load_scene_from_pak`; `dabi_import`/
   `mlua` deps feature-gated off on wasm (script: no-op/null profile
   behind the facade until the luau-rs probe). Embedded-demo GLB
   pattern (Android precedent) is the fallback if pak-loading needs a
   smaller step.
4. **Shell + gate:** `index.html` + generated pkg; headless-Chromium
   screenshot gate in the §5.3 shape (WebGL2/SwiftShader path is the
   CI-runnable gate today; WebGPU execution stays a named-device
   gate, BLOCKED in headless here). Audio: `NullSink` only.
   Jobs: single-threaded on web until COOP/COEP serving exists.

## 8. Status labels

- `wasm32-unknown-unknown` target present (no install needed) — **VERIFIED**.
- Leaf/physics/render/platform/audio(+cpal) wasm `cargo check` — **VERIFIED** (§3, exact commands; compile-only).
- `dabi_import`, `dabi_script` wasm check — **FAILED** (sysroot, verbatim §3); `dabi_runtime` — **FAILED** transitively via ufbx, root cause recorded (not the platform).
- winit 0.30.13 default-feature wasm check (mini-winit) — **VERIFIED** check-only (§4); winit **execution** in a browser — **NOT VERIFIED**.
- `wasm-bindgen-cli 0.2.130` install into scratch root (54 s) — **VERIFIED** (§5.1); `trunk`/`wasm-opt` — absent, not installed, not needed for the probe.
- Scratch wgpu clear app, WebGPU backend, headless Chromium — **BLOCKED** host-side (`webgpu found no adapters`, §5.3 ×5 flag sets).
- Scratch wgpu clear app, WebGL2 fallback, headless Chromium screenshot = expected clear color, whole canvas — **VERIFIED** (§5.3).
- `dabi_platform`/`dabi_runtime` **execution** on web — **BLOCKED/NOT VERIFIED** (async + limits shape §6.3; runtime crate also compile-blocked §6.1). cpal/WebAudio runtime — **NOT VERIFIED**. `dabi_jobs` threads on wasm — **NOT VERIFIED** (needs atomics build + COOP/COEP serving, §6.5).
- Release-size / perf on web — **NOT VERIFIED** (debug scratch sizes only; SwiftShader is software rendering).

Logs retained: `/tmp/opencode/web-probe/logs/{leaf,physics,render,
platform,import,script,runtime,audio,audio_cpal,mini-winit-default,
mini-wgpu-build*,bindgen*,install-wasm-bindgen-cli,chromium-*,
chrome-*,png-analysis}.log`, screenshot `shot-webgl.png`, scratch
crates `mini-winit/`, `mini-wgpu/`, served page `www/`.
