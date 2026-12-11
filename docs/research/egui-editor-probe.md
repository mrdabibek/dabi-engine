# Research — egui editor stack feasibility (Phase 3 probe)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: versions/licenses/MSRV below are only what crates.io API / registry
`Cargo.toml` / docs.rs actually returned on that date; anything not fetched
is marked NOT VERIFIED. Compile probes were run **compile-only**
(`cargo build`, never `cargo run`) in `/tmp/opencode/egui-probe/` — no GUI
window was launched by this probe. Full build logs: `logs/probe-*.log`
there; probe `target/` dirs were deleted afterwards (/tmp is a 7.6 GiB
tmpfs on this host; three wgpu trees filled it — see §5).

Scope anchors (read before probing):

- Spec §4 line 127: "Editor: `egui` with compatible docking, multi-window/
  viewport and GPU integration. Do not tie exported gameplay to editor
  dependencies."
- Spec §9 (lines 305–319): Dabi Studio dockable workspace (central
  viewport, hierarchy, reflection Inspector, …); usability gate requires a
  *running* editor for screenshot/video artifacts.
- `crates/dabi_platform/src/lib.rs`: candidate host — `run_windowed`
  owns the winit `ApplicationHandler`, surface, `GpuDevice`
  (`wgpu::Device`/`Queue` of wgpu **31.0.1**), and presents after the
  caller's `DrawContext` callback returns `Ok`.
- ADR-0003: wgpu 31.0.1 + winit 0.30.13 accepted for Phase 1
  (wgpu 31.0.1 published 2026-12-05 per crates.io API).

Host/toolchain re-checked 2026-12-11: `rustc 1.100.1`, `cargo 1.100.1`,
Linux x86_64 (kernel 7.3.6-arch1-1); workspace `rust-version = "1.100"`,
edition 2024, root pin `wgpu = "31.0.1"`, `winit = "0.30.13"`.

## 1. Census (crates.io API with UA + `cargo search`, 2026-12-11)

Source: `GET https://crates.io/api/v1/crates/<name>` and
`.../crates/<name>/<version>/dependencies` (UA
`dabi-engine-egui-probe/0.1`), cross-checked with `cargo search`.

| Crate | Latest stable (date) | License (version object) | `rust_version` | Key dependency requirements | Downloads |
|---|---|---|---|---|---|
| `egui` | 0.38.0 (2026-12-01) | MIT OR Apache-2.0 | 1.95 | `epaint ^0.38.0` | 36,144,818 |
| `eframe` | 0.38.0 (2026-12-01) | MIT OR Apache-2.0 | 1.95 | `egui ^0.38.0`, `egui-wgpu ^0.38.0`, `egui-winit ^0.38.0`, `winit ^0.30.13`, `wgpu ^30.0` (wasm32 target dep; native wgpu comes via egui-wgpu) | 28,594,893 |
| `egui-wgpu` | 0.38.0 (2026-12-01) | MIT OR Apache-2.0 | 1.95 | `wgpu ^30.0`, `egui ^0.38.0`, `epaint ^0.38.0`, `winit ^0.30.13` (optional, `winit` feature) | 21,768,061 |
| `egui-winit` | 0.38.0 (2026-12-01) | MIT OR Apache-2.0 | 1.95 | `egui ^0.38.0`, `winit ^0.30.13` | 30,865,118 |
| `egui_dock` | 0.23.0 (2026-12-02) | MIT (only — see §4) | 1.95 | `egui ^0.38` (normal); `eframe ^0.38` (**dev**-dependency only) | 5,050,856 |
| `egui_tiles` | 0.19.0 (2026-12-02) | MIT OR Apache-2.0 | 1.95 | `egui ^0.38.0` | 3,002,930 |
| `egui_stack` | 0.33.0 (2026-12-06) | MIT | 1.95 | `egui ^0.38` | 6,904 |
| `dockspace` / `egui_dockspace` | 0.3.1 (2026-12-09) | MIT OR Apache-2.0 | 1.88 / 1.95 | `egui_dockspace`: `egui ^0.38.0`, `eframe ^0.38.0` | 262 / 15 |

Notes:

- `egui-dock` (hyphen) resolves to the same crates.io entry as
  `egui_dock` (identical downloads/dates/repo
  `github.com/anhosh/egui_dock`); `egui_docking` returns 404.
- `cargo search egui_dock` also surfaces `egui_dock_picker` 0.4.0 (add-on,
  not a docking system itself) and `egui_tiles` (Rerun's tiling layout,
  repo `rerun-io/egui_crates`) — the two credible docking candidates at
  egui 0.38 are `egui_dock` 0.23.0 and `egui_tiles` 0.19.0.
- `egui_stack` ("continuing egui_dock", 6.9k downloads, days old) and
  `dockspace` (262 downloads) are NOT VERIFIED beyond this census and are
  not recommended as primary dependencies on adoption evidence alone.
- All egui-family MSRVs (1.92–1.95) are ≤ workspace toolchain 1.100.1.
- Registry `Cargo.toml` confirmation (after `cargo fetch` in Probe A,
  `~/.cargo/registry/src/*/egui-wgpu-0.38.0/Cargo.toml`):
  `[dependencies.wgpu] version = "30.0"` — matches the API table.
  `eframe-0.38.0/Cargo.toml`: `rust-version = "1.95"`, license
  `MIT OR Apache-2.0`, default features include `wgpu` (→ `egui-wgpu`).

### egui ↔ wgpu version coupling (crates.io dependencies API)

| egui-wgpu | requires wgpu | egui-winit requires winit |
|---|---|---|
| 0.38.0 / 0.37.0 / 0.36.x | `^30.0` | `^0.30.13` |
| 0.35.0 / 0.34.x | `^29.0` / `^29.0.1` | `^0.30.13` |
| 0.33.0 | `^27.0.1` | `^0.30.12` |
| 0.32.0 | `^25.0.0` | `^0.30.7` |

**No published `egui-wgpu` release requires wgpu 31.** Latest is 0.38.0
(2026-12-01), which predates wgpu 31.0.1 (2026-12-05, ADR-0003). Whether
the *next* egui release tracks wgpu 31 is NOT VERIFIED (no such release
existed at fetch time); it is a revisit trigger, not an assumption.

## 2. Compile probes (compile-only; GUI never launched)

Scratch: `/tmp/opencode/egui-probe/{probe-a-eframe,probe-b-wgpu31,
probe-c-wgpu30}` (sources + `Cargo.lock` retained; `target/` deleted, §5).
Host `rustc/cargo 1.100.1`. Every probe was `cargo build` only.

### Probe A — eframe 0.38 (its own wgpu): PASS

- Deps: `eframe = "0.38.0"` (defaults, incl. `wgpu` renderer).
- Skeleton from registry source `eframe-0.38.0/src/lib.rs` doc example +
  `epi.rs` `App` trait: `fn ui(&mut self, ui: &mut egui::Ui, frame:
  &mut eframe::Frame)` (0.38 replaced the old `update(ctx, frame)` shape),
  `eframe::run_native(..., Renderer::Wgpu, ...)` — present in source,
  **never executed**.
- Resolved tree (`cargo tree`): `eframe 0.38.0 → egui-wgpu 0.38.0 →
  wgpu 30.0.2`; `egui 0.38.0`; `winit 0.30.13`.
- Result: `Finished dev profile in 55.34s`, exit 0 (one deprecation
  warning for `CentralPanel::show_inside` in the probe skeleton itself).
  Log: `logs/probe-a-build.log`.

### Probe B — egui-wgpu 0.38 fed a wgpu 31.0.1 Device: FAIL (expected)

- Deps: `wgpu = "31.0.1"` (this workspace's pin), `winit = "0.30.13"`,
  `egui/egui-wgpu/egui-winit = "0.38.0"`, `pollster = "1.0.3"`.
- Cargo **accepts** both majors in one tree (semver-incompatible majors
  coexist): `wgpu v31.0.1` (direct) and `wgpu v30.0.2` (via egui-wgpu) —
  see `cargo tree -i wgpu@31.0.1` / `-i wgpu@30.0.2` output in §2 log.
- Probe code calls, per registry source
  `egui-wgpu-0.38.0/src/renderer.rs:278`:
  `Renderer::new(device: &wgpu::Device, format: wgpu::TextureFormat,
  options: RendererOptions)` — but with **wgpu 31** types.
- Verbatim compiler error (exit 101, `logs/probe-b-build.log`):

```text
error[E0308]: arguments to this function are incorrect
   --> src/main.rs:15:5
    |
 15 |     egui_wgpu::Renderer::new(
    |     ^^^^^^^^^^^^^^^^^^^^^^^^
 16 |         device31,
    |         -------- expected `egui_wgpu::wgpu::Device`, found `wgpu::Device`
 17 |         wgpu::TextureFormat::Bgra8UnormSrgb,
    |         ----------------------------------- expected `egui_wgpu::wgpu::TextureFormat`, found `wgpu::TextureFormat`
    |
note: there are multiple different versions of crate `wgpu` in the dependency graph
   --> /home/xz/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-30.0.2/src/api/device.rs:20:1
    |
 20 | pub struct Device {
    | ^^^^^^^^^^^^^^^^^ this is the expected type
    |
   ::: /home/xz/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-31.0.1/src/api/device.rs:23:1
    |
 23 | pub struct Device {
    | ----------------- this is the found type
    = help: you can use `cargo tree` to explore your dependency tree
note: there are multiple different versions of crate `wgpu_types` in the dependency graph
   --> /home/xz/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-types-30.0.2/src/texture/format.rs:128:1
    |
128 | pub enum TextureFormat {
    | ^^^^^^^^^^^^^^^^^^^^^^ this is the expected type
    |
   ::: /home/xz/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-types-31.0.1/src/texture/format.rs:128:1
    |
128 | pub enum TextureFormat {
    | ---------------------- this is the found type
    = help: you can use `cargo tree` to explore your dependency tree
note: associated function defined here
   --> /home/xz/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/egui-wgpu-0.38.0/src/renderer.rs:278:12
    |
278 |     pub fn new(
    |            ^^^
error: could not compile `egui-probe-b-wgpu31` (bin "egui-probe-b-wgpu31") due to 1 previous error
```

### Probe C (supplementary) — same shapes on wgpu 30: PASS

- Identical probe code except direct dep `wgpu = "30.0"` (resolves
  30.0.2), plus referenced (never called) manual-integration shapes from
  registry source: `egui::Context::run_ui(RawInput, FnMut(&mut Ui))`
  (`egui-0.38.0/src/context.rs:978` — note: not the older `Context::run`),
  `Context::tessellate(shapes, pixels_per_point)` (context.rs:3394),
  `egui_wgpu::ScreenDescriptor { size_in_pixels, pixels_per_point }`
  (renderer.rs:125).
- Result: `Finished dev profile in 48.06s`, exit 0.
  Log: `logs/probe-c-build.log` (first attempt died on /tmp ENOSPC, §5;
  single-probe retry after cleanup passed).

### Compatibility verdict

1. **No egui release is compatible with wgpu 31.0.1 as of 2026-12-11.**
   `egui-wgpu` max stable 0.38.0 requires `wgpu ^30.0` (crates.io API +
   registry `Cargo.toml` + Probe A tree). `egui`/`egui-winit` themselves
   are wgpu-agnostic (`egui-winit` needs `winit ^0.30.13`, which matches
   this workspace exactly).
2. **Two wgpu versions in one tree = two disjoint Device universes.**
   Probe B proves the type-level consequence: `wgpu 31::Device` ≠
   `wgpu 30::Device` (E0308), likewise `TextureFormat`. Therefore an
   eframe-owned wgpu-30 editor **cannot** share `dabi_platform`'s
   wgpu-31 `GpuDevice` (`device()`/`queue()` in `lib.rs:143-151`), nor
   register a `dabi_render` (31) render target with egui-wgpu
   (`register_native_texture` expects a wgpu-30 `TextureView`, docs.rs
   §3). Unsafe transmute across versions would be unsound (different
   `wgpu-core` instance objects) and is excluded by workspace policy
   (`#![forbid(unsafe_code)]` in high-level crates).
3. The manual-integration API shape itself is sound on a *single* wgpu
   version (Probe C), and eframe's full app path compiles on wgpu 30
   (Probe A). The blocker is purely the version pin.

## 3. Feature research (docs.rs fetched 2026-12-11; registry source cross-read)

### egui-wgpu `Renderer` (docs.rs `egui-wgpu/0.38.0/egui_wgpu/struct.Renderer.html` — fetched OK)

- `Renderer::new(device: &wgpu::Device, output_color_format:
  wgpu::TextureFormat, options: RendererOptions) -> Self` — docs prefer
  gamma-space `Rgba8Unorm`/`Bgra8Unorm`; an sRGB format selects a
  `fs_main_linear_framebuffer` entry point with a log warning (registry
  source renderer.rs). **Implication for Dabi:** `dabi_platform`
  currently picks the first sRGB surface format (`pick_srgb_format`);
  an editor host must either use a non-sRGB surface format or accept
  egui's linear-framebuffer path — a slice-1 decision (ADR-0008).
- Per frame: `Renderer::update_texture(&mut self, device, queue,
  TextureId, &ImageDelta)` (for `textures_delta.set`), then
  `update_buffers(&mut self, device, queue, encoder, paint_jobs,
  &ScreenDescriptor) -> Vec<CommandBuffer>`, then
  `render(&self, pass: &mut wgpu::RenderPass<'static>, paint_jobs,
  &ScreenDescriptor)` — note `'static` pass lifetime
  (`RenderPass::forget_lifetime`). `ScreenDescriptor { size_in_pixels:
  [u32;2], pixels_per_point: f32 }`.
- Viewport-in-editor path: `register_native_texture(device,
  &TextureView (Rgba8Unorm), FilterMode) -> TextureId` and
  `update_egui_texture_from_wgpu_texture(...)` — this is how a 3D
  viewport render target is shown inside egui **on the same Device**.
  This is the API that makes Option 1 (ADR-0008) work and Option 2
  (eframe-owned wgpu 30) fail for shared rendering.
- Higher-level alternative in the same crate:
  `egui_wgpu::winit::Painter` (registry `src/winit.rs`) owns
  Instance/RenderState/surfaces per `ViewportId` ("all egui viewports
  share the same painter") — but it creates its **own** device via
  `WgpuSetup`, so it does not accept an external `GpuDevice`; a manual
  host sharing `dabi_platform`'s device should use `Renderer` directly.

### egui-winit `State` (docs.rs `egui-winit/0.38.0/egui_winit/struct.State.html` — fetched OK)

- `State::new(egui_ctx, viewport_id, &dyn HasDisplayHandle,
  native_pixels_per_point: Option<f32>, theme, max_texture_side)` —
  "Instantiate one of these per viewport/window."
- Per event: `on_window_event(&mut self, &Window, &WindowEvent) ->
  EventResponse` (consumed flag tells host whether egui handled it);
  per frame: `take_egui_input(&Window) -> RawInput` (sets time/screen_rect;
  host must fill `RawInput::viewports` via `egui_winit::update_viewport_info`);
  after UI pass: `handle_platform_output[_with_event_loop](&Window,
  PlatformOutput)` (cursor, clipboard, IME, URLs, custom cursors).
- `handle_platform_output_inner` applies `PlatformOutput` (cursor,
  clipboard `OutputCommand`s, IME) — registry source
  `egui-winit-0.38.0/src/lib.rs` L1231ff. `ViewportCommand`s (Close,
  Title, InnerSize, Visible, Focus, …) are applied separately via the
  public `process_viewport_commands(ctx, info, commands, window, …)`
  (same file, L1947ff), driven by `FullOutput::viewport_output` in egui
  core. A manual host must still own the `ViewportId → winit Window`
  map and create/destroy windows; egui-winit only translates.

### Docking (docs.rs `egui_dock/0.23.0/egui_dock/` — fetched OK)

- Core types: `DockState<Tab>` (sequence of `Surface`s; one `Main`, many
  `Window`), each surface a binary `Tree` of splits/tabs.
- Required trait: `TabViewer { type Tab; fn id(&mut self, tab) -> Id;
  fn title(&mut self, tab) -> WidgetText; fn ui(&mut self, ui: &mut Ui,
  tab: &mut Self::Tab); }` (+ optional overrides), shown via
  `DockArea::new(&mut dock_state).style(Style::from_egui(...))
  .show_inside(ui, &mut viewer)`.
- **Undocked `Window` surfaces are `egui::Window`s floating inside the
  same OS window — they are not native multi-viewports** (docs: "each of
  them is rendered inside a `egui::Window`"). Spec §4's "multi-window/
  viewport" therefore needs egui's viewport system (§3.4) in addition to
  docking; docking alone does not satisfy it.
- `egui_tiles` 0.19.0 (Rerun) is the tiling alternative at the same egui
  version; API NOT deeply fetched in this pass (census only) — pick
  between `egui_dock`/`egui_tiles` in the slice ADR addendum with a
  focused probe if needed.

### Multi-viewport in egui 0.38 (registry source `egui-0.38.0/src/viewport.rs` + docs.rs `PlatformOutput` redirect — fetched OK)

- "egui supports multiple viewports, corresponding to multiple native
  windows… implemented by the native `eframe` backend, but not the web
  one." Deferred (`Context::show_viewport_deferred`, independent repaint,
  channel/`Arc<Mutex>` communication) vs immediate
  (`show_viewport_immediate`, `FnOnce`, parent/child repaint-coupled).
- Integration contract: `FullOutput.viewport_output:
  OrderedViewportIdMap<ViewportOutput>`; host must call
  `Context::set_embed_viewports(false)` and provide an immediate-viewport
  renderer (`set_immediate_viewport_renderer`) to opt out of embedded
  fallback windows. eframe's native runner implements all of this;
  a manual `run_windowed`-based host must implement window creation,
  per-viewport `State`/`Renderer` surfaces, and repaint routing itself.

## 4. Licenses

- Engine: MIT OR Apache-2.0 (root `Cargo.toml`). `egui`, `eframe`,
  `egui-wgpu`, `egui-winit`, `egui_tiles`: MIT OR Apache-2.0 — direct
  match, no action.
- `egui_dock` 0.23.0: **MIT only** (crates.io version object). MIT is
  permissive and compatible with distributing the combined work under
  MIT OR Apache-2.0, but the component's own license column differs from
  the engine's dual license; record it in the editor crate's
  third-party notices when adopted. No copyleft concern.

## 5. Probe incidents / blocked items

- **/tmp ENOSPC during Probe C first attempt**: `/tmp` is tmpfs (7.6 GiB);
  three probe `target/` dirs (~5.4 GiB) filled it (`No space left on
  device`, `logs/probe-c-build.log` first attempt overwritten by retry).
  Mitigation applied: deleted all probe `target/` dirs, retried Probe C
  alone (PASS). Future editor compile probes must build one tree at a
  time or set `CARGO_TARGET_DIR` on the data disk.
- **Runtime behavior NOT VERIFIED**: all probes are compile-only per task
  rules. Window creation, Wayland surface behavior, `Renderer` painting,
  docking interaction, and multi-viewport behavior on this host remain
  unproven until an authorized run (spec §9 gate: screenshot/video only
  from a running editor).
- **Upstream wgpu-31 egui release**: does not exist at fetch time
  (2026-12-11); arrival date NOT VERIFIED. Re-probe on release.
- **wgpu 30↔31 API delta for our call sites**: spot-checked in registry
  sources — `Instance::request_adapter` signature, `CurrentSurfaceTexture`
  variants (incl. `Validation`, no `OutOfMemory`), and `Queue::present`
  have the same shape in 30.0.2 and 31.0.1; `present_with_damage` exists
  only in 31 (and is not used in `crates/` per grep 2026-12-11). Full
  delta for `egui-wgpu` internals or `dabi_render` is NOT VERIFIED —
  a rollback (ADR-0008 Option 3) requires re-running ADR-0003/0004
  probes on 30.0.2, not just this spot-check.

## 6. Decision input

See `docs/adr/0008-editor-stack.md` (PROPOSED): manual
`egui-wgpu`+`egui-winit` integration into our single-wgpu host is the
target architecture, gated on resolving the wgpu pin (rollback to
30.0.2 now vs waiting for an upstream wgpu-31 egui release); eframe-owned
wgpu is rejected as primary because cross-version Device sharing is
type-impossible (Probe B).
