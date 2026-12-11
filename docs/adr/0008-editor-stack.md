# ADR 0008 — Editor stack: egui manually integrated into the single-wgpu host (pin resolution required)

Status: **ACCEPTED** (2026-12-11, lead decision). Pin resolution executed same
day: workspace wgpu rolled back 31.0.1 → 30.0.2 and fully re-verified (382
tests pass; golden baseline byte-identical under wgpu 30 on RTX 3070/Vulkan —
no baseline regeneration). Editor implementation is the next Phase-3 slice.
Scope/gates: spec §4 line 127 (egui + docking + multi-window/viewport + GPU
integration; exported gameplay must not tie to editor deps), §9 Dabi Studio
(usability gate: real working editor, screenshot/video only from a run),
§4 tier rules. Evidence: `docs/research/egui-editor-probe.md` (census +
Probes A/B/C in `/tmp/opencode/egui-probe/`, fetches 2026-12-11).
Predecessors: ADR-0003 (wgpu 31.0.1 + winit 0.30.13 accepted for Phase 1).

## Context

Phase 3 needs the first Dabi Studio editor slice on the existing host:
`dabi_platform::run_windowed` owns the winit loop, surface, and a
wgpu-31.0.1 `GpuDevice`, and presents after the caller's draw callback
(`crates/dabi_platform/src/lib.rs`). The probe established:

- **No published egui release works with wgpu 31 today.** Latest
  `egui`/`eframe`/`egui-wgpu`/`egui-winit` = 0.38.0 (2026-12-01, MIT OR
  Apache-2.0, MSRV 1.95); `egui-wgpu 0.38.0` requires `wgpu ^30.0`
  (crates.io dependencies API + registry `Cargo.toml` after `cargo fetch`).
  wgpu 31.0.1 landed 2026-12-05 (ADR-0003) — after egui 0.38.
- **Cross-version sharing is type-impossible, not merely inconvenient.**
  Probe B (wgpu 31 `Device` fed to egui-wgpu 0.38 `Renderer::new`) fails
  with verbatim E0308 "expected `egui_wgpu::wgpu::Device`, found
  `wgpu::Device`" (two `wgpu` + two `wgpu_types` versions in one tree).
  The same applies to `TextureFormat`, `Queue`, `TextureView`
  (`register_native_texture`), and `RenderPass<'static>`.
- **The manual-integration shapes compile on a single wgpu version.**
  Probe C (identical shapes on wgpu 30.0.2: `Renderer::new`,
  `Context::run_ui`, `tessellate`, `ScreenDescriptor`) passes; Probe A
  (full eframe 0.38 app) passes on wgpu 30.0.2.
- `egui-winit 0.38` needs `winit ^0.30.13` — exactly the workspace pin.
  Docking at egui 0.38: `egui_dock` 0.23.0 (MIT only, `egui ^0.38`) and
  `egui_tiles` 0.19.0 (MIT OR Apache-2.0, `egui ^0.38.0`) both exist;
  `egui_dock` undocked surfaces are in-window `egui::Window`s, **not**
  native viewports. Native multi-viewport exists in egui core
  (`show_viewport_deferred/immediate`, `FullOutput::viewport_output`)
  but a manual host must implement window/repaint routing that eframe
  provides built-in (research §3).
- Runtime behavior of every option is **IMPLEMENTED-UNVERIFIED at best**:
  probes were compile-only by instruction (no GUI launched). Spec §9
  artifacts (screenshots) require a separate authorized run.

## Options considered

### Option 1 — Manual egui-wgpu + egui-winit in our `run_windowed` loop (single wgpu)

Editor crate owns an `egui::Context`, one `egui_winit::State` per
viewport, and an `egui_wgpu::Renderer` built on the **same**
`GpuDevice`/`Queue` as viewport rendering; per frame: winit events →
`State::on_window_event` → `take_egui_input` → `Context::run_ui` →
`tessellate` → `Renderer::update_texture/update_buffers/render` into the
surface view (after the 3D/clear pass), `State::handle_platform_output`
for cursor/clipboard/IME plus `egui_winit::process_viewport_commands`
for `ViewportCommand`s. Viewport content displays via
`register_native_texture` on the shared device.

- **Pros:** single Device/Instance (the only architecture where spec §9
  viewport picking/gizmos/PIE share render targets with the editor);
  reuses ADR-0003 surface/present/resize handling; exported gameplay
  stays egui-free by tier construction (egui only in the top-tier editor
  crate); surface format policy stays ours.
- **Cons:** we own integration work eframe gives free (viewport window
  management, repaint routing, IME/clipboard edge cases); **blocked
  today by the wgpu pin** — requires Option 1a or Option 3 below.
- **Option 1a (fork/vendor egui-wgpu bumped to wgpu 31):** spot-checks
  show `request_adapter`/`Queue::present`/`CurrentSurfaceTexture` shapes
  identical between 30.0.2 and 31.0.1, and no crate in `crates/` uses
  31-only APIs (grep 2026-12-11) — but egui-wgpu's full wgpu surface is
  NOT VERIFIED ported, and a fork means maintaining a patch across every
  upstream egui release. Rejected as the default path; revisit only if a
  verified wgpu-31 feature becomes essential.

### Option 2 — eframe app owning its wgpu (30)

`eframe::run_native` owns event loop, windows, and a wgpu-30 device
(Probe A compiles). The 3D viewport would have to be rendered by a
**second, wgpu-30 build of the render stack** inside eframe's device, or
copied CPU-side from our wgpu-31 device — i.e. `dabi_render` compiled
twice against two wgpu majors in one binary, or a readback/copy path
with latency and format-conversion cost.

- **Pros:** fastest path to a *panel-only* egui window today; upstream
  owns multi-viewport plumbing.
- **Cons:** violates the single-device premise of §9 (Probe B: sharing
  `GpuDevice` across versions is a type error; `register_native_texture`
  needs a same-version `TextureView`); doubles render-stack compile/
  maintenance surface; PIE-in-editor would live in the wrong device
  universe. Acceptable only as a throwaway non-viewport spike — rejected
  as the editor architecture.

### Option 3 — Rollback whole-engine wgpu 31.0.1 → 30.0.2 to align with egui 0.38 today

One workspace wgpu pin (30.0.2 is what Probes A/C resolved), enabling
Option 1 immediately with stock, unpatched `egui-wgpu 0.38.0`.

- **Pros:** unblocks the Phase-3 slice now on maintained upstream crates;
  Probe C proves the integration shapes compile on 30; direct wgpu
  consumers are few (`dabi_platform`, `dabi_render`, `samples/asset_gallery`
  per Cargo.toml grep; no `present_with_damage` or other 31-only API use
  found in `crates/` 2026-12-11).
- **Cons:** churn against ADR-0003 (accepted 31.0.1): its capability
  probe and ADR-0004 render-seed verification must be re-run on 30.0.2
  before any capability claim; if upstream egui moves to wgpu 31 next
  release (NOT VERIFIED), the engine pays a second migration
  30 → 31. Freezes us on the older line while 31 settles.

## Decision (PROPOSED)

1. **Adopt Option 1 as the editor architecture** (manual
   `egui-wgpu`+`egui-winit` into our host, single wgpu, `egui_dock` or
   `egui_tiles` for docking — selection between the two is a slice-level
   probe, see §Slice). **Reject Option 2** as primary (cross-version
   Device sharing is impossible — Probe B); **reject Option 1a forking**
   unless a verified wgpu-31-only need appears.
2. **Resolve the pin via Option 3 now, gated on re-verification:**
   downgrade the workspace pin `wgpu 31.0.1 → 30.0.2` *only as part of
   the first editor slice*, together with re-running the ADR-0003
   capability probe and ADR-0004 render-seed checks on 30.0.2 and
   recording results in `PROGRESS.md`. If an upstream `egui-wgpu` release
   requiring wgpu 31 lands **before** that slice starts, re-probe first
   (research §1 table) and prefer staying on 31 with stock crates —
   do not pay two migrations blindly. Either way: **exactly one wgpu
   version in the editor binary's tree** is a hard gate
   (`cargo tree -i wgpu` shows one version; enforced in the slice's
   checks), because Probe B shows a second version silently compiles
   dependencies while making sharing impossible.
3. **Tier/license hygiene:** egui crates live only in the new top-tier
   editor crate (depends downward on `dabi_platform`/`dabi_render`/…);
   no `egui*` dependency may enter `dabi_engine`, `dabi_render`, or any
   exported-gameplay crate (spec §4 line 127). `egui`/`eframe` family
   and `egui_tiles` are MIT OR Apache-2.0 (engine-matching);
   `egui_dock` is MIT-only — compatible, but must be recorded in the
   editor crate's third-party notices if chosen.
4. **Surface format:** the editor slice must resolve the sRGB question
   explicitly — `dabi_platform` picks the first sRGB format, while
   egui-wgpu prefers gamma-space `Rgba8Unorm`/`Bgra8Unorm` (with a
   linear-framebuffer fallback + warning). Pick one path, test it, and
   record it; do not inherit it accidentally.

## Phase-3 first editor slice (scoped; no fake UI)

New top-tier editor crate (name/tier per `ARCHITECTURE.md` at slice time;
application binary "Dabi Studio" shell). Exactly this, nothing decorative:

- **Host:** reuse/extend the `run_windowed` pattern — a draw callback
  that (a) runs the existing clear pass, then (b) renders egui over it
  via the shared-device `Renderer`. Events route through `egui-winit`
  `State` before platform handling; `handle_platform_output` closes the
  loop. Resize/`Lost`/`Outdated` behavior from ADR-0003 is preserved;
  Esc/close exits cleanly.
- **One real widget path (the proof):** a single dock tab containing
  (i) RGB sliders bound to the *actual* clear color used by the draw
  callback — moving a slider changes the rendered clear color next
  frame; and (ii) the adapter report text from
  `GpuDevice::report()` (real capability data, no invented fields).
  Docking via `DockArea` + `TabViewer` (`egui_dock`) or the `egui_tiles`
  equivalent chosen by a mini-probe in the slice; layout is in-memory
  only in this slice (persistence is a later slice — stated honestly,
  not stubbed).
- **Explicitly out of scope (no placeholder panels):** hierarchy,
  inspector, asset browser, hierarchy/inspector placeholders, viewport
  mesh rendering, gizmos/picking, native multi-viewport windows
  (single OS window in slice 1; `egui_dock` undocked floats ≠ native
  viewports), PIE, project persistence. Each arrives as its own slice
  with real state behind it, per spec §9's staging rule.
- **Acceptance:** `cargo build/clippy/test` on the pinned single-wgpu
  tree + ADR-0003/0004 re-verification on the resolved pin; then — under
  separate authorization only — a runtime run with a captured screenshot
  artifact proving the slider→clear-color path (compilation alone is
  IMPLEMENTED-UNVERIFIED for UI per spec §9). Update `PROGRESS.md`.

## Consequences and risks

- **Two migrations risk (Option 3):** if egui's next release tracks
  wgpu 31, staying on 30 until then means re-doing the pin move. Mitigated
  by the "re-probe before slice start" gate and by 31 being days old
  (2026-12-05) with no 31-only API in use yet.
- **Manual-host maintenance:** viewport management, repaint scheduling
  (`request_repaint` → winit redraw), and platform-output edge cases are
  ours to own — the cost eframe would have absorbed. Multi-viewport is
  deferred precisely because it multiplies this surface.
- **Upstream coupling:** egui releases track wgpu majors roughly 1:1
  (research §1); every egui bump is a wgpu-major decision and must
  re-run Probes A/B/C shapes + ADR-0003 probe. The single-version tree
  gate is the tripwire.
- **Disk/tooling:** editor dependency trees are large (wgpu stacks);
  build on the data disk, not the 7.6 GiB /tmp tmpfs (research §5).

## Revisit triggers

- Upstream `egui-wgpu` release requiring wgpu 31 (or newer) published:
  re-run census + Probes A/B/C; migrate the single pin; retire the
  Option-3 rollback rationale.
- A verified need for a wgpu-31-only API (e.g. `present_with_damage`
  profiling) in render/platform: new ADR weighing Option 1a vs waiting.
- First-slice runtime probe fails on surface format (sRGB vs gamma) or
  Wayland multi-window behavior: amend this ADR with evidence before
  expanding scope.
- Docking choice (`egui_dock` MIT-only vs `egui_tiles` dual-license):
  decide with the slice mini-probe; switching later is contained to the
  editor crate if `TabViewer` boundaries are kept thin.
