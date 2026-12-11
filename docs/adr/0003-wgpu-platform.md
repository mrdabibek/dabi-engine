# ADR 0003 — wgpu/winit platform stack for Phase 1

Status: Accepted for Phase 1 (2026-12-11). Amended 2026-12-11: runtime probe
VERIFIED on RTX 3070/Vulkan (adapter + device + renders); workspace wgpu pin
rolled back 31.0.1 → 30.0.2 for egui compatibility (ADR-0008) and re-verified
(382 tests, golden byte-identical). winit 0.30.13 unchanged.
Scope/gates: spec §4 (default stack), §7 (capability tiers), §11 (target matrix), §13 Phase 1.
Probe plan: `docs/research/wgpu-capability-probe-plan.md`.

## Context

Spec §4 lists "`wgpu` + `winit` or validated target-specific alternatives" as the
default stack, explicitly "subject to verified compatibility ADRs", with native
Vulkan/Metal/D3D12 behind wgpu, WebGPU primary on web, and a reduced WebGL2
fallback "when feasible" — and "no claim of identical capabilities across these
backends". ADR-0001 therefore left wgpu/winit **CANDIDATE-PLANNED — not yet
probed, no version claimed**. Phase 1 must build the first interactive slice on
this host, so this ADR pins verified versions and records what still needs a
runtime probe before any capability is assumed.

## Evidence (retrieval date 2026-12-11)

| Item | Value | How verified |
|---|---|---|
| wgpu max stable | 31.0.1 | crates.io API `https://crates.io/api/v1/crates/wgpu` (fetched 2026-12-11): `max_stable_version`/`newest_version`/`default_version` = 31.0.1, published 2026-12-05, `rust_version` 1.87.0, default features include `vulkan`/`metal`/`dx12`/`gles`/`wgsl`/`webgpu`. Also pinned in root `Cargo.toml` + `Cargo.lock`, and source present in local registry (`wgpu-31.0.1/`, `wgpu-core-31.0.1/`, `wgpu-hal-31.0.1/`, `wgpu-types-31.0.1/` …). |
| winit max stable | 0.30.13 | crates.io API (fetched 2026-12-11) + `Cargo.lock` + local registry source `winit-0.30.13/`. |
| serde_json / bytemuck / pollster max stable | 1.0.157 / 1.25.2 / 1.0.3 | crates.io API (fetched 2026-12-11) + `Cargo.lock` + local registry sources present for all three. |
| Host GPU / Vulkan | NVIDIA GeForce RTX 3070 Laptop GPU, driver 620.73.04 (NVIDIA proprietary, `DRIVER_ID_NVIDIA_PROPRIETARY`), Vulkan instance 1.4.363, `VK_KHR_wayland_surface` + `VK_KHR_xcb_surface` present | Lead audit 2026-12-11 (`vulkaninfo`); cheaply re-run by this agent same day (instance 1.4.363, `driverInfo 620.73.04`, device RTX 3070 Laptop). |
| Host | Linux x86_64, Wayland, 16 cores / 15 GiB | Lead audit; `uname`/`nproc`/`free -h` re-checked same day. |
| wgpu docs (crate page, Instance, AdapterInfo, SurfaceCapabilities) | Main entry point is `Instance` → `Adapter`/`Device`/`Surface`; runs natively on Vulkan/Metal/D3D12/OpenGL and on WebGL2/WebGPU on wasm; MSRV 1.87 | https://docs.rs/wgpu/31.0.1/wgpu/ and subpages — fetched OK 2026-12-11 (see research note). |
| winit docs (crate page) | `EventLoop::new()` + `ApplicationHandler` (`resumed`/`window_event`) + `run_app`; `x11` and `wayland` features enabled by default on Unix | https://docs.rs/winit/0.30.13/winit/ — fetched OK 2026-12-11. |

Version pinning alone is **not** a runtime claim: that wgpu 31.0.1 actually
enumerates the RTX 3070 as a Vulkan adapter, creates a surface under this
host's Wayland session, and presents a clear colour is exactly what the
in-flight `dabi_platform` slice must prove. Until that probe lands, the
wgpu/winit path is IMPLEMENTED-UNVERIFIED at best.

## Decision

1. **Adopt wgpu 31.0.1 + winit 0.30.13 for Phase 1**, pinned as in root
   `Cargo.toml`/`Cargo.lock` (with serde_json 1.0.157, bytemuck 1.25.2,
   pollster 1.0.3 for the probe/slice code that needs them).
2. **Expected backend on this host: wgpu's Vulkan backend.** Basis: the wgpu
   31.0.1 docs state it "runs natively on Vulkan, Metal, D3D12, and OpenGL"
   and the crate's default features include `vulkan` (crates.io API,
   2026-12-11); this host exposes a Vulkan 1.4 device. This is an expectation
   to be confirmed by the probe's reported `AdapterInfo.backend` — never an
   assumed feature.
3. **Capability detection before any feature assumption.** `dabi_platform`
   must enumerate adapters (`Instance::enumerate_adapters`), record
   `AdapterInfo` (name/vendor/device/device_type/driver/backend/subgroup
   sizes), the adapter's `features()` and a limits subset, and surface
   capabilities — and the engine must gate every non-baseline wgpu feature on
   that report (spec §4 "feature profiles and capability negotiation", §7
   tiers). No feature is used because it exists in the API.
4. **First slice is minimal and honest:** winit window + wgpu clear window,
   plus a headless adapter/capability probe that runs without a window.
   Render-graph seed and GLB import are separate in-flight slices; Phase 1 is
   not complete until its §13 gate (rendered imported mesh, resize,
   shader-error fallback, deterministic reload, golden image, adapter
   documented) passes with evidence.

## Alternatives considered

- **Direct native Vulkan via `ash`:** rejected for Phase 1. It would tie the
  first slice to one backend, forfeit wgpu's Metal/D3D12/GL/WebGPU targets
  (spec §4/§11), and cost the portability/timeline budget Phase 1 needs for
  the vertical slice. Kept as a candidate future native tier (spec §4 already
  anticipates native Vulkan/Metal/D3D12 alongside wgpu) if wgpu's abstraction
  blocks a verified need — revisit via a new ADR, not by stealth dependency.
- **wgpu with WebGL2 fallback now:** deferred, not rejected. The wgpu 31.0.1
  docs describe WebGL2/WebGPU-on-wasm support and the Instance docs note
  WebGL2 requires a `compatible_surface` in `RequestAdapterOptions`
  (fetched 2026-12-11) — but there is no web toolchain/target probe on this
  host, and spec §7/§11 place web/mobile capability tiers in later phases.
  Adopting a "reduced WebGL2 fallback" claim now would be capability-tier
  dishonesty; it becomes a candidate only after a web target probe.

## Consequences and risks

- **Fast-moving wgpu API:** 31.0.1 was published 2026-12-05 (crates.io API);
  the 31.x line is days old. Expect breaking changes; the pin + probe-first
  rule is the mitigation, and upgrades require re-running the probe.
- **Single-host evidence:** backend/surface behaviour is verified (once the
  slice lands) only on this Linux/Wayland/NVIDIA host. Wayland vs X11 surface
  differences, other vendors, and other OSes are untested.
- **No other-platform claim:** macOS/iOS/Android/web remain **BLOCKED** until
  a toolchain probe exists on a suitable host (spec §11; `PROGRESS.md` notes
  no Android SDK/NDK or Apple tooling here). This ADR claims Linux/x86_64
  only.
- **Capability honesty cost:** the probe/report work is on the critical path
  for every later render feature; skipping it would reintroduce assumed
  features. The report format is specified in the research note.
- Positive: one verified, pinned stack unblocks the three in-flight Phase 1
  slices (`dabi_platform`, `dabi_asset_types`+`dabi_import` GLB,
  `dabi_render_graph` seed) against known APIs instead of guessed ones.

## Revisit triggers

- First real render + golden image: if present/clear fails on this host, or
  the reported backend is not Vulkan, this ADR is revisited before Phase 1
  proceeds.
- Second-platform probe (any non-Linux/Wayland host or second GPU/vendor):
  new ADR/supplement recording per-platform backend and capability evidence.
- wgpu 31.x minor/patch with API breakage, or a wgpu upgrade beyond 31.0.1:
  re-run capability probe; update pins only with evidence.
- A verified need wgpu cannot meet (features, surface, debugging): evaluate
  the future native tier (`ash`/native Vulkan etc.) in a new ADR.
