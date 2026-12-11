# Research note — wgpu capability probe plan (Phase 1)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: only facts actually seen on fetched pages are stated; anything not
fetched is marked NOT VERIFIED. Local registry sources for wgpu 31.0.1 were
also read directly (paths under `~/.cargo/registry/src/…/wgpu-31.0.1/` and
`wgpu-types-31.0.1/`) — cited as such, distinct from docs.rs.

## Fetched sources and key facts actually seen

| # | Source (URL) | Result 2026-12-11 | Key API facts seen |
|---|---|---|---|
| 1 | https://docs.rs/wgpu/31.0.1/wgpu/ | Fetched OK | "cross-platform, safe, pure-Rust graphics API. It runs natively on Vulkan, Metal, D3D12, and OpenGL; and on top of WebGL2 and WebGPU on wasm." Main entry point is `Instance`, from which `Adapter`, `Device`, `Surface` are created. MSRV 1.87. Structures exist for `AdapterInfo`, `Features`, `Limits`, `SurfaceCapabilities`, `DownlevelCapabilities`. |
| 2 | https://docs.rs/wgpu/31.0.1/wgpu/struct.Instance.html | Fetched OK | `Instance::new(desc)`; `enumerate_adapters(backends: Backends) -> impl Future<Output = Vec<Adapter>>`; `request_adapter(options) -> impl Future<Output = Result<Adapter, RequestAdapterError>>` — note seen on page: "When targeting WebGL2, a `compatible_surface` must be specified; using `RequestAdapterOptions::default()` will not succeed." `create_surface(target)` from window handles; `enabled_backend_features()` is compile-time only. |
| 3 | https://docs.rs/wgpu/31.0.1/wgpu/struct.AdapterInfo.html | Fetched OK | Fields: `name: String`, `vendor: u32`, `device: u32`, `device_type: DeviceType`, `device_pci_bus_id: String`, `driver: String`, `driver_info: String`, `backend: Backend`, `subgroup_min_size/max_size: u32`, `transient_saves_memory: Option<bool>`, `limit_bucket: Option<…>`. For `Backend::Vulkan`, vendor/device come from `VkPhysicalDeviceProperties`. |
| 4 | https://docs.rs/wgpu/31.0.1/wgpu/struct.SurfaceCapabilities.html | Fetched OK | Fields: `formats`, `format_capabilities`, `present_modes`, `alpha_modes`, `usages`. Doc seen verbatim: "List of supported formats to use with the given adapter. The first format in the vector is preferred." Empty vectors indicate surface/adapter incompatibility; `RENDER_ATTACHMENT` usage is guaranteed. |
| 5 | https://docs.rs/winit/0.30.13/winit/ | Fetched OK | Build `EventLoop::new()`, create windows via `ActiveEventLoop::create_window` inside `ApplicationHandler::resumed`, handle `WindowEvent` in `window_event`, drive with `EventLoop::run_app(&mut app)`. The old `poll_events` iterator model is gone (page recommends `ControlFlow::Poll` for games relying on continuous redraw via `request_redraw`). Cargo features: `x11` and `wayland` enabled by default on Unix. |
| 6 | https://crates.io/api/v1/crates/wgpu (+ winit, serde_json, bytemuck, pollster) | Fetched OK | Max stable = wgpu 31.0.1, winit 0.30.13, serde_json 1.0.157, bytemuck 1.25.2, pollster 1.0.3 — matching root `Cargo.toml`/`Cargo.lock` and local registry sources (checked 2026-12-11). |
| 7 | Local registry source (wgpu 31.0.1 / wgpu-types 31.0.1) | Read locally 2026-12-11 | `Adapter::features()`, `Adapter::limits()`, `Adapter::get_info()`, `Adapter::get_downlevel_capabilities()`, `Surface::get_capabilities(adapter)` exist with those shapes. `SurfaceConfiguration` docs: only `RENDER_ATTACHMENT` usage and `Bgra8Unorm`/`Bgra8UnormSrgb` formats are guaranteed. `Limits` is a large struct (texture dimensions, bind groups/bindings per stage, …) — the probe records a subset (below), not every field. |

NOT VERIFIED in this pass: the full `Features` flag list and which flags the
RTX 3070/Vulkan adapter reports; the full `Limits` field set beyond what was
sampled above; `DownlevelCapabilities`/`DownlevelLimits` contents;
`InstanceDescriptor`/`Backends` selection details; any runtime behaviour
(adapter enumeration result, surface creation under Wayland, present) — that
is the `dabi_platform` slice's job to prove.

## Capability report the platform crate must capture

`dabi_platform`'s headless probe (and the windowed path) must emit a report
with at least:

- **Instance:** requested backends, `enabled_backend_features()` (compile-time
  set), wgpu crate version (31.0.1).
- **Per adapter** (from `enumerate_adapters`, not only `request_adapter`):
  all `AdapterInfo` fields above, notably `backend` (expected `Vulkan` on
  this host — to be confirmed, never assumed), `device_type`, `driver` +
  `driver_info`, subgroup min/max sizes.
- **Features subset:** the adapter's supported `Features` bitset as reported
  by `features()`, recorded verbatim (names + raw bits). Which individual
  flags gate which engine features is a later decision — the probe's job is
  capture, not interpretation.
- **Limits subset:** at minimum max texture dimensions (1d/2d/3d), max bind
  groups, max bindings per bind group, max sampled textures/samplers/storage
  buffers per shader stage, max uniform/storage buffers per pipeline layout
  (fields sampled from the local `Limits` source, #7 above). The full struct
  may be recorded if the crate chooses; the subset is the required floor.
- **Downlevel:** `DownlevelCapabilities` verbatim if surfaced (NOT VERIFIED
  contents — capture raw, interpret later).
- **Surface (windowed path only):** `SurfaceCapabilities` — formats in
  preference order (first = preferred, per #4), present modes, alpha modes,
  usages — plus the format actually configured. Headless probe has no
  surface; record `null`/absent rather than fabricating one.
- **Host context:** OS/arch, GPU/driver as reported by the adapter (not from
  `vulkaninfo`), probe date, binary/commit if available.

## Mapping to spec §7 capability tiers (all PLANNED)

Spec §7 tiers are product capability profiles, **not** wgpu enums. The probe
report feeds tier assignment later; Phase 1 assigns no tier yet:

| Spec §7 tier | What it needs from the report | Status |
|---|---|---|
| Compatibility | Basic forward rendering within reported limits; unlit/PBR subset; no compute/storage assumptions | PLANNED — first slice targets only this floor; tier claim requires rendered output + golden image |
| Mobile | Actual device limits, compressed-texture support, dynamic resolution headroom | PLANNED — no mobile device probed; BLOCKED per target until SDK/device exist |
| Desktop High | Higher limits/features, HDR intermediates, clustered lighting inputs | PLANNED — RTX 3070 report is one data point, tier assignment needs render evidence |
| Experimental | Per-feature verified support only (meshlets, RT, etc.), no emulation claims | PLANNED — each feature needs its own probe+evidence |

## Khronos glTF sample situation (for later fixture work — no models downloaded)

Fetched 2026-12-11: https://github.com/KhronosGroup/glTF-Sample-Models —
**redirected/served as `KhronosGroupArchives/glTF-Sample-Models`**, and the
page states: "This repository was archived by the owner on Dec 22, 2023. It is
now read-only." Its README (as shown on the page) says: "This repo has been
ARCHIVED. All new Issues and Pull Requests should be filed in the new repo -
glTF-Sample-Assets" (`https://github.com/KhronosGroup/glTF-Sample-Assets`),
and "See the `README.md` in each model's directory for license information."
On licensing, the page's contribution section says: "We recommend to use a
permissive license like Creative Commons Attribution 4.0 International
License … or even Creative Commons 1.0 Universal Public Domain Dedication" —
i.e. the page recommends CC-BY 4.0 / CC0 for contributions; it does **not**
state a single blanket licence for all existing models. Per-model licence
must therefore be read from each model's own README before any fixture is
used (spec §6: "Use individually licensed Khronos samples").

Decision for now: no models downloaded in this task. When real GLB fixtures
are needed (Phase 1 gate / Phase 2), evaluate `glTF-Sample-Assets` (NOT
VERIFIED — not fetched) and per-model licences first; self-generated fixtures
remain the fallback. The archived repo's continued read-only availability is
a fact seen on the page, not a promise.

## NOT VERIFIED list (explicit)

- Runtime adapter enumeration, backend actually selected, surface creation,
  and present on this host — pending `dabi_platform` slice.
- Full `Features`/`Limits`/`DownlevelCapabilities` contents for this adapter.
- `glTF-Sample-Assets` repo contents/licences (not fetched).
- Any non-Linux platform (macOS/iOS/Android/web): no toolchain probe exists.
