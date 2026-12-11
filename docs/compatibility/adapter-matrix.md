# Adapter / platform compatibility matrix (v1, 2026-12-11)

Honest support matrix for the Phase 1 wgpu stack (wgpu 31.0.1 + winit
0.30.13, ADR-0003). Status vocabulary per `AGENTS.md`:
VERIFIED · IMPLEMENTED-UNVERIFIED · FAILED · BLOCKED · PLANNED.
A row is only upgraded with dated evidence (command + result); this file
lists what has actually been exercised and on what hardware. VERIFIED here
means verified **on this host only**, never a portability claim.

Host evidence for the first three rows is lead-run (`gpu_probe --headless`,
exit 0, 2026-12-11), cited as supplied by the Phase 1 lead.

| Feature | Platform / Backend | Status | Evidence | Date |
|---|---|---|---|---|
| Headless adapter enumeration | Linux x86_64 / Vulkan / NVIDIA GeForce RTX 3070 Laptop GPU (DiscreteGpu, driver NVIDIA, max_texture_dimension_2d=32768, timestamp_queries=true) | VERIFIED | Lead-run `gpu_probe --headless` exit 0: adapter enumerated via wgpu Vulkan backend on this host | 2026-12-11 |
| Headless device request | Linux x86_64 / Vulkan / NVIDIA GeForce RTX 3070 Laptop GPU | VERIFIED | Same lead run: device requested successfully on the first adapter (NVIDIA/Vulkan) | 2026-12-11 |
| Headless adapter enumeration only | Linux x86_64 / GL / AMD Radeon Graphics (backend=gl, driver Mesa, max_texture_dimension_2d=16384) | VERIFIED (enumeration only) | Same lead run: adapter enumerated with backend=gl. **Device was not requested on GL** — enumeration only, no render claim | 2026-12-11 |
| Headless device / render on GL | Linux x86_64 / GL / AMD Radeon Graphics (Mesa) | PLANNED | Not attempted yet; follows from the row above not proving a GL device | 2026-12-11 |
| Windowed clear window | Linux (Wayland session on this host) / wgpu surface — backend not runtime-verified | IMPLEMENTED-UNVERIFIED (compiles; runtime pending user-desktop launch) | `PROGRESS.md`: compiles and clippy-clean; deliberately **not launched** on user desktop; resize/Esc runtime behaviour untested | 2026-12-11 |
| Offscreen render (render-to-texture + readback) | Linux x86_64 / Vulkan / NVIDIA RTX 3070 | VERIFIED | Lead re-run 2026-12-11: `dabi_render` tests (14) on GPU; synthetic triangle PPM (2 colours, 20808 px) AND imported Khronos Box.glb end-to-end via `samples/asset_gallery` (4 distinct colours incl. 3 red face shades, 52549 non-clear px), parsed independently | 2026-12-11 |
| Golden image baseline + comparison | Linux x86_64 / Vulkan / NVIDIA RTX 3070 | VERIFIED (baselines #1/#2) | `fixtures/golden/triangle_identity_256.ppm` + `box_headless_256.ppm` + MANIFEST.md committed; automated comparison test PLANNED (baselines are evidence now, not yet a regression gate) | 2026-12-11 |
| Shader-error magenta fallback | Platform-independent (design; spec §7) | PLANNED | Spec §7 policy adopted in ADR-0004; currently invalid WGSL surfaces as a wgpu pipeline error with no magenta fallback — gap documented, fallback work PLANNED | 2026-12-11 |
| Windows (any backend) | Windows / Vulkan, D3D12, GL unprobed | BLOCKED | No Windows host or toolchain probe exists on this Linux host | 2026-12-11 |
| macOS | macOS / Metal unprobed | BLOCKED | No macOS tooling on this host (`PROGRESS.md` host audit) | 2026-12-11 |
| Android | Android / Vulkan, GL unprobed | BLOCKED | No Android SDK/NDK on this host (`PROGRESS.md` host audit) | 2026-12-11 |
| iOS | iOS / Metal unprobed | BLOCKED | No iOS/macOS tooling on this host (`PROGRESS.md` host audit) | 2026-12-11 |
| Web (WebGPU) | Web / WebGPU (wasm) unprobed | BLOCKED | No web toolchain/target probe on this host | 2026-12-11 |
| WebGL2 fallback (reduced) | Web / WebGL2 (wasm) | PLANNED | Deferred in ADR-0003 until a web target probe exists; spec §4/§7 reduced fallback "when feasible" — not a current capability | 2026-12-11 |

## Reading notes

- The AMD device_type was not supplied with the probe evidence and is not
  guessed here; only name, backend=gl, Mesa driver, and
  max_texture_dimension_2d=16384 are claimed for that adapter.
- `timestamp_queries=true` is claimed only for the NVIDIA/Vulkan row, as
  supplied; it is not generalised to GL or any other adapter.
- Wayland vs X11 surface behaviour, other vendors/GPUs, and every non-Linux
  row above are untested. A second-platform probe adds rows via a new dated
  entry (ADR-0003 revisit trigger), never by editing these statuses without
  evidence.
- Related: `docs/research/wgpu-capability-probe-plan.md` (probe report
  format), `docs/research/golden-render-protocol.md` (golden images),
  `docs/adr/0004-render-seed.md` (offscreen-first decision).
