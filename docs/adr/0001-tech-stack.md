# ADR 0001 — Tech stack (Phase 0)

Status: Accepted for Phase 0 (2026-12-11). Scope/gates: spec §4.
Evidence detail: `docs/research/toolchain-and-crates.md`.

## Context

Dabi Engine starts greenfield (empty dir, `git init` on `main`, no commits yet
at time of writing). Spec §4 sets a default stack "subject to verified
compatibility ADRs": stable Rust edition 2024, glam, `thiserror`/`anyhow`
split, wgpu+winit, egui editor, rapier, mlua/Luau, cpal — but none of this may
be claimed compatible until probed on the actual host. This ADR records what
was verified on 2026-12-11, what is decided now, and what remains an
unprobed candidate.

## Verified environment evidence (2026-12-11)

Lead audit 2026-12-11, cheaply re-verified by this agent the same day
(`uname`, `rustc --version`, `nproc`, `free -h`, crates.io API):

| Item | Verified value | Evidence |
|---|---|---|
| Host | Linux x86_64, Arch, kernel 7.3.6-arch1-1, 16 cores, 15 GiB RAM, Wayland, Vulkan 1.4.363 | Lead audit (`vulkaninfo`); kernel/cores/RAM re-checked locally |
| Toolchain | `rustc`/`cargo` 1.100.1 stable; edition 2024 probe compiled (`/tmp/opencode/probe`) | Lead audit; versions re-checked locally |
| Git | Repo initialised on `main`, no commits yet | `git status` re-checked locally |
| crates.io versions | glam 0.34.3, serde 1.0.230, thiserror 2.0.21, criterion 0.8.2 | Lead audit via crates.io API; re-checked via crates.io API + `Cargo.lock` (all four match) |
| Stubs build | `cargo check` passed on crate stubs, only unused-dep warnings | Lead audit (not re-run by this agent) |

Retrieval date for all external claims below: **2026-12-11**.

## Decision

| Choice | Decision | Version / form | Status |
|---|---|---|---|
| Rust edition | Edition 2024, workspace resolver 3, `rust-version = "1.100"`, `rust-toolchain.toml` channel `stable` | Root `Cargo.toml` (verified locally) | DECIDED — probe compiled |
| Typed errors | `thiserror` in libraries; `anyhow` only in executable orchestration (spec §4) | thiserror 2.0.21 pinned in workspace deps | DECIDED (use begins with Tier-0 slices) |
| Math | `glam` core types re-exported as canonical Vec/Mat/Quat; own `Transform3`/`Transform2`/`Aabb3` types composed from them (reconciled at integration 2026-12-11: re-export avoids a parallel incompatible math API) | glam 0.34.3 pinned | DECIDED + implemented (dabi_math tests pass) — see rationale below |
| Serialization | `serde` (add with first consumer crate) | serde 1.0.230 (`derive` feature), verified on crates.io 2026-12-11 | DEFERRED — was pinned, removed at integration because no Phase-0 crate consumes it and cargo warns on unused workspace deps; re-add unchanged when a consumer lands |
| Benchmarks | Criterion for the ECS 100k bench gate | criterion 0.8.2, dev-dependency of `dabi_ecs` | DECIDED — bench target declared, results not yet recorded |
| Rendering/platform | wgpu + winit (or validated target-specific alternatives) | — | **CANDIDATE-PLANNED — not yet probed, no version claimed** |
| Editor UI | egui with docking/multi-window/viewport | — | **CANDIDATE-PLANNED — not yet probed** |
| Physics | rapier2d/rapier3d behind physics traits | — | **CANDIDATE-PLANNED — not yet probed** |
| Scripting | Luau via mlua, typed Dabi bindings, limits/hot-reload | — | **CANDIDATE-PLANNED — not yet probed** (incl. web/mobile/JIT validation) |
| Audio | cpal or target adapter, real-time-safe mixer | — | **CANDIDATE-PLANNED — not yet probed** |

### Why glam instead of hand-rolled math

- Spec §4 mandates glam for SIMD math.
- docs.rs glam 0.34.3 (fetched 2026-12-11, HTTP success): SIMD-backed
  `f32`/`f64` vector/matrix/quaternion/affine types, column-major storage
  with column-vector convention, an `rh` camera module (right-handed,
  Y-up view space — matches our coordinate convention), serde impls that are
  identical with/without SIMD, MSRV 1.85.0, edition 2024 (crates.io API).
- Hand-rolling would duplicate SIMD alignment/padding behaviour (e.g.
  `Vec3A`/`Mat3A`) and camera-projection conventions for no Phase-0 benefit.
  Our own types in `dabi_math` keep the public API ours while reusing glam.

## Alternatives considered

- **Hand-rolled math types without glam:** rejected for Phase 0 — reimplements
  SIMD layout, swizzles, and projection constructors; slower to verify than
  pinning a probed crate. Revisit only if glam's API/layout blocks a target.
- **Older Rust edition (2021):** rejected — host toolchain 1.100.1 compiles
  edition 2024 (probe verified) and spec §4 defaults to it.
- **No benchmark harness / hand-timed loops:** rejected — Phase-0 gate is a
  100k-entity ECS benchmark on known hardware (spec §13); Criterion 0.8.2
  (fetched docs.rs 2026-12-11: statistics-driven micro-benchmarking) gives
  repeatable, comparable numbers.
- **Committing today to wgpu/egui/rapier/mlua/cpal versions:** rejected —
  none probed on this host; versions will be pinned only after a compiling
  probe per spec §4 ("subject to verified compatibility ADRs").

## Consequences

- Positive: one pinned, probed baseline (rustc 1.100.1, edition 2024,
  glam/thiserror/serde/criterion versions above) that `Cargo.lock` reproduces;
  Tier-0 slices can build against known APIs.
- Negative/cost: `stable` channel in `rust-toolchain.toml` is not an exact
  pin — a future stable release can drift APIs; mitigated by the probe-first
  rule and this ADR's revisit triggers.
- No claim is made about wgpu/Vulkan rendering, editor, physics, scripting,
  or audio until their Phase-1+ probes land.

## Top risks

1. Rust 1.100 / edition 2024 and 2026 crate versions shifting APIs under us
   (also `PROGRESS.md` risk 1).
2. glam SIMD alignment (`Vec3A` etc.) leaking layout assumptions into saved
   data — mitigated by own types + serde consistency note above.
3. Criterion noise on a shared desktop host producing a false bench verdict
   — mitigated by recording hardware/flags per spec §12.1 (planned
   `benchmarks/BASELINES.md`, not created yet).

## Revisit triggers

- Any pinned crate fails to compile/probe on a new target → new minor ADR.
- Toolchain bump beyond 1.100.1 → re-run edition-2024 probe + workspace gate.
- wgpu/winit, egui, rapier, mlua, or cpal probe (Phase 1+) → superseding ADR
  with verified versions before any crate depends on them.
- glam major/MSRV change incompatible with edition 2024 → re-evaluate math.
