# Dabi Engine — Progress Ledger

Status labels: VERIFIED · IMPLEMENTED-UNVERIFIED · FAILED · BLOCKED · PLANNED.
Spec: `Dabi_Engine_MASTER_PROMPT_V2.md`. Policy: `AGENTS.md`.

## Environment audit (2026-12-11)

- Working dir `/home/xz/Projects/Dabi engine` was EMPTY, not a git repo → greenfield. Addendum: `git init` on `main` done 2026-12-11; initial Phase 0 commit `d2aba1d` created same day (user-authorized).
- VERIFIED: Linux x86_64 (Arch, kernel 7.3.6), 16 cores, 15 GiB RAM, Wayland (`DISPLAY=:0`), Vulkan 1.4.363 present (`vulkaninfo`).
- VERIFIED: `rustc/cargo 1.100.1` stable, edition 2024 compiles (probe in `/tmp/opencode/probe`).
- VERIFIED: network + crates.io reachable. Versions checked via crates.io API 2026-12-11:
  glam 0.34.3, serde 1.0.230 (verified, NOT yet pinned — no consumer; see ADR-0001), thiserror 2.0.21, criterion 0.8.2.
- Git 2.56.1 present. No Android SDK/NDK, no macOS/iOS tooling on this Linux host (expected; later phases BLOCKED per target until SDKs exist).

## Phase 0 — Foundation (VERIFIED core slice, 2026-12-11)

Built by 4 parallel agents with disjoint ownership, integrated and re-verified by lead:

| Item | Status | Evidence |
|---|---|---|
| Workspace skeleton (`Cargo.toml`, toolchain, CI, licenses) | VERIFIED | `cargo check --workspace --locked` pass |
| `dabi_core` generational handles (`Store<T>`, `GenerationalId`, `HandleError`) | VERIFIED | 18 tests pass (6 unit + 10 integration + 2 doc); lead re-run |
| `dabi_math` (glam re-export + Transform3/2, Aabb3, projections) | VERIFIED | 14 tests pass; lead re-run. RH/Y-up/-Z verified by tests |
| `dabi_ecs` archetype slice (World, migration, ticks, CommandBuffer) | VERIFIED | 19 tests pass; lead re-run |
| ECS 100k integrate bench | VERIFIED (quick-mode indication) | lead re-run: ~538 µs for 100k entities (`--quick`); formal §12.1 baseline PLANNED — see `benchmarks/BASELINES.md` |
| `ARCHITECTURE.md`, ADR-0001/0002, research notes, `ROADMAP.md` | VERIFIED (delivered + spot-checked) | 6 files, 460 lines; unverified items explicitly marked |
| Workspace gate: fmt / clippy -D warnings / test / check --locked | VERIFIED | all pass, zero warnings (lead run 2026-12-11) |

### Known debt / limitations (honest)

- `dabi_ecs::Entity` duplicates `dabi_core::GenerationalId` semantics deliberately (parallel slices); unify when ECS depends on dabi_core (Tier 1 → Tier 0 allowed).
- ECS: deferred spawn unsupported (documented); no Removed tick tracking; `World` not `Send/Sync`; boxed columns cost pointer chase (measured fast enough for Phase 0 gate).
- Spec §4 Tier 0 lists `dabi_reflect_derive`; Phase 0 creates it only when reflection slice justifies (no empty crates rule). Noted in ARCHITECTURE.md.
- `serde` verified 1.0.230 but unpinned until first consumer crate (ADR-0001 updated at integration).

### Three biggest risks (unchanged)

1. Rust 1.100/edition-2024 + 2026 crate versions shifting APIs — mitigated by pinning verified versions + compiling tests.
2. Custom ECS correctness at scale — mitigated by migration/stale/tick tests; ADR-0002 fallback triggers (hecs/Bevy ECS) defined.
3. Scope explosion — mitigated by vertical slices + honest labels.

## Next action

Phase 1 first slice: `dabi_platform` (winit window) + wgpu capability probe on this
host's Vulkan adapter, then a real GLB import into a viewport with headless render
test. Before that: initial git commit (pending user authorization).
