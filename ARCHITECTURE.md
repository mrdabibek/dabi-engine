# Dabi Engine — Architecture

Status: Phase 0 (in progress, 2026-12-11). Source of truth for scope/gates:
spec §4 (`Dabi_Engine_MASTER_PROMPT_V2.md` lines 119–185). Policy: `AGENTS.md`.
This document records only decisions made for Phase 0; future items are marked
PLANNED, not decided here.

## Dependency DAG

Rule (spec §4, `AGENTS.md`): **a crate may depend only on earlier tiers.**
No same-tier dependencies unless the crates are split/re-tiered with an ADR.
Public interfaces travel downward into contracts crates; concrete orchestration
sits at the top. External dependencies do not exempt internal layering.

**No empty crates:** later tiers and later crates are created only when a
vertical slice justifies them — no empty/`todo!()` shipping crates.

This is the intended graph from spec §4, not a creation list:

| Tier | Crates / responsibility | Phase-0 state |
|---|---|---|
| 0 | `dabi_core`, `dabi_math` (current per `AGENTS.md`); spec §4 also lists `dabi_reflect_derive` here when reflection macros are justified | `dabi_core`, `dabi_math` in progress (see below); `dabi_reflect_derive` PLANNED — not created |
| 1 | `dabi_jobs`, `dabi_reflect`, `dabi_ecs`, `dabi_platform`, `dabi_vfs`, `dabi_input`: scheduling, reflection, world storage, platform abstractions, paths, input | `dabi_ecs` in progress; the rest PLANNED — not created |
| 2 | `dabi_asset_types`, `dabi_render_graph`, `dabi_scene_types`, `dabi_commands`, `dabi_ai_protocol`: stable data/transaction/provider contracts | PLANNED (contracts design docs are a Phase-0 plan item; no crates created) |
| 3 | `dabi_assets`, `dabi_import`, `dabi_render`, `dabi_physics`, `dabi_audio`, `dabi_anim`, `dabi_game_ai`, `dabi_ui`, `dabi_net`, `dabi_script`: independent subsystem implementations | PLANNED |
| 4 | `dabi_scene`, `dabi_cook`, `dabi_engine`: integration, resource lifecycle, runtime scheduling (split into ordered subtiers, e.g. scene/cook before engine) | PLANNED |
| 5 | `dabi_copilot`, `dabi_skill_host`, `dabi_export`: tool services consuming earlier interfaces | PLANNED |
| 6 | `dabi_editor`, `dabi_runtime`, `dabi_cli`, `dabi_import_worker`: applications and isolation executables; runtime links only required gameplay tiers | PLANNED |

Intended check (later phase, PLANNED): dependency direction verified by
`cargo metadata` plus an `xtask check-architecture` (spec §4). Not present yet.

## Current Phase-0 reality

Verified locally 2026-12-11 (lead audit; cheaply re-checked by this agent):
workspace `Cargo.toml` (resolver 3, edition 2024), `Cargo.lock`, and
`rust-toolchain.toml` (channel `stable`) exist; `git init` on branch `main`
with no commits yet. Crate stubs built (`cargo check` passed with only
unused-dependency warnings on stubs, per lead audit).

Three crates are being implemented now by other agents — **in progress,
implementation separately verified (not verified by this document)**:

| Crate | Tier | Phase-0 slice |
|---|---|---|
| `dabi_core` | 0 | Generational handles |
| `dabi_math` | 0 | glam-backed own types |
| `dabi_ecs` | 1 | Archetype slice (World, generational Entity, component columns, transform+velocity query, change ticks, deferred commands) + 100k-entity Criterion bench (`ecs_transform_velocity`, declared in `crates/dabi_ecs/Cargo.toml`) |

Workspace-pinned dependencies (root `Cargo.toml`, `Cargo.lock`):
`glam 0.34.3`, `serde 1.0.230`, `thiserror 2.0.21`, `criterion 0.8.2`.
See `docs/adr/0001-tech-stack.md` and `docs/research/toolchain-and-crates.md`.
Nothing beyond these three crates exists yet.

## Coordinate conventions

Decided (Phase 0, `AGENTS.md`):

- 3D: right-handed, Y-up, `-Z` forward, units in meters.
- 2D: XY plane, explicit layering, configurable pixels-per-unit.

TBD — do not invent here; owner phase in parentheses:

- Colour space / linear-vs-sRGB handling (PLANNED, Phase 1 render / Phase 2 texture cook).
- UV origin/orientation and tangent-space conventions (PLANNED, Phase 1–2 render/assets).
- Importer handedness/axis conversions (PLANNED, Phase 2 universal assets).
- Optional f64 world coordinates / origin rebasing (spec §4 names them as optional; PLANNED, decision deferred).

## Threading

Phase-0 decision only: Rust ownership first; no threading model is decided yet.
`dabi_jobs` (Tier 1 basic job scheduling) is a Phase-0 plan item and is
PLANNED/not created. Parallel ECS scheduling, deterministic lockstep
configuration, and real-time audio threading are PLANNED for their phases
(spec §4) — no guarantees are claimed now.

## Ownership and lifetime

Phase-0 decisions:

- Generational handles are the Tier-0 lifetime mechanism (`dabi_core`,
  in progress): stale-handle rejection is a Phase-0 gate (spec §13).
- Resource lifetime beyond handles: PLANNED (Tier-4 integration, Phase 1+).

## Safety and unsafe

- High-level crates: `#![forbid(unsafe_code)]` (workspace lint in root
  `Cargo.toml`, verified locally). Narrow unsafe, if ever justified, needs
  `// SAFETY:` invariants plus bounds/aliasing/lifetime tests and review
  (spec §4). No unsafe is introduced by Phase-0 docs.

## Error flow

Decided (Phase 0):

- Libraries: typed errors via `thiserror` (workspace dep `2.0.21`).
- Executables/orchestration only: `anyhow` (PLANNED — no binary exists yet).
- No `unwrap`/`expect` on untrusted data, frame loops, or recoverable paths.

## Event ordering

PLANNED. Phase-0 slice scope includes ECS change ticks and deferred commands
(`PROGRESS.md` plan); the formal ordering contract (when commands apply,
change-tick semantics across systems) is part of the Phase-0 contracts design
work and is not decided in this document.

## Feature flags

Phase-0 decisions: workspace lints (`unsafe_code = "forbid"`, clippy
`all`/`pedantic = warn`) are the only enforced configuration so far.
Feature profiles and capability negotiation (e.g. wgpu backends), and keeping
optional AI/heavy-importer/GUI/cook dependencies out of minimal exports
(spec §4), are PLANNED for Phase 1+ when those crates exist.

## Related documents

- `ROADMAP.md` — phases 0–10, gates, validation samples.
- `docs/adr/0001-tech-stack.md` — toolchain/crate decisions and evidence.
- `docs/adr/0002-ecs-strategy.md` — ECS strategy and fallback triggers.
- `docs/research/toolchain-and-crates.md`, `docs/research/ecs-baseline-comparison.md`.
