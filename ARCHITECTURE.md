# Dabi Engine — Architecture

Status: living document, refreshed against the tree 2026-12-12 (per-slice
verification ledger: `PROGRESS.md`). Source of truth for scope/gates:
spec §4 (`Dabi_Engine_MASTER_PROMPT_V2.md` lines 119–185). Policy: `AGENTS.md`.
Items not yet created are marked PLANNED, not decided here.

## Dependency DAG

Rule (spec §4, `AGENTS.md`): **a crate may depend only on earlier tiers.**
No same-tier dependencies unless the crates are split/re-tiered with an ADR;
an ordered subtier published by an ADR counts as earlier ordering within the
same numbered tier (Tier 2 `2a`/`2b`, ADR-0018; Tier 3 `3a`/`3b`, ADR-0012),
while same-subtier dependencies remain forbidden.
Public interfaces travel downward into contracts crates; concrete orchestration
sits at the top. External dependencies do not exempt internal layering.

**No empty crates:** later tiers and later crates are created only when a
vertical slice justifies them — no empty/`todo!()` shipping crates.

This table is maintained against the tree (workspace members in root
`Cargo.toml`, tier + purpose per each crate's `Cargo.toml` description);
spec §4 is the intended graph it is measured against:

| Tier | Crates / responsibility | State (tree-verified 2026-12-12; statuses mirror `PROGRESS.md`) |
|---|---|---|
| 0 | `dabi_core`, `dabi_math` (per `AGENTS.md`); spec §4 also lists `dabi_reflect_derive` here when reflection macros are justified | `dabi_core` VERIFIED (generational handles); `dabi_math` VERIFIED (glam-backed types/transforms); `dabi_reflect_derive` PLANNED — not created |
| 1 | `dabi_ecs`, `dabi_jobs`, `dabi_reflect`, `dabi_platform`, `dabi_vfs`, `dabi_input`: world storage, scheduling, reflection, platform abstractions, paths, input | `dabi_ecs` VERIFIED (archetype slice); `dabi_jobs` VERIFIED (scoped pool v1); `dabi_reflect` VERIFIED (runtime registry; editor Inspector integrated); `dabi_platform` VERIFIED headless / windowed IMPLEMENTED-UNVERIFIED; `dabi_input` VERIFIED (scoped action maps); `dabi_vfs` VERIFIED (scoped: `VfsPath` containment model, `FsVfs`/`MemVfs` backends, `dabi_import_worker --serve --root` adoption) |
| 2a | `dabi_asset_types`, `dabi_render_graph`, `dabi_commands`: stable data-contract leaves (ADR-0018) | `dabi_asset_types` VERIFIED (canonical types); `dabi_render_graph` VERIFIED (seed: CPU topo-order + hazard validation, no GPU execution); `dabi_commands` VERIFIED (scoped registry + journal) |
| 2b | `dabi_scene_types`, `dabi_ai_protocol`: stable composite contracts over 2a (ADR-0018) | `dabi_scene_types` VERIFIED (`.dabiscene` v1 envelope); `dabi_ai_protocol` VERIFIED (scoped contracts/state machine; provider loopback-stub) |
| 3 | `dabi_assets`, `dabi_import`, `dabi_render`, `dabi_physics`, `dabi_audio`, `dabi_anim`, `dabi_game_ai`, `dabi_ui`, `dabi_net`, `dabi_script`, `dabi_plugin`: independent subsystem implementations | `dabi_assets` VERIFIED (scoped cache + `.dabipak` pack); `dabi_import` VERIFIED (scoped GLB/glTF/OBJ/FBX/USD); `dabi_render` VERIFIED (offscreen/PBR/sprite slices); `dabi_physics` VERIFIED (scoped Rapier facade); `dabi_audio` VERIFIED (scoped decode/mixer/ring; cpal sink runtime UNVERIFIED); `dabi_anim` VERIFIED (sampling/pose/skin); `dabi_net` VERIFIED (scoped UDP transport/PacketSim/reliable lane); `dabi_script` VERIFIED (scoped sandboxed Luau host); `dabi_plugin` VERIFIED (scoped v1 manifest/capability contract + off-by-default `wasm` feature hosting Wasmtime 51.0.1 core-Wasm guests with fuel/memory caps and capability-gated `log`/`emit_command` imports; default builds contain zero Wasmtime code; ADR-0016 remains PROPOSED; evidence `docs/research/plugin-host-probe.md`); `dabi_ui` is Tier 3b (ADR-0012 subtier after `dabi_render` 3a): VERIFIED headless / windowed IMPLEMENTED-UNVERIFIED; `dabi_game_ai` VERIFIED (scoped grid A*/steering/perception v1) |
| 4 | `dabi_scene`, `dabi_cook`, `dabi_engine`: integration, resource lifecycle, runtime scheduling (split into ordered subtiers, e.g. scene/cook before engine) | `dabi_scene` VERIFIED (atomic save/load); `dabi_cook` VERIFIED (scoped KTX2 uncompressed/BC7/ASTC cook; ASTC GPU upload UNVERIFIED — no ASTC device); `dabi_engine` PLANNED — not created |
| 5 | `dabi_copilot`, `dabi_skill_host`, `dabi_export`: tool services consuming earlier interfaces | `dabi_skill_host` VERIFIED (scoped: VFS-contained `skill.json` discovery and catalog-validated registry over `dabi_vfs`/`dabi_ai_protocol`; `FsVfs`/`MemVfs` tests; evidence `docs/research/skill-host-probe.md`); `dabi_copilot` VERIFIED (headless Copilot service: deterministic preamble/history, policy-gated `scene.plan`/`transaction.preview`/`transaction.apply`/`transaction.undo` over `CanonicalScene` + `CommandJournal`, atomic rollback and undo tests over a stub provider); `dabi_export` PLANNED — no crate created (note: the `dabi export` command lives in `dabi_cli`, VERIFIED) |
| 6 | `dabi_editor`, `dabi_runtime`, `dabi_cli`, `dabi_import_worker`: applications and isolation executables; runtime links only required gameplay tiers | `dabi_editor` VERIFIED (headless) / windowed IMPLEMENTED-UNVERIFIED (egui shell); `dabi_runtime` VERIFIED (headless) / windowed IMPLEMENTED-UNVERIFIED (standalone player, no `dabi_editor` dependency); `dabi_cli` VERIFIED (`doctor`/`inspect`/`new`/`export`/`run`/`validate`/`formats`/`open`); `dabi_import_worker` VERIFIED (Blender converter binary + `--serve` NDJSON inspect loop consumed by the editor's long-lived worker session) |

Ordered subtiers (tree-verified 2026-12-12): Tier-2 `2b` → `2a` edges
`dabi_scene_types` → `dabi_asset_types` and
`dabi_ai_protocol` → `dabi_commands` are sanctioned by ADR-0018; likewise
`dabi_ui` (3b) → `dabi_render` (3a) is the ADR-0012-sanctioned ordered
subtier. Tier-6 spot-check (`cargo tree`): `dabi_editor`,
`dabi_runtime`, `dabi_cli`, and `dabi_import_worker` depend only on
Tiers 0–4 — no Tier-6→Tier-6 edges.

Samples are workspace members outside this table's crates-only scope:
`asset_gallery`, `action_3d`, `platformer_2d`, `arena_mp`, `vehicle_drive`
(each declared Tier 6 in its `Cargo.toml`; statuses in `PROGRESS.md`).
PLANNED crates have no crate directory: `dabi_reflect_derive`,
`dabi_engine`, `dabi_export`.

Dependency direction is machine-checked by `cargo xtask check-architecture`
(standalone `xtask/` crate, spec §4; also the gate `arch` stage): it
reads `cargo metadata --no-deps --locked` and checks every workspace
member (the crates above plus the Tier-6 samples) against `TIER_TABLE` in
`xtask/src/lib.rs`. Every workspace member must be registered (unknown
members fail loudly), every table entry must exist in the workspace, and
every normal workspace dependency must point to a strictly earlier tier
(ordered subtiers count as earlier; same-tier and self edges fail).
Details and limitations: `docs/research/xtask-architecture-check.md`.
Adding or re-tiering a workspace member requires updating `TIER_TABLE` in
the same change.

## Current reality

Tree-verified 2026-12-12: workspace `Cargo.toml` (resolver 3, edition 2024),
`Cargo.lock`, and `rust-toolchain.toml` (channel `stable`) exist; `git` on
branch `main` with commit history. The tier table above is the crate
inventory: 32 crates plus 7 samples are workspace members (root `Cargo.toml`
`members`). Per-slice verification status lives in `PROGRESS.md` (latest
joint gate recorded there; fmt/clippy `-D warnings`/doc clean — see its
2026-08 joint-gate sections); windowed/GUI paths remain
IMPLEMENTED-UNVERIFIED pending user-desktop runs, as recorded there.
Workspace-pinned dependencies live in root `Cargo.toml`
`[workspace.dependencies]` (exact pins documented per ADR-0006–0012).
See `docs/adr/0001-tech-stack.md` and `docs/research/toolchain-and-crates.md`.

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
`dabi_jobs` (Tier 1) exists as a scoped thread-pool v1 (VERIFIED scoped,
`PROGRESS.md`); work-stealing/DAG scheduling per spec §5 is not yet
implemented. Parallel ECS scheduling, deterministic lockstep
configuration, and real-time audio threading are PLANNED for their phases
(spec §4) — no guarantees are claimed now.

## Ownership and lifetime

Phase-0 decisions:

- Generational handles are the Tier-0 lifetime mechanism (`dabi_core`,
  VERIFIED): stale-handle rejection is a Phase-0 gate (spec §13).
- Resource lifetime beyond handles: PLANNED (Tier-4 integration, Phase 1+).

## Safety and unsafe

- High-level crates: `#![forbid(unsafe_code)]` (workspace lint in root
  `Cargo.toml`, verified locally). Narrow unsafe, if ever justified, needs
  `// SAFETY:` invariants plus bounds/aliasing/lifetime tests and review
  (spec §4). No unsafe is introduced by Phase-0 docs.

## Error flow

Decided (Phase 0):

- Libraries: typed errors via `thiserror` (workspace dep `2.0.21`).
- Executables/orchestration only: `anyhow` by policy (not yet used — no
  manifest depends on it as of 2026-12-12; the binaries `dabi_cli`,
  `dabi_editor`, `dabi_runtime`, and `dabi_import_worker` all exist).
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
