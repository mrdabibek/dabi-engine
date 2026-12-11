# Dabi Engine — Roadmap (Phases 0–10)

Condensed from spec §13 (lines 430–461). A gate is PASSED only with evidence;
if unavailable (hardware/credentials), record BLOCKED and keep last-known-good
state — never declare a blocked phase complete. Scope/gate changes need an ADR.
Status labels per `AGENTS.md`/`PROGRESS.md`; Phase 0 core slice VERIFIED,
Phase 1 IN PROGRESS, later phases PLANNED. Per-phase detail and gates live in the spec; this file
is the index, not a replacement.

| Phase | Deliverable | Required gate (evidence) | Status 2026-12-11 |
|---|---|---|---|
| 0 — Foundation | Repo audit, Rust workspace/CI/docs, handles/math/time, basic job scheduling, archetype ECS, reflection/command contracts — in slices | fmt/clippy/tests; stale-handle and conflict tests; 100k ECS benchmark on known hardware; scoped allocation test | **VERIFIED core slice** (2026-12-11) — dabi_core/dabi_math/dabi_ecs + bench gate passed (`PROGRESS.md`); job scheduler/reflection/command contracts remain PLANNED slices of Phase 0 |
| 1 — First interactive vertical slice | Platform/windowing, wgpu capability detection, render-graph seed, working 3D viewport, transform/camera, real GLB import, minimal save/load, headless render | Rendered imported mesh; resize; shader-error fallback; deterministic scene reload; golden image; adapter documented | **IN PROGRESS** (2026-12-11) — VERIFIED (lead-run, RTX 3070/Vulkan): `dabi_platform` headless probe; offscreen render of synthetic triangle (PPM) and imported Khronos Box.glb via `samples/asset_gallery` (4 distinct colours, 52549 non-clear px); golden baselines #1/#2 (`fixtures/golden/`); `dabi_import` GLB parser; `dabi_render_graph` CPU seed; scene save/load (15 tests); workspace 151 tests pass, clippy clean. Remaining gate items: windowed mesh viewport runtime — IN PROGRESS (sibling slice; runtime UNVERIFIED, no desktop-launch claim), shader-error fallback magenta policy — PLANNED, resize runtime test — PLANNED, automated golden comparison test — PLANNED |
| 2 — Universal assets and scenes | GLB/glTF, FBX, OBJ, UUID/cache, hierarchy/prefabs, import diagnostics, Asset Lab, texture cook (formats gated individually) | Real textured FBX + GLB + OBJ; animated rig; stable reimport; malformed-fixture rejection; saved/reopened scene | PLANNED |
| 3 — Editor MVP | Docking, 2D/3D viewport, selection/gizmos, hierarchy/Inspector/browser, console, transactions, autosave, isolated PIE | User workflow build/edit/import/undo/redo/save/play through real UI; cold-start measurement | PLANNED |
| 4 — Gameplay | 2D/3D physics, input, Luau, animation, audio, plugin contracts and sandbox | Playable third-person demo: collisions, animation, spatial audio, script reload, sandbox rejection | PLANNED |
| 5 — Unified 2D and UI | Sprites, tilemaps, 2D physics, lighting, runtime UI, localization, visual tools | Playable 2D platformer with HUD/menu/audio; localization and input-focus tests | PLANNED |
| 6 — Export and mobile | CLI, runtime player, target cooking, platform profiles, Android/web/desktop builds (iOS/macOS on supported hosts) | Real artifacts/launches per available target; measured sizes; sustained device profiling; `doctor` errors | PLANNED (no Android/iOS tooling on this host — BLOCKED per target until SDKs exist, per `PROGRESS.md`) |
| 7 — AI Studio foundation | Provider client, tools, project retrieval, approvals, skill registry, AI UI, undoable authoring | Configured provider creates/modifies a playable scene; diff/undo; denial and rollback evaluations; local/offline behaviour | PLANNED |
| 8 — Multiplayer | Headless authoritative server, replication, prediction/reconciliation, lobby abstractions | 8-client automated simulation + playable arena; 150 ms RTT / 2% loss test with stated divergence/latency metrics | PLANNED |
| 9 — Pro creation and advanced graphics | Advanced render features, terrain, animation/visual/shader graphs, broader adapters, agent specialist workflows | Per feature: sample, captured output, performance budget, capability fallback; no all-or-nothing mega-merge | PLANNED |
| 10 — Beta / release | Docs/tutorials, templates, SDK/marketplace packaging, accessibility, reliability, audits, installers | Onboarding/export timing; migration/recovery tests; real device/OS matrix; security review; honest release notes | PLANNED |

Sequencing notes (spec §13): AI protocol/command design and editor contracts
start early (Phase 0) even though external AI integration follows a reliable
authoring API; importer infrastructure starts Phase 1 with FBX delivered
alongside GLB by Phase 2; Phase 9 experimental graphics have independent
go/no-go criteria and must not block stable basic gameplay indefinitely.

## Phase-0 measurement budgets (spec §12.1, targets — not achievements)

Baselines must be recorded with exact hardware, OS, toolchain/dependency
versions, build flags, warm-up, duration, and sample counts (planned
`benchmarks/BASELINES.md`; not created yet). Key budgets: ECS 100k entities
< 1 ms (defined transform/velocity query, release build); editor cold start
< 3 s; reload < 1 s; 60 FPS p95/p99 frame time; zero hot-loop allocations
after warm-up; 5% regression threshold. No budget is claimed as met yet.

## Validation samples (spec §13) — all PLANNED

Runnable samples using public engine APIs only; a sample needing a private
workaround means fixing the engine API or documenting a real limitation.

| Sample | Covers | Status |
|---|---|---|
| `samples/platformer_2d` | Tilemaps, animation, 2D physics, HUD, menus, audio | PLANNED |
| `samples/action_3d` | FBX/GLB props, rigged player, PBR, shadows, animation/IK, Luau, navigation, spatial audio | PLANNED |
| `samples/mobile_casual` | Touch arcade game, adaptive quality, real Android/web export measurements | PLANNED |
| `samples/arena_mp` | Eight-player authoritative arena, prediction/reconciliation, network simulation, headless server | PLANNED |
| `samples/asset_gallery` | Mixed-format imported scene, material/animation preview, reimport, optimisation comparisons | PLANNED |
| `samples/ai_game_builder` | Reproducible prompt-to-playable-project evaluation (plan/diff, tool records, Undo, tests) — not a canned response | PLANNED |

## Related documents

- `ARCHITECTURE.md` — tiers, conventions, Phase-0 decisions.
- `PROGRESS.md` — live ledger (owned by lead; this roadmap does not duplicate it).
- `docs/adr/0001-tech-stack.md`, `docs/adr/0002-ecs-strategy.md`.
