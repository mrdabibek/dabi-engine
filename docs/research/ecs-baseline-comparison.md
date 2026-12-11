# Research — ECS baseline comparison (Phase 0)

Date accessed: **2026-12-11** for every external claim. Decision context:
`docs/adr/0002-ecs-strategy.md` (spec §4: custom archetype ECS is the goal;
benchmark vs Bevy ECS/hecs before committing to unsafe optimisations).
Rule: unfetched/unprobed items are marked NOT VERIFIED — no perf numbers are
claimed for any option; no comparative bench has been run yet.

## Sources actually fetched (2026-12-11)

| Source | URL | Result |
|---|---|---|
| hecs docs | https://docs.rs/hecs/latest/hecs/ | OK — resolves to hecs 0.11.2; crate docs returned |
| hecs repo (licence/README) | https://github.com/Ralith/hecs | OK — README + `LICENSE-APACHE`/`LICENSE-MIT` present; licence section returned |
| Bevy ECS docs | https://docs.rs/bevy_ecs/latest/bevy_ecs/ | OK — resolves to bevy_ecs 0.20.1; crate docs returned (incl. MIT/Apache licence badge) |

## Comparison table

| Dimension | Custom archetype (planned slice) | Bevy ECS 0.20.1 (docs.rs, fetched) | hecs 0.11.2 (docs.rs/GitHub, fetched) |
|---|---|---|---|
| Model | Archetype columns; World + generational Entity + change ticks + deferred commands (`PROGRESS.md` plan; implementation by other agent, separately verified — not verified here) | Entities/components/systems/resources; **Tables** default storage, optional **SparseSet** per component ("fast iteration" vs "fast adding/removing") | **Archetype** = entities with same component types; dense contiguous column per component type; "library, not a framework", no explicit System abstraction |
| Scheduling | PLANNED — none decided yet; parallel scheduling not in Phase-0 slice scope | Schedules + system sets; built-in parallel executor runs systems in parallel by default subject to dependencies | None built in — queries run from regular code (per docs: organise your application however you like) |
| Change detection | Change ticks in Phase-0 slice scope (PLANNED contract) | `Changed<T>`/`Added<T>` query filters; resources expose change state | `ChangeTracker`/`Changes` types present in API listing |
| Safety (API) | Safe Rust required: workspace `#![forbid(unsafe_code)]` (local `Cargo.toml`) | Docs present a safe, normal-types API; **internal unsafe use NOT VERIFIED** from fetched top-level page | Docs present safe API ("Random access is simple and safe"); **internal unsafe use NOT VERIFIED** from fetched pages |
| Maturity signal | Pre-implementation (Phase 0) | Version 0.20.1 on docs.rs (fetched); download/star counts **NOT VERIFIED** in this pass | Version 0.11.2 on docs.rs (fetched); GitHub page showed 1.4k stars (weak signal only) |
| Licence | MIT OR Apache-2.0 (workspace, `AGENTS.md`) | **MIT OR Apache-2.0** — licence badge on fetched docs.rs page | **MIT OR Apache-2.0** — `LICENSE-APACHE` + `LICENSE-MIT` + licence section on fetched GitHub page |
| Dependency posture | Own slice + Tier-0 deps only | Bevy-internal crates (e.g. `bevy_ptr`, `bevy_utils` re-exported per docs); closure size **NOT VERIFIED** | Docs claim "small dependency closure" (claim as stated; count **NOT VERIFIED**) |

## Decision

Per ADR 0002: build the **minimal custom archetype slice in safe Rust** behind
our own World API, pass correctness tests (stale handles, migration, change
ticks), then run the **100k Criterion gate** (spec §12.1 budget: defined
transform/velocity query, release build, recorded hardware) before any
unsafe optimisation. Bevy ECS / hecs remain documented fallbacks behind the
same API boundary.

## Evidence that would change this decision

- Custom slice misses the 100k budget after reasonable safe optimisation
  while a baseline meets it on the same host/query → adopt that baseline.
- Recurring migration/stale-handle/change-tick correctness defects →
  adopt a baseline; do not ship around failing tests.
- Scheduling needs (safe parallelism) exceed Phase-0/1 scope → hecs if a
  library suffices, Bevy ECS if its executor/change-detection is decisive;
  sub-choice needs its own ADR amendment with bench evidence.
- Licence/API changes in a future Bevy ECS or hecs release (verify by
  re-fetching; current MIT OR Apache-2.0 confirmed 2026-12-11).

## NOT VERIFIED in this pass

Head-to-head performance; internal `unsafe` usage of Bevy ECS/hecs;
dependency-closure counts; Bevy/hecs behaviour on non-Linux targets;
target-specific (web/mobile) ECS constraints.
