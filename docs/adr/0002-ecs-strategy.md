# ADR 0002 — ECS strategy: custom archetype slice with a benchmark gate

Status: Accepted for Phase 0 (2026-12-11). Spec basis: §4 ("Custom
data-oriented archetype ECS as original product goal. Benchmark against
established ECS baselines such as Bevy ECS or hecs before committing to
complex unsafe optimizations"), §12.1 (ECS 100k entities < 1 ms budget),
§13 Phase 0 gate (100k ECS benchmark on known hardware).
Comparison detail: `docs/research/ecs-baseline-comparison.md`.

## Context

The spec's original product goal is a custom archetype ECS, but it explicitly
requires benchmarking against Bevy ECS / hecs before committing, and falling
back to a documented alternative if the custom ECS cannot meet correctness or
scheduling needs — "rather than faking success". Phase 0 must therefore decide
a *procedure*, not just a winner: build the minimal custom slice behind a
stable World API, measure it against the gate, and keep a real fallback.

External evidence fetched 2026-12-11 (see research note for URLs/results):

- **hecs 0.11.2** (docs.rs): "high-performance, minimalist" ECS *library, not
  a framework*; archetype = "collection of entities having the same component
  types"; entities queried from regular code, no System abstraction required.
- **Bevy ECS 0.20.1** (docs.rs): engine-built ECS with component tables by
  default plus optional SparseSet storage, change detection (`Changed`/
  `Added`), and a schedule with a parallel executor that runs systems in
  parallel by default subject to declared dependencies.

## Decision framework

Proceed in this order; each step is a gate, not a formality:

1. **Minimal custom archetype slice, safe Rust.** `dabi_ecs` (Tier 1):
   World, generational Entity, archetype component columns, a
   transform+velocity query, change ticks, deferred commands
   (`PROGRESS.md` Phase-0 plan). Workspace lint `#![forbid(unsafe_code)]`
   applies (root `Cargo.toml`, verified). Correctness first: stale-handle,
   archetype-migration, and change-tick tests before any optimisation.
2. **100k benchmark gate.** Criterion bench `ecs_transform_velocity`
   (declared in `crates/dabi_ecs/Cargo.toml`) on the verified host
   (16 cores, 15 GiB, rustc 1.100.1). Budget context: spec §12.1
   "ECS 100k entities < 1 ms" for a defined transform/velocity query in a
   release build. Record hardware/flags/durations per §12.1 settings;
   a noisy or unrecorded run is not a pass.
3. **Compare honestly.** Same query shape against Bevy ECS and hecs baselines
   (research note lists what is known today; bench comparisons are PLANNED,
   not yet run — no perf numbers are claimed in this ADR).

## Fallback triggers

Adopt hecs or Bevy ECS behind the same `dabi_ecs` World API if any of these
hold after the gate (documented evidence, not preference):

- The 100k transform/velocity bench cannot meet the §12.1 budget after
  reasonable safe-Rust optimisation, while a baseline demonstrably can on
  the same host/query.
- Correctness defects recur in archetype migration, stale handles, change
  ticks, or deferred-command application despite property/stale-handle tests.
- Needed scheduling (e.g. safe parallel system execution) cannot be built
  within Phase-0/1 scope without unsafe complexity the spec forbids us to
  rush into.
- Maintenance cost of the custom slice blocks Phase-1 vertical-slice work.

Choice between fallbacks at that point: hecs if a minimal, framework-free
library suffices (its stated design); Bevy ECS if schedule/parallel-executor
and change-detection machinery are the deciding need. That sub-decision
requires the bench/comparison evidence above and its own ADR amendment.

## API-boundary rationale

Gameplay and later tiers must depend on *our* World/Entity/query surface, not
on a vendor ECS type directly. Keeping `dabi_ecs` as the boundary means a
fallback swap changes one Tier-1 crate's implementation, not every system
above it — the same tiering logic as `ARCHITECTURE.md`. Conversely, if the
custom slice passes, we own the archetype layout the spec asks for without
having pre-committed to unsafe optimisations.

## Consequences and risks

- Cost: we pay for a custom slice that might be thrown away. Bounded by
  keeping it minimal and gating before features grow.
- Risk: benchmark gaming (unrealistic query/shape) — mitigated by using the
  spec's defined transform/velocity query and recording full §12.1 context.
- Risk: API boundary leaks vendor concepts early — mitigated by this ADR:
  no Bevy/hecs types in public signatures of Tier-2+ contracts (PLANNED).

## Revisit triggers

- Bench gate result (pass/fail) recorded → confirm or replace this decision.
- A Tier-2+ consumer needs scheduling/reflection features the slice lacks.
- Bevy ECS or hecs releases a version whose licence/API changes the
  comparison (licences as of 2026-12-11: both MIT OR Apache-2.0 — verified,
  see research note).
