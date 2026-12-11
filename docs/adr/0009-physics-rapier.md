# ADR 0009 — Physics: Rapier 0.36.1 behind a Tier-3 `dabi_physics` facade

Status: **ACCEPTED** (2026-12-11, lead decision on G5 probe evidence:
drop/settle y=-0.500070, bit-determinism same-host PASS). Pin:
`rapier3d = { version = "=0.36.1", features = ["enhanced-determinism"] }`.
The `dabi_physics` crate is created by the slice defined below (no-empty-crates rule).
Evidence: `docs/research/rapier-physics-probe.md` (census 2026-12-11 +
compile/runtime probe in `/tmp/opencode/rapier-probe/`:
default-features build 32.56 s and `enhanced-determinism` build 27.28 s
on rustc 1.100.1, drop/settle/determinism/raycast all PASS verbatim there).
Scope/gates: spec §8 line 287 (Rapier abstraction: rigid bodies,
colliders, filters, queries, sensors, joints, character controllers,
CCD, ragdolls, vehicles; fixed stepping, transform synchronization,
debug drawing, deterministic configuration, replay hashes), spec §5
line 194 (fixed-step accumulator, max catch-up policy, local-vs-
cross-platform determinism distinction), §4 tier DAG.
Sync surface: `crates/dabi_ecs/src/world.rs` (`World::insert/get/get_mut/
for_each2_mut/was_changed`) and `crates/dabi_math/src/lib.rs`
(`Transform3 { translation, rotation: Quat, scale }`, glam f32).

## Context

Phase 4 needs the first physics slice. The probe established:

- **Rapier 0.36.1 is current and buildable here**: `rapier3d`/`rapier2d`
  0.36.1 (2026-10-10, Apache-2.0 only, MSRV 1.86 ≤ workspace 1.100),
  pure Rust (no `build.rs`), collision backend `parry3d 0.31.1`,
  `nalgebra ^0.35` (resolved 0.35.0), `glamx 0.3.1` → `glam 0.33.12`.
  The f32 twins are the right shape for `dabi_math` (glam 0.34.3, f32);
  `rapier3d-f64` 0.36.1 exists but is not used (see Decision 4).
- **The 0.36 API differs from pre-0.36 tutorials in load-bearing ways**
  (all verified in registry source, research §1–§4): `step()` also takes
  `MultibodyJointSet` + `SoftBodySet`; the old owned `QueryPipeline` is
  gone — queries use a view from `BroadPhaseBvh::as_query_pipeline(...)`;
  `DefaultBroadPhase` replaces the old `BroadPhase`; there is no
  `simd-stable`/`simd-nightly` feature (`simd8` instead, and it
  compile-errors combined with `enhanced-determinism`); CCD gained a
  default tier (fast bodies auto-sweep fixed colliders) on top of
  `RigidBody::enable_ccd` / `RigidBodyBuilder::ccd_enabled`. Coding to
  memory of older Rapier would not compile; coding to the pinned
  version's registry tests does (probe §2, first-try PASS).
- **Runtime proof so far is narrow but real**: distinct-components
  scene (fixed ground cuboid half-extents (10,1,10) with top at `y=-1`,
  ball `r=0.5` from `y=5`, gravity `-9.81`, dt `1/60` × 120) falls,
  settles at `y=-0.500070` with `vy=0`, reproduces **bit-identically**
  across two fresh worlds (`to_bits` pos+vel equal), and a
  `QueryPipeline` raycast hits. Same-host only; single sleeping ball
  is a weak determinism scene (research §2).
- **ECS is ready to stay agnostic**: `Component` is blanket-implemented
  for any `'static` type (`component.rs:14`), `get_mut`/`for_each2_mut`
  stamp changed ticks, and `was_changed` exists — everything a sync
  layer in a *separate downstream crate* needs, without touching
  `dabi_ecs`. Constraint found: `for_each2_mut` yields `(&mut A, &mut B)`
  **without the `Entity`**, so the body handle must travel inside the
  physics component paired with `Transform3` (Decision 2).
- **Spec §8 nouns all exist at source level** in 0.36.1 (joints,
  `KinematicCharacterController`, `DynamicRayCastVehicleController`,
  `debug-render` feature, sensors/filters) — presence only; none of
  them is runtime-proven yet (research §5 table).

## Decision (PROPOSED)

1. **Adopt Rapier 0.36.1 (f32) behind a new Tier-3 crate
   `dabi_physics`, exact pins:**
   `rapier3d = { version = "=0.36.1", features = ["enhanced-determinism"] }`
   and `rapier2d` identically when the 2D slice lands. No direct
   workspace pins for `parry*`/`nalgebra`/`glamx` in slice 1 (no direct
   consumer yet — same rule as Phase-1 serde/bytemuck). Exact `=`
   pins because 0.Y.Z upstream breaks per minor (ufbx/egui precedent);
   any bump re-runs the probe shapes. Features slice 1: `parallel`
   **off**, `simd8` **off**, `debug-render` **off** (own compile check
   when debug draw lands).
2. **Facade trait, zero Rapier types leak.** Public API of
   `dabi_physics` is owned types only: trait `PhysicsWorld` (our trait;
   the concrete type is `RapierPhysicsWorld`) with methods over
   `BodyId`/`ColliderId` newtypes (generational, own semantics),
   `BodyDesc`/`ColliderDesc` (incl. an own `ShapeDesc` enum:
   cuboid-half-extents, ball radius, …), and `dabi_math::Transform3`
   values. No `rapier*`, `parry*`, `nalgebra`, or `glamx` type appears
   in any public signature, and **`dabi_ecs` gains no physics
   dependency or type** — physics components (`PhysicsBody`,
   `PhysicsCollider`) are defined in `dabi_physics` (Tier 3 → Tier 1
   `dabi_ecs` and Tier 0 `dabi_math` are legal DAG edges) and stored as
   ordinary ECS components via the blanket `Component` impl.
   The concrete world wraps the **distinct components** explicitly
   (pipeline/islands/broad+narrow phase/body+collider sets/joint sets/
   CCD solver, exactly as probed), not Rapier 0.36's convenience
   `PhysicsWorld` wrapper, so dt, solver config, and query-view
   construction stay owned by the facade. Rapier's wrapper is a revisit
   candidate only with probe evidence.
3. **Transform sync contract (slice 1):**
   - Dynamic bodies: after each fixed step, write Rapier
     translation+rotation into the entity's `Transform3` via
     `for_each2_mut::<Transform3, PhysicsBody>` (handle lives in
     `PhysicsBody`, per the no-`Entity`-in-iteration constraint) or
     `get_mut`; `Transform3.scale` is **left untouched** — Rapier poses
     have no scale, shape sizes carry meters, and parent-scale
     propagation is a scene/hierarchy (Tier 4) concern, stated as a
     limitation, not papered over.
   - Fixed bodies: placement is read from `Transform3` at build/
     rebuild time. Kinematic bodies: read `Transform3` per step into
     Rapier's next kinematic position (velocity-based kinematics are
     out of slice 1).
   - Spawn/desync detection uses existing ticks: a `PhysicsBody`
     whose `Transform3` `was_changed` at the current tick (or which
     has no facade handle yet) is (re)created in the facade; despawned
     entities (stale handle check via `World::is_alive`) remove bodies.
     Slice 1 implements the dynamic-readback + fixed-placement paths
     and tests exactly those (Slice item b); the kinematic path is
     declared, not silently stubbed — it lands with its own test or
     not at all.
4. **Fixed stepping owned by the engine loop (spec §5), not Rapier.**
   `dabi_physics` exposes `step_fixed()` with **no dt parameter**: it
   always advances exactly `PhysicsConfig.dt` (default `1.0/60.0`).
   The accumulator, frame-delta clamp, and max-catch-up policy live in
   the Tier-4 engine loop; calling the facade with a variable dt is
   impossible by construction. Zero-dt Rapier steps are never issued
   by the facade.
5. **Deterministic configuration is an explicit opt-in, claimed only
   same-host.** `PhysicsConfig { dt, gravity, deterministic: bool,
   solver_iterations, … }`: `deterministic = true` pins dt constant,
   single-threaded step (`parallel` off in the pin), `simd8` off, and
   fixed iteration counts — and the crate pin enables
   `enhanced-determinism` (pure-Rust `libm` via simba, scalar-math/
   stable-order parry path; research §4) from slice 1. Acceptance is a
   **replay-hash test**: two fresh facade worlds, identical inputs,
   multi-body *awake* scene (upstream issue-868 shape, not a sleeping
   ball), `to_bits` equality over all body poses+velocities.
   **Cross-platform lockstep is NOT claimed** (spec §5 line 194):
   upstream's IEEE-754 claim is recorded as upstream's claim; proving
   per-platform hashes is a separate future probe.
6. **Licenses/tree hygiene:** Rapier/parry/nalgebra are Apache-2.0-only
   — record in `dabi_physics` third-party notices. The slice must run
   the `cargo tree -i glam` audit (workspace glam 0.34.3 vs glamx's
   glam 0.33.12) and convert between glam generations **component-wise
   only**; re-exporting Rapier's glam/`nalgebra` types is forbidden by
   Decision 2. `#![forbid(unsafe_code)]` applies to `dabi_physics`
   (Rapier itself is safe Rust; the facade adds no unsafe).

## Phase-4 first physics slice (scoped; no fake physics)

New Tier-3 crate `dabi_physics` + workspace pins above. Exactly:

- **(a) Cuboid drop test (headless, via facade):** fixed ground cuboid
  + dynamic ball through `PhysicsWorld` trait methods only; step 120 ×
  fixed dt; assert settle (top-of-ground + radius, ±0.15) and
  `|vy| < 0.5`, mirroring the probe numbers (`y=-0.500070` shape).
  Plus the replay-hash determinism test from Decision 5 (multi-body
  awake scene, fresh worlds, `to_bits` equality) — same-host claim
  only, recorded as such in `PROGRESS.md`.
- **(b) Body↔collider sync roundtrip:** ECS `World` in test:
  spawn entity, insert `Transform3` + `PhysicsBody` + `PhysicsCollider`
  (facade-defined components), build facade bodies from them, step via
  the sync function, assert `Transform3.translation/rotation` updated
  from Rapier, `scale` preserved verbatim, and the changed tick is
  stamped (`was_changed` at the step's tick). Fixed-body placement
  readback (move `Transform3` → rebuild → query hits at new spot) is
  the second half of the roundtrip.
- **(c) CCD tunnel test (measured, three variants):** fast small body
  vs thin fixed wall at fixed dt. Variants: defaults
  (`ccd_enabled=false`, `max_ccd_substeps=1` — 0.36 default tier may
  already stop it), `ccd_enabled=true`, and CCD fully off
  (`max_ccd_substeps=0` — the only honest "off" baseline in 0.36).
  The test asserts the **measured** outcome per variant; expected
  values are recorded from the first slice run, not assumed. This
  pins the 0.36 default-tier semantics into our test suite so an
  upstream bump that changes them fails loudly.
- **Update `PROGRESS.md`** with VERIFIED/IMPLEMENTED-UNVERIFIED per
  item; workspace gate (fmt/clippy `-D warnings`/test/check
  `--locked`) green before the slice is called done.
- **Explicitly out of scope (no placeholder APIs):** joints, character
  controller, vehicles, ragdolls, sensors/events wiring, contact
  modification hooks, 2D world, `debug-render` drawing, parallel
  stepping, sleeping tuning, f64 variants, snapshot/serialization of
  physics state. Each arrives as its own slice with its own probe,
  per spec §8 staging. Trait methods for out-of-scope features are
  **not** pre-declared.

## Alternatives considered

- **Custom Verlet/toy integrator — rejected.** §8 requires CCD,
  joints, character control, and vehicles; hand-rolling those on a
  toy solver is the most expensive path to the spec's own list, with
  no determinism story. (A toy remains legitimate for a future
  *deterministic-lockstep* experiment, under its own ADR.)
- **Parry-only (queries/collision, no dynamics) — rejected as the
  physics backend.** `parry3d 0.31.1` is Rapier's own collision layer;
  using it alone gives no rigid-body solver, islands, sleeping, or
  CCD substepping. It remains available under the facade if slice
  needs pure queries without bodies (not slice 1).
- **Box2D via bindings — rejected for now.** Census: `boxdd 0.6.0`
  (2026-08-09, MIT OR Apache-2.0, 2,341 downloads) is FFI bindings
  (`boxdd-sys`, submodule-built C++) for Box2D v3 and is 2D-only;
  spec §8 is 3D-first with vehicles/character controllers. Revisit
  only as a 2D-specific decision with its own probe.
- **Rapier's built-in `PhysicsWorld` convenience wrapper as the
  concrete type — deferred.** It exists in 0.36 and its upstream test
  passes, but wrapping distinct components keeps dt/config/query
  ownership in the facade (Decision 2) at zero measured cost. Revisit
  if upstream moves its own test harness to the wrapper.
- **`rapier3d-f64` — rejected for slice 1.** Same version exists, but
  `dabi_math` is f32 glam; f64 would force conversions everywhere and
  serves large-world coordinates, which spec §4 defers (origin
  rebasing). Revisit trigger below.

## Consequences and risks

- **0.Y.Z churn:** Rapier 0.36 already changed `step()` signature,
  broad-phase type, query ownership, and CCD semantics vs 0.23-era
  tutorials within living memory of the ecosystem. Exact pins +
  slice tests (a)–(c) are the tripwire; every bump is a re-probe
  (research reproduction steps), never a float.
- **Two glams in tree (0.34.3 workspace vs 0.33.12 via glamx):**
  compiles (probe proved the 0.33 side), but the facade must convert
  component-wise and the slice gate includes the tree audit. If a
  future glamx releases a glam-0.34 line, re-probe before aligning.
- **Apache-2.0-only dependency** in a MIT OR Apache-2.0 engine:
  notices required; no copyleft. If licensing policy ever tightens to
  dual-only components, this ADR must be revisited.
- **Determinism ceiling:** same-host bitwise replay is the slice-1
  claim; `enhanced-determinism` narrows but does not eliminate
  cross-platform risk (SIMD lanes, FMA contraction, compiler version).
  Lockstep netcode (spec §8 Networking) must not be sold on this ADR.
- **Scale/hierarchy gap is explicit:** `Transform3.scale` never enters
  Rapier in slice 1. Non-uniformly scaled physics bodies are
  unsupported until the Tier-4 scene/hierarchy slice defines the
  contract; the facade must error or document, not silently bake
  scale into shapes.

## Revisit triggers

- Upstream Rapier release (any 0.37+ or glamx alignment): re-run
  census + probe + tests (a)–(c) + replay-hash before bumping the
  exact pin; amend this ADR.
- Deterministic lockstep becomes a product requirement: multi-platform
  (OS/arch/compiler) hash-matrix probe first; only then may any
  cross-platform claim replace Decision 5's same-host limit.
- Need for parallel stepping, character controller, vehicles, or
  debug drawing: each is a new slice with its own measured probe
  (parallel needs parity vs single-thread results; debug-draw needs
  the `debug-render` compile+backend check).
- Large-world/f64 requirement (origin rebasing decision lands):
  evaluate `rapier3d-f64`/`parry3d-f64` 0.36.1 under this same facade
  shape; do not mix f32/f64 worlds in one `PhysicsWorld`.
