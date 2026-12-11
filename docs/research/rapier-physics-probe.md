# Research — Rapier physics feasibility probe (Phase 4, Agent G5)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: versions/licenses/MSRV/features below are only what the crates.io API
(UA `dabi-engine-rapier-probe/0.1`), `cargo search`, the registry
`Cargo.toml`/`Cargo.toml.orig` after `cargo fetch`, registry test sources,
and docs.rs actually returned on that date. Compile+runtime probe ran in
`/tmp/opencode/rapier-probe/` (sources + `Cargo.lock` + `logs/` retained;
`target/` deleted afterwards — /tmp is a 7.6 GiB tmpfs, probe tree was
689 MB). **No workspace code was changed by this probe.**

Scope anchors (read before probing):

- Spec §8 Physics (line 287): "Rapier abstraction for rigid bodies,
  colliders, collision filters, queries, sensors, joints, character
  controllers, continuous collision detection, ragdolls and vehicles.
  Fixed stepping, transform synchronization, debug drawing, deterministic
  configuration, replay hashes and explicit unsupported-platform behavior."
- Spec §5 Simulation (line 194): "fixed-step accumulator, render
  interpolation, frame delta clamps, maximum catch-up policy, pause/
  single-step, time scaling, seeded RNG, deterministic replay and explicit
  distinction between local determinism and cross-platform lockstep."
- `crates/dabi_ecs/src/lib.rs` + `world.rs` + `component.rs`: `World`
  exposes `spawn/insert/get/get_mut/is_alive/contains/was_added/
  was_changed/iter2/for_each2/for_each2_mut/tick/advance_tick`; `Component`
  is blanket-implemented for every `'static` type; `for_each2_mut` visits
  `(&mut A, &mut B)` pairs **without** the `Entity`. There is no Transform
  component type in the workspace yet (only the math type below).
- `crates/dabi_math/src/lib.rs`: `Transform3 { translation: Vec3,
  rotation: Quat, scale: Vec3 }` (glam re-export, RH Y-up `-Z` forward,
  meters, `T * R * S`). Rapier poses carry translation+rotation only —
  scale has no Rapier counterpart (see ADR-0009 sync contract).
- `ARCHITECTURE.md`: `dabi_physics` is a Tier-3 crate (may depend on
  Tier 0/1/2 only). Host re-checked: `rustc 1.100.1 (20ddd0171
  2026-11-25)`, `cargo 1.100.1`, Linux x86_64.

**Verdict: GO** — Rapier 0.36.1 (f32) builds clean on this host with
default features and with `enhanced-determinism`, the drop/settle/
determinism/query probe passes verbatim (§2), and the 0.36 API surface
covers every §8 noun at source level. Pin recommendation in §6.

## 1. Census (crates.io API + `cargo search`, 2026-12-11)

| Crate | Latest stable (date) | License | `rust_version` (API) | Downloads | Notes |
|---|---|---|---|---|---|
| `rapier3d` | 0.36.1 (2026-10-10) | Apache-2.0 | 1.86 | 2,438,236 | Pure Rust (no `build.rs` in registry source; deps: parry3d, nalgebra, glamx, simba, wide). `cargo search` first hit. |
| `rapier2d` | 0.36.1 (2026-10-10) | Apache-2.0 | 1.86 | 1,214,611 | Same-day paired release; 2D API shape skimmed in §3. |
| `rapier3d-f64` | 0.36.1 (2026-10-10) | Apache-2.0 | 1.86 | 4,584,253 | Exact name confirmed via `cargo search rapier3d` + API 200. f64-precision twin of `rapier3d`. |
| `rapier2d-f64` | 0.36.1 (2026-10-10) | Apache-2.0 | 1.86 | 76,422 | Exact name confirmed via API 200. |
| `parry3d` | 0.31.1 (2026-09-18) | Apache-2.0 | none reported (`rust-version.workspace = true` in `Cargo.toml.orig`) | 3,973,736 | Collision backend; pulled by rapier3d as `parry3d ^0.31.1` with `required-features`. |
| `parry2d` | 0.31.1 (2026-09-18) | Apache-2.0 | none reported | 2,118,513 | 2D collision backend. |
| `parry3d-f64` / `parry2d-f64` | 0.31.1 (2026-09-18) | Apache-2.0 | none reported | 7,899,982 / 995,976 | f64 twins; confirmed via `cargo search parry3d` + API. |
| `nalgebra` | 0.35.0 (2026-05-24) | Apache-2.0 | 1.89.0 | 110,237,250 | **Compatibility pin inside rapier 0.36.1 is `nalgebra ^0.35`** (crates.io dependencies API + registry `Cargo.toml`), not 0.32–0.34 as older tutorials show. |

Resolved in the probe `Cargo.lock` (default features): `rapier3d 0.36.1`,
`parry3d 0.31.1`, `nalgebra 0.35.0`, `glamx 0.3.1`, `simba 0.10.2`,
`wide 1.7.1`. **Flag:** `glamx 0.3.1` pulls `glam 0.33.12` into the tree —
the workspace pins `glam 0.34.3` (`dabi_math`). Two glam minor series will
coexist once `dabi_physics` lands; facade conversions must go component-wise
(`x/y/z/w` floats), never by re-exporting/transmuting glam types (ADR-0009
gate: `cargo tree -i glam` audit).

Licenses: every Rapier/parry/nalgebra crate above is **Apache-2.0 only**
(not MIT OR Apache-2.0). Compatible to ship inside the dual-licensed
engine, but `dabi_physics` third-party notices/NOTICE must record it —
same hygiene class as the MIT-only `egui_dock` note in ADR-0008, inverted.

### Feature flags that matter (registry `Cargo.toml.orig`, rapier3d 0.36.1)

```text
default = ["dim3", "f32", "std"]            # rapier2d: ["dim2","f32","std","block-solver"]
enhanced-determinism = ["simba/libm_force", "parry3d/enhanced-determinism"]
parallel = ["dep:rayon", "std", "parry3d/parallel"]
simd8 = ["parry3d/simd8"]                   # widens solver SIMD 4->8 lanes (f32)
debug-render = []                           # enables DebugRenderPipeline (pipeline/mod.rs cfg)
serde-serialize, bytemuck, profiler, fem, block-solver, unsync-callbacks, …
```

parry3d 0.31.1: `enhanced-determinism = ["simba/libm_force", "indexmap",
"glamx/libm", "glamx/scalar-math"]`; `simd8 = []`; `parallel = ["rayon"]`.

**Correction to older-version memory:** there is **no `simd-stable` or
`simd-nightly` feature in 0.36.1** (grep of registry `Cargo.toml.orig` +
`src/lib.rs` found none). The current knobs are `simd8` (default is the
4-lane path) and the hard compile error in both rapier and parry
`lib.rs:19-21/26-28`:

```text
"8-lanes SIMD cannot be enabled when the `enhanced-determinism` feature
 is also enabled because it breaks cross-platform determinism."
```

### docs.rs fetch (2026-12-11)

- `GET https://docs.rs/rapier3d/latest/rapier3d/` → **HTTP 200**, and
  `GET https://docs.rs/rapier3d/0.36.1/rapier3d/` → **HTTP 200**
  (24,099 bytes, `<title>rapier3d - Rust</title>`).
- `PhysicsPipeline` page
  (`/0.36.1/rapier3d/pipeline/struct.PhysicsPipeline.html`, fetched OK)
  shows the exact `step(...)` signature and doc example the probe uses
  (§2) — docs.rs and registry source agree.

## 2. Compile + runtime probe (`/tmp/opencode/rapier-probe/`)

API taken **from registry sources, not memory**: the harness shape in
`rapier3d-0.36.1/tests/ccd_default_vs_fixed.rs` and
`tests/additional_solver_iterations.rs` (`PhysicsPipeline::step` now takes
`ImpulseJointSet` + `MultibodyJointSet` + `SoftBodySet` too — empty sets
are valid), `DefaultBroadPhase = BroadPhaseBvh`
(`src/geometry/mod.rs:96`), and `src/pipeline/query_pipeline.rs`
(`BroadPhaseBvh::as_query_pipeline`). Deviations from pre-0.36 tutorials
that this probe proves concretely:

- `BroadPhase` old type is gone: use `DefaultBroadPhase`/`BroadPhaseBvh`.
- `QueryPipeline` in 0.36 is **not an owned, independently-updated
  pipeline**; it is a Copy view built per query:
  `broad_phase.as_query_pipeline(narrow_phase.query_dispatcher(),
  &bodies, &colliders, QueryFilter::default())`. (Upstream tests
  `issue_617_broad_phase_memory_growth.rs` /
  `issue_749_query_after_collider_removal.rs` document the old owned
  QueryPipeline's removal.) Rapier 0.36 also ships a convenience
  `PhysicsWorld` wrapper (`src/pipeline/physics_world.rs`, test
  `issue_836_physics_world.rs`); the probe deliberately uses the distinct
  components per task §2 so the facade owns dt/config/query construction
  itself (ADR-0009 revisits the wrapper).
- Distinct components constructed: `PhysicsPipeline`, `IslandManager`,
  `DefaultBroadPhase`, `NarrowPhase`, `RigidBodySet`, `ColliderSet`,
  `CCDSolver`, plus `ImpulseJointSet`/`MultibodyJointSet`/`SoftBodySet`
  (required by the 0.36 `step` signature), plus a `QueryPipeline` view
  for the raycast check.

Scene: fixed ground cuboid half-extents `(10,1,10)`; dynamic ball
`r=0.5` at `y=5`; gravity `(0,-9.81,0)`; `IntegrationParameters.dt =
1.0/60.0` (explicit `..default()`); 120 steps.
**Ground-height disambiguation:** the task's settle target `y≈-0.5`
implies the ground **top face** at `y=-1`. Primary run therefore centres
the cuboid at `y=-2` (top `-1`). A bonus run with centre `y=-1` (top `0`)
is included in the same binary and settles at `+0.499930`, confirming the
reading arithmetically and empirically — the two differ by exactly the
half-extent.

### Run 1 — default features (`rapier3d = "=0.36.1"`): PASS

Build: `Finished dev profile in 32.56s` (wall 32.69 s incl. run).
Verbatim output (`logs/run-default.log`):

```text
rapier3d VERSION=0.36.1
primary(top=-1) step   0: y=5.000000 z=0.000000 vy=0.000000
primary(top=-1) step  30: y=3.763531 z=0.000000 vy=-4.904996
primary(top=-1) step  60: y=0.074564 z=0.000000 vy=-9.810013
primary(top=-1) step 120: y=-0.500070 z=0.000000 vy=0.000000
primary(top=-1) sample step=0 y=5.000000 z=0.000000
primary(top=-1) sample step=30 y=3.763531 z=0.000000
primary(top=-1) sample step=60 y=0.074564 z=0.000000
primary(top=-1) sample step=120 y=-0.500070 z=0.000000
primary(top=-1) final pos=(0.000000,-0.500070,0.000000) bits=[0, 3204449429, 0, 0, 0, 0] vel=(0.000000,0.000000,0.000000)
primary(top=-1) raycast_down from y=5: hit toi=5.000070 collider=ColliderHandle(Index { index: 1, generation: 0 })
ASSERT settle y=-0.5+-0.15: PASS (y=-0.500070)
ASSERT |vy|<0.5: PASS (vy=0.000000)
determinism-run2(top=-1) sample step=0 y=5.000000 z=0.000000
determinism-run2(top=-1) sample step=30 y=3.763531 z=0.000000
determinism-run2(top=-1) sample step=60 y=0.074564 z=0.000000
determinism-run2(top=-1) sample step=120 y=-0.500070 z=0.000000
determinism-run2(top=-1) final pos=(0.000000,-0.500070,0.000000) bits=[0, 3204449429, 0, 0, 0, 0] vel=(0.000000,0.000000,0.000000)
ASSERT determinism bits eq (to_bits pos+vel): PASS bits=[0, 3204449429, 0, 0, 0, 0]
bonus(centre=-1,top=0) sample step=0 y=5.000000 z=0.000000
bonus(centre=-1,top=0) sample step=30 y=3.763531 z=0.000000
bonus(centre=-1,top=0) sample step=60 y=0.441903 z=0.000000
bonus(centre=-1,top=0) sample step=120 y=0.499930 z=0.000000
bonus(centre=-1,top=0) final pos=(0.000000,0.499930,0.000000) bits=[0, 1056962265, 0, 0, 0, 0] vel=(0.000000,0.000000,0.000000)
BONUS centre=-1 settle y=0.499930 (expected ~+0.5; confirms top-vs-centre reading)
PROBE PASS
```

Notes: `z` stays exactly `0.000000` (no lateral force — correct); the ball
sleeps by step 120 (`vy=0`, exactly `0.0` bits); the downward raycast's
first hit is the ball itself (collider index 1, `toi=5.000070` ≈ distance
to the ball top at `y=0`), which proves the `QueryPipeline` view returns
real hits but also that callers must filter self/expected bodies.

### Run 2 — `features = ["enhanced-determinism"]`: PASS

Feature flip on the same tree (incremental): `Finished dev profile in
27.28s` (wall 27.45 s; adds `indexmap`, recompiles simba/glamx/nalgebra/
parry3d/rapier3d). Output **bit-identical** to Run 1 for this scene
(samples and `bits=[0, 3204449429, 0, 0, 0, 0]` unchanged;
`logs/run-enhanced.log`). No minimum feature set beyond defaults was
needed to compile or run; `enhanced-determinism` is a determinism-strength
choice, not a build requirement (§4).

**Strength limit (honest):** this scene is a single sleeping ball —
determinism evidence is weak by construction (a sleeping body cannot
diverge). Upstream's own regression test
`tests/issue_868_same_machine_determinism.rs` uses an 8-ball restitution
scene and records that same-machine divergence **did occur without
`enhanced-determinism`** (issue #868). The slice-1 replay-hash test in
ADR-0009 therefore uses a multi-body, non-sleeping scene, not this probe
scene.

## 3. 2D note (`rapier2d` 0.36.1 source skim — runtime UNVERIFIED)

Fetched `rapier2d = "=0.36.1"` in a scratch project
(`/tmp/opencode/rapier-probe/fetch2d/`, fetch only) and read registry
source: `PhysicsPipeline::step` has the **identical signature shape**
(`physics_pipeline/mod.rs:207`, incl. Multibody/Soft sets),
`RigidBody::enable_ccd` (`rigid_body.rs:596`) and
`RigidBodyBuilder::ccd_enabled` (`:2076`) exist with the same names,
`enhanced-determinism`/`parallel`/`simd8` features mirror 3D, and
`lib.rs` carries the same determinism claim. One difference:
rapier2d default features are `["dim2","f32","std","block-solver"]`
(3D drops `block-solver` by default). **No 2D scene was compiled or run**
(per task: skim only) — 2D runtime behavior is UNVERIFIED; API-shape
parity is VERIFIED at source level.

## 4. Determinism / fixed-step analysis (source + docs fetched)

- **Upstream claim (registry `src/lib.rs:6-9`, rapier3d and rapier2d
  0.36.1):** "The ability to run a perfectly deterministic simulation on
  different machine, as long as they are compliant with the IEEE
  754-2008 floating point standard." This is an upstream claim, **not**
  proven by this single-host probe; spec §5 (line 194) requires the
  engine to distinguish local determinism from cross-platform lockstep,
  and ADR-0009 does not claim lockstep.
- **`enhanced-determinism` semantics (registry `Cargo.toml.orig`):**
  rapier: `["simba/libm_force", "parry3d/enhanced-determinism"]` —
  simba's `libm_force` (optional dep `libm 0.2.15`, i.e. pure-Rust libm
  instead of the platform C library's transcendental functions);
  parry adds `glamx/libm` + `glamx/scalar-math` + `indexmap` (stable
  iteration order). It also **conflicts by compile error with `simd8`**
  (quoted in §1). Upstream issue #868 (test file header) is the evidence
  that omitting it broke even same-machine determinism for multi-body
  restitution scenes in an earlier build.
- **Fixed dt requirement:** `IntegrationParameters.dt` defaults to
  `1.0/60.0` (`integration_parameters.rs:196,409`) with docs "Set this to
  `1.0 / your_target_fps`"; a zero `dt` step "only applies the user
  changes and updates the collision detection… no time passes" (:204-207).
  Rapier internally substeps (solver iterations, CCD substeps bounded by
  `max_ccd_substeps` default 1 and `min_ccd_dt = dt/100`), but the
  **outer dt must be held constant** for replay equivalence — the engine
  accumulator (spec §5) owns that, the facade must reject/step-pin dt
  (ADR-0009). `length_unit` (default 1.0 = meters) matches Dabi's meter
  convention.
- **CCD API (verified by source grep, rapier3d 0.36.1):**
  `RigidBody::enable_ccd(bool)` (`rigid_body.rs:597`, named
  `enable_ccd`, **not** `set_ccd_enabled`), `is_ccd_enabled()`,
  `RigidBodyBuilder::ccd_enabled(bool)` (`:2076`), plus
  `set_soft_ccd_prediction`. **0.36 behaviour change that affects test
  design:** fast dynamic bodies now sweep **fixed** colliders
  automatically (default CCD tier, unless `max_ccd_substeps == 0`);
  `ccd_enabled(true)` upgrades to sweeping kinematic/dynamic bodies too
  (bullet-vs-bullet still tunnels). Upstream test
  `tests/ccd_default_vs_fixed.rs` locks this in. Consequence: a slice-1
  "CCD on vs off vs fixed wall" test that only flips `ccd_enabled` will
  measure **no difference** in 0.36 defaults — the off-baseline must set
  `IntegrationParameters.max_ccd_substeps = 0` (ADR-0009 slice item c).
- **Parallel:** `parallel` feature (rayon) changes the step path
  (`pool.install` wrapper in `step`, `physics_pipeline/mod.rs:224`).
  Upstream ships `thread_count_determinism` / `parallel_path_parity`
  tests (names in registry `Cargo.toml` test list — contents not read in
  this probe). Slice 1 keeps `parallel` **off**; enabling it later needs
  a parity+determinism probe, not an assumption.

## 5. Spec §8 coverage map (presence vs proof)

| §8 item | Present in 0.36.1 source | Proven by this probe |
|---|---|---|
| Rigid bodies / colliders | Yes (`RigidBodyBuilder::{fixed,dynamic,…}`, `ColliderBuilder::{cuboid,ball,…}`) | **Yes** — drop/settle (§2) |
| Collision filters / sensors | `InteractionGroups`, `ColliderBuilder::sensor` (source) | No (API presence only) |
| Queries | `QueryPipeline` view, `cast_ray` etc. | **Yes** — raycast hit (§2) |
| Joints | `src/dynamics/joint/` (fixed, revolute, prismatic, spherical, spring, rope, generic, multibody) | No |
| Character controllers | `KinematicCharacterController` (`src/control/character_controller.rs:173`) | No |
| Vehicles | `DynamicRayCastVehicleController` (`src/control/ray_cast_vehicle_controller.rs:17`) | No |
| CCD | §4 (builder+body API, `CCDSolver`, default tier) | API verified; runtime deferred to slice-1 test |
| Ragdolls | Via joints on bodies (no dedicated type found in skim) | No — do not claim |
| Debug drawing | `debug-render` feature → `DebugRenderPipeline` (`pipeline/mod.rs:24-44`) | No (feature exists; not compiled in probe) |
| Fixed stepping | `IntegrationParameters.dt`, zero-dt semantics | **Yes** — 60 Hz × 120 steps |
| Deterministic config / replay hash | `enhanced-determinism`, upstream issue-868 test | Same-host only, weak scene (§2) |

Alternatives considered in one line each (full ADR-0009):
custom Verlet toy — rejected (CCD/joints/character/vehicle cost, and
§8 names Rapier); parry-only — insufficient (queries/collision only, no
dynamics solver); Box2D via bindings — census checked: `boxdd 0.6.0`
(2026-08-09, MIT OR Apache-2.0, MSRV 1.95, 2,341 downloads) is
"Safe, ergonomic Rust bindings for Box2D v3" over `boxdd-sys` FFI
(submodule-built C++) and is **2D-only** — rejected for a 3D-first
spec (kept as a documented 2D fallback candidate).

## 6. Pin recommendation (feeds ADR-0009)

```toml
# workspace.dependencies (exact pins; 0.Y.Z upstream may break per minor)
rapier3d = { version = "=0.36.1", features = ["enhanced-determinism"] }
rapier2d = { version = "=0.36.1", features = ["enhanced-determinism"] }  # when 2D slice lands
```

- f32 crates (not `-f64`): matches `dabi_math` (glam f32) and §8 meters;
  f64/large-world rebasing is a revisit trigger, not slice 1.
- Do **not** pin parry/nalgebra/glamx directly in slice 1 — they arrive
  transitively (`parry3d 0.31.1`, `nalgebra 0.35.0`, `glamx 0.3.1`);
  pinning them in the workspace without a direct consumer violates the
  consumer rule used for serde/bytemuck in Phase 1.
- Features slice 1: `enhanced-determinism` **on**, `parallel` **off**,
  `simd8` **off** (compile-errors against enhanced-determinism anyway),
  `debug-render` off (separate compile check when debug-draw lands).

## 7. Blocked / not verified

- **Cross-platform lockstep: NOT VERIFIED and NOT claimed.** One host
  (Linux x86_64, rustc 1.100.1), one trivial scene. Multi-OS/arch hash
  comparison is a future probe if lockstep netcode is ever required.
- **Workspace-tree proof: NOT VERIFIED.** The probe tree contains only
  glam 0.33.12 (via glamx); the real workspace adds glam 0.34.3. The
  slice must run the `cargo tree -i glam` audit and a full workspace
  build before any VERIFIED claim.
- 2D runtime, debug-render runtime, vehicles, character controller,
  joints, sensors/filters, thread-count/parallel determinism, wasm/
  mobile targets: **source presence only** (§5 table), each needs its
  own slice probe.
- Sleeping-ball determinism weakness (§2): slice 1 replay-hash must use
  a multi-body awake scene (upstream issue-868 shape).
- Probe `target/` directories were deleted (689 MB in /tmp); rerun is
  `cargo run --manifest-path /tmp/opencode/rapier-probe/Cargo.toml`
  (~33 s cold on this host). Default-features manifest is restored;
  the enhanced run used the same manifest with the feature added
  (log retained).

## 8. Decision input

See `docs/adr/0009-physics-rapier.md` (PROPOSED): adopt
`rapier3d`+`rapier2d` `=0.36.1` behind a Tier-3 `dabi_physics` facade
trait, ECS kept physics-agnostic, engine-owned fixed-step accumulator,
explicit deterministic config with a replay-hash test in slice 1.
