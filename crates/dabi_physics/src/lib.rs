//! Dabi Engine physics facade (Tier 3): Rapier 0.36.1 behind own types.
//!
//! First slice per ADR-0009 (`docs/adr/0009-physics-rapier.md`, ACCEPTED):
//! rigid bodies with one cuboid or ball collider each, fixed stepping at
//! [`FIXED_DT`], and one-way synchronization of dynamic poses into ECS
//! `Transform3` components. No `rapier3d`/`parry3d`/`nalgebra`/`glamx`
//! type appears in any public signature of this crate; the only public
//! math types are those of `dabi_math` (glam 0.34) inside
//! [`Transform3`](dabi_math::Transform3)-based ECS sync, and Rapier's internal glam 0.33 types
//! are converted component-wise (finite `f32` values copied through
//! arrays), never passed across the boundary.
//!
//! # Stepping
//!
//! [`PhysicsWorld::step_fixed`] takes no dt parameter: it always
//! advances exactly [`FIXED_DT`] (1/60 s) by construction, per
//! ADR-0009 Decision 4. The engine accumulator owns the choice of how
//! often to call it; variable-dt stepping through this facade is
//! impossible. Determinism is claimed same-host only (two fresh worlds
//! with identical inputs reproduce bit-identical poses/velocities);
//! cross-platform lockstep is explicitly NOT claimed.
//!
//! # CCD semantics in Rapier 0.36 (measured, load-bearing)
//!
//! Rapier 0.36 has a *default CCD tier*: every fast dynamic body sweeps
//! fixed colliders automatically, regardless of the per-body
//! `ccd_enabled` builder flag (that flag only upgrades a body to also
//! sweep kinematic/dynamic bodies). There is no per-body opt-out of
//! the default tier; the only switch that disables CCD entirely is the
//! world-global `IntegrationParameters::max_ccd_substeps == 0`
//! (verified in the `rapier3d-0.36.1` registry sources
//! `src/dynamics/ccd/ccd_solver.rs` /
//! `src/dynamics/rigid_body_components.rs` and its
//! `tests/ccd_default_vs_fixed.rs`).
//!
//! This facade therefore interprets [`BodyDesc::ccd`] as follows:
//! `ccd: true` sets Rapier's per-body `ccd_enabled` (bullet upgrade)
//! for that body *and* turns the world CCD gate on
//! (`max_ccd_substeps = 1`); when no live dynamic body requests CCD,
//! `step_fixed` sets `max_ccd_substeps = 0` so CCD is fully off and a
//! fast body can tunnel exactly as `ccd: false` promises. Known
//! limitation, inherent to Rapier 0.36's global gate: in a mixed world
//! one `ccd: true` body also enables the default-tier sweep for other
//! fast dynamic bodies against fixed colliders. Despawn of the last
//! CCD body turns the gate off again. This intentionally differs from
//! raw Rapier defaults (where the default tier is silently on).
//!
//! # ECS synchronization contract (slice 1, one-way)
//!
//! Bodies are spawned explicitly via [`PhysicsWorld::spawn_body`] from
//! a [`BodyDesc`] the caller builds (typically from an entity's
//! `Transform3` at spawn time). [`PhysicsWorld::sync_to_ecs`] then
//! writes each Rapier body's translation and rotation into the paired
//! entity's `Transform3` via `for_each2_mut::<Transform3, PhysicsBody>`
//! (the handle travels inside [`PhysicsBody`] because ECS paired
//! iteration yields no `Entity`); `Transform3.scale` is left untouched
//! (Rapier poses have no scale). The ECS `for_each2_mut` stamps the
//! changed tick of both components at the world's current tick, so
//! after a sync `was_changed::<Transform3>(entity, world.tick())` is
//! true for visited entities. Teleports go through
//! [`PhysicsWorld::set_body_position`]; there is no bidirectional
//! velocity/pose sync in slice 1 (documented limitation, not a silent
//! pass-through).
//!
//! # Character controller (kinematic slice)
//!
//! [`PhysicsWorld::spawn_character`] creates a capsule character on a
//! **position-based kinematic** body — the mechanism every upstream
//! Rapier 0.36.1 character-controller usage uses
//! (`RigidBodyBuilder::kinematic_position_based()` plus
//! `set_next_kinematic_translation(pose + movement)`; see the registry
//! `character_controller.rs` internal tests and
//! `tests/issue_485_kcc_depenetration.rs`). Velocity-based kinematics
//! (`set_linvel`, integrated over the pipeline dt) are *not* used: the
//! controller computes an exact collision-checked translation, and a
//! position target applies that translation exactly, independent of
//! any controller-dt vs fixed-dt mismatch. [`PhysicsWorld::move_character`]
//! runs Rapier's `KinematicCharacterController::move_shape` and then
//! applies the result immediately (`set_next_kinematic_translation`
//! plus `set_translation`, which also syncs Rapier's next position),
//! so `body_position`/`sync_to_ecs` reflect the move without waiting
//! for the next [`PhysicsWorld::step_fixed`]. Trade-off, documented
//! rather than hidden: dynamic bodies therefore meet the character at
//! its final pose on the next step instead of being swept/pushed
//! during this move — Rapier's impulse solver for character collisions
//! (`solve_character_collision_impulses`) is not wired up in this
//! slice, and auto-stepping (`autostep`) is deferred (no step-up).
//! Like upstream's own loops, call [`PhysicsWorld::step_fixed`] at
//! least once after spawning geometry before the first
//! [`PhysicsWorld::move_character`]: character queries run against
//! the broad/narrow-phase state built by stepping.
//!
//! Slope angles in [`CharacterDesc`] are in **degrees** (converted to
//! radians internally for Rapier). `grounded` in [`CharacterMove`] is
//! Rapier's own `EffectiveCharacterMovement::grounded`: a contact
//! manifold within the controller's ground prediction
//! (`skin_width + 0.05`) whose normal makes < 89.94° with up
//! (`normal · up >= 1e-3` in Rapier source) — note this test does
//! **not** use `max_slope_climb`, so a surface steeper than the climb
//! limit can still report grounded while blocking/climbing fails.
//!
//! # Joints (v1)
//!
//! [`PhysicsWorld::spawn_joint`] creates a Rapier impulse joint
//! between two existing bodies, either [`JointKind::Fixed`] (weld:
//! all six relative degrees of freedom locked — a spherical joint
//! plus an orientation lock) or [`JointKind::Spherical`]
//! (ball-and-socket: the two anchor points coincide, relative
//! rotation free). Anchors are in **body-local** space:
//! `anchor_a` is a point fixed in body A's local frame, `anchor_b`
//! in body B's; at spawn their world positions should coincide for
//! a slack-free joint (the solver pulls them together otherwise —
//! for [`JointKind::Fixed`] that means anchoring both centres of
//! two separated bodies welds their centres together, measured in
//! `tests/joints.rs`; the weld preserves the offset only when the
//! anchor points coincide at spawn).
//! V1 sets only the anchor translations of the Rapier local frames
//! (identity local-frame orientations; no relative-rotation offset
//! beyond the anchors), so a fixed joint preserves the bodies'
//! relative orientation as identity-relative — spawn the bodies
//! already in the relative pose you want welded.
//! [`JointDesc::collide_connected`] maps to Rapier's joint
//! `contacts_enabled`: `false` disables contact generation between
//! the two connected bodies (they can pass through each other),
//! `true` leaves their colliders interacting normally.
//! [`PhysicsWorld::despawn_body`] removes every joint touching the
//! body (cascade); the other endpoint survives, unconstrained by
//! that joint. No joint limits, motors, springs, ropes, enabled
//! toggles, rewiring, or joint-impulse queries in v1 — those arrive
//! as their own slices, not as placeholder API.
//!
//! # Heightfield terrain collider (static v1)
//!
//! [`PhysicsWorld::spawn_heightfield`] creates a **static** body
//! carrying one heightfield collider from a [`HeightfieldDesc`] raw
//! grid. It is a separate entry point rather than a
//! [`ColliderShape`] variant by design: a variant would put a heap
//! `Vec` of unbounded size inside `BodyDesc` (currently `Copy`, like
//! every other description in this facade), forcing every body
//! description to clone a terrain grid; a dedicated spawn keeps
//! `spawn_body` shapes small and makes the static-only scope
//! explicit in the API name. Rapier can attach a heightfield to a
//! dynamic body, but that is not exposed in v1 — no dynamic or
//! kinematic heightfield bodies, no heightfield queries
//! (raycasts/height samples against the field are a later slice).
//!
//! Orientation and scale semantics below are pinned to the Rapier
//! 0.36.1 / parry3d 0.31.1 registry sources (`ColliderBuilder::
//! heightfield(heights: Array2<Real>, scale: Vector)` in
//! `rapier3d-0.36.1/src/geometry/collider.rs`, `HeightField::new`
//! doc comment and `triangles_at`/`x_at`/`z_at` in
//! `parry3d-0.31.1/src/shape/heightfield3.rs`):
//!
//! | Facade input | Parry grid index | Body-local world axis |
//! |---|---|---|
//! | `row` (`0..rows`, index `row*cols+col`) | `i` | `z = (row/(rows-1) - 0.5) * scale[2]` |
//! | `col` (`0..cols`) | `j` | `x = (col/(cols-1) - 0.5) * scale[0]` |
//! | `heights[row*cols+col]` | `heights[(i, j)]` | `y = heights[...] * scale[1]` |
//!
//! So `rows` is the grid count along **Z** and `cols` along **X** —
//! the same convention as the `dabi_render` terrain mesh
//! (`crates/dabi_render/src/terrain.rs`: vertex `(col, row)` at
//! `x = (col/resolution - 0.5)*size`, `z = (row/resolution - 0.5)*size`,
//! `y = height_at(x, z)`), so a caller filling
//! `heights[row*cols+col] = height_at(x_col, z_row)` with
//! `cols = rows = resolution + 1`, `scale = [size, 1, size]`, and
//! identity pose gets a collider whose grid vertices coincide with
//! the mesh vertices (cell interiors are triangulated by each side
//! independently — Parry's default diagonal differs from the
//! terrain mesh diagonal, so the surfaces can differ *inside* a
//! cell for non-planar cells). `dabi_physics` deliberately does not
//! depend on `dabi_render` (both are Tier 3): this facade takes the
//! raw grid plus scale/pose parameters only. The full world point
//! is `position + rotation * local` (rotation normalized at spawn,
//! exactly like [`BodyDesc::rotation_xyzw`]). `scale[0]`/`scale[2]`
//! are the *total* local width/depth (`±0.5 * scale` extents; cell
//! size is `scale[0]/(cols-1)` by `scale[2]/(rows-1)`), while
//! `scale[1]` multiplies every height value (Parry scales the
//! assembled vertex `(x, y, z)` componentwise by `scale`). Triangle
//! count is `(rows-1)*(cols-1)*2`: resolution is a direct
//! triangle/contact cost knob, with no LOD or chunking in v1.
//! `tests/heightfield.rs` pins this mapping behaviourally with
//! asymmetric ramps along X and along Z separately.
//!
//! # Vehicles (raycast v1)
//!
//! [`PhysicsWorld::spawn_vehicle`] creates a **dynamic** chassis body
//! (one cuboid collider whose density yields the spec's mass) driven
//! by Rapier 0.36.1's `DynamicRayCastVehicleController` — a Bullet
//! `btRaycastVehicle` port shipped in the vendored crate
//! (`src/control/ray_cast_vehicle_controller.rs`, probe-verified
//! against the local registry sources; no hand-rolled raycasts).
//! Four wheels (FL/FR/RL/RR in [`VehicleSpec::wheel_offsets`] order)
//! cast rays along the chassis-local `-Y` suspension direction; the
//! controller applies suspension, tire friction, engine, brake, and
//! steering impulses to the chassis each step.
//!
//! Axis convention (engine-wide): local `-Z` is the vehicle's
//! forward, `+Y` up, `+X` to the right. Internally the axles are
//! chassis-local `+X`, so each wheel's rolling direction (surface
//! normal × axle) is `-Z` at identity rotation — matching engine
//! forward with a *positive* per-wheel `engine_force` (verified
//! against upstream `tests/issue_925_wheel_rotation.rs`). Rapier's
//! `index_forward_axis` cannot express `-Z`, so this facade computes
//! forward speed itself (`linvel · (rotation * (0, 0, -1))`) for the
//! max-speed engine-force cut and never exposes the controller's
//! signed speed field.
//!
//! Controls are held per vehicle (`set_vehicle_controls`): throttle
//! `-1..=1` drives the rear wheels (all four with
//! [`VehicleSpec::all_wheel_drive`]) with the engine force tapered
//! to zero as forward speed approaches
//! [`VehicleSpec::max_speed`]; steer `-1..=1` (±1 = full lock, `+1`
//! = left) sets both front wheels' steering angle to
//! `steer * max_steer_angle`; brake `0..=1` zeroes the engine force
//! and applies [`VehicleSpec::brake_force`] (per-wheel force,
//! converted to Rapier's per-step impulse cap internally) on all
//! wheels. Non-finite control values are rejected; out-of-range
//! finite values are clamped (analog-input friendly).
//!
//! Integration mirrors upstream's loop: inside
//! [`PhysicsWorld::step_fixed`], before the pipeline step, each live
//! vehicle's controller is updated with
//! `broad_phase.as_query_pipeline_mut(.., QueryFilter::exclude_rigid_body(chassis))`
//! (the chassis's own collider must not be raycast-hit by its own
//! wheels) at [`FIXED_DT`], applying its impulses to the chassis
//! body; the pipeline step then integrates contacts and motion.
//! Consequence, same as upstream's first-step behaviour: the query
//! broad-phase reflects the previous step, so a vehicle spawned this
//! frame does not suspension-respond until the next
//! `step_fixed` — spawn it slightly above its rest height and settle
//! for a few steps, exactly like the character controller's
//! documented "step once after spawning" caveat. Vehicles iterate
//! in spawn order (append-only id table), keeping fixed-step
//! determinism intact. Cost is four wheel raycasts per vehicle per
//! step inside Rapier's controller. The chassis is spawned with
//! `can_sleep(false)`: it receives impulses every step, and
//! Rapier's sleeping bodies retain their last `linvel` (measured
//! stale `vy ~= 0.91` on a settled, parked vehicle), which would
//! make the facade velocity readout lie.
//!
//! The chassis is an ordinary facade body: its [`BodyId`] (from
//! [`PhysicsWorld::vehicle_body`]) works with
//! `body_position`/`sync_to_ecs`/`set_body_position` and the
//! `vehicle_position`/`vehicle_linear_velocity` shortcuts are
//! exactly those getters on it. [`PhysicsWorld::remove_vehicle`]
//! despawns the chassis body and the vehicle; conversely
//! [`PhysicsWorld::despawn_body`] on a chassis id cascades the
//! vehicle record away (mirroring the joint cascade), after which
//! vehicle operations return [`PhysicsError::UnknownVehicle`].
//! V1 limits: exactly four wheels with a shared [`WheelTuning`]
//! mapping from the spec, `-Y` suspension direction and `+X` axles
//! fixed (no per-wheel tuning, no handbrake/reverse-gearbox logic —
//! negative throttle simply drives backwards), and no wheel visual
//! state exposed.
//!
//! # Ragdolls (physics-only v1)
//!
//! [`PhysicsWorld::spawn_ragdoll`] builds a tree of dynamic segment
//! bodies from a [`RagdollSpec`]: one cuboid-collider body per
//! [`RagdollBoneDesc`] (the facade [`ColliderShape`] has only
//! `Cuboid`/`Ball` variants in v1, so segments are cuboids), every
//! bone spawned with the root rotation and linked to its parent by
//! a [`JointKind::Spherical`] joint ([`PhysicsWorld::spawn_joint`]:
//! ball-and-socket, relative rotation free). Bone `0` is the single
//! root (`parent: None`, placed at [`RagdollSpec::root_position`]);
//! every other bone's `parent` index must be smaller than its own
//! index, which keeps the tree acyclic by construction. A bone's
//! `local_offset` is its centre relative to its parent bone's
//! centre, expressed in the ragdoll-local (root-rotated) frame, so
//! a grandchild accumulates offsets down the chain. Each joint's
//! anchors are the midpoint of the parent→child centre segment:
//! `local_offset / 2` in the parent body and `-local_offset / 2` in
//! the child body, entering the same body-local anchor semantics as
//! the Joints section — the two anchor world points coincide at
//! spawn for any offset direction, and sit exactly at the shared
//! face when neighbouring segment sizes sum to the offset length
//! along that direction. Bone mass comes from
//! [`RagdollBoneDesc::mass`] through the collider density
//! (`mass / (8 * hx * hy * hz)`, the vehicle pattern), bones are
//! spawned `can_sleep(false)` like vehicle chassis (truthful
//! velocity readouts and immediate impulses), and
//! [`RagdollSpec::collide_connected`] (default `false`) maps to the
//! joints' contact flag — touching segments at a joint usually
//! want it off. This is physics only: no skeleton/mesh binding,
//! no muscle actuation or joint motors, no joint limits (the
//! facade joint API exposes anchors only; upstream Rapier
//! `GenericJoint` limits/motors are not wired), and no fixed or
//! kinematic root option — follow-ups, not placeholder API.
//! Bone bodies are ordinary [`BodyId`]s
//! ([`PhysicsWorld::ragdoll_bodies`]):
//! [`PhysicsWorld::apply_ragdoll_impulse`] applies a centre impulse
//! to one bone through its Rapier body, and
//! [`PhysicsWorld::remove_ragdoll`] despawns every bone body.
//! Despawning any single bone body removes the ragdoll record
//! (surviving bones and their remaining joints keep simulating),
//! mirroring the vehicle chassis cascade; after either path,
//! ragdoll queries return [`PhysicsError::UnknownRagdoll`].
//!
//! # Limitations (slice 1 + character + joints + heightfield + vehicle + ragdoll slices)
//!
//! No sensors/events, shape/point queries (the single-ray
//! [`PhysicsWorld::raycast`] query is the one query in v1), 2D world,
//! debug rendering, or snapshot/serialization yet — each arrives as its own
//! slice with its own probe (ADR-0009). `spawn_body` still cannot
//! create kinematic bodies; kinematics exist only for characters.
//! Heightfields are static-only (see the heightfield section).
//! One collider per body; `BodyId`s are sequential and never reused
//! within a world. Third-party licenses (Apache-2.0 chain pulled by
//! Rapier) are recorded in `NOTICE.md` next to this crate's manifest.

#![forbid(unsafe_code)]

use rapier3d::control::{
    CharacterLength, DynamicRayCastVehicleController, KinematicCharacterController, WheelTuning,
};
use rapier3d::prelude::{
    Array2, CCDSolver, ColliderBuilder, ColliderSet, DefaultBroadPhase, FixedJointBuilder,
    ImpulseJointHandle, ImpulseJointSet, IntegrationParameters, IslandManager, MultibodyJointSet,
    NarrowPhase, PhysicsPipeline, Pose, QueryFilter, Ray, RigidBody, RigidBodyBuilder,
    RigidBodyHandle, RigidBodySet, Rotation, SoftBodySet, SphericalJointBuilder, Vector,
};
use std::collections::HashMap;
use std::fmt;

/// Fixed simulation step in seconds. [`PhysicsWorld::step_fixed`]
/// always advances exactly this much; there is no variable-dt entry
/// point by construction (ADR-0009 Decision 4).
pub const FIXED_DT: f32 = 1.0 / 60.0;

/// Default gravity along Y for [`PhysicsWorld::new`], in meters/second².
const DEFAULT_GRAVITY_Y: f32 = -9.81;

/// Sequential body identifier owned by this facade.
///
/// Ids are handed out `0, 1, 2, …` in spawn order and are never reused
/// within a [`PhysicsWorld`]: a despawned id stays invalid forever, so
/// stale ids fail loudly with [`PhysicsError::UnknownBody`] instead of
/// silently aliasing a newer body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BodyId(pub u32);

impl fmt::Display for BodyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BodyId({})", self.0)
    }
}

/// Whether a body is immovable (`Static`) or simulated (`Dynamic`).
/// Kinematic bodies are out of scope for slice 1 (ADR-0009).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BodyKind {
    /// Fixed in place; colliders attached to it never move unless the
    /// body is teleported with [`PhysicsWorld::set_body_position`].
    Static,
    /// Responds to gravity, contacts, and its configured velocity.
    Dynamic,
}

/// Collider shape owned by a body (exactly one per body in slice 1).
///
/// Heightfield terrain is deliberately *not* a variant here — see
/// the crate-level heightfield section and
/// [`PhysicsWorld::spawn_heightfield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColliderShape {
    /// Axis-aligned box described by positive half-extents along each
    /// local axis, in meters.
    Cuboid {
        /// Half size along local X, Y, and Z; every component must be
        /// finite and `> 0` (validated at spawn).
        half_extents: [f32; 3],
    },
    /// Sphere of the given radius in meters; must be finite and `> 0`
    /// (validated at spawn).
    Ball {
        /// Sphere radius; must be finite and `> 0`.
        radius: f32,
    },
}

/// Description of a body to spawn with [`PhysicsWorld::spawn_body`].
///
/// All fields are public and the type implements `Default` with a
/// valid, documented default (a dynamic ball of radius 0.5 at the
/// origin), so callers typically write
/// `BodyDesc { position: …, shape: …, ..Default::default() }`.
/// `spawn_body` validates every numeric field and rejects non-finite
/// values, non-positive shape sizes, and zero quaternions with
/// [`PhysicsError::InvalidDesc`] before touching the simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyDesc {
    /// World-space position (body origin) in meters.
    pub position: [f32; 3],
    /// Orientation as a quaternion in `x, y, z, w` order. It need not
    /// be unit length — `spawn_body` normalizes it — but it must be
    /// finite and non-zero.
    pub rotation_xyzw: [f32; 4],
    /// Static or dynamic.
    pub kind: BodyKind,
    /// The body's single collider shape.
    pub shape: ColliderShape,
    /// Request continuous collision detection for this body (bullet
    /// upgrade in Rapier terms). See the crate-level CCD section for
    /// the exact Rapier 0.36 semantics this flag maps to, including
    /// the mixed-world caveat. Default `false` (CCD off).
    pub ccd: bool,
    /// Multiplier on world gravity for this body (0 = weightless,
    /// 1 = normal). Must be finite; any finite value is accepted,
    /// mirroring the underlying builder. Meaningless for static
    /// bodies. Default `1.0`.
    pub gravity_scale: f32,
    /// Initial linear velocity in meters/second. Default zero.
    /// Meaningless for static bodies.
    pub linear_velocity: [f32; 3],
}

impl Default for BodyDesc {
    /// A dynamic ball of radius 0.5 at the origin, identity rotation,
    /// no initial velocity, normal gravity, CCD off. Valid by
    /// construction (passes `spawn_body` validation as-is).
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            kind: BodyKind::Dynamic,
            shape: ColliderShape::Ball { radius: 0.5 },
            ccd: false,
            gravity_scale: 1.0,
            linear_velocity: [0.0, 0.0, 0.0],
        }
    }
}

/// Description of a static heightfield terrain body to spawn with
/// [`PhysicsWorld::spawn_heightfield`] (crate-level heightfield
/// section gives the full orientation/scale table).
///
/// The grid arrives as raw values because `dabi_physics` must not
/// depend on `dabi_render` (both are Tier 3); a caller sampling the
/// terrain mesh heights fills `heights[row*cols+col]` exactly as
/// documented there.
#[derive(Debug, Clone, PartialEq)]
pub struct HeightfieldDesc {
    /// Grid heights in row-major order: `heights.len() == rows*cols`
    /// and element `(row, col)` lives at `heights[row*cols+col]`.
    /// Every value must be finite. Values are *pre-scale* Y
    /// coordinates: the collider surface height at a grid vertex is
    /// `heights[...] * scale[1]` in body-local space.
    pub heights: Vec<f32>,
    /// Grid points along **Z**: row `0` sits at local
    /// `z = -scale[2]/2`, the last row at `+scale[2]/2`. Must be
    /// `>= 2` (Parry asserts at least 2 rows/columns).
    pub rows: usize,
    /// Grid points along **X**: column `0` sits at local
    /// `x = -scale[0]/2`, the last column at `+scale[0]/2`. Must be
    /// `>= 2`.
    pub cols: usize,
    /// `[total width along X, height multiplier, total depth
    /// along Z]` in meters; every component must be finite and
    /// `> 0`. Total extents (not per-cell size): cell size along X
    /// is `scale[0] / (cols - 1)`, along Z `scale[2] / (rows - 1)`.
    pub scale: [f32; 3],
    /// World-space position (body origin, the grid centre) in meters.
    pub position: [f32; 3],
    /// Orientation as a quaternion in `x, y, z, w` order. It need not
    /// be unit length — `spawn_heightfield` normalizes it — but it must be
    /// finite and non-zero.
    pub rotation_xyzw: [f32; 4],
}

impl Default for HeightfieldDesc {
    /// A flat 2x2 grid at the origin: heights all `0`, `rows = cols = 2`,
    /// `scale = [1, 1, 1]`, identity rotation. Valid by construction
    /// (passes `spawn_heightfield` validation as-is).
    fn default() -> Self {
        Self {
            heights: vec![0.0, 0.0, 0.0, 0.0],
            rows: 2,
            cols: 2,
            scale: [1.0, 1.0, 1.0],
            position: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Description of a kinematic capsule character to spawn with
/// [`PhysicsWorld::spawn_character`].
///
/// Angle fields are in **degrees** (chosen for authoring in level
/// data; converted to radians internally for Rapier's
/// `KinematicCharacterController`, whose `max_slope_climb_angle` /
/// `min_slope_slide_angle` are radians in Rapier 0.36.1 source). The
/// capsule is aligned with +Y in body space: it spans
/// `±(half_height + radius)` along Y from `position`, so a character
/// resting on a floor with top at `floor_top` has centre
/// `y = floor_top + half_height + radius + skin_width` (the
/// controller preserves the `skin_width` gap).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterDesc {
    /// World-space position (capsule centre) in meters.
    pub position: [f32; 3],
    /// Orientation as a quaternion in `x, y, z, w` order; normalized
    /// at spawn, must be finite and non-zero.
    pub rotation_xyzw: [f32; 4],
    /// Half height of the capsule's cylindrical section in meters
    /// (excluding the hemispherical caps); must be finite and
    /// `>= 0` (`0` gives a sphere-like capsule).
    pub half_height: f32,
    /// Capsule radius in meters; must be finite and `> 0`.
    pub radius: f32,
    /// Gap preserved between the capsule and its surroundings,
    /// in meters (Rapier's controller `offset`). Must be finite and
    /// `>= 0`. Default `0.01`.
    pub skin_width: f32,
    /// Maximum slope angle, **in degrees**, between the up vector
    /// and a floor normal that the character can climb. Must be
    /// finite and in `0..=90`.
    pub max_slope_climb: f32,
    /// Minimum slope angle, **in degrees**, between the up vector
    /// and a floor normal before the character starts sliding down
    /// it. Must be finite and in `0..=90`.
    pub min_slope_slide: f32,
    /// Distance in meters within which the character snaps down to
    /// the ground while grounded; `None` disables snapping. When
    /// `Some`, the value must be finite and `>= 0`.
    pub snap_to_ground_distance: Option<f32>,
}

impl Default for CharacterDesc {
    /// Capsule `half_height 0.5`, `radius 0.3` at the origin, identity
    /// rotation, `skin_width 0.01`, slope limits `45`/`45` degrees,
    /// snap distance `Some(0.5)`. Valid by construction.
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            half_height: 0.5,
            radius: 0.3,
            skin_width: 0.01,
            max_slope_climb: 45.0,
            min_slope_slide: 45.0,
            snap_to_ground_distance: Some(0.5),
        }
    }
}

/// Result of one [`PhysicsWorld::move_character`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterMove {
    /// The desired translation passed to `move_character`, echoed
    /// back verbatim (meters).
    pub translation: [f32; 3],
    /// Whether the character is touching the ground after the move,
    /// per Rapier's `EffectiveCharacterMovement::grounded` (contact
    /// within `skin_width + 0.05` whose normal is < 89.94° from up;
    /// see the crate-level derivation note — this does not consult
    /// `max_slope_climb`).
    pub grounded: bool,
    /// Whether any collision during this move was classified as a
    /// wall: hit normal at angle `>= max_slope_climb` from up and
    /// not a ceiling (mirrors Rapier's private `compute_hit_info`).
    pub hit_wall: bool,
    /// Whether any collision during this move was a ceiling: hit
    /// normal pointing against up (`normal · up < 0`, same test as
    /// Rapier's `compute_hit_info`).
    pub hit_ceiling: bool,
    /// The collision-checked translation actually applied (meters):
    /// the controller's `EffectiveCharacterMovement::translation`.
    pub actual_translation: [f32; 3],
}

/// Result of one [`PhysicsWorld::raycast`] call: the closest hit
/// along the ray within the requested maximum distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastHit {
    /// World-space hit point in meters
    /// (`origin + normalized_dir * distance`).
    pub point: [f32; 3],
    /// Distance along the ray from the origin to `point`, in
    /// meters (the direction is normalized internally, so this is
    /// a true distance regardless of the input direction's length).
    pub distance: f32,
    /// Facade id of the body owning the hit collider.
    pub body: BodyId,
}

/// Per-character facade record: the validated description plus the
/// last move result (backing [`PhysicsWorld::character_grounded`]).
/// Stored in a `HashMap` keyed by id; lookups only (never iterated
/// for simulation order), so determinism is unaffected.
#[derive(Debug, Clone, Copy)]
struct CharacterState {
    desc: CharacterDesc,
    last_move: Option<CharacterMove>,
}

/// Sequential joint identifier owned by this facade.
///
/// Ids are handed out `0, 1, 2, …` in spawn order and are never reused
/// within a [`PhysicsWorld`]: a removed joint's id stays invalid
/// forever, so stale ids fail loudly with
/// [`PhysicsError::UnknownJoint`] instead of silently aliasing a
/// newer joint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JointId(pub u32);

impl fmt::Display for JointId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JointId({})", self.0)
    }
}

/// Which impulse-joint constraint [`PhysicsWorld::spawn_joint`]
/// installs between two bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JointKind {
    /// Weld: locks all relative translation *and* rotation (Rapier
    /// `FixedJoint`, all six axes locked).
    Fixed,
    /// Ball-and-socket: locks relative translation at the anchor
    /// point only; relative rotation is free (Rapier
    /// `SphericalJoint`, linear axes locked, angular axes free).
    Spherical,
}

/// Description of a joint to spawn with [`PhysicsWorld::spawn_joint`].
///
/// Anchors are body-local points (meters): `anchor_a` is fixed in
/// body A's local frame, `anchor_b` in body B's. This facade sets
/// no local-frame orientation (identity in both frames — see the
/// crate-level Joints section), so for [`JointKind::Fixed`] the
/// bodies' spawn relative orientation is the welded orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointDesc {
    /// First endpoint body.
    pub body_a: BodyId,
    /// Second endpoint body; must differ from `body_a`.
    pub body_b: BodyId,
    /// Constraint kind to install.
    pub kind: JointKind,
    /// Anchor point in body A's local space (meters); every
    /// component must be finite.
    pub anchor_a: [f32; 3],
    /// Anchor point in body B's local space (meters); every
    /// component must be finite.
    pub anchor_b: [f32; 3],
    /// Whether contacts between the two connected bodies are
    /// enabled (Rapier joint `contacts_enabled`). `false` lets the
    /// connected bodies pass through each other; `true` leaves
    /// their colliders interacting normally.
    pub collide_connected: bool,
}

/// Sequential vehicle identifier owned by this facade.
///
/// Ids are handed out `0, 1, 2, …` in spawn order and are never reused
/// within a [`PhysicsWorld`]: a removed vehicle's id stays invalid
/// forever, so stale ids fail loudly with
/// [`PhysicsError::UnknownVehicle`] instead of silently aliasing a
/// newer vehicle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VehicleId(pub u32);

impl fmt::Display for VehicleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VehicleId({})", self.0)
    }
}

/// Per-vehicle driver inputs, set with
/// [`PhysicsWorld::set_vehicle_controls`] and applied by
/// [`PhysicsWorld::step_fixed`] (see the crate-level Vehicles
/// section). All fields are clamped at set time: `throttle` and
/// `steer` to `-1..=1`, `brake` to `0..=1`; non-finite values are
/// rejected with [`PhysicsError::InvalidDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleControls {
    /// Engine input: `+1` full forward, `-1` full reverse.
    pub throttle: f32,
    /// Steering input: `+1` full lock left, `-1` full lock right.
    pub steer: f32,
    /// Brake input: `0` released, `1` full brake (engine force is
    /// zeroed while any brake is applied).
    pub brake: f32,
}

/// Description of a raycast vehicle to spawn with
/// [`PhysicsWorld::spawn_vehicle`] (see the crate-level Vehicles
/// section for the axis convention and control semantics).
///
/// All fields are public and the type implements `Default` with a
/// valid, documented default (an 800 kg car-sized vehicle that
/// settles on flat ground with the chassis centre about
/// `suspension_rest_length - g/(4 * suspension_stiffness) +
/// wheel_radius - wheel_offset_y` above the surface — ≈ 1.03 m for
/// the defaults), so callers typically write
/// `VehicleSpec { position: …, ..Default::default() }`.
/// `spawn_vehicle` validates every numeric field before touching the
/// simulation and rejects violations with
/// [`PhysicsError::InvalidDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleSpec {
    /// World-space position (chassis origin) in meters.
    pub position: [f32; 3],
    /// Orientation as a quaternion in `x, y, z, w` order; normalized
    /// at spawn, must be finite and non-zero. Local `-Z` is forward.
    pub rotation_xyzw: [f32; 4],
    /// Chassis cuboid half-extents in meters; every component must
    /// be finite and `> 0`.
    pub chassis_half_extents: [f32; 3],
    /// Total chassis mass in kilograms; must be finite and `> 0`.
    /// Applied through the chassis collider's density
    /// (`mass / (8 * hx * hy * hz)`).
    pub mass: f32,
    /// Wheel attachment points in chassis-local space (meters), in
    /// `[FL, FR, RL, RR]` order (front = `-Z`). Every component must
    /// be finite. The suspension ray starts at the attachment point
    /// and runs along local `-Y`.
    pub wheel_offsets: [[f32; 3]; 4],
    /// Wheel radius in meters; must be finite and `> 0`.
    pub wheel_radius: f32,
    /// Suspension spring rest length in meters (ray length at rest,
    /// excluding the wheel radius); must be finite and `> 0`.
    pub suspension_rest_length: f32,
    /// Suspension spring stiffness (Rapier `WheelTuning`
    /// `suspension_stiffness`; dimensionless in Rapier's formula —
    /// force per wheel is `stiffness * compression * mass`). Must
    /// be finite and `> 0`.
    pub suspension_stiffness: f32,
    /// Suspension damping while compressing (Rapier
    /// `suspension_compression`). Must be finite and `>= 0`.
    pub suspension_compression: f32,
    /// Suspension damping while extending (Rapier
    /// `suspension_damping`). Must be finite and `>= 0`.
    pub suspension_damping: f32,
    /// Maximum suspension travel in meters either side of the rest
    /// length (Rapier `max_suspension_travel`). Must be finite and
    /// `>= 0`.
    pub max_suspension_travel: f32,
    /// Per-wheel suspension force cap in newtons (Rapier
    /// `max_suspension_force`). Must be finite and `> 0`.
    pub max_suspension_force: f32,
    /// Tire traction parameter (Rapier `friction_slip`): scales the
    /// maximum longitudinal/lateral impulse a contacting wheel can
    /// apply relative to its suspension force. Must be finite and
    /// `> 0`.
    pub friction_slip: f32,
    /// Lateral tire grip multiplier (Rapier
    /// `side_friction_stiffness`). Must be finite and `>= 0`.
    pub side_friction_stiffness: f32,
    /// Engine force per driven wheel at full throttle, in newtons;
    /// must be finite and `>= 0`. Tapered to zero as forward speed
    /// approaches `max_speed` (see crate docs).
    pub engine_force: f32,
    /// Forward speed cap in meters/second; must be finite and
    /// `> 0`. Applies in both directions (reverse is capped by the
    /// same magnitude).
    pub max_speed: f32,
    /// Brake force per wheel in newtons at full brake input; must
    /// be finite and `>= 0`. (Rapier's per-wheel `brake` field is an
    /// impulse cap; the facade converts with [`FIXED_DT`].)
    pub brake_force: f32,
    /// Steering lock in **degrees** (the facade's angle convention,
    /// matching [`CharacterDesc`] slope angles); full steer input
    /// steers both front wheels by this angle. Must be finite and
    /// in `0..=90`.
    pub max_steer_angle: f32,
    /// `true`: all four wheels driven; `false` (default):
    /// rear-wheel drive (rear = `+Z` wheels, indices 2 and 3).
    pub all_wheel_drive: bool,
}

impl Default for VehicleSpec {
    /// An 800 kg vehicle: chassis half-extents `[0.9, 0.3, 1.8]`,
    /// wheels at `[±0.85, -0.3, ∓1.15]` (FL/FR/RL/RR), wheel radius
    /// `0.35`, suspension rest length `0.5` with stiffness `20`,
    /// compression `3.0`, relaxation damping `2.5`, travel `0.35`,
    /// force cap `6000` N, friction slip `10.5`, side friction
    /// `1.0`; engine force `3000` N per driven (rear) wheel, max
    /// speed `25` m/s, brake force `1500` N per wheel, steering
    /// lock `35` degrees, rear-wheel drive. Valid by construction
    /// (passes `spawn_vehicle` validation as-is).
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            chassis_half_extents: [0.9, 0.3, 1.8],
            mass: 800.0,
            wheel_offsets: [
                [-0.85, -0.3, -1.15],
                [0.85, -0.3, -1.15],
                [-0.85, -0.3, 1.15],
                [0.85, -0.3, 1.15],
            ],
            wheel_radius: 0.35,
            suspension_rest_length: 0.5,
            suspension_stiffness: 20.0,
            suspension_compression: 3.0,
            suspension_damping: 2.5,
            max_suspension_travel: 0.35,
            max_suspension_force: 6000.0,
            friction_slip: 10.5,
            side_friction_stiffness: 1.0,
            engine_force: 3000.0,
            max_speed: 25.0,
            // 1500 N/wheel ~= 0.75 g total decel for the default
            // 800 kg chassis. Measured: 5000 N/wheel (~2.5 g) pitches
            // the vehicle over its front axle under braking
            // (rear-axle load transfer exceeds the static rear load).
            brake_force: 1500.0,
            max_steer_angle: 35.0,
            all_wheel_drive: false,
        }
    }
}

/// Sequential ragdoll identifier owned by this facade.
///
/// Ids are handed out `0, 1, 2, …` in spawn order and are never reused
/// within a [`PhysicsWorld`]: a removed ragdoll's id stays invalid
/// forever, so stale ids fail loudly with
/// [`PhysicsError::UnknownRagdoll`] instead of silently aliasing a
/// newer ragdoll.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RagdollId(pub u32);

impl fmt::Display for RagdollId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RagdollId({})", self.0)
    }
}

/// Description of one rigid segment ("bone") of a ragdoll spawned
/// with [`PhysicsWorld::spawn_ragdoll`] (see the crate-level
/// Ragdolls section for the placement and anchor semantics).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RagdollBoneDesc {
    /// Index into [`RagdollSpec::bones`] of the bone this segment
    /// joints to, or `None` for the single root bone (bone `0`).
    /// A `Some(parent)` must satisfy `parent < own index` (acyclic
    /// by construction).
    pub parent: Option<usize>,
    /// Centre of this bone relative to its parent bone's centre, in
    /// the ragdoll-local frame (rotated by
    /// [`RagdollSpec::root_rotation_xyzw`] at spawn); every
    /// component must be finite. Ignored for placement on the root
    /// bone (the root sits at [`RagdollSpec::root_position`]) but
    /// must still be finite there.
    pub local_offset: [f32; 3],
    /// Cuboid collider half-extents in meters (bone-local axes;
    /// every bone spawns with the root rotation); every component
    /// must be finite and `> 0`.
    pub half_extents: [f32; 3],
    /// Segment mass in kilograms; must be finite and `> 0`.
    /// Applied through the collider density
    /// (`mass / (8 * hx * hy * hz)`, validated finite and `> 0`).
    pub mass: f32,
}

impl Default for RagdollBoneDesc {
    /// A root bone: no parent, zero offset, half-extents
    /// `[0.15, 0.25, 0.15]`, mass `5` kg. Passes bone-level
    /// validation as-is (a spec still needs exactly one root).
    fn default() -> Self {
        Self {
            parent: None,
            local_offset: [0.0, 0.0, 0.0],
            half_extents: [0.15, 0.25, 0.15],
            mass: 5.0,
        }
    }
}

/// Description of a physics-only ragdoll to spawn with
/// [`PhysicsWorld::spawn_ragdoll`] (see the crate-level Ragdolls
/// section for the tree/placement semantics and the v1 limits).
///
/// All fields are public and the type implements `Default` with a
/// valid, documented default (a three-bone vertical chain at the
/// origin: pelvis, thigh, shin, segments touching end to end), so
/// callers typically write
/// `RagdollSpec { root_position: …, bones: …, ..Default::default() }`.
/// `spawn_ragdoll` validates the whole spec before touching the
/// simulation and rejects violations with
/// [`PhysicsError::InvalidDesc`]; nothing spawns on error.
#[derive(Debug, Clone, PartialEq)]
pub struct RagdollSpec {
    /// World-space position (root bone centre) in meters.
    pub root_position: [f32; 3],
    /// Orientation as a quaternion in `x, y, z, w` order; normalized
    /// at spawn, must be finite and non-zero. Every bone spawns
    /// with this rotation; `local_offset`s are expressed in this
    /// rotated frame.
    pub root_rotation_xyzw: [f32; 4],
    /// Bone list in parent-before-child order: bone `0` is the
    /// single root (`parent: None`), every other bone's `parent`
    /// index is smaller than its own index. Must be non-empty.
    pub bones: Vec<RagdollBoneDesc>,
    /// Whether the joint-connected segment pairs collide with each
    /// other (Rapier joint `contacts_enabled`, see
    /// [`JointDesc::collide_connected`]). Default `false`:
    /// neighbouring segments touch at their joint midpoint.
    pub collide_connected: bool,
}

impl Default for RagdollSpec {
    /// A three-bone vertical chain at the origin, identity
    /// rotation: pelvis (half-extents `[0.16, 0.14, 0.11]`, mass
    /// `12` kg), a thigh `0.35` m below it (half-extents
    /// `[0.09, 0.21, 0.09]`, mass `6` kg), and a shin `0.42` m
    /// below the thigh (half-extents `[0.08, 0.21, 0.08]`, mass
    /// `4` kg) — segment sizes sum to the offsets, so the segments
    /// touch end to end. `collide_connected` is `false`. Valid by
    /// construction (passes `spawn_ragdoll` validation as-is).
    fn default() -> Self {
        Self {
            root_position: [0.0, 0.0, 0.0],
            root_rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            bones: vec![
                RagdollBoneDesc {
                    parent: None,
                    local_offset: [0.0, 0.0, 0.0],
                    half_extents: [0.16, 0.14, 0.11],
                    mass: 12.0,
                },
                RagdollBoneDesc {
                    parent: Some(0),
                    local_offset: [0.0, -0.35, 0.0],
                    half_extents: [0.09, 0.21, 0.09],
                    mass: 6.0,
                },
                RagdollBoneDesc {
                    parent: Some(1),
                    local_offset: [0.0, -0.42, 0.0],
                    half_extents: [0.08, 0.21, 0.08],
                    mass: 4.0,
                },
            ],
            collide_connected: false,
        }
    }
}

/// Errors returned by [`PhysicsWorld`] operations.
#[derive(Debug, thiserror::Error)]
pub enum PhysicsError {
    /// The [`BodyId`] does not refer to a live body in this world
    /// (never spawned, or already despawned; ids are never reused).
    #[error("unknown body {0}")]
    UnknownBody(BodyId),
    /// A body description or setter argument failed validation
    /// (non-finite component, non-positive shape size, zero
    /// quaternion). The payload names the offending field group.
    #[error("invalid body description: {0}")]
    InvalidDesc(&'static str),
    /// The [`BodyId`] refers to a live body that is not a character
    /// spawned with [`PhysicsWorld::spawn_character`] (e.g. a dynamic
    /// or static `spawn_body` body) — character operations reject it
    /// instead of silently treating it as a character.
    #[error("body {0} is not a character")]
    NotCharacter(BodyId),
    /// The [`JointId`] does not refer to a live joint in this world
    /// (never spawned, already removed, or removed by a
    /// [`PhysicsWorld::despawn_body`] cascade; ids are never reused).
    #[error("unknown joint {0}")]
    UnknownJoint(JointId),
    /// A joint description failed validation (non-finite anchor
    /// component, or a body jointed to itself). The payload names
    /// the specific problem.
    #[error("invalid joint: {0}")]
    InvalidJoint(&'static str),
    /// The [`VehicleId`] does not refer to a live vehicle in this
    /// world (never spawned, already removed, or removed by a
    /// [`PhysicsWorld::despawn_body`] cascade on its chassis; ids
    /// are never reused).
    #[error("unknown vehicle {0}")]
    UnknownVehicle(VehicleId),
    /// The [`RagdollId`] does not refer to a live ragdoll in this
    /// world (never spawned, already removed via
    /// [`PhysicsWorld::remove_ragdoll`], or removed by a
    /// [`PhysicsWorld::despawn_body`] cascade on one of its bone
    /// bodies; ids are never reused).
    #[error("unknown ragdoll {0}")]
    UnknownRagdoll(RagdollId),
}

/// ECS component pairing an entity with its facade body.
///
/// Stored as an ordinary ECS component (the blanket `Component` impl
/// applies); the body handle must live inside the component because
/// `World::for_each2_mut` yields `(&mut A, &mut B)` without the
/// `Entity` (ADR-0009 Decision 2/3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicsBody {
    /// Facade id of the body kept in sync with this entity's
    /// `dabi_math::Transform3` by [`PhysicsWorld::sync_to_ecs`].
    pub id: BodyId,
}

/// One live-body record in the facade's id table. The Rapier handle
/// stays private; only the sequential [`BodyId`] is public.
#[derive(Debug, Clone, Copy)]
struct BodyEntry {
    handle: RigidBodyHandle,
    /// Effective CCD request (dynamic bodies only).
    ccd: bool,
}

/// One live-joint record in the facade's id table. The Rapier
/// handle stays private; only the sequential [`JointId`] is public.
#[derive(Debug, Clone, Copy)]
struct JointEntry {
    handle: ImpulseJointHandle,
    body_a: BodyId,
    body_b: BodyId,
}

/// One live-vehicle record: the validated spec, the current driver
/// inputs, the Rapier vehicle controller (which owns the chassis
/// handle), and the chassis [`BodyId`] for facade-body access and
/// the `despawn_body` cascade. Stored in an append-only id table
/// (mirroring `entries`/`joint_entries`) so `step_fixed` iterates
/// vehicles in spawn order — deterministic.
struct VehicleEntry {
    body: BodyId,
    spec: VehicleSpec,
    controls: VehicleControls,
    controller: DynamicRayCastVehicleController,
}

/// One live-ragdoll record: the bone [`BodyId`]s in
/// [`RagdollSpec::bones`] order (bone `0` first). The spherical
/// joints linking them are ordinary facade joints (spawned through
/// `spawn_joint`, removed by the `despawn_body`/remove cascades),
/// so the record only needs the bodies. Stored in an append-only
/// id table mirroring `entries`/`vehicle_entries`.
#[derive(Debug, Clone)]
struct RagdollEntry {
    bodies: Vec<BodyId>,
}

/// A physics world: Rapier's distinct components (pipeline, islands,
/// broad/narrow phase, body+collider sets, joint sets, CCD solver)
/// held private behind the owned-type facade API. Construct with
/// [`PhysicsWorld::new`] or [`PhysicsWorld::with_gravity`].
pub struct PhysicsWorld {
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    params: IntegrationParameters,
    /// Own-type gravity storage `[0, gravity_y, 0]`, converted to a
    /// Rapier vector component-wise at each step.
    gravity: [f32; 3],
    /// Id table: index is `BodyId.0`; `None` after despawn. Append
    /// only — ids are never reused.
    entries: Vec<Option<BodyEntry>>,
    live_count: usize,
    /// Number of live dynamic bodies spawned with `ccd: true`.
    /// Drives the world-global `max_ccd_substeps` CCD gate in
    /// `step_fixed` (see crate docs).
    ccd_body_count: usize,
    /// Character records by id (validated desc + last move). Entries
    /// are removed on despawn; presence in this map is what makes a
    /// body a character for `move_character`/`character_grounded`.
    characters: HashMap<BodyId, CharacterState>,
    /// Joint id table: index is `JointId.0`; `None` after removal
    /// (including despawn cascades). Append only — ids are never
    /// reused, mirroring `entries`.
    joint_entries: Vec<Option<JointEntry>>,
    live_joint_count: usize,
    /// Vehicle id table: index is `VehicleId.0`; `None` after
    /// removal (including chassis-despawn cascades). Append only —
    /// ids are never reused, mirroring `entries`.
    vehicle_entries: Vec<Option<VehicleEntry>>,
    live_vehicle_count: usize,
    /// Ragdoll id table: index is `RagdollId.0`; `None` after
    /// removal (including bone-despawn cascades). Append only —
    /// ids are never reused, mirroring `entries`.
    ragdoll_entries: Vec<Option<RagdollEntry>>,
    live_ragdoll_count: usize,
}

impl Default for PhysicsWorld {
    /// Equivalent to [`PhysicsWorld::new`] (gravity `-9.81` along Y).
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// Create an empty world with Earth-like gravity `-9.81` along Y
    /// (meters/second²), no bodies.
    #[must_use]
    pub fn new() -> Self {
        Self::with_gravity(DEFAULT_GRAVITY_Y)
    }

    /// Create an empty world whose gravity vector is
    /// `[0, gravity_y, 0]` in meters/second² (use `0.0` for a
    /// gravity-free world, as in the CCD tunnel tests).
    ///
    /// # Panics
    ///
    /// Panics if `gravity_y` is not finite. Gravity is engine
    /// configuration (trusted), and silently simulating with a
    /// substituted vector would hide a caller bug; fail loud instead.
    #[must_use]
    pub fn with_gravity(gravity_y: f32) -> Self {
        assert!(
            gravity_y.is_finite(),
            "dabi_physics: with_gravity gravity_y must be finite, got {gravity_y}"
        );
        Self {
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            params: IntegrationParameters {
                dt: FIXED_DT,
                ..IntegrationParameters::default()
            },
            gravity: [0.0, gravity_y, 0.0],
            entries: Vec::new(),
            live_count: 0,
            ccd_body_count: 0,
            characters: HashMap::new(),
            joint_entries: Vec::new(),
            live_joint_count: 0,
            vehicle_entries: Vec::new(),
            live_vehicle_count: 0,
            ragdoll_entries: Vec::new(),
            live_ragdoll_count: 0,
        }
    }

    /// Spawn a body (plus its single collider) from `desc`.
    ///
    /// Validates the whole description first; on
    /// [`PhysicsError::InvalidDesc`] nothing is spawned. On success
    /// returns the body's sequential [`BodyId`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if any position/velocity
    /// component, `gravity_scale`, or quaternion component is
    /// non-finite, if the quaternion is zero, or if a cuboid
    /// half-extent / ball radius is non-finite or `<= 0`.
    pub fn spawn_body(&mut self, desc: &BodyDesc) -> Result<BodyId, PhysicsError> {
        let quat = validate_desc(desc)?;
        // Reserve the id before mutating Rapier state so the
        // (practically unreachable) id-space overflow cannot leak a
        // half-spawned body.
        let raw_id = u32::try_from(self.entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("body id space exhausted"))?;
        let id = BodyId(raw_id);

        let builder = match desc.kind {
            BodyKind::Static => RigidBodyBuilder::fixed(),
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
        }
        .pose(Pose::from_parts(
            Vector::new(desc.position[0], desc.position[1], desc.position[2]),
            Rotation::from_xyzw(quat[0], quat[1], quat[2], quat[3]),
        ))
        .linvel(Vector::new(
            desc.linear_velocity[0],
            desc.linear_velocity[1],
            desc.linear_velocity[2],
        ))
        .gravity_scale(desc.gravity_scale)
        .ccd_enabled(desc.ccd);
        let handle = self.bodies.insert(builder.build());
        let collider = match desc.shape {
            ColliderShape::Cuboid { half_extents } => {
                ColliderBuilder::cuboid(half_extents[0], half_extents[1], half_extents[2])
            }
            ColliderShape::Ball { radius } => ColliderBuilder::ball(radius),
        };
        self.colliders
            .insert_with_parent(collider, handle, &mut self.bodies);

        let effective_ccd = desc.ccd && desc.kind == BodyKind::Dynamic;
        if effective_ccd {
            self.ccd_body_count = self.ccd_body_count.saturating_add(1);
        }
        self.live_count = self.live_count.saturating_add(1);
        self.entries.push(Some(BodyEntry {
            handle,
            ccd: effective_ccd,
        }));
        Ok(id)
    }

    /// Spawn a static heightfield terrain body (plus its single
    /// heightfield collider) from `desc` — see the crate-level
    /// heightfield section for the orientation/scale table, the
    /// static-only v1 scope, and why this is not a [`ColliderShape`]
    /// variant. The returned [`BodyId`] is an ordinary body id:
    /// [`PhysicsWorld::body_position`],
    /// [`PhysicsWorld::set_body_position`], despawn, and
    /// [`PhysicsWorld::sync_to_ecs`] (as a [`PhysicsBody`]
    /// component) all work for it unchanged.
    ///
    /// The grid is converted internally to Parry's `Array2` with
    /// `Array2::from_fn(rows, cols, |row, col| heights[row*cols+col])`
    /// (row advances along Z, column along X — verified against the
    /// parry3d 0.31.1 sources cited in the crate docs), so no
    /// transpose is applied: the facade mapping *is* Parry's native
    /// `(i, j) = (z, x)` indexing.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if `rows` or `cols` is `< 2`,
    /// if `rows * cols` overflows `usize` or differs from
    /// `heights.len()`, if any height is non-finite, if any `scale`
    /// component is non-finite or `<= 0`, or if any position /
    /// quaternion component is non-finite or the quaternion is zero.
    /// Nothing is spawned on error.
    pub fn spawn_heightfield(&mut self, desc: &HeightfieldDesc) -> Result<BodyId, PhysicsError> {
        let quat = validate_heightfield_desc(desc)?;
        // Reserve the id before mutating Rapier state so the
        // (practically unreachable) id-space overflow cannot leak a
        // half-spawned body (mirrors `spawn_body`).
        let raw_id = u32::try_from(self.entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("body id space exhausted"))?;
        let id = BodyId(raw_id);

        let builder = RigidBodyBuilder::fixed().pose(Pose::from_parts(
            Vector::new(desc.position[0], desc.position[1], desc.position[2]),
            Rotation::from_xyzw(quat[0], quat[1], quat[2], quat[3]),
        ));
        let handle = self.bodies.insert(builder.build());
        // Parry's native indexing is (row i -> z, col j -> x); the
        // row-major facade grid maps onto it directly (see docs).
        // `validate_heightfield_desc` has already checked
        // `rows * cols == heights.len()` with checked arithmetic.
        let heights = Array2::from_fn(desc.rows, desc.cols, |row, col| {
            desc.heights[row * desc.cols + col]
        });
        let collider = ColliderBuilder::heightfield(
            heights,
            Vector::new(desc.scale[0], desc.scale[1], desc.scale[2]),
        );
        self.colliders
            .insert_with_parent(collider, handle, &mut self.bodies);

        self.live_count = self.live_count.saturating_add(1);
        self.entries.push(Some(BodyEntry { handle, ccd: false }));
        Ok(id)
    }

    /// Spawn a kinematic capsule character from `desc`.
    ///
    /// The body is position-based kinematic (see the crate-level
    /// character section for why, with upstream source citations) and
    /// is moved exclusively through [`PhysicsWorld::move_character`]
    /// (plus teleports via [`PhysicsWorld::set_body_position`]); it
    /// belongs to the same body set as `spawn_body` bodies, so
    /// [`PhysicsWorld::sync_to_ecs`] works for it unchanged. The
    /// validated description is stored and re-applied (as a fresh
    /// Rapier controller, plus a fresh capsule shape) on every move —
    /// Rapier's controller is a stateless config struct, so per-move
    /// construction is exact at a small per-call cost (documented
    /// v1 performance limitation, not optimized yet).
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if any position/quaternion
    /// component is non-finite, the quaternion is zero,
    /// `half_height` is non-finite or `< 0`, `radius` is non-finite
    /// or `<= 0`, `skin_width` is non-finite or `< 0`, either slope
    /// angle (degrees) is non-finite or outside `0..=90`, or
    /// `snap_to_ground_distance` is `Some` with a non-finite or
    /// negative value. Nothing is spawned on error.
    pub fn spawn_character(&mut self, desc: &CharacterDesc) -> Result<BodyId, PhysicsError> {
        let quat = validate_character_desc(desc)?;
        let raw_id = u32::try_from(self.entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("body id space exhausted"))?;
        let id = BodyId(raw_id);

        let builder = RigidBodyBuilder::kinematic_position_based().pose(Pose::from_parts(
            Vector::new(desc.position[0], desc.position[1], desc.position[2]),
            Rotation::from_xyzw(quat[0], quat[1], quat[2], quat[3]),
        ));
        let handle = self.bodies.insert(builder.build());
        let collider = ColliderBuilder::capsule_y(desc.half_height, desc.radius);
        self.colliders
            .insert_with_parent(collider, handle, &mut self.bodies);

        self.live_count = self.live_count.saturating_add(1);
        self.entries.push(Some(BodyEntry { handle, ccd: false }));
        self.characters.insert(
            id,
            CharacterState {
                desc: *desc,
                last_move: None,
            },
        );
        Ok(id)
    }

    /// Move a character by `desired` translation (meters) for a
    /// controller step of `controller_dt` seconds, collision-checked
    /// by Rapier's `KinematicCharacterController::move_shape`
    /// (sliding along floors/walls enabled, auto-stepping disabled —
    /// see limitations). The caller owns velocity/gravity
    /// integration: fold gravity into `desired` each call (the
    /// character body itself ignores gravity).
    ///
    /// `controller_dt` is passed to Rapier's controller (it scales
    /// ground-friction/platform-velocity terms inside `move_shape`);
    /// it does not need to equal [`FIXED_DT`] because the applied
    /// translation is position-based, not velocity-integrated. The
    /// result is applied immediately (see crate docs) and cached for
    /// [`PhysicsWorld::character_grounded`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body;
    /// [`PhysicsError::NotCharacter`] if `id` is a live non-character
    /// body; [`PhysicsError::InvalidDesc`] if any `desired`
    /// component is non-finite or `controller_dt` is non-finite or
    /// `<= 0`.
    pub fn move_character(
        &mut self,
        id: BodyId,
        desired: [f32; 3],
        controller_dt: f32,
    ) -> Result<CharacterMove, PhysicsError> {
        if !desired.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "desired translation components must be finite",
            ));
        }
        if !controller_dt.is_finite() || controller_dt <= 0.0 {
            return Err(PhysicsError::InvalidDesc(
                "controller_dt must be finite and > 0",
            ));
        }
        let entry = *self.entry(id)?;
        let state = self
            .characters
            .get(&id)
            .copied()
            .ok_or(PhysicsError::NotCharacter(id))?;
        let desc = state.desc;

        let controller = KinematicCharacterController {
            up: Vector::Y,
            offset: CharacterLength::Absolute(desc.skin_width),
            slide: true,
            autostep: None,
            max_slope_climb_angle: desc.max_slope_climb.to_radians(),
            min_slope_slide_angle: desc.min_slope_slide.to_radians(),
            snap_to_ground: desc.snap_to_ground_distance.map(CharacterLength::Absolute),
            normal_nudge_factor: 1.0e-4,
        };
        let shape_collider = ColliderBuilder::capsule_y(desc.half_height, desc.radius).build();
        let max_slope_rad = controller.max_slope_climb_angle;

        // Query + solve under immutable borrows; apply afterwards.
        let (actual, grounded, hit_wall, hit_ceiling) = {
            let pose = {
                let body = self
                    .bodies
                    .get(entry.handle)
                    .ok_or(PhysicsError::UnknownBody(id))?;
                *body.position()
            };
            let filter = QueryFilter::new().exclude_rigid_body(entry.handle);
            let queries = self.broad_phase.as_query_pipeline(
                self.narrow_phase.query_dispatcher(),
                &self.bodies,
                &self.colliders,
                filter,
            );
            let mut wall = false;
            let mut ceiling = false;
            let movement = controller.move_shape(
                controller_dt,
                &queries,
                shape_collider.shape(),
                &pose,
                Vector::new(desired[0], desired[1], desired[2]),
                |collision: rapier3d::control::CharacterCollision| {
                    // `hit.normal1` is the hit collider's outward
                    // normal in world space (QueryPipeline cast
                    // convention; Rapier's own `compute_hit_info`
                    // compares it directly against `up`): floor ≈
                    // +up, ceiling ≈ -up, wall ≈ horizontal.
                    let normal = collision.hit.normal1.to_array();
                    if normal[1] < 0.0 {
                        ceiling = true;
                    } else if normal[1].clamp(-1.0, 1.0).acos() >= max_slope_rad {
                        wall = true;
                    }
                },
            );
            (
                movement.translation.to_array(),
                movement.grounded,
                wall,
                ceiling,
            )
        };

        let result = CharacterMove {
            translation: desired,
            grounded,
            hit_wall,
            hit_ceiling,
            actual_translation: actual,
        };
        let body = self
            .bodies
            .get_mut(entry.handle)
            .ok_or(PhysicsError::UnknownBody(id))?;
        let current = body.translation().to_array();
        let target = Vector::new(
            current[0] + actual[0],
            current[1] + actual[1],
            current[2] + actual[2],
        );
        // Upstream mechanism (position-based kinematic target) plus
        // an immediate pose sync: `set_translation` sets both the
        // current and next positions in Rapier, so this call makes
        // `body_position` reflect the move now and leaves the next
        // `step_fixed` a no-op for this body.
        body.set_next_kinematic_translation(target);
        body.set_translation(target, true);
        if let Some(record) = self.characters.get_mut(&id) {
            record.last_move = Some(result);
        }
        Ok(result)
    }

    /// Whether the character was grounded after its last
    /// [`PhysicsWorld::move_character`] call (cached
    /// [`CharacterMove::grounded`]). A character that has never moved
    /// reports `false`.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body;
    /// [`PhysicsError::NotCharacter`] if `id` is a live non-character
    /// body.
    pub fn character_grounded(&self, id: BodyId) -> Result<bool, PhysicsError> {
        self.entry(id)?;
        let state = self
            .characters
            .get(&id)
            .ok_or(PhysicsError::NotCharacter(id))?;
        Ok(state.last_move.is_some_and(|last| last.grounded))
    }

    /// Cast a single ray against every collider in the world and
    /// return the closest hit within `max_dist` meters, or `None`
    /// when nothing is hit within range.
    ///
    /// `dir` need not be unit length: it is normalized internally,
    /// so [`RaycastHit::distance`] and `max_dist` are always true
    /// distances in meters along the ray. `exclude`, when `Some`,
    /// drops every collider owned by that body from the query (the
    /// same `QueryFilter::exclude_rigid_body` pattern the vehicle
    /// wheel raycasts use internally for their chassis); an unknown
    /// exclude id is an error rather than a silently unfiltered
    /// cast.
    ///
    /// A ray starting inside a collider does not report that
    /// collider at distance `0` (the cast is not solid): a caller
    /// that needs its own start-inside guard (audio occlusion does)
    /// layers it on top of the returned distance.
    ///
    /// Like the character and vehicle queries, the broad-phase
    /// query state reflects the last [`PhysicsWorld::step_fixed`]:
    /// call it at least once after spawning or teleporting geometry
    /// before the first cast, or the new geometry may be missed.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if any `origin`/`dir`
    /// component is non-finite, `dir` is zero, or `max_dist` is
    /// non-finite or negative; [`PhysicsError::UnknownBody`] if
    /// `exclude` names a body that is not live.
    pub fn raycast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        exclude: Option<BodyId>,
    ) -> Result<Option<RaycastHit>, PhysicsError> {
        if !origin.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "ray origin components must be finite",
            ));
        }
        if !dir.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "ray direction components must be finite",
            ));
        }
        if !max_dist.is_finite() || max_dist < 0.0 {
            return Err(PhysicsError::InvalidDesc(
                "ray max_dist must be finite and >= 0",
            ));
        }
        // Scale-first normalization: dividing by the largest
        // component keeps the length finite even for huge (but
        // finite) direction components, where `x*x + y*y + z*z`
        // would overflow to infinity.
        let scale = dir.iter().fold(0.0_f32, |acc, c| acc.max(c.abs()));
        if scale == 0.0 {
            return Err(PhysicsError::InvalidDesc("ray direction must be non-zero"));
        }
        let scaled = [dir[0] / scale, dir[1] / scale, dir[2] / scale];
        // `len` is in `[1, sqrt(3)]` here: always finite, non-zero.
        let len = (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
        let unit = [scaled[0] / len, scaled[1] / len, scaled[2] / len];

        let mut filter = QueryFilter::new();
        if let Some(id) = exclude {
            filter = filter.exclude_rigid_body(self.entry(id)?.handle);
        }
        if max_dist == 0.0 {
            return Ok(None);
        }

        let queries = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            filter,
        );
        let ray = Ray::new(
            Vector::new(origin[0], origin[1], origin[2]),
            Vector::new(unit[0], unit[1], unit[2]),
        );
        let Some((handle, distance)) = queries.cast_ray(&ray, max_dist, false) else {
            return Ok(None);
        };
        // Every facade collider is inserted with a parent body, so
        // both lookups below succeed for any hit this facade can
        // produce; failure means the hit cannot be attributed to a
        // facade body and is reported as no hit rather than panicking.
        let Some(parent) = self
            .colliders
            .get(handle)
            .and_then(rapier3d::prelude::Collider::parent)
        else {
            return Ok(None);
        };
        let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.is_some_and(|entry| entry.handle == parent))
        else {
            return Ok(None);
        };
        let Some(raw_id) = u32::try_from(index).ok() else {
            return Ok(None);
        };
        Ok(Some(RaycastHit {
            point: [
                origin[0] + unit[0] * distance,
                origin[1] + unit[1] * distance,
                origin[2] + unit[2] * distance,
            ],
            distance,
            body: BodyId(raw_id),
        }))
    }

    /// Remove a body and its collider from the world, cascading to
    /// every joint touching it (see the crate-level Joints section).
    /// The id is never reused; later operations on it return
    /// [`PhysicsError::UnknownBody`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body
    /// (including double-despawn).
    pub fn despawn_body(&mut self, id: BodyId) -> Result<(), PhysicsError> {
        let entry = *self.entry(id)?;
        if let Some(slot) = self
            .entries
            .get_mut(usize::try_from(id.0).unwrap_or(usize::MAX))
        {
            *slot = None;
        }
        self.live_count = self.live_count.saturating_sub(1);
        self.characters.remove(&id);
        // Cascade: if this body was a vehicle chassis, its vehicle
        // record dies with it (mirrors the joint cascade below;
        // `remove_vehicle` goes through this same path).
        for slot in &mut self.vehicle_entries {
            if slot.as_ref().is_some_and(|vehicle| vehicle.body == id) {
                *slot = None;
                self.live_vehicle_count = self.live_vehicle_count.saturating_sub(1);
            }
        }
        // Cascade: if this body was any bone of a ragdoll, the
        // ragdoll record dies with it (the record no longer
        // describes a whole ragdoll; surviving bones keep
        // simulating as ordinary bodies, still jointed among
        // themselves except for the joints touching this body,
        // which the joint cascade below removes).
        // `remove_ragdoll` goes through this same path per bone.
        for slot in &mut self.ragdoll_entries {
            if slot
                .as_ref()
                .is_some_and(|ragdoll| ragdoll.bodies.contains(&id))
            {
                *slot = None;
                self.live_ragdoll_count = self.live_ragdoll_count.saturating_sub(1);
            }
        }
        if entry.ccd {
            self.ccd_body_count = self.ccd_body_count.saturating_sub(1);
        }
        // Cascade: remove every joint touching this body from the
        // facade table and the Rapier joint set, so no joint id
        // outlives its endpoint. (Rapier's body removal below would
        // also drop the Rapier-side joints; clearing ours first
        // keeps the two tables in lockstep and the count exact.)
        let doomed: Vec<usize> = self
            .joint_entries
            .iter()
            .enumerate()
            .filter_map(|(index, joint)| {
                joint
                    .filter(|joint| joint.body_a == id || joint.body_b == id)
                    .map(|_| index)
            })
            .collect();
        for index in doomed {
            if let Some(slot) = self.joint_entries.get_mut(index)
                && let Some(joint) = slot.take()
            {
                let _removed = self.impulse_joints.remove(joint.handle, true);
                self.live_joint_count = self.live_joint_count.saturating_sub(1);
            }
        }
        self.bodies.remove(
            entry.handle,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            true,
        );
        Ok(())
    }

    /// Number of live bodies in this world.
    #[must_use]
    pub const fn body_count(&self) -> usize {
        self.live_count
    }

    /// Spawn a joint between two live bodies from `desc` (see the
    /// crate-level Joints section for anchor spaces, the identity
    /// local-frame orientation limitation, and the contact flag).
    /// On success returns the joint's sequential [`JointId`];
    /// nothing is spawned on error.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidJoint`] if any anchor component is
    /// non-finite, or if `body_a == body_b` (a body cannot joint to
    /// itself); [`PhysicsError::UnknownBody`] (naming the offending
    /// endpoint) if either body is not live in this world.
    pub fn spawn_joint(&mut self, desc: &JointDesc) -> Result<JointId, PhysicsError> {
        if !desc.anchor_a.iter().all(|component| component.is_finite())
            || !desc.anchor_b.iter().all(|component| component.is_finite())
        {
            return Err(PhysicsError::InvalidJoint(
                "anchor components must be finite",
            ));
        }
        let entry_a = *self.entry(desc.body_a)?;
        let entry_b = *self.entry(desc.body_b)?;
        if desc.body_a == desc.body_b {
            return Err(PhysicsError::InvalidJoint("body cannot joint to itself"));
        }
        // Reserve the id before mutating Rapier state so the
        // id-space overflow cannot leak a half-spawned joint
        // (mirrors `spawn_body`).
        let raw_id = u32::try_from(self.joint_entries.len())
            .map_err(|_| PhysicsError::InvalidJoint("joint id space exhausted"))?;
        let id = JointId(raw_id);

        let anchor_a = Vector::new(desc.anchor_a[0], desc.anchor_a[1], desc.anchor_a[2]);
        let anchor_b = Vector::new(desc.anchor_b[0], desc.anchor_b[1], desc.anchor_b[2]);
        // Rapier 0.36.1: FixedJointBuilder/SphericalJointBuilder set
        // the GenericJoint local frames' translations via
        // local_anchor1/2 (frame orientations stay identity) and
        // contacts_enabled; inserting converts into GenericJoint.
        let handle = match desc.kind {
            JointKind::Fixed => self.impulse_joints.insert(
                entry_a.handle,
                entry_b.handle,
                FixedJointBuilder::new()
                    .local_anchor1(anchor_a)
                    .local_anchor2(anchor_b)
                    .contacts_enabled(desc.collide_connected)
                    .build(),
                true,
            ),
            JointKind::Spherical => self.impulse_joints.insert(
                entry_a.handle,
                entry_b.handle,
                SphericalJointBuilder::new()
                    .local_anchor1(anchor_a)
                    .local_anchor2(anchor_b)
                    .contacts_enabled(desc.collide_connected)
                    .build(),
                true,
            ),
        };

        self.live_joint_count = self.live_joint_count.saturating_add(1);
        self.joint_entries.push(Some(JointEntry {
            handle,
            body_a: desc.body_a,
            body_b: desc.body_b,
        }));
        Ok(id)
    }

    /// Remove a joint by id, waking both endpoint bodies. The id is
    /// never reused; later operations on it return
    /// [`PhysicsError::UnknownJoint`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownJoint`] if `id` is not a live joint
    /// (never spawned, already removed, or removed by a
    /// [`PhysicsWorld::despawn_body`] cascade).
    pub fn remove_joint(&mut self, id: JointId) -> Result<(), PhysicsError> {
        let index = usize::try_from(id.0).unwrap_or(usize::MAX);
        let slot = self
            .joint_entries
            .get_mut(index)
            .ok_or(PhysicsError::UnknownJoint(id))?;
        let entry = slot.take().ok_or(PhysicsError::UnknownJoint(id))?;
        let _removed = self.impulse_joints.remove(entry.handle, true);
        self.live_joint_count = self.live_joint_count.saturating_sub(1);
        Ok(())
    }

    /// Number of live joints in this world.
    #[must_use]
    pub const fn joint_count(&self) -> usize {
        self.live_joint_count
    }

    /// Spawn a raycast vehicle from `spec` (see the crate-level
    /// Vehicles section): a dynamic chassis body with one cuboid
    /// collider (density derived from `spec.mass`) plus Rapier's
    /// `DynamicRayCastVehicleController` with four wheels. Returns
    /// the vehicle's sequential [`VehicleId`]; the chassis is also
    /// an ordinary body reachable via
    /// [`PhysicsWorld::vehicle_body`]. Nothing is spawned on error.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if any position/quaternion
    /// component is non-finite, the quaternion is zero, a chassis
    /// half-extent is non-finite or `<= 0`, `mass`/`wheel_radius`/
    /// `suspension_rest_length`/`suspension_stiffness`/
    /// `max_suspension_force`/`friction_slip`/`max_speed` is
    /// non-finite or `<= 0`, a compression/damping/travel/
    /// side-friction/engine-force/brake-force value is non-finite
    /// or `< 0`, `max_steer_angle` (degrees) is non-finite or
    /// outside `0..=90`, any wheel-offset component is non-finite,
    /// or the derived collider density is not finite and `> 0`.
    pub fn spawn_vehicle(&mut self, spec: &VehicleSpec) -> Result<VehicleId, PhysicsError> {
        let quat = validate_vehicle_spec(spec)?;
        // Reserve the vehicle id before mutating any state so the
        // (practically unreachable) id-space overflow cannot leak a
        // half-spawned vehicle (mirrors `spawn_body`).
        let raw_vehicle_id = u32::try_from(self.vehicle_entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("vehicle id space exhausted"))?;
        let raw_body_id = u32::try_from(self.entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("body id space exhausted"))?;
        let vehicle_id = VehicleId(raw_vehicle_id);
        let body_id = BodyId(raw_body_id);

        // Density from the requested mass (volume = 8*hx*hy*hz);
        // validated finite and > 0 (extreme specs overflow to a
        // non-finite density and are rejected here).
        let half = spec.chassis_half_extents;
        let volume = 8.0 * half[0] * half[1] * half[2];
        let density = spec.mass / volume;
        if !density.is_finite() || density <= 0.0 {
            return Err(PhysicsError::InvalidDesc(
                "vehicle mass / chassis volume density must be finite and > 0",
            ));
        }

        // `can_sleep(false)`: a vehicle receives suspension/engine
        // impulses every step, and Rapier's sleeping bodies retain
        // their last linear velocity in `linvel` (measured stale
        // `vy ~= 0.91` on a parked vehicle) — the chassis must stay
        // awake for the facade velocity readout to stay truthful
        // and for steering/brake impulses to apply immediately.
        let builder = RigidBodyBuilder::dynamic()
            .can_sleep(false)
            .pose(Pose::from_parts(
                Vector::new(spec.position[0], spec.position[1], spec.position[2]),
                Rotation::from_xyzw(quat[0], quat[1], quat[2], quat[3]),
            ));
        let handle = self.bodies.insert(builder.build());
        let collider = ColliderBuilder::cuboid(half[0], half[1], half[2]).density(density);
        self.colliders
            .insert_with_parent(collider, handle, &mut self.bodies);
        self.live_count = self.live_count.saturating_add(1);
        self.entries.push(Some(BodyEntry { handle, ccd: false }));

        let tuning = WheelTuning {
            suspension_stiffness: spec.suspension_stiffness,
            suspension_compression: spec.suspension_compression,
            suspension_damping: spec.suspension_damping,
            max_suspension_travel: spec.max_suspension_travel,
            side_friction_stiffness: spec.side_friction_stiffness,
            friction_slip: spec.friction_slip,
            max_suspension_force: spec.max_suspension_force,
        };
        let mut controller = DynamicRayCastVehicleController::new(handle);
        // `index_up_axis` keeps Rapier's default (1 = +Y). The
        // forward axis index only drives the controller's own signed
        // speed field, which this facade does not expose (it cannot
        // represent -Z; see crate docs) — set it to Z (2) so the
        // internal value at least refers to the rolling axis.
        controller.index_forward_axis = 2;
        for offset in spec.wheel_offsets {
            controller.add_wheel(
                Vector::new(offset[0], offset[1], offset[2]),
                -Vector::Y,
                Vector::X,
                spec.suspension_rest_length,
                spec.wheel_radius,
                &tuning,
            );
        }

        self.live_vehicle_count = self.live_vehicle_count.saturating_add(1);
        self.vehicle_entries.push(Some(VehicleEntry {
            body: body_id,
            spec: *spec,
            controls: VehicleControls::default(),
            controller,
        }));
        Ok(vehicle_id)
    }

    /// Set a vehicle's driver inputs (see [`VehicleControls`] for
    /// clamping). Inputs persist across steps until changed and are
    /// applied inside [`PhysicsWorld::step_fixed`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live
    /// vehicle; [`PhysicsError::InvalidDesc`] if any control value
    /// is non-finite (previous inputs are kept).
    pub fn set_vehicle_controls(
        &mut self,
        id: VehicleId,
        controls: VehicleControls,
    ) -> Result<(), PhysicsError> {
        if !controls.throttle.is_finite()
            || !controls.steer.is_finite()
            || !controls.brake.is_finite()
        {
            return Err(PhysicsError::InvalidDesc(
                "vehicle control values must be finite",
            ));
        }
        let entry = self.vehicle_entry_mut(id)?;
        entry.controls = VehicleControls {
            throttle: controls.throttle.clamp(-1.0, 1.0),
            steer: controls.steer.clamp(-1.0, 1.0),
            brake: controls.brake.clamp(0.0, 1.0),
        };
        Ok(())
    }

    /// The vehicle's currently stored (clamped) driver inputs.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live vehicle.
    pub fn vehicle_controls(&self, id: VehicleId) -> Result<VehicleControls, PhysicsError> {
        Ok(self.vehicle_entry(id)?.controls)
    }

    /// The [`BodyId`] of a vehicle's chassis body. The chassis is an
    /// ordinary facade body: `body_position`, `body_rotation_xyzw`,
    /// `body_linear_velocity`, `set_body_position`,
    /// `set_linear_velocity`, ECS sync via [`PhysicsBody`], and
    /// `despawn_body` (which cascades the vehicle record) all work
    /// on it unchanged.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live vehicle.
    pub fn vehicle_body(&self, id: VehicleId) -> Result<BodyId, PhysicsError> {
        Ok(self.vehicle_entry(id)?.body)
    }

    /// Current world-space position `[x, y, z]` (meters) of a
    /// vehicle's chassis — exactly
    /// [`PhysicsWorld::body_position`] on [`PhysicsWorld::vehicle_body`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live vehicle.
    pub fn vehicle_position(&self, id: VehicleId) -> Result<[f32; 3], PhysicsError> {
        let body = self.vehicle_entry(id)?.body;
        self.body_position(body)
            .map_err(|_| PhysicsError::UnknownVehicle(id))
    }

    /// Current linear velocity `[x, y, z]` (meters/second) of a
    /// vehicle's chassis — exactly
    /// [`PhysicsWorld::body_linear_velocity`] on
    /// [`PhysicsWorld::vehicle_body`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live vehicle.
    pub fn vehicle_linear_velocity(&self, id: VehicleId) -> Result<[f32; 3], PhysicsError> {
        let body = self.vehicle_entry(id)?.body;
        self.body_linear_velocity(body)
            .map_err(|_| PhysicsError::UnknownVehicle(id))
    }

    /// Signed forward speed (meters/second) of a vehicle along its
    /// chassis-local `-Z` forward axis:
    /// `linvel · (rotation * (0, 0, -1))`. Positive when driving
    /// forward. This is the quantity the engine-force taper caps at
    /// [`VehicleSpec::max_speed`] (see crate docs for why the
    /// facade computes it itself).
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live vehicle.
    pub fn vehicle_forward_speed(&self, id: VehicleId) -> Result<f32, PhysicsError> {
        let body_id = self.vehicle_entry(id)?.body;
        let body = self.rigid_body(body_id)?;
        let forward = *body.rotation() * Vector::new(0.0, 0.0, -1.0);
        Ok(forward.dot(body.linvel()))
    }

    /// Remove a vehicle and despawn its chassis body. The vehicle
    /// id is never reused; later vehicle operations on it return
    /// [`PhysicsError::UnknownVehicle`] and body operations on the
    /// chassis return [`PhysicsError::UnknownBody`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownVehicle`] if `id` is not a live vehicle
    /// (including double-remove).
    pub fn remove_vehicle(&mut self, id: VehicleId) -> Result<(), PhysicsError> {
        let body = self.vehicle_entry(id)?.body;
        // `despawn_body` cascades the vehicle record away (and
        // removes the Rapier body/collider), keeping counts exact.
        self.despawn_body(body)?;
        Ok(())
    }

    /// Number of live vehicles in this world.
    #[must_use]
    pub const fn vehicle_count(&self) -> usize {
        self.live_vehicle_count
    }

    /// Spawn a physics-only ragdoll from `spec` (see the
    /// crate-level Ragdolls section): one dynamic cuboid body per
    /// bone plus one spherical joint per non-root bone, anchored
    /// at the midpoint of the parent→child centre segment. Bones
    /// are spawned `can_sleep(false)` (mirrors the vehicle chassis:
    /// truthful velocity readouts, immediate impulses). Returns the
    /// ragdoll's sequential [`RagdollId`]; bone bodies are ordinary
    /// bodies reachable via [`PhysicsWorld::ragdoll_bodies`].
    /// Nothing is spawned on error (a mid-spawn failure rolls back
    /// every bone body and joint created so far).
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if `bones` is empty, if there
    /// is not exactly one root bone (`parent: None` — bone `0`),
    /// if any bone's `parent` is `>=` its own index, if any
    /// `root_position`/`local_offset` component is non-finite, if
    /// the root quaternion is non-finite or zero, if any bone
    /// half-extent is non-finite or `<= 0`, if any bone mass is
    /// non-finite or `<= 0` (or the derived density
    /// `mass / (8 * hx * hy * hz)` is not finite and `> 0`), if a
    /// derived bone world position overflows to non-finite, or if
    /// the body/joint/ragdoll id space would overflow.
    pub fn spawn_ragdoll(&mut self, spec: &RagdollSpec) -> Result<RagdollId, PhysicsError> {
        let (quat, positions) = validate_ragdoll_spec(spec)?;
        // Reserve every id up front so an id-space overflow cannot
        // leak a half-spawned ragdoll (mirrors `spawn_body`).
        let raw_ragdoll_id = u32::try_from(self.ragdoll_entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("ragdoll id space exhausted"))?;
        let raw_first_body = u32::try_from(self.entries.len())
            .map_err(|_| PhysicsError::InvalidDesc("ragdoll body id space exhausted"))?;
        let body_end = self
            .entries
            .len()
            .checked_add(spec.bones.len())
            .ok_or(PhysicsError::InvalidDesc("ragdoll body id space exhausted"))?;
        u32::try_from(body_end)
            .map_err(|_| PhysicsError::InvalidDesc("ragdoll body id space exhausted"))?;
        // `validate_ragdoll_spec` guaranteed a non-empty bone list
        // with exactly one root, so there is one joint per
        // non-root bone.
        let joint_end = self
            .joint_entries
            .len()
            .checked_add(spec.bones.len() - 1)
            .ok_or(PhysicsError::InvalidDesc(
                "ragdoll joint id space exhausted",
            ))?;
        u32::try_from(joint_end)
            .map_err(|_| PhysicsError::InvalidDesc("ragdoll joint id space exhausted"))?;
        let ragdoll_id = RagdollId(raw_ragdoll_id);

        let mut bodies: Vec<BodyId> = Vec::with_capacity(spec.bones.len());
        let mut next_body_raw = raw_first_body;
        for (bone, position) in spec.bones.iter().zip(&positions) {
            // Density from the requested mass (volume =
            // 8*hx*hy*hz); validated finite and > 0.
            let half = bone.half_extents;
            let volume = 8.0 * half[0] * half[1] * half[2];
            let density = bone.mass / volume;
            let builder = RigidBodyBuilder::dynamic()
                .can_sleep(false)
                .pose(Pose::from_parts(
                    Vector::new(position[0], position[1], position[2]),
                    Rotation::from_xyzw(quat[0], quat[1], quat[2], quat[3]),
                ));
            let handle = self.bodies.insert(builder.build());
            let collider = ColliderBuilder::cuboid(half[0], half[1], half[2]).density(density);
            self.colliders
                .insert_with_parent(collider, handle, &mut self.bodies);
            self.live_count = self.live_count.saturating_add(1);
            self.entries.push(Some(BodyEntry { handle, ccd: false }));
            bodies.push(BodyId(next_body_raw));
            next_body_raw = next_body_raw.saturating_add(1);
        }

        // One spherical joint per non-root bone, through the public
        // `spawn_joint` path (identical validation/cascade
        // semantics): midpoint anchors, `offset / 2` in the parent
        // body and `-offset / 2` in the child body, so the anchor
        // world points coincide at spawn (see crate docs). On the
        // (post-validation, practically unreachable) error path,
        // despawn every spawned bone — which also cascades away
        // any joints already created — so nothing leaks.
        for (index, bone) in spec.bones.iter().enumerate().skip(1) {
            let Some(parent) = bone.parent else {
                continue;
            };
            let parent_body = bodies[parent];
            let child_body = bodies[index];
            let anchor_a = [
                bone.local_offset[0] / 2.0,
                bone.local_offset[1] / 2.0,
                bone.local_offset[2] / 2.0,
            ];
            let anchor_b = [-anchor_a[0], -anchor_a[1], -anchor_a[2]];
            let joint_result = self.spawn_joint(&JointDesc {
                body_a: parent_body,
                body_b: child_body,
                kind: JointKind::Spherical,
                anchor_a,
                anchor_b,
                collide_connected: spec.collide_connected,
            });
            if let Err(error) = joint_result {
                for body in &bodies {
                    let _despawned = self.despawn_body(*body);
                }
                return Err(error);
            }
        }

        self.live_ragdoll_count = self.live_ragdoll_count.saturating_add(1);
        self.ragdoll_entries.push(Some(RagdollEntry { bodies }));
        Ok(ragdoll_id)
    }

    /// The bone [`BodyId`]s of a ragdoll, in
    /// [`RagdollSpec::bones`] order (root first). Bone bodies are
    /// ordinary facade bodies: `body_position`,
    /// `body_linear_velocity`, `set_body_position`,
    /// `set_linear_velocity`, ECS sync via [`PhysicsBody`], and
    /// `despawn_body` (which cascades the ragdoll record — see the
    /// crate-level Ragdolls section) all work on them unchanged.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownRagdoll`] if `id` is not a live ragdoll.
    pub fn ragdoll_bodies(&self, id: RagdollId) -> Result<&[BodyId], PhysicsError> {
        Ok(&self.ragdoll_entry(id)?.bodies)
    }

    /// Current world-space positions `[x, y, z]` (meters) of a
    /// ragdoll's bone centres, in [`RagdollSpec::bones`] order —
    /// exactly [`PhysicsWorld::body_position`] on each of
    /// [`PhysicsWorld::ragdoll_bodies`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownRagdoll`] if `id` is not a live ragdoll.
    pub fn ragdoll_positions(&self, id: RagdollId) -> Result<Vec<[f32; 3]>, PhysicsError> {
        let entry = self.ragdoll_entry(id)?;
        let mut positions = Vec::with_capacity(entry.bodies.len());
        for body in &entry.bodies {
            positions.push(
                self.body_position(*body)
                    .map_err(|_| PhysicsError::UnknownRagdoll(id))?,
            );
        }
        Ok(positions)
    }

    /// Apply a centre impulse (kilogram-meters/second) to one bone
    /// body of a ragdoll, waking it — Rapier's
    /// `RigidBody::apply_impulse` on that bone (the facade has no
    /// general body-impulse entry point; bone bodies remain
    /// reachable via [`PhysicsWorld::ragdoll_bodies`] for
    /// `set_linear_velocity` and friends). The impulse acts at the
    /// bone centre, so it produces no angular impulse in v1 (a
    /// point impulse via upstream `apply_impulse_at_point` is a
    /// follow-up). `bone_index` indexes
    /// [`RagdollSpec::bones`] order.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::InvalidDesc`] if any impulse component is
    /// non-finite or `bone_index` is out of range;
    /// [`PhysicsError::UnknownRagdoll`] if `id` is not a live
    /// ragdoll.
    pub fn apply_ragdoll_impulse(
        &mut self,
        id: RagdollId,
        bone_index: usize,
        impulse: [f32; 3],
    ) -> Result<(), PhysicsError> {
        if !impulse.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll impulse components must be finite",
            ));
        }
        let body_id = {
            let entry = self.ragdoll_entry(id)?;
            *entry
                .bodies
                .get(bone_index)
                .ok_or(PhysicsError::InvalidDesc("ragdoll bone index out of range"))?
        };
        let entry = *self.entry(body_id)?;
        let body = self
            .bodies
            .get_mut(entry.handle)
            .ok_or(PhysicsError::UnknownBody(body_id))?;
        body.apply_impulse(Vector::new(impulse[0], impulse[1], impulse[2]), true);
        Ok(())
    }

    /// Remove a ragdoll and despawn every bone body (which also
    /// removes the joints between them). The ragdoll id is never
    /// reused; later ragdoll operations on it return
    /// [`PhysicsError::UnknownRagdoll`] and body operations on the
    /// bone bodies return [`PhysicsError::UnknownBody`].
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownRagdoll`] if `id` is not a live ragdoll
    /// (including double-remove).
    pub fn remove_ragdoll(&mut self, id: RagdollId) -> Result<(), PhysicsError> {
        let bodies = self.ragdoll_entry(id)?.bodies.clone();
        // `despawn_body` cascades the ragdoll record away on the
        // first bone (see `despawn_body`), so the record and count
        // stay exact while the remaining bones despawn identically.
        for body in bodies {
            self.despawn_body(body)?;
        }
        Ok(())
    }

    /// Number of live ragdolls in this world.
    #[must_use]
    pub const fn ragdoll_count(&self) -> usize {
        self.live_ragdoll_count
    }

    /// Apply every live vehicle's controls and run its Rapier
    /// vehicle controller for one [`FIXED_DT`], in spawn order.
    /// Called by [`PhysicsWorld::step_fixed`] before the pipeline
    /// step. Per vehicle: compute signed forward speed from the
    /// chassis body, taper engine force to zero at
    /// [`VehicleSpec::max_speed`], assign per-wheel
    /// steering/engine/brake, then `update_vehicle` with a query
    /// pipeline that excludes the chassis body itself.
    fn update_vehicles(&mut self) {
        for entry in self.vehicle_entries.iter_mut().flatten() {
            let spec = entry.spec;
            let controls = entry.controls;
            let chassis = entry.controller.chassis;

            // Signed forward speed along chassis-local -Z (facade
            // forward; Rapier's index_forward_axis cannot say -Z).
            let forward_speed = self.bodies.get(chassis).map_or(0.0, |body| {
                let forward = *body.rotation() * Vector::new(0.0, 0.0, -1.0);
                forward.dot(body.linvel())
            });

            // Engine-force taper: full force at standstill, linearly
            // zero at ±max_speed (sign-aware for reverse).
            let taper = if controls.throttle >= 0.0 {
                if forward_speed <= 0.0 || spec.max_speed <= 0.0 {
                    1.0
                } else {
                    (1.0 - forward_speed / spec.max_speed).clamp(0.0, 1.0)
                }
            } else if forward_speed >= 0.0 || spec.max_speed <= 0.0 {
                1.0
            } else {
                (1.0 + forward_speed / spec.max_speed).clamp(0.0, 1.0)
            };
            // Braking overrides the engine entirely (Rapier also
            // ignores a wheel's brake while its engine force is
            // non-zero, so zeroing here is required, not cosmetic).
            let braking = controls.brake > 0.0;
            let engine_per_wheel = if braking {
                0.0
            } else {
                controls.throttle * spec.engine_force * taper
            };
            // Rapier's per-wheel `brake` is a per-step impulse cap,
            // not a force: convert the spec's per-wheel brake force.
            let brake_impulse = if braking {
                controls.brake * spec.brake_force * FIXED_DT
            } else {
                0.0
            };
            // Facade steer +1 = left turn (toward local -X when facing
            // -Z). Lead probe (temporary trace test, 20-tick samples,
            // throttle 0.8): with the previous negated sign, steer +1
            // yawed forward.x to +0.077 within 20 ticks (RIGHT) and
            // rotated clockwise through +X/+Z; the earlier "final
            // forward" measurement had misread the >180-degree end
            // state as a left turn. Rapier's positive per-wheel angle
            // steers toward local -X here, so no negation: steer +1
            // now yaws forward.x negative immediately (left), the
            // mirror trace of the old -1 case.
            let steering = controls.steer * spec.max_steer_angle.to_radians();

            // Wheel order is [FL, FR, RL, RR] (spawn order): front
            // wheels (0, 1) steer; rear wheels (2, 3) drive unless
            // all-wheel drive.
            let wheels = entry.controller.wheels_mut();
            if wheels.len() == 4 {
                wheels[0].steering = steering;
                wheels[1].steering = steering;
                wheels[2].steering = 0.0;
                wheels[3].steering = 0.0;
                for (index, wheel) in wheels.iter_mut().enumerate() {
                    let driven = spec.all_wheel_drive || index >= 2;
                    wheel.engine_force = if driven { engine_per_wheel } else { 0.0 };
                    wheel.brake = brake_impulse;
                }
            }

            let queries = self.broad_phase.as_query_pipeline_mut(
                self.narrow_phase.query_dispatcher(),
                &mut self.bodies,
                &mut self.colliders,
                QueryFilter::new().exclude_rigid_body(chassis),
            );
            entry.controller.update_vehicle(FIXED_DT, queries);
        }
    }

    fn vehicle_entry(&self, id: VehicleId) -> Result<&VehicleEntry, PhysicsError> {
        let index = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.vehicle_entries
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(PhysicsError::UnknownVehicle(id))
    }

    fn vehicle_entry_mut(&mut self, id: VehicleId) -> Result<&mut VehicleEntry, PhysicsError> {
        let index = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.vehicle_entries
            .get_mut(index)
            .and_then(Option::as_mut)
            .ok_or(PhysicsError::UnknownVehicle(id))
    }

    fn ragdoll_entry(&self, id: RagdollId) -> Result<&RagdollEntry, PhysicsError> {
        let index = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.ragdoll_entries
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(PhysicsError::UnknownRagdoll(id))
    }

    /// Current world-space position `[x, y, z]` (meters) of a body,
    /// read from the simulation.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body.
    pub fn body_position(&self, id: BodyId) -> Result<[f32; 3], PhysicsError> {
        Ok(self.rigid_body(id)?.translation().to_array())
    }

    /// Current orientation of a body as `[x, y, z, w]` quaternion
    /// components, read from the simulation.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body.
    pub fn body_rotation_xyzw(&self, id: BodyId) -> Result<[f32; 4], PhysicsError> {
        Ok(self.rigid_body(id)?.rotation().to_array())
    }

    /// Current linear velocity `[x, y, z]` (meters/second) of a body,
    /// read from the simulation. Zero for static bodies.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body.
    pub fn body_linear_velocity(&self, id: BodyId) -> Result<[f32; 3], PhysicsError> {
        Ok(self.rigid_body(id)?.linvel().to_array())
    }

    /// Teleport a body to `position` (world coordinates, meters) and
    /// wake it. The body ignores everything between its old and new
    /// poses, exactly like the underlying rigid-body setter; use
    /// velocities for smooth motion.
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body;
    /// [`PhysicsError::InvalidDesc`] if any component is non-finite.
    pub fn set_body_position(
        &mut self,
        id: BodyId,
        position: [f32; 3],
    ) -> Result<(), PhysicsError> {
        if !position.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "position components must be finite",
            ));
        }
        let entry = *self.entry(id)?;
        let body = self
            .bodies
            .get_mut(entry.handle)
            .ok_or(PhysicsError::UnknownBody(id))?;
        body.set_translation(Vector::new(position[0], position[1], position[2]), true);
        Ok(())
    }

    /// Set a body's linear velocity (meters/second) and wake it.
    /// No-op velocity for static bodies, mirroring the underlying
    /// setter (fixed bodies ignore velocity changes).
    ///
    /// # Errors
    ///
    /// [`PhysicsError::UnknownBody`] if `id` is not a live body;
    /// [`PhysicsError::InvalidDesc`] if any component is non-finite.
    pub fn set_linear_velocity(
        &mut self,
        id: BodyId,
        velocity: [f32; 3],
    ) -> Result<(), PhysicsError> {
        if !velocity.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "linear_velocity components must be finite",
            ));
        }
        let entry = *self.entry(id)?;
        let body = self
            .bodies
            .get_mut(entry.handle)
            .ok_or(PhysicsError::UnknownBody(id))?;
        body.set_linvel(Vector::new(velocity[0], velocity[1], velocity[2]), true);
        Ok(())
    }

    /// Advance the simulation by exactly [`FIXED_DT`] (1/60 s). The
    /// engine accumulator decides when to call this; there is no
    /// variable-dt variant by construction (ADR-0009 Decision 4).
    ///
    /// Each call also re-applies the world CCD gate described in the
    /// crate docs: `max_ccd_substeps = 1` when at least one live
    /// dynamic body requested CCD, else `0` (CCD fully off).
    pub fn step_fixed(&mut self) {
        self.params.dt = FIXED_DT;
        self.params.max_ccd_substeps = usize::from(self.ccd_body_count > 0);
        // Vehicles first (see crate-level Vehicles section): each
        // live vehicle's Rapier controller raycasts its wheels and
        // applies suspension/engine/brake impulses to its chassis,
        // then the pipeline step below integrates everything.
        self.update_vehicles();
        let gravity = Vector::new(self.gravity[0], self.gravity[1], self.gravity[2]);
        self.pipeline.step(
            gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
    }

    /// One-way ECS synchronization: for every entity holding both a
    /// `dabi_math::Transform3` and a [`PhysicsBody`], copy the facade
    /// body's current Rapier translation/rotation into the
    /// `Transform3` (scale untouched). Entities whose `PhysicsBody`
    /// id is unknown to this world (despawned, or spawned in another
    /// world) are left untouched. Static bodies are written too —
    /// their pose only changes if teleported — keeping one uniform
    /// code path per ADR-0009 slice 1.
    ///
    /// Changed-tick behavior is inherited from
    /// `World::for_each2_mut`: visited entities get both components'
    /// changed ticks stamped at the world's current tick
    /// (archetype-granular), so `was_changed` observes the sync.
    pub fn sync_to_ecs(&self, world: &mut dabi_ecs::World) {
        world.for_each2_mut::<dabi_math::Transform3, PhysicsBody>(|transform, body| {
            if let Some(entry) = self.entry_opt(body.id)
                && let Some(rigid) = self.bodies.get(entry.handle)
            {
                let translation = rigid.translation().to_array();
                transform.translation =
                    dabi_math::Vec3::new(translation[0], translation[1], translation[2]);
                let rotation = rigid.rotation().to_array();
                transform.rotation =
                    dabi_math::Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]);
            }
        });
    }

    fn entry(&self, id: BodyId) -> Result<&BodyEntry, PhysicsError> {
        self.entry_opt(id).ok_or(PhysicsError::UnknownBody(id))
    }

    fn entry_opt(&self, id: BodyId) -> Option<&BodyEntry> {
        let index = usize::try_from(id.0).unwrap_or(usize::MAX);
        self.entries.get(index).and_then(Option::as_ref)
    }

    fn rigid_body(&self, id: BodyId) -> Result<&RigidBody, PhysicsError> {
        let entry = self.entry(id)?;
        self.bodies
            .get(entry.handle)
            .ok_or(PhysicsError::UnknownBody(id))
    }
}

/// Normalize an `x, y, z, w` quaternion, scaling by the largest
/// component first so huge (but finite) quaternions cannot overflow
/// the length computation.
fn normalized_quat(rotation_xyzw: [f32; 4]) -> Result<[f32; 4], PhysicsError> {
    if !rotation_xyzw.iter().all(|component| component.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "rotation_xyzw components must be finite",
        ));
    }
    let max_component = rotation_xyzw
        .iter()
        .fold(0.0_f32, |acc, component| acc.max(component.abs()));
    if max_component == 0.0 {
        return Err(PhysicsError::InvalidDesc(
            "rotation_xyzw must be a non-zero quaternion",
        ));
    }
    let scaled = [
        rotation_xyzw[0] / max_component,
        rotation_xyzw[1] / max_component,
        rotation_xyzw[2] / max_component,
        rotation_xyzw[3] / max_component,
    ];
    let norm = (scaled[0] * scaled[0]
        + scaled[1] * scaled[1]
        + scaled[2] * scaled[2]
        + scaled[3] * scaled[3])
        .sqrt();
    Ok([
        scaled[0] / norm,
        scaled[1] / norm,
        scaled[2] / norm,
        scaled[3] / norm,
    ])
}

/// Validate a [`HeightfieldDesc`], returning its normalized quaternion.
fn validate_heightfield_desc(desc: &HeightfieldDesc) -> Result<[f32; 4], PhysicsError> {
    if desc.rows < 2 || desc.cols < 2 {
        return Err(PhysicsError::InvalidDesc(
            "heightfield rows and cols must each be >= 2",
        ));
    }
    let expected_len = desc
        .rows
        .checked_mul(desc.cols)
        .ok_or(PhysicsError::InvalidDesc(
            "heightfield rows * cols overflows usize and cannot match heights length",
        ))?;
    if desc.heights.len() != expected_len {
        return Err(PhysicsError::InvalidDesc(
            "heightfield heights length must equal rows * cols",
        ));
    }
    if !desc.heights.iter().all(|height| height.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "heightfield heights must all be finite",
        ));
    }
    if !desc
        .scale
        .iter()
        .all(|component| component.is_finite() && *component > 0.0)
    {
        return Err(PhysicsError::InvalidDesc(
            "heightfield scale components must be finite and > 0",
        ));
    }
    if !desc.position.iter().all(|component| component.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "heightfield position components must be finite",
        ));
    }
    normalized_quat(desc.rotation_xyzw)
}

/// Validate a [`CharacterDesc`], returning its normalized quaternion.
fn validate_character_desc(desc: &CharacterDesc) -> Result<[f32; 4], PhysicsError> {
    if !desc.position.iter().all(|component| component.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "character position components must be finite",
        ));
    }
    let quat = normalized_quat(desc.rotation_xyzw)?;
    if !desc.half_height.is_finite() || desc.half_height < 0.0 {
        return Err(PhysicsError::InvalidDesc(
            "character half_height must be finite and >= 0",
        ));
    }
    if !desc.radius.is_finite() || desc.radius <= 0.0 {
        return Err(PhysicsError::InvalidDesc(
            "character radius must be finite and > 0",
        ));
    }
    if !desc.skin_width.is_finite() || desc.skin_width < 0.0 {
        return Err(PhysicsError::InvalidDesc(
            "character skin_width must be finite and >= 0",
        ));
    }
    for (angle, name) in [
        (desc.max_slope_climb, "max_slope_climb"),
        (desc.min_slope_slide, "min_slope_slide"),
    ] {
        if !angle.is_finite() || !(0.0..=90.0).contains(&angle) {
            return Err(PhysicsError::InvalidDesc(match name {
                "max_slope_climb" => "character max_slope_climb (degrees) must be in 0..=90",
                _ => "character min_slope_slide (degrees) must be in 0..=90",
            }));
        }
    }
    if let Some(snap) = desc.snap_to_ground_distance
        && (!snap.is_finite() || snap < 0.0)
    {
        return Err(PhysicsError::InvalidDesc(
            "character snap_to_ground_distance must be finite and >= 0",
        ));
    }
    Ok(quat)
}

/// Validate a [`VehicleSpec`], returning its normalized quaternion.
fn validate_vehicle_spec(spec: &VehicleSpec) -> Result<[f32; 4], PhysicsError> {
    if !spec.position.iter().all(|component| component.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "vehicle position components must be finite",
        ));
    }
    let quat = normalized_quat(spec.rotation_xyzw)?;
    if !spec
        .chassis_half_extents
        .iter()
        .all(|component| component.is_finite() && *component > 0.0)
    {
        return Err(PhysicsError::InvalidDesc(
            "vehicle chassis_half_extents must be finite and > 0",
        ));
    }
    for (value, name) in [
        (spec.mass, "vehicle mass must be finite and > 0"),
        (
            spec.wheel_radius,
            "vehicle wheel_radius must be finite and > 0",
        ),
        (
            spec.suspension_rest_length,
            "vehicle suspension_rest_length must be finite and > 0",
        ),
        (
            spec.suspension_stiffness,
            "vehicle suspension_stiffness must be finite and > 0",
        ),
        (
            spec.max_suspension_force,
            "vehicle max_suspension_force must be finite and > 0",
        ),
        (
            spec.friction_slip,
            "vehicle friction_slip must be finite and > 0",
        ),
        (spec.max_speed, "vehicle max_speed must be finite and > 0"),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(PhysicsError::InvalidDesc(name));
        }
    }
    for (value, name) in [
        (
            spec.suspension_compression,
            "vehicle suspension_compression must be finite and >= 0",
        ),
        (
            spec.suspension_damping,
            "vehicle suspension_damping must be finite and >= 0",
        ),
        (
            spec.max_suspension_travel,
            "vehicle max_suspension_travel must be finite and >= 0",
        ),
        (
            spec.side_friction_stiffness,
            "vehicle side_friction_stiffness must be finite and >= 0",
        ),
        (
            spec.engine_force,
            "vehicle engine_force must be finite and >= 0",
        ),
        (
            spec.brake_force,
            "vehicle brake_force must be finite and >= 0",
        ),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(PhysicsError::InvalidDesc(name));
        }
    }
    if !spec.max_steer_angle.is_finite() || !(0.0..=90.0).contains(&spec.max_steer_angle) {
        return Err(PhysicsError::InvalidDesc(
            "vehicle max_steer_angle (degrees) must be in 0..=90",
        ));
    }
    if !spec
        .wheel_offsets
        .iter()
        .flatten()
        .all(|component| component.is_finite())
    {
        return Err(PhysicsError::InvalidDesc(
            "vehicle wheel_offsets components must be finite",
        ));
    }
    Ok(quat)
}

/// Validate a [`RagdollSpec`], returning its normalized quaternion
/// and the derived bone-centre world positions in bone order
/// (root first). Placement: bone `0` at `root_position`, every
/// other bone at its parent's centre plus its `local_offset`
/// rotated by the root quaternion (bones are listed
/// parent-before-child, so parents are always placed first).
fn validate_ragdoll_spec(spec: &RagdollSpec) -> Result<([f32; 4], Vec<[f32; 3]>), PhysicsError> {
    if spec.bones.is_empty() {
        return Err(PhysicsError::InvalidDesc("ragdoll bones must be non-empty"));
    }
    if !spec
        .root_position
        .iter()
        .all(|component| component.is_finite())
    {
        return Err(PhysicsError::InvalidDesc(
            "ragdoll root_position components must be finite",
        ));
    }
    let quat = normalized_quat(spec.root_rotation_xyzw)?;
    let root_count = spec
        .bones
        .iter()
        .filter(|bone| bone.parent.is_none())
        .count();
    if root_count != 1 {
        return Err(PhysicsError::InvalidDesc(
            "ragdoll must have exactly one root bone (parent None)",
        ));
    }
    for (index, bone) in spec.bones.iter().enumerate() {
        if let Some(parent) = bone.parent
            && parent >= index
        {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll bone parent index must be < bone index",
            ));
        }
        if !bone
            .local_offset
            .iter()
            .all(|component| component.is_finite())
        {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll bone local_offset components must be finite",
            ));
        }
        if !bone
            .half_extents
            .iter()
            .all(|component| component.is_finite() && *component > 0.0)
        {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll bone half_extents must be finite and > 0",
            ));
        }
        if !bone.mass.is_finite() || bone.mass <= 0.0 {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll bone mass must be finite and > 0",
            ));
        }
        // Density from the requested mass (volume = 8*hx*hy*hz);
        // extreme specs overflow to a non-finite density and are
        // rejected here (mirrors `spawn_vehicle`).
        let volume = 8.0 * bone.half_extents[0] * bone.half_extents[1] * bone.half_extents[2];
        let density = bone.mass / volume;
        if !density.is_finite() || density <= 0.0 {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll bone mass / volume density must be finite and > 0",
            ));
        }
    }
    let rotation = dabi_math::Quat::from_xyzw(quat[0], quat[1], quat[2], quat[3]);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(spec.bones.len());
    for (index, bone) in spec.bones.iter().enumerate() {
        let position = if index == 0 {
            spec.root_position
        } else {
            // Exactly one root exists and bone 0's parent must be
            // `None` (a `Some(parent)` there fails `parent < 0`
            // above), so every later bone names a parent here.
            let parent = bone.parent.ok_or(PhysicsError::InvalidDesc(
                "ragdoll must have exactly one root bone (parent None)",
            ))?;
            let parent_position =
                positions
                    .get(parent)
                    .copied()
                    .ok_or(PhysicsError::InvalidDesc(
                        "ragdoll bone parent index must be < bone index",
                    ))?;
            let offset = rotation
                * dabi_math::Vec3::new(
                    bone.local_offset[0],
                    bone.local_offset[1],
                    bone.local_offset[2],
                );
            let offset = offset.to_array();
            [
                parent_position[0] + offset[0],
                parent_position[1] + offset[1],
                parent_position[2] + offset[2],
            ]
        };
        if !position.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidDesc(
                "ragdoll bone world position must be finite",
            ));
        }
        positions.push(position);
    }
    Ok((quat, positions))
}

/// Validate a [`BodyDesc`], returning its normalized quaternion.
fn validate_desc(desc: &BodyDesc) -> Result<[f32; 4], PhysicsError> {
    if !desc.position.iter().all(|component| component.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "position components must be finite",
        ));
    }
    let quat = normalized_quat(desc.rotation_xyzw)?;
    if !desc
        .linear_velocity
        .iter()
        .all(|component| component.is_finite())
    {
        return Err(PhysicsError::InvalidDesc(
            "linear_velocity components must be finite",
        ));
    }
    if !desc.gravity_scale.is_finite() {
        return Err(PhysicsError::InvalidDesc("gravity_scale must be finite"));
    }
    match desc.shape {
        ColliderShape::Cuboid { half_extents } => {
            if !half_extents
                .iter()
                .all(|component| component.is_finite() && *component > 0.0)
            {
                return Err(PhysicsError::InvalidDesc(
                    "cuboid half_extents must be finite and > 0",
                ));
            }
        }
        ColliderShape::Ball { radius } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(PhysicsError::InvalidDesc(
                    "ball radius must be finite and > 0",
                ));
            }
        }
    }
    Ok(quat)
}
