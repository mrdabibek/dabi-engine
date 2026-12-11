//! Dabi Engine physics facade (Tier 3): Rapier 0.36.1 behind own types.
//!
//! First slice per ADR-0009 (`docs/adr/0009-physics-rapier.md`, ACCEPTED):
//! rigid bodies with one cuboid or ball collider each, fixed stepping at
//! [`FIXED_DT`], and one-way synchronization of dynamic poses into ECS
//! `Transform3` components. No `rapier3d`/`parry3d`/`nalgebra`/`glamx`
//! type appears in any public signature of this crate; the only public
//! math types are those of `dabi_math` (glam 0.34) inside
//! [`Transform3`]-based ECS sync, and Rapier's internal glam 0.33 types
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
//! # Limitations (slice 1)
//!
//! No joints, character controller, vehicles, sensors/events, queries,
//! kinematic bodies, 2D world, debug rendering, or snapshot/serialization
//! yet — each arrives as its own slice with its own probe (ADR-0009).
//! One collider per body; `BodyId`s are sequential and never reused
//! within a world. Third-party licenses (Apache-2.0 chain pulled by
//! Rapier) are recorded in `NOTICE.md` next to this crate's manifest.

#![forbid(unsafe_code)]

use rapier3d::prelude::{
    CCDSolver, ColliderBuilder, ColliderSet, DefaultBroadPhase, ImpulseJointSet,
    IntegrationParameters, IslandManager, MultibodyJointSet, NarrowPhase, PhysicsPipeline, Pose,
    RigidBody, RigidBodyBuilder, RigidBodyHandle, RigidBodySet, Rotation, SoftBodySet, Vector,
};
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

    /// Remove a body and its collider from the world. The id is never
    /// reused; later operations on it return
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
        if entry.ccd {
            self.ccd_body_count = self.ccd_body_count.saturating_sub(1);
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

/// Validate a [`BodyDesc`], returning its normalized quaternion.
/// Normalization scales by the largest component first so huge (but
/// finite) quaternions cannot overflow the length computation.
fn validate_desc(desc: &BodyDesc) -> Result<[f32; 4], PhysicsError> {
    if !desc.position.iter().all(|component| component.is_finite()) {
        return Err(PhysicsError::InvalidDesc(
            "position components must be finite",
        ));
    }
    if !desc
        .rotation_xyzw
        .iter()
        .all(|component| component.is_finite())
    {
        return Err(PhysicsError::InvalidDesc(
            "rotation_xyzw components must be finite",
        ));
    }
    let max_component = desc
        .rotation_xyzw
        .iter()
        .fold(0.0_f32, |acc, component| acc.max(component.abs()));
    if max_component == 0.0 {
        return Err(PhysicsError::InvalidDesc(
            "rotation_xyzw must be a non-zero quaternion",
        ));
    }
    let scaled = [
        desc.rotation_xyzw[0] / max_component,
        desc.rotation_xyzw[1] / max_component,
        desc.rotation_xyzw[2] / max_component,
        desc.rotation_xyzw[3] / max_component,
    ];
    let norm = (scaled[0] * scaled[0]
        + scaled[1] * scaled[1]
        + scaled[2] * scaled[2]
        + scaled[3] * scaled[3])
        .sqrt();
    let quat = [
        scaled[0] / norm,
        scaled[1] / norm,
        scaled[2] / norm,
        scaled[3] / norm,
    ];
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
