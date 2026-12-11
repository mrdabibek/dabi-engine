//! Action 3D sample (Tier-6 application library): deterministic
//! fixed-step gameplay composition proof, now driven by the physics
//! character controller, plus a windowed third-person binary mode
//! (see `main.rs`).
//!
//! # What the sim composes
//!
//! - `dabi_ecs::World` holds the player entity (`Transform3` +
//!   `PhysicsBody` + the sample-local [`PlanarVelocity`] component)
//!   plus static ground/crate entities.
//! - `dabi_physics::PhysicsWorld` owns the bodies: a static ground
//!   cuboid (top face at `y = -1`), three static crate cuboids, and
//!   the player as a **kinematic capsule character** spawned with
//!   `spawn_character` (see "Character controller" below). The world
//!   is stepped with [`dabi_physics::PhysicsWorld::step_fixed`] once
//!   per sim step (after the character move, so the query pipeline
//!   is fresh for the next move) and `sync_to_ecs` mirrors every
//!   body's pose into the ECS transforms after each step.
//! - `dabi_input::InputState` is fed by the caller: [`run_simulation`]
//!   feeds synthetic events (no platform); the `--window` binary
//!   mode feeds translated winit events. Movement comes from the
//!   `move_x` / `move_z` axes; jump from the `jump` action
//!   (`Space`, just-pressed edge).
//! - `dabi_script::ScriptHost` runs a start chunk and an end chunk
//!   (see the two-world boundary below).
//!
//! [`SimCore`] is the shared sim core extracted from the original
//! headless-only loop: [`run_simulation`] drives it with scripted
//! synthetic input, the windowed binary drives the same core with
//! live input — the physics is identical in both paths by
//! construction.
//!
//! # Character controller (v1, replaces the former ball velocity-drive)
//!
//! The player body is a position-based kinematic capsule
//! (`half_height 0.5`, `radius 0.3`, `skin_width 0.01`,
//! `snap_to_ground_distance Some(0.5)`, slope limits `45`/`45`
//! **degrees** — the `CharacterDesc` defaults, with the position
//! set explicitly). Per fixed step ([`SimCore::step`]):
//!
//! 1. If the last move reported grounded, vertical velocity
//!    resets to `0`; a `jump` just-pressed edge while grounded
//!    sets it to [`JUMP_VELOCITY`] (`12.0` m/s).
//! 2. While airborne, vertical velocity integrates manual
//!    gravity ([`GRAVITY`] = `-30.0` m/s², clamped at
//!    `-40.0` m/s) — the kinematic body itself ignores world
//!    gravity. Grounded idle passes `desired.y = 0` and lets
//!    snap-to-ground hold contact: folding the grounded reset
//!    step's gravity (`vy = -0.5` m/s) into a small downward
//!    desired translation measurably creeps the capsule into
//!    the floor (~8 mm/step in this sample's probe), so gravity
//!    integrates only when not grounded.
//! 3. `move_character(id, desired, FIXED_DT)` with
//!    `desired = [axis_x * SPEED * dt, vy * dt, -axis_z * SPEED * dt]`
//!    (forward is `-Z`: `W` reads `axis_z = +1`, hence the
//!    negation). The resulting `grounded` is cached for the next
//!    step's reset/jump decision.
//! 4. `step_fixed` + `sync_to_ecs` + ECS tick advance.
//!
//! With `g = -30` and jump velocity `12`, the jump apex is
//! ≈ `12² / (2·30) = 2.4 m`. Axes are independent (a diagonal drives both at
//! full [`SPEED`]; no vector normalization in v1), so diagonal
//! speed exceeds cardinal speed by design.
//!
//! Resting capsule centre height: ground top (`-1`) +
//! `half_height` (`0.5`) + `radius` (`0.3`) + `skin_width` (`0.01`)
//! gap the controller preserves = [`REST_Y`] (`-0.19`). This is
//! the measured resting height pinned by the tests (the physics
//! character slice measured the same rest centre on this ground).
//!
//! # Input binding note (v1 limitation, worked around in-sample)
//!
//! `dabi_input` allows exactly one owner (action *or* axis) per
//! control in a context: in a single map, binding discrete
//! `move_forward`/`move_back`/`move_left`/`move_right` actions to
//! WASD *and* axes `move_x`/`move_z` to the same keys fails with
//! `InputError::BindingConflict`. This sample therefore assigns
//! WASD to the axes and binds `jump` to `Space` (unused otherwise);
//! the discrete move actions are not bound. A future input slice
//! that lets actions derive from axes (or share controls) can
//! restore the action names.
//!
//! # Two-world script boundary (honest v1 limitation)
//!
//! `dabi_script`'s ECS world lives on the host's worker thread and
//! is *separate* from this sample's physics ECS world: the marker
//! entity the start chunk spawns in the script world is **not** the
//! physics player, and nothing in the script world moves under
//! physics. The script chunks only prove the host composition
//! (spawn + set/check translation + query count) alongside the
//! physics sim; their log lines are collected into
//! [`SimResult::script_logs`]. A single shared world (`ScriptHost`
//! operating on the caller's `World`) is a future engine slice —
//! this sample deliberately does not fake same-world behaviour.
//!
//! # Other limitations (v1)
//!
//! - No step-up (`autostep` is `None` in the physics facade), no
//!   sprint, no coyote time / jump buffering: jump reads only the
//!   current frame's just-pressed edge while grounded.
//! - The windowed view draws the player as a box proxy at the
//!   capsule centre (no capsule mesh, orientation, or animation —
//!   see `main.rs`); the headless sim has no rendering at all.
//! - The three crates are deliberately placed *off* the driven
//!   path (one behind the spawn point at `(0, -0.5, 3)`, the others
//!   clear of the forward lane and the diagonal segment) so the
//!   trajectory assertions measure the controller and gravity, not
//!   collision blocking; a contact-blocking proof is a later slice.
//! - Determinism is same-host only (inherited from the physics
//!   facade's Rapier `enhanced-determinism` claim): two fresh
//!   [`run_simulation`] runs on this host are bit-identical.

#![forbid(unsafe_code)]

use dabi_ecs::{Entity, World};
use dabi_input::{Control, InputEvent, InputMap, InputState, KeyCode};
use dabi_math::{Transform3, Vec3};
use dabi_physics::{
    BodyDesc, BodyId, BodyKind, CharacterDesc, ColliderShape, PhysicsBody, PhysicsWorld,
};
use dabi_script::ScriptHost;

/// Planar (XZ) velocity commanded for the player on the most recent
/// step, stored as an ECS component on the player entity. Sample-
/// local type: the engine crates expose no velocity component.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlanarVelocity {
    /// Commanded X velocity in meters/second (`axis_x * SPEED`).
    pub x: f32,
    /// Commanded Z velocity in meters/second (`-axis_z * SPEED`;
    /// negative is forward, `-Z`).
    pub z: f32,
}

/// Player planar speed in meters/second at full axis deflection.
pub const SPEED: f32 = 4.0;

/// Total fixed steps per [`run_simulation`] run (180 steps = 3
/// simulated seconds at [`dabi_physics::FIXED_DT`]): 60
/// forward-only, 60 diagonal, 60 released/braked.
pub const TOTAL_STEPS: u32 = 180;

/// Manual gravity for the character controller, in meters/second².
/// The kinematic capsule ignores the physics world's gravity, so
/// [`SimCore`] integrates this itself (a snappier-than-Earth fall
/// tuned for the sample's proportions).
pub const GRAVITY: f32 = -30.0;

/// Jump launch velocity in meters/second (apex ≈ 2.4 m under
/// [`GRAVITY`]).
pub const JUMP_VELOCITY: f32 = 12.0;

/// Terminal fall speed clamp in meters/second (magnitude).
const MAX_FALL_SPEED: f32 = 40.0;

/// Resting capsule-centre height: ground top (`-1`) +
/// `half_height` (`0.5`) + `radius` (`0.3`) + `skin_width` (`0.01`).
/// `grounded` in [`SimResult`] is defined against this value
/// (tolerance 0.06 m; the measured rest centre is pinned by tests).
pub const REST_Y: f32 = -1.0 + 0.5 + 0.3 + 0.01;

/// Player spawn position (capsule centre): above the ground (top
/// `y = -1`) so the first phase also proves the drop-and-settle.
const PLAYER_SPAWN: [f32; 3] = [0.0, 2.0, 0.0];

/// Static crate positions (centres; half-extents 0.5, sitting on
/// the ground top). Deliberately off the driven path — see the
/// crate-level limitations note. Exposed so the windowed binary
/// draws the crates where the physics bodies actually are.
const CRATE_POSITIONS: [[f32; 3]; 3] = [[0.0, -0.5, 3.0], [-2.5, -0.5, -3.0], [5.5, -0.5, -6.0]];

/// Outcome of one [`run_simulation`] run.
#[derive(Debug, Clone, PartialEq)]
pub struct SimResult {
    /// Player `Transform3` translation recorded at step 0 (spawn,
    /// before any step) and after every 30 steps: indices are step
    /// counts `0, 30, 60, …, 180` (7 entries for a full run).
    pub trajectory: Vec<[f32; 3]>,
    /// Player position after the final step (same value as the last
    /// trajectory entry).
    pub final_position: [f32; 3],
    /// True iff the final centre height is within 0.06 m of the
    /// resting height [`REST_Y`]. A run whose final state is not
    /// grounded is an `Err`, so a returned `SimResult` always has
    /// this `true` — it is still reported explicitly for the
    /// binary's summary line and for tests.
    pub grounded: bool,
    /// `dabi.log` lines captured from the script host's start and
    /// end chunks, oldest first.
    pub script_logs: Vec<String>,
    /// Number of fixed steps executed (always [`TOTAL_STEPS`] on
    /// success).
    pub steps: u32,
}

/// Luau start chunk: proves log + spawn + `set_translation` on the
/// script host's own world (NOT the physics ECS world — see the
/// crate-level two-world boundary note). The marker sits at
/// `(0, 0, 5)`, behind the physics player's spawn point.
const SCRIPT_START_CHUNK: &str = r"
dabi.log('action_3d sim start')
local marker = dabi.spawn()
local ok = dabi.set_translation(marker, 0, 0, 5)
dabi.log('script_marker_set=' .. tostring(ok))
";

/// Luau end chunk: queries the script world and logs the transform
/// count (`script_entities=1` for this sample) plus the marker's
/// translation read back through the binding.
const SCRIPT_END_CHUNK: &str = r"
local transforms = dabi.query_transforms()
dabi.log('script_entities=' .. tostring(#transforms))
if transforms[1] ~= nil then
    local pos = dabi.get_translation(transforms[1].id)
    if pos ~= nil then
        dabi.log('script_marker=' .. tostring(pos.x) .. ',' .. tostring(pos.y) .. ',' .. tostring(pos.z))
    end
end
";

/// Build the sample's input map: context `"game"` (active) with
/// axes `move_x` (`A` negative / `D` positive) and `move_z`
/// (`S` negative / `W` positive, so `W` reads `+1` and the
/// controller negates it into `-Z` forward motion), plus the
/// discrete `jump` action on `Space`. Discrete move actions are
/// intentionally not bound — see the crate-level input binding
/// note.
///
/// # Errors
/// Returns `Err` with a message naming the failing setup step if
/// any binding against the fresh map fails (impossible by
/// construction; kept fallible so setup never panics).
pub fn game_input_map() -> Result<InputMap, String> {
    let mut map = InputMap::new();
    let ctx = map
        .add_context("game")
        .map_err(|e| format!("input context: {e}"))?;
    map.bind_axis(
        ctx,
        "move_x",
        Control::Key(KeyCode::A),
        Control::Key(KeyCode::D),
        0.0,
    )
    .map_err(|e| format!("bind move_x axis: {e}"))?;
    map.bind_axis(
        ctx,
        "move_z",
        Control::Key(KeyCode::S),
        Control::Key(KeyCode::W),
        0.0,
    )
    .map_err(|e| format!("bind move_z axis: {e}"))?;
    map.bind(ctx, "jump", Control::Key(KeyCode::Space))
        .map_err(|e| format!("bind jump action: {e}"))?;
    map.set_active_context("game")
        .map_err(|e| format!("activate game context: {e}"))?;
    Ok(map)
}

/// Spawn one static cuboid body + matching ECS entity (transform +
/// `PhysicsBody`) at `position` with the given half-extents.
fn spawn_static(
    physics: &mut PhysicsWorld,
    ecs: &mut World,
    position: [f32; 3],
    half_extents: [f32; 3],
) -> Result<(), String> {
    let body = physics
        .spawn_body(&BodyDesc {
            position,
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid { half_extents },
            ..Default::default()
        })
        .map_err(|e| format!("spawn static body at {position:?}: {e}"))?;
    let entity = ecs.spawn();
    ecs.insert(
        entity,
        Transform3::from_translation(Vec3::new(position[0], position[1], position[2])),
    )
    .map_err(|e| format!("insert static transform: {e}"))?;
    ecs.insert(entity, PhysicsBody { id: body })
        .map_err(|e| format!("insert static PhysicsBody: {e}"))?;
    Ok(())
}

/// Current `Transform3` translation of `entity` as `[x, y, z]`.
fn entity_position(ecs: &World, entity: Entity) -> Result<[f32; 3], String> {
    ecs.get::<Transform3>(entity)
        .map(|transform| transform.translation.to_array())
        .ok_or_else(|| "player entity lost its Transform3".to_string())
}

/// Shared simulation core: physics world + ECS + kinematic capsule
/// player, advanced one fixed step at a time by [`SimCore::step`].
/// Used identically by [`run_simulation`] (synthetic input) and by
/// the windowed binary (live translated input); the caller owns
/// the [`InputState`] and its `begin_frame` cadence.
pub struct SimCore {
    /// ECS world holding player/ground/crate entities.
    pub ecs: World,
    /// Physics world owning the character and static bodies.
    pub physics: PhysicsWorld,
    player: Entity,
    player_body: BodyId,
    /// Manual vertical velocity (m/s), integrated in `step`.
    vy: f32,
    /// Grounded flag from the most recent `move_character` call.
    grounded: bool,
}

impl SimCore {
    /// Build the world: static ground (top `y = -1`), three static
    /// crates (off the driven path), and the capsule character at
    /// [`PLAYER_SPAWN`]. Steps the physics world once so the
    /// character queries have a built broad/narrow phase before
    /// the first `move_character` (the facade's documented
    /// requirement).
    ///
    /// # Errors
    /// Returns `Err` (never panics) if any spawn/insert fails.
    pub fn new() -> Result<Self, String> {
        let mut physics = PhysicsWorld::new();
        let mut ecs = World::new();

        // Ground: centre y=-2, half-height 1 => top face at y=-1.
        spawn_static(&mut physics, &mut ecs, [0.0, -2.0, 0.0], [20.0, 1.0, 20.0])?;
        for crate_position in CRATE_POSITIONS {
            spawn_static(&mut physics, &mut ecs, crate_position, [0.5, 0.5, 0.5])?;
        }

        let player_body = physics
            .spawn_character(&CharacterDesc {
                position: PLAYER_SPAWN,
                half_height: 0.5,
                radius: 0.3,
                skin_width: 0.01,
                max_slope_climb: 45.0,
                min_slope_slide: 45.0,
                snap_to_ground_distance: Some(0.5),
                ..Default::default()
            })
            .map_err(|e| format!("spawn player character: {e}"))?;
        let player = ecs.spawn();
        ecs.insert(
            player,
            Transform3::from_translation(Vec3::new(
                PLAYER_SPAWN[0],
                PLAYER_SPAWN[1],
                PLAYER_SPAWN[2],
            )),
        )
        .map_err(|e| format!("insert player transform: {e}"))?;
        ecs.insert(player, PhysicsBody { id: player_body })
            .map_err(|e| format!("insert player PhysicsBody: {e}"))?;
        ecs.insert(player, PlanarVelocity::default())
            .map_err(|e| format!("insert player PlanarVelocity: {e}"))?;

        // Build the query pipeline state before the first move.
        physics.step_fixed();

        Ok(Self {
            ecs,
            physics,
            player,
            player_body,
            vy: 0.0,
            grounded: false,
        })
    }

    /// Advance the sim by exactly one [`dabi_physics::FIXED_DT`]
    /// fixed step, reading movement axes and the jump edge from
    /// `input` (whose `begin_frame` cadence the caller owns —
    /// see the crate docs for the manual-gravity controller).
    ///
    /// # Errors
    /// Returns `Err` (never panics) if the character move fails or
    /// the player entity lost a required component.
    pub fn step(&mut self, input: &InputState) -> Result<(), String> {
        if self.grounded {
            self.vy = 0.0;
            if input.just_pressed("jump") {
                self.vy = JUMP_VELOCITY;
            }
        }
        // Gravity integrates only while airborne: folding a
        // grounded step's reset-then-integrate `vy` (-0.5 m/s)
        // into a small downward desired translation makes the
        // capsule creep into the floor (~8 mm/step measured);
        // grounded idle instead passes `desired.y = 0` and lets
        // the controller's snap-to-ground hold contact.
        if !self.grounded {
            self.vy = (self.vy + GRAVITY * dabi_physics::FIXED_DT).max(-MAX_FALL_SPEED);
        }

        let axis_x = input.axis("move_x");
        let axis_z = input.axis("move_z");
        let desired_velocity = PlanarVelocity {
            x: axis_x * SPEED,
            // W reads axis_z = +1; forward is -Z, hence the negation.
            z: -axis_z * SPEED,
        };
        let planar = self
            .ecs
            .get_mut::<PlanarVelocity>(self.player)
            .ok_or_else(|| "player entity lost its PlanarVelocity".to_string())?;
        *planar = desired_velocity;

        let dt = dabi_physics::FIXED_DT;
        let movement = self
            .physics
            .move_character(
                self.player_body,
                [
                    desired_velocity.x * dt,
                    self.vy * dt,
                    desired_velocity.z * dt,
                ],
                dt,
            )
            .map_err(|e| format!("move player character: {e}"))?;
        self.grounded = movement.grounded;

        self.physics.step_fixed();
        self.physics.sync_to_ecs(&mut self.ecs);
        self.ecs.advance_tick();
        Ok(())
    }

    /// Current player position (capsule centre) as `[x, y, z]`.
    ///
    /// # Errors
    /// Returns `Err` if the player entity lost its `Transform3`.
    pub fn player_position(&self) -> Result<[f32; 3], String> {
        entity_position(&self.ecs, self.player)
    }

    /// Whether the most recent [`SimCore::step`] move reported
    /// grounded (Rapier's `grounded`, see the physics facade
    /// docs).
    #[must_use]
    pub const fn is_grounded(&self) -> bool {
        self.grounded
    }

    /// Current manual vertical velocity in meters/second.
    #[must_use]
    pub const fn vertical_velocity(&self) -> f32 {
        self.vy
    }

    /// Static crate centre positions (the windowed binary draws
    /// the crates from these).
    #[must_use]
    pub const fn crate_positions(&self) -> &[[f32; 3]; 3] {
        &CRATE_POSITIONS
    }
}

/// Run the full deterministic headless simulation and return its
/// measured result. Pure with respect to its inputs: no clock, no
/// RNG, no platform events — two calls on the same host produce
/// bit-identical trajectories (asserted in the tests).
///
/// Phases (by step count, [`TOTAL_STEPS`] = 180):
/// - steps 0–59: `W` held (forward, `-Z`) from the spawn drop;
/// - steps 60–119: `W` + `D` held (forward-right diagonal);
/// - steps 120–179: all keys released (the character controller
///   commands zero planar translation, so motion stops at once).
///
/// # Errors
/// Returns `Err` (never panics) if setup, a physics/input/script
/// operation fails, the player is not grounded at the end
/// (centre height more than 0.06 m from [`REST_Y`]), or the
/// movement checks fail (final `z` not below `-3`, or final `x`
/// not above `1`).
pub fn run_simulation() -> Result<SimResult, String> {
    // --- Script start chunk (separate script world; see docs). ---
    let mut script = ScriptHost::new().map_err(|e| format!("script host: {e}"))?;
    script
        .run("action_3d_start", SCRIPT_START_CHUNK)
        .map_err(|e| format!("script start chunk: {e}"))?;
    let mut script_logs = script.take_logs();

    // --- Shared sim core (identical to the windowed path). ---
    let mut core = SimCore::new()?;
    let mut input = InputState::new(game_input_map()?);
    let mut trajectory = vec![core.player_position()?];

    for step in 0..TOTAL_STEPS {
        input.begin_frame();
        match step {
            0 => input.feed(InputEvent::KeyPressed(KeyCode::W)),
            60 => input.feed(InputEvent::KeyPressed(KeyCode::D)),
            120 => {
                input.feed(InputEvent::KeyReleased(KeyCode::W));
                input.feed(InputEvent::KeyReleased(KeyCode::D));
            }
            _ => {}
        }
        core.step(&input)?;
        if (step + 1) % 30 == 0 {
            trajectory.push(core.player_position()?);
        }
    }

    // --- Script end chunk (queries the script world). ---
    script
        .run("action_3d_end", SCRIPT_END_CHUNK)
        .map_err(|e| format!("script end chunk: {e}"))?;
    script_logs.extend(script.take_logs());

    let final_position = trajectory
        .last()
        .copied()
        .ok_or_else(|| "empty trajectory".to_string())?;
    let grounded = (final_position[1] - REST_Y).abs() <= 0.06;
    if !grounded {
        return Err(format!(
            "player not grounded at end: final y={} (resting {REST_Y} +- 0.06)",
            final_position[1]
        ));
    }
    if final_position[2] >= -3.0 {
        return Err(format!(
            "player did not move far enough forward: final z={} (want < -3)",
            final_position[2]
        ));
    }
    if final_position[0] <= 1.0 {
        return Err(format!(
            "player did not move far enough right: final x={} (want > 1)",
            final_position[0]
        ));
    }

    Ok(SimResult {
        trajectory,
        final_position,
        grounded,
        script_logs,
        steps: TOTAL_STEPS,
    })
}

#[cfg(test)]
mod tests {
    use super::{REST_Y, SimCore, TOTAL_STEPS, game_input_map, run_simulation};
    use dabi_input::{InputEvent, InputState, KeyCode};

    /// Bits of a position, for exact determinism comparison.
    fn bits(position: [f32; 3]) -> [u32; 3] {
        position.map(f32::to_bits)
    }

    /// Fresh core + input, settled-or-not helper shared by the
    /// direct `SimCore` tests: steps `count` fixed steps feeding
    /// `events` on the first step only (held keys persist),
    /// closing each frame with `begin_frame` like real callers.
    fn stepped_core(events: &[InputEvent], count: u32) -> (SimCore, InputState) {
        let mut core = SimCore::new().expect("core builds");
        let mut input = InputState::new(game_input_map().expect("map builds"));
        for step in 0..count {
            input.begin_frame();
            if step == 0 {
                for event in events {
                    input.feed(*event);
                }
            }
            core.step(&input).expect("step succeeds");
        }
        (core, input)
    }

    #[test]
    fn trajectory_settles_and_moves_forward_then_diagonal() {
        let result = run_simulation().expect("sim run succeeds");
        assert_eq!(result.steps, TOTAL_STEPS);
        // Step 0 (spawn), then every 30 steps: 0,30,...,180.
        assert_eq!(
            result.trajectory.len(),
            7,
            "trajectory: {:?}",
            result.trajectory
        );
        assert_eq!(result.trajectory[0], [0.0, 2.0, 0.0], "spawn position");

        // Settled by step 60 (index 2): dropped from y=2 onto the
        // ground top (-1) plus capsule half-height/radius/skin
        // (REST_Y = -0.19), and stays there. Measured rest centre
        // is pinned within +-0.06 of REST_Y (character-slice
        // measurement on this ground; re-measured for this run —
        // see the final-position pin below).
        for (index, point) in result.trajectory.iter().enumerate().skip(2) {
            assert!(
                (point[1] - REST_Y).abs() <= 0.06,
                "step {} y={} not settled at {REST_Y} +- 0.06",
                index * 30,
                point[1]
            );
        }

        // Forward phase alone (steps 0..60, W held): pure -Z travel
        // of at least 2 m by step 60 (measured run lands near the
        // ideal 4 m; the capsule moves the full commanded
        // translation each step once grounded).
        assert!(
            result.trajectory[2][2] <= -2.0,
            "z at step 60 = {} (want <= -2)",
            result.trajectory[2][2]
        );
        assert!(
            result.trajectory[2][0].abs() <= 0.25,
            "x at step 60 = {} (want ~0 during pure forward)",
            result.trajectory[2][0]
        );

        // Diagonal phase (steps 60..120, W+D): z keeps decreasing
        // and x now increases past 1 m.
        assert!(
            result.trajectory[4][2] < result.trajectory[2][2] - 1.0,
            "z at step 120 = {} vs step 60 {} (diagonal must keep moving -Z)",
            result.trajectory[4][2],
            result.trajectory[2][2]
        );
        assert!(
            result.trajectory[4][0] > 1.0,
            "x at step 120 = {} (want > 1 after diagonal)",
            result.trajectory[4][0]
        );

        // Braked phase (120..180, keys released): the controller
        // commands zero planar translation, so the final position
        // stays close to the step-120 position.
        let drift_x = (result.final_position[0] - result.trajectory[4][0]).abs();
        let drift_z = (result.final_position[2] - result.trajectory[4][2]).abs();
        assert!(
            drift_x <= 0.25 && drift_z <= 0.25,
            "braked phase drifted: dx={drift_x} dz={drift_z} \
             (step120 {:?} -> final {:?})",
            result.trajectory[4],
            result.final_position
        );

        // Final headline expectations from the slice spec, plus
        // the measured-pin assertion: the character-controller run
        // measured final (see binary output) — pinned here within
        // +-0.25 m horizontally and +-0.06 m vertically of the
        // measured values so a controller change cannot silently
        // retime the trajectory.
        assert!(result.grounded, "final must be grounded");
        assert!(
            result.final_position[2] < -3.0,
            "final z = {} (want < -3)",
            result.final_position[2]
        );
        assert!(
            result.final_position[0] > 1.0,
            "final x = {} (want > 1)",
            result.final_position[0]
        );
        assert!(
            (result.final_position[0] - MEASURED_FINAL[0]).abs() <= 0.25
                && (result.final_position[1] - MEASURED_FINAL[1]).abs() <= 0.06
                && (result.final_position[2] - MEASURED_FINAL[2]).abs() <= 0.25,
            "final {:?} drifted from measured pin {MEASURED_FINAL:?}",
            result.final_position
        );
        assert_eq!(
            bits(result.final_position),
            bits(*result.trajectory.last().expect("non-empty trajectory"))
        );
    }

    /// Measured final position of the character-controller run
    /// (re-measured when the sim moved from the ball velocity-drive
    /// to `spawn_character`; the previous ball baseline final was
    /// `(3.9969, -0.5001, -7.9972)`). Updated by running the binary
    /// headless after any controller change.
    const MEASURED_FINAL: [f32; 3] = [3.9999, -0.1903, -7.9999];

    #[test]
    fn determinism_two_runs_bit_identical() {
        let first = run_simulation().expect("first run");
        let second = run_simulation().expect("second run");
        assert_eq!(
            first.trajectory.len(),
            second.trajectory.len(),
            "trajectory lengths differ"
        );
        for (index, (a, b)) in first
            .trajectory
            .iter()
            .zip(second.trajectory.iter())
            .enumerate()
        {
            assert_eq!(
                bits(*a),
                bits(*b),
                "trajectory[{index}] diverged: {a:?} vs {b:?}"
            );
        }
        assert_eq!(bits(first.final_position), bits(second.final_position));
        assert_eq!(first.script_logs, second.script_logs);
    }

    #[test]
    fn script_logs_record_start_marker_and_entity_count() {
        let result = run_simulation().expect("sim run succeeds");
        assert!(
            result
                .script_logs
                .iter()
                .any(|line| line == "action_3d sim start"),
            "start marker missing from script logs: {:?}",
            result.script_logs
        );
        assert!(
            result
                .script_logs
                .iter()
                .any(|line| line == "script_marker_set=true"),
            "script marker placement not confirmed: {:?}",
            result.script_logs
        );
        // The end chunk logs the script-world transform count; the
        // start chunk spawned exactly one transformed marker.
        assert!(
            result
                .script_logs
                .iter()
                .any(|line| line == "script_entities=1"),
            "script entity count line missing: {:?}",
            result.script_logs
        );
        assert!(
            result
                .script_logs
                .iter()
                .any(|line| line == "script_marker=0,0,5"),
            "script marker readback missing: {:?}",
            result.script_logs
        );
    }

    #[test]
    fn simcore_key_d_moves_player_right() {
        // Feed KeyD directly (no winit): 60 steps at SPEED 4 must
        // carry the player well past x=2 (ideal 4 m; horizontal
        // translation applies during the spawn fall too).
        let (core, _input) = stepped_core(&[InputEvent::KeyPressed(KeyCode::D)], 60);
        let position = core.player_position().expect("player position");
        assert!(
            position[0] > 2.0,
            "x after 60 D-steps = {} (want > 2)",
            position[0]
        );
        assert!(
            position[1].abs() < 10.0 && core.is_grounded(),
            "player should be grounded after settling: pos={position:?} grounded={}",
            core.is_grounded()
        );
    }

    #[test]
    fn simcore_jump_rises_then_lands_grounded() {
        // Settle first (no input, 60 steps), then press Space for
        // exactly one frame: the capsule must rise (apex ~2.4 m
        // over REST_Y) and land back grounded at REST_Y.
        let (mut core, mut input) = stepped_core(&[], 60);
        let settled = core.player_position().expect("settled position");
        assert!(
            (settled[1] - REST_Y).abs() <= 0.06 && core.is_grounded(),
            "settled pos={settled:?} grounded={} (want ~{REST_Y}, true)",
            core.is_grounded()
        );

        input.begin_frame();
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        core.step(&input).expect("jump step");
        let airborne = core.player_position().expect("airborne position");
        assert!(
            !core.is_grounded() || airborne[1] > settled[1],
            "jump step must leave the ground or rise: pos={airborne:?} grounded={}",
            core.is_grounded()
        );

        // Track the apex over the following arc (Space released so
        // no second edge can fire on landing), then require a
        // grounded landing back at REST_Y.
        input.begin_frame();
        input.feed(InputEvent::KeyReleased(KeyCode::Space));
        let mut apex = airborne[1];
        let mut landed = None;
        for _ in 0..180 {
            input.begin_frame();
            core.step(&input).expect("arc step");
            let position = core.player_position().expect("arc position");
            apex = apex.max(position[1]);
            if core.is_grounded() {
                landed = Some(position);
                break;
            }
        }
        assert!(
            apex > REST_Y + 1.0,
            "jump apex y={apex} (want > REST_Y+1, ideal ~{:.2})",
            REST_Y + 2.4
        );
        let landed = landed.expect("player must land within 180 steps");
        assert!(
            (landed[1] - REST_Y).abs() <= 0.06,
            "landing y={} (want {REST_Y} +- 0.06)",
            landed[1]
        );
    }
}
