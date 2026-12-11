//! Action 3D sample (Tier-6 application library): headless,
//! deterministic, fixed-step gameplay composition proof.
//!
//! This slice is a *simulation composition* proof, not a playable
//! windowed game: there is no window, renderer, camera, or platform
//! loop here (a windowed third-person camera is a future slice). The
//! binary in `main.rs` runs [`run_simulation`] once, prints the
//! recorded trajectory, and exits — no clock, no RNG, no wall-time
//! dependence anywhere in the sim.
//!
//! # What the sim composes
//!
//! - `dabi_ecs::World` holds the player entity (`Transform3` +
//!   `PhysicsBody` + the sample-local [`PlanarVelocity`] component)
//!   plus static ground/crate entities.
//! - `dabi_physics::PhysicsWorld` owns the bodies: a static ground
//!   cuboid (top face at `y = -1`), three static crate cuboids, and
//!   the player as a dynamic **ball** of radius 0.5 (see limitations).
//!   After every [`dabi_physics::PhysicsWorld::step_fixed`] the
//!   sample calls `sync_to_ecs` so the ECS `Transform3` follows the
//!   physics pose, and advances the ECS tick.
//! - `dabi_input::InputState` is fed *synthetic* events by the sim
//!   script (no platform): hold `W` for steps 0–59, add `D` for the
//!   diagonal phase at steps 60–119, release everything at step 120.
//!   Velocity is derived from the `move_x` / `move_z` axes.
//! - `dabi_script::ScriptHost` runs a start chunk and an end chunk
//!   (see the two-world boundary below).
//!
//! # Velocity-drive character controller (v1)
//!
//! Each fixed step, before stepping physics, the sample reads the
//! player's current linear velocity, then sets
//! `[axis_x * SPEED, current_vy, -axis_z * SPEED]` via
//! `set_linear_velocity`. Preserving `vy` lets gravity (and a future
//! jump impulse) own the vertical axis while the sample owns the
//! planar axes outright — an arcade controller, not a force model:
//! releasing the keys stops planar motion on the very next step
//! instead of coasting on friction. The two axes are independent
//! (a diagonal drives both at full `SPEED`; there is no vector
//! normalization in v1), so diagonal speed exceeds cardinal speed
//! by design here.
//!
//! Forward is `-Z` (the engine convention): the `move_z` axis binds
//! `S` negative / `W` positive, so `vz = -axis_z * SPEED` makes `W`
//! move the player toward `-Z`.
//!
//! # Input binding note (v1 limitation, worked around in-sample)
//!
//! `dabi_input` allows exactly one owner (action *or* axis) per
//! control in a context: in a single map, binding discrete
//! `move_forward`/`move_back`/`move_left`/`move_right` actions to
//! WASD *and* axes `move_x`/`move_z` to the same keys fails with
//! `InputError::BindingConflict`. This sample therefore assigns
//! WASD to the axes, which are the authoritative movement source
//! for the velocity-drive controller, and does not also bind the
//! discrete actions. A future input slice that lets actions derive
//! from axes (or share controls) can restore the action names.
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
//! - The player is a ball proxy (radius 0.5), not a capsule
//!   character controller: no stepping-up, sliding-along-walls
//!   tuning, or ground-snapping beyond Rapier contact.
//! - No jump, sprint, camera, rendering, window, or platform input:
//!   `Space` is unbound and all input events are synthetic.
//! - The three crates are deliberately placed *off* the driven
//!   path (one behind the spawn point at `(0, -0.5, 3)`, the others
//!   clear of the forward lane and the diagonal segment) so the
//!   trajectory assertions measure the controller and gravity, not
//!   collision blocking; a contact-blocking proof is a later slice.
//! - Determinism is same-host only (inherited from the physics
//!   facade's Rapier `enhanced-determinism` claim): two fresh
//!   [`run_simulation`] runs on this host are bit-identical.

#![forbid(unsafe_code)]

use dabi_ecs::World;
use dabi_input::{Control, InputEvent, InputMap, InputState, KeyCode};
use dabi_math::{Transform3, Vec3};
use dabi_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsBody, PhysicsWorld};
use dabi_script::ScriptHost;

/// Planar (XZ) velocity commanded for the player on the most recent
/// step, stored as an ECS component on the player entity. Sample-
/// local type: the engine crates expose no velocity component, and
/// the physics facade reads/writes velocities on the body instead.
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

/// Total fixed steps per simulation run (180 steps = 3 simulated
/// seconds at [`dabi_physics::FIXED_DT`]): 60 forward-only, 60
/// diagonal, 60 released/braked.
pub const TOTAL_STEPS: u32 = 180;

/// Player ball radius in meters; also its resting centre height
/// above the ground top (`y = -1`), i.e. resting centre `y = -0.5`.
const PLAYER_RADIUS: f32 = 0.5;

/// Resting centre height of the player ball: ground top (`-1`) plus
/// radius (`0.5`). `grounded` in [`SimResult`] is defined against
/// this value.
const REST_Y: f32 = -0.5;

/// Player spawn position: above the ground (top `y = -1`) so the
/// first phase also proves the drop-and-settle under gravity.
const PLAYER_SPAWN: [f32; 3] = [0.0, 2.0, 0.0];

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
    /// True iff the final centre height is within 0.05 m of the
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
/// controller negates it into `-Z` forward motion). Discrete
/// move actions are intentionally not bound — see the crate-level
/// input binding note.
///
/// # Errors
/// Returns `Err` with a message naming the failing setup step if
/// any binding against the fresh map fails (impossible by
/// construction; kept fallible so setup never panics).
fn game_input_map() -> Result<InputMap, String> {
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
fn entity_position(ecs: &World, entity: dabi_ecs::Entity) -> Result<[f32; 3], String> {
    ecs.get::<Transform3>(entity)
        .map(|transform| transform.translation.to_array())
        .ok_or_else(|| "player entity lost its Transform3".to_string())
}

/// Run the full deterministic headless simulation and return its
/// measured result. Pure with respect to its inputs: no clock, no
/// RNG, no platform events — two calls on the same host produce
/// bit-identical trajectories (asserted in the tests).
///
/// Phases (by step count, [`TOTAL_STEPS`] = 180):
/// - steps 0–59: `W` held (forward, `-Z`) from the spawn drop;
/// - steps 60–119: `W` + `D` held (forward-right diagonal);
/// - steps 120–179: all keys released (velocity-drive brakes
///   planar motion to zero each step).
///
/// # Errors
/// Returns `Err` (never panics) if setup, a physics/input/script
/// operation fails, the player is not grounded at the end
/// (centre height more than 0.05 m from [`REST_Y`]), or the
/// movement checks fail (final `z` not below `-3`, or final `x`
/// not above `1`).
pub fn run_simulation() -> Result<SimResult, String> {
    // --- Script start chunk (separate script world; see docs). ---
    let mut script = ScriptHost::new().map_err(|e| format!("script host: {e}"))?;
    script
        .run("action_3d_start", SCRIPT_START_CHUNK)
        .map_err(|e| format!("script start chunk: {e}"))?;
    let mut script_logs = script.take_logs();

    // --- Physics world: ground + off-path crates + player ball. ---
    let mut physics = PhysicsWorld::new();
    let mut ecs = World::new();

    // Ground: centre y=-2, half-height 1 => top face at y=-1.
    spawn_static(&mut physics, &mut ecs, [0.0, -2.0, 0.0], [20.0, 1.0, 20.0])?;
    // Crates (half 0.5, centre y=-0.5 => sitting on the ground top),
    // deliberately off the driven path: one behind the spawn point,
    // one left of the forward lane, one past the diagonal's end.
    for crate_position in [[0.0, -0.5, 3.0], [-2.5, -0.5, -3.0], [5.5, -0.5, -6.0]] {
        spawn_static(&mut physics, &mut ecs, crate_position, [0.5, 0.5, 0.5])?;
    }

    let player_body = physics
        .spawn_body(&BodyDesc {
            position: PLAYER_SPAWN,
            shape: ColliderShape::Ball {
                radius: PLAYER_RADIUS,
            },
            ..Default::default()
        })
        .map_err(|e| format!("spawn player body: {e}"))?;
    let player = ecs.spawn();
    ecs.insert(
        player,
        Transform3::from_translation(Vec3::new(PLAYER_SPAWN[0], PLAYER_SPAWN[1], PLAYER_SPAWN[2])),
    )
    .map_err(|e| format!("insert player transform: {e}"))?;
    ecs.insert(player, PhysicsBody { id: player_body })
        .map_err(|e| format!("insert player PhysicsBody: {e}"))?;
    ecs.insert(player, PlanarVelocity::default())
        .map_err(|e| format!("insert player PlanarVelocity: {e}"))?;

    // --- Input: synthetic key script over 180 fixed steps. ---
    let mut input = InputState::new(game_input_map()?);
    let mut trajectory = vec![entity_position(&ecs, player)?];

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

        let axis_x = input.axis("move_x");
        let axis_z = input.axis("move_z");
        let desired = PlanarVelocity {
            x: axis_x * SPEED,
            // W reads axis_z = +1; forward is -Z, hence the negation.
            z: -axis_z * SPEED,
        };
        let planar = ecs
            .get_mut::<PlanarVelocity>(player)
            .ok_or_else(|| "player entity lost its PlanarVelocity".to_string())?;
        *planar = desired;

        // Arcade velocity drive: sample owns XZ, physics keeps vy.
        let current = physics
            .body_linear_velocity(player_body)
            .map_err(|e| format!("read player velocity: {e}"))?;
        physics
            .set_linear_velocity(player_body, [desired.x, current[1], desired.z])
            .map_err(|e| format!("set player velocity: {e}"))?;

        physics.step_fixed();
        physics.sync_to_ecs(&mut ecs);
        ecs.advance_tick();

        if (step + 1) % 30 == 0 {
            trajectory.push(entity_position(&ecs, player)?);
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
    let grounded = (final_position[1] - REST_Y).abs() <= 0.05;
    if !grounded {
        return Err(format!(
            "player not grounded at end: final y={} (resting {REST_Y} +- 0.05)",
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
    use super::{REST_Y, TOTAL_STEPS, run_simulation};

    /// Bits of a position, for exact determinism comparison.
    fn bits(position: [f32; 3]) -> [u32; 3] {
        position.map(f32::to_bits)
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
        // ground top (-1) plus radius (0.5), and stays there.
        for (index, point) in result.trajectory.iter().enumerate().skip(2) {
            assert!(
                (point[1] - REST_Y).abs() <= 0.06,
                "step {} y={} not settled at {REST_Y} +- 0.06",
                index * 30,
                point[1]
            );
        }

        // Forward phase alone (steps 0..60, W held): pure -Z travel
        // of at least 2 m by step 60 (velocity-drive; measured run
        // lands near the ideal 4 m minus early fall/rolling loss).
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

        // Braked phase (120..180, keys released): planar motion
        // stops under the velocity drive, so the final position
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

        // Final headline expectations from the slice spec.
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
        assert_eq!(
            bits(result.final_position),
            bits(*result.trajectory.last().expect("non-empty trajectory"))
        );
    }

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
}
