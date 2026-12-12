//! Integration tests for the raycast vehicle slice
//! (`PhysicsWorld::spawn_vehicle`, ADR-0009 follow-up).
//!
//! The vehicle is Rapier 0.36.1's `DynamicRayCastVehicleController`
//! behind the facade API (probe: vendored
//! `src/control/ray_cast_vehicle_controller.rs` plus upstream
//! regression tests `issue_925_wheel_rotation.rs` /
//! `issue_946_vehicle_braking_friction.rs`, which pin the
//! update-before-step loop and the per-wheel
//! steering/engine/brake fields used here). Axis convention:
//! local `-Z` forward (`engine_force > 0` drives toward `-Z` at
//! identity rotation because the per-wheel rolling direction is
//! surface-normal × axle = `+Y × +X = -Z`), `+Y` up, `+X` right.
//! Measured outcomes are recorded in each test's comment;
//! determinism claims are same-host only.

use dabi_math::{Quat, Vec3};
use dabi_physics::{
    BodyDesc, BodyKind, ColliderShape, PhysicsError, PhysicsWorld, VehicleControls, VehicleId,
    VehicleSpec,
};

fn bits3(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

fn step_n(world: &mut PhysicsWorld, steps: usize) {
    for _ in 0..steps {
        world.step_fixed();
    }
}

/// Static ground whose top face is at `y = 0` (centre `-1`,
/// half-height 1), large enough for the full-throttle run.
fn ground_desc() -> BodyDesc {
    BodyDesc {
        position: [0.0, -1.0, 0.0],
        kind: BodyKind::Static,
        shape: ColliderShape::Cuboid {
            half_extents: [100.0, 1.0, 100.0],
        },
        ..Default::default()
    }
}

fn vehicle_spec(position: [f32; 3]) -> VehicleSpec {
    VehicleSpec {
        position,
        ..Default::default()
    }
}

/// Expected settled chassis-centre height above a flat `y = 0`
/// surface for the default spec: suspension equilibrium length
/// `rest - g / (4 * stiffness)` (four wheels share the weight;
/// Rapier's spring force per wheel is
/// `stiffness * compression * mass`, clipped inverse ≈ 1 on flat
/// ground), plus wheel radius, minus the (negative) wheel-offset y:
/// `0.5 - 9.81 / 80 + 0.35 + 0.3 ~= 1.027`.
const REST_HEIGHT: f32 = 1.0274;

/// Chassis-local forward (`-Z`) and up (`+Y`) in world space,
/// derived from the chassis quaternion.
fn chassis_axes(world: &PhysicsWorld, vehicle: VehicleId) -> ([f32; 3], [f32; 3]) {
    let body = world.vehicle_body(vehicle).expect("vehicle is live");
    let rot = world.body_rotation_xyzw(body).expect("chassis is live");
    let quat = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
    let forward = quat * Vec3::new(0.0, 0.0, -1.0);
    let up = quat * Vec3::Y;
    (forward.to_array(), up.to_array())
}

fn horizontal_heading_change(a: [f32; 3], b: [f32; 3]) -> f32 {
    let project = |v: [f32; 3]| {
        let len = (v[0] * v[0] + v[2] * v[2]).sqrt();
        [v[0] / len, v[2] / len]
    };
    let pa = project(a);
    let pb = project(b);
    (pa[0] * pb[0] + pa[1] * pb[1]).clamp(-1.0, 1.0).acos()
}

fn controls(throttle: f32, steer: f32, brake: f32) -> VehicleControls {
    VehicleControls {
        throttle,
        steer,
        brake,
    }
}

/// (a) Settle: a vehicle spawned 1 m above its rest height over
/// flat ground settles at the suspension-equilibrium height with
/// negligible velocity and no sideways drift. Measured on this
/// host after 240 steps (zero controls):
/// `position = [0.0, 1.0365717, 0.0]`, `vy = -0.0613` (the
/// one-step limit cycle of pre-step suspension impulse + gravity;
/// the sampled position is bit-stable — see the parked test).
/// The assertion band is the derived `REST_HEIGHT` +- 0.15 m.
#[test]
fn vehicle_settles_at_rest_height_on_flat_ground() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let vehicle = world
        .spawn_vehicle(&vehicle_spec([0.0, REST_HEIGHT + 1.0, 0.0]))
        .expect("vehicle spawns");
    assert_eq!(world.vehicle_count(), 1);
    assert_eq!(world.body_count(), 2);
    step_n(&mut world, 240);

    let position = world.vehicle_position(vehicle).expect("vehicle is live");
    let velocity = world
        .vehicle_linear_velocity(vehicle)
        .expect("vehicle is live");
    let speed = world
        .vehicle_forward_speed(vehicle)
        .expect("vehicle is live");
    println!("vehicle settle: position={position:?} velocity={velocity:?} forward_speed={speed}");
    assert!(
        position.iter().all(|c| c.is_finite()),
        "settled position must be finite, got {position:?}"
    );
    assert!(
        (position[1] - REST_HEIGHT).abs() <= 0.15,
        "chassis centre must settle at y ~= {REST_HEIGHT} +- 0.15, got {}",
        position[1]
    );
    assert!(
        position[0].abs() < 0.05 && position[2].abs() < 0.05,
        "vehicle must not drift horizontally while settling, got {position:?}"
    );
    let velocity_mag =
        (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]).sqrt();
    assert!(
        velocity_mag < 0.3,
        "vehicle still moving after 240 settle steps, |v| = {velocity_mag}"
    );
}

/// (b) Full throttle: after settling, full throttle for 5 s drives
/// the vehicle toward its initial forward (-Z) by metres, the
/// forward speed approaches but does not exceed `max_speed`
/// (plus a small tolerance for the taper's last steps), and it
/// stays grounded near rest height. Measured on this host after
/// 300 driven steps: `z = -60.55` from `z = 0`,
/// `forward_speed = 19.446` (still tapering toward the 25 cap),
/// `y = 1.0364`.
#[test]
fn full_throttle_drives_forward_and_caps_at_max_speed() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let spec = vehicle_spec([0.0, REST_HEIGHT + 0.5, 0.0]);
    let vehicle = world.spawn_vehicle(&spec).expect("vehicle spawns");
    step_n(&mut world, 120);
    let start = world.vehicle_position(vehicle).expect("vehicle is live");

    world
        .set_vehicle_controls(vehicle, controls(1.0, 0.0, 0.0))
        .expect("controls set");
    step_n(&mut world, 300);

    let position = world.vehicle_position(vehicle).expect("vehicle is live");
    let velocity = world
        .vehicle_linear_velocity(vehicle)
        .expect("vehicle is live");
    let speed = world
        .vehicle_forward_speed(vehicle)
        .expect("vehicle is live");
    println!(
        "full throttle: start={start:?} position={position:?} velocity={velocity:?} forward_speed={speed} max_speed={}",
        spec.max_speed
    );
    assert!(
        position.iter().all(|c| c.is_finite()) && velocity.iter().all(|c| c.is_finite()),
        "driven vehicle state must stay finite, got {position:?} {velocity:?}"
    );
    assert!(
        position[2] < start[2] - 10.0,
        "full throttle must drive > 10 m toward initial forward (-Z) in 5 s, got z {} from {}",
        position[2],
        start[2]
    );
    assert!(
        speed <= spec.max_speed + 1.0,
        "forward speed {} must not exceed max_speed {} + 1.0",
        speed,
        spec.max_speed
    );
    assert!(
        speed > 0.5 * spec.max_speed,
        "after 5 s at full throttle the vehicle should be near max_speed, got {speed}"
    );
    assert!(
        (position[1] - REST_HEIGHT).abs() <= 0.4,
        "driving vehicle must stay grounded near rest height {REST_HEIGHT} +- 0.4, got {}",
        position[1]
    );
}

/// (c) Steering: throttle plus full left steer for 4 s curves the
/// path — the horizontal heading changes by a substantial angle —
/// without flipping (chassis up stays up). Measured on this host
/// after 240 steps at steer `+1`: heading change `1.007` rad
/// (unsigned short-way angle; the vehicle actually rotates ~307
/// degrees left in 4 s, so the end forward `[0.845, 0.037, -0.534]`
/// wraps past +Z), leftward yaw confirmed by early trace
/// (forward.x < 0 within 20 ticks; see the lead steer-sign probe
/// that corrected the facade sign), chassis up `y = 0.9989`.
#[test]
fn steering_curves_path_without_flipping() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let vehicle = world
        .spawn_vehicle(&vehicle_spec([0.0, REST_HEIGHT + 0.5, 0.0]))
        .expect("vehicle spawns");
    step_n(&mut world, 120);
    let start = world.vehicle_position(vehicle).expect("vehicle is live");
    let (forward_start, _) = chassis_axes(&world, vehicle);

    world
        .set_vehicle_controls(vehicle, controls(0.8, 1.0, 0.0))
        .expect("controls set");
    step_n(&mut world, 240);

    let position = world.vehicle_position(vehicle).expect("vehicle is live");
    let (forward_end, up_end) = chassis_axes(&world, vehicle);
    let heading_change = horizontal_heading_change(forward_start, forward_end);
    let displacement = ((position[0] - start[0]).powi(2) + (position[2] - start[2]).powi(2)).sqrt();
    println!(
        "steering: start={start:?} position={position:?} heading_change={heading_change} rad forward_start={forward_start:?} forward_end={forward_end:?} up_end={up_end:?}"
    );
    assert!(
        position.iter().all(|c| c.is_finite()),
        "steered vehicle position must be finite, got {position:?}"
    );
    assert!(
        displacement > 2.0,
        "steered vehicle must travel > 2 m in 4 s, got {displacement}"
    );
    assert!(
        heading_change > 0.25,
        "full steer must curve the heading by > 0.25 rad in 4 s, got {heading_change}"
    );
    assert!(
        up_end[1] > 0.7,
        "vehicle must not flip while steering, chassis up = {up_end:?}"
    );
}

/// (d) Brake: drive up to speed, then full brake (throttle off)
/// brings the vehicle to a stop within 4 s without reversing
/// through zero at speed. Measured on this host: speed
/// `13.208 -> 0.00003` m/s, minimum forward speed during braking
/// `-0.291` (small pitch-settle rollback), final
/// `y = 1.0365719` (upright at rest height).
#[test]
fn brake_brings_vehicle_to_stop() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let vehicle = world
        .spawn_vehicle(&vehicle_spec([0.0, REST_HEIGHT + 0.5, 0.0]))
        .expect("vehicle spawns");
    step_n(&mut world, 120);
    world
        .set_vehicle_controls(vehicle, controls(1.0, 0.0, 0.0))
        .expect("controls set");
    step_n(&mut world, 150);
    let speed_before = world
        .vehicle_forward_speed(vehicle)
        .expect("vehicle is live");
    assert!(
        speed_before > 3.0,
        "precondition: vehicle must be moving before braking, got speed {speed_before}"
    );

    world
        .set_vehicle_controls(vehicle, controls(0.0, 0.0, 1.0))
        .expect("controls set");
    let mut min_forward_speed = f32::INFINITY;
    for _ in 0..240 {
        world.step_fixed();
        let speed = world
            .vehicle_forward_speed(vehicle)
            .expect("vehicle is live");
        min_forward_speed = min_forward_speed.min(speed);
    }
    let position = world.vehicle_position(vehicle).expect("vehicle is live");
    let velocity = world
        .vehicle_linear_velocity(vehicle)
        .expect("vehicle is live");
    let speed_after = world
        .vehicle_forward_speed(vehicle)
        .expect("vehicle is live");
    let velocity_mag =
        (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]).sqrt();
    println!(
        "braking: speed_before={speed_before} speed_after={speed_after} min_forward_speed={min_forward_speed} |v|={velocity_mag} position={position:?}"
    );
    assert!(
        speed_after.abs() < 0.3,
        "full brake must stop the vehicle within 4 s, forward speed = {speed_after}"
    );
    assert!(
        velocity_mag < 0.3,
        "full brake must leave the vehicle stopped, |v| = {velocity_mag}"
    );
    assert!(
        min_forward_speed > -1.0,
        "braking must not push the vehicle backwards at speed, min forward speed {min_forward_speed}"
    );
}

/// (e) Zero controls: once settled, a parked vehicle does not
/// creep — horizontal (and vertical) displacement over a further
/// 3 s is millimetre-scale. Measured on this host: displacement
/// exactly `0.0` on every axis over 180 steps (the settled pose is
/// bit-stable under the per-step suspension/gravity cycle).
#[test]
fn zero_controls_vehicle_stays_parked() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let vehicle = world
        .spawn_vehicle(&vehicle_spec([0.0, REST_HEIGHT + 1.0, 0.0]))
        .expect("vehicle spawns");
    step_n(&mut world, 240);
    let parked = world.vehicle_position(vehicle).expect("vehicle is live");
    step_n(&mut world, 180);
    let position = world.vehicle_position(vehicle).expect("vehicle is live");
    let drift_x = (position[0] - parked[0]).abs();
    let drift_y = (position[1] - parked[1]).abs();
    let drift_z = (position[2] - parked[2]).abs();
    println!(
        "parked: settled={parked:?} position={position:?} drift=({drift_x}, {drift_y}, {drift_z})"
    );
    assert!(
        drift_x < 0.005 && drift_y < 0.005 && drift_z < 0.005,
        "parked vehicle must not creep more than 5 mm in 3 s, drift = ({drift_x}, {drift_y}, {drift_z})"
    );
}

/// (f) Same-host determinism: the same settle + drive + steer +
/// brake script in two fresh worlds reproduces bit-identical
/// final pose and velocity.
fn drive_script_bits() -> ([u32; 3], [u32; 3], [u32; 4]) {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let vehicle = world
        .spawn_vehicle(&vehicle_spec([0.0, REST_HEIGHT + 0.5, 0.0]))
        .expect("vehicle spawns");
    step_n(&mut world, 120);
    world
        .set_vehicle_controls(vehicle, controls(0.7, 0.4, 0.0))
        .expect("controls set");
    step_n(&mut world, 180);
    world
        .set_vehicle_controls(vehicle, controls(0.0, 0.0, 0.6))
        .expect("controls set");
    step_n(&mut world, 60);
    let body = world.vehicle_body(vehicle).expect("vehicle is live");
    (
        bits3(world.vehicle_position(vehicle).expect("vehicle is live")),
        bits3(
            world
                .vehicle_linear_velocity(vehicle)
                .expect("vehicle is live"),
        ),
        world
            .body_rotation_xyzw(body)
            .expect("chassis is live")
            .map(f32::to_bits),
    )
}

#[test]
fn vehicle_drive_script_twice_is_bit_identical() {
    let run_a = drive_script_bits();
    let run_b = drive_script_bits();
    assert_eq!(
        run_a, run_b,
        "fresh worlds with identical vehicle inputs must be bit-identical (same host)"
    );
    // Non-triviality: the scripted vehicle actually moved.
    let final_z = f32::from_bits(run_a.0[2]);
    assert!(
        final_z < -1.0,
        "drive script must move the vehicle toward -Z, final z = {final_z}"
    );
    println!("vehicle replay bits run A: {run_a:?}");
}

/// (g) Validation: invalid specs spawn nothing and return
/// `InvalidDesc`; unknown vehicle ids fail loudly on every entry
/// point (mirrors the other facade entities' validation tests).
#[test]
fn vehicle_invalid_specs_and_unknown_ids_error() {
    let mut world = PhysicsWorld::new();
    let valid = vehicle_spec([0.0, 2.0, 0.0]);

    let mut zero_mass = valid;
    zero_mass.mass = 0.0;
    let mut nan_mass = valid;
    nan_mass.mass = f32::NAN;
    let mut zero_radius = valid;
    zero_radius.wheel_radius = 0.0;
    let mut nan_offset = valid;
    nan_offset.wheel_offsets[2][1] = f32::NAN;
    let mut steer_too_big = valid;
    steer_too_big.max_steer_angle = 91.0;
    let mut negative_stiffness = valid;
    negative_stiffness.suspension_stiffness = -1.0;
    let mut zero_extent = valid;
    zero_extent.chassis_half_extents = [0.9, 0.0, 1.8];

    let cases: [(&str, VehicleSpec); 7] = [
        ("zero mass", zero_mass),
        ("NaN mass", nan_mass),
        ("zero wheel radius", zero_radius),
        ("NaN wheel offset", nan_offset),
        ("steer lock > 90 deg", steer_too_big),
        ("negative stiffness", negative_stiffness),
        ("zero chassis half-extent", zero_extent),
    ];
    for (name, spec) in &cases {
        let result = world.spawn_vehicle(spec);
        assert!(
            matches!(result, Err(PhysicsError::InvalidDesc(_))),
            "{name} must be InvalidDesc, got {result:?}"
        );
        assert_eq!(
            world.vehicle_count(),
            0,
            "{name}: failed spawn leaked a vehicle"
        );
        assert_eq!(world.body_count(), 0, "{name}: failed spawn leaked a body");
    }

    // Unknown-id errors on every vehicle entry point.
    let missing = VehicleId(999);
    assert!(matches!(
        world.vehicle_position(missing),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
    assert!(matches!(
        world.vehicle_linear_velocity(missing),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
    assert!(matches!(
        world.vehicle_forward_speed(missing),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
    assert!(matches!(
        world.vehicle_body(missing),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
    assert!(matches!(
        world.vehicle_controls(missing),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
    assert!(matches!(
        world.set_vehicle_controls(missing, VehicleControls::default()),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
    assert!(matches!(
        world.remove_vehicle(missing),
        Err(PhysicsError::UnknownVehicle(VehicleId(999)))
    ));
}

/// (h) Controls and removal lifecycle: control clamping/rejection,
/// `remove_vehicle`, and the `despawn_body` chassis cascade.
#[test]
fn vehicle_controls_clamping_and_removal_lifecycle() {
    let mut world = PhysicsWorld::new();
    let valid = vehicle_spec([0.0, 2.0, 0.0]);

    // Valid spawn: one vehicle, one (chassis) body, zero controls.
    let vehicle = world.spawn_vehicle(&valid).expect("valid vehicle spawns");
    assert_eq!(world.vehicle_count(), 1);
    assert_eq!(world.body_count(), 1);
    let chassis = world.vehicle_body(vehicle).expect("vehicle is live");
    assert_eq!(
        world.vehicle_controls(vehicle).expect("vehicle is live"),
        VehicleControls::default()
    );

    // Control validation: NaN rejected with inputs kept; finite
    // out-of-range values clamped.
    assert!(matches!(
        world.set_vehicle_controls(vehicle, controls(f32::NAN, 0.0, 0.0)),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert_eq!(
        world.vehicle_controls(vehicle).expect("vehicle is live"),
        VehicleControls::default(),
        "rejected controls must not replace the stored inputs"
    );
    world
        .set_vehicle_controls(vehicle, controls(2.5, -3.0, 1.7))
        .expect("finite controls clamp");
    assert_eq!(
        world.vehicle_controls(vehicle).expect("vehicle is live"),
        controls(1.0, -1.0, 1.0),
        "throttle/steer clamp to [-1, 1], brake to [0, 1]"
    );

    // remove_vehicle despawns the chassis body too; ids never reuse.
    world.remove_vehicle(vehicle).expect("remove succeeds");
    assert_eq!(world.vehicle_count(), 0);
    assert_eq!(world.body_count(), 0);
    assert!(matches!(
        world.vehicle_position(vehicle),
        Err(PhysicsError::UnknownVehicle(id)) if id == vehicle
    ));
    assert!(matches!(
        world.body_position(chassis),
        Err(PhysicsError::UnknownBody(id)) if id == chassis
    ));
    assert!(matches!(
        world.remove_vehicle(vehicle),
        Err(PhysicsError::UnknownVehicle(id)) if id == vehicle
    ));

    // Despawn cascade: despawning the chassis body removes the
    // vehicle record (mirrors the joint cascade).
    let second = world.spawn_vehicle(&valid).expect("second vehicle spawns");
    assert_ne!(second, vehicle, "vehicle ids must never be reused");
    let second_chassis = world.vehicle_body(second).expect("vehicle is live");
    world
        .despawn_body(second_chassis)
        .expect("chassis despawn succeeds");
    assert_eq!(world.vehicle_count(), 0);
    assert_eq!(world.body_count(), 0);
    assert!(matches!(
        world.vehicle_position(second),
        Err(PhysicsError::UnknownVehicle(id)) if id == second
    ));
}

/// (i) Heightfield slope: a vehicle spawned over a gentle ramp
/// (same grid convention as `tests/heightfield.rs`: columns along
/// X, heights 0 -> 2 over `scale[0] = 40`, i.e. slope 0.05) settles
/// without exploding — bounded per-step motion, finite state, and
/// it stays on the field. Measured on this host after 300 steps:
/// `position = [3.9395, 2.2350, 0.0]` (spawned at
/// `[4.0, ~2.73, 0.0]`), max per-step displacement `0.0426` m
/// (the initial drop).
#[test]
fn vehicle_settles_on_heightfield_slope_without_exploding() {
    use dabi_physics::HeightfieldDesc;
    let by_col = [0.0_f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
    let mut heights = Vec::with_capacity(5 * 9);
    for _row in 0..5 {
        heights.extend_from_slice(&by_col);
    }
    let mut world = PhysicsWorld::new();
    world
        .spawn_heightfield(&HeightfieldDesc {
            heights,
            rows: 5,
            cols: 9,
            scale: [40.0, 1.0, 10.0],
            position: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        })
        .expect("ramp heightfield spawns");
    // Surface at x = 4 is y = 2 * (4/40 + 0.5) = 1.2; spawn the
    // chassis centre ~1.5 m above the local surface.
    let vehicle = world
        .spawn_vehicle(&vehicle_spec([4.0, 1.2 + REST_HEIGHT + 0.5, 0.0]))
        .expect("vehicle spawns");

    let mut previous = world.vehicle_position(vehicle).expect("vehicle is live");
    let mut max_step_displacement = 0.0_f32;
    for _ in 0..300 {
        world.step_fixed();
        let position = world.vehicle_position(vehicle).expect("vehicle is live");
        assert!(
            position.iter().all(|c| c.is_finite()),
            "vehicle on slope must stay finite, got {position:?}"
        );
        let step = ((position[0] - previous[0]).powi(2)
            + (position[1] - previous[1]).powi(2)
            + (position[2] - previous[2]).powi(2))
        .sqrt();
        max_step_displacement = max_step_displacement.max(step);
        previous = position;
    }
    let position = world.vehicle_position(vehicle).expect("vehicle is live");
    let velocity = world
        .vehicle_linear_velocity(vehicle)
        .expect("vehicle is live");
    println!(
        "heightfield slope: position={position:?} velocity={velocity:?} max_step_displacement={max_step_displacement}"
    );
    assert!(
        max_step_displacement < 1.0,
        "vehicle must never teleport/explode between steps, max step {max_step_displacement}"
    );
    assert!(
        position[1] > 0.0,
        "vehicle must stay on the heightfield (y > 0), got {}",
        position[1]
    );
    assert!(
        position[0].abs() < 15.0 && position[2].abs() < 5.0,
        "vehicle must stay on the 40x10 field, got {position:?}"
    );
}
