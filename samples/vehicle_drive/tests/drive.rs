//! Integration tests for the deterministic vehicle-drive sample.
//!
//! Measured outcomes on this host (same-host determinism only):
//! final position `[-28.1511, 0.9535, -12.6932]`, final forward speed
//! `0.000325` m/s, peak forward speed `13.2395` m/s, heading change
//! `1.7022` rad, minimum clearance `0.9405` m, never airborne, never
//! flipped.

use dabi_input::{InputEvent, InputState, KeyCode};
use vehicle_drive::{
    REST_CLEARANCE_M, TARGET_POSITION, TARGET_TOLERANCE_M, ground_height, run_drive, run_parked,
};

fn bits3(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

/// Course completion end-to-end (585 ticks ≤ 1200): braked stop near
/// the target, substantial left heading change, upright throughout,
/// sane peak speed.
#[test]
fn course_completes_braked_stop_near_target_left_turn_upright() {
    let report = run_drive().expect("drive course completes");
    println!(
        "course: final={:?} final_forward_speed={} max_speed={} heading_change={} min_up_y={} min_clearance={} ticks={}",
        report.final_position,
        report.final_forward_speed,
        report.max_speed,
        report.heading_change_rad,
        report.min_up_y,
        report.min_clearance,
        report.ticks_run
    );
    assert!(
        report.final_forward_speed.abs() < 0.1,
        "vehicle must brake to a stop, final forward speed = {}",
        report.final_forward_speed
    );
    assert!(
        report.distance_to_target <= TARGET_TOLERANCE_M,
        "stopped {} m from target {TARGET_POSITION:?} (tolerance {TARGET_TOLERANCE_M} m), final = {:?}",
        report.distance_to_target,
        report.final_position
    );
    assert!(
        report.max_speed > 5.0 && report.max_speed <= 26.0,
        "peak forward speed must be in (5, 26] (spec max 25 + tolerance), got {}",
        report.max_speed
    );
    assert!(
        report.stayed_upright && report.min_up_y > 0.7,
        "vehicle must never flip, min_up_y = {}",
        report.min_up_y
    );
    assert!(
        report.heading_change_rad > 0.9 && report.heading_change_rad < 2.2,
        "left turn must change heading substantially (~1.70 rad measured), got {}",
        report.heading_change_rad
    );
    // Drove forward (-Z) then turned left toward -X from the settle point.
    assert!(
        report.final_position[2] < report.settled_position[2] - 5.0,
        "course must travel forward (-Z) from settle {:?}, got {:?}",
        report.settled_position,
        report.final_position
    );
    assert!(
        report.final_position[0] < report.settled_position[0] - 5.0,
        "left turn must displace toward -X from settle {:?}, got {:?}",
        report.settled_position,
        report.final_position
    );
    assert_eq!(report.ticks_run, 585, "course is a fixed 585-tick script");
}

/// Same-host determinism: two fresh runs reproduce bit-identical
/// finals (mirrors the `arena_mp` / physics bit-identical tests).
#[test]
fn drive_twice_is_bit_identical() {
    let a = run_drive().expect("first drive completes");
    let b = run_drive().expect("second drive completes");
    assert_eq!(
        bits3(a.final_position),
        bits3(b.final_position),
        "final positions must be bit-identical"
    );
    assert_eq!(
        bits3(a.final_velocity),
        bits3(b.final_velocity),
        "final velocities must be bit-identical"
    );
    assert_eq!(
        a.final_forward_speed.to_bits(),
        b.final_forward_speed.to_bits(),
        "final forward speeds must be bit-identical"
    );
    assert_eq!(
        a.max_speed.to_bits(),
        b.max_speed.to_bits(),
        "peak speeds must be bit-identical"
    );
    // Non-triviality: the scripted vehicle actually moved.
    assert!(
        a.final_position[2] < -1.0,
        "drive script must move the vehicle toward -Z, final z = {}",
        a.final_position[2]
    );
}

/// Ground following on the rolling heightfield: clearance never drops
/// anywhere near the terrain (no tunnelling/falling through), the
/// final clearance sits at the suspension rest height above the
/// analytic ground, and the gentle field never launches the vehicle.
#[test]
fn vehicle_follows_heightfield_without_tunnelling_or_airborne() {
    let report = run_drive().expect("drive course completes");
    let final_clearance = report.final_position[1]
        - ground_height(report.final_position[0], report.final_position[2]);
    println!(
        "ground: min_clearance={} final_clearance={final_clearance} rest={REST_CLEARANCE_M} went_airborne={} airborne_ticks={}",
        report.min_clearance, report.went_airborne, report.airborne_ticks
    );
    assert!(
        report.min_clearance > -0.5,
        "vehicle centre must never go below ground - 0.5 m, min_clearance = {}",
        report.min_clearance
    );
    assert!(
        (final_clearance - REST_CLEARANCE_M).abs() <= 0.5,
        "final clearance must sit at rest height {REST_CLEARANCE_M} +- 0.5 above analytic ground, got {final_clearance}"
    );
    assert!(
        !report.went_airborne && report.airborne_ticks == 0,
        "gentle rolling terrain must not launch the vehicle airborne (clearance > rest + 0.6)"
    );
}

/// Parked probe: zero controls at a terrain crest (zero analytic
/// gradient) after settle. On flat ground the physics test measured
/// exactly 0.0 drift, but on this heightfield the settled vehicle
/// still creeps 0.0005 m in Z over 3 s (measured: drift
/// `[0.0, 0.0, 0.0005017681]` — the triangulated grid surface is not
/// perfectly symmetric, so a bit-exact 0.0 is not available here).
/// The asserted bound is the physics test's own 5 mm parked band,
/// with the measured creep recorded above.
#[test]
fn parked_vehicle_does_not_drift() {
    let parked = run_parked().expect("parked probe completes");
    println!(
        "parked: settled={:?} final={:?} drift={:?}",
        parked.settled_position, parked.final_position, parked.drift
    );
    assert!(
        parked.drift.iter().all(|d| *d < 0.005),
        "parked vehicle must not creep >= 5 mm in 3 s, drift = {:?} (measured Z creep 0.0005 m)",
        parked.drift
    );
}

/// Input wiring: the scripted `InputState` mapping produces the
/// intended `VehicleControls` (see the sign note in the lib: the
/// driver's left key A maps to facade steer +1 = left turn).
#[test]
fn input_mapping_produces_vehicle_controls() {
    let mut input = InputState::new(vehicle_drive::drive_map().expect("drive map builds"));
    input.begin_frame();
    // Nothing held: neutral controls.
    let neutral = vehicle_drive::controls_from_input(&input);
    assert_eq!(neutral.throttle, 0.0);
    assert_eq!(neutral.steer, 0.0);
    assert_eq!(neutral.brake, 0.0);
    // W = forward, Space = brake.
    input.feed(InputEvent::KeyPressed(KeyCode::W));
    input.feed(InputEvent::KeyPressed(KeyCode::Space));
    let driving = vehicle_drive::controls_from_input(&input);
    assert_eq!(driving.throttle, 1.0);
    assert_eq!(driving.brake, 1.0);
    // A = driver's left.
    input.feed(InputEvent::KeyPressed(KeyCode::A));
    let steering = vehicle_drive::controls_from_input(&input);
    assert_eq!(input.axis("steer"), 1.0, "A is the positive (left) pole");
    assert_eq!(
        steering.steer, 1.0,
        "facade sign: steer +1 yaws left toward -X (see lib note)"
    );
}
