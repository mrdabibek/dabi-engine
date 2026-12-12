//! Vehicle-drive sample (Tier-6 application library): a deterministic
//! headless raycast-vehicle run over rolling heightfield terrain.
//!
//! # What it demonstrates
//!
//! * `dabi_physics` vehicle facade (`spawn_vehicle`,
//!   `set_vehicle_controls`, `vehicle_position`, `vehicle_forward_speed`,
//!   `step_fixed`) on a static heightfield collider built from an
//!   analytic height function (grid convention pinned by
//!   `crates/dabi_physics/tests/heightfield.rs`: columns along X, rows
//!   along Z, heights multiplied by `scale[1]`).
//! * `dabi_input` action wiring: a scripted driver feeds abstract
//!   `InputEvent`s into a real `InputState` (context `drive`), and each
//!   tick the active axes/action are mapped to `VehicleControls`:
//!   `throttle = axis("drive")`, `steer = -axis("steer")` (see the
//!   measured-sign note on [`controls_from_input`]),
//!   `brake = 1.0` while action `brake` is down. `dabi_input` v1 axes
//!   are digital (exactly `-1.0`/`0.0`/`1.0` for held keyboard poles),
//!   so course segments use digital control values only; that is an
//!   honest consequence of the v1 API, not a workaround.
//!
//! # Ground choice
//!
//! A heightfield sampled from `ground_height(x, z) =
//! 0.3 * sin(x * 0.15) * cos(z * 0.15)` (amplitude 0.3 m, wavelength
//! ~42 m, max slope ~0.045) on a 120 m x 120 m field at 1 m cells.
//! Rationale: it exercises suspension travel over real slopes (the
//! facade's heightfield-slice test only settles a vehicle on a ramp)
//! while staying gentle enough that a braking stop is expected, and
//! the analytic function doubles as the ground-truth reference for
//! clearance/airborne tracking without any `dabi_render` dependency.
//!
//! # Course
//!
//! Fixed-step script (`COURSE_SEGMENTS`, 60 Hz ticks): settle with zero
//! controls, accelerate straight (initial forward is `-Z`), a full
//! left turn (driver-intent `steer = +1`, toward `-X`; see
//! [`controls_from_input`] for the measured facade-sign note),
//! straighten out, then full brake to a stop. Segment timing is
//! fixed in advance — no feedback steering — so the stopping point is
//! a deterministic regression target (`TARGET_POSITION`, tolerance
//! [`TARGET_TOLERANCE_M`]).
//!
//! # Determinism
//!
//! No wall clock, no RNG: two [`run_drive`] calls in fresh worlds
//! reproduce bit-identical finals on the same host (asserted in the
//! tests, mirroring `samples/arena_mp`). Cross-platform lockstep is
//! not claimed (see the physics facade docs).

#![forbid(unsafe_code)]

use dabi_input::{Control, InputEvent, InputMap, InputState, KeyCode};
use dabi_math::{Quat, Vec3};
use dabi_physics::{HeightfieldDesc, PhysicsWorld, VehicleControls, VehicleId, VehicleSpec};

/// Settled chassis-centre clearance above the surface for the default
/// vehicle spec on flat ground (derived in
/// `crates/dabi_physics/tests/vehicle.rs`):
/// `rest - g / (4 * stiffness) + wheel_radius - wheel_offset_y`.
pub const REST_CLEARANCE_M: f32 = 1.0274;
/// Total heightfield extent along X and Z, in meters.
pub const FIELD_SIZE_M: f32 = 120.0;
/// Heightfield grid points per side (1 m cells over [`FIELD_SIZE_M`]).
pub const GRID_POINTS: usize = 121;
/// Ticks of zero-control settle before the scripted drive (2 s).
pub const SETTLE_TICKS: u32 = 120;
/// Parked-probe settle ticks (4 s) before drift is measured.
pub const PARKED_SETTLE_TICKS: u32 = 240;
/// Parked-probe measurement window (3 s).
pub const PARKED_MEASURE_TICKS: u32 = 180;
/// Horizontal distance from [`TARGET_POSITION`] within which the
/// braked stop counts as course completion, in meters.
pub const TARGET_TOLERANCE_M: f32 = 3.0;
/// Intended stopping area (horizontal): the measured braked-stop
/// point of [`COURSE_SEGMENTS`] on this host, pinned as a regression
/// target (see the tests/README for the measured final values).
pub const TARGET_POSITION: [f32; 3] = [-28.151, 0.0, -12.693];
/// Clearance above [`REST_CLEARANCE_M`] that counts as airborne.
const AIRBORNE_MARGIN_M: f32 = 0.6;
/// Chassis up-vector Y below which the vehicle counts as not upright.
const UPRIGHT_MIN_UP_Y: f32 = 0.7;
/// Driver-intent full-left steer axis value (left key held; see the
/// measured-sign note on [`controls_from_input`]).
const STEER_LEFT: f32 = 1.0;

/// Analytic terrain height in meters: gentle rolling ground.
#[must_use]
pub fn ground_height(x: f32, z: f32) -> f32 {
    0.3 * (x * 0.15).sin() * (z * 0.15).cos()
}

/// One scripted drive segment. Values must be digital to match the
/// `dabi_input` v1 axis semantics: `throttle`/`steer` in `{-1, 0, 1}`,
/// `brake` in `{0, 1}` (validated by the runner).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlSegment {
    /// Segment length in fixed ticks (1/60 s each).
    pub duration_ticks: u32,
    /// `+1` forward, `-1` reverse, `0` coasting.
    pub throttle: f32,
    /// `+1` full left, `-1` full right.
    pub steer: f32,
    /// `1` full brake, `0` released.
    pub brake: f32,
}

/// The drive course after the settle segment: accelerate straight,
/// turn left, straighten, brake to a stop. Total with settle:
/// 120 + 120 + 45 + 60 + 240 = 585 ticks (9.75 s). Segment `steer`
/// values are driver-intent axis values (`+1` = left key held); see
/// [`controls_from_input`] for the mapping to the facade.
pub const COURSE_SEGMENTS: &[ControlSegment] = &[
    ControlSegment {
        duration_ticks: 120,
        throttle: 1.0,
        steer: 0.0,
        brake: 0.0,
    },
    ControlSegment {
        duration_ticks: 45,
        throttle: 1.0,
        steer: STEER_LEFT,
        brake: 0.0,
    },
    ControlSegment {
        duration_ticks: 60,
        throttle: 1.0,
        steer: 0.0,
        brake: 0.0,
    },
    ControlSegment {
        duration_ticks: 240,
        throttle: 0.0,
        steer: 0.0,
        brake: 1.0,
    },
];

/// Outcome of one [`run_drive`] run (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct DriveReport {
    /// Chassis-centre position after the final step (meters).
    pub final_position: [f32; 3],
    /// Chassis-centre position at the end of the settle segment.
    pub settled_position: [f32; 3],
    /// Final linear velocity (meters/second).
    pub final_velocity: [f32; 3],
    /// Final forward speed along the chassis `-Z` axis (m/s).
    pub final_forward_speed: f32,
    /// Highest forward speed sampled during the run (m/s).
    pub max_speed: f32,
    /// True iff clearance exceeded rest clearance + margin at any
    /// post-settle sample (see [`REST_CLEARANCE_M`]).
    pub went_airborne: bool,
    /// Post-settle samples counted airborne.
    pub airborne_ticks: u32,
    /// Horizontal heading change from end-of-settle to final (radians,
    /// `0..=pi`, from the chassis forward vector via
    /// `vehicle_body` + `body_rotation_xyzw`).
    pub heading_change_rad: f32,
    /// True iff the chassis up-vector Y stayed above 0.7 at every
    /// post-settle sample (never flipped).
    pub stayed_upright: bool,
    /// Minimum chassis up-vector Y over post-settle samples.
    pub min_up_y: f32,
    /// Minimum `y - ground_height(x, z)` clearance over all samples.
    pub min_clearance: f32,
    /// Fixed steps executed.
    pub ticks_run: u32,
    /// Horizontal distance from [`TARGET_POSITION`] (meters).
    pub distance_to_target: f32,
}

/// Outcome of [`run_parked`]: zero-control drift after settling.
#[derive(Debug, Clone, PartialEq)]
pub struct ParkedReport {
    /// Position at the end of the parked settle window.
    pub settled_position: [f32; 3],
    /// Position after the measurement window.
    pub final_position: [f32; 3],
    /// Per-axis `|final - settled|` drift (meters).
    pub drift: [f32; 3],
}

/// Build the heightfield collider descriptor sampled from
/// [`ground_height`] (row = Z, col = X, identity pose at the origin).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "grid indices are 0..=120, exact in f32"
)]
pub fn heightfield_desc() -> HeightfieldDesc {
    let half = FIELD_SIZE_M * 0.5;
    let mut heights = Vec::with_capacity(GRID_POINTS * GRID_POINTS);
    for row in 0..GRID_POINTS {
        let z = row as f32 - half;
        for col in 0..GRID_POINTS {
            let x = col as f32 - half;
            heights.push(ground_height(x, z));
        }
    }
    HeightfieldDesc {
        heights,
        rows: GRID_POINTS,
        cols: GRID_POINTS,
        scale: [FIELD_SIZE_M, 1.0, FIELD_SIZE_M],
        position: [0.0, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
    }
}

/// Input bindings for the drive context. `drive` axis: `S` negative
/// (reverse), `W` positive (forward). `steer` axis: `D` negative
/// (right), `A` positive (driver's left; see the measured-sign note
/// on [`controls_from_input`]). `brake` action: `Space`.
///
/// # Errors
/// Propagates any `dabi_input` binding error (none expected on a
/// fresh map with distinct controls).
pub fn drive_map() -> Result<InputMap, String> {
    let mut map = InputMap::new();
    let ctx = map
        .add_context("drive")
        .map_err(|e| format!("add drive context: {e}"))?;
    map.bind_axis(
        ctx,
        "drive",
        Control::Key(KeyCode::S),
        Control::Key(KeyCode::W),
        0.0,
    )
    .map_err(|e| format!("bind drive axis: {e}"))?;
    map.bind_axis(
        ctx,
        "steer",
        Control::Key(KeyCode::D),
        Control::Key(KeyCode::A),
        0.0,
    )
    .map_err(|e| format!("bind steer axis: {e}"))?;
    map.bind(ctx, "brake", Control::Key(KeyCode::Space))
        .map_err(|e| format!("bind brake action: {e}"))?;
    map.set_active_context("drive")
        .map_err(|e| format!("activate drive context: {e}"))?;
    Ok(map)
}

/// Map the current input state to vehicle controls (the wiring this
/// sample demonstrates): signed drive axis is throttle, brake action
/// down is full brake.
///
/// Sign note: the `steer` axis is bound `A` positive / `D` negative,
/// i.e. `+1` is the driver's left key, and the facade's
/// `VehicleControls.steer = +1` is a left turn (toward `-X` at
/// identity rotation) — the signs agree and map directly. (History:
/// this sample originally measured the facade's `+1` yawing RIGHT
/// toward `+X` and negated here to compensate; the lead then
/// confirmed with a 20-tick forward-vector trace probe that the
/// facade sign was inverted (its end-state measurement had misread
/// a >180-degree rotation), fixed the facade, and this sample
/// dropped the negation.)
#[must_use]
pub fn controls_from_input(input: &InputState) -> VehicleControls {
    VehicleControls {
        throttle: input.axis("drive"),
        steer: input.axis("steer"),
        brake: if input.is_down("brake") { 1.0 } else { 0.0 },
    }
}

/// Feed the held-key state that realises `segment` (release poles not
/// wanted, press poles wanted). Called once per segment boundary;
/// repeat presses/releases are no-ops in `dabi_input`.
fn apply_segment_keys(input: &mut InputState, segment: &ControlSegment) {
    let wanted = [
        (KeyCode::W, segment.throttle > 0.5),
        (KeyCode::S, segment.throttle < -0.5),
        (KeyCode::A, segment.steer > 0.5),
        (KeyCode::D, segment.steer < -0.5),
        (KeyCode::Space, segment.brake > 0.5),
    ];
    for (key, held) in wanted {
        input.feed(if held {
            InputEvent::KeyPressed(key)
        } else {
            InputEvent::KeyReleased(key)
        });
    }
}

fn validate_segment(segment: &ControlSegment) -> Result<(), String> {
    // Bit-exact on purpose: `dabi_input` v1 digital axes return the
    // exact constants -1.0/0.0/1.0, so segment values must match them.
    let digital = |value: f32| {
        matches!(
            value.to_bits(),
            x if x == (-1.0_f32).to_bits() || x == 0.0_f32.to_bits() || x == 1.0_f32.to_bits()
        )
    };
    if !digital(segment.throttle) || !digital(segment.steer) {
        return Err(format!(
            "segment throttle/steer must be digital (-1/0/1) for dabi_input v1 axes, \
             got throttle={} steer={}",
            segment.throttle, segment.steer
        ));
    }
    if !matches!(
        segment.brake.to_bits(),
        x if x == 0.0_f32.to_bits() || x == 1.0_f32.to_bits()
    ) {
        return Err(format!(
            "segment brake must be 0 or 1, got {}",
            segment.brake
        ));
    }
    Ok(())
}

/// Chassis forward (`-Z`) and up (`+Y`) in world space from the
/// chassis quaternion (same derivation as the physics vehicle tests).
fn chassis_axes(world: &PhysicsWorld, vehicle: VehicleId) -> Result<([f32; 3], [f32; 3]), String> {
    let body = world
        .vehicle_body(vehicle)
        .map_err(|e| format!("vehicle body: {e}"))?;
    let rot = world
        .body_rotation_xyzw(body)
        .map_err(|e| format!("chassis rotation: {e}"))?;
    let quat = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
    let forward = quat * Vec3::new(0.0, 0.0, -1.0);
    let up = quat * Vec3::Y;
    Ok((forward.to_array(), up.to_array()))
}

fn horizontal_heading_change(a: [f32; 3], b: [f32; 3]) -> f32 {
    let project = |v: [f32; 3]| {
        let len = (v[0] * v[0] + v[2] * v[2]).sqrt();
        if len <= f32::EPSILON {
            [0.0, 0.0]
        } else {
            [v[0] / len, v[2] / len]
        }
    };
    let pa = project(a);
    let pb = project(b);
    (pa[0] * pb[0] + pa[1] * pb[1]).clamp(-1.0, 1.0).acos()
}

/// Fresh world: rolling heightfield + one default-spec vehicle spawned
/// `drop` meters above its rest clearance over `spawn_xz`.
fn build_world(spawn_xz: [f32; 2], drop: f32) -> Result<(PhysicsWorld, VehicleId), String> {
    let mut world = PhysicsWorld::new();
    world
        .spawn_heightfield(&heightfield_desc())
        .map_err(|e| format!("spawn heightfield: {e}"))?;
    let ground = ground_height(spawn_xz[0], spawn_xz[1]);
    let spec = VehicleSpec {
        position: [spawn_xz[0], ground + REST_CLEARANCE_M + drop, spawn_xz[1]],
        ..Default::default()
    };
    let vehicle = world
        .spawn_vehicle(&spec)
        .map_err(|e| format!("spawn vehicle: {e}"))?;
    Ok((world, vehicle))
}

fn sample_clearance(position: [f32; 3]) -> f32 {
    position[1] - ground_height(position[0], position[2])
}

/// Execute `segments` (preceded by a zero-control settle of
/// `settle_ticks`) in a fresh world and collect the raw report. No
/// course-completion assertions here — see [`run_drive`].
fn execute_course(
    segments: &[ControlSegment],
    spawn_xz: [f32; 2],
    settle_ticks: u32,
) -> Result<DriveReport, String> {
    for segment in segments {
        validate_segment(segment)?;
    }
    let (mut world, vehicle) = build_world(spawn_xz, 0.5)?;
    let mut input = InputState::new(drive_map()?);
    let zero = ControlSegment {
        duration_ticks: settle_ticks,
        throttle: 0.0,
        steer: 0.0,
        brake: 0.0,
    };
    let mut plan: Vec<ControlSegment> = Vec::with_capacity(segments.len() + 1);
    plan.push(zero);
    plan.extend_from_slice(segments);

    let mut ticks_run: u32 = 0;
    let mut settled_position = [0.0_f32; 3];
    let mut settled_forward = [0.0_f32, 0.0, -1.0];
    let mut max_speed: f32 = 0.0;
    let mut min_clearance = f32::INFINITY;
    let mut min_up_y = f32::INFINITY;
    let mut airborne_ticks: u32 = 0;
    let mut settled_seen = false;

    for segment in &plan {
        input.begin_frame();
        apply_segment_keys(&mut input, segment);
        world
            .set_vehicle_controls(vehicle, controls_from_input(&input))
            .map_err(|e| format!("set vehicle controls: {e}"))?;
        for _ in 0..segment.duration_ticks {
            world.step_fixed();
            ticks_run += 1;
            let position = world
                .vehicle_position(vehicle)
                .map_err(|e| format!("vehicle position: {e}"))?;
            if !position.iter().all(|c| c.is_finite()) {
                return Err(format!(
                    "vehicle position non-finite at tick {ticks_run}: {position:?}"
                ));
            }
            let forward_speed = world
                .vehicle_forward_speed(vehicle)
                .map_err(|e| format!("vehicle forward speed: {e}"))?;
            if forward_speed.is_finite() {
                let magnitude = forward_speed.abs();
                if magnitude > max_speed {
                    max_speed = magnitude;
                }
            }
            let clearance = sample_clearance(position);
            if clearance < min_clearance {
                min_clearance = clearance;
            }
            if ticks_run == settle_ticks {
                settled_position = position;
                let (forward, _up) = chassis_axes(&world, vehicle)?;
                settled_forward = forward;
                settled_seen = true;
            }
            if settled_seen {
                let (_forward, up) = chassis_axes(&world, vehicle)?;
                if up[1] < min_up_y {
                    min_up_y = up[1];
                }
                if clearance > REST_CLEARANCE_M + AIRBORNE_MARGIN_M {
                    airborne_ticks += 1;
                }
            }
        }
    }

    let final_position = world
        .vehicle_position(vehicle)
        .map_err(|e| format!("vehicle position: {e}"))?;
    let final_velocity = world
        .vehicle_linear_velocity(vehicle)
        .map_err(|e| format!("vehicle velocity: {e}"))?;
    let final_forward_speed = world
        .vehicle_forward_speed(vehicle)
        .map_err(|e| format!("vehicle forward speed: {e}"))?;
    let (final_forward, up_final) = chassis_axes(&world, vehicle)?;
    if up_final[1] < min_up_y {
        min_up_y = up_final[1];
    }
    let dx = final_position[0] - TARGET_POSITION[0];
    let dz = final_position[2] - TARGET_POSITION[2];
    let distance_to_target = (dx * dx + dz * dz).sqrt();
    Ok(DriveReport {
        final_position,
        settled_position,
        final_velocity,
        final_forward_speed,
        max_speed,
        went_airborne: airborne_ticks > 0,
        airborne_ticks,
        heading_change_rad: horizontal_heading_change(settled_forward, final_forward),
        stayed_upright: min_up_y > UPRIGHT_MIN_UP_Y,
        min_up_y,
        min_clearance,
        ticks_run,
        distance_to_target,
    })
}

/// Hard course checks for [`run_drive`]: stopped, sane peak speed,
/// upright, grounded (never below the field), and stopped inside the
/// target tolerance.
fn validate_course(report: &DriveReport) -> Result<(), String> {
    if !report.final_position.iter().all(|c| c.is_finite())
        || !report.final_velocity.iter().all(|c| c.is_finite())
    {
        return Err(format!("final vehicle state non-finite: {report:?}"));
    }
    if report.final_forward_speed.abs() >= 0.1 {
        return Err(format!(
            "vehicle did not brake to a stop: final_forward_speed={} (must be < 0.1 m/s)",
            report.final_forward_speed
        ));
    }
    let spec_max = VehicleSpec::default().max_speed;
    if report.max_speed <= 5.0 || report.max_speed > spec_max + 1.0 {
        return Err(format!(
            "peak forward speed {} outside sane band (5, {}]",
            report.max_speed,
            spec_max + 1.0
        ));
    }
    if !report.stayed_upright {
        return Err(format!(
            "vehicle flipped: min_up_y={} (must stay > {UPRIGHT_MIN_UP_Y})",
            report.min_up_y
        ));
    }
    if report.min_clearance <= -0.5 {
        return Err(format!(
            "vehicle went below the terrain: min_clearance={} (must stay > -0.5 m)",
            report.min_clearance
        ));
    }
    if report.distance_to_target > TARGET_TOLERANCE_M {
        return Err(format!(
            "stopped {} m from target {TARGET_POSITION:?} (tolerance {TARGET_TOLERANCE_M} m), final={:?}",
            report.distance_to_target, report.final_position
        ));
    }
    Ok(())
}

/// Run the full deterministic drive course (settle + accelerate +
/// left turn + straight + brake) and return its measured report.
///
/// # Errors
/// Returns `Err` (never panics) on setup/physics failure, or if any
/// hard course check fails: not stopped (`|forward speed| >= 0.1`),
/// peak speed outside `(5, max_speed + 1]`, flipped, clearance at or
/// below -0.5 m, or stopping more than [`TARGET_TOLERANCE_M`] from
/// [`TARGET_POSITION`].
pub fn run_drive() -> Result<DriveReport, String> {
    let report = execute_course(COURSE_SEGMENTS, [0.0, 0.0], SETTLE_TICKS)?;
    validate_course(&report)?;
    Ok(report)
}

/// Parked probe: settle a vehicle with zero controls at a terrain
/// crest (zero analytic gradient, chosen so slope creep is not the
/// thing being measured), then measure drift over
/// [`PARKED_MEASURE_TICKS`] more ticks. Returns the raw measurement;
/// callers/tests assert the bound.
///
/// # Errors
/// Propagates setup/physics failures from the shared runner.
pub fn run_parked() -> Result<ParkedReport, String> {
    // Crest of ground_height along X at z = 0: cos(0.15 * x) = 0.
    let crest_x = std::f32::consts::FRAC_PI_2 / 0.15;
    let zero = ControlSegment {
        duration_ticks: PARKED_MEASURE_TICKS,
        throttle: 0.0,
        steer: 0.0,
        brake: 0.0,
    };
    let report = execute_course(&[zero], [crest_x, 0.0], PARKED_SETTLE_TICKS)?;
    let drift = [
        (report.final_position[0] - report.settled_position[0]).abs(),
        (report.final_position[1] - report.settled_position[1]).abs(),
        (report.final_position[2] - report.settled_position[2]).abs(),
    ];
    Ok(ParkedReport {
        settled_position: report.settled_position,
        final_position: report.final_position,
        drift,
    })
}
