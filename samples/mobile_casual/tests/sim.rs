//! Integration tests for the deterministic mobile-casual
//! target-rush sample.
//!
//! Measured default bot-demo outcome on this host is recorded in
//! the bot test below and in the README (score/hits are pinned by
//! ranges and relationships there, not by exact equality, so a
//! legitimate rule tweak updates one place deliberately).

use dabi_input::{InputEvent, InputState, KeyCode};
use mobile_casual::{
    AvatarControls, BOT_TICKS, InputSegment, SimConfig, Target, TargetSpawner, capture_check,
    capture_points, casual_map, combo_multiplier, combo_update, controls_from_input, run_bot_demo,
    run_simulation, run_simulation_with_config, spawn_interval_ticks,
};

fn bits2(values: [f32; 2]) -> [u32; 2] {
    values.map(f32::to_bits)
}

/// Fully neutral segment helper.
fn neutral_segment(duration_ticks: u32) -> InputSegment {
    InputSegment {
        duration_ticks,
        move_x: 0.0,
        move_y: 0.0,
        tap: false,
    }
}

/// Config with exactly one early spawn (huge fixed interval), so
/// scenarios know precisely which target is live.
fn single_target_config() -> SimConfig {
    SimConfig {
        spawn_interval_base_ticks: 10_000,
        spawn_interval_min_ticks: 10_000,
        spawn_ramp_ticks_per_sec: 0.0,
        ..SimConfig::default()
    }
}

/// Same seed + same inputs -> bit-identical report (final position
/// and duration compared by bits; counters by equality).
#[test]
fn two_runs_same_seed_same_script_bit_identical() {
    let script = [
        InputSegment {
            duration_ticks: 120,
            move_x: 1.0,
            move_y: 0.0,
            tap: false,
        },
        InputSegment {
            duration_ticks: 120,
            move_x: 0.0,
            move_y: -1.0,
            tap: true,
        },
    ];
    let a = run_simulation(7, &script, 600).expect("first run");
    let b = run_simulation(7, &script, 600).expect("second run");
    assert_eq!(
        bits2(a.final_position),
        bits2(b.final_position),
        "final positions must be bit-identical"
    );
    assert_eq!(
        a.duration_secs.to_bits(),
        b.duration_secs.to_bits(),
        "durations must be bit-identical"
    );
    assert_eq!(a.final_score, b.final_score);
    assert_eq!(a.targets_hit, b.targets_hit);
    assert_eq!(a.targets_expired, b.targets_expired);
    assert_eq!(a.max_combo, b.max_combo);
    assert_eq!(a.ticks_run, 600);
    // Non-triviality: the script actually moved the avatar right
    // then down from the (10, 10) centre, clamped inside the field.
    assert!(
        a.final_position[0] > 10.0 && a.final_position[1] < 10.0,
        "script must move right then down from centre, got {:?}",
        a.final_position
    );
}

/// Spawner: same seed -> identical target sequence; every target
/// inside the field; expiry exactly `spawn + lifetime`; a
/// different seed gives a different first target.
#[test]
fn spawner_determinism_bounds_and_expiry() {
    let config = SimConfig::default();
    let mut first = TargetSpawner::new(123);
    let mut second = TargetSpawner::new(123);
    for _ in 0..20 {
        let tick = first.next_spawn_tick();
        let a = first
            .next_target(&config, tick)
            .expect("due at next_spawn_tick");
        let b = second
            .next_target(&config, tick)
            .expect("due at next_spawn_tick");
        assert_eq!(a.id, b.id);
        assert_eq!(bits2(a.pos), bits2(b.pos), "same seed, same positions");
        assert_eq!(a.spawn_tick, tick);
        assert_eq!(
            a.expires_tick,
            tick + config.target_lifetime_ticks,
            "expiry is spawn + lifetime"
        );
        assert!(
            a.pos[0] >= 0.0 && a.pos[0] < config.field_width,
            "target x {} must be inside the field width {}",
            a.pos[0],
            config.field_width
        );
        assert!(
            a.pos[1] >= 0.0 && a.pos[1] < config.field_height,
            "target y {} must be inside the field height {}",
            a.pos[1],
            config.field_height
        );
    }
    let mut other_seed = TargetSpawner::new(124);
    let other = other_seed
        .next_target(&config, 0)
        .expect("first target due at tick 0");
    let mut same_seed = TargetSpawner::new(123);
    let same = same_seed
        .next_target(&config, 0)
        .expect("first target due at tick 0");
    assert_ne!(
        bits2(other.pos),
        bits2(same.pos),
        "different seeds must give different first targets (seed 123 vs 124)"
    );
}

/// Difficulty ramp formula: base interval at tick 0, shrinking
/// with elapsed time, floored at the minimum forever.
#[test]
fn spawn_interval_shrinks_with_elapsed_time_to_floor() {
    let config = SimConfig::default();
    assert_eq!(spawn_interval_ticks(&config, 0), 90, "base interval at t=0");
    let at_10s = spawn_interval_ticks(&config, 600);
    assert!(
        (55..=65).contains(&at_10s),
        "at 10 s the interval must have shrunk from 90 to ~60 ticks, got {at_10s}"
    );
    assert_eq!(
        spawn_interval_ticks(&config, 60_000),
        30,
        "the interval floors at spawn_interval_min_ticks"
    );
    // A caller asking before the due tick gets nothing.
    let mut spawner = TargetSpawner::new(9);
    assert!(
        spawner.next_target(&config, 0).is_some(),
        "first spawn due at 0"
    );
    assert!(
        spawner.next_target(&config, 1).is_none(),
        "next spawn is not due 1 tick later"
    );
}

/// Capture scoring: avatar placed exactly on the first target,
/// tap held -> capture for the base points. Also pins the
/// inclusive capture-radius boundary of the pure helper.
#[test]
fn capture_when_placed_on_target_scores_base_points() {
    // Boundary behaviour of the pure helper first (1.25 is exact
    // in binary, so the boundary comparison is exact too).
    let target = Target {
        id: 1,
        pos: [5.0, 5.0],
        spawn_tick: 0,
        expires_tick: 300,
    };
    assert!(
        capture_check([6.25, 5.0], &target, 1.25),
        "distance exactly == radius must capture (inclusive boundary)"
    );
    assert!(
        !capture_check([6.26, 5.0], &target, 1.25),
        "distance just past radius must not capture"
    );
    assert!(
        capture_check([5.0, 5.0], &target, 1.25),
        "on the target must capture"
    );

    // Place the avatar on the spawner's first target for this seed.
    let mut config = single_target_config();
    let mut probe = TargetSpawner::new(77);
    let first = probe
        .next_target(&config, 0)
        .expect("first target due at tick 0");
    config.start_position = first.pos;
    let script = [InputSegment {
        duration_ticks: 10,
        move_x: 0.0,
        move_y: 0.0,
        tap: true,
    }];
    let report = run_simulation_with_config(&config, 77, &script, 10).expect("capture run");
    assert_eq!(
        report.targets_hit, 1,
        "exactly the placed target is captured"
    );
    assert_eq!(
        report.final_score, config.base_points,
        "first capture scores base_points x multiplier 1"
    );
    assert_eq!(report.max_combo, 1);
    assert_eq!(report.targets_expired, 0, "nothing expired in 10 ticks");
    assert_eq!(
        bits2(report.final_position),
        bits2(first.pos),
        "neutral moves keep the avatar on the target"
    );
}

/// Miss by expiry: avatar on the target but never tapping —
/// the target expires after its lifetime and scores nothing.
#[test]
fn target_expires_after_lifetime_when_never_tapped() {
    let mut config = single_target_config();
    let mut probe = TargetSpawner::new(77);
    let first = probe
        .next_target(&config, 0)
        .expect("first target due at tick 0");
    config.start_position = first.pos;
    // Lifetime is 300 ticks (default); run past it with no tap.
    let report =
        run_simulation_with_config(&config, 77, &[neutral_segment(10)], 400).expect("expiry run");
    assert_eq!(report.targets_hit, 0, "no tap, no capture");
    assert_eq!(report.final_score, 0);
    assert_eq!(
        report.targets_expired, 1,
        "the single target expires exactly once, at tick 300"
    );
}

/// Pure combo helper: first capture, inclusive window boundary,
/// after-window reset, and the multiplier cap / points formula.
#[test]
fn combo_update_window_boundary_reset_and_multiplier_cap() {
    assert_eq!(
        combo_update(0, None, 100, 180),
        1,
        "first capture ever starts the combo at 1"
    );
    assert_eq!(
        combo_update(1, Some(100), 280, 180),
        2,
        "exactly window_ticks later still continues (inclusive)"
    );
    assert_eq!(
        combo_update(2, Some(100), 281, 180),
        1,
        "one tick past the window resets to 1"
    );
    assert_eq!(combo_multiplier(1, 8), 1);
    assert_eq!(combo_multiplier(3, 8), 3);
    assert_eq!(
        combo_multiplier(99, 8),
        8,
        "multiplier caps at max_multiplier"
    );
    assert_eq!(combo_multiplier(0, 8), 1, "combo 0 still multiplies by 1");
    let config = SimConfig::default();
    assert_eq!(capture_points(1, &config), 10);
    assert_eq!(capture_points(3, &config), 30);
    assert_eq!(capture_points(99, &config), 80, "10 x capped multiplier 8");
}

/// In-sim combo: targets spawn every 30 ticks inside a huge
/// capture radius with tap held, so every spawn is captured the
/// tick it appears; captures 30 ticks apart chain the combo.
#[test]
fn combo_chains_within_window_while_tapping() {
    let config = SimConfig {
        spawn_interval_base_ticks: 30,
        spawn_interval_min_ticks: 30,
        spawn_ramp_ticks_per_sec: 0.0,
        capture_radius: 100.0,
        target_lifetime_ticks: 10_000,
        ..SimConfig::default()
    };
    let script = [InputSegment {
        duration_ticks: 200,
        move_x: 0.0,
        move_y: 0.0,
        tap: true,
    }];
    let report = run_simulation_with_config(&config, 5, &script, 200).expect("combo run");
    // Spawns (and captures) at ticks 0, 30, ..., 180: 7 targets.
    assert_eq!(report.targets_hit, 7, "every spawn captured on its tick");
    assert_eq!(
        report.max_combo, 7,
        "30-tick gaps are inside the 180-tick window"
    );
    assert_eq!(
        report.final_score,
        10 * (1 + 2 + 3 + 4 + 5 + 6 + 7),
        "points are base x combo 1,2,3,..."
    );
    assert_eq!(report.targets_expired, 0);
}

/// In-sim combo reset: spawns every 200 ticks (> 180-tick window)
/// each score the base points only and the combo never exceeds 1.
#[test]
fn combo_resets_after_window_gap() {
    let config = SimConfig {
        spawn_interval_base_ticks: 200,
        spawn_interval_min_ticks: 200,
        spawn_ramp_ticks_per_sec: 0.0,
        capture_radius: 100.0,
        target_lifetime_ticks: 10_000,
        ..SimConfig::default()
    };
    let script = [InputSegment {
        duration_ticks: 601,
        move_x: 0.0,
        move_y: 0.0,
        tap: true,
    }];
    let report = run_simulation_with_config(&config, 5, &script, 601).expect("reset run");
    // Spawns (and captures) at ticks 0, 200, 400, 600: 4 targets.
    assert_eq!(report.targets_hit, 4);
    assert_eq!(
        report.max_combo, 1,
        "200-tick gaps exceed the 180-tick window"
    );
    assert_eq!(
        report.final_score,
        4 * config.base_points,
        "every capture is a fresh combo 1"
    );
}

/// Bot demo end-to-end (the binary's path): 1200 ticks, at least
/// 3 hits, positive score, bounded expiries, finite in-field
/// final position, 20 s duration. Measured on this host (seed
/// 42): see the println below / README for the exact numbers.
#[test]
fn bot_demo_captures_targets_over_full_run() {
    let report = run_bot_demo().expect("bot demo completes");
    println!(
        "bot demo: score={} hits={} expired={} max_combo={} final={:?} ticks={} duration={}",
        report.final_score,
        report.targets_hit,
        report.targets_expired,
        report.max_combo,
        report.final_position,
        report.ticks_run,
        report.duration_secs
    );
    assert_eq!(report.ticks_run, BOT_TICKS, "demo runs the full 1200 ticks");
    assert!(
        report.targets_hit >= 3,
        "homing bot must capture at least 3 targets, got {}",
        report.targets_hit
    );
    assert!(report.final_score > 0, "bot demo must score");
    assert!(
        report.targets_expired < 25,
        "bot demo expiries must stay bounded (measured on this host), got {} passes",
        report.targets_expired
    );
    assert!(report.max_combo >= 1, "captures establish a combo");
    assert!(
        report.final_position.iter().all(|c| c.is_finite()),
        "final position must be finite: {:?}",
        report.final_position
    );
    let config = SimConfig::default();
    assert!(
        report.final_position[0] >= 0.0
            && report.final_position[0] <= config.field_width
            && report.final_position[1] >= 0.0
            && report.final_position[1] <= config.field_height,
        "final position must stay inside the field: {:?}",
        report.final_position
    );
    assert!(
        (report.duration_secs - 20.0).abs() < 1e-3,
        "1200 ticks at 1/60 s = 20 s, got {}",
        report.duration_secs
    );
    // The demo is deterministic too: a second run agrees exactly.
    let again = run_bot_demo().expect("second bot demo");
    assert_eq!(bits2(report.final_position), bits2(again.final_position));
    assert_eq!(report.final_score, again.final_score);
    assert_eq!(report.targets_hit, again.targets_hit);
}

/// Parked / no-input: empty script, default config, full budget —
/// avatar never moves, never taps, targets expire, score stays 0.
#[test]
fn parked_no_input_expires_targets_and_scores_zero() {
    let report = run_simulation(42, &[], BOT_TICKS).expect("parked run");
    assert_eq!(report.ticks_run, BOT_TICKS);
    assert_eq!(report.targets_hit, 0, "no tap ever held");
    assert_eq!(report.final_score, 0);
    assert_eq!(report.max_combo, 0);
    assert!(
        report.targets_expired > 0,
        "targets must expire over 20 s parked, got {}",
        report.targets_expired
    );
    assert_eq!(
        bits2(report.final_position),
        bits2(SimConfig::default().start_position),
        "no input means the avatar never leaves the start"
    );
}

/// Input wiring: the sample's map + `InputState` -> `AvatarControls`
/// mapping, including both-poles-cancel on the axes.
#[test]
fn input_mapping_produces_avatar_controls() {
    let mut input = InputState::new(casual_map().expect("casual map builds"));
    input.begin_frame();
    assert_eq!(
        controls_from_input(&input),
        AvatarControls::NEUTRAL,
        "nothing held is neutral"
    );
    // D = right, W = up (Y-up field), Space = tap.
    input.feed(InputEvent::KeyPressed(KeyCode::D));
    input.feed(InputEvent::KeyPressed(KeyCode::W));
    input.feed(InputEvent::KeyPressed(KeyCode::Space));
    let controls = controls_from_input(&input);
    assert_eq!(controls.move_x, 1.0, "D is the positive move_x pole");
    assert_eq!(controls.move_y, 1.0, "W is the positive move_y pole");
    assert!(controls.tap, "Space holds tap");
    // A joins D: both poles held cancel the axis to 0 (dabi_input v1).
    input.feed(InputEvent::KeyPressed(KeyCode::A));
    assert_eq!(input.axis("move_x"), 0.0, "both move_x poles held cancel");
    // Releasing Space drops tap.
    input.feed(InputEvent::KeyReleased(KeyCode::Space));
    assert!(!controls_from_input(&input).tap, "released Space drops tap");
}

/// Validation (sibling style): zero-duration config, a
/// non-positive field and a non-digital script segment are all
/// typed `Err`s — never panics.
#[test]
fn invalid_config_and_segment_are_errors_not_panics() {
    let zero_duration = SimConfig {
        duration_ticks: 0,
        ..SimConfig::default()
    };
    assert!(
        zero_duration.validate().is_err(),
        "zero-duration config must be rejected"
    );
    assert!(
        run_simulation_with_config(&zero_duration, 1, &[], 10).is_err(),
        "running a zero-duration config must be an Err"
    );

    let zero_field = SimConfig {
        field_width: 0.0,
        ..SimConfig::default()
    };
    assert!(
        zero_field.validate().is_err(),
        "zero-width field must be rejected"
    );

    let analog = [InputSegment {
        duration_ticks: 60,
        move_x: 0.5,
        move_y: 0.0,
        tap: false,
    }];
    assert!(
        run_simulation(1, &analog, 60).is_err(),
        "analog move_x must be rejected for digital v1 axes"
    );
}
