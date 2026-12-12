//! Headless tests for the PIE vehicle / keyboard-orbit WASD split
//! (`dabi_editor`): while PIE is active and a vehicle is live,
//! held WASD drives the vehicle and must not orbit the camera;
//! arrows (and `reset_view`, R) keep orbiting, and mouse-drag
//! orbit is unaffected. Drives the factored
//! [`dabi_editor::apply_keyboard_orbit`] exactly like the in-crate
//! orbit tests (feed events between presented frames, one
//! `apply_keyboard_orbit` + `begin_frame` per frame). No window/GPU.

use dabi_editor::{
    DEFAULT_PITCH, DEFAULT_YAW, EditorState, KEYBOARD_ORBIT_STEP, apply_keyboard_orbit,
    apply_orbit_drag, keyboard_orbit_suppressed,
};
use dabi_input::{InputEvent, KeyCode};
use std::sync::atomic::{AtomicU64, Ordering};

/// Fresh state backed by a unique nonexistent temp settings path
/// (mirrors the in-crate `test_editor_state`: never touches the
/// developer's real config; a missing file loads as empty).
fn test_state() -> EditorState {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    EditorState::new_with_settings_path(
        std::env::temp_dir()
            .join(format!("dabi-pie-orbit-split-{}-{n}", std::process::id()))
            .join("settings.json"),
    )
}

/// One simulated presented frame, in the host's cadence (what
/// `draw_editor_ui` does every frame).
fn frame(state: &mut EditorState) {
    apply_keyboard_orbit(state);
    state.input.begin_frame();
}

/// Feels `yaw`/`pitch` through `frames` presented frames and
/// returns them.
fn hold_frames(state: &mut EditorState, frames: usize) -> (f32, f32) {
    for _ in 0..frames {
        frame(state);
    }
    (state.yaw, state.pitch)
}

/// One frame of orbit movement in radians for a held orbit key
/// (`KEYBOARD_ORBIT_STEP` drag-pixel equivalents through
/// `apply_orbit_drag` at 0.01 rad/point).
const STEP_RAD: f32 = KEYBOARD_ORBIT_STEP * 0.01;

/// Total radians a held orbit key moves over `frames` presented
/// frames. Summed (not `frames as f32 * STEP_RAD`) so no lossy
/// cast is needed.
fn expected_travel(frames: usize) -> f32 {
    (0..frames).map(|_| STEP_RAD).sum()
}

#[test]
fn predicate_table_suppressed_only_when_pie_and_vehicle_live() {
    let cases = [
        // (pie_active, vehicle_live, expected suppressed)
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ];
    for (pie, vehicle, expected) in cases {
        assert_eq!(
            keyboard_orbit_suppressed(pie, vehicle),
            expected,
            "pie_active={pie} vehicle_live={vehicle}"
        );
    }
}

#[test]
fn wasd_held_does_not_orbit_while_pie_vehicle_live() {
    let frames = 5;
    for key in [KeyCode::W, KeyCode::A, KeyCode::S, KeyCode::D] {
        let mut state = test_state();
        state.pie_active = true;
        state.pie_vehicle_live = true;
        let before = (state.yaw.to_bits(), state.pitch.to_bits());
        assert_eq!(
            (state.yaw, state.pitch),
            (DEFAULT_YAW, DEFAULT_PITCH),
            "fresh-state angles for {key:?}"
        );
        state.input.feed(InputEvent::KeyPressed(key));
        let after = hold_frames(&mut state, frames);
        println!("suppressed {key:?}: before=({DEFAULT_YAW}, {DEFAULT_PITCH}) after={after:?}");
        assert_eq!(
            (after.0.to_bits(), after.1.to_bits()),
            before,
            "{key:?} held {frames} frames with a live PIE vehicle must leave yaw/pitch bit-identical"
        );
    }
}

#[test]
fn wasd_still_orbits_when_no_vehicle_live_or_pie_inactive() {
    let frames = 5;
    // (pie_active, vehicle_live): every non-(true, true) combo orbits.
    for (pie, vehicle) in [(true, false), (false, true), (false, false)] {
        // W held: pitch +STEP_RAD per frame, yaw untouched.
        let mut state = test_state();
        state.pie_active = pie;
        state.pie_vehicle_live = vehicle;
        state.input.feed(InputEvent::KeyPressed(KeyCode::W));
        let (yaw, pitch) = hold_frames(&mut state, frames);
        let expected_pitch = DEFAULT_PITCH + expected_travel(frames);
        println!(
            "unsuppressed (pie={pie}, vehicle={vehicle}) W x{frames}: yaw={yaw} pitch={pitch} (expected pitch {expected_pitch})"
        );
        // Tolerance, not equality: `apply_orbit_drag` re-wraps yaw
        // on every call, so a pitch-only move drifts yaw by ~1e-7.
        assert!(
            (yaw - DEFAULT_YAW).abs() < 1e-6,
            "W must not change yaw (pie={pie}, vehicle={vehicle}), got {yaw}"
        );
        assert!(
            (pitch - expected_pitch).abs() < 1e-5,
            "W held {frames} frames must orbit pitch by +{} (pie={pie}, vehicle={vehicle}), got pitch {pitch}",
            expected_travel(frames)
        );

        // A held: yaw -STEP_RAD per frame, pitch untouched.
        let mut state = test_state();
        state.pie_active = pie;
        state.pie_vehicle_live = vehicle;
        state.input.feed(InputEvent::KeyPressed(KeyCode::A));
        let (yaw, pitch) = hold_frames(&mut state, frames);
        let expected_yaw = DEFAULT_YAW - expected_travel(frames);
        println!(
            "unsuppressed (pie={pie}, vehicle={vehicle}) A x{frames}: yaw={yaw} pitch={pitch} (expected yaw {expected_yaw})"
        );
        assert!(
            (pitch - DEFAULT_PITCH).abs() < 1e-6,
            "A must not change pitch (pie={pie}, vehicle={vehicle}), got {pitch}"
        );
        assert!(
            (yaw - expected_yaw).abs() < 1e-5,
            "A held {frames} frames must orbit yaw by -{} (pie={pie}, vehicle={vehicle}), got yaw {yaw}",
            expected_travel(frames)
        );
    }
}

#[test]
fn arrows_still_orbit_while_pie_vehicle_live() {
    let frames = 3;
    let mut state = test_state();
    state.pie_active = true;
    state.pie_vehicle_live = true;
    // ArrowUp + ArrowLeft held together while W + A are also held
    // (driving): only the arrows may move the camera, exactly one
    // STEP_RAD per frame each — not two (the WASD keys are skipped).
    for key in [KeyCode::ArrowUp, KeyCode::ArrowLeft, KeyCode::W, KeyCode::A] {
        state.input.feed(InputEvent::KeyPressed(key));
    }
    let (yaw, pitch) = hold_frames(&mut state, frames);
    let expected_pitch = DEFAULT_PITCH + expected_travel(frames);
    let expected_yaw = DEFAULT_YAW - expected_travel(frames);
    println!(
        "arrows+WASD while driving x{frames}: yaw={yaw} pitch={pitch} (expected yaw {expected_yaw}, pitch {expected_pitch})"
    );
    assert!(
        (pitch - expected_pitch).abs() < 1e-5,
        "ArrowUp must orbit pitch +{} over {frames} frames while driving, got {pitch}",
        expected_travel(frames)
    );
    assert!(
        (yaw - expected_yaw).abs() < 1e-5,
        "ArrowLeft must orbit yaw -{} over {frames} frames while driving, got {yaw}",
        expected_travel(frames)
    );
}

#[test]
fn mouse_drag_orbit_unaffected_while_pie_vehicle_live() {
    let mut state = test_state();
    state.pie_active = true;
    state.pie_vehicle_live = true;
    let before = (state.yaw, state.pitch);
    // The viewport drag path applies the same drag delta the
    // keyboard path would; suppression must not touch it.
    apply_orbit_drag(&mut state, KEYBOARD_ORBIT_STEP, KEYBOARD_ORBIT_STEP);
    println!(
        "mouse drag while driving: before={before:?} after=({:?}, {:?})",
        state.yaw, state.pitch
    );
    assert!(
        (state.yaw - (before.0 + STEP_RAD)).abs() < 1e-5,
        "drag orbit yaw must still move while driving, got {}",
        state.yaw
    );
    assert!(
        (state.pitch - (before.1 + STEP_RAD)).abs() < 1e-5,
        "drag orbit pitch must still move while driving, got {}",
        state.pitch
    );
}

#[test]
fn reset_view_still_resets_while_pie_vehicle_live() {
    let mut state = test_state();
    state.pie_active = true;
    state.pie_vehicle_live = true;
    state.yaw = 1.2;
    state.pitch = -0.3;
    state.camera_target = Some([9.0, 9.0, 9.0]);
    state.input.feed(InputEvent::KeyPressed(KeyCode::R));
    frame(&mut state);
    assert_eq!(
        (state.yaw, state.pitch),
        (DEFAULT_YAW, DEFAULT_PITCH),
        "R reset must still work while driving"
    );
    assert_eq!(
        state.camera_target, None,
        "R reset must still clear the fit centre"
    );
}
