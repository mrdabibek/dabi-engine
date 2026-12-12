//! Headless tests for the editor animation transport slice:
//! the Viewport tab's play/pause/scrub/clip-pick state
//! (`EditorState::playback`, advanced by [`advance_playback`],
//! scrubbed by [`set_anim_time`], resolved through
//! [`active_clip`]) driving the posed viewport draws
//! ([`viewport_mesh_worlds`]) — the public paths the windowed
//! host (`main.rs`) uses. No window/GPU.
//!
//! The transport pre-dates this file (inline tests in
//! `src/lib.rs` cover the advance/wrap/clamp core and the
//! egui draw advancing by `predicted_dt`); these tests pin the
//! same contract through the public API, add the pure scrub
//! clamp (`set_anim_time`), and prove the draw-path effect:
//! scrubbing to mid-clip poses `BoxAnimated` draws differently
//! from `t = 0`, while a paused transport leaves time and draws
//! bit-identical across repeated getter/advance calls.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{AnimClip, AnimOutputs, AnimSampler, CanonicalScene, Interpolation};
use dabi_editor::{
    EditorState, LoadedScene, active_clip, advance_playback, clip_duration, draws_signature,
    load_scene, set_anim_time, viewport_mesh_worlds,
};

/// Fresh state backed by a unique, nonexistent temp settings
/// path (mirrors `gizmo_scale.rs`: loading a missing settings
/// file yields empty recents; the developer's real config is
/// never read).
fn test_editor_state() -> EditorState {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    EditorState::new_with_settings_path(
        std::env::temp_dir()
            .join(format!(
                "dabi-editor-anim-transport-{}-{n}",
                std::process::id()
            ))
            .join("settings.json"),
    )
}

/// One named clip whose duration is `duration` (sampler keys at
/// `0` and `duration`, mirroring the inline `scene_with_clip`
/// helper in `src/lib.rs`).
fn clip(name: &str, duration: f32) -> AnimClip {
    AnimClip {
        name: name.to_owned(),
        channels: vec![],
        samplers: vec![AnimSampler {
            times: vec![0.0, duration],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Translation(vec![[0.0; 3], [0.0; 3]]),
        }],
    }
}

fn scene_with_clips(clips: Vec<AnimClip>) -> CanonicalScene {
    CanonicalScene {
        animations: clips,
        ..CanonicalScene::default()
    }
}

fn box_animated_glb_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/BoxAnimated.glb")
}

/// Draws exactly as the windowed host computes them
/// (`main.rs::refresh_viewport_texture`, non-PIE branch):
/// clip/time getters on the state, then
/// [`viewport_mesh_worlds`].
fn draws_at(state: &EditorState, loaded: &LoadedScene) -> Vec<dabi_editor::MeshDraw> {
    let clip = active_clip(&loaded.scene, state);
    viewport_mesh_worlds(
        &loaded.scene,
        loaded,
        None,
        clip,
        state.playback.time,
        0.0,
        0.0,
        1.0,
    )
}

#[test]
fn fresh_transport_defaults_are_paused_first_clip_at_zero() {
    // Static first frame: a fresh state must reproduce the
    // pre-transport paused-at-t=0 pose exactly.
    let state = test_editor_state();
    assert!(!state.playback.playing);
    assert_eq!(state.playback.time.to_bits(), 0.0f32.to_bits());
    assert_eq!(state.playback.clip_index, 0);
}

#[test]
fn advance_accumulates_exact_steps_while_playing() {
    let scene = scene_with_clips(vec![clip("test", 2.0)]);
    let mut state = test_editor_state();
    state.playback.playing = true;
    for (steps, expected) in [0.1f32, 0.2, 0.3].iter().enumerate() {
        advance_playback(&mut state, &scene, 0.1);
        let step = steps + 1;
        assert!(
            (state.playback.time - expected).abs() < 1e-6,
            "after {step} x 0.1s steps: {} vs {expected}",
            state.playback.time
        );
    }
}

#[test]
fn advance_wraps_at_duration_like_the_runtime_loop() {
    // Same wrap math as `dabi_runtime::PlaybackState::advance`
    // (its docs state it mirrors the editor transport): add,
    // then `% duration` once past the end.
    let scene = scene_with_clips(vec![clip("test", 2.0)]);
    let mut state = test_editor_state();
    state.playback.playing = true;
    state.playback.time = 1.9;
    advance_playback(&mut state, &scene, 0.5);
    assert!(
        (state.playback.time - 0.4).abs() < 1e-6,
        "1.9 + 0.5 wraps mod 2.0 to 0.4, got {}",
        state.playback.time
    );
    // A large dt wraps repeatedly (single modulo).
    advance_playback(&mut state, &scene, 5.0);
    assert!(
        (state.playback.time - 1.4).abs() < 1e-5,
        "multi-wrap lands on 1.4, got {}",
        state.playback.time
    );
}

#[test]
fn advance_paused_and_bad_dt_are_noops() {
    let scene = scene_with_clips(vec![clip("test", 2.0)]);
    let mut state = test_editor_state();

    // Paused: unchanged.
    state.playback.time = 1.9;
    advance_playback(&mut state, &scene, 0.5);
    assert_eq!(state.playback.time.to_bits(), 1.9f32.to_bits());

    state.playback.playing = true;
    // Zero dt inside the clip: unchanged.
    advance_playback(&mut state, &scene, 0.0);
    assert_eq!(state.playback.time.to_bits(), 1.9f32.to_bits());
    // Negative / NaN / infinite dt: unchanged (documented
    // no-op, pinned here).
    for dt in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        advance_playback(&mut state, &scene, dt);
        assert_eq!(
            state.playback.time.to_bits(),
            1.9f32.to_bits(),
            "dt={dt} must be a no-op"
        );
    }
}

#[test]
fn advance_zero_duration_clip_pins_time_to_zero() {
    let scene = scene_with_clips(vec![AnimClip::default()]);
    assert_eq!(clip_duration(&scene.animations[0]), 0.0);
    let mut state = test_editor_state();
    state.playback.playing = true;
    // Starting at 0 stays at 0.
    advance_playback(&mut state, &scene, 0.5);
    assert_eq!(state.playback.time.to_bits(), 0.0f32.to_bits());
    // A stale time against a zero-duration clip pins to 0
    // (mirrors `PlaybackState::advance`).
    state.playback.time = 3.0;
    advance_playback(&mut state, &scene, 0.5);
    assert_eq!(state.playback.time.to_bits(), 0.0f32.to_bits());
}

#[test]
fn scrub_clamps_to_clip_range_and_preserves_playing() {
    let scene = scene_with_clips(vec![clip("test", 2.5)]);
    let mut state = test_editor_state();

    // Beyond the end clamps to the duration; playing preserved.
    state.playback.playing = true;
    set_anim_time(&mut state, &scene, 99.0);
    assert_eq!(state.playback.time.to_bits(), 2.5f32.to_bits());
    assert!(state.playback.playing, "scrub must not pause");

    // Negative clamps to 0; playing preserved.
    set_anim_time(&mut state, &scene, -3.0);
    assert_eq!(state.playback.time.to_bits(), 0.0f32.to_bits());
    assert!(state.playback.playing);

    // NaN maps to 0 (documented); +inf clamps to the duration.
    set_anim_time(&mut state, &scene, f32::NAN);
    assert_eq!(state.playback.time.to_bits(), 0.0f32.to_bits());
    set_anim_time(&mut state, &scene, f32::INFINITY);
    assert_eq!(state.playback.time.to_bits(), 2.5f32.to_bits());

    // In-range scrub is exact and keeps a paused state paused.
    state.playback.playing = false;
    set_anim_time(&mut state, &scene, 1.25);
    assert_eq!(state.playback.time.to_bits(), 1.25f32.to_bits());
    assert!(!state.playback.playing, "scrub must not resume");
}

#[test]
fn scrub_zero_duration_pins_and_no_clips_is_noop() {
    // Zero-duration clip: scrub pins to 0.
    let zero_scene = scene_with_clips(vec![AnimClip::default()]);
    let mut state = test_editor_state();
    state.playback.time = 3.0;
    set_anim_time(&mut state, &zero_scene, 1.0);
    assert_eq!(state.playback.time.to_bits(), 0.0f32.to_bits());

    // No clips: untouched (mirrors `advance_playback`).
    state.playback.time = 1.25;
    set_anim_time(&mut state, &CanonicalScene::default(), 0.5);
    assert_eq!(state.playback.time.to_bits(), 1.25f32.to_bits());
}

#[test]
fn active_clip_clamps_stale_index_and_none_without_clips() {
    let scene = scene_with_clips(vec![clip("first", 1.0), clip("second", 2.0)]);
    let mut state = test_editor_state();
    state.playback.clip_index = 99;
    // Effective index is the last clip (1), resolved at the
    // getter — the stored index is not rewritten.
    assert_eq!(
        active_clip(&scene, &state).map(|clip| clip.name.as_str()),
        Some("second")
    );
    assert_eq!(state.playback.clip_index, 99);

    state.playback.clip_index = 0;
    assert_eq!(
        active_clip(&scene, &state).map(|clip| clip.name.as_str()),
        Some("first")
    );
    assert_eq!(active_clip(&CanonicalScene::default(), &state), None);
}

#[test]
fn transport_mid_clip_poses_box_animated_differently_from_t_zero() {
    let loaded = load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
    let scene = &loaded.scene;
    assert_eq!(scene.animations.len(), 1, "BoxAnimated clip count");
    let duration = clip_duration(&scene.animations[0]);
    assert!(
        (duration - 3.708_33).abs() < 1e-3,
        "duration {duration} vs 3.70833 (manifest accessor fact)"
    );

    // t = 0 through the transport getters (fresh paused state).
    let state_zero = test_editor_state();
    let draws_zero = draws_at(&state_zero, &loaded);

    // Scrub to mid-clip through the pure scrub fn.
    let mid = duration * 0.5;
    let mut state_mid = test_editor_state();
    set_anim_time(&mut state_mid, scene, mid);
    assert!(
        (state_mid.playback.time - mid).abs() < 1e-6,
        "scrubbed time {} vs mid {mid}",
        state_mid.playback.time
    );
    let draws_mid = draws_at(&state_mid, &loaded);

    assert!(!draws_zero.is_empty(), "BoxAnimated must draw");
    assert_eq!(draws_mid.len(), draws_zero.len());
    let differing: Vec<usize> = draws_zero
        .iter()
        .zip(&draws_mid)
        .enumerate()
        .filter(|(_, (at_zero, at_mid))| {
            at_zero.world.to_cols_array().map(f32::to_bits)
                != at_mid.world.to_cols_array().map(f32::to_bits)
        })
        .map(|(index, _)| index)
        .collect();
    // Measured evidence (printed under --nocapture): which draw
    // indices pose differently at mid-clip.
    let max_world_delta = draws_zero
        .iter()
        .zip(&draws_mid)
        .flat_map(|(at_zero, at_mid)| {
            at_zero
                .world
                .to_cols_array()
                .into_iter()
                .zip(at_mid.world.to_cols_array())
                .map(|(zero, mid)| (zero - mid).abs())
        })
        .fold(0.0f32, f32::max);
    println!(
        "anim transport draw diffs: duration={duration} mid={mid} draws={} differing_indices={differing:?} max_world_abs_delta={max_world_delta}",
        draws_zero.len()
    );
    assert!(
        !differing.is_empty(),
        "mid-clip posing must change at least one draw world bit-wise"
    );
    assert!(max_world_delta > 0.0, "measured world delta must be > 0");
    assert_ne!(
        draws_signature(&draws_zero),
        draws_signature(&draws_mid),
        "draw signature must differ between t=0 and mid-clip"
    );
}

#[test]
fn paused_transport_does_not_advance_across_getter_calls() {
    let loaded = load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
    let scene = &loaded.scene;
    let mid = clip_duration(&scene.animations[0]) * 0.5;

    let mut state = test_editor_state();
    set_anim_time(&mut state, scene, mid);
    assert!(!state.playback.playing);

    let first_time_bits = state.playback.time.to_bits();
    let first_draws = draws_at(&state, &loaded);

    // Paused advance attempts (what the draw path does per
    // frame) must not move time or change the posed draws.
    advance_playback(&mut state, scene, 0.5);
    advance_playback(&mut state, scene, 0.5);
    let second_draws = draws_at(&state, &loaded);

    assert_eq!(state.playback.time.to_bits(), first_time_bits);
    assert_eq!(
        draws_signature(&first_draws),
        draws_signature(&second_draws)
    );

    // Sanity: flipping to playing does advance from the same
    // scrub point (0.5s, no wrap at mid-clip).
    state.playback.playing = true;
    advance_playback(&mut state, scene, 0.5);
    assert!(
        (state.playback.time - (mid + 0.5)).abs() < 1e-5,
        "playing advance from scrub point: {} vs {}",
        state.playback.time,
        mid + 0.5
    );
}
