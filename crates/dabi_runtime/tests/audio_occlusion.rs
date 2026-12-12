//! Integration tests for runtime audio occlusion (graded
//! 3-ray penumbra; the first tests below pin the v1 behaviour
//! they supersede — a physics raycast fan from listener to
//! emitter attenuates the spatial distance gain, by
//! [`OCCLUDED_GAIN`] when fully blocked and by the graded
//! intermediate steps when an edge blocker covers only some of
//! the rays). Headless/offline only — no audio device is
//! opened; gains are computed and rendered through the offline
//! mixer exactly like the in-lib spatial-audio tests.

use dabi_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsWorld};
use dabi_runtime::{
    OCCLUDED_GAIN, RuntimeAudio, occlusion_gain, occlusion_gain_graded, render_audio_chunk,
    spatial_pan_gain, spatial_pan_gain_occluded, update_spatial, update_spatial_occluded,
};

const LISTENER: [f32; 3] = [0.0, 1.0, 0.0];
const RIGHT: [f32; 3] = [1.0, 0.0, 0.0];
const SOURCE: [f32; 3] = [5.0, 1.0, 0.0];

fn wall_at(x: f32) -> BodyDesc {
    BodyDesc {
        position: [x, 1.0, 0.0],
        kind: BodyKind::Static,
        shape: ColliderShape::Cuboid {
            half_extents: [0.25, 2.0, 2.0],
        },
        ..Default::default()
    }
}

/// Physics world stepped once after spawning (the facade's
/// query broad-phase reflects the last step), optionally with a
/// wall centred at `wall_x` (faces at `x - 0.25` / `x + 0.25`).
fn world_with_optional_wall(wall_x: Option<f32>) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    if let Some(x) = wall_x {
        world.spawn_body(&wall_at(x)).expect("wall spawns");
    }
    world.step_fixed();
    world
}

/// Manually built mono audio state (the layout the in-lib spatial
/// tests construct): a stereo-capable mixer is not needed — the
/// gain post-scale in `render_audio_chunk` is what is asserted.
fn manual_audio() -> RuntimeAudio {
    let pcm = dabi_audio::PcmData {
        sample_rate: 8000,
        channels: 1,
        samples: vec![0.5; 4],
    };
    let mut mixer = dabi_audio::Mixer::new(8000, 1);
    let voice_id = mixer.add_voice(pcm.clone(), 1.0);
    RuntimeAudio {
        mixer,
        source_rate: 8000,
        source_channels: 1,
        pushed_frames: 0,
        decoded_frames: pcm.samples.len(),
        loop_pcm: pcm,
        voice_id: Some(voice_id),
        spatial_pan: 0.0,
        spatial_gain: 1.0,
    }
}

#[test]
fn pure_occlusion_gain_table() {
    // No hit: clear path.
    assert_eq!(occlusion_gain(None, 5.0), 1.0);
    // Hit well before the emitter: occluded factor, and applied
    // on a base gain it is exactly base * OCCLUDED_GAIN.
    let base = 1.0 / 1.75; // dist-5 spatial gain
    assert_eq!(occlusion_gain(Some(2.25), 5.0), OCCLUDED_GAIN);
    assert_eq!(base * occlusion_gain(Some(2.25), 5.0), base * OCCLUDED_GAIN);
    // Hit beyond the emitter: no occlusion.
    assert_eq!(occlusion_gain(Some(9.0), 5.0), 1.0);
    // Hit exactly at the emitter distance, and within the 0.5 m
    // emitter epsilon short of it: the emitter's own supporting
    // geometry, not a blocker.
    assert_eq!(occlusion_gain(Some(5.0), 5.0), 1.0);
    assert_eq!(occlusion_gain(Some(4.6), 5.0), 1.0);
    // Just outside the emitter epsilon: occludes.
    assert_eq!(occlusion_gain(Some(4.4), 5.0), OCCLUDED_GAIN);
    // Start-inside/numerical guard: hits under 0.05 m never
    // occlude, but a real close wall at 0.3 m does.
    assert_eq!(occlusion_gain(Some(0.03), 5.0), 1.0);
    assert_eq!(occlusion_gain(Some(0.3), 5.0), OCCLUDED_GAIN);
    // Non-finite inputs: no occlusion decision (spatial gain
    // already silences non-finite geometry upstream).
    assert_eq!(occlusion_gain(Some(f32::NAN), 5.0), 1.0);
    assert_eq!(occlusion_gain(Some(2.0), f32::NAN), 1.0);
}

#[test]
fn world_wall_occludes_emitter_gain() {
    let (base_pan, base_gain) = spatial_pan_gain(LISTENER, RIGHT, SOURCE);
    // dist 5 -> 1 / (1 + 0.15*5)
    assert!((base_gain - 1.0 / 1.75).abs() <= 1e-6, "base {base_gain}");

    // Wall between listener (x=0) and emitter (x=5), face at 2.25.
    let world = world_with_optional_wall(Some(2.5));
    let (pan, gain) = spatial_pan_gain_occluded(LISTENER, RIGHT, SOURCE, Some(&world));
    println!(
        "occluded: pan={pan} gain={gain} (base {base_gain}) ratio={}",
        gain / base_gain
    );
    assert_eq!(pan, base_pan, "occlusion must not change pan in v1");
    assert_eq!(gain, base_gain * OCCLUDED_GAIN);

    // No wall: exactly the unoccluded gain.
    let empty = world_with_optional_wall(None);
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, RIGHT, SOURCE, Some(&empty)),
        (base_pan, base_gain)
    );

    // Wall face within the emitter epsilon of the source
    // (4.75 vs source distance 5.0): supporting geometry, clear.
    let at_source = world_with_optional_wall(Some(5.0));
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, RIGHT, SOURCE, Some(&at_source)),
        (base_pan, base_gain)
    );

    // Close wall: face 0.3 m from the listener still occludes
    // (only sub-0.05 m numerical hits are ignored).
    let close = world_with_optional_wall(Some(0.55));
    let (pan, gain) = spatial_pan_gain_occluded(LISTENER, RIGHT, SOURCE, Some(&close));
    println!("close-wall occluded: pan={pan} gain={gain} (base {base_gain})");
    assert_eq!(pan, base_pan);
    assert_eq!(gain, base_gain * OCCLUDED_GAIN);
}

#[test]
fn no_world_path_matches_pre_occlusion_behaviour() {
    // Degraded path: no physics world supplied.
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, RIGHT, SOURCE, None),
        spatial_pan_gain(LISTENER, RIGHT, SOURCE)
    );

    // The delegating `update_spatial` and the explicit-None
    // occluded update store identical pan/gain.
    let mut plain = manual_audio();
    update_spatial(&mut plain, LISTENER, RIGHT, SOURCE);
    let mut degraded = manual_audio();
    update_spatial_occluded(&mut degraded, LISTENER, RIGHT, SOURCE, None);
    assert_eq!(plain.spatial_pan, degraded.spatial_pan);
    assert_eq!(plain.spatial_gain, degraded.spatial_gain);
}

#[test]
fn update_spatial_occluded_stores_and_renders_occluded_gain() {
    let (_base_pan, base_gain) = spatial_pan_gain(LISTENER, RIGHT, SOURCE);
    let world = world_with_optional_wall(Some(2.5));

    let mut audio = manual_audio();
    update_spatial_occluded(&mut audio, LISTENER, RIGHT, SOURCE, Some(&world));
    let expected = base_gain * OCCLUDED_GAIN;
    println!(
        "stored occluded spatial_gain={} (base {base_gain})",
        audio.spatial_gain
    );
    assert_eq!(audio.spatial_gain, expected);
    assert_eq!(audio.spatial_pan, 1.0);

    // The rendered chunk is post-scaled by the occluded gain.
    let mut out = [0.0_f32; 4];
    assert_eq!(render_audio_chunk(&mut audio, &mut out), 4);
    assert_eq!(out, [0.5 * expected; 4]);

    // Contrast: the same update without a world renders at the
    // plain distance gain.
    let mut clear = manual_audio();
    update_spatial(&mut clear, LISTENER, RIGHT, SOURCE);
    assert_eq!(clear.spatial_gain, base_gain);
    let mut clear_out = [0.0_f32; 4];
    assert_eq!(render_audio_chunk(&mut clear, &mut clear_out), 4);
    assert_eq!(clear_out, [0.5 * base_gain; 4]);
}

// ---------------------------------------------------------------------------
// Graded penumbra (3-ray fan) tests.
//
// The pre-existing tests above use RIGHT = [1, 0, 0], which is
// *parallel* to the listener -> source direction ([1, 0, 0]
// here): its perpendicular component is zero, so the penumbra
// degenerates to the single centre ray and those tests pin the
// v1 numbers bit-for-bit (full block ×0.25, emitter-epsilon
// wall ×1.0, close wall ×0.25). The tests below use a genuine
// listener frame: source dead ahead (+X) and
// PERP_RIGHT = [0, 0, -1], perpendicular to the source
// direction, so the two penumbra origins are
// listener ± right*0.35 = (0, 1, -0.35) and (0, 1, +0.35), and
// all three fan rays converge on SOURCE = (5, 1, 0). Along a
// fan ray to the wall slab x ∈ [2.25, 2.75] the z coordinate is
//   centre ray:      z = 0
//   origin z = -0.35: z = -0.35 + 0.07*x  ∈ [-0.1925, -0.1575]
//   origin z = +0.35: z = +0.35 - 0.07*x  ∈ [+0.1575, +0.1925]
// and the offset rays are sqrt(5^2 + 0.35^2) ≈ 5.0122 m long
// (vs 5.0 m for the centre ray).
// ---------------------------------------------------------------------------

/// Listener-right perpendicular to the listener -> source axis,
/// so the penumbra origins spread laterally in z.
const PERP_RIGHT: [f32; 3] = [0.0, 0.0, -1.0];

fn box_at(position: [f32; 3], half_extents: [f32; 3]) -> BodyDesc {
    BodyDesc {
        position,
        kind: BodyKind::Static,
        shape: ColliderShape::Cuboid { half_extents },
        ..Default::default()
    }
}

fn world_with_box(desc: Option<BodyDesc>) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    if let Some(desc) = desc {
        world.spawn_body(&desc).expect("box spawns");
    }
    world.step_fixed();
    world
}

#[test]
fn pure_occlusion_gain_graded_table() {
    // 3-ray penumbra ladder: exact IEEE values.
    assert_eq!(occlusion_gain_graded(0, 3), 1.0);
    assert_eq!(occlusion_gain_graded(1, 3), 0.75);
    assert_eq!(occlusion_gain_graded(2, 3), 0.5);
    assert_eq!(occlusion_gain_graded(3, 3), OCCLUDED_GAIN);
    // Single-ray (fallback) shape matches the v1 predicate ends.
    assert_eq!(occlusion_gain_graded(0, 1), 1.0);
    assert_eq!(occlusion_gain_graded(1, 1), OCCLUDED_GAIN);
    assert_eq!(occlusion_gain_graded(1, 2), 0.625);
    // blocked > total clamps to fully blocked, never below
    // OCCLUDED_GAIN and never a panic.
    assert_eq!(occlusion_gain_graded(4, 3), OCCLUDED_GAIN);
    assert_eq!(occlusion_gain_graded(u32::MAX, 3), OCCLUDED_GAIN);
    // No rays: no occlusion decision.
    assert_eq!(occlusion_gain_graded(0, 0), 1.0);
    assert_eq!(occlusion_gain_graded(3, 0), 1.0);
}

#[test]
fn graded_full_block_and_miss_all() {
    let (base_pan, base_gain) = spatial_pan_gain(LISTENER, PERP_RIGHT, SOURCE);
    assert_eq!(base_pan, 0.0, "source dead ahead pans centre");
    assert!((base_gain - 1.0 / 1.75).abs() <= 1e-6, "base {base_gain}");

    // Full block: the wide wall (x ∈ [2.25, 2.75], z ∈ [-2, 2])
    // intercepts all three fan rays (z at the wall within
    // ±0.2 m), so the multiplier is exactly the v1 0.25.
    let world = world_with_optional_wall(Some(2.5));
    let (pan, gain) = spatial_pan_gain_occluded(LISTENER, PERP_RIGHT, SOURCE, Some(&world));
    println!(
        "graded full block: pan={pan} gain={gain} (base {base_gain}) ratio={}",
        gain / base_gain
    );
    assert_eq!(pan, base_pan, "occlusion must not change pan");
    assert_eq!(gain, base_gain * OCCLUDED_GAIN);
    assert!((gain / base_gain - 0.25).abs() <= 1e-6);

    // Miss all: no geometry intercepts any ray.
    let empty = world_with_optional_wall(None);
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, PERP_RIGHT, SOURCE, Some(&empty)),
        (base_pan, base_gain)
    );
}

#[test]
fn graded_half_block_one_ray() {
    let (base_pan, base_gain) = spatial_pan_gain(LISTENER, PERP_RIGHT, SOURCE);

    // Wall covering only the +z side: centre (2.5, 1, 1.05),
    // half extents (0.25, 2, 1) → x ∈ [2.25, 2.75],
    // z ∈ [0.05, 2.05], y ∈ [-1, 3]. Hand-computed fan paths
    // through the slab (see the section header): the +z-origin
    // ray passes at z ∈ [0.1575, 0.1925] → inside the wall,
    // blocked; the centre ray runs at z = 0 → misses the z ≥
    // 0.05 face by 0.05 m; the -z-origin ray runs at
    // z ∈ [-0.1925, -0.1575] → misses. Exactly 1 of 3 blocked,
    // so the multiplier is 1 - (1/3)*(1 - 0.25) = 0.75.
    let world = world_with_box(Some(box_at([2.5, 1.0, 1.05], [0.25, 2.0, 1.0])));
    let (pan, gain) = spatial_pan_gain_occluded(LISTENER, PERP_RIGHT, SOURCE, Some(&world));
    let ratio = gain / base_gain;
    println!(
        "graded half block: pan={pan} gain={gain} (base {base_gain}) ratio={ratio} (expect 0.75)"
    );
    assert_eq!(pan, base_pan);
    assert_eq!(gain, base_gain * 0.75);
    assert!((ratio - 0.75).abs() <= 1e-6, "ratio {ratio}");
}

#[test]
fn graded_epsilon_wall_near_emitter_still_clear() {
    let (base_pan, base_gain) = spatial_pan_gain(LISTENER, PERP_RIGHT, SOURCE);

    // Wall centred on the emitter (x ∈ [4.75, 5.25]): the centre
    // ray hits its face at 4.75 m, within the 0.5 m emitter
    // epsilon of the 5.0 m source distance. The fan rays are
    // 5.0122 m long and hit the face at ≈4.762 m — also within
    // *their own* epsilon (5.0122 - 0.5 = 4.5122). All three
    // rays read clear (supporting geometry), multiplier 1.0.
    let at_source = world_with_optional_wall(Some(5.0));
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, PERP_RIGHT, SOURCE, Some(&at_source)),
        (base_pan, base_gain)
    );

    // Just outside the epsilon for every ray: face at 4.4 m.
    // Centre hit 4.4 < 4.5 blocked; fan hits ≈4.411 < 4.5122
    // blocked. All three blocked → exactly ×OCCLUDED_GAIN.
    let outside = world_with_optional_wall(Some(4.65));
    let (pan, gain) = spatial_pan_gain_occluded(LISTENER, PERP_RIGHT, SOURCE, Some(&outside));
    println!(
        "graded epsilon outside: pan={pan} gain={gain} (base {base_gain}) ratio={}",
        gain / base_gain
    );
    assert_eq!(pan, base_pan);
    assert_eq!(gain, base_gain * OCCLUDED_GAIN);
}

#[test]
fn zero_right_falls_back_to_centre_ray() {
    // Zero listener-right: pan is 0 at the distance gain (the
    // finite-vector path in `spatial_pan_gain`), and the
    // penumbra has no lateral axis, so occlusion degenerates
    // to the v1 single centre ray: full wall ×0.25, open ×1.0.
    let zero_right = [0.0, 0.0, 0.0];
    let (base_pan, base_gain) = spatial_pan_gain(LISTENER, zero_right, SOURCE);
    assert_eq!(base_pan, 0.0);
    assert!((base_gain - 1.0 / 1.75).abs() <= 1e-6, "base {base_gain}");

    let wall = world_with_optional_wall(Some(2.5));
    let (pan, gain) = spatial_pan_gain_occluded(LISTENER, zero_right, SOURCE, Some(&wall));
    assert_eq!(pan, base_pan);
    assert_eq!(gain, base_gain * OCCLUDED_GAIN);

    let empty = world_with_optional_wall(None);
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, zero_right, SOURCE, Some(&empty)),
        (base_pan, base_gain)
    );

    // Non-finite right: `spatial_pan_gain` silences upstream
    // and the occluded path must not resurrect gain or panic.
    assert_eq!(
        spatial_pan_gain_occluded(LISTENER, [f32::NAN, 0.0, 0.0], SOURCE, Some(&wall)),
        (0.0, 0.0)
    );
}
