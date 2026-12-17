//! Integration tests for runtime audio occlusion (graded
//! 3-ray penumbra; the first tests below pin the v1 behaviour
//! they supersede — a physics raycast fan from listener to
//! emitter attenuates the spatial distance gain, by
//! [`OCCLUDED_GAIN`] when fully blocked and by the graded
//! intermediate steps when an edge blocker covers only some of
//! the rays). Occlusion also drives a persistent low-pass
//! ([`occlusion_lowpass_cutoff`] / [`SpatialOcclusionFilter`]):
//! blocked audio is quieter *and* muffled, while the clear
//! (fraction 0) path bypasses the filter bit-exactly.
//! Headless/offline only — no audio device is opened; gains are
//! computed and rendered through the offline mixer exactly like
//! the in-lib spatial-audio tests.

use dabi_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsWorld};
use dabi_runtime::{
    OCCLUDED_GAIN, OCCLUSION_LOWPASS_CLOSED_HZ, OCCLUSION_LOWPASS_OPEN_HZ, RuntimeAudio,
    SpatialOcclusionFilter, occlusion_blocked_fraction, occlusion_gain, occlusion_gain_graded,
    occlusion_lowpass_cutoff, render_audio_chunk, spatial_pan_gain, spatial_pan_gain_occluded,
    update_spatial, update_spatial_occluded,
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
        occlusion_blocked_fraction: 0.0,
        occlusion_filter: SpatialOcclusionFilter::new(8000, 1),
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
    assert_eq!(audio.occlusion_blocked_fraction, 1.0);

    // Full block now also low-passes: the first 4-frame chunk starts
    // from the filter's zero state, so it is below the steady-state
    // scaled constant rather than equal to it (muffling, not gain
    // alone). The gain scale is still applied after the filter.
    let mut out = [0.0_f32; 4];
    assert_eq!(render_audio_chunk(&mut audio, &mut out), 4);
    assert_eq!(
        audio.occlusion_filter.active_cutoff_hz(),
        Some(OCCLUSION_LOWPASS_CLOSED_HZ)
    );
    assert!(out.iter().all(|s| s.is_finite()));
    assert!(
        out.iter().all(|s| s.abs() < 0.5 * expected),
        "low-pass step starts below DC steady state: {out:?}"
    );
    // Repeating 4-frame chunks re-voices `manual_audio`'s 4-sample
    // constant loop while filter state persists across chunks; the
    // low-pass has unity DC gain, so the steady state converges to the
    // exact occluded-gain scaled value.
    let mut steady = [0.0_f32; 4];
    for _ in 0..400 {
        assert_eq!(render_audio_chunk(&mut audio, &mut steady), 4);
    }
    for sample in steady {
        assert!(
            (sample - 0.5 * expected).abs() <= 1e-4,
            "occluded steady state {sample} vs 0.5*expected {}",
            0.5 * expected
        );
    }

    // Contrast: the same update without a world renders at the
    // plain distance gain, unfiltered and bit-exact.
    let mut clear = manual_audio();
    update_spatial(&mut clear, LISTENER, RIGHT, SOURCE);
    assert_eq!(clear.spatial_gain, base_gain);
    assert_eq!(clear.occlusion_blocked_fraction, 0.0);
    assert!(!clear.occlusion_filter.is_active());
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

// ---------------------------------------------------------------------------
// Occlusion low-pass muffling tests.
// ---------------------------------------------------------------------------

const TONE_RATE: u32 = 48_000;

/// Mono 48 kHz sine clip (1 s loop) in a prepared-shaped `RuntimeAudio`
/// (mixer at the clip's own rate/channels), spatial defaults identity.
#[allow(clippy::cast_possible_truncation)] // deliberate test-side f64->f32 math
fn tone_audio(freq_hz: f32, amplitude: f32) -> RuntimeAudio {
    let frames = TONE_RATE as usize;
    let samples: Vec<f32> = (0..frames)
        .map(|n| {
            let phase = std::f64::consts::TAU
                * f64::from(freq_hz)
                * f64::from(u32::try_from(n).unwrap_or(u32::MAX))
                / f64::from(TONE_RATE);
            (f64::from(amplitude) * phase.sin()) as f32
        })
        .collect();
    let pcm = dabi_audio::PcmData {
        sample_rate: TONE_RATE,
        channels: 1,
        samples,
    };
    let mut mixer = dabi_audio::Mixer::new(TONE_RATE, 1);
    let voice_id = mixer.add_voice(pcm.clone(), 1.0);
    RuntimeAudio {
        mixer,
        source_rate: TONE_RATE,
        source_channels: 1,
        pushed_frames: 0,
        decoded_frames: pcm.samples.len(),
        loop_pcm: pcm,
        voice_id: Some(voice_id),
        spatial_pan: 0.0,
        spatial_gain: 1.0,
        occlusion_blocked_fraction: 0.0,
        occlusion_filter: SpatialOcclusionFilter::new(TONE_RATE, 1),
    }
}

/// Render `total_frames` mono frames in chunks of `chunk_frames` via
/// [`render_audio_chunk`], collecting output.
fn render_frames(audio: &mut RuntimeAudio, total_frames: usize, chunk_frames: usize) -> Vec<f32> {
    let channels = usize::from(audio.mixer.channels.max(1));
    let mut out = Vec::with_capacity(total_frames * channels);
    let mut scratch = vec![0.0_f32; chunk_frames * channels];
    let mut done = 0_usize;
    while done < total_frames {
        let want = (total_frames - done).min(chunk_frames);
        let slice = &mut scratch[..want * channels];
        let rendered = render_audio_chunk(audio, slice);
        out.extend_from_slice(&slice[..rendered * channels]);
        done += rendered;
        if rendered == 0 {
            break;
        }
    }
    out
}

fn window_rms(samples: &[f32], start: usize, len: usize) -> f64 {
    let window = &samples[start..start + len];
    let sum_sq: f64 = window
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / f64::from(u32::try_from(len).unwrap_or(u32::MAX))).sqrt()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|s| s.to_bits()).collect()
}

fn noise_signal(len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut x = 0.37_f32;
    for _ in 0..len {
        out.push(x);
        x = x * 0.93 - 0.11;
    }
    out
}

#[test]
fn pure_occlusion_lowpass_cutoff_and_fraction_tables() {
    // Bypass contract: zero/negative/non-finite fraction -> None.
    assert_eq!(occlusion_lowpass_cutoff(0.0), None);
    assert_eq!(occlusion_lowpass_cutoff(-0.25), None);
    assert_eq!(occlusion_lowpass_cutoff(f32::NAN), None);
    assert_eq!(occlusion_lowpass_cutoff(f32::INFINITY), None);
    assert_eq!(occlusion_lowpass_cutoff(f32::NEG_INFINITY), None);

    // Exact endpoints: full block = closed cutoff, >1 clamps.
    assert_eq!(
        occlusion_lowpass_cutoff(1.0),
        Some(OCCLUSION_LOWPASS_CLOSED_HZ)
    );
    assert_eq!(occlusion_lowpass_cutoff(1.5), Some(800.0));
    assert_eq!(OCCLUSION_LOWPASS_OPEN_HZ, 20_000.0);
    assert_eq!(OCCLUSION_LOWPASS_CLOSED_HZ, 800.0);

    // Log-domain interpolation: midpoint open*(0.04)^0.5 = 4 kHz.
    let half = occlusion_lowpass_cutoff(0.5).expect("0.5 is active");
    println!("occlusion cutoff @ f=0.5: {half} Hz (expect ~4000)");
    assert!((half - 4000.0).abs() < 0.5, "half cutoff {half}");

    // One-of-three penumbra rays blocked: open * 0.04^(1/3).
    let third = occlusion_lowpass_cutoff(1.0 / 3.0).expect("1/3 is active");
    let expected_third = 20_000.0_f64 * (800.0_f64 / 20_000.0_f64).powf(1.0 / 3.0);
    println!("occlusion cutoff @ f=1/3: {third} Hz (expected {expected_third:.4})");
    assert!(
        (f64::from(third) - expected_third).abs() < 0.05,
        "third cutoff {third} vs {expected_third}"
    );

    // Strictly monotonic decreasing in between the endpoints.
    let mut previous = OCCLUSION_LOWPASS_OPEN_HZ;
    for fraction in [0.05_f32, 0.1, 0.25, 0.5, 0.75, 0.99] {
        let cutoff = occlusion_lowpass_cutoff(fraction).expect("positive finite active");
        assert!(cutoff > OCCLUSION_LOWPASS_CLOSED_HZ);
        assert!(
            cutoff < previous,
            "cutoff must decrease: {previous} -> {cutoff}"
        );
        assert!(cutoff < OCCLUSION_LOWPASS_OPEN_HZ);
        previous = cutoff;
    }

    // Shared blocked-fraction table (one fraction drives gain + filter).
    assert_eq!(occlusion_blocked_fraction(0, 3), 0.0);
    assert!((occlusion_blocked_fraction(1, 3) - 1.0 / 3.0).abs() < 1e-7);
    assert!((occlusion_blocked_fraction(2, 3) - 2.0 / 3.0).abs() < 1e-7);
    assert_eq!(occlusion_blocked_fraction(3, 3), 1.0);
    assert_eq!(occlusion_blocked_fraction(9, 3), 1.0);
    assert_eq!(occlusion_blocked_fraction(0, 0), 0.0);
    assert_eq!(occlusion_blocked_fraction(3, 0), 0.0);
    // Gain relation remains unchanged.
    assert_eq!(occlusion_gain_graded(0, 3), 1.0);
    assert_eq!(occlusion_gain_graded(1, 3), 0.75);
    assert_eq!(occlusion_gain_graded(2, 3), 0.5);
    assert_eq!(occlusion_gain_graded(3, 3), OCCLUDED_GAIN);
}

#[test]
fn spatial_occlusion_filter_bypass_reset_and_state_semantics() {
    let mut filter = SpatialOcclusionFilter::new(TONE_RATE, 2);
    assert!(!filter.is_active());
    assert_eq!(filter.active_cutoff_hz(), None);

    // Inactive bypass is bit-exact for arbitrary samples.
    let input = noise_signal(12);
    let mut out = input.clone();
    filter.process_interleaved(&mut out);
    assert_eq!(bits(&out), bits(&input));
    filter.configure(0.0);
    let mut out = input.clone();
    filter.process_interleaved(&mut out);
    assert_eq!(bits(&out), bits(&input), "fraction 0 must stay bit-exact");

    // Full block activates the 800 Hz low-pass.
    filter.configure(1.0);
    assert!(filter.is_active());
    assert_eq!(filter.active_cutoff_hz(), Some(800.0));
    let mut filtered = noise_signal(64);
    let raw = filtered.clone();
    filter.process_interleaved(&mut filtered);
    assert!(filtered.iter().all(|s| s.is_finite()));
    assert_ne!(
        bits(&filtered),
        bits(&raw),
        "active low-pass must alter samples"
    );

    // Trailing partial frame untouched (3 samples = 1 stereo frame + 1).
    let mut partial = [0.25_f32, -0.25, 0.5];
    filter.process_interleaved(&mut partial);
    assert_eq!(partial[2].to_bits(), 0.5_f32.to_bits());

    // Identical cutoff re-configure is a no-op (state preserved): clone
    // after warm-up, re-configure one copy and compare continuation.
    filter.configure(1.0);
    let mut warm_a = filter.clone();
    let mut warm_b = filter.clone();
    warm_b.configure(1.0);
    let mut buf_a = noise_signal(32);
    let mut buf_b = buf_a.clone();
    warm_a.process_interleaved(&mut buf_a);
    warm_b.process_interleaved(&mut buf_b);
    assert_eq!(
        bits(&buf_a),
        bits(&buf_b),
        "same cutoff must not reset state"
    );

    // Bypass resets state: re-enabling matches a fresh filter configured
    // at the same cutoff (zero-start response), not the warmed filter.
    let mut reused = SpatialOcclusionFilter::new(TONE_RATE, 1);
    reused.configure(1.0);
    let mut warm = vec![0.5_f32; 128];
    reused.process_interleaved(&mut warm);
    reused.configure(0.0);
    assert!(!reused.is_active());
    assert_eq!(reused.active_cutoff_hz(), None);
    let mut bypass_check = input.clone();
    reused.process_interleaved(&mut bypass_check);
    assert_eq!(
        bits(&bypass_check),
        bits(&input),
        "cleared bypass bit-exact"
    );

    let probe = noise_signal(96);
    reused.configure(1.0);
    let mut from_reused = probe.clone();
    reused.process_interleaved(&mut from_reused);
    let mut fresh = SpatialOcclusionFilter::new(TONE_RATE, 1);
    fresh.configure(1.0);
    let mut from_fresh = probe.clone();
    fresh.process_interleaved(&mut from_fresh);
    assert_eq!(
        bits(&from_reused),
        bits(&from_fresh),
        "bypass must reset filter state for a clean re-enable"
    );

    // Intermediate fraction picks an intermediate cutoff; invalid
    // sample rate degrades to bit-exact bypass.
    let mut mid = SpatialOcclusionFilter::new(TONE_RATE, 1);
    mid.configure(0.5);
    assert_eq!(mid.active_cutoff_hz(), occlusion_lowpass_cutoff(0.5));
    assert!(mid.is_active());

    let mut zero_rate = SpatialOcclusionFilter::new(0, 1);
    zero_rate.configure(1.0);
    assert!(!zero_rate.is_active());
    let mut untouched = input.clone();
    zero_rate.process_interleaved(&mut untouched);
    assert_eq!(bits(&untouched), bits(&input));
}

/// Render a 48 kHz tone through the runtime path (clear vs occluded with
/// `world`) and return `(filter_ratio, blocked_fraction, gain_ratio)`:
/// `filter_ratio` is the occluded/clear steady-state RMS ratio divided by
/// the occluded/clear gain ratio, i.e. the pure low-pass magnitude at
/// `freq_hz`. Also proves the clear path is bit-exact `input * gain`.
#[allow(clippy::cast_possible_truncation)] // test-side f64->f32 ratio reporting
fn render_occlusion_filter_ratio(freq_hz: f32, world: &PhysicsWorld) -> (f32, f32, f32) {
    let total_frames = 19_200; // 0.4 s
    let mut occluded = tone_audio(freq_hz, 0.5);
    update_spatial_occluded(&mut occluded, LISTENER, PERP_RIGHT, SOURCE, Some(world));
    let fraction = occluded.occlusion_blocked_fraction;
    let mut clear = tone_audio(freq_hz, 0.5);
    update_spatial(&mut clear, LISTENER, PERP_RIGHT, SOURCE);
    assert_eq!(clear.occlusion_blocked_fraction, 0.0);

    let occ_out = render_frames(&mut occluded, total_frames, 1024);
    let clear_out = render_frames(&mut clear, total_frames, 1024);
    assert_eq!(occ_out.len(), total_frames);
    assert_eq!(clear_out.len(), total_frames);

    // Clear path is bit-exact voice * spatial_gain (filter bypassed).
    for (n, &sample) in clear_out.iter().enumerate() {
        let expected = clear.loop_pcm.samples[n] * clear.spatial_gain;
        assert_eq!(
            sample.to_bits(),
            expected.to_bits(),
            "clear render must be bit-exact at frame {n}"
        );
    }

    // Skip 100 ms warm-up (low-pass settling), measure 100 ms.
    let occ_rms = window_rms(&occ_out, 4800, 4800);
    let clear_rms = window_rms(&clear_out, 4800, 4800);
    let gain_ratio = f64::from(occluded.spatial_gain) / f64::from(clear.spatial_gain);
    let expected_gain_ratio = f64::from(1.0 - fraction * (1.0 - OCCLUDED_GAIN));
    assert!(
        (gain_ratio - expected_gain_ratio).abs() < 1e-6,
        "gain ratio must match 1 - f*(1 - OCCLUDED_GAIN): {gain_ratio} vs {expected_gain_ratio}"
    );
    let filter_ratio = occ_rms / (clear_rms * gain_ratio);
    (filter_ratio as f32, fraction, gain_ratio as f32)
}

#[test]
fn occlusion_filter_muffles_highs_more_than_lows_in_render_path() {
    let full_wall = world_with_optional_wall(Some(2.5));

    let (ratio_4k, fraction_full, gain_ratio_full) =
        render_occlusion_filter_ratio(4000.0, &full_wall);
    let (ratio_200, fraction_full_low, _) = render_occlusion_filter_ratio(200.0, &full_wall);
    println!(
        "full block (f={fraction_full}, cutoff 800 Hz): 4 kHz filter ratio={ratio_4k:.5} ({:.2} dB), 200 Hz filter ratio={ratio_200:.5} ({:.3} dB), gain ratio={gain_ratio_full}",
        20.0 * f64::from(ratio_4k).log10(),
        20.0 * f64::from(ratio_200).log10()
    );
    assert_eq!(fraction_full, 1.0);
    assert_eq!(fraction_full_low, 1.0);
    assert!(
        ratio_4k < 0.15,
        "4 kHz must be strongly muffled by the 800 Hz low-pass: {ratio_4k}"
    );
    assert!(
        (0.8..=1.2).contains(&ratio_200),
        "200 Hz should pass the low-pass nearly unchanged: {ratio_200}"
    );
    // Frequency-selective proof: highs reduced far more than lows on
    // the same render path and gain factor.
    assert!(ratio_4k < ratio_200 * 0.2);

    // Partial penumbra: the existing half-block box blocks 1/3 of the
    // fan rays -> fraction 1/3 -> ~6.8 kHz cutoff -> 4 kHz barely
    // attenuated (less than full block, still slightly reduced).
    let partial_world = world_with_box(Some(box_at([2.5, 1.0, 1.05], [0.25, 2.0, 1.0])));
    let (ratio_4k_partial, fraction_partial, gain_ratio_partial) =
        render_occlusion_filter_ratio(4000.0, &partial_world);
    let partial_cutoff = occlusion_lowpass_cutoff(fraction_partial).expect("partial active");
    println!(
        "partial block (f={fraction_partial}, cutoff {partial_cutoff:.1} Hz): 4 kHz filter ratio={ratio_4k_partial:.5}, gain ratio={gain_ratio_partial}"
    );
    assert!((fraction_partial - 1.0 / 3.0).abs() < 1e-6);
    assert!((gain_ratio_partial - 0.75).abs() < 1e-6);
    assert!(
        ratio_4k_partial > 0.8 && ratio_4k_partial < 1.05,
        "1/3 blocked should only lightly filter 4 kHz: {ratio_4k_partial}"
    );
    assert!(
        ratio_4k_partial > ratio_4k * 3.0,
        "full block must muffle 4 kHz much more than partial: full={ratio_4k}, partial={ratio_4k_partial}"
    );

    // Open (miss) world: fraction 0 and untouched bypass at both tones.
    let empty = world_with_optional_wall(None);
    let mut open = tone_audio(4000.0, 0.5);
    update_spatial_occluded(&mut open, LISTENER, PERP_RIGHT, SOURCE, Some(&empty));
    assert_eq!(open.occlusion_blocked_fraction, 0.0);
    let open_out = render_frames(&mut open, 4800, 1024);
    for (n, &sample) in open_out.iter().enumerate() {
        let expected = open.loop_pcm.samples[n] * open.spatial_gain;
        assert_eq!(sample.to_bits(), expected.to_bits());
    }
}

#[test]
fn occlusion_filter_state_persists_across_chunks_and_clears_bit_exactly() {
    let world = world_with_optional_wall(Some(2.5));
    let total_frames = 16_384;

    let mut single = tone_audio(4000.0, 0.5);
    update_spatial_occluded(&mut single, LISTENER, PERP_RIGHT, SOURCE, Some(&world));
    let single_out = render_frames(&mut single, total_frames, total_frames);

    let mut chunked = tone_audio(4000.0, 0.5);
    update_spatial_occluded(&mut chunked, LISTENER, PERP_RIGHT, SOURCE, Some(&world));
    let chunked_out = render_frames(&mut chunked, total_frames, 1024);

    assert_eq!(single_out.len(), total_frames);
    assert_eq!(chunked_out.len(), total_frames);
    assert_eq!(
        bits(&single_out),
        bits(&chunked_out),
        "per-chunk configure with unchanged cutoff must preserve filter state bit-exactly"
    );

    // Occluded -> clear transition: next chunk is bit-exact pure
    // voice * spatial_gain, and the filter resets to inactive bypass.
    let mut transition = tone_audio(4000.0, 0.5);
    update_spatial_occluded(&mut transition, LISTENER, PERP_RIGHT, SOURCE, Some(&world));
    let mut first = vec![0.0_f32; 1024];
    assert_eq!(render_audio_chunk(&mut transition, &mut first), 1024);
    assert!(transition.occlusion_filter.is_active());
    let occluded_expected_same_gain: Vec<f32> = (0..1024)
        .map(|n| transition.loop_pcm.samples[n] * transition.spatial_gain)
        .collect();
    assert_ne!(
        bits(&first),
        bits(&occluded_expected_same_gain),
        "occluded chunk must be filtered, not just scaled"
    );

    update_spatial(&mut transition, LISTENER, PERP_RIGHT, SOURCE);
    assert_eq!(transition.occlusion_blocked_fraction, 0.0);
    let mut second = vec![0.0_f32; 1024];
    assert_eq!(render_audio_chunk(&mut transition, &mut second), 1024);
    assert!(!transition.occlusion_filter.is_active());
    let gain = transition.spatial_gain;
    for (i, &sample) in second.iter().enumerate() {
        let expected = transition.loop_pcm.samples[1024 + i] * gain;
        assert_eq!(
            sample.to_bits(),
            expected.to_bits(),
            "post-clear chunk must be bit-exact at frame {i}"
        );
    }
}
