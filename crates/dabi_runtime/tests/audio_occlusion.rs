//! Integration tests for runtime audio occlusion (binary v1):
//! a physics raycast from listener to emitter attenuates the
//! spatial distance gain by [`OCCLUDED_GAIN`] when a collider
//! blocks the path. Headless/offline only — no audio device is
//! opened; gains are computed and rendered through the offline
//! mixer exactly like the in-lib spatial-audio tests.

use dabi_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsWorld};
use dabi_runtime::{
    OCCLUDED_GAIN, RuntimeAudio, occlusion_gain, render_audio_chunk, spatial_pan_gain,
    spatial_pan_gain_occluded, update_spatial, update_spatial_occluded,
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
