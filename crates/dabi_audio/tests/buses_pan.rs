//! Buses + pan integration tests (ADR-0011 AU2 slice): append-only gain
//! buses with an always-present master bus, and constant-power pan for
//! mono voices in a stereo mixer. Offline `render_into` only — no audio
//! device is touched.
//!
//! Bit-exactness strategy: the default path (master gain 1.0, pan 0.0)
//! must reproduce the slice-1 plain sums bit-for-bit; exact cases are
//! asserted via `to_bits`. The one non-exact case is interior pan
//! (f32 trig vs the f64 true values), asserted within `1e-6`.

use dabi_audio::{BusId, Mixer, PcmData, VoiceId};

fn pcm(rate: u32, channels: u16, samples: Vec<f32>) -> PcmData {
    PcmData {
        sample_rate: rate,
        channels,
        samples,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|s| s.to_bits()).collect()
}

fn gain_bits(gain: Option<f32>) -> Option<u32> {
    gain.map(f32::to_bits)
}

#[test]
fn default_path_bit_identical_to_slice1_sums() {
    // Regression pin: with no bus/pan calls at all, sums are exactly the
    // slice-1 values (master gain 1.0, pan 0.0 center-unity).
    let mut mixer = Mixer::new(8000, 1);
    mixer.add_voice(pcm(8000, 1, vec![0.25, 0.25, 0.25, 0.25]), 2.0);
    mixer.add_voice(pcm(8000, 1, vec![0.25, -0.75, 2.0]), 0.5);
    let mut out = vec![9.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_eq!(bits(&out), bits(&[0.625, 0.125, 1.5, 0.5]));

    // Stereo exact-match path is likewise unchanged.
    let mut stereo = Mixer::new(8000, 2);
    stereo.add_voice(pcm(8000, 2, vec![0.25, 0.5, 0.75, 1.0]), 1.0);
    let mut out = vec![9.0f32; 5];
    assert_eq!(stereo.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.25, 0.5, 0.75, 1.0, 9.0]));
}

#[test]
fn bus_gain_scales_voice_and_master_is_bus0() {
    let mut mixer = Mixer::new(8000, 1);
    assert_eq!(mixer.bus_count(), 1);
    assert_eq!(Mixer::MASTER_BUS, BusId(0));
    assert_eq!(gain_bits(Some(mixer.master_gain())), gain_bits(Some(1.0)));
    assert_eq!(mixer.bus_name(Mixer::MASTER_BUS), Some("master"));

    let music = mixer.add_bus("music", 0.5);
    assert_eq!(mixer.bus_count(), 2);
    let voice = mixer.add_voice_to_bus(pcm(8000, 1, vec![1.0, 1.0]), 1.0, music);
    assert_eq!(mixer.voice_bus(voice), Some(music));
    let mut out = vec![0.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.5, 0.5]));

    // Master gain applies to bus-0 voices exactly once (master *is* bus 0).
    let mut mixer = Mixer::new(8000, 1);
    mixer.add_voice(pcm(8000, 1, vec![1.0]), 1.0);
    assert!(mixer.set_master_gain(0.25));
    let mut out = vec![0.0f32; 1];
    assert_eq!(mixer.render_into(&mut out), 1);
    assert_eq!(bits(&out), bits(&[0.25]));
}

#[test]
fn set_bus_gain_affects_subsequent_renders() {
    let mut mixer = Mixer::new(8000, 1);
    let bus = mixer.add_bus("music", 0.5);
    mixer.add_voice_to_bus(pcm(8000, 1, vec![1.0, 1.0, 1.0, 1.0]), 1.0, bus);

    let mut out = vec![0.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.5, 0.5]));

    assert!(mixer.set_bus_gain(bus, 0.25));
    assert_eq!(gain_bits(mixer.bus_gain(bus)), gain_bits(Some(0.25)));
    let mut out = vec![0.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.25, 0.25]));
}

#[test]
fn unknown_bus_add_falls_back_to_master_and_unknown_ids_fail() {
    let mut mixer = Mixer::new(8000, 1);
    mixer.set_master_gain(0.5);
    // Unknown bus at registration: falls back to master (gain 0.5 here,
    // so the fallback is observable — an unscaled sum would mean the
    // fallback did not happen).
    let voice = mixer.add_voice_to_bus(pcm(8000, 1, vec![1.0]), 1.0, BusId(999));
    assert_eq!(mixer.voice_bus(voice), Some(Mixer::MASTER_BUS));
    let mut out = vec![0.0f32; 1];
    assert_eq!(mixer.render_into(&mut out), 1);
    assert_eq!(bits(&out), bits(&[0.5]));

    let mut mixer = Mixer::new(8000, 1);
    let voice = mixer.add_voice(pcm(8000, 1, vec![1.0]), 1.0);
    assert!(!mixer.set_bus_gain(BusId(999), 0.5));
    assert_eq!(mixer.bus_gain(BusId(999)), None);
    assert_eq!(mixer.bus_name(BusId(999)), None);
    assert!(!mixer.set_voice_bus(voice, BusId(999)));
    assert_eq!(mixer.voice_bus(voice), Some(Mixer::MASTER_BUS));
    assert!(!mixer.set_voice_bus(VoiceId(999), Mixer::MASTER_BUS));
    assert_eq!(mixer.voice_bus(VoiceId(999)), None);
    assert_eq!(mixer.voice_pan(VoiceId(999)), None);
    assert!(!mixer.set_voice_pan(VoiceId(999), 0.5));
}

#[test]
fn master_gain_nonfinite_rejected_unchanged() {
    let mut mixer = Mixer::new(8000, 1);
    assert!(mixer.set_master_gain(0.5));
    assert!(!mixer.set_master_gain(f32::NAN));
    assert!(!mixer.set_master_gain(f32::INFINITY));
    assert!(!mixer.set_master_gain(f32::NEG_INFINITY));
    assert_eq!(gain_bits(Some(mixer.master_gain())), gain_bits(Some(0.5)));
    // set_bus_gain shares the policy on the master bus itself.
    assert!(!mixer.set_bus_gain(Mixer::MASTER_BUS, f32::NAN));
    assert_eq!(gain_bits(Some(mixer.master_gain())), gain_bits(Some(0.5)));
}

#[test]
fn add_bus_sanitizes_nan_to_silence_and_clamps_infinities() {
    let mut mixer = Mixer::new(8000, 1);
    let silent = mixer.add_bus("silent", f32::NAN);
    assert_eq!(gain_bits(mixer.bus_gain(silent)), gain_bits(Some(0.0)));
    mixer.add_voice_to_bus(pcm(8000, 1, vec![1.0, 1.0]), 1.0, silent);
    let mut out = vec![9.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.0, 0.0]));

    let hot = mixer.add_bus("hot", f32::INFINITY);
    assert_eq!(gain_bits(mixer.bus_gain(hot)), gain_bits(Some(f32::MAX)));
    let cold = mixer.add_bus("cold", f32::NEG_INFINITY);
    assert_eq!(gain_bits(mixer.bus_gain(cold)), gain_bits(Some(f32::MIN)));
}

#[test]
fn duplicate_bus_names_distinct_ids_independent_gains() {
    let mut mixer = Mixer::new(8000, 1);
    let a = mixer.add_bus("music", 0.5);
    let b = mixer.add_bus("music", 0.25);
    assert_ne!(a, b);
    assert_eq!(mixer.bus_name(a), Some("music"));
    assert_eq!(mixer.bus_name(b), Some("music"));
    assert_eq!(gain_bits(mixer.bus_gain(a)), gain_bits(Some(0.5)));
    assert_eq!(gain_bits(mixer.bus_gain(b)), gain_bits(Some(0.25)));
    assert!(mixer.set_bus_gain(a, 1.0));
    assert_eq!(gain_bits(mixer.bus_gain(b)), gain_bits(Some(0.25)));
}

#[test]
fn set_voice_bus_reroutes_existing_voice() {
    let mut mixer = Mixer::new(8000, 1);
    let bus = mixer.add_bus("quiet", 0.5);
    let voice = mixer.add_voice(pcm(8000, 1, vec![1.0]), 1.0);
    assert!(mixer.set_voice_bus(voice, bus));
    assert_eq!(mixer.voice_bus(voice), Some(bus));
    let mut out = vec![0.0f32; 1];
    assert_eq!(mixer.render_into(&mut out), 1);
    assert_eq!(bits(&out), bits(&[0.5]));
}

#[test]
fn pan_hard_left_and_right_are_exact_solos() {
    let mut left = Mixer::new(8000, 2);
    let voice = left.add_voice(pcm(8000, 1, vec![1.0, -0.5]), 1.0);
    assert!(left.set_voice_pan(voice, -1.0));
    assert_eq!(gain_bits(left.voice_pan(voice)), gain_bits(Some(-1.0)));
    let mut out = vec![9.0f32; 4];
    assert_eq!(left.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[1.0, 0.0, -0.5, 0.0]));

    let mut right = Mixer::new(8000, 2);
    let voice = right.add_voice(pcm(8000, 1, vec![1.0, -0.5]), 1.0);
    assert!(right.set_voice_pan(voice, 1.0));
    let mut out = vec![9.0f32; 4];
    assert_eq!(right.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.0, 1.0, 0.0, -0.5]));
}

#[test]
fn pan_center_is_unity_identity_exact() {
    // Center-unity convention: pan 0.0 duplicates mono into both
    // channels at full gain (NOT the 0.707 constant-power center), so
    // default mixes are bit-identical to plain summing.
    let mut mixer = Mixer::new(8000, 2);
    let voice = mixer.add_voice(pcm(8000, 1, vec![0.5, -0.25]), 2.0);
    assert_eq!(gain_bits(mixer.voice_pan(voice)), gain_bits(Some(0.0)));
    let mut out = vec![9.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[1.0, 1.0, -0.5, -0.5]));
}

#[test]
fn pan_half_matches_constant_power_within_tolerance() {
    // pan 0.5: angle = 1.5*pi/4 = 3*pi/8; L = cos = 0.3826834323650898,
    // R = sin = 0.9238795325112867 (f64 true values). f32 trig is
    // asserted within 1e-6 of them — the documented tolerance.
    let mut mixer = Mixer::new(8000, 2);
    let voice = mixer.add_voice(pcm(8000, 1, vec![1.0]), 1.0);
    assert!(mixer.set_voice_pan(voice, 0.5));
    let mut out = vec![0.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 1);
    assert!((out[0] - 0.382_683_43_f32).abs() < 1e-6, "L = {}", out[0]);
    assert!((out[1] - 0.923_879_5_f32).abs() < 1e-6, "R = {}", out[1]);
    let power = out[0] * out[0] + out[1] * out[1];
    assert!((power - 1.0).abs() < 1e-6, "L^2+R^2 = {power}");
}

#[test]
fn pan_is_ignored_for_stereo_voices_and_mono_mixers() {
    // Stereo voice in a stereo mixer: pan is stored but has no effect.
    let mut mixer = Mixer::new(8000, 2);
    let voice = mixer.add_voice(pcm(8000, 2, vec![0.25, 0.5, 0.75, 1.0]), 2.0);
    assert!(mixer.set_voice_pan(voice, -1.0));
    assert_eq!(gain_bits(mixer.voice_pan(voice)), gain_bits(Some(-1.0)));
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.5, 1.0, 1.5, 2.0]));

    // Mono voice in a mono mixer: pan has no effect either.
    let mut mono = Mixer::new(8000, 1);
    let voice = mono.add_voice(pcm(8000, 1, vec![0.25]), 1.0);
    assert!(mono.set_voice_pan(voice, -1.0));
    let mut out = vec![0.0f32; 1];
    assert_eq!(mono.render_into(&mut out), 1);
    assert_eq!(bits(&out), bits(&[0.25]));
}

#[test]
fn set_voice_pan_clamps_and_rejects_nonfinite() {
    let mut mixer = Mixer::new(8000, 2);
    let voice = mixer.add_voice(pcm(8000, 1, vec![1.0]), 1.0);
    assert!(mixer.set_voice_pan(voice, 2.0));
    assert_eq!(gain_bits(mixer.voice_pan(voice)), gain_bits(Some(1.0)));
    assert!(mixer.set_voice_pan(voice, -2.0));
    assert_eq!(gain_bits(mixer.voice_pan(voice)), gain_bits(Some(-1.0)));
    assert!(!mixer.set_voice_pan(voice, f32::NAN));
    assert!(!mixer.set_voice_pan(voice, f32::INFINITY));
    assert_eq!(gain_bits(mixer.voice_pan(voice)), gain_bits(Some(-1.0)));
    // The clamped -1.0 renders as the exact hard-left solo.
    let mut out = vec![0.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 1);
    assert_eq!(bits(&out), bits(&[1.0, 0.0]));
}

#[test]
fn bus_and_pan_combine_exactly() {
    let mut mixer = Mixer::new(8000, 2);
    let bus = mixer.add_bus("quiet", 0.5);
    let voice = mixer.add_voice_to_bus(pcm(8000, 1, vec![1.0]), 1.0, bus);
    assert!(mixer.set_voice_pan(voice, -1.0));
    let mut out = vec![0.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 1);
    assert_eq!(bits(&out), bits(&[0.5, 0.0]));
}

#[test]
fn mismatched_voices_still_skipped_with_buses() {
    // Rate mismatch on a gain bus: silence, voice retained.
    let mut mixer = Mixer::new(44_100, 2);
    let bus = mixer.add_bus("music", 0.5);
    mixer.add_voice_to_bus(pcm(22_050, 2, vec![0.75, 0.75]), 1.0, bus);
    let mut out = vec![9.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.0, 0.0, 0.0, 0.0]));
    assert_eq!(mixer.active_voices(), 1);

    // Stereo voice in a mono mixer (not the mono→stereo upmix): skipped.
    let mut mono = Mixer::new(8000, 1);
    mono.add_voice(pcm(8000, 2, vec![0.5, 0.5]), 1.0);
    let mut out = vec![9.0f32; 2];
    assert_eq!(mono.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.0, 0.0]));
    assert_eq!(mono.active_voices(), 1);

    // 3-channel voice in a stereo mixer: skipped (exact match only,
    // besides mono→stereo).
    let mut stereo = Mixer::new(8000, 2);
    stereo.add_voice(pcm(8000, 3, vec![0.5, 0.5, 0.5]), 1.0);
    let mut out = vec![9.0f32; 4];
    assert_eq!(stereo.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.0, 0.0, 0.0, 0.0]));
    assert_eq!(stereo.active_voices(), 1);
}
