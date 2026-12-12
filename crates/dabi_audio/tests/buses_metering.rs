//! Per-bus metering integration tests (ADR-0011 AU4 slice): peak/RMS of
//! each bus's own summed output (post voice gain, bus gain, and pan),
//! accumulated during `render_into` without changing a rendered sample.
//!
//! Meter definition pinned here (see `mixer` module docs):
//! - frame magnitude = max over the first `min(channels, 8)` channels of
//!   `|summed bus sample|` for that frame;
//! - `peak` = maximum frame magnitude since reset (no decay);
//! - `rms = sqrt(rms_sum_sq / frames)`, `0.0` when `frames == 0`;
//! - `frames` advances by rendered frames for *every* bus, silent or not;
//! - the master meter is bus 0 only — voices on other buses never move
//!   it, even though they are audible in the summed output.
//!
//! Offline `render_into` only — no audio device is touched. Exact cases
//! are asserted via `to_bits`; RMS/pan magnitudes use the documented
//! `1e-6` tolerance.

use dabi_audio::{BusId, BusMeter, Mixer, PcmData};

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

fn assert_all_bits(out: &[f32], expected: f32) {
    assert!(
        out.iter().all(|s| s.to_bits() == expected.to_bits()),
        "expected all {expected}, got {out:?}"
    );
}

#[test]
fn silence_advances_frames_with_zero_levels() {
    let mut mixer = Mixer::new(8000, 1);
    let music = mixer.add_bus("music", 1.0);
    let mut out = vec![9.0f32; 100];
    assert_eq!(mixer.render_into(&mut out), 100);
    assert_all_bits(&out, 0.0);

    let master = mixer.master_meter();
    assert_eq!(master.frames(), 100);
    assert_eq!(master.peak().to_bits(), 0.0f32.to_bits());
    assert_eq!(master.rms().to_bits(), 0.0f32.to_bits());
    assert_eq!(master.rms_sum_sq, 0.0);

    // A bus with no voices at all counts rendered frames the same way.
    let music_meter = mixer.bus_meter(music).expect("music bus exists");
    assert_eq!(music_meter.frames(), 100);
    assert_eq!(music_meter.peak().to_bits(), 0.0f32.to_bits());
    assert_eq!(music_meter.rms().to_bits(), 0.0f32.to_bits());
}

#[test]
fn constant_mono_voice_peak_and_rms_exact() {
    let mut mixer = Mixer::new(8000, 1);
    mixer.add_voice(pcm(8000, 1, vec![0.25; 100]), 1.0);
    let mut out = vec![0.0f32; 100];
    assert_eq!(mixer.render_into(&mut out), 100);
    assert_all_bits(&out, 0.25);

    let meter = mixer.master_meter();
    assert_eq!(meter.frames(), 100);
    assert_eq!(meter.peak().to_bits(), 0.25f32.to_bits());
    assert!((meter.rms() - 0.25).abs() < 1e-6, "rms = {}", meter.rms());
    // 100 frames * 0.25^2, exact in f64.
    assert_eq!(meter.rms_sum_sq, 6.25);
}

#[test]
fn bus_gain_staging_and_master_meter_is_bus0_only() {
    // Voice on bus 1: sample 1.0 * voice gain 0.5 * bus gain 0.5 = 0.25
    // in `out`, on bus 1's meter — and *not* on the master meter, even
    // though the sum is audible in `out`.
    let mut mixer = Mixer::new(8000, 1);
    let music = mixer.add_bus("music", 0.5);
    mixer.add_voice_to_bus(pcm(8000, 1, vec![1.0; 100]), 0.5, music);
    let mut out = vec![0.0f32; 100];
    assert_eq!(mixer.render_into(&mut out), 100);
    assert_all_bits(&out, 0.25);

    let music_meter = mixer.bus_meter(music).expect("music bus exists");
    assert_eq!(music_meter.frames(), 100);
    assert_eq!(music_meter.peak().to_bits(), 0.25f32.to_bits());
    assert!((music_meter.rms() - 0.25).abs() < 1e-6);

    let master = mixer.master_meter();
    assert_eq!(master.frames(), 100);
    assert_eq!(master.peak().to_bits(), 0.0f32.to_bits());
    assert_eq!(master.rms().to_bits(), 0.0f32.to_bits());

    // A bus-0 voice *does* move the master meter (and only it).
    let mut mixer = Mixer::new(8000, 1);
    let music = mixer.add_bus("music", 0.5);
    mixer.add_voice(pcm(8000, 1, vec![0.5; 4]), 1.0);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_eq!(mixer.master_meter().peak().to_bits(), 0.5f32.to_bits());
    assert_eq!(
        mixer
            .bus_meter(music)
            .expect("music bus exists")
            .peak()
            .to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        mixer.bus_meter(music).expect("music bus exists").frames(),
        4
    );
}

#[test]
fn pan_drives_frame_magnitude_as_max_channel() {
    // Hard right: L = 0, R = full -> frame magnitude max(|L|, |R|) = 1.
    let mut mixer = Mixer::new(8000, 2);
    let voice = mixer.add_voice(pcm(8000, 1, vec![1.0; 10]), 1.0);
    assert!(mixer.set_voice_pan(voice, 1.0));
    let mut out = vec![0.0f32; 20];
    assert_eq!(mixer.render_into(&mut out), 10);
    assert_eq!(mixer.master_meter().peak().to_bits(), 1.0f32.to_bits());
    assert_eq!(mixer.master_meter().frames(), 10);

    // Pan 0.5: R = sin(3*pi/8) = 0.9238795325112867 dominates L.
    let mut mixer = Mixer::new(8000, 2);
    let voice = mixer.add_voice(pcm(8000, 1, vec![1.0; 10]), 1.0);
    assert!(mixer.set_voice_pan(voice, 0.5));
    let mut out = vec![0.0f32; 20];
    assert_eq!(mixer.render_into(&mut out), 10);
    let peak = mixer.master_meter().peak();
    assert!((peak - 0.923_879_5_f32).abs() < 1e-6, "peak = {peak}");

    // Exact-match stereo voice: negative R channel dominates by abs.
    let mut mixer = Mixer::new(8000, 2);
    mixer.add_voice(pcm(8000, 2, vec![0.25, -0.5, 0.25, -0.5]), 1.0);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(mixer.master_meter().peak().to_bits(), 0.5f32.to_bits());
}

#[test]
fn reset_meters_zeroes_every_bus() {
    let mut mixer = Mixer::new(8000, 1);
    let music = mixer.add_bus("music", 1.0);
    mixer.add_voice(pcm(8000, 1, vec![0.75; 4]), 1.0);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_eq!(mixer.master_meter().frames(), 4);

    mixer.reset_meters();
    for meter in [
        mixer.master_meter(),
        mixer.bus_meter(music).expect("music bus exists"),
    ] {
        assert_eq!(meter.frames(), 0);
        assert_eq!(meter.peak().to_bits(), 0.0f32.to_bits());
        assert_eq!(meter.rms().to_bits(), 0.0f32.to_bits());
        assert_eq!(meter.rms_sum_sq, 0.0);
    }

    // Rendering after reset starts accounting from zero again.
    let mut out = vec![0.0f32; 3];
    assert_eq!(mixer.render_into(&mut out), 3);
    assert_eq!(mixer.master_meter().frames(), 3);
    assert_eq!(mixer.master_meter().peak().to_bits(), 0.0f32.to_bits());
}

#[test]
fn bus_meter_unknown_none_and_new_bus_zeroed_master_is_bus0() {
    let mut mixer = Mixer::new(8000, 1);
    assert_eq!(mixer.bus_meter(BusId(999)), None);
    assert!(mixer.bus_meter(Mixer::MASTER_BUS).is_some());

    let music = mixer.add_bus("music", 0.5);
    let meter = mixer.bus_meter(music).expect("new bus has a meter");
    assert_eq!(meter.frames(), 0);
    assert_eq!(meter.peak().to_bits(), 0.0f32.to_bits());
    assert_eq!(meter.rms().to_bits(), 0.0f32.to_bits());
    assert_eq!(meter.rms_sum_sq, 0.0);

    // master_meter() is exactly the bus-0 meter.
    let master = mixer.master_meter();
    let bus0 = mixer.bus_meter(Mixer::MASTER_BUS).expect("bus 0 exists");
    assert!(std::ptr::eq(master, bus0));
}

#[test]
fn bus_meter_reset_method_zeroes_a_copy() {
    // Direct struct + reset(): the per-meter half of reset_meters.
    let mut meter = BusMeter {
        peak: 1.5,
        rms_sum_sq: 12.25,
        frames: 42,
    };
    assert!((f64::from(meter.rms()) - (12.25f64 / 42.0).sqrt()).abs() < 1e-6);
    meter.reset();
    assert_eq!(meter.peak, 0.0);
    assert_eq!(meter.rms_sum_sq, 0.0);
    assert_eq!(meter.frames, 0);
    assert_eq!(meter.rms(), 0.0);

    // Default construction is the zeroed state (fresh meters).
    assert_eq!(BusMeter::default(), meter);
}

#[test]
fn skipped_voice_contributes_nothing_but_frames_advance() {
    let mut mixer = Mixer::new(44_100, 1);
    let bus = mixer.add_bus("music", 1.0);
    mixer.add_voice_to_bus(pcm(22_050, 1, vec![0.75; 10]), 1.0, bus);
    let mut out = vec![9.0f32; 10];
    assert_eq!(mixer.render_into(&mut out), 10);
    assert_all_bits(&out, 0.0);
    assert_eq!(mixer.active_voices(), 1);

    let meter = mixer.bus_meter(bus).expect("music bus exists");
    assert_eq!(meter.frames(), 10);
    assert_eq!(meter.peak().to_bits(), 0.0f32.to_bits());
    assert_eq!(meter.rms().to_bits(), 0.0f32.to_bits());
}

#[test]
fn meter_is_summed_bus_output_not_per_voice() {
    // Two voices on one bus sum before magnitude: 0.25 + 0.25 = 0.5.
    let mut mixer = Mixer::new(8000, 1);
    mixer.add_voice(pcm(8000, 1, vec![0.25; 4]), 1.0);
    mixer.add_voice(pcm(8000, 1, vec![0.25; 4]), 1.0);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_all_bits(&out, 0.5);
    assert_eq!(mixer.master_meter().peak().to_bits(), 0.5f32.to_bits());

    // Cancellation on the bus meters as silence (bus output), even
    // though each voice alone is loud: +0.5 and -0.5 sum to 0.
    let mut mixer = Mixer::new(8000, 1);
    mixer.add_voice(pcm(8000, 1, vec![0.5; 4]), 1.0);
    mixer.add_voice(pcm(8000, 1, vec![-0.5; 4]), 1.0);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_all_bits(&out, 0.0);
    assert_eq!(mixer.master_meter().peak().to_bits(), 0.0f32.to_bits());
    assert_eq!(mixer.master_meter().rms().to_bits(), 0.0f32.to_bits());
    assert_eq!(mixer.master_meter().frames(), 4);
}

#[test]
fn rms_over_rendered_frames_including_post_voice_silence() {
    // Voice sounds for 2 of 4 rendered frames: magnitudes [1, 0] then
    // [0, 0] (voice finished and removed). RMS denominator is all 4
    // rendered frames: sqrt((1 + 0 + 0 + 0) / 4) = 0.5.
    let mut mixer = Mixer::new(8000, 1);
    mixer.add_voice(pcm(8000, 1, vec![1.0, 0.0]), 1.0);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_eq!(bits(&out), bits(&[1.0, 0.0, 0.0, 0.0]));

    let meter = mixer.master_meter();
    assert_eq!(meter.frames(), 4);
    assert_eq!(meter.peak().to_bits(), 1.0f32.to_bits());
    assert!((meter.rms() - 0.5).abs() < 1e-6, "rms = {}", meter.rms());
    assert_eq!(meter.rms_sum_sq, 1.0);
}

#[test]
fn metering_beyond_eight_channels_sees_first_eight_only() {
    // Directly-constructed 9-channel mixer (decoded PCM is capped at 8
    // channels): rendering sums all 9 into `out`, but the metered frame
    // magnitude covers only the first 8 channels — channel 8's huge
    // 10.0 must not move the peak.
    let mut frames9 = Vec::new();
    for _ in 0..3 {
        frames9.extend_from_slice(&[0.25f32; 8]);
        frames9.push(10.0);
    }

    let mut mixer = Mixer::new(8000, 9);
    mixer.add_voice(pcm(8000, 9, frames9.clone()), 1.0);
    let mut out = vec![0.0f32; 27];
    assert_eq!(mixer.render_into(&mut out), 3);
    assert_eq!(bits(&out), bits(&frames9));

    let meter = mixer.master_meter();
    assert_eq!(meter.frames(), 3);
    assert_eq!(meter.peak().to_bits(), 0.25f32.to_bits());
}
