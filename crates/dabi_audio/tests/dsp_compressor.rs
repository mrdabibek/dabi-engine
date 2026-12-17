//! Feed-forward stereo-linked compressor tests: below-threshold unity,
//! measured steady-state gain reduction on a 12 dB-over sine, hard/soft
//! knee static curve, attack/release trajectory direction, stereo link,
//! determinism, reset/meter semantics, and guards. Offline math only.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // test-side timing/statistics

use dabi_audio::{Compressor, CompressorParams, DspError};

const SR: u32 = 48_000;

fn hard_params(threshold_db: f32, ratio: f32, attack_ms: f32, release_ms: f32) -> CompressorParams {
    CompressorParams {
        threshold_db,
        ratio,
        attack_ms,
        release_ms,
        knee_db: 0.0,
    }
}

fn rms_f64(values: &[f32]) -> f64 {
    let sum_sq: f64 = values
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / values.len() as f64).sqrt()
}

#[test]
fn below_threshold_is_bit_exact_unity() {
    let mut comp = Compressor::new(SR, hard_params(-20.0, 4.0, 5.0, 80.0)).unwrap();
    // -20 dBFS threshold = 0.1 peak; stay strictly below it.
    let probe = [0.0_f32, 0.05, -0.099, 0.025, -0.0, 0.0, 0.075, -0.01];
    for &sample in &probe {
        let (l, r) = comp.process_stereo(sample, -sample * 0.5);
        assert_eq!(l.to_bits(), sample.to_bits(), "below threshold L bit-exact");
        assert_eq!(
            r.to_bits(),
            (-sample * 0.5_f32).to_bits(),
            "below threshold R bit-exact"
        );
        assert_eq!(comp.gain_reduction_db().to_bits(), 0.0_f32.to_bits());
        assert_eq!(comp.peak_gain_reduction_db().to_bits(), 0.0_f32.to_bits());
    }
    // Silence reports zero reduction and stays exact zeros.
    let (l, r) = comp.process_stereo(0.0, 0.0);
    assert_eq!(l.to_bits(), 0.0_f32.to_bits());
    assert_eq!(r.to_bits(), 0.0_f32.to_bits());
    assert_eq!(comp.gain_reduction_db(), 0.0);
    assert_eq!(comp.peak_gain_reduction_db(), 0.0);
}

#[test]
fn sine_12db_over_threshold_ratio_4_gives_9db_reduction() {
    let params = hard_params(-20.0, 4.0, 0.5, 80.0);
    let mut comp = Compressor::new(SR, params).unwrap();
    // Peak 12 dB over -20 dB threshold = -8 dBFS -> amplitude 10^(-0.4).
    let amplitude = 10.0_f32.powf(-0.4);
    let frames = SR as usize / 2; // 0.5 s
    let freq = 1000.0_f32;
    let mut input_l = Vec::with_capacity(frames);
    let mut output_l = Vec::with_capacity(frames);
    let mut meter_sum = 0.0_f64;
    let mut meter_count = 0_usize;
    let measure_from = frames / 2; // last 0.25 s
    for n in 0..frames {
        let x = amplitude
            * (std::f64::consts::TAU * f64::from(freq) * n as f64 / f64::from(SR)).sin() as f32;
        let (l, r) = comp.process_stereo(x, x);
        assert!(l.is_finite() && r.is_finite());
        input_l.push(x);
        output_l.push(l);
        if n >= measure_from {
            meter_sum += f64::from(comp.gain_reduction_db());
            meter_count += 1;
        }
    }
    let in_rms = rms_f64(&input_l[measure_from..]);
    let out_rms = rms_f64(&output_l[measure_from..]);
    let effective_gr_db = 20.0 * (in_rms / out_rms).log10();
    let average_meter_gr_db = (meter_sum / meter_count as f64) as f32;
    println!(
        "compressor 12 dB over / 4:1: effective {effective_gr_db:.3} dB, average meter {average_meter_gr_db:.3} dB, peak meter {:.3} dB, expected 9.0 dB",
        comp.peak_gain_reduction_db()
    );
    assert!(
        (effective_gr_db - 9.0).abs() <= 0.5,
        "effective GR {effective_gr_db:.3} dB not within 9 ± 0.5"
    );
    assert!(
        (f64::from(average_meter_gr_db) - 9.0).abs() <= 0.5,
        "average meter GR {average_meter_gr_db:.3} dB not within 9 ± 0.5"
    );
    assert!(
        comp.peak_gain_reduction_db() <= 9.5,
        "meter overshoot beyond target: {}",
        comp.peak_gain_reduction_db()
    );
}

#[test]
fn attack_rises_fast_and_release_recovers_slowly() {
    let params = hard_params(-20.0, 4.0, 10.0, 100.0);
    let mut comp = Compressor::new(SR, params).unwrap();
    // Constant 0 dBFS (amplitude 1.0) is 20 dB over -> 15 dB target GR.
    let attack_frames = SR as usize * 50 / 1000; // 50 ms
    let release_frames = SR as usize * 400 / 1000; // 400 ms
    let mut attack = Vec::with_capacity(attack_frames);
    for _ in 0..attack_frames {
        let _ = comp.process_stereo(1.0, 1.0);
        attack.push(comp.gain_reduction_db());
    }
    let release_start = *attack.last().unwrap();
    let mut release = Vec::with_capacity(release_frames);
    for _ in 0..release_frames {
        let _ = comp.process_stereo(0.0, 0.0);
        release.push(comp.gain_reduction_db());
    }
    let index = |ms: f64| ((ms * 0.001 * f64::from(SR)) as usize).saturating_sub(1);

    let fast_probe = attack[index(10.0)];
    let saturated_probe = attack[index(50.0)];
    let recovery_probe = release[index(10.0)];
    let settled_probe = release[index(100.0)];
    println!(
        "compressor attack/release: 10ms attack={fast_probe:.3} dB (expect ~9.48), 50ms attack={saturated_probe:.3} dB (expect ~14.90), release start={release_start:.3} dB, 10ms release={recovery_probe:.3} dB (expect ~13.48), 100ms release={settled_probe:.3} dB (expect ~5.48)"
    );
    // One-pole: GR(t) = 15 * (1 - exp(-t / 10 ms)).
    assert!(
        (fast_probe - 9.48).abs() <= 0.3,
        "10 ms attack GR {fast_probe} not ~9.48"
    );
    assert!(
        (saturated_probe - 14.90).abs() <= 0.2,
        "50 ms attack GR {saturated_probe} not ~14.90"
    );
    // Attack trajectory monotonically non-decreasing.
    assert!(
        attack.windows(2).all(|w| w[1] >= w[0]),
        "attack must be monotonic"
    );
    // Release: GR(t) = start * exp(-t / 100 ms).
    let expected_settled = release_start * (-1.0_f32).exp();
    assert!(
        (settled_probe - expected_settled).abs() <= 0.4,
        "100 ms release GR {settled_probe} vs expected {expected_settled}"
    );
    assert!(
        release.windows(2).all(|w| w[1] <= w[0]),
        "release must be monotonic"
    );
    assert!(
        fast_probe < recovery_probe,
        "attack must move faster than release: attack@10ms {fast_probe}, release@10ms {recovery_probe}"
    );
}

#[test]
fn stereo_link_compresses_both_channels_equally() {
    let params = hard_params(-20.0, 4.0, 1.0, 50.0);
    // A: loud right only (0.9), quiet left (0.05, below threshold).
    // B: identical loud right-only burst swapped to left.
    let mut a = Compressor::new(SR, params).unwrap();
    let mut b = Compressor::new(SR, params).unwrap();
    let mut c = Compressor::new(SR, params).unwrap(); // quiet left only
    let mut last_a = (0.05_f32, 0.9_f32);
    for n in 0..2400 {
        let (a_l, a_r) = a.process_stereo(0.05, 0.9);
        let (b_l, b_r) = b.process_stereo(0.9, 0.05);
        let (c_l, c_r) = c.process_stereo(0.05, 0.0);
        assert_eq!(
            a.gain_reduction_db().to_bits(),
            b.gain_reduction_db().to_bits(),
            "channel swap must not change linked detector at frame {n}"
        );
        assert_eq!(
            a_l.to_bits(),
            b_r.to_bits(),
            "same linked gain on left/right swap (L vs swapped R) at frame {n}"
        );
        assert_eq!(a_r.to_bits(), b_l.to_bits());
        assert_eq!(
            c.gain_reduction_db(),
            0.0,
            "quiet-only compressor unaffected"
        );
        assert_eq!(c_l.to_bits(), 0.05_f32.to_bits());
        assert_eq!(c_r.to_bits(), 0.0_f32.to_bits());
        last_a = (a_l, a_r);
    }
    // The quiet left channel is compressed identically with the loud right:
    // left/right output ratio equals 0.05/0.9 (both multiplied by same gain).
    let expected_ratio = 0.05_f32 / 0.9_f32;
    let actual_ratio = last_a.0 / last_a.1;
    println!(
        "stereo link: last L={:.6}, R={:.6}, L/R={actual_ratio:.6} (expect {expected_ratio:.6}), GR={:.3} dB",
        last_a.0,
        last_a.1,
        a.gain_reduction_db()
    );
    assert!(
        (actual_ratio - expected_ratio).abs() < 1e-5,
        "both channels must share one gain: {actual_ratio} vs {expected_ratio}"
    );
    // The quiet channel is visibly reduced from its uncompressed 0.05.
    assert!(
        last_a.0 < 0.03,
        "quiet L should be compressed by loud R: {}",
        last_a.0
    );
    let linear_gain = 10.0_f32.powf(-a.gain_reduction_db() / 20.0);
    assert!((last_a.0 - 0.05 * linear_gain).abs() < 1e-5);
    assert!((last_a.1 - 0.9 * linear_gain).abs() < 1e-4);
}

#[test]
fn soft_knee_static_curve_matches_formula() {
    // Threshold -12 dBFS, ratio 4:1, knee width 12 dB, instant ballistics.
    let params = CompressorParams {
        threshold_db: -12.0,
        ratio: 4.0,
        attack_ms: 0.0,
        release_ms: 0.0,
        knee_db: 12.0,
    };
    let gr_for_amplitude = |amplitude: f32| -> f32 {
        let mut comp = Compressor::new(SR, params).unwrap();
        let _ = comp.process_stereo(amplitude, amplitude);
        comp.gain_reduction_db()
    };
    let at_db = |db: f32| 10.0_f32.powf(db / 20.0);

    // Below knee lower edge (threshold - 6 dB = -18 dBFS): 0 dB.
    let below = gr_for_amplitude(at_db(-19.0));
    assert_eq!(below.to_bits(), 0.0_f32.to_bits());
    // At threshold: slope * (W/2)^2 / (2W) = 0.75 * 144 / 24 = 4.5? No:
    // shifted = W/2 = 6 -> 0.75 * 36 / 24 = 1.125 dB.
    let at_threshold = gr_for_amplitude(at_db(-12.0));
    println!("soft knee @ threshold: {at_threshold:.4} dB (expect 1.125)");
    assert!((at_threshold - 1.125).abs() < 0.02);
    // At +6 dB over threshold (upper knee edge): slope * 6 = 4.5 dB.
    let at_upper = gr_for_amplitude(at_db(-6.0));
    println!("soft knee @ +6 dB: {at_upper:.4} dB (expect 4.5)");
    assert!((at_upper - 4.5).abs() < 0.02);
    // Above the knee (+12 dB over): hard-curve continuation = 9 dB.
    let above = gr_for_amplitude(at_db(0.0));
    println!("soft knee @ +12 dB: {above:.4} dB (expect 9.0)");
    assert!((above - 9.0).abs() < 0.02);

    // Hard knee at threshold gives 0 dB, above gives slope*over.
    let hard = hard_params(-12.0, 4.0, 0.0, 0.0);
    let mut hard_comp = Compressor::new(SR, hard).unwrap();
    let _ = hard_comp.process_stereo(at_db(-12.0), at_db(-12.0));
    assert!(hard_comp.gain_reduction_db().abs() < 1e-4);
    let _ = hard_comp.process_stereo(1.0, 1.0);
    println!(
        "hard knee @ +12 dB: {:.4} dB (expect 9.0)",
        hard_comp.gain_reduction_db()
    );
    assert!((hard_comp.gain_reduction_db() - 9.0).abs() < 0.02);

    // Ratio 1:1 validates but never compresses.
    let mut unity_ratio = Compressor::new(SR, hard_params(-30.0, 1.0, 0.0, 0.0)).unwrap();
    let (l, r) = unity_ratio.process_stereo(1.0, -1.0);
    assert_eq!(l.to_bits(), 1.0_f32.to_bits());
    assert_eq!(r.to_bits(), (-1.0_f32).to_bits());
    assert_eq!(unity_ratio.gain_reduction_db(), 0.0);
}

#[test]
fn reset_meter_and_reset_state_semantics() {
    let params = hard_params(-20.0, 4.0, 1.0, 100.0);
    let mut comp = Compressor::new(SR, params).unwrap();
    for _ in 0..2000 {
        let _ = comp.process_stereo(1.0, 1.0);
    }
    let gr_before = comp.gain_reduction_db();
    let peak_before = comp.peak_gain_reduction_db();
    assert!(
        gr_before > 10.0,
        "expected strong reduction, got {gr_before}"
    );
    assert!(peak_before >= gr_before);

    // reset_meter zeroes meters only; audio state keeps reducing.
    comp.reset_meter();
    assert_eq!(comp.gain_reduction_db().to_bits(), 0.0_f32.to_bits());
    assert_eq!(comp.peak_gain_reduction_db().to_bits(), 0.0_f32.to_bits());
    let _ = comp.process_stereo(1.0, 1.0);
    assert!(
        comp.gain_reduction_db() > 10.0,
        "state must be preserved across reset_meter"
    );

    // reset() zeroes audio state as well: quiet input then passes exact.
    comp.reset();
    assert_eq!(comp.gain_reduction_db(), 0.0);
    assert_eq!(comp.peak_gain_reduction_db(), 0.0);
    let (l, r) = comp.process_stereo(0.05, -0.02);
    assert_eq!(l.to_bits(), 0.05_f32.to_bits());
    assert_eq!(r.to_bits(), (-0.02_f32).to_bits());
    assert_eq!(comp.gain_reduction_db(), 0.0);
}

#[test]
fn interleaved_matches_stereo_and_is_deterministic() {
    let params = hard_params(-15.0, 3.0, 3.0, 60.0);
    let mut a = Compressor::new(SR, params).unwrap();
    let mut b = Compressor::new(SR, params).unwrap();
    let mut state = 0xDEAD_BEEF_u32;
    let mut buffer = Vec::with_capacity(2000 * 2);
    for _ in 0..2000 * 2 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        buffer.push(((state >> 8) as f32 / 8_388_608.0) - 1.0);
    }
    let original = buffer.clone();
    a.process_interleaved(&mut buffer);
    let mut pair_out = Vec::with_capacity(original.len());
    for pair in original.as_chunks::<2>().0 {
        let (l, r) = b.process_stereo(pair[0], pair[1]);
        pair_out.push(l);
        pair_out.push(r);
    }
    assert_eq!(
        buffer.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        pair_out.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        a.gain_reduction_db().to_bits(),
        b.gain_reduction_db().to_bits()
    );

    let mut c = Compressor::new(SR, params).unwrap();
    let mut repeated = original.clone();
    c.process_interleaved(&mut repeated);
    assert_eq!(
        buffer.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        repeated.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        "compressor must be bit-deterministic"
    );

    // Trailing odd sample untouched (6 samples = 3 frames + 1 tail).
    let mut odd = original[..6].to_vec();
    odd.push(0.25_f32);
    let mut d = Compressor::new(SR, params).unwrap();
    d.process_interleaved(&mut odd);
    assert_eq!(odd[6].to_bits(), 0.25_f32.to_bits());
}

#[test]
fn guards_reject_invalid_parameters() {
    assert_eq!(
        Compressor::new(0, CompressorParams::default()).unwrap_err(),
        DspError::InvalidSampleRate(0)
    );
    let bad_cases = [
        CompressorParams {
            threshold_db: f32::NAN,
            ..CompressorParams::default()
        },
        CompressorParams {
            ratio: f32::INFINITY,
            ..CompressorParams::default()
        },
        CompressorParams {
            attack_ms: f32::NAN,
            ..CompressorParams::default()
        },
        CompressorParams {
            release_ms: f32::NAN,
            ..CompressorParams::default()
        },
        CompressorParams {
            knee_db: f32::NAN,
            ..CompressorParams::default()
        },
        CompressorParams {
            ratio: 0.5,
            ..CompressorParams::default()
        },
        CompressorParams {
            attack_ms: -1.0,
            ..CompressorParams::default()
        },
        CompressorParams {
            release_ms: -0.5,
            ..CompressorParams::default()
        },
        CompressorParams {
            knee_db: -3.0,
            ..CompressorParams::default()
        },
    ];
    for bad in bad_cases {
        assert!(
            matches!(
                Compressor::new(SR, bad).unwrap_err(),
                DspError::InvalidParameter(_)
            ),
            "expected InvalidParameter for {bad:?}"
        );
    }
    assert_eq!(
        Compressor::new(SR, CompressorParams::default())
            .unwrap()
            .sample_rate(),
        SR
    );
}
