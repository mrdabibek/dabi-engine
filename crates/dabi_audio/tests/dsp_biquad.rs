//! Biquad filter tests (RBJ second-order sections): measured frequency
//! response from steady-state sine RMS, DC rejection, impulse stability
//! at extreme/clamped parameters, guard errors, and bit-determinism.
//! Pure offline math — no audio device.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // test-side sample-index / RMS arithmetic

use dabi_audio::{Biquad, Coeffs, DspError};

const SR: u32 = 48_000;

fn sine(freq_hz: f32, amplitude: f32, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|n| {
            let phase = std::f64::consts::TAU * f64::from(freq_hz) * n as f64 / f64::from(SR);
            (f64::from(amplitude) * phase.sin()) as f32
        })
        .collect()
}

fn rms(samples: &[f32]) -> f64 {
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt()
}

/// Gain in dB of `filter` at `freq_hz`, measured from the steady-state
/// RMS of a sine burst (first 20% discarded as filter transient).
fn measured_db(filter: &mut Biquad, freq_hz: f32) -> f64 {
    let frames = (SR / 2) as usize; // 0.5 s
    let input = sine(freq_hz, 0.5, frames);
    let mut output = input.clone();
    filter.process_buffer(&mut output);
    let skip = frames / 5;
    let in_rms = rms(&input[skip..]);
    let out_rms = rms(&output[skip..]);
    20.0 * (out_rms / in_rms).log10()
}

fn assert_db(measured: f64, expected: f64, tolerance: f64, what: &str) {
    println!("{what}: measured {measured:.4} dB, expected {expected:.4} ± {tolerance}");
    assert!(
        (measured - expected).abs() <= tolerance,
        "{what}: measured {measured:.4} dB, expected {expected:.4} ± {tolerance}"
    );
}

#[test]
fn lowpass_butterworth_response_at_cutoff_passband_and_stopband() {
    let mut lp = Biquad::lowpass(SR, 1000.0, std::f32::consts::FRAC_1_SQRT_2).expect("valid lp");
    let at_cutoff = measured_db(&mut lp, 1000.0);
    assert_db(at_cutoff, -3.0103, 0.2, "lowpass @ fc (Butterworth)");

    let mut passband = Biquad::lowpass(SR, 1000.0, std::f32::consts::FRAC_1_SQRT_2).unwrap();
    assert_db(
        measured_db(&mut passband, 100.0),
        0.0,
        0.05,
        "lowpass @ 100 Hz passband",
    );

    let mut stopband = Biquad::lowpass(SR, 1000.0, std::f32::consts::FRAC_1_SQRT_2).unwrap();
    let stop_db = measured_db(&mut stopband, 8000.0);
    assert!(
        stop_db < -30.0,
        "8 kHz stopband should be deep: {stop_db} dB"
    );
    println!("lowpass @ 8 kHz: {stop_db:.2} dB");
}

#[test]
fn highpass_butterworth_at_cutoff_and_dc_rejection() {
    let mut hp = Biquad::highpass(SR, 1000.0, std::f32::consts::FRAC_1_SQRT_2).expect("valid hp");
    assert_db(measured_db(&mut hp, 1000.0), -3.0103, 0.2, "highpass @ fc");

    let mut pass = Biquad::highpass(SR, 1000.0, std::f32::consts::FRAC_1_SQRT_2).unwrap();
    assert_db(
        measured_db(&mut pass, 8000.0),
        0.0,
        0.5,
        "highpass @ 8 kHz passband",
    );

    // DC input: exact zero at DC, so steady-state output collapses to ~0.
    let mut dc = Biquad::highpass(SR, 1000.0, std::f32::consts::FRAC_1_SQRT_2).unwrap();
    let mut signal = vec![1.0_f32; (SR / 10) as usize];
    dc.process_buffer(&mut signal);
    let tail_max = signal[signal.len() - 1000..]
        .iter()
        .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    println!("highpass DC steady-state tail max: {tail_max:e}");
    assert!(tail_max < 1e-6, "DC tail should reject to ~0: {tail_max:e}");
}

#[test]
fn peaking_gain_boost_cut_and_exact_unity() {
    let mut boost = Biquad::peaking(SR, 1000.0, 1.0, 6.0).expect("valid peaking");
    assert_db(
        measured_db(&mut boost, 1000.0),
        6.0,
        0.3,
        "peaking +6 dB @ fc",
    );

    let mut boost_far = Biquad::peaking(SR, 1000.0, 1.0, 6.0).unwrap();
    let far = measured_db(&mut boost_far, 100.0);
    assert!(
        far.abs() < 0.2,
        "peaking bell must be flat far away: {far} dB"
    );

    let mut cut = Biquad::peaking(SR, 1000.0, 1.0, -6.0).expect("valid peaking cut");
    assert_db(
        measured_db(&mut cut, 1000.0),
        -6.0,
        0.3,
        "peaking -6 dB @ fc",
    );

    // 0 dB peaking: RBJ numerator == denominator exactly, so the
    // section is a bit-exact identity.
    let mut identity = Biquad::peaking(SR, 1000.0, 2.0, 0.0).expect("valid 0 dB peaking");
    let probe: Vec<f32> = (0..256)
        .map(|i| ((i * 37 % 211) as f32 - 105.0) / 128.0)
        .collect();
    let mut out = probe.clone();
    identity.process_buffer(&mut out);
    assert_eq!(
        out.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        probe.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        "0 dB peaking must be bit-identical to input"
    );
}

#[test]
fn frequency_clamp_is_documented_and_stable_at_extremes() {
    // 0 Hz clamps to the 10 Hz low bound; 1e9 clamps to 0.49*sr.
    let clamped_low = Biquad::lowpass(8000, 0.0, 1.0).expect("0 Hz clamps, no error");
    let at_10 = Biquad::lowpass(8000, 10.0, 1.0).unwrap();
    assert_eq!(clamped_low.coeffs(), at_10.coeffs());

    let clamped_high = Biquad::lowpass(8000, 1.0e9, 1.0).expect("high freq clamps, no error");
    let at_bound = Biquad::lowpass(8000, 0.49 * 8000.0, 1.0).unwrap();
    assert_eq!(clamped_high.coeffs(), at_bound.coeffs());

    // Extreme parameters: impulse response over 2000 samples stays finite.
    let cases: Vec<Biquad> = vec![
        Biquad::lowpass(8000, 0.0, 0.0001).unwrap(),
        Biquad::lowpass(8000, 1.0e9, 1.0e6).unwrap(),
        Biquad::highpass(8000, -50.0, 0.01).unwrap(),
        Biquad::highpass(8000, 1.0e9, 50.0).unwrap(),
        Biquad::peaking(8000, 50.0, 0.01, 24.0).unwrap(),
        Biquad::peaking(8000, 1.0e9, 10.0, -24.0).unwrap(),
    ];
    for (index, mut filter) in cases.into_iter().enumerate() {
        let mut impulse = vec![0.0_f32; 2000];
        impulse[0] = 1.0;
        filter.process_buffer(&mut impulse);
        assert!(
            impulse.iter().all(|s| s.is_finite()),
            "extreme case {index} produced non-finite output"
        );
    }

    // Guard errors: zero sample rate, non-finite frequency/Q/gain, Q <= 0.
    assert_eq!(
        Biquad::lowpass(0, 1000.0, 1.0).unwrap_err(),
        DspError::InvalidSampleRate(0)
    );
    assert_eq!(
        Biquad::highpass(0, 1000.0, 1.0).unwrap_err(),
        DspError::InvalidSampleRate(0)
    );
    assert!(matches!(
        Biquad::lowpass(8000, f32::NAN, 1.0).unwrap_err(),
        DspError::InvalidParameter(_)
    ));
    assert!(matches!(
        Biquad::lowpass(8000, 1000.0, 0.0).unwrap_err(),
        DspError::InvalidParameter(_)
    ));
    assert!(matches!(
        Biquad::highpass(8000, 1000.0, f32::INFINITY).unwrap_err(),
        DspError::InvalidParameter(_)
    ));
    assert!(matches!(
        Biquad::peaking(8000, 1000.0, 1.0, f32::NAN).unwrap_err(),
        DspError::InvalidParameter(_)
    ));
}

#[test]
fn impulse_response_decays_and_stays_finite() {
    for (name, mut filter) in [
        ("lowpass", Biquad::lowpass(SR, 200.0, 5.0).unwrap()),
        ("highpass", Biquad::highpass(SR, 200.0, 5.0).unwrap()),
        ("peaking", Biquad::peaking(SR, 500.0, 4.0, 12.0).unwrap()),
    ] {
        let mut signal = vec![0.0_f32; SR as usize];
        signal[0] = 1.0;
        filter.process_buffer(&mut signal);
        assert!(signal.iter().all(|s| s.is_finite()), "{name} non-finite");
        let early_peak = signal[..4800].iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        let late_peak = signal[24_000..]
            .iter()
            .fold(0.0_f32, |m, &s| m.max(s.abs()));
        println!("{name} impulse: early peak {early_peak:e}, late peak {late_peak:e}");
        assert!(early_peak > 1e-4, "{name} impulse should excite the filter");
        assert!(late_peak < 1e-4, "{name} impulse must decay: {late_peak:e}");
    }
}

#[test]
fn process_buffer_matches_process_sample_and_is_deterministic() {
    let coeffs = Biquad::peaking(SR, 750.0, 1.3, 4.5).unwrap().coeffs();
    let check = |coeffs: Coeffs| {
        let input: Vec<f32> = (0..1024)
            .map(|i| {
                let n = (i * 1_103_515_245_usize + 12345) % 65_536;
                (n as f32 / 32_768.0) - 1.0
            })
            .collect();
        let mut via_buffer = Biquad::from_coeffs(coeffs);
        let mut buffer = input.clone();
        via_buffer.process_buffer(&mut buffer);

        let mut via_sample = Biquad::from_coeffs(coeffs);
        let sample_out: Vec<f32> = input
            .iter()
            .map(|&s| via_sample.process_sample(s))
            .collect();

        let repeat = {
            let mut again = Biquad::from_coeffs(coeffs);
            let mut buf = input.clone();
            again.process_buffer(&mut buf);
            buf
        };
        assert_eq!(
            buffer.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            sample_out.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            "process_buffer must equal per-sample processing"
        );
        assert_eq!(
            buffer.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            repeat.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            "same parameters/input must be bit-deterministic"
        );
        assert_eq!(via_buffer.coeffs(), coeffs);
    };
    check(coeffs);

    // Identity filter is bit-exact passthrough for arbitrary finite input.
    let mut identity = Biquad::identity();
    let input = [0.5_f32, -0.25, 0.0, 1.0, -1.0];
    let mut out = input;
    identity.process_buffer(&mut out);
    assert_eq!(
        out.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        input.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
    );

    // set_coeffs preserves state (switching a running filter's cutoff
    // does not reset it), pinned by comparing against a clone updated
    // the same way.
    let mut running = Biquad::lowpass(SR, 2000.0, 0.707).unwrap();
    let mut tracked = running.clone();
    for s in 0..64 {
        let x = if s == 0 { 1.0 } else { 0.0 };
        let a = running.process_sample(x);
        let b = tracked.process_sample(x);
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let new_coeffs = Biquad::highpass(SR, 500.0, 0.9).unwrap().coeffs();
    running.set_coeffs(new_coeffs);
    tracked.set_coeffs(new_coeffs);
    for s in 0..64 {
        let x = (s as f32) / 64.0;
        assert_eq!(
            running.process_sample(x).to_bits(),
            tracked.process_sample(x).to_bits()
        );
    }
    running.reset();
    assert_eq!(running, Biquad::from_coeffs(new_coeffs));
}
