//! Freeverb-style stereo reverb tests: wet-only impulse decay over time,
//! dry bypass bit-exactness, room-size decay direction, width collapse,
//! long-silence denormal/finiteness check, determinism, and guards.
//! Pure offline processing — no audio device.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // test-side timing/statistics

use dabi_audio::{DspError, Reverb, ReverbParams};

const SR: u32 = 44_100;

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn wet_only(room_size: f32, damping: f32, width: f32) -> ReverbParams {
    ReverbParams {
        room_size,
        damping,
        width,
        wet: 1.0,
        dry: 0.0,
    }
}

#[test]
fn wet_impulse_tail_decays_over_time() {
    let mut reverb = Reverb::new(SR, wet_only(0.6, 0.3, 1.0)).expect("valid reverb");
    let frames = (SR as usize) * 2;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for n in 0..frames {
        let (l, r) = if n == 0 {
            reverb.process_stereo(1.0, 1.0)
        } else {
            reverb.process_stereo(0.0, 0.0)
        };
        left.push(l);
        right.push(r);
    }
    assert!(left.iter().all(|s| s.is_finite()));
    assert!(right.iter().all(|s| s.is_finite()));

    let window = SR as usize / 20; // 50 ms
    let early = rms(&left[..window]);
    let late_start = (SR as usize) * 35 / 100; // 350 ms
    let late = rms(&left[late_start..late_start + window]);
    let very_late_start = SR as usize; // 1.0 s
    let very_late = rms(&left[very_late_start..very_late_start + window]);
    println!(
        "reverb impulse RMS: early(0-50ms)={early:.6e}, late(350-400ms)={late:.6e}, very_late(1.0-1.05s)={very_late:.6e}"
    );
    assert!(early > 0.0, "early tail must be nonzero");
    assert!(early > late, "tail must decay from early to late");
    assert!(late > very_late, "tail must keep decaying to 1 s");

    // Tail must remain finite and eventually tiny at 2 s.
    let tail = rms(&left[frames - window..]);
    println!("reverb tail RMS at 2 s: {tail:.6e}");
    assert!(tail < 1e-4, "tail should be far decayed by 2 s: {tail:e}");
}

#[test]
fn wet_zero_bypasses_bit_exactly() {
    let params = ReverbParams {
        room_size: 0.5,
        damping: 0.5,
        width: 0.7,
        wet: 0.0,
        dry: 1.0,
    };
    let mut reverb = Reverb::new(SR, params).unwrap();
    let mut state = 0x1234_5678_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Deterministic pseudo-random f32 in [-1, 1).
        ((state >> 8) as f32 / 8_388_608.0) - 1.0
    };
    for _ in 0..500 {
        let l = next();
        let r = next();
        let (out_l, out_r) = reverb.process_stereo(l, r);
        assert_eq!(out_l.to_bits(), l.to_bits(), "dry bypass L bit-exact");
        assert_eq!(out_r.to_bits(), r.to_bits(), "dry bypass R bit-exact");
    }

    // Wet-zero with non-unity dry scales exactly dry * input.
    let mut dry_only = Reverb::new(
        SR,
        ReverbParams {
            wet: 0.0,
            dry: 0.25,
            ..ReverbParams::default()
        },
    )
    .unwrap();
    for (l, r) in [(1.0_f32, -0.5_f32), (0.3, 0.7), (-0.125, 0.0)] {
        let (out_l, out_r) = dry_only.process_stereo(l, r);
        assert_eq!(out_l.to_bits(), (l * 0.25).to_bits());
        assert_eq!(out_r.to_bits(), (r * 0.25).to_bits());
    }
}

#[test]
fn room_size_controls_tail_length_direction() {
    let measure = |room_size: f32| -> f64 {
        let mut reverb = Reverb::new(SR, wet_only(room_size, 0.2, 1.0)).unwrap();
        let total = (SR as usize) * 4 / 10; // 0.4 s
        let mut mono = Vec::with_capacity(total);
        for n in 0..total {
            let (l, _) = if n == 0 {
                reverb.process_stereo(1.0, 1.0)
            } else {
                reverb.process_stereo(0.0, 0.0)
            };
            mono.push(l);
        }
        let start = (SR as usize) * 25 / 100;
        let len = (SR as usize) / 20;
        rms(&mono[start..start + len])
    };
    let small = measure(0.1);
    let big = measure(0.9);
    println!("reverb tail RMS 250-300ms: small room={small:.6e}, big room={big:.6e}");
    assert!(small > 0.0, "small room tail should still be audible");
    assert!(
        big > small * 2.0,
        "bigger room must decay slower: small={small:e}, big={big:e}"
    );
}

#[test]
fn width_zero_collapses_wet_stereo_to_identical_channels() {
    let mut reverb = Reverb::new(SR, wet_only(0.5, 0.4, 0.0)).unwrap();
    let mut moved = 0;
    for n in 0..2000 {
        let (l, r) = if n == 0 {
            reverb.process_stereo(1.0, -0.5)
        } else {
            reverb.process_stereo(0.0, 0.0)
        };
        assert_eq!(
            l.to_bits(),
            r.to_bits(),
            "width 0 must produce identical L/R bits at frame {n}"
        );
        if l != 0.0 {
            moved += 1;
        }
    }
    assert!(moved > 0, "wet signal should be nonzero");

    // Width 1 with a stereo-asymmetric impulse must decorrelate.
    let mut wide = Reverb::new(SR, wet_only(0.5, 0.4, 1.0)).unwrap();
    let mut differing = 0;
    for n in 0..4000 {
        let (l, r) = if n == 0 {
            wide.process_stereo(1.0, -0.5)
        } else {
            wide.process_stereo(0.0, 0.0)
        };
        if l.to_bits() != r.to_bits() {
            differing += 1;
        }
    }
    assert!(differing > 0, "width 1 should spread stereo channels");
}

#[test]
fn interleaved_processing_matches_process_stereo_and_is_deterministic() {
    let sample_frames = 1500;
    let mut state = 0x0BAD_F00D_u32;
    let mut input = Vec::with_capacity(sample_frames * 2);
    for _ in 0..sample_frames * 2 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        input.push(((state >> 9) as f32 / 4_194_304.0) - 1.0);
    }
    let params = ReverbParams {
        room_size: 0.65,
        damping: 0.25,
        width: 0.8,
        wet: 0.5,
        dry: 0.5,
    };
    let mut a = Reverb::new(SR, params).unwrap();
    let mut b = Reverb::new(SR, params).unwrap();
    let mut interleaved = input.clone();
    a.process_interleaved(&mut interleaved);

    let mut pair_out = Vec::with_capacity(input.len());
    for pair in input.as_chunks::<2>().0 {
        let (l, r) = b.process_stereo(pair[0], pair[1]);
        pair_out.push(l);
        pair_out.push(r);
    }
    assert_eq!(
        interleaved.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        pair_out.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        "interleaved and per-frame processing must match"
    );

    let mut c = Reverb::new(SR, params).unwrap();
    let mut repeated = input.clone();
    c.process_interleaved(&mut repeated);
    assert_eq!(
        interleaved.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        repeated.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        "reverb must be deterministic"
    );

    // Trailing odd sample is untouched (6 samples = 3 frames + 1 tail).
    let mut odd = input[..6].to_vec();
    odd.push(0.123_456_f32);
    let mut d = Reverb::new(SR, params).unwrap();
    d.process_interleaved(&mut odd);
    assert_eq!(odd[6].to_bits(), 0.123_456_f32.to_bits());
}

#[test]
fn long_silence_after_impulse_stays_finite_and_flushes() {
    let mut reverb = Reverb::new(SR, wet_only(0.5, 0.4, 1.0)).unwrap();
    let (first_l, first_r) = reverb.process_stereo(1.0, 1.0);
    assert!(first_l.is_finite() && first_r.is_finite());
    let mut max_finite = 0.0_f32;
    let mut last_second_max = 0.0_f32;
    let total = SR as usize * 10; // 10 s of silence
    let last_second_start = total - SR as usize;
    for n in 1..total {
        let (l, r) = reverb.process_stereo(0.0, 0.0);
        assert!(
            l.is_finite() && r.is_finite(),
            "non-finite tail at frame {n}: {l}, {r}"
        );
        max_finite = max_finite.max(l.abs()).max(r.abs());
        if n >= last_second_start {
            last_second_max = last_second_max.max(l.abs()).max(r.abs());
        }
    }
    println!(
        "reverb 10 s silence after impulse: overall max {max_finite:e}, last-second max {last_second_max:e}"
    );
    assert!(
        last_second_max < 1e-6,
        "denormal guard should flush tail: {last_second_max:e}"
    );

    // reset() clears the tail completely.
    reverb.reset();
    for _ in 0..100 {
        let (l, r) = reverb.process_stereo(0.0, 0.0);
        assert_eq!(l.to_bits(), 0.0_f32.to_bits());
        assert_eq!(r.to_bits(), 0.0_f32.to_bits());
    }
}

#[test]
fn guards_and_parameter_clamping() {
    assert_eq!(
        Reverb::new(0, ReverbParams::default()).unwrap_err(),
        DspError::InvalidSampleRate(0)
    );
    for bad in [
        ReverbParams {
            room_size: f32::NAN,
            ..ReverbParams::default()
        },
        ReverbParams {
            damping: f32::INFINITY,
            ..ReverbParams::default()
        },
        ReverbParams {
            width: f32::NAN,
            ..ReverbParams::default()
        },
        ReverbParams {
            wet: f32::NAN,
            ..ReverbParams::default()
        },
        ReverbParams {
            dry: f32::NEG_INFINITY,
            ..ReverbParams::default()
        },
    ] {
        assert!(matches!(
            Reverb::new(SR, bad).unwrap_err(),
            DspError::InvalidParameter(_)
        ));
    }

    let clamped = Reverb::new(
        8000,
        ReverbParams {
            room_size: -2.0,
            damping: 3.0,
            width: 9.0,
            wet: 0.4,
            dry: 0.6,
        },
    )
    .unwrap();
    assert_eq!(
        clamped.params(),
        ReverbParams {
            room_size: 0.0,
            damping: 1.0,
            width: 1.0,
            wet: 0.4,
            dry: 0.6,
        }
    );
}
