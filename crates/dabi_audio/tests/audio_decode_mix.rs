//! Integration tests (ADR-0011 slice a–c): synthesised WAV fixtures
//! decoded through the public facade, offline mixer exactness, ring
//! contract via the public type, and the `NullSink` fallback.
//!
//! No test here touches an audio device. The single cpal test is
//! `#[ignore]`d (manual path only) and writes zeros — silence by
//! construction — even when run by hand.

use dabi_audio::{
    AudioError, AudioSink, Mixer, NullSink, PcmData, SampleRing, decode_audio, decode_wav,
};

/// Hand-written RIFF/WAVE PCM16 fixture builder (no encoder dependency).
/// `samples` are interleaved signed 16-bit values.
fn make_wav_pcm16(channels: u16, sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len() * 2).expect("test fixture fits u32");
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&(channels * 2).to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|s| s.to_bits()).collect()
}

fn expected_f32(s16: &[i16]) -> Vec<u32> {
    // symphonia converts s16 -> f32 by dividing by 32768.0 exactly
    // (symphonia-core conv.rs: `s as f32 / 32_768.0`).
    s16.iter()
        .map(|s| (f32::from(*s) / 32_768.0).to_bits())
        .collect()
}

#[test]
fn decode_mono_wav_exact_samples() {
    // Pattern from the slice spec: (i % 7 - 3) * 1000 as s16.
    let s16: Vec<i16> = (0..14).map(|i| ((i % 7) - 3) * 1000).collect();
    let bytes = make_wav_pcm16(1, 8000, &s16);

    let pcm = decode_audio(&bytes).expect("mono wav decodes");
    assert_eq!(pcm.sample_rate, 8000);
    assert_eq!(pcm.channels, 1);
    assert_eq!(pcm.frames(), 14);
    assert_eq!(bits(&pcm.samples), expected_f32(&s16));

    // decode_wav takes the same path after the RIFF magic check.
    let pcm_wav = decode_wav(&bytes).expect("decode_wav decodes wav");
    assert_eq!(pcm_wav, pcm);
}

#[test]
fn decode_stereo_wav_interleaving() {
    // Left ramps up, right is its negation: catches channel swaps.
    let mut s16 = Vec::new();
    for i in 0..6i16 {
        s16.push(i * 1000);
        s16.push(-i * 1000);
    }
    let bytes = make_wav_pcm16(2, 44_100, &s16);
    let pcm = decode_wav(&bytes).expect("stereo wav decodes");
    assert_eq!(pcm.sample_rate, 44_100);
    assert_eq!(pcm.channels, 2);
    assert_eq!(pcm.frames(), 6);
    assert_eq!(bits(&pcm.samples), expected_f32(&s16));
}

#[test]
fn decode_wav_rejects_non_riff() {
    let junk = b"this is definitely not a wav file at all........";
    match decode_wav(junk) {
        Err(AudioError::Decode(msg)) => assert!(msg.contains("RIFF"), "msg: {msg}"),
        other => panic!("expected Decode error for non-RIFF input, got {other:?}"),
    }
    // Shorter than the 12-byte magic window also fails the guard.
    match decode_wav(b"RIFF") {
        Err(AudioError::Decode(_)) => {}
        other => panic!("expected Decode error for truncated input, got {other:?}"),
    }
}

#[test]
fn decode_corrupt_bytes_err_not_panic() {
    let junk = b"not audio at all, just text pretending to be media";
    match decode_audio(junk) {
        Err(AudioError::Decode(_)) => {}
        other => panic!("expected Decode error for corrupt input, got {other:?}"),
    }
    // RIFF magic but no valid chunks: probe failure, still a clean Err.
    let mut fake = b"RIFF".to_vec();
    fake.extend_from_slice(&100u32.to_le_bytes());
    fake.extend_from_slice(b"WAVEjunkjunkjunk");
    match decode_wav(&fake) {
        Err(AudioError::Decode(_)) => {}
        other => panic!("expected Decode error for fake RIFF, got {other:?}"),
    }
}

#[test]
fn decode_nine_channel_wav_rejected() {
    // Header claims 9 channels with a few frames of data. Verified
    // behaviour (2026-12-11 run): symphonia accepts the header and
    // reports 9 channels, so our pre-decode policy check fires with
    // TooManyChannels(9) before any packet is decoded.
    let frames = 4usize;
    let s16 = vec![100i16; frames * 9];
    let bytes = make_wav_pcm16(9, 8000, &s16);
    match decode_audio(&bytes) {
        Err(AudioError::TooManyChannels(9)) => {}
        other => panic!("expected TooManyChannels(9) for 9-channel wav, got {other:?}"),
    }
}

#[test]
fn mixer_exact_sums_two_voices_no_clamp() {
    // Voice A: constant 0.25 at gain 2 -> 0.5 contributions.
    // Voice B: sequence at gain 0.5.
    // All values are exact binary fractions; sums are asserted bit-exact.
    // The 1.5 sum also pins the documented no-clamp behaviour.
    let mut mixer = Mixer::new(8000, 1);
    let id_a = mixer.add_voice(
        PcmData {
            sample_rate: 8000,
            channels: 1,
            samples: vec![0.25, 0.25, 0.25, 0.25],
        },
        2.0,
    );
    let id_b = mixer.add_voice(
        PcmData {
            sample_rate: 8000,
            channels: 1,
            samples: vec![0.25, -0.75, 2.0],
        },
        0.5,
    );
    assert_eq!(id_a.0, 0);
    assert_eq!(id_b.0, 1);
    assert_eq!(mixer.active_voices(), 2);

    // Pre-filled with sentinel: render_into overwrites (zero + sums).
    let mut out = vec![9.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_eq!(bits(&out), bits(&[0.625, 0.125, 1.5, 0.5]));
    // Both voices consumed: B ended at frame 3, A at frame 4.
    assert_eq!(mixer.active_voices(), 0);
}

#[test]
fn mixer_empty_renders_silence_and_finished_voice_removed() {
    let mut mixer = Mixer::new(8000, 1);
    let mut out = vec![3.0f32; 3];
    assert_eq!(mixer.render_into(&mut out), 3);
    assert_eq!(bits(&out), bits(&[0.0, 0.0, 0.0]));

    mixer.add_voice(
        PcmData {
            sample_rate: 8000,
            channels: 1,
            samples: vec![0.5, 0.5],
        },
        1.0,
    );
    assert_eq!(mixer.active_voices(), 1);
    let mut out = vec![0.0f32; 4];
    assert_eq!(mixer.render_into(&mut out), 4);
    assert_eq!(bits(&out), bits(&[0.5, 0.5, 0.0, 0.0]));
    assert_eq!(mixer.active_voices(), 0);
}

#[test]
fn mixer_mismatched_voice_skipped_via_public_api() {
    // Rate mismatch: contributes silence, stays registered (it never
    // advances and never finishes — unit tests in mixer.rs pin the
    // internal position; here the public symptoms are pinned).
    let mut mixer = Mixer::new(44_100, 1);
    mixer.add_voice(
        PcmData {
            sample_rate: 22_050,
            channels: 1,
            samples: vec![0.75, 0.75],
        },
        1.0,
    );
    let mut out = vec![9.0f32; 2];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.0, 0.0]));
    assert_eq!(mixer.active_voices(), 1);
}

#[test]
fn mixer_partial_frame_tail_untouched() {
    // Stereo mixer, 5-sample output: 2 whole frames render, the
    // trailing sample keeps its sentinel value.
    let mut mixer = Mixer::new(8000, 2);
    mixer.add_voice(
        PcmData {
            sample_rate: 8000,
            channels: 2,
            samples: vec![0.25, 0.5, 0.75, 1.0],
        },
        1.0,
    );
    let mut out = vec![99.0f32; 5];
    assert_eq!(mixer.render_into(&mut out), 2);
    assert_eq!(bits(&out), bits(&[0.25, 0.5, 0.75, 1.0, 99.0]));
}

#[test]
fn ring_public_contract() {
    let ring = SampleRing::new(4);
    assert_eq!(ring.capacity(), 4);
    assert!(ring.is_empty());
    assert_eq!(ring.push_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]), 4);
    assert_eq!(ring.len(), 4);
    let mut out = [0.0f32; 4];
    assert_eq!(ring.pop_slice(&mut out), 4);
    assert_eq!(bits(&out), bits(&[1.0, 2.0, 3.0, 4.0]));
    assert!(ring.is_empty());
}

#[test]
fn null_sink_discards_and_counts() {
    let mut sink = NullSink::new(48_000, 2);
    assert_eq!(sink.sample_rate(), 48_000);
    assert_eq!(sink.channels(), 2);
    sink.write(&[0.5, -0.5, 0.25]);
    sink.write(&[]);
    sink.write(&[1.0; 5]);
    assert_eq!(sink.discarded_samples(), 8);
    assert_eq!(sink.discarded_frames(), 4);
}

/// Manual-device test (ADR-0011 slice c): builds a real F32 output
/// stream, starts it, pushes 100 ms of zeros (silence), waits briefly,
/// and drops it. Inaudible by construction. Ignored by default — never
/// run by CI; a human runs it explicitly on a device host.
#[cfg(feature = "cpal")]
#[test]
#[ignore = "manual: builds real output stream (silent zeros)"]
fn manual_cpal_sink_silent_zeros() {
    use std::time::Duration;

    let mut sink = dabi_audio::open_default_sink().expect("manual host has a default output");
    assert!(sink.sample_rate() > 0);
    assert!(sink.channels() >= 1);
    let frames_100ms = (sink.sample_rate() / 10) as usize;
    let zeros = vec![0.0f32; frames_100ms * sink.channels() as usize];
    sink.write(&zeros);
    std::thread::sleep(Duration::from_millis(250));
    // Construction/write/drop only — loudness claims: none.
    drop(sink);
}
