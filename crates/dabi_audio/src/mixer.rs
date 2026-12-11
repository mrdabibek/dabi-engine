//! Deterministic offline pull mixer (ADR-0011 Decision 3, slice-1 scope).
//!
//! Semantics (slice 1, exact and testable with no audio device):
//! - Voices sum in registration order at their gain into an output buffer
//!   that [`Mixer::render_into`] overwrites (zero-filled first, so sums
//!   never leak the caller's previous contents).
//! - No clamping or limiting: sums may exceed `1.0` (or `-1.0`). A caller
//!   that needs safety soft-limits downstream; tests assert exact sums.
//! - No resampling and no sample-rate/channel conversion: a voice whose
//!   rate/channels differ from the mixer is *skipped* — it does not
//!   advance, does not finish, and contributes silence (documented slice-1
//!   divergence-proof behaviour, pinned by tests).
//! - Non-looping voices (the only kind in slice 1) end silently at their
//!   last frame and are removed at the end of the render that finishes
//!   them. [`VoiceId`]s are plain indices into the live voices vector and
//!   are therefore *unstable across removals* (removal shifts later
//!   voices down) — documented slice-1 limitation.

use crate::decode::PcmData;

/// Identifier of a registered voice: an index into the mixer's current
/// voices vector. Unstable after a voice finishes and is removed (later
/// indices shift) — slice-1 limitation, see module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoiceId(pub usize);

/// One sounding clip instance. Fields are private; voices are created
/// only by [`Mixer::add_voice`].
#[derive(Clone, Debug)]
pub struct Voice {
    pcm: PcmData,
    position_frames: usize,
    gain: f32,
    finished: bool,
}

impl Voice {
    pub(crate) fn new(pcm: PcmData, gain: f32) -> Self {
        let finished = pcm.frames() == 0;
        Self {
            pcm,
            position_frames: 0,
            gain,
            finished,
        }
    }
}

/// Offline mixer with a fixed sample rate / channel count.
#[derive(Clone, Debug)]
pub struct Mixer {
    voices: Vec<Voice>,
    /// Mixer sample rate (Hz). Voices at any other rate are skipped.
    pub sample_rate: u32,
    /// Mixer channel count. Expected `1..=8`; `0` is defensively treated
    /// as mono in [`Mixer::render_into`] to avoid a divide-by-zero.
    pub channels: u16,
}

impl Mixer {
    /// Create an empty mixer for `sample_rate` Hz / `channels` channels.
    #[must_use]
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            voices: Vec::new(),
            sample_rate,
            channels,
        }
    }

    /// Effective channel count used by the render loop (see type docs).
    fn render_channels(&self) -> usize {
        usize::from(self.channels.max(1))
    }

    /// Register a voice playing `pcm` at `gain` (no validation/clamping
    /// of `gain`; NaN/∞ propagate into the mix arithmetically). Returns
    /// the voice's [`VoiceId`] (unstable across voice removals, see
    /// module docs). Mismatched-rate/channel voices are accepted here
    /// and skipped by [`Mixer::render_into`].
    pub fn add_voice(&mut self, pcm: PcmData, gain: f32) -> VoiceId {
        let id = VoiceId(self.voices.len());
        self.voices.push(Voice::new(pcm, gain));
        id
    }

    /// Number of not-yet-finished voices. A voice removed at the end of
    /// [`Mixer::render_into`] no longer counts; a zero-length voice
    /// added but not yet rendered does not count either.
    #[must_use]
    pub fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| !v.finished).count()
    }

    /// Render `out` (overwritten): zero-fill, then sum every matching
    /// voice at its gain, advancing each contributing voice by the
    /// number of frames rendered. Returns the number of whole frames
    /// rendered.
    ///
    /// `out.len()` is expected to be a multiple of the channel count; a
    /// trailing partial frame is left untouched and not rendered
    /// (floor-frame handling — deliberately no debug assert, so the
    /// behaviour is identical in debug and release builds and there is
    /// no panic path in the render loop). Finished voices are removed
    /// when this call returns. Skipped (mismatched) voices neither
    /// advance nor finish.
    pub fn render_into(&mut self, out: &mut [f32]) -> usize {
        let channels = self.render_channels();
        let frames = out.len() / channels;
        let usable = &mut out[..frames * channels];
        for sample in usable.iter_mut() {
            *sample = 0.0;
        }

        for voice in &mut self.voices {
            if voice.finished {
                continue;
            }
            // Slice-1 skip rule: mismatched voices contribute nothing,
            // do not advance, and never finish via rendering.
            if voice.pcm.sample_rate != self.sample_rate
                || usize::from(voice.pcm.channels) != channels
            {
                continue;
            }
            let total = voice.pcm.frames();
            if total == 0 {
                voice.finished = true;
                continue;
            }
            let start = voice.position_frames.min(total);
            let count = (total - start).min(frames);
            for f in 0..count {
                let src_frame = start + f;
                let dst_base = f * channels;
                let src_base = src_frame * channels;
                for c in 0..channels {
                    usable[dst_base + c] += voice.pcm.samples[src_base + c] * voice.gain;
                }
            }
            voice.position_frames = start + count;
            if voice.position_frames >= total {
                voice.finished = true;
            }
        }

        self.voices.retain(|v| !v.finished);
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn mismatched_rate_voice_never_advances_or_finishes() {
        let mut mixer = Mixer::new(44_100, 1);
        mixer.add_voice(pcm(22_050, 1, vec![0.75, 0.75]), 1.0);
        let mut out = vec![9.0; 4];
        assert_eq!(mixer.render_into(&mut out), 4);
        assert_eq!(bits(&out), bits(&[0.0, 0.0, 0.0, 0.0]));
        assert_eq!(mixer.active_voices(), 1);
        assert_eq!(mixer.voices[0].position_frames, 0);
        assert!(!mixer.voices[0].finished);
        // A second render still skips it (it does not creep forward).
        let mut out2 = vec![9.0; 2];
        assert_eq!(mixer.render_into(&mut out2), 2);
        assert_eq!(mixer.voices[0].position_frames, 0);
        assert_eq!(mixer.active_voices(), 1);
    }

    #[test]
    fn mismatched_channels_voice_is_skipped() {
        let mut mixer = Mixer::new(8000, 2);
        mixer.add_voice(pcm(8000, 1, vec![0.5, 0.5]), 1.0);
        let mut out = vec![9.0; 4];
        assert_eq!(mixer.render_into(&mut out), 2);
        assert_eq!(bits(&out), bits(&[0.0, 0.0, 0.0, 0.0]));
        assert_eq!(mixer.voices[0].position_frames, 0);
    }

    #[test]
    fn positioned_voice_advances_then_finishes() {
        let mut mixer = Mixer::new(8000, 1);
        mixer.add_voice(pcm(8000, 1, vec![0.25, 0.5, 0.75]), 1.0);
        let mut out = vec![0.0; 2];
        assert_eq!(mixer.render_into(&mut out), 2);
        assert_eq!(bits(&out), bits(&[0.25, 0.5]));
        assert_eq!(mixer.voices[0].position_frames, 2);
        assert_eq!(mixer.active_voices(), 1);
        let mut out = vec![0.0; 4];
        assert_eq!(mixer.render_into(&mut out), 4);
        assert_eq!(bits(&out), bits(&[0.75, 0.0, 0.0, 0.0]));
        assert_eq!(mixer.active_voices(), 0);
        assert!(mixer.voices.is_empty());
    }
}
