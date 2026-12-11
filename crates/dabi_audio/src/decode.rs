//! Whole-buffer decode to owned interleaved f32 PCM (ADR-0011 Decisions
//! 1 and 5: source bytes are cooked/stored, decoding happens at load).
//!
//! Implementation notes (from `docs/research/audio-cpal-probe.md` §3):
//! - symphonia 0.6.1 format detection probes the leading bytes of the
//!   [`MediaSourceStream`]; the `Hint` extension is only a guess and does
//!   not mislead the probe. [`decode_audio`] therefore passes no hint and
//!   accepts any supported container; [`decode_wav`] pre-checks the
//!   RIFF/WAVE magic and pins the `.wav` hint.
//! - `copy_to_vec_interleaved` *resizes* its destination to the packet
//!   length — it does not append. Each packet is therefore copied to a
//!   per-packet temp `Vec<f32>` and `extend`ed into the result. The same
//!   call performs the sample-format conversion to f32 (for s16 sources
//!   this divides by 32768.0 exactly).

use std::io::Cursor;

use symphonia::core::audio::Channels;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

/// Maximum decoded frames accepted by [`decode_audio`] / [`decode_wav`].
/// Enforced before the decode loop when the container reports a frame
/// count, and by an accumulation guard during decoding (either way the
/// error is [`AudioError::TooLarge`]).
pub const MAX_PCM_FRAMES: u64 = 1 << 24;

/// Maximum channel count accepted by the decoders (slice-1 policy:
/// channels `1..=8`).
pub const MAX_CHANNELS: u16 = 8;

/// Errors returned by the `dabi_audio` public surface.
///
/// The `Decode` bucket carries symphonia/container error text (symphonia
/// types never escape this crate); `Backend` carries cpal/host error
/// text from the sink layer.
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    /// Input could not be probed/decoded, or a required track property
    /// (sample rate, channels) was missing.
    #[error("audio decode failed: {0}")]
    Decode(String),
    /// The stream has more channels than [`MAX_CHANNELS`].
    #[error("too many audio channels: {0} (max {MAX_CHANNELS})")]
    TooManyChannels(u16),
    /// The stream exceeds [`MAX_PCM_FRAMES`] frames.
    #[error("audio too large: {frames} frames (max {MAX_PCM_FRAMES})")]
    TooLarge {
        /// Frame count that exceeded the cap (reported, not clamped).
        frames: u64,
    },
    /// The output device offers no usable format for this slice
    /// (F32 only).
    #[error("unsupported audio format: {0}")]
    UnsupportedFormat(String),
    /// Output-backend failure (no device, build/play error, ...). The
    /// caller can fall back to [`crate::NullSink`] — see ADR-0011.
    #[error("audio backend failed: {0}")]
    Backend(String),
}

/// Owned decoded audio: interleaved f32 samples in roughly `-1.0..=1.0`
/// (conversion from the source sample format happens once, at this
/// decode boundary).
#[derive(Clone, Debug, PartialEq)]
pub struct PcmData {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count (`1..=8` for anything produced by this module).
    pub channels: u16,
    /// Interleaved samples: `samples[frame * channels + channel]`.
    pub samples: Vec<f32>,
}

impl PcmData {
    /// Number of whole frames: `samples.len() / channels` (0 when
    /// `channels == 0`). A trailing partial frame, if a caller built one
    /// by hand, is not counted.
    #[must_use]
    pub const fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }
}

/// Decode any supported container (WAV / OGG Vorbis / FLAC / MP3 per the
/// pinned symphonia feature set) from memory.
///
/// # Errors
///
/// - [`AudioError::Decode`] — unrecognised/corrupt input, missing audio
///   track, or missing sample-rate/channel metadata.
/// - [`AudioError::TooManyChannels`] — more than [`MAX_CHANNELS`]
///   channels (checked from track parameters before decoding).
/// - [`AudioError::TooLarge`] — more than [`MAX_PCM_FRAMES`] frames
///   (checked up front when the container reports a count, and by an
///   accumulation guard during decoding).
pub fn decode_audio(bytes: &[u8]) -> Result<PcmData, AudioError> {
    decode_inner(bytes, None)
}

/// Decode a WAV file, verifying the RIFF/WAVE magic first.
///
/// This keeps the slice-1 primary surface name from ADR-0011: unlike
/// [`decode_audio`], non-RIFF input (including valid non-WAV audio) is
/// rejected with [`AudioError::Decode`] before probing.
///
/// # Errors
///
/// Same as [`decode_audio`], plus [`AudioError::Decode`] when the input
/// is shorter than 12 bytes or is not RIFF/WAVE.
pub fn decode_wav(bytes: &[u8]) -> Result<PcmData, AudioError> {
    let is_riff_wave = bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE";
    if !is_riff_wave {
        return Err(AudioError::Decode(
            "not a RIFF/WAVE file (missing RIFF/WAVE magic)".to_string(),
        ));
    }
    decode_inner(bytes, Some("wav"))
}

fn decode_inner(bytes: &[u8], extension: Option<&str>) -> Result<PcmData, AudioError> {
    let mut hint = Hint::new();
    if let Some(ext) = extension {
        hint.with_extension(ext);
    }
    let source = MediaSourceStream::new(
        Box::new(Cursor::new(bytes.to_vec())),
        MediaSourceStreamOptions::default(),
    );
    let mut reader = symphonia::default::get_probe()
        .probe(
            &hint,
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| AudioError::Decode(format!("probe failed: {e}")))?;

    let track = reader
        .default_track(TrackType::Audio)
        .cloned()
        .ok_or_else(|| AudioError::Decode("no audio track".to_string()))?;
    let track_id = track.id;
    let params = match &track.codec_params {
        Some(CodecParameters::Audio(p)) => p.clone(),
        _ => {
            return Err(AudioError::Decode(
                "audio track has no codec parameters".to_string(),
            ));
        }
    };

    // Pre-decode policy checks from track parameters (no samples decoded yet).
    let channels = params
        .channels
        .as_ref()
        .map(Channels::count)
        .ok_or_else(|| AudioError::Decode("missing channel count".to_string()))?;
    if channels == 0 {
        return Err(AudioError::Decode("zero audio channels".to_string()));
    }
    if channels > usize::from(MAX_CHANNELS) {
        let reported = u16::try_from(channels).unwrap_or(u16::MAX);
        return Err(AudioError::TooManyChannels(reported));
    }
    let channels_u16 =
        u16::try_from(channels).map_err(|_| AudioError::TooManyChannels(u16::MAX))?;
    let sample_rate = params
        .sample_rate
        .filter(|r| *r > 0)
        .ok_or_else(|| AudioError::Decode("missing sample rate".to_string()))?;
    if let Some(n_frames) = track.num_frames
        && n_frames > MAX_PCM_FRAMES
    {
        return Err(AudioError::TooLarge { frames: n_frames });
    }

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| AudioError::Decode(format!("decoder init failed: {e}")))?;

    let channels_usize = usize::from(channels_u16);
    let mut samples: Vec<f32> = Vec::new();
    let mut tmp: Vec<f32> = Vec::new();
    loop {
        let packet = match reader.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(e) => return Err(AudioError::Decode(format!("packet read failed: {e}"))),
        };
        if packet.track_id != track_id {
            continue;
        }
        let audio = decoder
            .decode(&packet)
            .map_err(|e| AudioError::Decode(format!("packet decode failed: {e}")))?;
        let packet_frames = audio.frames();
        // Accumulation guard: stop (typed error) instead of growing past
        // the cap when the container did not report a frame count.
        let total_frames = (samples.len() / channels_usize) as u64 + packet_frames as u64;
        if total_frames > MAX_PCM_FRAMES {
            return Err(AudioError::TooLarge {
                frames: total_frames,
            });
        }
        // copy_to_vec_interleaved RESIZES `tmp` to this packet's length
        // (probeB quirk) — append via temp + extend, never directly.
        audio.copy_to_vec_interleaved(&mut tmp);
        samples.extend_from_slice(&tmp);
    }

    Ok(PcmData {
        sample_rate,
        channels: channels_u16,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_floor_divides_by_channels() {
        let pcm = PcmData {
            sample_rate: 8000,
            channels: 2,
            samples: vec![0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(pcm.frames(), 2);
        let zero_ch = PcmData {
            sample_rate: 8000,
            channels: 0,
            samples: vec![1.0],
        };
        assert_eq!(zero_ch.frames(), 0);
    }
}
