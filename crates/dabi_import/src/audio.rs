//! WAV (RIFF) header import into canonical audio data.
//!
//! Hand-rolled bounded RIFF walk (std-only, like the native OBJ parser):
//! `dabi_import` (Tier 3) must not depend on `dabi_audio` (also Tier 3),
//! and ADR-0011 Decision 5 forbids decoding in the importer — source
//! bytes are stored verbatim and decoded at runtime by `dabi_audio`.
//! This module therefore validates only the container header: the
//! `fmt ` chunk fields and the `data` chunk extent. Sample-level
//! validation (decode success, `MAX_PCM_FRAMES` accumulation caps in
//! `dabi_audio`) is deferred to runtime load.
//!
//! Channel policy mirrors the runtime decoder caps: channels must be
//! `1..=8` (cf. `dabi_audio::MAX_CHANNELS`); the values are spelled out
//! here because `dabi_import` cannot depend on `dabi_audio` to read them.

use dabi_asset_types::{AudioData, AudioSource};

use crate::ImportError;

/// RIFF/WAVE header length: `"RIFF"` + size + `"WAVE"`.
const RIFF_HEADER_LEN: usize = 12;
/// Chunk header length: 4-byte id + `u32` little-endian size.
const CHUNK_HEADER_LEN: usize = 8;
/// Minimum `fmt ` chunk size (WAVEFORMATEX without `cbSize`/extension).
const MIN_FMT_CHUNK_LEN: usize = 16;
/// Maximum accepted channel count (mirrors `dabi_audio::MAX_CHANNELS`).
const MAX_WAV_CHANNELS: u16 = 8;
/// WAVE audio format tag for integer PCM.
const WAVE_FORMAT_PCM: u16 = 1;
/// WAVE audio format tag for IEEE float.
const WAVE_FORMAT_FLOAT: u16 = 3;

/// Imports a WAV (RIFF/WAVE) buffer into canonical [`AudioData`].
///
/// The whole input is stored verbatim as
/// [`AudioSource::Embedded`] with mime `"audio/wav"` (ADR-0011
/// Decision 5: cook/store source bytes, decode at runtime — this
/// importer never decodes samples). The returned `name` is empty (WAV
/// chunks carry no clip name in this slice); `sample_rate`,
/// `channels`, and `duration_secs` are derived from the header:
///
/// * Bounded RIFF walk: at least 12 bytes with `RIFF`/`WAVE` magic,
///   then chunks (`id: [u8; 4]`, `size: u32` LE) with checked offsets
///   and the pad-to-even rule for odd sizes. The RIFF size field is
///   ignored (streaming writers legitimately leave it stale); chunk
///   extents are validated against the actual buffer instead. Unknown
///   chunks are skipped (including odd-size padding). A final odd-size
///   chunk may omit its pad byte at EOF. The first `fmt ` and first
///   `data` chunk win; later duplicates are skipped like unknown
///   chunks.
/// * `fmt ` chunk: at least 16 bytes. `audio_format` must be `1`
///   (integer PCM) or `3` (IEEE float); anything else (including
///   format-extensible `0xFFFE`) is unsupported in this slice.
///   Channels must be `1..=8`. Sample rate must be non-zero. Bits per
///   sample must be one of `8`/`16`/`24`/`32` for PCM or `32` for
///   float. `block_align` must equal `channels * ceil(bits / 8)` and
///   `byte_rate` must equal `sample_rate * block_align` (header
///   sanity: the duration derivation trusts both fields).
/// * `data` chunk: `frames = data_size / block_align` (floor; a
///   trailing partial frame does not count) and
///   `duration_secs = frames / sample_rate`.
///
/// This is a single-clip import: it returns [`AudioData`] only, not a
/// scene — assembling a [`dabi_asset_types::CanonicalScene`] (pushing
/// the clip into `audios`) is the caller's job.
///
/// # Errors
///
/// Every failure is [`ImportError::InvalidWav`] carrying a dynamic
/// detail string (counts and extents cannot be `&'static str`):
/// not RIFF/WAVE, truncated header or chunk, truncated chunk data,
/// missing `fmt `/`data` chunk, unsupported encoding/channel count/
/// bit depth, zero sample rate, or inconsistent `block_align`/
/// `byte_rate`.
pub fn import_wav(bytes: &[u8]) -> Result<AudioData, ImportError> {
    if bytes.len() < RIFF_HEADER_LEN {
        return Err(ImportError::InvalidWav(format!(
            "truncated RIFF/WAVE header: need {RIFF_HEADER_LEN} bytes, got {}",
            bytes.len()
        )));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(ImportError::InvalidWav("not a RIFF/WAVE file".to_owned()));
    }

    let mut fmt: Option<ParsedFmt> = None;
    let mut data_size: Option<usize> = None;
    let mut offset = RIFF_HEADER_LEN;
    while offset < bytes.len() {
        let available_header = bytes.len() - offset;
        if available_header < CHUNK_HEADER_LEN {
            return Err(ImportError::InvalidWav(format!(
                "truncated chunk header at offset {offset}: need {CHUNK_HEADER_LEN} bytes, {available_header} available"
            )));
        }
        let id: [u8; 4] = bytes[offset..offset + 4]
            .try_into()
            .map_err(|_| ImportError::InvalidWav("truncated chunk id".to_owned()))?;
        let size_word = read_u32_le(bytes, offset + 4);
        let size = usize::try_from(size_word).map_err(|_| {
            ImportError::InvalidWav(format!(
                "chunk '{}' size {size_word} does not fit in memory",
                String::from_utf8_lossy(&id)
            ))
        })?;
        let data_start = offset.checked_add(CHUNK_HEADER_LEN).ok_or_else(|| {
            ImportError::InvalidWav(format!(
                "chunk '{}' at offset {offset} overflows the buffer",
                String::from_utf8_lossy(&id)
            ))
        })?;
        let data_end = data_start.checked_add(size).ok_or_else(|| {
            ImportError::InvalidWav(format!(
                "truncated chunk '{}' at offset {offset}: size {size} overflows the buffer",
                String::from_utf8_lossy(&id)
            ))
        })?;
        if data_end > bytes.len() {
            return Err(ImportError::InvalidWav(format!(
                "truncated chunk '{}' at offset {offset}: need {size} bytes, {} available",
                String::from_utf8_lossy(&id),
                bytes.len() - data_start
            )));
        }
        let chunk = &bytes[data_start..data_end];
        if &id == b"fmt " {
            if fmt.is_none() {
                fmt = Some(parse_fmt_chunk(chunk)?);
            }
        } else if &id == b"data" && data_size.is_none() {
            data_size = Some(size);
        }
        // Advance past the chunk plus its pad byte for odd sizes. A
        // missing final pad at EOF (offset == len + 1) simply ends the
        // walk.
        offset = data_end
            .checked_add(size % 2)
            .ok_or_else(|| ImportError::InvalidWav("chunk offset overflow".to_owned()))?;
    }

    let fmt = fmt.ok_or_else(|| ImportError::InvalidWav("missing fmt chunk".to_owned()))?;
    let data_size =
        data_size.ok_or_else(|| ImportError::InvalidWav("missing data chunk".to_owned()))?;
    // block_align was validated non-zero in parse_fmt_chunk.
    let frames = u64::try_from(data_size / usize::from(fmt.block_align)).unwrap_or(u64::MAX);
    #[allow(clippy::cast_precision_loss)]
    let duration_secs = frames as f32 / fmt.sample_rate as f32;

    Ok(AudioData {
        name: String::new(),
        source: AudioSource::Embedded {
            bytes: bytes.to_vec(),
            mime: Some("audio/wav".to_owned()),
        },
        sample_rate: Some(fmt.sample_rate),
        channels: Some(fmt.channels),
        duration_secs: Some(duration_secs),
    })
}

/// Validated `fmt ` chunk fields needed for the header derivation.
struct ParsedFmt {
    channels: u16,
    sample_rate: u32,
    block_align: u16,
}

/// Parses and validates one `fmt ` chunk body (see [`import_wav`]).
fn parse_fmt_chunk(chunk: &[u8]) -> Result<ParsedFmt, ImportError> {
    if chunk.len() < MIN_FMT_CHUNK_LEN {
        return Err(ImportError::InvalidWav(format!(
            "fmt chunk too small: need at least {MIN_FMT_CHUNK_LEN} bytes, got {}",
            chunk.len()
        )));
    }
    let audio_format = read_u16_le(chunk, 0);
    let channels = read_u16_le(chunk, 2);
    let sample_rate = read_u32_le(chunk, 4);
    let byte_rate = read_u32_le(chunk, 8);
    let block_align = read_u16_le(chunk, 12);
    let bits_per_sample = read_u16_le(chunk, 14);

    if audio_format != WAVE_FORMAT_PCM && audio_format != WAVE_FORMAT_FLOAT {
        return Err(ImportError::InvalidWav(format!(
            "unsupported wav encoding: audio_format {audio_format} (expected 1 PCM or 3 float)"
        )));
    }
    if channels == 0 || channels > MAX_WAV_CHANNELS {
        return Err(ImportError::InvalidWav(format!(
            "unsupported wav channel count: {channels} (expected 1..={MAX_WAV_CHANNELS})"
        )));
    }
    if sample_rate == 0 {
        return Err(ImportError::InvalidWav(
            "invalid wav sample rate: 0".to_owned(),
        ));
    }
    let bits_supported = if audio_format == WAVE_FORMAT_FLOAT {
        bits_per_sample == 32
    } else {
        matches!(bits_per_sample, 8 | 16 | 24 | 32)
    };
    if !bits_supported {
        return Err(ImportError::InvalidWav(format!(
            "unsupported wav bit depth: {bits_per_sample} bits for audio_format {audio_format}"
        )));
    }
    if block_align == 0 {
        return Err(ImportError::InvalidWav(
            "invalid wav block_align: 0".to_owned(),
        ));
    }
    // Header sanity: frame size and byte rate must agree with the
    // channel count, bit depth, and sample rate. bits is one of the
    // supported values here, so ceil(bits/8) is 1..=4; the byte-rate
    // comparison below is done in u64 so sample_rate * block_align
    // cannot overflow.
    let bytes_per_sample = u32::from(bits_per_sample.div_ceil(8));
    let expected_block_align = u32::from(channels) * bytes_per_sample;
    if u32::from(block_align) != expected_block_align {
        return Err(ImportError::InvalidWav(format!(
            "wav block_align {block_align} inconsistent with {channels} channels x {bits_per_sample} bits (expected {expected_block_align})"
        )));
    }
    let expected_byte_rate = u64::from(sample_rate) * u64::from(block_align);
    if u64::from(byte_rate) != expected_byte_rate {
        return Err(ImportError::InvalidWav(format!(
            "wav byte_rate {byte_rate} inconsistent with sample_rate {sample_rate} x block_align {block_align} (expected {expected_byte_rate})"
        )));
    }
    Ok(ParsedFmt {
        channels,
        sample_rate,
        block_align,
    })
}

/// Little-endian `u16` at `offset`, or `0` when out of range. Callers
/// validate the containing chunk's length first (`fmt ` >= 16 bytes,
/// chunk header >= 8 bytes), so the `0` fallback is unreachable in
/// practice; it exists so this helper has no panic path.
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    let end = offset.saturating_add(2);
    bytes
        .get(offset..end)
        .and_then(|slice| <[u8; 2]>::try_from(slice).ok())
        .map_or(0, u16::from_le_bytes)
}

/// Little-endian `u32` at `offset`, or `0` when out of range; see
/// [`read_u16_le`] for why the fallback cannot hide a truncation.
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let end = offset.saturating_add(4);
    bytes
        .get(offset..end)
        .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
        .map_or(0, u32::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fmt ` chunk body for the given encoding parameters; block
    /// align / byte rate are derived consistently
    /// (`channels * ceil(bits/8)`, `sample_rate * block_align`) unless
    /// overridden. `block_align: None` derives; `Some(0)` crafts the
    /// zero-block-align case (byte rate then derives as 0 too, but the
    /// block-align-zero check fires first anyway).
    fn fmt_chunk(
        audio_format: u16,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        block_align: Option<u16>,
    ) -> Vec<u8> {
        let derived_block_align = channels * bits_per_sample.div_ceil(8);
        let block_align = block_align.unwrap_or(derived_block_align);
        let byte_rate = sample_rate * u32::from(block_align);
        let mut body = Vec::with_capacity(16);
        body.extend_from_slice(&audio_format.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&sample_rate.to_le_bytes());
        body.extend_from_slice(&byte_rate.to_le_bytes());
        body.extend_from_slice(&block_align.to_le_bytes());
        body.extend_from_slice(&bits_per_sample.to_le_bytes());
        body
    }

    /// One RIFF chunk: id + LE size + body + pad byte when odd.
    fn chunk(id: [u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + 1);
        out.extend_from_slice(&id);
        #[allow(clippy::cast_possible_truncation)]
        let size = body.len() as u32;
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    /// `data` chunk body of `frames` frames of deterministic pattern
    /// bytes at the given frame size. Content is irrelevant to the
    /// header walk (no decoding happens), only the length matters.
    fn data_body(frames: usize, frame_bytes: usize) -> Vec<u8> {
        (0..frames * frame_bytes)
            .map(|index| u8::try_from(index % 251).unwrap_or(0))
            .collect()
    }

    /// Whole RIFF/WAVE buffer: `"RIFF"` + size + `"WAVE"` + `chunks`.
    fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
        let payload_len: usize = 4 + chunks.iter().map(Vec::len).sum::<usize>();
        #[allow(clippy::cast_possible_truncation)]
        let riff_size = payload_len as u32;
        let mut out = Vec::with_capacity(8 + payload_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        for chunk in chunks {
            out.extend_from_slice(chunk);
        }
        out
    }

    /// The canonical test clip: s16 mono 22050 Hz, `frames` frames.
    fn mono_s16_wav(frames: usize) -> Vec<u8> {
        riff(&[
            chunk(*b"fmt ", &fmt_chunk(1, 1, 22050, 16, None)),
            chunk(*b"data", &data_body(frames, 2)),
        ])
    }

    fn expect_duration(audio: &AudioData, expected: f32) {
        let duration = audio.duration_secs.expect("duration derived");
        assert!(
            (duration - expected).abs() < 1e-6,
            "duration {duration} != {expected} within 1e-6"
        );
    }

    #[test]
    fn mono_s16_header_fields_exact() {
        let bytes = mono_s16_wav(11025);
        let audio = import_wav(&bytes).expect("valid wav imports");
        assert_eq!(audio.name, "");
        assert_eq!(audio.sample_rate, Some(22050));
        assert_eq!(audio.channels, Some(1));
        expect_duration(&audio, 0.5);
        match &audio.source {
            AudioSource::Embedded {
                bytes: stored,
                mime,
            } => {
                assert_eq!(stored, &bytes, "source bytes stored verbatim");
                assert_eq!(mime.as_deref(), Some("audio/wav"));
            }
            AudioSource::External { .. } => panic!("wav import must embed"),
        }
    }

    #[test]
    fn stereo_float32_header_fields() {
        // IEEE float32 stereo 44100 Hz, 4410 frames -> 0.1 s.
        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(3, 2, 44100, 32, None)),
            chunk(*b"data", &data_body(4410, 8)),
        ]);
        let audio = import_wav(&bytes).expect("float wav imports");
        assert_eq!(audio.sample_rate, Some(44100));
        assert_eq!(audio.channels, Some(2));
        expect_duration(&audio, 0.1);
    }

    #[test]
    fn unknown_odd_size_chunk_skipped_with_padding() {
        // LIST chunk with an odd body (5 bytes + 1 pad) between fmt
        // and data must be skipped by the pad-to-even rule.
        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(1, 1, 22050, 16, None)),
            chunk(*b"LIST", &[1, 2, 3, 4, 5]),
            chunk(*b"data", &data_body(2205, 2)),
        ]);
        let audio = import_wav(&bytes).expect("wav with LIST chunk imports");
        assert_eq!(audio.sample_rate, Some(22050));
        expect_duration(&audio, 0.1);
    }

    #[test]
    fn truncated_data_chunk_err() {
        let mut bytes = mono_s16_wav(100);
        // Claim a much larger data body than the buffer holds.
        bytes.truncate(bytes.len() - 100);
        let error = import_wav(&bytes).expect_err("truncated data must err");
        assert!(
            matches!(error, ImportError::InvalidWav(ref detail) if detail.contains("truncated chunk 'data'")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn bad_magic_and_short_header_err() {
        let mut bytes = mono_s16_wav(10);
        bytes[0] = b'X';
        let error = import_wav(&bytes).expect_err("bad magic must err");
        assert_eq!(
            error,
            ImportError::InvalidWav("not a RIFF/WAVE file".to_owned())
        );

        let error = import_wav(&bytes[..8]).expect_err("short header must err");
        assert!(matches!(error, ImportError::InvalidWav(_)), "{error:?}");
        let error = import_wav(&[]).expect_err("empty input must err");
        assert!(matches!(error, ImportError::InvalidWav(_)), "{error:?}");
    }

    #[test]
    fn missing_fmt_chunk_err() {
        let bytes = riff(&[chunk(*b"data", &data_body(10, 2))]);
        let error = import_wav(&bytes).expect_err("missing fmt must err");
        assert_eq!(
            error,
            ImportError::InvalidWav("missing fmt chunk".to_owned())
        );
    }

    #[test]
    fn missing_data_chunk_err() {
        let bytes = riff(&[chunk(*b"fmt ", &fmt_chunk(1, 1, 22050, 16, None))]);
        let error = import_wav(&bytes).expect_err("missing data must err");
        assert_eq!(
            error,
            ImportError::InvalidWav("missing data chunk".to_owned())
        );
    }

    #[test]
    fn too_many_channels_err() {
        // 9 channels: the header is otherwise consistent (block align
        // derived for 9 channels), so the channel cap is what fires.
        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(1, 9, 44100, 16, None)),
            chunk(*b"data", &data_body(10, 18)),
        ]);
        let error = import_wav(&bytes).expect_err("9 channels must err");
        assert!(
            matches!(error, ImportError::InvalidWav(ref detail) if detail.contains("channel count: 9")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn unsupported_bit_depth_err() {
        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(1, 1, 22050, 12, None)),
            chunk(*b"data", &data_body(10, 2)),
        ]);
        let error = import_wav(&bytes).expect_err("12-bit samples must err");
        assert!(
            matches!(error, ImportError::InvalidWav(ref detail) if detail.contains("bit depth: 12")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn zero_sample_rate_err() {
        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(1, 1, 0, 16, None)),
            chunk(*b"data", &data_body(10, 2)),
        ]);
        let error = import_wav(&bytes).expect_err("zero sample rate must err");
        assert_eq!(
            error,
            ImportError::InvalidWav("invalid wav sample rate: 0".to_owned())
        );
    }

    #[test]
    fn unsupported_encoding_and_zero_block_align_err() {
        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(6, 1, 22050, 8, None)),
            chunk(*b"data", &data_body(10, 1)),
        ]);
        let error = import_wav(&bytes).expect_err("a-law (6) must err");
        assert!(
            matches!(error, ImportError::InvalidWav(ref detail) if detail.contains("unsupported wav encoding")),
            "unexpected error: {error:?}"
        );

        let bytes = riff(&[
            chunk(*b"fmt ", &fmt_chunk(1, 1, 22050, 16, Some(0))),
            chunk(*b"data", &data_body(10, 2)),
        ]);
        let error = import_wav(&bytes).expect_err("zero block_align must err");
        assert_eq!(
            error,
            ImportError::InvalidWav("invalid wav block_align: 0".to_owned())
        );
    }

    #[test]
    fn short_fmt_chunk_err() {
        let mut short_fmt = fmt_chunk(1, 1, 22050, 16, None);
        short_fmt.truncate(10);
        let bytes = riff(&[
            chunk(*b"fmt ", &short_fmt),
            chunk(*b"data", &data_body(10, 2)),
        ]);
        let error = import_wav(&bytes).expect_err("short fmt must err");
        assert!(
            matches!(error, ImportError::InvalidWav(ref detail) if detail.contains("fmt chunk too small")),
            "unexpected error: {error:?}"
        );
    }
}
