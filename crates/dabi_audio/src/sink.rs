//! Output sink facade (ADR-0011 Decisions 2 and 4): no cpal type
//! appears in any public signature.
//!
//! - [`NullSink`] — the safe silent fallback (default builds, headless
//!   hosts, or when no device is usable). [`AudioSink::write`] discards
//!   samples and only counts them; it never panics or blocks.
//! - `CpalSink` (feature `cpal` only) — a real F32 output stream opened
//!   by [`open_default_sink`], which *starts* the stream (`play()`).
//!   The callback only pops pre-pushed interleaved f32 from its
//!   [`crate::SampleRing`] and zero-fills the remainder — no locks, no
//!   allocation, no panics in the callback. Stream errors only set an
//!   atomic flag; rebuilding (opening a fresh sink) is the caller's
//!   explicit act.

/// A non-blocking interleaved-f32 output sink.
pub trait AudioSink {
    /// Sample rate (Hz) this sink was opened at.
    fn sample_rate(&self) -> u32;
    /// Channel count this sink was opened at.
    fn channels(&self) -> u16;
    /// Accept interleaved samples for playback. Implementations must
    /// not block; excess samples beyond internal capacity are dropped
    /// (counted where the implementation exposes counters), never
    /// queued unboundedly.
    fn write(&mut self, samples: &[f32]);
}

/// Silent fallback sink: discards everything written, counting samples
/// so callers/tests can observe throughput. Always safe to construct —
/// no device, no threads, no allocation beyond the struct itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NullSink {
    sample_rate: u32,
    channels: u16,
    discarded_samples: usize,
}

impl NullSink {
    /// Create a discarding sink nominally running at `sample_rate` Hz /
    /// `channels` channels (the values the mixer is being rendered for).
    #[must_use]
    pub const fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            discarded_samples: 0,
        }
    }

    /// Total interleaved samples discarded by [`AudioSink::write`].
    #[must_use]
    pub const fn discarded_samples(&self) -> usize {
        self.discarded_samples
    }

    /// Total whole frames discarded (0 when `channels == 0`).
    #[must_use]
    pub const fn discarded_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.discarded_samples / self.channels as usize
        }
    }
}

impl AudioSink for NullSink {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn write(&mut self, samples: &[f32]) {
        self.discarded_samples = self.discarded_samples.saturating_add(samples.len());
    }
}

#[cfg(feature = "cpal")]
mod cpal_impl {
    use super::AudioSink;
    use crate::decode::AudioError;
    use crate::ring::SampleRing;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    /// Default buffer-size request (frames) for [`open_default_sink`],
    /// clamped into the device's supported range by
    /// [`clamp_buffer_size`].
    pub const DEFAULT_BUFFER_FRAMES: u16 = 512;

    /// Internal ring capacity in interleaved samples (~0.7 s at
    /// 48 kHz mono; latency is host-variable and unmeasured — see
    /// ADR-0011 Decision 4).
    const RING_CAPACITY_SAMPLES: usize = 1 << 15;

    /// Clamp a buffer-size request into what the device supports.
    ///
    /// cpal splits this across two types: [`cpal::SupportedBufferSize`]
    /// reports the device range (`Range{min, max}` or `Unknown`), and
    /// [`cpal::BufferSize`] is the request handed to the stream config
    /// (`Default` or `Fixed(n)`). This pure function maps:
    /// - `Range{min, max}` → `Fixed(request clamped to min..=max)`
    ///   (a malformed `max < min` range yields `Fixed(min)`),
    /// - `Unknown` → `Fixed(request)` (no range information; the host
    ///   still rounds/variates actual callback sizes — advisory only).
    #[must_use]
    pub fn clamp_buffer_size(
        supported: cpal::SupportedBufferSize,
        requested: u16,
    ) -> cpal::BufferSize {
        match supported {
            cpal::SupportedBufferSize::Range { min, max } => {
                let requested = u32::from(requested);
                let clamped = if max < min {
                    min
                } else {
                    requested.clamp(min, max)
                };
                cpal::BufferSize::Fixed(clamped)
            }
            cpal::SupportedBufferSize::Unknown => cpal::BufferSize::Fixed(u32::from(requested)),
        }
    }

    /// Real cpal output sink. Opening it (via [`open_default_sink`])
    /// starts playback immediately; dropping it stops and destroys the
    /// stream.
    pub struct CpalSink {
        // Kept alive for the sink's lifetime: dropping it stops and
        // destroys the stream. Never read directly.
        #[allow(dead_code)]
        stream: cpal::Stream,
        ring: Arc<SampleRing>,
        sample_rate: u32,
        channels: u16,
        stream_error: Arc<AtomicBool>,
    }

    impl CpalSink {
        /// Whether the cpal error callback has fired (device lost /
        /// stream invalidated). Slice 1 does not auto-rebuild: drop this
        /// sink and call [`open_default_sink`] again.
        #[must_use]
        pub fn had_stream_error(&self) -> bool {
            self.stream_error.load(Ordering::Acquire)
        }

        /// Samples currently buffered in the ring (approximate under
        /// concurrency).
        #[must_use]
        pub fn buffered_samples(&self) -> usize {
            self.ring.len()
        }
    }

    impl AudioSink for CpalSink {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn channels(&self) -> u16 {
            self.channels
        }

        fn write(&mut self, samples: &[f32]) {
            // Non-blocking: whatever does not fit is dropped silently
            // (ring contract). The callback zero-fills underruns.
            let _ = self.ring.push_slice(samples);
        }
    }

    /// Open the default output device as an F32 sink and start it.
    ///
    /// Uses cpal's default host/device and its default output config.
    /// The stream starts playing immediately (`StreamTrait::play()`):
    /// real application/manual paths only — default tests must never
    /// call this (the one `#[ignore]`d manual test writes zeros, i.e.
    /// silence, by construction).
    ///
    /// # Errors
    ///
    /// - [`AudioError::UnsupportedFormat`] — the default device offers
    ///   no F32 output format (slice 1 is F32-only).
    /// - [`AudioError::Backend`] — no default device, config lookup, or
    ///   stream build/play failure. Recoverable via [`super::NullSink`].
    pub fn open_default_sink() -> Result<CpalSink, AudioError> {
        let host = cpal::default_host();
        let device = host.default_output_device().ok_or_else(|| {
            AudioError::Backend("no default output device on default host".to_string())
        })?;
        let supported = device
            .default_output_config()
            .map_err(|e| AudioError::Backend(format!("default_output_config failed: {e}")))?;
        if supported.sample_format() != cpal::SampleFormat::F32 {
            return Err(AudioError::UnsupportedFormat(format!(
                "default output format {:?} is not F32 (slice 1 is F32-only)",
                supported.sample_format()
            )));
        }
        let sample_rate = supported.sample_rate();
        let channels = supported.channels();
        let mut config = supported.config();
        config.buffer_size = clamp_buffer_size(*supported.buffer_size(), DEFAULT_BUFFER_FRAMES);

        let ring = Arc::new(SampleRing::new(RING_CAPACITY_SAMPLES));
        let stream_error = Arc::new(AtomicBool::new(false));
        let callback_ring = Arc::clone(&ring);
        let callback_error = Arc::clone(&stream_error);
        let stream = device
            .build_output_stream::<f32, _, _>(
                config,
                move |data: &mut [f32], _info: &cpal::OutputCallbackInfo| {
                    // RT contract: ring pop only, zero-fill the tail.
                    // No locks, allocation, or panics on this path.
                    let n = callback_ring.pop_slice(data);
                    for sample in &mut data[n..] {
                        *sample = 0.0;
                    }
                },
                move |_err| {
                    callback_error.store(true, Ordering::Release);
                },
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| AudioError::Backend(format!("build_output_stream failed: {e}")))?;
        stream
            .play()
            .map_err(|e| AudioError::Backend(format!("stream play failed: {e}")))?;

        Ok(CpalSink {
            stream,
            ring,
            sample_rate,
            channels,
            stream_error,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn clamp_range_keeps_request_inside() {
            assert_eq!(
                clamp_buffer_size(
                    cpal::SupportedBufferSize::Range {
                        min: 16,
                        max: 262_144
                    },
                    512
                ),
                cpal::BufferSize::Fixed(512)
            );
        }

        #[test]
        fn clamp_range_caps_at_max() {
            assert_eq!(
                clamp_buffer_size(cpal::SupportedBufferSize::Range { min: 16, max: 256 }, 512),
                cpal::BufferSize::Fixed(256)
            );
        }

        #[test]
        fn clamp_range_raises_to_min() {
            assert_eq!(
                clamp_buffer_size(
                    cpal::SupportedBufferSize::Range {
                        min: 1024,
                        max: 2048
                    },
                    512
                ),
                cpal::BufferSize::Fixed(1024)
            );
        }

        #[test]
        fn clamp_unknown_requests_verbatim() {
            assert_eq!(
                clamp_buffer_size(cpal::SupportedBufferSize::Unknown, 512),
                cpal::BufferSize::Fixed(512)
            );
        }

        #[test]
        fn clamp_malformed_range_falls_back_to_min() {
            assert_eq!(
                clamp_buffer_size(cpal::SupportedBufferSize::Range { min: 512, max: 128 }, 512),
                cpal::BufferSize::Fixed(512)
            );
        }
    }
}

#[cfg(feature = "cpal")]
pub use cpal_impl::{CpalSink, clamp_buffer_size, open_default_sink};
