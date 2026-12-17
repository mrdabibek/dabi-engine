//! Dabi Engine audio (Tier 3): PCM decode, offline mixer, RT-safe ring
//! sink. First slice per ADR-0011 — see `PROGRESS.md`.
//!
//! Slice-1 surface:
//! - [`decode`] — symphonia-backed decode to owned interleaved f32
//!   [`PcmData`] (WAV/OGG Vorbis/FLAC/MP3 baseline per the probe feature
//!   set), bounded by [`MAX_PCM_FRAMES`] / [`MAX_CHANNELS`]. No symphonia
//!   type appears in any public signature.
//! - [`mixer`] — deterministic offline pull mixer with append-only
//!   gain buses (bus 0 is always the master bus) and constant-power pan
//!   for mono voices in a stereo mixer (center pan is unity-gain by
//!   convention, so the default path stays bit-identical to plain
//!   summing). Voices whose sample-rate/channels differ from the mixer
//!   are skipped (no resampling; mono→stereo upmix excepted). Per-bus
//!   level metering ([`BusMeter`]) accumulates each bus's own summed
//!   output (peak + RMS of per-frame max-channel magnitude over rendered
//!   frames) during rendering without altering the mix; the master meter
//!   is bus 0 only, not the total mix.
//! - [`dsp`] — in-house deterministic DSP suite (pure standard-library
//!   math, `f32` I/O): [`Biquad`] RBJ-cookbook second-order sections
//!   (`lowpass`, `highpass`, `peaking`; `f64` coefficients/state,
//!   Transposed Direct Form II), [`Reverb`] Freeverb-style 8-comb +
//!   4-allpass stereo reverb with sample-rate-scaled preallocated delay
//!   lines, and [`Compressor`] feed-forward stereo-linked peak
//!   compressor with hard/soft knee, attack/release ballistics, and
//!   latest/peak gain-reduction meters. Also re-exported at the crate
//!   root. The runtime uses [`Biquad`] for occlusion low-pass muffling;
//!   per-bus mixer effects, effect sends, HRTF/binaural, and
//!   convolution remain future work (ADR-0011) — the mixer itself still
//!   has no per-bus effect chain.
//! - [`ring`] — lock-free SPSC f32 ring ([`SampleRing`]) behind the
//!   realtime callback contract: no locks, allocation, or panics in
//!   `push_slice`/`pop_slice`.
//! - [`sink`] — own [`AudioSink`] facade: a silent [`NullSink`] fallback
//!   (default builds / headless) and, behind the opt-in `cpal` feature, a
//!   real [`CpalSink`] (F32 output only) whose callback only pops from the
//!   ring and zero-fills the remainder on underrun.
//!
//! Build requirements (ADR-0011): the `cpal` feature needs ALSA dev files
//! on Linux (`pkg-config alsa`); `cpal-pipewire` additionally needs
//! clang/libclang + libpipewire-0.3 dev files. Default-feature builds
//! need neither. Enabling `cpal` and actually opening a sink starts a
//! real output stream — tests never do this except one `#[ignore]`d
//! manual test that only writes zeros (silence).

#![forbid(unsafe_code)]

pub mod decode;
pub mod dsp;
pub mod mixer;
pub mod ring;
pub mod sink;

pub use decode::{AudioError, MAX_CHANNELS, MAX_PCM_FRAMES, PcmData, decode_audio, decode_wav};
pub use dsp::{Biquad, Coeffs, Compressor, CompressorParams, DspError, Reverb, ReverbParams};
pub use mixer::{BusId, BusMeter, Mixer, Voice, VoiceId};
pub use ring::SampleRing;
pub use sink::{AudioSink, NullSink};
#[cfg(feature = "cpal")]
pub use sink::{CpalSink, clamp_buffer_size, open_default_sink};
