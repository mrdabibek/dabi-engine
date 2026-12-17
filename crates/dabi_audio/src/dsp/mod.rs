//! In-house deterministic DSP primitives (pure `std` math, `f32` audio
//! I/O, no external dependencies, no allocation in steady-state
//! processing unless noted):
//!
//! - [`Biquad`] — RBJ-cookbook second-order filter sections (`lowpass`,
//!   `highpass`, `peaking`), Transposed Direct Form II with `f64`
//!   coefficients *and* state for numerical stability; `f32` in/out.
//! - [`Reverb`] — Freeverb/Schroeder-Moorer stereo reverb: 8 parallel
//!   damped combs + 4 series allpasses per channel with the classic
//!   stereo-spread delay offsets, delay lengths scaled from the 44.1 kHz
//!   Freeverb constants to the construction sample rate and preallocated
//!   at construction (zero-alloc steady-state processing).
//! - [`Compressor`] — feed-forward stereo-linked peak compressor with
//!   hard or soft knee, attack/release ballistics, and a latest/peak
//!   gain-reduction meter.
//!
//! Limits (documented, not stubbed): no HRTF/binaural, no convolution
//! reverb, no multi-band or look-ahead limiter; the mixer itself has no
//! per-bus effect chain yet (these primitives are library-level and the
//! runtime uses [`Biquad`] for occlusion muffling).

pub mod biquad;
pub mod compressor;
pub mod reverb;

pub use biquad::{Biquad, Coeffs};
pub use compressor::{Compressor, CompressorParams};
pub use reverb::{Reverb, ReverbParams};

/// Errors returned by DSP constructors and parameter setters.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DspError {
    /// The construction sample rate was `0` Hz.
    #[error("invalid sample rate: {0} Hz (must be > 0)")]
    InvalidSampleRate(u32),
    /// A parameter was non-finite or outside its documented domain.
    #[error("invalid DSP parameter: {0}")]
    InvalidParameter(&'static str),
}

/// Validate a construction sample rate, returning it as `f64`.
pub(crate) fn sample_rate_f64(sample_rate: u32) -> Result<f64, DspError> {
    if sample_rate == 0 {
        Err(DspError::InvalidSampleRate(0))
    } else {
        Ok(f64::from(sample_rate))
    }
}
