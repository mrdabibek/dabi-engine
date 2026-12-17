//! Second-order IIR filter section following the Robert Bristow-Johnson
//! (RBJ) cookbook formulas.
//!
//! ## Representation
//!
//! Coefficients ([`Coeffs`]) and filter state are both `f64`; audio
//! samples enter and leave as `f32`. Using f64 for the state costs little
//! on desktop/console CPUs and keeps low-frequency, high-Q sections from
//! accumulating f32 round-off (the classic Direct-Form biquad noise
//! problem). The topology is Transposed Direct Form II:
//!
//! ```text
//! y  = b0*x + s1
//! s1 = b1*x - a1*y + s2
//! s2 = b2*x - a2*y
//! ```
//!
//! with normalized `a0 = 1` (`Coeffs` stores `b0, b1, b2, a1, a2`).
//!
//! ## Parameter guards
//!
//! Constructors return [`DspError`] for a zero sample rate, non-finite
//! frequency/Q/gain, or `Q <= 0`. A finite frequency is *clamped* to
//! `[min(10 Hz, 0.49·sr), 0.49·sr]` — stable below Nyquist by design,
//! documented, and deterministic (so callers may pass a nominal cutoff
//! like 20 kHz even for an 8 kHz clip without an error branch). `freq = 0`
//! clamps to the low bound rather than erroring, matching the clamp
//! contract.
//!
//! Every arithmetic step is deterministic IEEE `f64` (`f32` at the I/O
//! boundary); two filters built from the same parameters process the
//! same input to bit-identical output.

use crate::dsp::{DspError, sample_rate_f64};

/// Normalized second-order filter coefficients (`a0 = 1`).
///
/// Public fields let callers snapshot/inspect a section (for example to
/// copy coefficients across per-channel [`Biquad`] states); construct
/// via [`Biquad::lowpass`], [`Biquad::highpass`], or
/// [`Biquad::peaking`] for validated RBJ values. [`Coeffs::IDENTITY`] is
/// the exact unity passthrough `{b0: 1, b1: 0, b2: 0, a1: 0, a2: 0}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coeffs {
    /// Feed-forward coefficient for the current input sample.
    pub b0: f64,
    /// Feed-forward coefficient for the previous input sample.
    pub b1: f64,
    /// Feed-forward coefficient for the input sample two steps back.
    pub b2: f64,
    /// Feedback coefficient for the previous output sample (sign as in
    /// the RBJ denominator `1 + a1·z⁻¹ + a2·z⁻²`, i.e. the recurrence
    /// subtracts `a1·y[n-1]`).
    pub a1: f64,
    /// Feedback coefficient for the output sample two steps back.
    pub a2: f64,
}

impl Coeffs {
    /// Exact unity passthrough coefficients: `H(z) = 1`.
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };
}

/// A single-channel biquad filter section (Transposed Direct Form II,
/// `f64` coefficients and state, `f32` I/O).
#[derive(Clone, Debug, PartialEq)]
pub struct Biquad {
    coeffs: Coeffs,
    s1: f64,
    s2: f64,
}

impl Biquad {
    /// Build a filter directly from caller-supplied coefficients in the
    /// Transposed Direct Form II topology with zeroed state. No
    /// validation is performed here (constructors below validate RBJ
    /// parameters); use [`Coeffs::IDENTITY`] for an exact bypass.
    #[must_use]
    pub const fn from_coeffs(coeffs: Coeffs) -> Self {
        Self {
            coeffs,
            s1: 0.0,
            s2: 0.0,
        }
    }

    /// Exact unity-passthrough filter (identity coefficients, zero
    /// state): every sample comes back bit-identical.
    #[must_use]
    pub const fn identity() -> Self {
        Self::from_coeffs(Coeffs::IDENTITY)
    }

    /// Second-order lowpass (`RBJ lowpass`, 12 dB/oct roll-off):
    /// `H(fc)` has magnitude `Q` linear (`Q = 1/√2` Butterworth gives
    /// `−3.01 dB` at `freq_hz`); passband gain `1.0` (`0 dB`).
    ///
    /// # Errors
    ///
    /// [`DspError::InvalidSampleRate`] when `sample_rate == 0`;
    /// [`DspError::InvalidParameter`] when `freq_hz`/`q` is non-finite
    /// or `q <= 0`. Finite `freq_hz` is clamped to
    /// `[min(10, 0.49·sr), 0.49·sr]` Hz.
    pub fn lowpass(sample_rate: u32, freq_hz: f32, q: f32) -> Result<Self, DspError> {
        let (w0, alpha) = rbj_prewarp(sample_rate, freq_hz, q)?;
        let cos_w0 = w0.cos();
        let half_one_minus_cos = f64::midpoint(1.0, -cos_w0);
        let (b0, b1, b2, a0, a1, a2) = (
            half_one_minus_cos,
            1.0 - cos_w0,
            half_one_minus_cos,
            1.0 + alpha,
            -2.0 * cos_w0,
            1.0 - alpha,
        );
        Ok(Self::from_coeffs(normalize(b0, b1, b2, a0, a1, a2)))
    }

    /// Second-order highpass (`RBJ highpass`, 12 dB/oct, exact zero at
    /// DC): `H(fc)` has magnitude `Q` linear (`Q = 1/√2` Butterworth
    /// gives `−3.01 dB` at `freq_hz`); passband gain `1.0`.
    ///
    /// # Errors
    ///
    /// Same guards as [`Biquad::lowpass`].
    pub fn highpass(sample_rate: u32, freq_hz: f32, q: f32) -> Result<Self, DspError> {
        let (w0, alpha) = rbj_prewarp(sample_rate, freq_hz, q)?;
        let cos_w0 = w0.cos();
        let half_one_plus_cos = f64::midpoint(1.0, cos_w0);
        let (b0, b1, b2, a0, a1, a2) = (
            half_one_plus_cos,
            -(1.0 + cos_w0),
            half_one_plus_cos,
            1.0 + alpha,
            -2.0 * cos_w0,
            1.0 - alpha,
        );
        Ok(Self::from_coeffs(normalize(b0, b1, b2, a0, a1, a2)))
    }

    /// Peaking EQ (`RBJ peakingEQ`): flat outside a bell around
    /// `freq_hz`, exact `gain_db` gain at `freq_hz` (`|H(fc)| = A² = 10^(gain_db/20)`
    /// with `A = 10^(gain_db/40)`); `gain_db == 0.0` produces exact unity
    /// coefficients. `q` controls bandwidth (higher `q` = narrower).
    ///
    /// # Errors
    ///
    /// [`DspError::InvalidSampleRate`] when `sample_rate == 0`;
    /// [`DspError::InvalidParameter`] when `freq_hz`/`q`/`gain_db` is
    /// non-finite or `q <= 0`. Finite `freq_hz` is clamped to
    /// `[min(10, 0.49·sr), 0.49·sr]` Hz.
    pub fn peaking(sample_rate: u32, freq_hz: f32, q: f32, gain_db: f32) -> Result<Self, DspError> {
        if !gain_db.is_finite() {
            return Err(DspError::InvalidParameter("gain_db must be finite"));
        }
        let (w0, alpha) = rbj_prewarp(sample_rate, freq_hz, q)?;
        let cos_w0 = w0.cos();
        let a = 10.0_f64.powf(f64::from(gain_db) / 40.0);
        let (b0, b1, b2, a0, a1, a2) = (
            1.0 + alpha * a,
            -2.0 * cos_w0,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cos_w0,
            1.0 - alpha / a,
        );
        Ok(Self::from_coeffs(normalize(b0, b1, b2, a0, a1, a2)))
    }

    /// Current coefficients (for copying across channels or inspection).
    #[must_use]
    pub const fn coeffs(&self) -> Coeffs {
        self.coeffs
    }

    /// Replace the coefficients while preserving the filter state
    /// (avoids a cold-start click when a cutoff changes between chunks).
    /// Pass [`Coeffs::IDENTITY`] only after [`Biquad::reset`] if exact
    /// passthrough is intended, since stale state still feeds the
    /// recurrence until it decays.
    pub const fn set_coeffs(&mut self, coeffs: Coeffs) {
        self.coeffs = coeffs;
    }

    /// Zero the filter's two state variables.
    pub const fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    /// Process one sample through the section (`f32` I/O, internal `f64`
    /// Transposed Direct Form II arithmetic).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // documented f64 -> f32 output conversion
    pub fn process_sample(&mut self, sample: f32) -> f32 {
        let x = f64::from(sample);
        let y = self.coeffs.b0 * x + self.s1;
        self.s1 = self.coeffs.b1 * x - self.coeffs.a1 * y + self.s2;
        self.s2 = self.coeffs.b2 * x - self.coeffs.a2 * y;
        y as f32
    }

    /// Process a buffer in place, sample by sample, preserving state
    /// across the whole slice (and across calls).
    pub fn process_buffer(&mut self, buffer: &mut [f32]) {
        for sample in buffer {
            *sample = self.process_sample(*sample);
        }
    }
}

/// Shared RBJ pre-warp + guard step: validates sample rate and Q,
/// rejects non-finite frequency, clamps finite frequency to the
/// documented `[min(10, 0.49·sr), 0.49·sr]` range, and returns
/// `(w0 = 2π·f/sr, alpha = sin(w0)/(2Q))` in `f64`.
fn rbj_prewarp(sample_rate: u32, freq_hz: f32, q: f32) -> Result<(f64, f64), DspError> {
    let sr = sample_rate_f64(sample_rate)?;
    if !freq_hz.is_finite() {
        return Err(DspError::InvalidParameter("frequency must be finite"));
    }
    if !q.is_finite() || q <= 0.0 {
        return Err(DspError::InvalidParameter("Q must be finite and > 0"));
    }
    let nyquist_bound = 0.49 * sr;
    let low_bound = 10.0_f64.min(nyquist_bound);
    let freq = f64::from(freq_hz).clamp(low_bound, nyquist_bound);
    let w0 = 2.0 * std::f64::consts::PI * freq / sr;
    let alpha = w0.sin() / (2.0 * f64::from(q));
    Ok((w0, alpha))
}

/// Divide every coefficient by `a0` and pack into [`Coeffs`].
fn normalize(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Coeffs {
    Coeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}
