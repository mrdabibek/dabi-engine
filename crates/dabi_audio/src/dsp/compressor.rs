//! Feed-forward stereo-linked peak compressor with hard or soft knee.
//!
//! ## Algorithm
//!
//! 1. **Detector**: `peak = max(|L|, |R|)` per frame (stereo-linked peak,
//!    not RMS). Both channels therefore always receive the same gain.
//! 2. **Static curve** (dB domain, with `over = 20·log10(peak) −
//!    threshold_db`): a hard knee (`knee_db <= 0`) gives gain reduction
//!    `GR = max(0, over) · (1 − 1/ratio)` dB; a soft knee (`knee_db > 0`,
//!    width `W = knee_db`) gives `GR = 0` for `over < −W/2`,
//!    `GR = (1 − 1/ratio)·(over + W/2)² / (2W)` for
//!    `−W/2 <= over <= W/2`, and `GR = (1 − 1/ratio)·over` for
//!    `over > W/2`. `GR` is non-negative dB of attenuation (`0` = no
//!    reduction).
//! 3. **Ballistics**: the current gain `g` (dB, `<= 0`) is smoothed
//!    one-pole toward `−GR` with per-sample coefficient
//!    `c = exp(−1 / (time_ms · 0.001 · sample_rate))` in the *dB gain*
//!    domain: attack coefficient while the target gain is lower (more
//!    reduction), release coefficient while it is higher. `attack_ms ==
//!    0` or `release_ms == 0` gives `c = 0`, i.e. instant tracking on
//!    that transition.
//! 4. **Apply**: both channels are multiplied by `10^(g/20)`. When `g ==
//!    0.0` exactly (no reduction, including a fresh/reset compressor
//!    below threshold) the multiply is skipped so the output is the input
//!    bit-for-bit.
//!
//! ## Controls / guards
//!
//! [`Compressor::new`] returns [`DspError`] for `sample_rate == 0`,
//! non-finite parameters, `ratio < 1.0`, negative `attack_ms`/
//! `release_ms`, or negative `knee_db`. `ratio == 1.0` is valid (static
//! curve produces zero reduction). `threshold_db` is any finite value.
//!
//! ## Metering
//!
//! Mirrors the [`crate::BusMeter`] style with an explicitly separated
//! meter state:
//! - [`Compressor::gain_reduction_db`] — latest frame's gain reduction in
//!   dB (`>= 0`; `0` at unity);
//! - [`Compressor::peak_gain_reduction_db`] — maximum gain reduction
//!   since construction or [`Compressor::reset_meter`] (no decay, like
//!   `BusMeter::peak`);
//! - [`Compressor::reset_meter`] zeroes both meter readings without
//!   touching audio state; [`Compressor::reset`] clears audio state
//!   (gain back to `0 dB`, meter included) for a fresh stream.
//!
//! Non-finite input samples: the detector treats a non-finite peak as
//! silence for that frame (no NaN poisoning of the gain state); the
//! non-finite sample itself still passes through the normal multiply.

use crate::dsp::{DspError, sample_rate_f64};

/// Parameters for [`Compressor`]; see the module docs for formulas and
/// guard rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorParams {
    /// Level threshold in dBFS (any finite value; e.g. `-18.0`).
    pub threshold_db: f32,
    /// Compression ratio `>= 1.0` (`4.0` = 4:1).
    pub ratio: f32,
    /// Attack time in milliseconds (`>= 0.0`; `0.0` = instant).
    pub attack_ms: f32,
    /// Release time in milliseconds (`>= 0.0`; `0.0` = instant).
    pub release_ms: f32,
    /// Soft-knee width in dB (`0.0` = hard knee; `> 0.0` = quadratic
    /// soft knee of that full width centered on the threshold).
    pub knee_db: f32,
}

impl Default for CompressorParams {
    fn default() -> Self {
        Self {
            threshold_db: -18.0,
            ratio: 4.0,
            attack_ms: 5.0,
            release_ms: 80.0,
            knee_db: 6.0,
        }
    }
}

/// Feed-forward stereo-linked peak compressor (see module docs).
#[derive(Clone, Debug)]
pub struct Compressor {
    params: CompressorParams,
    sample_rate: u32,
    attack_coeff: f32,
    release_coeff: f32,
    /// Current smoothed linear-domain gain in dB (`<= 0`; `0` = unity).
    gain_db: f32,
    /// Latest applied gain reduction in dB (`>= 0`).
    latest_gain_reduction_db: f32,
    /// Maximum applied gain reduction in dB since construction/reset.
    peak_gain_reduction_db: f32,
}

impl Compressor {
    /// Construct a compressor for `sample_rate` Hz.
    ///
    /// # Errors
    ///
    /// [`DspError::InvalidSampleRate`] for `0` Hz;
    /// [`DspError::InvalidParameter`] for non-finite parameters,
    /// `ratio < 1.0`, negative attack/release times, or negative knee.
    pub fn new(sample_rate: u32, params: CompressorParams) -> Result<Self, DspError> {
        let sr = sample_rate_f64(sample_rate)?;
        if !params.threshold_db.is_finite()
            || !params.ratio.is_finite()
            || !params.attack_ms.is_finite()
            || !params.release_ms.is_finite()
            || !params.knee_db.is_finite()
        {
            return Err(DspError::InvalidParameter(
                "compressor parameters must be finite",
            ));
        }
        if params.ratio < 1.0 {
            return Err(DspError::InvalidParameter("ratio must be >= 1.0"));
        }
        if params.attack_ms < 0.0 {
            return Err(DspError::InvalidParameter("attack_ms must be >= 0.0"));
        }
        if params.release_ms < 0.0 {
            return Err(DspError::InvalidParameter("release_ms must be >= 0.0"));
        }
        if params.knee_db < 0.0 {
            return Err(DspError::InvalidParameter("knee_db must be >= 0.0"));
        }
        let attack_coeff = smoothing_coeff(sr, params.attack_ms);
        let release_coeff = smoothing_coeff(sr, params.release_ms);
        Ok(Self {
            params,
            sample_rate,
            attack_coeff,
            release_coeff,
            gain_db: 0.0,
            latest_gain_reduction_db: 0.0,
            peak_gain_reduction_db: 0.0,
        })
    }

    /// Parameters in effect.
    #[must_use]
    pub const fn params(&self) -> CompressorParams {
        self.params
    }

    /// Sample rate this compressor was constructed for (Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Latest frame's gain reduction in dB (`>= 0`; `0` = unity gain).
    #[must_use]
    pub const fn gain_reduction_db(&self) -> f32 {
        self.latest_gain_reduction_db
    }

    /// Maximum gain reduction in dB since construction or the last
    /// [`Compressor::reset_meter`] (no decay; mirrors the `BusMeter`
    /// peak convention).
    #[must_use]
    pub const fn peak_gain_reduction_db(&self) -> f32 {
        self.peak_gain_reduction_db
    }

    /// Process one stereo frame with the stereo-linked peak detector
    /// (`max(|L|, |R|)`) and return the compressed pair. A frame whose
    /// smoothed gain is exactly `0 dB` is returned bit-identically (the
    /// unity multiply is skipped).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // documented f32 dB gain math
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let peak = in_l.abs().max(in_r.abs());
        let peak = if peak.is_finite() { peak } else { 0.0 };
        let target_gain_db = -self.static_gain_reduction_db(peak);
        if target_gain_db < self.gain_db {
            self.gain_db = target_gain_db + (self.gain_db - target_gain_db) * self.attack_coeff;
        } else {
            self.gain_db = target_gain_db + (self.gain_db - target_gain_db) * self.release_coeff;
        }
        // Clamp tiny round-off so the released state reaches exact unity
        // and the meter reports exact zero (and negative zero is not
        // reported as a gain reduction).
        if self.gain_db > 0.0 {
            self.gain_db = 0.0;
        }
        let reduction_db = if self.gain_db == 0.0 {
            0.0
        } else {
            -self.gain_db
        };
        self.latest_gain_reduction_db = reduction_db;
        if reduction_db > self.peak_gain_reduction_db {
            self.peak_gain_reduction_db = reduction_db;
        }
        if self.gain_db.to_bits() == 0.0_f32.to_bits() {
            return (in_l, in_r);
        }
        let linear_gain = 10.0_f32.powf(self.gain_db / 20.0);
        (in_l * linear_gain, in_r * linear_gain)
    }

    /// Process an interleaved stereo buffer in place (`[L, R, L, R, …]`)
    /// via [`Compressor::process_stereo`]. A trailing odd sample is left
    /// untouched (floor-frame convention). Zero allocation.
    pub fn process_interleaved(&mut self, buffer: &mut [f32]) {
        let (frames, _remainder) = buffer.as_chunks_mut::<2>();
        for frame in frames {
            let (l, r) = self.process_stereo(frame[0], frame[1]);
            frame[0] = l;
            frame[1] = r;
        }
    }

    /// Reset audio state to a fresh compressor (`gain_db = 0`, unity) and
    /// zero both meter readings.
    pub fn reset(&mut self) {
        self.gain_db = 0.0;
        self.latest_gain_reduction_db = 0.0;
        self.peak_gain_reduction_db = 0.0;
    }

    /// Zero the latest and peak gain-reduction meters without touching
    /// the current gain/ballistics state (mirrors `BusMeter::reset`
    /// clearing a meter while audio keeps flowing).
    pub fn reset_meter(&mut self) {
        self.latest_gain_reduction_db = 0.0;
        self.peak_gain_reduction_db = 0.0;
    }

    /// Static-curve gain reduction in dB (`>= 0`) for detector peak
    /// `peak`, hard or quadratic soft knee (see module docs).
    fn static_gain_reduction_db(&self, peak: f32) -> f32 {
        if peak <= 0.0 {
            return 0.0;
        }
        let slope = 1.0 - 1.0 / self.params.ratio;
        let peak_db = 20.0 * peak.log10();
        let over = peak_db - self.params.threshold_db;
        let knee = self.params.knee_db;
        if knee <= 0.0 {
            (over * slope).max(0.0)
        } else {
            let half = knee * 0.5;
            if over < -half {
                0.0
            } else if over <= half {
                let shifted = over + half;
                slope * (shifted * shifted) / (2.0 * knee)
            } else {
                slope * over
            }
        }
    }
}

/// One-pole smoothing coefficient `exp(-1 / (time_ms * 0.001 * sr))` in
/// `f32`; `time_ms <= 0` returns `0.0` (instant tracking). Realized via
/// `f64` exponential for accuracy at long release times.
#[allow(clippy::cast_possible_truncation)] // coefficient is a time constant factor, f32 storage
fn smoothing_coeff(sample_rate: f64, time_ms: f32) -> f32 {
    if time_ms <= 0.0 {
        0.0
    } else {
        (-1.0 / (f64::from(time_ms) * 0.001 * sample_rate)).exp() as f32
    }
}
