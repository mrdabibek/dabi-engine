//! Freeverb/Schroeder-Moorer style stereo reverb.
//!
//! Architecture (classic Freeverb topology): each channel runs 8 parallel
//! lowpass-damped comb filters summed into 4 series allpass diffusers;
//! the right channel's delay lengths are offset by the Freeverb stereo
//! spread so the two tails decorrelate. Delay lengths are scaled from the
//! 44.1 kHz Freeverb tunings by `sample_rate / 44_100` (rounded, minimum
//! `1` sample) and allocated once in [`Reverb::new`]. Steady-state
//! processing (`process_stereo` / `process_interleaved`) performs zero
//! allocation.
//!
//! ## Parameter guards
//!
//! [`Reverb::new`] returns [`DspError`] for `sample_rate == 0` or any
//! non-finite parameter. `room_size`, `damping`, and `width` are clamped
//! to `[0.0, 1.0]`. `wet` and `dry` are linear output gains, finite;
//! negative values are accepted (phase inversion) though normal use is
//! non-negative. `room_size` maps to comb feedback
//! `0.7 + 0.28·room_size` (0.7..0.98 — always stable, larger room =
//! longer decay); `damping` mixes into each comb's one-pole lowpass
//! (0 = bright tail, 1 = dark tail). `width = 0` collapses the wet output
//! to identical L/R; `width = 1` keeps the full stereo spread.
//!
//! ## Mix / bypass
//!
//! When `wet == 0.0` the reverb network is bypassed and the call returns
//! dry-scaled input directly; with `dry == 1.0` that is the input
//! bit-for-bit (`wet = 0.0, dry = 1.0` is the documented dry-passthrough
//! mode). Otherwise `out = dry·in + wet·reverb`. With `dry = 0.0,
//! wet = 1.0` the output is wet-only (an impulse leaves a decaying
//! stereo tail).
//!
//! ## Denormal guard
//!
//! Internal comb/allpass state and outputs are flushed to `0.0` when
//! their magnitude drops below `1e-20`, which is
//! far below audible levels yet keeps long silent tails out of slow
//! subnormal arithmetic and reaches exact zero after an impulse.

use crate::dsp::{DspError, sample_rate_f64};

/// Freeverb comb delay tunings at 44.1 kHz (samples).
const COMB_TUNING: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];

/// Freeverb allpass delay tunings at 44.1 kHz (samples).
const ALLPASS_TUNING: [usize; 4] = [556, 441, 341, 225];

/// Right-channel delay offset at 44.1 kHz (Freeverb stereo spread).
const STEREO_SPREAD: usize = 23;

/// Freeverb input gain applied to the mono-summed feed into the comb banks.
const FIXED_GAIN: f32 = 0.015;

/// Magnitude below which internal state/outputs are flushed to zero to
/// avoid denormal arithmetic on long silent tails.
const DENORMAL_EPSILON: f32 = 1e-20;

/// Parameters for [`Reverb`]. See the module docs for the exact mapping
/// and guard/clamp rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReverbParams {
    /// Room size `0.0..=1.0` (clamped): comb feedback is
    /// `0.7 + 0.28·room_size`; larger rooms decay longer.
    pub room_size: f32,
    /// High-frequency damping `0.0..=1.0` (clamped): `0` = bright tail,
    /// `1` = dark tail.
    pub damping: f32,
    /// Stereo width `0.0..=1.0` (clamped): `0` = identical wet L/R,
    /// `1` = full Freeverb stereo spread.
    pub width: f32,
    /// Linear wet output gain.
    pub wet: f32,
    /// Linear dry (direct) output gain.
    pub dry: f32,
}

impl Default for ReverbParams {
    fn default() -> Self {
        Self {
            room_size: 0.5,
            damping: 0.5,
            width: 1.0,
            wet: 0.33,
            dry: 0.67,
        }
    }
}

/// One lowpass-damped comb delay line.
#[derive(Clone, Debug)]
struct Comb {
    buffer: Vec<f32>,
    index: usize,
    filter_store: f32,
}

impl Comb {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0; len.max(1)],
            index: 0,
            filter_store: 0.0,
        }
    }

    fn process(&mut self, input: f32, feedback: f32, damp: f32, damp_inv: f32) -> f32 {
        let output = self.buffer[self.index];
        let filtered = flush(output * damp_inv + self.filter_store * damp);
        self.filter_store = filtered;
        self.buffer[self.index] = flush(input + filtered * feedback);
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        flush(output)
    }
}

/// One Schroeder allpass diffuser (fixed `g = 0.5`, Freeverb style).
#[derive(Clone, Debug)]
struct Allpass {
    buffer: Vec<f32>,
    index: usize,
}

impl Allpass {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0; len.max(1)],
            index: 0,
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        let buffered = self.buffer[self.index];
        let output = -input + buffered;
        self.buffer[self.index] = flush(input + buffered * 0.5);
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        flush(output)
    }
}

/// Flush tiny finite values to zero (denormal guard; see module docs).
fn flush(value: f32) -> f32 {
    if value.is_finite() && value.abs() < DENORMAL_EPSILON {
        0.0
    } else {
        value
    }
}

/// Stereo Freeverb-style reverb: 8 damped combs + 4 allpass diffusers per
/// channel with preallocated delay lines and zero-alloc steady-state
/// processing.
#[derive(Clone, Debug)]
pub struct Reverb {
    params: ReverbParams,
    combs_l: Vec<Comb>,
    combs_r: Vec<Comb>,
    allpass_l: Vec<Allpass>,
    allpass_r: Vec<Allpass>,
}

impl Reverb {
    /// Construct a stereo reverb for `sample_rate` Hz with `params`.
    ///
    /// `sample_rate == 0` or any non-finite parameter returns
    /// [`DspError`]; `room_size`/`damping`/`width` are clamped to
    /// `[0, 1]` (see module docs). All delay buffers are allocated here,
    /// once.
    ///
    /// # Errors
    ///
    /// [`DspError::InvalidSampleRate`] for `0` Hz;
    /// [`DspError::InvalidParameter`] for a non-finite parameter.
    pub fn new(sample_rate: u32, params: ReverbParams) -> Result<Self, DspError> {
        let sr = sample_rate_f64(sample_rate)?;
        validate_finite(params)?;
        let params = ReverbParams {
            room_size: params.room_size.clamp(0.0, 1.0),
            damping: params.damping.clamp(0.0, 1.0),
            width: params.width.clamp(0.0, 1.0),
            wet: params.wet,
            dry: params.dry,
        };
        let scale = sr / 44_100.0;
        let scaled = |base: usize| -> usize {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            // Delay tunings are small positive integers; rounding stays
            // well inside usize for any u32 sample rate.
            {
                let len = (base as f64 * scale).round();
                if len < 1.0 { 1 } else { len as usize }
            }
        };
        let combs_l = COMB_TUNING
            .iter()
            .map(|&base| Comb::new(scaled(base)))
            .collect();
        let combs_r = COMB_TUNING
            .iter()
            .map(|&base| Comb::new(scaled(base + STEREO_SPREAD)))
            .collect();
        let allpass_l = ALLPASS_TUNING
            .iter()
            .map(|&base| Allpass::new(scaled(base)))
            .collect();
        let allpass_r = ALLPASS_TUNING
            .iter()
            .map(|&base| Allpass::new(scaled(base + STEREO_SPREAD)))
            .collect();
        Ok(Self {
            params,
            combs_l,
            combs_r,
            allpass_l,
            allpass_r,
        })
    }

    /// Sanitized parameters in effect (post-clamp).
    #[must_use]
    pub const fn params(&self) -> ReverbParams {
        self.params
    }

    /// Process one stereo frame (input pair in, wet+dry output pair).
    /// When `wet == 0.0` the reverb network is bypassed and dry-scaled
    /// input is returned directly (`dry == 1.0` is bit-exact passthrough);
    /// otherwise the comb/allpass networks update and mix
    /// `dry·in + wet·wet_signal`.
    ///
    /// Left/right wet channels are mixed with Freeverb's width law; at
    /// `width == 0.0` both wet outputs are computed as the identical
    /// `(raw_l + raw_r)·0.5·wet` value (same bits) so wet-only output is
    /// bit-identical across channels.
    #[must_use]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        if self.params.wet == 0.0 {
            if self.params.dry.to_bits() == 1.0_f32.to_bits() {
                return (in_l, in_r);
            }
            return (in_l * self.params.dry, in_r * self.params.dry);
        }
        let feedback = 0.7 + 0.28 * self.params.room_size;
        let damp = self.params.damping;
        let damp_inv = 1.0 - damp;
        let input = flush(f32::midpoint(in_l, in_r) * FIXED_GAIN);

        let mut raw_l = 0.0_f32;
        for comb in &mut self.combs_l {
            raw_l += comb.process(input, feedback, damp, damp_inv);
        }
        for allpass in &mut self.allpass_l {
            raw_l = allpass.process(raw_l);
        }
        let mut raw_r = 0.0_f32;
        for comb in &mut self.combs_r {
            raw_r += comb.process(input, feedback, damp, damp_inv);
        }
        for allpass in &mut self.allpass_r {
            raw_r = allpass.process(raw_r);
        }

        let wet = self.params.wet;
        let (wet_l, wet_r) = if self.params.width == 0.0 {
            let mono = flush((raw_l + raw_r) * (0.5 * wet));
            (mono, mono)
        } else {
            let wet1 = wet * (self.params.width * 0.5 + 0.5);
            let wet2 = wet * ((1.0 - self.params.width) * 0.5);
            (
                flush(raw_l * wet1 + raw_r * wet2),
                flush(raw_r * wet1 + raw_l * wet2),
            )
        };
        let dry = self.params.dry;
        let out_l = if dry == 0.0 {
            wet_l
        } else {
            flush(in_l * dry + wet_l)
        };
        let out_r = if dry == 0.0 {
            wet_r
        } else {
            flush(in_r * dry + wet_r)
        };
        (out_l, out_r)
    }

    /// Process an interleaved stereo buffer in place (`[L, R, L, R, …]`)
    /// via [`Reverb::process_stereo`]. A trailing odd sample (a partial
    /// stereo frame) is left untouched, matching the mixer's floor-frame
    /// convention. Zero allocation.
    pub fn process_interleaved(&mut self, buffer: &mut [f32]) {
        let (frames, _remainder) = buffer.as_chunks_mut::<2>();
        for frame in frames {
            let (l, r) = self.process_stereo(frame[0], frame[1]);
            frame[0] = l;
            frame[1] = r;
        }
    }

    /// Clear every delay line and filter store (silence the tail).
    pub fn reset(&mut self) {
        for comb in &mut self.combs_l {
            comb.buffer.fill(0.0);
            comb.index = 0;
            comb.filter_store = 0.0;
        }
        for comb in &mut self.combs_r {
            comb.buffer.fill(0.0);
            comb.index = 0;
            comb.filter_store = 0.0;
        }
        for allpass in &mut self.allpass_l {
            allpass.buffer.fill(0.0);
            allpass.index = 0;
        }
        for allpass in &mut self.allpass_r {
            allpass.buffer.fill(0.0);
            allpass.index = 0;
        }
    }
}

fn validate_finite(params: ReverbParams) -> Result<(), DspError> {
    let all_finite = params.room_size.is_finite()
        && params.damping.is_finite()
        && params.width.is_finite()
        && params.wet.is_finite()
        && params.dry.is_finite();
    if all_finite {
        Ok(())
    } else {
        Err(DspError::InvalidParameter(
            "reverb parameters must be finite",
        ))
    }
}
