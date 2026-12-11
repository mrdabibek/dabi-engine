//! Deterministic offline pull mixer (ADR-0011 Decision 3, slice-1 scope;
//! buses + pan added by the AU2 slice — EQ/reverb/spatial remain deferred).
//!
//! Semantics (exact and testable with no audio device):
//! - Voices sum in registration order at their gain into an output buffer
//!   that [`Mixer::render_into`] overwrites (zero-filled first, so sums
//!   never leak the caller's previous contents).
//! - No clamping or limiting: sums may exceed `1.0` (or `-1.0`). A caller
//!   that needs safety soft-limits downstream; tests assert exact sums.
//! - No resampling and no sample-rate conversion: a voice whose rate
//!   differs from the mixer is *skipped* — it does not advance, does not
//!   finish, and contributes silence (documented slice-1 behaviour,
//!   pinned by tests). The same skip rule applies to channel counts
//!   other than an exact match — with one defined exception: a mono
//!   voice in a stereo mixer is *upmixed* (duplicated through the pan
//!   law below) instead of skipped. Stereo-in-mono, 3-channel-in-stereo
//!   and every other non-exact pairing are still skipped.
//! - Non-looping voices (the only kind in the mixer) end silently at
//!   their last frame and are removed at the end of the render that
//!   finishes them. [`VoiceId`]s are plain indices into the live voices
//!   vector and are therefore *unstable across removals* (removal shifts
//!   later voices down) — documented limitation.
//!
//! ## Buses
//!
//! A mixer always starts with bus 0, `"master"` at gain `1.0`
//! ([`Mixer::MASTER_BUS`]); [`Mixer::add_voice`] routes to it, so the
//! default path is exactly the slice-1 plain sum. Further buses are
//! append-only ([`Mixer::add_bus`]; there is no removal in this slice,
//! so [`BusId`]s are stable indices). Duplicate bus names are allowed —
//! ids, not names, identify buses. A voice's contribution is
//! `sample * voice_gain * bus_gain` where the bus gain already includes
//! the master gain for bus-0 voices (master is bus 0; there is no second
//! master multiply). Bus gains are sanitized on the way in: `NaN` becomes
//! `0.0` in [`Mixer::add_bus`] (silence rather than a poisoned mix) and
//! `±∞` clamps to `±f32::MAX`; [`Mixer::set_bus_gain`] instead rejects
//! non-finite gains outright (`false`, gain unchanged). There is no
//! per-bus metering in this slice.
//!
//! ## Pan (mono → stereo only)
//!
//! Pan applies only to mono voices rendered into a stereo (2-channel)
//! mixer; it is ignored for stereo voices, for exact-match voices in
//! mono or >2-channel mixers, and for the (exact) stereo path generally.
//! The law for `pan != 0.0` is constant-power:
//! `angle = (pan + 1) * π/4`, `L = cos(angle)`, `R = sin(angle)`
//! (`pan = -1` → `(1, 0)`, `pan = +1` → `(0, 1)`, pinned exactly).
//! `pan == 0.0` is special-cased to unity gains `(1.0, 1.0)` — a
//! *center-unity convention*, deliberately deviating from constant-power
//! at center (which would scale both channels by `cos(π/4) ≈ 0.707`).
//! Rationale: pan `0.0` is the default for every voice, and the default
//! path must stay bit-identical to the pre-bus plain sums; a `0.707`
//! center would silently rescale every existing mix. Pan is clamped to
//! `[-1.0, 1.0]` by [`Mixer::set_voice_pan`]; non-finite pan is rejected
//! there (`false`, pan unchanged).

use crate::decode::PcmData;

/// Identifier of a registered voice: an index into the mixer's current
/// voices vector. Unstable after a voice finishes and is removed (later
/// indices shift) — slice-1 limitation, see module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoiceId(pub usize);

/// Identifier of a mixer bus: a stable index into the mixer's buses
/// vector. Buses are append-only (no removal in this slice), and bus 0
/// is always the master bus ([`Mixer::MASTER_BUS`]), so a `BusId` never
/// becomes invalid for the lifetime of its mixer — but out-of-range ids
/// supplied by callers are handled defensively (see [`Mixer::bus_gain`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BusId(pub usize);

/// One sounding clip instance. Fields are private; voices are created
/// only by [`Mixer::add_voice`] / [`Mixer::add_voice_to_bus`] and steered
/// by [`Mixer::set_voice_pan`] / [`Mixer::set_voice_bus`].
#[derive(Clone, Debug)]
pub struct Voice {
    pcm: PcmData,
    position_frames: usize,
    gain: f32,
    bus: BusId,
    /// Stereo pan in `[-1.0, 1.0]` (invariant: only ever written by
    /// `set_voice_pan`'s clamp, or the `0.0` default here). Applies only
    /// to mono voices in a stereo mixer; see module docs.
    pan: f32,
    finished: bool,
}

impl Voice {
    pub(crate) fn new(pcm: PcmData, gain: f32, bus: BusId) -> Self {
        let finished = pcm.frames() == 0;
        Self {
            pcm,
            position_frames: 0,
            gain,
            bus,
            pan: 0.0,
            finished,
        }
    }
}

/// One mixer bus: a named gain stage. Private; buses are manipulated
/// only through [`Mixer`]'s bus methods.
#[derive(Clone, Debug)]
struct Bus {
    name: String,
    gain: f32,
}

/// Sanitize a bus gain supplied at bus creation: `NaN` → `0.0` (silence,
/// not a poisoned mix), `±∞` → `±f32::MAX` (clamped to the finite range),
/// finite values unchanged (including negative, i.e. phase-inverting,
/// gains). [`Mixer::set_bus_gain`] uses a stricter reject-non-finite
/// policy instead; see module docs.
fn sanitize_bus_gain(gain: f32) -> f32 {
    if gain.is_nan() {
        0.0
    } else {
        gain.clamp(f32::MIN, f32::MAX)
    }
}

/// Constant-power pan gains `(left, right)` for a clamped `pan` in
/// `[-1.0, 1.0]`, with the documented exact special cases: center
/// (`±0.0`) → unity `(1.0, 1.0)`, hard left/right → exact solos. The
/// endpoint special cases exist because `f32` trig at `π/2` returns
/// `cos ≈ -4.4e-9`, not `0.0`; the mathematical law values are `0`/`1`.
fn pan_gains(pan: f32) -> (f32, f32) {
    // Bit test so both `0.0` and `-0.0` hit the center-unity case
    // without a float equality comparison: all 31 magnitude bits zero
    // (the sign bit, bit 31, is ignored).
    if pan.to_bits().trailing_zeros() >= 31 {
        (1.0, 1.0)
    } else if pan <= -1.0 {
        (1.0, 0.0)
    } else if pan >= 1.0 {
        (0.0, 1.0)
    } else {
        let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        (angle.cos(), angle.sin())
    }
}

/// Effective gain of `bus` for the render loop: that bus's gain,
/// falling back to the master (first) bus if the stored id is somehow
/// out of range, and to `1.0` if there are no buses at all (defensive;
/// append-only buses plus validated setters make all fallbacks
/// unreachable through the public API). Free function so the render
/// loop can borrow `buses` while mutably iterating `voices`.
fn bus_gain_of(buses: &[Bus], bus: BusId) -> f32 {
    buses
        .get(bus.0)
        .or_else(|| buses.first())
        .map_or(1.0, |b| b.gain)
}

/// Offline mixer with a fixed sample rate / channel count.
#[derive(Clone, Debug)]
pub struct Mixer {
    voices: Vec<Voice>,
    /// Append-only bus list; index 0 is always the master bus (created
    /// by [`Mixer::new`], never removed).
    buses: Vec<Bus>,
    /// Mixer sample rate (Hz). Voices at any other rate are skipped.
    pub sample_rate: u32,
    /// Mixer channel count. Expected `1..=8`; `0` is defensively treated
    /// as mono in [`Mixer::render_into`] to avoid a divide-by-zero.
    pub channels: u16,
}

impl Mixer {
    /// The master bus: always bus 0, created by [`Mixer::new`] at gain
    /// `1.0`. Voices registered with [`Mixer::add_voice`] route here.
    pub const MASTER_BUS: BusId = BusId(0);

    /// Create an empty mixer for `sample_rate` Hz / `channels` channels,
    /// with a single master bus (id [`Mixer::MASTER_BUS`], gain `1.0`).
    #[must_use]
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            voices: Vec::new(),
            buses: vec![Bus {
                name: "master".to_string(),
                gain: 1.0,
            }],
            sample_rate,
            channels,
        }
    }

    /// Effective channel count used by the render loop (see type docs).
    fn render_channels(&self) -> usize {
        usize::from(self.channels.max(1))
    }

    /// Resolve a caller-supplied bus id to one that exists: unknown ids
    /// fall back to the master bus (documented behavior of
    /// [`Mixer::add_voice_to_bus`]).
    fn resolved_bus(&self, bus: BusId) -> BusId {
        if self.buses.get(bus.0).is_some() {
            bus
        } else {
            Self::MASTER_BUS
        }
    }

    /// Register a voice playing `pcm` at `gain` on the master bus. No
    /// validation/clamping of the voice `gain` (slice-1 semantics: NaN/∞
    /// propagate into the mix arithmetically). Returns the voice's
    /// [`VoiceId`] (unstable across voice removals, see module docs).
    /// Mismatched-rate/channel voices are accepted here and skipped by
    /// [`Mixer::render_into`] (except the defined mono→stereo upmix).
    pub fn add_voice(&mut self, pcm: PcmData, gain: f32) -> VoiceId {
        self.add_voice_to_bus(pcm, gain, Self::MASTER_BUS)
    }

    /// Register a voice playing `pcm` at `gain` on `bus`. An unknown
    /// `bus` id falls back to the master bus (documented; there is no
    /// error channel on voice registration in this slice — inspect the
    /// result with [`Mixer::voice_bus`] if the distinction matters).
    /// Voice-gain semantics are exactly [`Mixer::add_voice`]'s.
    pub fn add_voice_to_bus(&mut self, pcm: PcmData, gain: f32, bus: BusId) -> VoiceId {
        let bus = self.resolved_bus(bus);
        let id = VoiceId(self.voices.len());
        self.voices.push(Voice::new(pcm, gain, bus));
        id
    }

    /// Number of not-yet-finished voices. A voice removed at the end of
    /// [`Mixer::render_into`] no longer counts; a zero-length voice
    /// added but not yet rendered does not count either.
    #[must_use]
    pub fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| !v.finished).count()
    }

    /// Append a bus named `name` at `gain` and return its [`BusId`].
    /// Buses are append-only (no removal in this slice), so the returned
    /// id stays valid for the mixer's lifetime. Duplicate names are
    /// allowed — ids, not names, identify buses. The gain is sanitized
    /// by `sanitize_bus_gain` (`NaN` → `0.0`, `±∞` → `±f32::MAX`).
    pub fn add_bus(&mut self, name: &str, gain: f32) -> BusId {
        let id = BusId(self.buses.len());
        self.buses.push(Bus {
            name: name.to_string(),
            gain: sanitize_bus_gain(gain),
        });
        id
    }

    /// Set the gain of bus `id`. Returns `false` (gain unchanged) for an
    /// unknown bus id or a non-finite `gain` (`NaN`/`±∞` are rejected
    /// here rather than sanitized — unlike [`Mixer::add_bus`], a rejected
    /// set must not silently change a live mix). Finite gains, including
    /// negative ones, are stored verbatim.
    pub fn set_bus_gain(&mut self, id: BusId, gain: f32) -> bool {
        if !gain.is_finite() {
            return false;
        }
        match self.buses.get_mut(id.0) {
            Some(bus) => {
                bus.gain = gain;
                true
            }
            None => false,
        }
    }

    /// Current gain of bus `id`, or `None` for an unknown id.
    #[must_use]
    pub fn bus_gain(&self, id: BusId) -> Option<f32> {
        self.buses.get(id.0).map(|b| b.gain)
    }

    /// Name of bus `id`, or `None` for an unknown id. Names are labels
    /// only — duplicate names are allowed and do not affect routing.
    #[must_use]
    pub fn bus_name(&self, id: BusId) -> Option<&str> {
        self.buses.get(id.0).map(|b| b.name.as_str())
    }

    /// Number of buses, including the always-present master bus.
    #[must_use]
    pub fn bus_count(&self) -> usize {
        self.buses.len()
    }

    /// Current master-bus gain (bus 0). The master bus always exists, so
    /// this is total; the `1.0` fallback is defensive only.
    #[must_use]
    pub fn master_gain(&self) -> f32 {
        self.buses.first().map_or(1.0, |b| b.gain)
    }

    /// Set the master-bus gain (bus 0). Same rejection policy as
    /// [`Mixer::set_bus_gain`]: non-finite gains return `false` and
    /// leave the gain unchanged.
    pub fn set_master_gain(&mut self, gain: f32) -> bool {
        self.set_bus_gain(Self::MASTER_BUS, gain)
    }

    /// Bus currently routing voice `id`, or `None` for an unknown voice.
    #[must_use]
    pub fn voice_bus(&self, id: VoiceId) -> Option<BusId> {
        self.voices.get(id.0).map(|v| v.bus)
    }

    /// Reroute voice `id` to bus `bus`. Returns `false` (routing
    /// unchanged) for an unknown voice or an unknown bus — unlike
    /// [`Mixer::add_voice_to_bus`], a failed reroute never silently
    /// falls back to master, because the caller asked to move an
    /// existing voice and a silent no-move would hide a stale id.
    pub fn set_voice_bus(&mut self, id: VoiceId, bus: BusId) -> bool {
        if self.buses.get(bus.0).is_none() {
            return false;
        }
        match self.voices.get_mut(id.0) {
            Some(voice) => {
                voice.bus = bus;
                true
            }
            None => false,
        }
    }

    /// Current pan of voice `id` (in `[-1.0, 1.0]`), or `None` for an
    /// unknown voice.
    #[must_use]
    pub fn voice_pan(&self, id: VoiceId) -> Option<f32> {
        self.voices.get(id.0).map(|v| v.pan)
    }

    /// Set voice `id`'s pan, clamped to `[-1.0, 1.0]` (`-1` hard left,
    /// `+1` hard right; see module docs for where pan applies). Returns
    /// `false` (pan unchanged) for an unknown voice or a non-finite
    /// `pan`.
    pub fn set_voice_pan(&mut self, id: VoiceId, pan: f32) -> bool {
        if !pan.is_finite() {
            return false;
        }
        match self.voices.get_mut(id.0) {
            Some(voice) => {
                voice.pan = pan.clamp(-1.0, 1.0);
                true
            }
            None => false,
        }
    }

    /// Render `out` (overwritten): zero-fill, then sum every contributing
    /// voice at `voice_gain * bus_gain` (times the pan gains for
    /// mono→stereo voices; see module docs), advancing each contributing
    /// voice by the number of frames rendered. Returns the number of
    /// whole frames rendered.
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
            // Skip rule: mismatched voices contribute nothing, do not
            // advance, and never finish via rendering. The one defined
            // exception is a mono voice in a stereo mixer, upmixed
            // through the pan law.
            let voice_channels = usize::from(voice.pcm.channels);
            let exact = voice_channels == channels;
            let mono_upmix = channels == 2 && voice_channels == 1;
            if voice.pcm.sample_rate != self.sample_rate || (!exact && !mono_upmix) {
                continue;
            }
            let total = voice.pcm.frames();
            if total == 0 {
                voice.finished = true;
                continue;
            }
            // Bit-identical default path: with the default master gain
            // 1.0 this is `voice.gain * 1.0 == voice.gain`, and the
            // per-sample multiply below is then exactly the slice-1
            // `sample * voice.gain`.
            let combined_gain = voice.gain * bus_gain_of(&self.buses, voice.bus);
            let start = voice.position_frames.min(total);
            let count = (total - start).min(frames);
            if mono_upmix {
                let (gain_l, gain_r) = pan_gains(voice.pan);
                for f in 0..count {
                    let sample = voice.pcm.samples[start + f];
                    let dst_base = f * channels;
                    usable[dst_base] += sample * combined_gain * gain_l;
                    usable[dst_base + 1] += sample * combined_gain * gain_r;
                }
            } else {
                for f in 0..count {
                    let src_frame = start + f;
                    let dst_base = f * channels;
                    let src_base = src_frame * channels;
                    for c in 0..channels {
                        usable[dst_base + c] += voice.pcm.samples[src_base + c] * combined_gain;
                    }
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
        // Stereo voice in a mono mixer: not the defined mono→stereo
        // upmix, so the slice-1 skip rule applies unchanged.
        let mut mixer = Mixer::new(8000, 1);
        mixer.add_voice(pcm(8000, 2, vec![0.5, 0.5]), 1.0);
        let mut out = vec![9.0; 4];
        assert_eq!(mixer.render_into(&mut out), 4);
        assert_eq!(bits(&out), bits(&[0.0, 0.0, 0.0, 0.0]));
        assert_eq!(mixer.voices[0].position_frames, 0);
    }

    #[test]
    fn mono_voice_in_stereo_mixer_upmixes_duplicated_at_default_pan() {
        // The AU2 slice defines mono→stereo as an upmix (it was a skip
        // in slice 1): at the default pan 0.0 the unity gains duplicate
        // the mono sample into both channels.
        let mut mixer = Mixer::new(8000, 2);
        mixer.add_voice(pcm(8000, 1, vec![0.5, 0.5]), 1.0);
        let mut out = vec![9.0; 4];
        assert_eq!(mixer.render_into(&mut out), 2);
        assert_eq!(bits(&out), bits(&[0.5, 0.5, 0.5, 0.5]));
        assert_eq!(mixer.active_voices(), 0);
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
