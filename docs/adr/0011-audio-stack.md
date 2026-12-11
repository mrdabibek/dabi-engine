# ADR 0011 — Audio stack: cpal + symphonia behind a Tier-3 `dabi_audio` facade, own RT-safe mixer

Status: **ACCEPTED** (2026-12-11, lead decision on G9 probe evidence:
`docs/research/audio-cpal-probe.md`: cpal 0.18.2 enumerates and builds a
paused stream on ALSA (28 devices) and native PipeWire (3 devices) hosts
without ever playing; symphonia 0.6.1 decodes WAV/OGG/FLAC/MP3 to exact
frame counts, corrupt input → clean `Err`).
Licence condition (lead-accepted): symphonia (MPL-2.0) is used ONLY as an
unmodified external dependency — no MPL-covered files are copied or modified
in this repository; attribution recorded in `crates/dabi_audio/NOTICE.md`.
Vendoring/forking symphonia sources would reopen Decision 6. Pins (slice 1):
`cpal = "=0.18.2"` (opt-in, see Decision 2) and
`symphonia = { version = "=0.6.1", default-features = false, features = ["wav", "pcm", "ogg", "vorbis", "flac", "mp3"] }`.
The `dabi_audio` crate is created by the slice defined below
(no-empty-crates rule). `dabi_audio` does not exist yet
(`crates/` listing verified 2026-12-11); there is no `AudioData` type in
`dabi_asset_types` yet either.
Scope/gates: spec §8 line 291 (RT-safe mixer, bounded queues, streaming,
spatial/HRTF where validated, buses/snapshots/EQ/reverb/compression,
occlusion, device changes, safe silent fallback, no alloc/blocking in
callback), §6.1 line 221 (WAV/OGG Vorbis/FLAC/MP3 baseline), §4 line 129
(cpal/target adapter + evaluate symphonia), §4 tier DAG (Tier-3
`dabi_audio`).

## Context

- **cpal 0.18.2 is current, Apache-2.0-only, MSRV 1.85**, and builds here
  for both probed Linux hosts (research §2). Its 0.18 API already broke
  pre-0.18 memory (`DeviceTrait::name()` gone →
  `description()`/`Display`; `build_output_stream<T, D, E>` three generics;
  `SupportedStreamConfig::config()` always yields `BufferSize::Default`).
  Exact pins are therefore mandatory, as with Rapier/mlua.
- **cpal is I/O only — honestly.** No mixing, DSP, buses, EQ, reverb,
  compression, occlusion, or spatial/HRTF exists in it (research §5).
  Streams are returned paused; the callback fires on cpal's own thread
  (a thread per stream on blocking-API platforms such as ALSA) only after
  `play()`. Buffer-size requests are advisory: `Default` "may be
  surprisingly large", `Fixed(x)` is approximate and may be rounded/varied
  by the host (docs.rs `BufferSize`). Device-change handling is split
  across backends: reroute + `DeviceChanged`, or `DeviceNotAvailable` and
  the caller must rebuild (docs.rs `HostTrait`).
- **Linux host selection is feature-gated** (research §1–§2):
  `default_host()` tries PipeWire → PulseAudio → ALSA only for compiled-in
  hosts. Default features give ALSA only, which on this PipeWire desktop
  already routes through PipeWire's ALSA plugin (`alsa:default` →
  "currently PipeWire Media Server") — but enumerates 28 raw/pseudo devices
  and can hit `DeviceBusy` on exclusive hardware devices. The native
  PipeWire feature (build 26.52 s here, `pipewire 0.10.1` + bindgen/clang +
  libpipewire-0.3 dev files) presents 3 clean devices with a tight buffer
  range (32..=2048) and becomes the default host when compiled in.
  Probe A proved enumeration + paused-stream **build** on both hosts;
  playback, callback timing and latency were deliberately not exercised.
- **symphonia 0.6.1 is pure Rust (`#![forbid(unsafe_code)]`), MSRV 1.85**,
  and probe B decoded the full §6.1 baseline with a minimal feature set
  (no `opt-simd`, no `all`): WAV and FLAC round-tripped bit-identically
  (equal FNV checksums), OGG/MP3 gave exact frame counts at expected lossy
  peaks, corrupt input gave a clean typed `Err` (research §3). Its default
  features exclude MP3, so the pin must list formats/codecs explicitly.
  One probed API trap must be encoded in our decode implementation:
  `copy_to_vec_interleaved` *resizes* its destination per packet; appending
  requires a per-packet temp + extend (research §3, probe bug fixed).
- **No `AudioData` contract exists yet.** `dabi_asset_types` (Tier 2) has
  scene/texture/material types only; textures keep encoded source bytes
  (`TextureSource::Embedded { bytes, mime }`) — the precedent for the
  audio cook decision (Decision 5).

## Decision (PROPOSED)

1. **Decode with symphonia 0.6.1 behind an own-types decode facade**
   (exact pin above; features exactly `wav, pcm, ogg, vorbis, flac, mp3` —
   the probed minimal baseline. `all`, `aac`, `alac`, `caf`, `isomp4`,
   `mkv`, `aiff`, `adpcm`, `opt-simd*` are **off** in slice 1; each is a
   separate feature-adding probe). Public API exposes no symphonia types:
   `decode_wav(bytes: &[u8]) -> Result<PcmData, DecodeError>` and
   `decode_audio(bytes: &[u8], extension: &str) -> Result<PcmData, DecodeError>`
   (one shared probe/decode path; `decode_wav` is the slice-1 primary
   surface and pins the `.wav` hint). `PcmData { sample_rate: u32,
   channels: u16, samples: Vec<f32> }` is owned, interleaved f32, with
   `frames()` derived by checked division; sample-format conversion
   happens once at this decode boundary (per-packet temp vec + `extend`,
   per the probed trap). Decode is bounded: an accumulation cap
   (`MAX_PCM_SAMPLES`, interleaved samples) and channels `1..=8` are
   enforced with typed errors (`DecodeError` is an own `thiserror` enum
   mapping symphonia errors internally — no symphonia type in any public
   signature). Gapless decoding stays at symphonia's default (`true`).
2. **Output backend: cpal 0.18.2 behind an own `AudioBackend` trait,**
   mirroring the ADR-0009 physics facade rule: no cpal type appears in any
   public signature of `dabi_audio`. Own types only: `DeviceInfo { id:
   String, name: String, host: String }` (id/name are cpal's Display
   strings, treated as opaque), `OutputConfig { channels, sample_rate,
   buffer_frames }` (a *request*, see Decision 4), and an own error enum.
   Trait surface for slice 1 is deliberately small:
   `output_devices() -> Result<Vec<DeviceInfo>, AudioError>`,
   `default_output_config() -> Option<OutputConfig>`, and
   `open_sink(&self, config) -> Result<Box<dyn AudioSink>, AudioError>`
   where `AudioSink` offers non-blocking `push_interleaved(&[f32]) ->
   usize` (frames accepted), counters (frames rendered / underrun frames /
   dropped frames), and explicit `start()`/`stop()` — `start()` is the
   only place `StreamTrait::play()` may be called, and only in
   application/manual paths, never in default tests.
   - cpal is an **opt-in dependency**: crate feature `cpal` enables the
     sink. Default features build with no cpal and no native audio dev
     packages, so headless/CI/server builds and the offline mixer tests
     (Decision 3) need no audio device or ALSA headers (spec §8: headless
     server omits audio deps). With the feature off, or when enumeration/
     config finds no usable device, the backend is a **`NullBackend`**:
     empty device list, no config, and a sink that discards pushed samples
     while counting them — the safe silent fallback, with the mixer still
     fully usable offline.
   - Linux host policy slice 1: stock cpal features (ALSA host). An
     additional opt-in feature `cpal-pipewire` =
     `["cpal", "dep:cpal/pipewire"]` enables the probed native PipeWire
     host for desktop builds whose toolchain provides clang/libclang +
     libpipewire-0.3 dev files. The backend picks the first available host
     (in `available_hosts()` order) whose default device yields a usable
     F32 output config, skipping per-device `Err`s (probe A observed
     `UnsupportedOperation` and `DeviceBusy` devices) instead of trusting
     `default_host()` blindly. Windows (WASAPI/ASIO), macOS, Android,
     wasm hosts: source-present in cpal, **unverified here** — no claim.
   - Slice-1 sink formats: F32 only. The backend selects a supported F32
     range for the requested rate/channels; if the chosen device offers
     none, `open_sink` errors `UnsupportedFormat`. I16/U16 conversion,
     `asio`/`jack`/`pulseaudio`/`realtime*` cpal features: out of slice 1.
3. **Own deterministic pull-based `Mixer` (the spec §8 RT core, slice 1
   scope).** `Mixer::new(sample_rate, channels)`, `play(clip: Arc<PcmData>,
   gain: f32, looping: bool) -> VoiceId` (error if clip rate/channels
   differ from the mixer — no resampling in slice 1), and
   `render_into(&mut self, out: &mut [f32]) -> usize` (frames rendered;
   `out.len()` must be a multiple of `channels`). Semantics are exact and
   testable offline with no device: voices sum in registration order at
   their gain, positions advance per frame, non-looping voices end
   silently at their last frame, looping voices wrap modulo clip frames.
   `render_into` performs no allocation after voices are registered (no
   `Vec` growth, no locking inside the render loop — plain slice math on
   already-registered `Arc<PcmData>` clips). This is the interface the
   cpal sink feeds from and the interface CI tests exercise.
4. **RT callback contract (sink).** The cpal callback must be alloc-free
   and lock-free: it only pops pre-rendered interleaved f32 from a bounded
   SPSC ring and zero-fills the remainder of the callback buffer on
   underrun (counting underrun frames atomically). The ring is safe Rust
   under `#![forbid(unsafe_code)]`: a preallocated `Vec<AtomicU32>`
   (f32 bit patterns) with monotonic head/tail counters (Acquire/Release),
   capacity a power of two fixed at open, `push_interleaved` non-blocking
   (excess frames dropped + counted). No `Mutex`, no channel allocation,
   no `Vec` growth, no panic paths in the callback. Buffer size: the sink
   requests `BufferSize::Fixed(clamped)` inside the device's reported
   `SupportedBufferSize::Range` (default request 512 frames) because
   `config()`'s stock `Default` may be far larger (research §5) — while
   recording honestly that actual callback sizes are host-roundable/variable
   and ring+buffer latency is **unmeasured** until a manual-device slice
   measures it with `play()` under explicit owner consent. Device-loss:
   the stream error callback only records an own-typed last-error +
   a stopped flag atomically; rebuilding (open a fresh sink) is the
   caller's explicit act, covering both cpal backends' `DeviceChanged`
   and `DeviceNotAvailable` behaviours.
5. **Cook/storage (v1): store source bytes; decode at load.** Audio is
   cooked into the pak as its authored encoded bytes (same precedent as
   `TextureSource::Embedded` bytes), and `dabi_audio` decodes to owned
   `PcmData` at runtime load via Decision 1. Rationale by probed numbers:
   the same 0.5 s stereo clip is 6,194 B (OGG) / 9,239 B (MP3) / 20,570 B
   (FLAC) / 88,244 B (WAV s16) encoded, but 176,400 B decoded f32 —
   storing decoded f32 inflates the pak ~28× over OGG, bakes in
   sample-rate/channel conversions, and destroys editability for zero
   fidelity gain (WAV/FLAC already proved lossless). Costs accepted for
   v1: load-time decode CPU (unmeasured; short clips — measured before
   any complaint) and shipping the symphonia decoder in the runtime
   (Decision 6). A cooked PCM16 intermediate is a revisit trigger if
   load-time profiling or long-form streaming demands it. Whole-file
   `PcmData` is for clips/SFX; long-form music later needs packet-level
   streaming decode into the ring (out of slice 1, not pre-declared).
   A Tier-2 `AudioData` asset contract (metadata + embedded source bytes,
   mirroring `TextureData`) belongs to the import/cook slice that creates
   it — slice 1 creates no placeholder type in `dabi_asset_types`.
6. **Licence gate (blocks ACCEPTED, not PROPOSED).** cpal Apache-2.0-only
   follows the Rapier precedent (notices in third-party files). Symphonia
   MPL-2.0-only is file-level weak copyleft with no workspace precedent:
   the lead must explicitly accept shipping MPL-2.0 decoder modules inside
   the MIT OR Apache-2.0 engine (with required source-availability/notices
   for covered files), or redirect slice 1 to per-format MIT/Apache
   decoders under a new probe (rodio's alternative-decoder route:
   hound/claxon/lewton/minimp3 — licences/coverage here are rodio-docs
   claims, not censused). The facade in Decisions 1–2 exists precisely so
   that decoder swap stays contained. No licence claim beyond the crates.io
   records in research §1 is made.

## Phase-4 first audio slice (scoped; no fake audio)

New Tier-3 crate `dabi_audio` (`#![forbid(unsafe_code)]`, `thiserror`
errors, workspace pins above) + exactly:

- **(a) Decode tests (no device):** generate fixtures the probe way
  (tiny committed s16 WAV/OGG/FLAC/MP3 sine files, ≤ ~10 s total): assert
  sample_rate/channels/frames exactly (11025 @22050 mono; 22050 @44100
  stereo), WAV/FLAC first-sample + peak exactness, OGG/MP3 peaks within a
  recorded tolerance (lossy — assert frames/rate, not checksums), corrupt
  bytes → `Err` (no panic), oversized/zero-channel inputs → typed `Err`.
- **(b) Mixer offline tests (no device):** two constant-value clips at
  gains 0.5/0.25 render exact expected sums in `render_into`; empty mixer
  renders silence; non-looping voice ends at clip end; looping voice wraps;
  rate/channel-mismatched clip → `Err`. All deterministic `Vec<f32>`
  comparisons — this is the slice's VERIFIED path.
- **(c) Ring + sink contract tests (no device):** SPSC ring push/pop exact
  sequences incl. wrap-around, full-ring drop counts, underrun zero-fill
  counts — tested on the ring type directly, feature-independent.
  The cpal stream-build path gets one `#[ignore]`d manual test
  (enumerate → config → build paused stream → drop; never `play()`),
  runnable only by a human on a device host. CI runs (a)–(c) with default
  features (no cpal, no ALSA headers, no device) and must stay green on
  headless machines — that is the silent-fallback evidence for this slice.
- **(d) Build requirements documented** in the crate: enabling feature
  `cpal` on Linux needs ALSA dev files (`pkg-config alsa`); enabling
  `cpal-pipewire` additionally needs clang/libclang + libpipewire-0.3 dev
  files (bindgen). Default-feature builds need neither.
- **Update `PROGRESS.md`** with VERIFIED/IMPLEMENTED-UNVERIFIED per item;
  workspace gate (fmt/clippy `-D warnings`/test/check `--locked`) green
  before the slice is called done.
- **Explicitly out of scope (no placeholder APIs):** buses/groups,
  snapshots/recall, EQ/reverb/compression/delay/convolution, spatial
  panning/HRTF/occlusion/doppler, streaming long-form decode, recording/
  input devices, resampling/sample-rate conversion (incl. voice rate
  mismatch handling beyond `Err`), non-F32 sink formats, non-default
  cpal hosts beyond the opt-in PipeWire feature, auto-rebuild on device
  change, tweens/clocks, WAV writing, loop points/markers, waveform
  preview in the editor. Each arrives as its own slice with its own probe.

## Alternatives considered

- **rodio 0.23.0 as backend — rejected for slice 1.** MIT OR Apache-2.0
  matches the engine licence exactly and it layers on cpal + symphonia,
  but it owns the playback thread, mixing loop and `Source`/`Player`
  model (docs.rs §How it works). Spec §8 wants our bounded-queue RT mixer
  with deterministic offline rendering; adopting rodio now would freeze
  the wrong abstraction in Tier 3. Its alternative-decoder route is the
  fallback if Decision 6's licence gate fails (new probe required).
- **kira 0.12.6 as the audio engine — rejected for slice 1.** Closest
  noun-for-noun match to §8 (manager, tracks/effects, tweens, clock,
  spatial, bounded capacities, cpal backend, symphonia loading), but it
  would become the engine's audio architecture by adoption rather than by
  our own staged design, still pulls symphonia/MPL by default, and was not
  compiled/probed here. Revisit if editor preview/tweens outrank the
  mixer core — behind this ADR's `AudioBackend` facade.
- **firewheel 0.15.0 graph engine — deferred.** Node inventory (sampler,
  freeverb, spatial-basic, SVF, convolution, delay compensation, metering)
  maps onto later §8 FX/spatial slices, but 0.15/pre-1.0, 79k downloads,
  unprobed graph/RT model, wrapper crates (`firewheel-cpal`,
  `symphonium`) and multi-glam features make it a poor slice-1 foundation.
  Revisit trigger below with its own compile/runtime probe.
- **`alsa` crate directly — rejected.** Linux-only; cpal already wraps it
  and adds WASAPI/CoreAudio/AAudio/WebAudio hosts behind one API.
- **Hand-rolled WAV parser — rejected.** §6.1 baseline includes OGG/FLAC/
  MP3; a WAV-only parser saves a dependency only by failing the spec.
  (Decoding via symphonia's `wav`+`pcm` features was probe-verified.)

## Consequences and risks

- **0.Y.Z churn on both pins:** cpal 0.18 already changed device naming,
  stream-builder generics and config defaults vs older memory; symphonia
  0.6 warns its APIs may break (docs.rs §Warnings for experimental areas).
  Exact pins + slice tests (a)–(c) are the tripwire; bumps re-run the
  research probe shapes.
- **MPL-2.0 (Decision 6) is the largest open risk:** it may force either
  documented compliance work or a decoder swap. The decode facade contains
  the blast radius either way; do not let symphonia types leak out of
  `dabi_audio` in the meantime (also keeps a kira/rodio swap possible).
- **Native build requirements are platform-shaped:** ALSA headers for the
  `cpal` feature on Linux, clang+PipeWire headers for `cpal-pipewire`,
  ASIO SDK expectations if that feature is ever enabled. Default-feature
  builds avoid all of them; CI images for `cpal`-enabled builds must
  install the documented dev packages explicitly.
- **Latency is a config, not a measurement:** `Fixed` buffer requests are
  advisory and callback sizes vary (docs.rs). Any future latency claim
  needs a manual-device measurement slice (with `play()` consent), plus
  underrun counting from Decision 4 — none exists yet.
- **Spatial/HRTF, buses, FX, occlusion are entirely future work.**
  Nothing in cpal/symphonia discharges §8's list beyond decode + I/O;
  this ADR must not be cited as evidence for them.

## Revisit triggers

- Lead rejects MPL-2.0 (Decision 6): re-probe per-format MIT/Apache
  decoders (hound/claxon/lewton/minimp3 route) against the same fixture
  set and amend Decisions 1/5 before any `dabi_audio` decode code lands.
- First manual-device (`play()`) slice measures latency/underruns on
  PipeWire vs ALSA hosts and F32 vs I16 devices: revisit buffer defaults,
  ring capacity, and whether `cpal-pipewire` should become the Linux
  default instead of opt-in.
- Long-form music/streaming or load-time decode cost becomes real:
  packet-streaming decode into the ring, or a cooked PCM16 format —
  each with measured evidence, amending Decision 5.
- Buses/snapshots/EQ/reverb/spatial become the active slice: evaluate
  firewheel (own probe) vs own DSP nodes on the existing `Mixer`/ring
  core; kira only if editor-preview needs dominate. Amend, don't fork.
- Upstream cpal/symphonia release (any): re-run census + probes A/B shape
  before bumping exact pins; amend this ADR.
- Device-change robustness becomes a product requirement: auto-rebuild
  policy on `DeviceChanged`/`DeviceNotAvailable` with a two-device manual
  test (unplug/replug or PipeWire default-sink switch).
