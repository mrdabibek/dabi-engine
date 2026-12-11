# Research — Audio feasibility probe: cpal + symphonia (Phase 4, Agent G9)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: versions/licenses/MSRV/features below are only what the crates.io API
(UA `dabi-engine-audio-probe/0.1`), `cargo search`, the registry
`Cargo.toml.orig`/sources after `cargo fetch`, and docs.rs actually returned
on that date. Compile+runtime probes ran in `/tmp/opencode/audio-probe/`
(probeA-cpal = cpal default/ALSA, probeA-pipewire = cpal `pipewire` feature,
probeB-symphonia = symphonia decode; sources + `Cargo.lock`s + `logs/` +
generated `assets/` retained; `target/` dirs deleted afterwards).
**No workspace code was changed by this probe. No audible sound was produced:
probe A never calls `StreamTrait::play()` (grep of the probe sources finds
`play` only in comments/strings), it only enumerates and *builds* a paused
stream and drops it.**

Scope anchors (read before probing):

- Spec §8 Audio (line 291): "Real-time mixer with bounded queues, streaming,
  spatial sound/HRTF where validated, buses, snapshots, EQ/reverb/
  compression, occlusion, device changes and safe silent fallback. No
  allocation/blocking locks in callback owned by the engine."
- Spec §6.1 Audio row (line 221): baseline WAV, OGG Vorbis, FLAC, MP3
  (Opus/AAC extended via licensed/target-tested backend).
- Spec §4 (line 129): "Audio: `cpal` or target adapter with a real-time-safe
  mixer; evaluate established DSP/decoder libraries such as `symphonia`
  where appropriate." Tier DAG: `dabi_audio` is Tier 3 (§4 line 143).
- Host re-checked: `rustc 1.100.1`, `cargo 1.100.1`, Linux x86_64 (Arch),
  **PipeWire 1.6.12 running** (`pipewire`, `pipewire-pulse` processes;
  `pactl` present and answering; server says "PulseAudio (on PipeWire
  1.6.12)", default sink `alsa_output.pci-0000_05_00.6.analog-stereo`,
  default spec float32le 2ch 48000 Hz), no standalone `pulseaudio` binary.
  `/dev/snd` present (3 cards). **ALSA dev present**: `pkg-config
  --modversion alsa` → `1.2.16.1`, `/usr/include/alsa/asoundlib.h` exists,
  `libasound.so` in ldconfig. PipeWire dev also present:
  `pkg-config --modversion libpipewire-0.3` → `1.6.12`,
  `/usr/include/pipewire-0.3/pipewire/pipewire.h` exists (the pkg-config
  name is `libpipewire-0.3`, not `pipewire-0.1`). libpulse dev present
  (`libpulse 17.0-134-g77d25`, `/usr/include/pulse/pulseaudio.h`).
  `ffmpeg` n9.1 present (used only to *encode test files in /tmp*).
  Full host log: `/tmp/opencode/audio-probe/logs/host.txt`.

**Verdict: GO (conditional)** — cpal 0.18.2 enumerates devices and builds a
paused output stream on both the ALSA host (28 devices) and the native
PipeWire host (3 devices) without ever playing; symphonia 0.6.1 decodes
WAV/OGG-Vorbis/FLAC/MP3 test files to exact frame counts with a clean
`Err` on corrupt input. Conditions: (a) the MPL-2.0 licensing of symphonia
needs a lead decision before the ADR can be ACCEPTED (§1, §7); (b) spatial
audio, RT mixing, latency and device-absence behaviour are **not** provided
or measured by these crates/host (§5–§7) — they are engine-owned future
slices, explicitly not claimed here.

## 1. Census (crates.io API + `cargo search`, 2026-12-11)

| Crate | Latest stable (date) | License | `rust_version` | Downloads | Role / verdict |
|---|---|---|---|---|---|
| `cpal` | 0.18.2 (2026-08-16) | Apache-2.0 only | 1.85 | 33,704,418 | Low-level cross-platform audio I/O ("Low-level cross-platform audio I/O library", RustAudio/cpal). **Primary output-backend candidate.** |
| `symphonia` | 0.6.1 (2026-08-13) | **MPL-2.0 only** | 1.85 | 26,055,189 | Pure-Rust media demuxing + audio decoding. **Primary decode candidate, licence-gated.** |
| `rodio` | 0.23.0 (2026-10-11) | MIT OR Apache-2.0 | 1.87 | 15,741,315 | Higher-level playback on cpal with its own mixing thread. Evaluated (§4), not recommended as the engine backend for slice 1. |
| `kira` | 0.12.6 (2026-10-28) | MIT OR Apache-2.0 | none reported | 1,303,082 | Full game-audio engine (`AudioManager`, tweens, tracks/effects, clock, spatial) on a cpal backend + symphonia loading. Evaluated (§4), not adopted for slice 1. |
| `firewheel` | 0.15.0 (2026-11-13) | MIT OR Apache-2.0 | none reported | 79,337 | Audio-graph engine (node graph, sampler, freeverb, spatial-basic, SVF, convolution nodes). Evaluated (§4), deferred — compile/runtime NOT probed. |
| `alsa` | 0.12.2 (2026-12-09) | Apache-2.0/MIT | none reported | 33,690,555 | cpal's Linux device layer (`alsa 0.11.0` resolved in probe locks). Not a direct candidate (Linux-only). |

There is **no top-level `symphonia-bundle` crate** (crates.io API 404:
"crate `symphonia-bundle` does not exist"). The bundles are internal:
`symphonia-bundle-flac 0.6.1` and `symphonia-bundle-mp3 0.6.1` (both
resolved in probe B's lockfile), pulled in by symphonia's `flac`/`mp*`
features.

### cpal 0.18.2 features (registry `Cargo.toml.orig`, verbatim essence)

```text
default = []                                   # NOTE: empty — no host is added by default beyond the platform builtin
pipewire = ["dep:pipewire"]                    # pipewire 0.10 (features=["v0_3_53"]); Linux/BSD
pulseaudio = ["dep:pulseaudio", "dep:futures", "dep:portable-atomic"]
jack = ["dep:jack"]
asio = ["dep:asio-sys", "dep:num-traits"]      # Windows pro-audio (needs ASIO SDK + clang bindgen)
realtime = ["dep:audio_thread_priority", "dep:alsa-sys"]
realtime-dbus = ["realtime", "audio_thread_priority/with_dbus"]
audioworklet, wasm-bindgen, custom = []        # web / custom-host features
```

Load-bearing consequence (registry `src/platform/mod.rs:833-846`): on Linux
`cpal::default_host()` tries **PipeWire first, then PulseAudio, then ALSA —
but only for hosts whose feature was compiled in**. With default features
the only host is ALSA (`ALL_HOSTS=["ALSA"]` in probe A run 1). Linux deps
are unconditional in the manifest (`alsa = "0.11"`, `alsa-sys` via the
`realtime` feature path, `libc`): building cpal on Linux requires the ALSA
dev headers/library at build time (`alsa-sys` uses pkg-config). On this
host they are present (1.2.16.1), so probe A built; on a host without
`libasound2-dev` (or Arch equivalent) the build would fail in `alsa-sys` —
recorded as a build-host requirement in ADR-0011, **not** installed around.

### symphonia 0.6.1 features (registry `Cargo.toml.orig`, verbatim essence)

```text
default = ["opt-simd", "all-meta", "adpcm", "flac", "mkv", "ogg", "pcm", "vorbis", "wav"]
all = ["all-codecs", "all-formats", "all-meta"]
all-codecs = ["aac","adpcm","alac","flac","mp1","mp2","mp3","pcm","vorbis"]
all-formats = ["caf","isomp4","mkv","ogg","aiff","wav"]
mp3 = ["dep:symphonia-bundle-mp3", "symphonia-bundle-mp3/mp3"]   # mpa = mp1+mp2+mp3
flac = ["dep:symphonia-bundle-flac"];  ogg = ["dep:symphonia-format-ogg"]
vorbis = ["dep:symphonia-codec-vorbis"]; wav = ["dep:symphonia-format-riff"+"wav"]
pcm = ["dep:symphonia-codec-pcm"]; opt-simd* -> symphonia-core (+rustfft downstream)
```

Note the default feature set **excludes MP3** (and AAC/ALAC/CAF/ISO-MP4/
AIFF): a naive `symphonia = "0.6.1"` cannot decode the §6.1 MP3 baseline.
Symphonia itself is `#![forbid(unsafe_code)]` (registry `src/lib.rs`) and
pure Rust — no C toolchain, no build-time network beyond `cargo fetch`.

Licence asymmetry to record honestly: cpal is Apache-2.0-only and symphonia
MPL-2.0-only, inside an MIT OR Apache-2.0 engine. Apache-2.0-only deps are
already shipped precedent (Rapier, ADR-0009 — notices required). MPL-2.0 is
file-level weak copyleft and is **not** precedent in this workspace yet;
rodio's docs.rs page itself flags this trade-off ("the alternative decoders
are all licensed under either MIT or Apache 2.0 while Symphonia is licensed
under MPL-2.0, so this may be a factor if you have strict licensing
requirements") — that sentence is rodio's claim; the alternative decoders
(`hound`/`claxon`/`lewton`/`minimp3`) were **not** censused/probed here.

## 2. Probe A — cpal enumeration + stream BUILD only (never played)

API taken from the 0.18.2 registry sources, not memory. Changes vs older
cpal tutorials that this probe proves concretely:

- `DeviceTrait::name()` is gone; use `device.to_string()` (Display) for the
  name and `device.description()` → `DeviceDescription` for metadata
  (`src/traits.rs:153-165`).
- `build_output_stream<T, D, E>` now takes **three** generic parameters —
  a one-generic turbofish (`::<f32>`) fails with E0107 (first probe build
  error, `logs/probeA-default.log`); `::<T, _, _>` with inference works.
- `SupportedStreamConfig::config()` always yields
  `BufferSize::Default` (`src/lib.rs:563-569`); a latency-sensitive engine
  must set `BufferSize::Fixed` itself, clamped to the device's
  `SupportedBufferSize::Range`. Probe A deliberately kept `Default` so the
  config it printed is the stock one — **no latency is measured or claimed**.
- Streams are returned **paused** (docs.rs crate page §How to use cpal);
  the callback does not fire until `StreamTrait::play()`. Probe A builds
  with `Some(Duration::from_secs(5))` timeout, drops the stream immediately,
  and the sample counter callback never fired (`callback_samples=0`).

### Run 1 — default features (ALSA host only): PASS

`cpal = "=0.18.2"` (no features). Deps compiled on this host include
`alsa-sys 0.4.0` + `alsa 0.11.0` against the installed ALSA 1.2.16.1.
Verbatim headlines (`logs/probeA-default.log`, full log retained):

```text
cpal probeA BUILD-ONLY (no play())
ALL_HOSTS=["ALSA"]
available_hosts=["ALSA"]
default_host id=Alsa name=ALSA
 host ALSA output_devices count=28
hostALSA out[1] display=PipeWire Sound Server id=alsa:pipewire description=PipeWire Sound Server
hostALSA out[2] display=Default ALSA Output (currently PipeWire Media Server) id=alsa:default description=Default ALSA Output (currently PipeWire Media Server)
hostALSA DEFAULT_OUT display=Default Audio Device id=alsa:default description=Default Audio Device
hostALSA DEFAULT_OUT default_output_config channels=2 sample_rate=48000 sample_format=F32 buffer_size=Range{min=16,max=262144} stream_config_buffer=Default
BUILD-ONLY device display=Default Audio Device id=Ok(DeviceId(Alsa, "default")) format=F32 rate=48000 ch=2 buf=Range { min: 16, max: 262144 }
build_only F32: BUILD OK (dropped without play), callback_samples_so_far=0
RESULT BUILD OK never-played callback_samples=0 (expect 0)
PROBE_A DONE (play() never called)
exit:0
```

Findings: 28 ALSA output devices enumerated (incl. `alsa:null` discard
device, `alsa:pipewire`, `alsa:default` currently routed to the PipeWire
media server, HDMI outputs, `hw:`/`plughw:` raw devices). The default
device reports 2ch / 48000 Hz / F32 with buffer range 16..=262144 frames.
Even with only the ALSA host compiled in, the default output already goes
through PipeWire via ALSA's plugin config on this desktop — the ALSA host
is not dead code on PipeWire systems. Per-device errors are real and must
be skipped by callers: devices [10]/[12]/[13] (`surround21/41/50`) returned
`default_output_config ERR … UnsupportedOperation "Device does not support
output"` in run 1. This is partial evidence for the silent-fallback design
(§6): enumeration yields `Result`s per device, several devices are unusable
for output, and the engine must filter, not assume.

### Run 2 — `features = ["pipewire"]`: PASS

Separate copy (`probeA-pipewire/`), same probe source. Build: `Finished dev
profile in 26.52s` (127 crates locked; pulls `pipewire 0.10.1`,
`pipewire-sys`/`libspa-sys` with bindgen — needs libclang + libpipewire-0.3
dev files, both present here). Verbatim (`logs/probeA-pipewire.log`):

```text
ALL_HOSTS=["PipeWire", "ALSA"]
available_hosts=["PipeWire", "ALSA"]
default_host id=PipeWire name=PipeWire
 host PipeWire output_devices count=3
 hostPipeWire out[0] display=default_sink id=pipewire:sink_default description=default_sink
 hostPipeWire out[1] display=default_output id=pipewire:output_default description=default_output
 hostPipeWire out[2] display=Ryzen HD Audio Controller Analog Stereo id=pipewire:alsa_output.pci-0000_05_00.6.analog-stereo description=Ryzen HD Audio Controller Analog Stereo via PCI
 hostPipeWire DEFAULT_OUT default_output_config channels=2 sample_rate=48000 sample_format=F32 buffer_size=Range{min=32,max=2048} stream_config_buffer=Default
BUILD-ONLY device display=default_output id=Ok(DeviceId(PipeWire, "output_default")) format=F32 rate=48000 ch=2 buf=Range { min: 32, max: 2048 }
build_only F32: BUILD OK (dropped without play), callback_samples_so_far=0
RESULT BUILD OK never-played callback_samples=0 (expect 0)
exit:0
```

Findings: `default_host()` switches to PipeWire when the feature is compiled
in (source order in §1). The native PipeWire host presents 3 clean devices
vs ALSA's 28 pseudo/raw devices, reports a tight buffer range
(32..=2048 frames — a real latency-relevant datum, still not a measurement),
and built a paused stream fine. In this run several raw ALSA `hw:` analog
devices returned `DeviceBusy` ("unable to open slave" from dmix) — observed
verbatim in the log; this is consistent with the ALSA-exclusive-access
limitation cpal's own docs flag ("its flexibility is limited as it requires
that each process have exclusive access to the devices", HostTrait docs),
though the probe does not prove the causal chain (PipeWire holding the
device vs enumeration order). The `pulseaudio` cpal feature was **not**
compiled in this probe (headers are present); its build/behaviour is
UNVERIFIED. PipeWire-native costs a bindgen/clang build step that ALSA-only
does not — the ADR keeps ALSA as slice-1 baseline and makes the PipeWire
host an opt-in feature.

## 3. Probe B — symphonia decode (WAV/OGG/FLAC/MP3 + corrupt)

Manifest: `symphonia = { version = "=0.6.1", default-features = false,
features = ["wav","pcm","ogg","vorbis","flac","mp3"] }` — the exact minimal
feature set for the §6.1 baseline, deliberately **without** `opt-simd`
(no rustfft in the resolved lockfile) and without `all`. Test assets were
generated in `/tmp/opencode/audio-probe/assets/` by python3 stdlib
(`wave`+`math`: sine 440 Hz, amp 12000/32767, 0.5 s; mono 22050 Hz s16 =
11025 frames, stereo 44100 Hz s16 = 22050 frames, R channel at half
amplitude) and by ffmpeg **file encoding only** (`.wav` → `.ogg` libvorbis,
`.flac` FLAC, `.mp3` libmp3lame 128k). Build: `Finished … in 1.72s` first
attempt (pure Rust, 20 crates locked).

API shape in 0.6.1 (from registry sources): `symphonia::default::get_probe()`
+ `get_codecs()`, `Probe::probe(&Hint, MediaSourceStream, FormatOptions,
MetadataOptions)`, `FormatReader::default_track(TrackType::Audio)` →
`AudioCodecParameters`, `CodecRegistry::make_audio_decoder(params,
&AudioDecoderOptions::default())`, then `next_packet()` loop with
`decoder.decode(&packet)` → `GenericAudioBufferRef`, converted per packet
with `copy_to_vec_interleaved::<f32>`. Imports moved vs 0.5 memory:
`AudioDecoderOptions` is `core::codecs::audio::…`, `Hint` is
`core::formats::probe::Hint`, `Packet::track_id` is a field — all
compile-proven here.

**Probe bug found and fixed (recorded honestly):** the first run accumulated
with `copy_to_vec_interleaved(&mut all)` directly, but that function
*resizes* the destination to the packet length (`core/src/audio/mod.rs:284`
`fn copy_to_vec_interleaved` — "The vector is resized such that the length …
is the exact number of samples copied"), it does not append. Frame counts
were still exact, but interleaved sample counts/checksums described only the
last packet (`logs/probeB.log`). Fixed by copying to a per-packet temp vec
and `extend`ing; the retained fixed log (`logs/probeB-fixed.log`) is the
evidence quoted below. Any future `decode_*` implementation must use the
temp+extend (or offset-resize) pattern.

### Fixed-run results (RESULT lines; retained log is authoritative)

```text
== sine440_mono_22050.wav ==  (22094 bytes)
 format_id=FormatId(256) short=wave | codec=AudioCodecId(264) rate=22050 ch=1 (FRONT_LEFT) bits=16
 RESULT packets=10 decode_errors=0 frames=11025 interleaved_f32_samples=11025 sample_rate=22050 duration_s=0.500000 checksum=0x0128306e0056a085 first8=[0.000000,0.045776,0.090851,0.134491,0.176056,0.214813,0.250214,0.281677] peak_abs=0.366180
== sine440_stereo_44100.wav ==  (88244 bytes)
 format_id=FormatId(256) short=wave | rate=44100 ch=2 bits=16
 RESULT packets=20 decode_errors=0 frames=22050 interleaved_f32_samples=44100 duration_s=0.500000 checksum=0xcd945397ba649ce5 first8=[0.000000,0.000000,0.022919,0.011444,…] peak_abs=0.366180
== sine440_stereo_44100.ogg ==  (6194 bytes, libvorbis)
 format_id=FormatId(264) short=ogg | codec=AudioCodecId(4096) rate=44100 ch=2
 RESULT packets=23 decode_errors=0 frames=22050 interleaved_f32_samples=44100 duration_s=0.500000 checksum=0x1aed1cf5928b2281 first8=[-0.001535,0.001236,0.021237,0.012422,…] peak_abs=0.371477
== sine440_stereo_44100.flac ==  (20570 bytes)
 format_id=FormatId(265) short=flac | codec=AudioCodecId(8192) rate=44100 ch=2 bits=16
 RESULT packets=6 decode_errors=0 frames=22050 interleaved_f32_samples=44100 sample_rate=44100 duration_s=0.500000 checksum_fnv_quantized=0xcd945397ba649ce5 first8=[0.000000,0.000000,0.022919,0.011444,0.045776,0.022888,0.068451,0.034210] peak_abs=0.366180
== sine440_stereo_44100.mp3 ==  (9239 bytes, libmp3lame 128k)
 format_id=FormatId(262) short=mp3 | codec=AudioCodecId(4102) rate=44100 ch=2
 RESULT packets=21 decode_errors=0 frames=22050 interleaved_f32_samples=44100 duration_s=0.500000 checksum=0x6c5de08d2d17cb84 peak_abs=0.349218
== corrupt.wav ==  (320 bytes of ASCII "not a wav at all"…)
 PROBE ERR Unsupported("core (probe): no suitable format reader found")
PROBE_B DONE
exit:0
```

### 3.1 Checks derived from the retained log (not re-typed)

- WAV stereo and FLAC checksums in `logs/probeB-fixed.log` are **equal**
  (both `0xcd945397ba649ce5` as read back from the log by script after the
  run) — lossless round-trip of the same source samples, the strongest
  available correctness signal for those two paths. OGG/MP3 checksums
  differ and peaks deviate (0.371477 / 0.349218 vs source 0.366180) exactly
  as expected for lossy codecs; frame counts and rates are exact for all
  five valid files, `decode_errors=0`, first samples start at the sine's
  zero crossing for WAV/FLAC.
- Corrupt input (with a `.wav` extension hint) fails cleanly at probe stage
  with `Unsupported("core (probe): no suitable format reader found")` — a
  typed `Err`, no panic, exit 0. A wrong-hint file was not separately
  probed; the `Hint` is documented as a guess that "won't lead the probe
  astray if they're wrong" (probe.rs docs).

## 4. Alternatives evaluated (census + docs.rs; compile NOT probed)

- **rodio 0.23.0** (MIT OR Apache-2.0, MSRV 1.87): docs.rs describes a
  `Source`-trait playback model where rodio "spawns a background thread …
  All the sounds are mixed together by rodio before being sent to the
  operating system", with `DeviceSinkBuilder::open_default_sink()`,
  sequential `Player`, and a `SpatialPlayer` ("simple spatial effect").
  Its default decoder is symphonia (so the MPL question does not go away)
  with alternative MIT/Apache decoders available per format. Rejected as
  the slice-1 backend: it would adopt rodio's thread/mixing/Source model
  wholesale, while spec §8 requires *our* RT-safe mixer with bounded queues
  that is testable deterministically offline (no device) — rodio's model is
  device-first. It remains a candidate for editor-preview playback later.
  Licence match (MIT OR Apache-2.0) is its strongest point.
- **kira 0.12.6** (MIT OR Apache-2.0, no MSRV reported): docs.rs: "backend-
  agnostic library to create expressive audio for games" with `AudioManager`
  (default backend = cpal, `cpal-realtime` features on by default), tweens,
  mixer tracks with effects (e.g. low-pass `FilterBuilder`), a clock system,
  spatial audio support, static/streaming sounds loaded via symphonia, and
  bounded `Capacities` (`ResourceLimitReached`). This is the closest
  full-engine match to §8's noun list — but adopting it means adopting its
  manager/command/thread architecture as the engine's audio core before our
  own bus/snapshot/determinism design exists, and its default feature set
  still pulls symphonia (MPL). Not adopted for slice 1; revisit trigger in
  ADR-0011 (e.g. if editor preview or tweens become the priority, behind
  the same `AudioBackend` facade).
- **firewheel 0.15.0** (MIT OR Apache-2.0, 79k downloads): an audio *graph*
  engine; feature list includes `sampler_node`, `freeverb_node` (reverb),
  `spatial_basic_node`, `svf_node` (filter/EQ), `convolution_node`, delay
  compensation, peak metering, and a `cpal` feature via a separate
  `firewheel-cpal` crate plus RtAudio alternative, decoding via
  `symphonium` wrappers. The node inventory maps well onto §8's later
  buses/EQ/reverb/spatial slices, but at 0.15/pre-1.0 with 79k downloads,
  an unprobed graph/ownership model, multiple glam-version features
  (`glam-29`…`glam-34`), and its own decoder wrapper, it is not a slice-1
  foundation. Deferred with a revisit trigger; **no compile/runtime claim**
  is made for it in this probe.

## 5. docs.rs facts: cpal buffers/hosts, symphonia registry, spatial honesty

Fetched 2026-12-11: `docs.rs/cpal/0.18.2/cpal/` (HTTP 200),
`…/enum.BufferSize.html`, `…/struct.StreamConfig.html`,
`…/traits/trait.HostTrait.html`, `docs.rs/symphonia/0.6.1/symphonia/`
(HTTP 200). Load-bearing facts:

- **cpal is I/O only.** The crate page describes Host/Device/Stream and
  states "Streams are returned in a paused state. Once the stream has been
  started with `Stream::play`, the selected audio device will periodically
  call the data callback" on "a dedicated, high-priority thread" — and for
  blocking-API platforms (ALSA) cpal itself spawns a thread per stream.
  There is **no mixing, DSP, buses, EQ, reverb, compression, occlusion or
  spatial/HRTF anywhere in cpal's item list** (structs/enums/traits are
  config/device/stream/error types only). Spec §8's "spatial sound/HRTF
  where validated" therefore cannot be discharged by cpal; it is engine-side
  DSP on top of the mixer (panning first, HRTF convolution later), entirely
  unimplemented and unmeasured at this point. Rodio's `SpatialPlayer` and
  kira's spatial support and firewheel's `spatial_basic_node` are *their*
  simple spatial models, none probed here.
- **`BufferSize::Default` vs `Fixed(FrameCount)`** (BufferSize docs,
  verbatim consequences): "`BufferSize::Default` uses the host's default
  buffer size, which may be surprisingly large, leading to higher latency.
  If low latency is desired, `BufferSize::Fixed` should be used with a small
  value in accordance with the `SupportedBufferSize` range"; and for Fixed,
  "The host may round to hardware-supported values … The callback size may
  vary between calls … The actual size might be larger or smaller than
  requested", with `SupportedBufferSize::Unknown` meaning no buffer control
  is exposed. Probe A evidence: ALSA default device range 16..=262144,
  PipeWire range 32..=2048 — the *ranges* are host-reported facts; actual
  callback sizes and latency were **not measured** (stream never played).
- **Device changes** (HostTrait docs): `default_output_device()` may return
  `None`; on default-device change "[s]ome backends reroute a stream …
  and `ErrorKind::DeviceChanged` is reported. Other backends report
  `ErrorKind::DeviceNotAvailable` instead, and the caller must rebuild the
  stream." The engine backend must therefore handle both reroute-notify and
  rebuild-on-error, plus stream error callbacks — designed in ADR-0011,
  not runtime-proven here.
- **Symphonia support matrix** (docs.rs §Formats/§Codecs): formats AIFF
  (`aiff`), CAF, ISO/MP4, MKV/WebM, OGG, Wave; codecs AAC-LC, ADPCM, ALAC,
  FLAC, MP1/MP2/MP3, PCM, Vorbis; the `all` feature enables everything;
  SIMD via `opt-simd*` flags. Defaults include OGG/Wave/MKV + FLAC/PCM/
  Vorbis/ADPCM and exclude MP3/AAC/ALAC/MP4/CAF/AIFF. Gapless flags exist
  per format/codec (`AudioDecoderOptions.gapless` default `true`).

## 6. Device absence / silent fallback evidence

This host **has** working output (PipeWire default sink + 28 ALSA devices),
so a true no-device run was **not** performed and cannot be claimed from
probe A. What is evidenced: (a) the API shape — `default_output_device()`
returns `Option`, `output_devices()`/`supported_output_configs()`/
`default_output_config()` return `Result`s with typed `ErrorKind`s, and
probe A already observed per-device `Err` values (`UnsupportedOperation`,
`DeviceBusy`) that a caller must skip; (b) device absence on CI/headless is
addressed by construction in the ADR design (cpal behind an opt-in feature,
offline mixer tests need no device, null sink when no device/config is
usable). A container/no-`/dev/snd` enumeration run is a follow-up probe;
stopping this host's PipeWire to simulate absence was deliberately not done.

## 7. Blocked / not verified

- **Audible playback, callback timing, latency, underruns: NOT MEASURED.**
  Forbidden by probe constraints (build-only). `BufferSize::Fixed` behaviour
  on this host's PipeWire/ALSA and WASAPI/CoreAudio on other OSes are
  documented-API facts only.
- **No-device runtime behaviour: NOT PROBED** (§6). Other OSes (Windows
  WASAPI/ASIO, macOS CoreAudio, Android AAudio, wasm WebAudio/AudioWorklet):
  cpal source hosts exist (feature-gated), none compiled or run here.
- **RT safety of an engine mixer callback: NOT PROBED.** cpal provides the
  callback thread; allocation/locking inside *our* callback is our design
  obligation (ADR-0011 ring design), not a cpal guarantee.
- **MP3/AAC licensing of codecs** beyond crate licences (patent pools etc.)
  is out of scope and unverified; symphonia's MPL-2.0 is the concrete gate.
- **Perf**: no decode/mix benchmarks were run (no mock numbers). Probe B
  feature set excludes `opt-simd`; enabling SIMD (rustfft) is a later probe.
- **kira/rodio/firewheel compile/runtime: NOT PROBED** (§4 is census+docs).
  cpal `pulseaudio` and `jack` features: NOT PROBED. cpal `realtime`/
  `realtime-dbus` (audio_thread_priority): NOT PROBED.
- Reproduction: `cargo run --manifest-path
  /tmp/opencode/audio-probe/probeA-cpal/Cargo.toml` and
  `…/probeA-pipewire/…`, `…/probeB-symphonia/…` (logs retained; rebuild
  needs the ALSA/PipeWire dev packages noted in §2 and ~27 s for the
  PipeWire variant on this host).

## 8. Decision input

See `docs/adr/0011-audio-stack.md` (PROPOSED): cpal behind an own-types
`AudioBackend` facade (Tier-3 `dabi_audio`, slice-1 ALSA baseline with
opt-in PipeWire host), symphonia pinned with the minimal baseline feature
set behind a decode facade (licence decision required), and an own
deterministic pull-based `Mixer` whose offline tests need no device.
