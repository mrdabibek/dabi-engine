# Research — Android terrain probe: terrain pak in APK assets does NOT render (embedded demo only)

Retrieval/host-verification date: **2026-12-12** (host clock
`+0500`). Prior slices: `docs/research/android-target-probe.md`
(G7), `docs/research/android-apk-slice.md` (manual APK +
emulator render of the embedded Box demo). Verification script:
`tools/verify_android_terrain.sh` (new; `tools/build_android_apk.sh`
unchanged). Artifacts (outside the repo):
`/tmp/opencode/android-terrain/`, `/tmp/opencode/android-terrain-verify/`,
screenshot `/tmp/opencode/android_terrain.png`.

## 0. No Android ADR — why this is a research note

`docs/adr/` holds 0001–0015; there is no Android ADR (0015 is the
Apple-platforms ADR, which mentions Android targets only in
passing; 0003/0006 mention Android as explicitly out of scope).
Per the slice brief this probe therefore lands as a research note
here, not as an ADR addendum.

## 1. Preflight (2026-12-12, before any build)

| Check | Result |
|---|---|
| `~/Android/Sdk/emulator/emulator` | present, executable |
| `~/Android/Sdk/platform-tools/adb` | present, executable |
| `emulator -list-avds` | `Medium_Phone_API_37.0` (only AVD) |
| `adb devices` at start | empty — **no emulator already running** (nothing reused, nothing pre-existing to kill) |
| AVD config | `abi.type=x86_64`, image `system-images/android-37.0/google_apis_playstore/x86_64` (API 37, Google Play) |
| SDK pieces | platforms 34/35/36/37.0, NDK `28.2.13676358`, build-tools 36.0.0/36.1.0, JDK 21 |
| Rust targets installed | `aarch64-linux-android`, `x86_64-linux-android` |
| `/dev/kvm`, python PIL | present; PIL 13.0.0 |

## 2. What the existing path actually does (read-only findings)

- `tools/build_android_apk.sh <abi>` (positional ABI, default
  `all`; env `API_LEVEL=28`, `TARGET_SDK=34`, `PROFILE=debug`,
  `OUT_DIR=/tmp/opencode/android-apk`) builds the
  `dabi_runtime` cdylib per ABI and packages **only**
  `lib/<abi>/libdabi_runtime.so` + `libc++_shared.so` +
  `classes.dex`. **No pak/assets are embedded** — by design
  (`docs/research/android-apk-slice.md` §1.3: "no assets are
  packaged in v1").
- `dabi export --target` accepts only `desktop|mobile`. For
  Android the matching cook is `--target mobile` (ASTC 4x4
  textures); the runtime's manifest-guided loader covers
  mobile-guided loads (`load_scene_from_pak_manifest` tests).
- Runtime Android entry `android_main`
  (`crates/dabi_runtime/src/lib.rs:2090-2108`) **unconditionally**
  loads `embedded_demo_scene()` (`lib.rs:2044-2049`,
  `include_bytes!("../../../fixtures/glb/Box.glb")`). There is no
  `AAsset`/asset-manager/`internal_data_path` read anywhere in
  `crates/` (grep: zero hits). `load_scene_from_pak_manifest`
  (`lib.rs:657`) exists and expands pak-carried `TerrainSpec`s,
  but the Android entry never calls it. **The brief's premise
  "runtime Android loads pak manifest-guided" is true of the
  loader function, false of the Android entry point.**
- Launch (per prior slice §4.1, re-confirmed here): package
  `io.dabi.runtime`, activity
  `io.dabi.runtime.DabiNativeActivity` (stub-dex subclass),
  `adb shell am start -n io.dabi.runtime/io.dabi.runtime.DabiNativeActivity`.
  Emulator: `-no-window -no-audio -gpu host -no-snapshot-save`.
  `-gpu swiftshader_indirect` is **not** used (emulator-host
  segfault at SPIR-V validation, prior slice §4, 3/3). Note
  `-no-boot-animation` must **not** be passed: emulator 37.3.10
  rejects it (`unknown option`, reproduced this probe); the
  prior slice's flag set did not include it either.

## 3. Fixture + export + probe (fail-fast, all PASS)

Terrain-only project scaffolded in `/tmp/opencode` (`dabi new`,
then the `scenes/main.dabiscene` JSON replaced with a
terrain-only `SceneFile` envelope mirroring
`tools/build_web.sh`'s terrain fixture: size 32, resolution 32,
**seed 7**, octaves 4, amplitude 4, base_color `[0.4, 0.8, 0.3, 1.0]`).
`dabi export --target mobile` → `assets.dabipak` (948 bytes, 2
entries: scene + export manifest). Probe (v1 pak index layout,
SHA-256 per entry, same pattern as `build_web.sh`):
`terrain_present=True`, scene payload carries the exact
`TerrainSpec` above. **Export preserves terrain on the mobile
target too** — the break is downstream, in Android ingestion.

## 4. APKs built

Pristine (script, x86_64 only — the AVD's native ABI; arm64 not
rebuilt this probe):

| Run | APK | Bytes | sha256 |
|---|---|---|---|
| manual | `/tmp/opencode/android-apk/dabi-runtime-x86_64-debug.apk` | 11,072,039 | `54add9138c850d091a4aa27d74b29a1337ff56c4bb01efc5065ccb52781a9f40` |
| scripted | same path (rebuilt) | 11,072,039 | `921fb17a8aabb046f00beedd2e30e475d872b238821709b22d7bc144cb136322` |

Same size, different sha256 across runs (zip entry timestamps) —
recorded honestly, not a reproducibility claim.

Terrain APKs (pristine copy + `assets/scene.dabipak` appended via
python zipfile, `zipalign -f -p 4`, debug re-sign with
`~/.android/debug.keystore`, `apksigner verify` PASS; zip listing
confirms `assets/scene.dabipak` present):

| Run | APK | Bytes | sha256 |
|---|---|---|---|
| manual | `/tmp/opencode/android-terrain/dabi-terrain-x86_64-debug.apk` | ~11.0M | `dd0bdf95b7c9fe76f2c63e7cbbcb3d84b9ea4ef3f8e33feadc5157efa0a56f83` |
| scripted | `/tmp/opencode/android-terrain-verify/dabi-terrain-x86_64-debug.apk` | 11,076,201 | `b19b8cddc68cc4755c06498de2313e0309bb76ffe626919889c52435dc4d8b77` |

## 5. Emulator run + pixel evidence — FAIL (embedded demo)

Boot: `sys.boot_completed=1` after 53,997 ms emulator-reported
(~60 s wall). `adb install -r` → `Success`; launch →
`Starting: Intent { cmp=io.dabi.runtime/.DabiNativeActivity }`,
pid alive. Backend (logcat `RustStdoutStderr`, verbatim):

```text
dabi_platform: Goldfish GFXStream (NVIDIA GeForce RTX 3070 Laptop GPU) (VirtualGpu) backend=vulkan driver=gfxstream (NVIDIA) surface_compatible=true max_texture_dimension_2d=32768 timestamp_queries=true
```

Decisive logcat line (both manual and scripted runs):

```text
dabi_runtime: android_main embedded demo (meshes=1, source=embedded:Box.glb)
```

The runtime never opened `assets/scene.dabipak`, even though it
was verifiably inside the installed APK.

Screencaps 1080×2400 (settled frames; the very first screencap
can be the black splash window — corners `(0,0,0)`, clear 0% —
so the script polls ≤60 s for a clear-color corner). Clear =
runtime `(63,97,153)` sRGB, tol 8. Pale-green predicate:
`g > r+5 && g >= b && g > 80`. Red fallback predicate:
`r > 120 && r > g+40 && r > b+40`.

| Frame | clear | pale-green (full) | pale-green below status bar | red |
|---|---|---|---|---|
| manual settled | 187,143 px (7.22%) | 1,997 | **0** (all 1,997 px in y∈[0,200)) | 1,905,870 |
| scripted settled | 187,323 px (7.23%) | 1,997 | **0** | 1,906,285 |

Dominant colours are shaded red-cube faces (e.g. `(147,4,27)`,
`(148,6,29)`) over the `(63,97,153)` clear — the embedded Box
demo auto-orbiting in portrait, exactly as in
`android-apk-slice.md` §4.1. **Lesson recorded in the script:**
the ~2k pale-green px live entirely in the top status-bar strip
(emulator icons); a naive full-frame `>1000` green gate
false-passes. The script therefore counts pale-green below the
top `h/12` rows (and prints both numbers).

Screenshot: `/tmp/opencode/android_terrain.png` (scripted run's
settled frame; manual frames in `/tmp/opencode/android-terrain/`).

## 6. Conclusion + limits

- Terrain **export** (mobile) + pak probe: **VERIFIED**.
- Pristine APK build/sign/install/launch/render on the x86_64
  AVD (`-gpu host`, gfxstream Vulkan, RTX 3070 Laptop): re-confirmed.
- **Terrain renders on Android from a packed APK: FAILED.**
  Root cause is not packaging: with the pak physically embedded
  as `assets/scene.dabipak`, `android_main`
  (`crates/dabi_runtime/src/lib.rs:2090-2108`) still loads only
  the compiled-in Box demo (`embedded_demo_scene`,
  `lib.rs:2044-2049`). No asset-reading code exists on Android.
  Fix (crates change, out of this probe's file scope): in
  `android_main`, read `assets/scene.dabipak` via the
  `AndroidApp` asset manager, call
  `load_scene_from_pak_manifest` (`lib.rs:657`), fall back to the
  embedded demo on any failure; and teach
  `tools/build_android_apk.sh` to embed an optional pak asset.
  `tools/verify_android_terrain.sh` is the gate that turns green
  when that lands (it already embeds the pak the same way a
  fixed build script would).
- Tooling: `tools/verify_android_terrain.sh` run end-to-end
  2026-12-12 → exit 1 with the counts above (correct loud FAIL);
  it boots only its own emulator (killed on exit; a pre-existing
  emulator would be reused and never killed), reuses the pristine
  APK via `DABI_ANDROID_APK`/`SKIP_APK_BUILD=1`, and BLOCKED-fails
  (exit 1, message on stderr) if emulator/adb/AVD/PIL are absent.
- Limits: emulator-only (x86_64, API 37, `-gpu host`); **no
  physical ARM device** (arm64 APK not rebuilt or run this
  probe); debug signing only; debug-profile cdylib; no
  touch-input/lifecycle claims. Status: terrain-on-Android
  **BLOCKED** on the `android_main` pak-ingestion change above;
  the verification gate itself is **VERIFIED** (it detects the
  failure precisely, with the status-bar false-positive
  excluded).

## Resolution (same day, lead fix)

Fixed in `crates/dabi_runtime`: `android_main` now loads a
build-time-embedded cooked pak first (`DABI_ANDROID_PAK` env ->
`build.rs` copies bytes to `OUT_DIR/android_pak.bin` ->
`include_bytes!` -> `android_initial_scene_with` ->
`load_scene_from_pak_manifest`), falling back to the embedded Box
demo on empty pak or pak load failure (origin label carries the
error). Host tests pin all three branches. `tools/verify_android_terrain.sh`
now builds the terrain APK through `build_android_apk.sh` with the
env set (no zip surgery/re-sign); pristine builds run with the env
unset.

Re-run (this fix): script exit 0 — logcat
`android_main packed scene (meshes=1, source=<pak>)`, adapter
Goldfish GFXStream / RTX 3070 / vulkan; screenshot 1080x2400:
clear 67.95%, non-clear 32.05%, pale-green below status bar
822,909 px, red 0 -> VERIFY PASS. Terrain APK sha256
b8c2a6237f82c339e1b793a4fed31edcac7cc9ed33b58929f14375fa4a396e22
(11,313,703 B, x86_64 debug). Limits unchanged: emulator-only
(x86_64 AVD, API 37), debug-signed, no physical ARM evidence;
pak is compile-time embedded (rebuild to change content), not
runtime-loaded from APK assets.
