# Research — Android APK slice: first real build + emulator run attempt (Phase 6, Agent G8)

Retrieval/host-verification date: **2026-12-11** (host clock
`+0500`). Prior probe: `docs/research/android-target-probe.md` (G7).
Artifacts (outside the repo): `/tmp/opencode/android-apk/`
(`dabi-runtime-arm64-v8a-debug.apk`, `dabi-runtime-x86_64-debug.apk`,
staging dirs, build/emulator logs). Re-runnable packaging script:
`tools/build_android_apk.sh` (see §5). No APK/binary is committed to
the repo (`dist/` and `/target-android/` added to `.gitignore`).

Scope anchors: spec §11 "Android ARM64 (APK/AAB) … Android needs
SDK/NDK/JDK/signing … Do not bypass or fake them"; G7 probe §8
recommended order (runtime entry → manual APK → device evidence).
This slice implements G7 steps 1–4 at smoke level: real event-loop
entry, real manual-APK packaging, real install/launch/render runs
on the only emulator this host has (x86_64). Headline outcome:
**the embedded Box demo renders on the emulator** (screencap pixel
evidence, §4.1) with `-gpu host`; with `-gpu swiftshader_indirect`
the emulator host process segfaults at first SPIR-V pipeline
validation (3/3 launches, §4) — that mode stays BLOCKED, and
real-ARM-hardware evidence is still outstanding. Both modes are
recorded verbatim; neither is hidden.

## 1. What was wired (code)

### 1.1 winit Android feature (target-scoped, desktop untouched)

Verified against the local registry source of winit 0.30.13
(`~/.cargo/registry/src/*/winit-0.30.13/Cargo.toml:71-72`):
`android-native-activity = ["android-activity/native-activity"]`
and `android-game-activity` likewise. NativeActivity was chosen
(G7 §5/§8 recommendation): built into Android, needs no Java/Kotlin
compile chain beyond the stub dex in §3, no AndroidX/Maven fetch.

`crates/dabi_platform/Cargo.toml` gains:

```toml
[target.'cfg(target_os = "android")'.dependencies]
winit = { workspace = true, features = ["android-native-activity"] }
```

(native-activity — not the game-activity feature G7 probed on the
CLI — because probe 6 in G7 linked the native backend and it needs
no Java side at all.) Cargo feature unification enables it only
for Android targets; the desktop host build is byte-unaffected
(verified §6: desktop tests/clippy/fmt green, `cargo check
-p dabi_platform --examples` and `-p asset_gallery` pass).

`Cargo.lock` diff for this slice: **0 entries from the feature
change** (android-activity 0.6.1 was already locked as winit's
Android dep). The lock file's actual diff is `+2` lines
(`dabi_ecs`, `dabi_physics` added to one package's dep list) from a
parallel agent's `dabi_editor/Cargo.toml` change picked up when
cargo rewrote the lock — not from this slice.

### 1.2 Platform: Android event-loop runner (additive)

`dabi_platform`'s `WindowedApp`/`run_windowed_full` hardcoded
`EventLoop::new()`, which cannot work on Android (winit 0.30.13
`src/platform/android.rs`: the loop must be built from the
`AndroidApp` delivered to `android_main` via
`EventLoopBuilderExtAndroid::with_android_app`). Minimal additive
refactor:

- extracted `run_windowed_on_loop(event_loop, …)` — the shared
  tail (run_app, stashed-error precedence) used by both paths;
- `run_windowed_full` now builds `EventLoop::new()` and delegates;
- new `#[cfg(target_os = "android")] pub fn
  run_windowed_full_android(app: AndroidApp, title, draw, events,
  exit_flag)` builds the loop with
  `EventLoop::builder().with_android_app(app).build()` and
  delegates to the same tail. Desktop behaviour unchanged.

### 1.3 Runtime: shared player loop + `android_main` entry

The windowed draw/events closures previously lived only in the
desktop binary (`crates/dabi_runtime/src/main.rs`). They moved
into the library (`player_callbacks` in `src/lib.rs`, boxed
`BoxedDraw`/`BoxedEvents`) so both hosts run byte-identical
closures; only the hosting runner differs:

- desktop: `pub fn run_windowed_loaded_scene(loaded, title, clip)`
  → `dabi_platform::run_windowed_full` (binary `main.rs` is now a
  thin arg-parse + load + delegate wrapper; `window_title` and
  arg parsing stay there, unit-tested as before);
- Android: `pub fn run_android_loaded_scene(app, loaded, title,
  clip)` → `run_windowed_full_android`, with **auto-orbit on**
  (`auto_orbit_advance`, 0.5 rad/s yaw via the existing
  `apply_drag` wrap/clamp) because there is no keyboard on device
  and the demo scene has no clips — the cube visibly rotates
  instead of sitting static. Desktop passes `auto_orbit = false`
  (behaviour unchanged). Auto-orbit also forces busy-repaint.

Scene loading for Android (no assets are packaged in v1):
`pub fn load_scene_from_glb_bytes(bytes, source_hint)` — the `.glb`
branch of `load_scene_any` factored out (identical semantics:
mesh 0, material base color, `"no meshes"`), unit-tested on
desktop with the exact embedded bytes. Android-only
`embedded_demo_scene()` compiles in the repo's
`fixtures/glb/Box.glb` via
`include_bytes!("../../../fixtures/glb/Box.glb")` and loads it
through that function. **This is a labelled boot-smoke scene**
(log line + window title "Dabi Runtime (embedded Box demo)"), not
shipped content and not a fake feature: the APK's job in this
slice is "boots and renders the real runtime loop".

Entry point (pattern read from winit 0.30.13 `src/platform/android.rs`
and android-activity 0.6.1 `src/lib.rs:185-196`):

```rust
#[cfg(target_os = "android")]
#[allow(unsafe_code)]               // narrow, see below
#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn android_main(app: AndroidApp) { … }
```

Cargo: `[lib] crate-type = ["cdylib", "rlib"]`, library name kept
as `dabi_runtime` (→ `libdabi_runtime.so`). winit's docs suggest
naming the lib `main`, but that would rename the crate for every
desktop consumer (the binary imports it as `dabi_runtime`); the
APK manifest's `android.app.lib_name` meta-data is the mechanism
that tells NativeActivity which `.so` to load, so the name is
free — `lib_name = "dabi_runtime"` is declared in the manifest
(§3). `rlib` keeps desktop tests/binary working unchanged.

**Unsafe-lint deviation (documented, narrow):** edition 2024 made
`#[no_mangle]` an *unsafe attribute*; the workspace lint
`unsafe_code = "forbid"` (passed on the command line by Cargo's
lint table) rejects even an item-level `#[allow(unsafe_code)]`
(E0453, observed). `crates/dabi_runtime/Cargo.toml` therefore
spells out the workspace lint table with the single change
`unsafe_code = "deny"` (everything else byte-identical to the
workspace table; a comment says to re-sync on workspace changes),
and the `android_main` item carries the only `allow`, with a
`// SAFETY:` note: exporting this symbol is the contract with the
android-activity glue linked into the cdylib; the function body
is safe Rust (takes the glue-owned `AndroidApp` by value); the
accepted risk is the duplicate-symbol one the lint names.
`improper_ctypes_definitions` is allowed on the same item because
the glue defines that exact signature. No other unsafe code was
added; the crate still errors on any other unsafe construct.

## 2. Build matrix (verbatim outcomes)

Host: SDK `~/Android/Sdk` (platforms 34–37.0, build-tools
36.0.0/36.1.0, NDK 28.2.13676358), JDK 21.0.13.1, rustc 1.100.1.
`x86_64-linux-android` rust target installed via
`rustup target add` (authorized; `aarch64-linux-android` was
already installed by G7). Build env per G7 §3–§4 (no
`.cargo/config.toml` committed — absolute home paths in repo
config would be brittle; the script exports per-invocation env
instead, §5):

| Step | Result |
|---|---|
| `aarch64-linux-android` cdylib build (API 28 clang) | **PASS** — `libdabi_runtime.so` ELF64 AArch64 DYN; `llvm-nm -D` exports `android_main` + `ANativeActivity_onCreate`; NEEDED `libdl/libandroid/liblog/libm/libc` (no `libc++_shared` NEEDED from this dep set — ufbx is C, android-activity native backend is C; the script still ships `libc++_shared.so` next to it, harmless) |
| `x86_64-linux-android` cdylib build (API 28 clang) | **PASS** — same checks |
| APK packaging both ABIs (aapt2 → zip → zipalign → apksigner) | **PASS** both (details §3) |
| `apksigner verify --verbose` | **PASS** both: `Verifies`, v3 scheme true, 1 signer (debug key) |
| Desktop regression (tests + clippy + fmt) | **PASS** (§6) |

APK sizes/sha256 (debug profile, `.so` stripped copy via
`llvm-strip --strip-unneeded`; build-tree originals keep symbols):

- `dabi-runtime-arm64-v8a-debug.apk` — 6,836,781 bytes,
  sha256 `828c5f633dbbd9a61aebc0b4775425bfd714de41289d89f5f03b4d34250b337f`
- `dabi-runtime-x86_64-debug.apk` — 7,410,215 bytes,
  sha256 `50db0fe20268c058402595f679f0385a86188f1247f8220b28a9428008e2a4b2`

These are debug-profile smoke artifacts, not size/performance
claims. `aapt2 dump badging`: `package: name='io.dabi.runtime'
versionCode='1' versionName='0.1.0'`, `minSdkVersion:'28'`,
`targetSdkVersion:'34'`, launchable-activity
`io.dabi.runtime.DabiNativeActivity`.

## 3. APK packaging (manual aapt2 path — no gradle on this host)

`tools/build_android_apk.sh` per ABI: manifest (package
`io.dabi.runtime`, `minSdkVersion` = API_LEVEL default 28,
`targetSdkVersion` 34 from the installed `android-34/android.jar`,
`extractNativeLibs="true"`, launcher activity = the stub below) →
`aapt2 link` → add `lib/<abi>/libdabi_runtime.so` +
`libc++_shared.so` + `classes.dex` (python3 zipfile; host has no
`zip`) → `zipalign -f -p 4` → `apksigner sign` with
`~/.android/debug.keystore` (pass `android`) → `apksigner verify`.

**Dex-less APKs are rejected by the modern package scanner** —
first attempt on the API 37 emulator failed identically for both
APKs *before* any ABI check:

```text
Failure [INSTALL_FAILED_INVALID_APK: Scanning Failed.: Package
/data/app/vmdl…/base.apk code is missing]
```

Fix shipped in the script: compile a stub
`io.dabi.runtime.DabiNativeActivity extends android.app.NativeActivity`
(empty class; `javac --release 8 -cp android.jar`, then
`d8 --min-api 28`) and declare it as the launch activity. The dex
(648 bytes) carries no behaviour — the android-activity glue in
`libdabi_runtime.so` drives everything — but its presence
satisfies the scanner's code requirement. After this change both
APKs install (`adb install` → `Success`; see §4 for the
incremental-install ABI caveat).

## 4. Emulator run (x86_64 AVD `Medium_Phone_API_37.0`, API 37)

Host facts: `/dev/kvm` present (crw-rw-rw), emulator 37.3.10.0,
system image `google_apis_playstore/x86_64`, adb from
`platform-tools`. Boot (headless, `-no-window -no-audio
-no-snapshot`): `sys.boot_completed=1` after ~40–50 s
(`Boot completed in 39404 ms` / `44142 ms` in emulator logs).

Install/ABI record (honest, including the incremental quirk):

- arm64 APK on the x86_64 AVD, first attempt: incremental
  `adb install -r` reported `Success`, but `dumpsys package`
  showed the installed package remained `primaryCpuAbi=x86_64`
  (extracted libs under `lib/x86_64/`) — incremental install with
  equal versionCode silently kept the previous x86_64 install.
  Clean streamed re-test in the final run (§4.1): after
  `adb uninstall`, `adb install --no-incremental
  dabi-runtime-arm64-v8a-debug.apk` → `Success`,
  `primaryCpuAbi=arm64-v8a`, and the app **launches and renders
  under the emulator's ARM translation** (`nativeloader: Load
  …/lib/arm64/libdabi_runtime.so: ok`, logcat below). So there is
  no `INSTALL_FAILED_NO_MATCHING_ABIS` on this image — this AVD
  translates ARM64. That is emulator-translation evidence only;
  it says nothing about real ARM hardware (translation can hide
  ABI/perf issues), and the x86_64 build remains the native-ABI
  run.
- x86_64 APK: installs and launches (below).

Launch record (reproducible, three launches across two sessions):

1. `adb shell am start -n io.dabi.runtime/io.dabi.runtime.DabiNativeActivity`
   → `Starting: Intent { cmp=io.dabi.runtime/.DabiNativeActivity }`
2. Emulator log then shows the guest app reaching wgpu device
   creation on the virtual Vulkan device:
   `Created VkInstance:… for application:'wgpu' engine:'wgpu-hal'.`
   `Created VkDevice:… ASTC emulation:on …`
3. Immediately after, the host-side gfxstream/SwiftShader Vulkan
   validator rejects the first pipeline shader:
   `SPIR-V ERROR: 0:0 Invalid source language operand: 10`
   (10 = WGSL in SPIR-V `SourceLanguage`; naga tags its WGSL→SPIR-V
   output as such) — WARNING repeated, then the **emulator host
   process segfaults** (`Segmentation fault (core dumped)`,
   exit 139), `adb` goes offline mid-`pidof`/screencap
   (`error: closed`, screencap file 0 bytes). No `pidof` result
   and no screenshot were ever obtained; logcat was not retrievable
   after host death in these attempts (device gone).

Interpretation, bounded by evidence: the APK installs, the
activity starts, `android_main` runs far enough to create a wgpu
Vulkan instance+device (so entry/glue/linking all work on the
emulator), and the failure is at first shader-pipeline creation
inside the emulator's gfxstream SwiftShader Vulkan path — the
same SPIR-V the desktop NVIDIA Vulkan driver accepts (desktop
headless smoke renders Box through this code path on this host).
Whether this is a gfxstream validator bug, a SwiftShader
indirect-mode limitation, or a real wgpu-30 SPIR-V emission issue
that stricter drivers reject is **not** distinguished by this
slice. Status for `-gpu swiftshader_indirect`: on-emulator
render = **BLOCKED** (emulator host crash at pipeline creation,
3/3 launches across two sessions);
install+launch+device-creation = **VERIFIED** up to that point.

### 4.1 Final run — `-gpu host` (RTX 3070 Laptop, gfxstream host Vulkan): RENDERS, both ABIs

One more emulator mode was tried (deviation from the task's
`swiftshader_indirect` flag, recorded): `-gpu host`, headless,
same AVD. `Boot completed in 14745 ms`. Clean streamed install of
the x86_64 APK (`adb uninstall` → `Success`; `adb install
--no-incremental` → `Success`, `primaryCpuAbi=x86_64`), launch,
and then:

- `pidof io.dabi.runtime` → `3478` (alive at +15 s and +20 s);
- logcat: `ActivityTaskManager: Displayed
  io.dabi.runtime/.DabiNativeActivity … +106ms`, and our own
  stderr reaching logcat as `RustStdoutStderr: dabi_platform:
  Goldfish GFXStream (NVIDIA GeForce RTX 3070 Laptop GPU)
  (VirtualGpu) backend=vulkan driver=gfxstream (NVIDIA)
  surface_compatible=true max_texture_dimension_2d=32768
  timestamp_queries=true`. No FATAL/AndroidRuntime crash lines.
  Emulator log: VkInstance/VkDevice created, **no SPIR-V error**.
- Screencaps (`adb exec-out screencap -p`, 1080×2400, 25–27 KB
  PNGs) at t+15 s and t+20 s, analysed with ffmpeg→PPM +
  `/tmp/opencode/android-apk/analyze.py` (stdlib counter):

  ```text
  frame A (t+15s): distinct_colors=280
    dominant_rgb=(124, 0, 0) 2530891 px (97.64%)   <- shaded cube face
    rgb=(63, 97, 153) 52988 px                     <- dabi_render clear color
    non_dominant_pixels=61109 (2.36%)
  frame B (t+20s): distinct_colors=271
    dominant_rgb=(124, 0, 0) 1995449 px (76.98%)
    rgb=(136, 0, 0) 343085 px, rgb=(200, 0, 0) 46369 px  <- other faces
    rgb=(63, 97, 153) 199192 px
    non_dominant_pixels=596551 (23.02%)
  frame-diff A-vs-B: 637015 of 2592000 px (24.58%)
  ```

  i.e. the red Box (material baseColor 0.8,0,0 under the renderer's
  lighting) fills most of the portrait frame over the exact
  `[63,97,153]` clear color, and 24.6% of pixels change in 5 s —
  the Android auto-orbit (0.5 rad/s ⇒ ~2.5 rad between frames)
  visibly rotating the cube. Small white/green counts are
  emulator status-bar icons.

- arm64 APK under translation (same emulator): cleaned, streamed
  install `Success` (`primaryCpuAbi=arm64-v8a`), launch →
  logcat `nativeloader: Load …/lib/arm64/libdabi_runtime.so: ok`,
  `RustStdoutStderr: dabi_runtime: android_main embedded demo
  (meshes=1, source=embedded:Box.glb)`, same adapter line,
  `Displayed … +552ms`, pid alive; screencap 1080×2400,
  451 distinct colors, dominant `(124,0,0)` 62.86% +
  `(136,0,0)`/`(200,0,0)` faces + `(63,97,153)` clear 129,489 px
  — the cube rendering under ARM translation. (Emulator then
  killed via `adb emu kill`.)

Status after §4.1: on-emulator render with `-gpu host` =
**VERIFIED** (both ABIs; x86_64 native, arm64 via translation);
`-gpu swiftshader_indirect` render = **BLOCKED** (host segfault
at SPIR-V validation, §4). Neither is real-hardware evidence:
a physical ARM64 device run remains the next proof step.

## 5. Script usage

```sh
tools/build_android_apk.sh [arm64|x86_64|all]     # default: all
# env: ANDROID_SDK_HOME or ANDROID_HOME (~/Android/Sdk),
# ANDROID_NDK_HOME (newest dir under <sdk>/ndk), API_LEVEL (28),
# TARGET_SDK (34), PROFILE (debug),
# OUT_DIR (/tmp/opencode/android-apk — artifacts stay out of the
# repo tree), KEYSTORE (~/.android/debug.keystore, created with
# keytool if missing), KEYSTORE_PASS (android)
OUT_DIR=/tmp/opencode/android-apk tools/build_android_apk.sh all
```

Prereqs it checks (fails loud, no silent wrong-arch): NDK clang
wrappers for the chosen API, `android-<TARGET_SDK>/android.jar`,
build-tools (`aapt2`/`zipalign`/`d8`/`apksigner`), `javac`/
`python3`. The debug keystore is created via `keytool` if missing
and a missing rust target is installed via `rustup target add`
(both added in the retry pass, 2026-12-11). Per ABI it exports
`CC_/CXX_/AR_<triple>` + `CARGO_TARGET_<TRIPLE>_LINKER` (the
per-invocation equivalent of a `.cargo/config.toml` linker entry —
deliberately no absolute-path config committed to the repo),
builds `dabi_runtime --lib` only, strips a copy of the `.so`,
copies `libc++_shared.so` from the NDK sysroot, generates the
manifest + stub dex, then aapt2 → zip → zipalign → sign → verify,
printing size + sha256 per APK.

## 6. Desktop regression evidence

After all edits (workspace root, `--locked`):

- `cargo test -p dabi_runtime -p dabi_platform`: **31 passed, 0
  failed** (platform lib 7 + headless_probe 1; runtime lib 18 —
  includes new `load_scene_from_glb_bytes` (embedded-bytes) and
  `auto_orbit_advance` tests, aspect-ratio test moved here from
  the binary — binary 5 (aspect test moved, count net +2 in lib).
- `cargo clippy -p dabi_runtime -p dabi_platform --all-targets
  -- -D warnings`: clean. (`cargo fmt --all -- --check`: clean.)
- `cargo check -p dabi_platform --examples` (gpu_probe) and
  `cargo check -p asset_gallery`: pass (desktop host unaffected by
  the target-scoped feature).
- Android-target type/link proof is stronger than `cargo check`:
  the script's full cdylib builds for both ABIs (§2).

## 7. Status labels + remaining blockers

- `aarch64` + `x86_64` Android cdylib builds (real link, exported
  `android_main`) — **VERIFIED**.
- Manual APK packaging/sign/verify (both ABIs, debug key) —
  **VERIFIED** (`apksigner verify` output in build logs).
- Install on x86_64 AVD (incl. dex-scanner fix) — **VERIFIED**;
  launch reaches wgpu Vulkan device creation — **VERIFIED**.
- Rendered frame on emulator — **VERIFIED with `-gpu host`**
  (screencap pixel evidence §4.1: shaded red cube over
  `[63,97,153]` clear, 24.58% frame-diff over 5 s of auto-orbit;
  both ABIs, arm64 via emulator translation). With
  `-gpu swiftshader_indirect` — **BLOCKED**: emulator host
  segfaults (139) at first SPIR-V pipeline validation, 3/3
  launches (§4). Screencap analyser:
  `/tmp/opencode/android-apk/analyze.py`.
- Real ARM64 device run (incl. ASTC upload proof) — **BLOCKED**
  (no device on this host; unchanged from G7 — emulator
  translation/*host*-GPU evidence does not substitute).
- Release signing / AAB (bundletool) — **BLOCKED** on user-held
  upload key + absent bundletool (unchanged from G7 §7).
- Packaged assets in APK (scene files beyond the embedded smoke
  GLB), touch orbit input on Android, lifecycle
  suspend/resume surface recreation — **PLANNED** (not attempted;
  `WindowedApp::resumed` creates the surface once, which suits a
  single continuous activity instance but is not a lifecycle
  story). Suggested `PROGRESS.md` ledger lines for the lead:
  "Android cdylib entry + manual APK (both ABIs) VERIFIED
  build/sign/install/emulator-render (-gpu host; swiftshader_indirect
  BLOCKED, host segfault at SPIR-V validation 3/3); next: real
  ARM64 device run + ASTC proof."

Logs/artifacts retained under `/tmp/opencode/android-apk/`
(build-all.log, emulator*.log, staging trees, APKs + `.idsig`,
screencaps `screen-host*.png`/`screen-arm64emu.png` + PPMs +
`analyze.py`).
