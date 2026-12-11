# Research — Android ARM64 target feasibility probe (Phase 6 de-risk, Agent G7)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: versions/behaviors below are only what was actually run or fetched on
that date — host commands (verbatim logs in
`/tmp/opencode/android-probe/logs/`), the locally installed NDK/build-tools,
the crates.io API for `cargo-ndk`, its GitHub README, and the docs.rs winit
0.30.13 Android platform page. Scratch link-probe crate:
`/tmp/opencode/android-probe/linkprobe/` (sources + logs kept, its `target/`
deleted afterwards). **No workspace code was changed by this probe**;
`Cargo.lock` verified unmodified after every probe (`git status` clean for
it throughout; the only dirty files in the tree during the probe were
`crates/dabi_editor/*` edits by parallel agents, not this probe).
The rustup target install (probe 1) modified the toolchain, not the workspace.

Scope anchors (read before probing):

- Spec §11 line 374: "Android ARM64 (APK/AAB) … Android needs
  SDK/NDK/JDK/signing … Do not bypass or fake them" and line 378:
  "`doctor` reports missing prerequisites with remediation"; one-click
  export is an orchestrated workflow "chosen after prerequisites and
  required user signing/auth configuration", not universal cross-compilation.
- `PROGRESS.md` Android discovery (lead, 2026-12-11): `~/Android/Sdk`
  platforms 34–37, build-tools 36/37, NDK 28.2.13676358, JDK 21;
  `dabi doctor` only probes env vars (documented contract); Rust
  `aarch64-linux-android` target NOT installed.
- `crates/dabi_cli/src/lib.rs:341-389` (`android_check`/`check_android_sdk`):
  the android doctor check is **env-only** — `ok` iff `ANDROID_HOME` or
  `ANDROID_SDK_ROOT` is set and points at an existing directory, else
  `warn` with remediation "install the Android SDK and set ANDROID_HOME".
  It does not probe `~/Android/Sdk`, the NDK, JDK, rust targets, or devices.
- Tier DAG (`ARCHITECTURE.md`/ADR-0001): no `dabi_runtime` crate exists yet;
  `dabi_platform` (Tier 1) holds wgpu 30.0.2 + winit 0.30.13 behind an
  `ApplicationHandler` windowed runner (`run_windowed_full`, lib.rs:674).
  There is no `android_main` entry point anywhere in the workspace.
  ROADMAP Phase 6 row: "CLI, runtime player, target cooking, platform
  profiles, Android/web/desktop builds … Real artifacts/launches per
  available target" — PLANNED.

**Verdict: GO for a Phase-6 Android *compile+link* slice; APK packaging and
on-device evidence remain BLOCKED on packaging work + a real ARM64 device.**
Every probed engine crate type-checks for `aarch64-linux-android` today,
and a scratch cdylib that calls into `dabi_script` (Luau C++),
`dabi_physics` (Rapier), `dabi_import` (ufbx C), `dabi_assets`, and
`dabi_platform` (wgpu/winit/android-activity) **links** into a genuine
ARM64 `libdabi_probe.so` for Android 28 — provided three conditions the
workspace does not yet encode: (1) the Rust target installed, (2) NDK
`CC_`/`CXX_`/`AR_` env for the two `cc`-driven C/C++ dependencies
(mlua-sys/Luau, ufbx) and android-activity's GameActivity C++, and
(3) a winit Android-activity feature (`android-game-activity` or
`android-native-activity`) enabled for the android target, plus the NDK
clang as rustc's linker. All three are exactly what `cargo-ndk` automates
(§6). The biggest remaining blocker for an APK is not compilation — it is
the missing runtime entry + APK packaging path (no gradle, no
`sdkmanager`, no manifest/`libdabi…so` layout, no runtime crate) and, for
*release* artifacts, a user-held signing key that does not exist yet.

## 1. Host verification (verbatim, 2026-12-11T13:48+05:00)

Full log: `/tmp/opencode/android-probe/logs/host-verify.log`.

| Item | Observed |
|---|---|
| `ANDROID_HOME`, `ANDROID_SDK_ROOT` | both **unset** (as expected) |
| `~/Android/Sdk/platforms` | `android-34`, `android-35`, `android-36`, `android-37.0` |
| `~/Android/Sdk/build-tools` | `36.0.0`, `36.1.0` (36.1.0 contains `aapt`, `aapt2`, `d8`, `zipalign`, `apksigner`) |
| `~/Android/Sdk/ndk` | `28.2.13676358` only |
| NDK clang wrappers | `…/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android{21..35}-clang{,++}` (no suffix-less `aarch64-linux-android-clang`); also `llvm-ar`, `llvm-ranlib`, plain `clang`/`clang++` |
| `sdkmanager` | **absent** — no `cmdline-tools/` dir, not on PATH |
| JDK | `openjdk 21.0.13.1` Temurin (`java`/`javac` 21.0.13.1 on PATH via `~/.local/bin`) |
| rust targets installed (before) | `wasm32-unknown-unknown`, `x86_64-unknown-linux-gnu` only |
| rustc | `1.100.1 (20ddd0171 2026-11-25)`, host `x86_64-unknown-linux-gnu` |
| `adb` | not on PATH; `~/Android/Sdk/platform-tools/adb devices` → `List of devices attached` (**empty**) |
| Emulator | binaries present + ONE AVD `Medium_Phone_API_37.0`, system image `android-37.0/google_apis_playstore/x86_64` (`abi.type=x86_64`) |
| Keystores | `~/.android/debug.keystore` **exists** (2618 B, Dec 2); no `*.keystore`/`*.jks` in the repo |
| `gradle` | not on PATH; no wrapper in repo |

Two consequences recorded honestly: the x86_64-only AVD cannot install an
`arm64-v8a`-only APK and cannot exercise ASTC (SwiftShader-class GL on
x86_64 has no ASTC texture path), so **ASTC GPU-upload verification stays
BLOCKED** needing a real ARM64 device (`PROGRESS.md` Phase 3 ASTC cook is
VERIFIED cook-side only). And with no `sdkmanager`/`gradle`, additional SDK
packages or a Gradle build cannot be fetched by the usual route today;
the manual build-tools path (§7) needs neither.

## 2. Probe 1 — install the Rust target (authorized)

`rustup target add aarch64-linux-android`: **exit 0, 15 s**,
`rust-std` component download only; installed size
`du -sh …/lib/rustlib/aarch64-linux-android` = **146M** (stable toolchain,
which `rust-toolchain.toml` pins as channel `stable`).
`rustup target list --installed` after:
`aarch64-linux-android`, `wasm32-unknown-unknown`, `x86_64-unknown-linux-gnu`.
Log: `logs/probe1-rustup.log`. Reversible via `rustup target remove`.

## 3. Probes 2–5 — `cargo check` matrix (aarch64-linux-android unless stated)

All runs from the workspace root with a 600 s shell timeout; default
(no `--locked`) resolution — `Cargo.lock` stayed unmodified (verified after
each probe). First errors verbatim (truncated); full logs cited.

| # | Crate(s) | Config | Result | Evidence / first error |
|---|---|---|---|---|
| 2 | `dabi_core`, `dabi_math`, `dabi_ecs` | plain `ANDROID_HOME=… cargo check --target aarch64-linux-android` | **PASS** (exit 0, 5 s) | `Checking dabi_ecs/dabi_core/dabi_math … Finished dev profile` (`logs/probe2-leaf.log`) |
| 3a | `dabi_physics`, `dabi_script`, `dabi_assets`, `dabi_import` | plain (no CC env) | **FAIL** (exit 101, 7 s) at the two `cc` build scripts | `error occurred in cc-rs: failed to find tool "aarch64-linux-android-clang": No such file or directory` (ufbx 0.11.7) and `… "aarch64-linux-android-clang++": …` (mlua-sys 0.14.0) — see below |
| 3b | same four | + `CC_aarch64_linux_android=…/aarch64-linux-android28-clang`, `CXX_…=…28-clang++`, `AR_…=llvm-ar` (NDK 28.2 paths verified by `ls` first) | **PASS** (exit 0, 21 s) | `Checking rapier3d/parry3d … dabi_physics`, `Checking mlua … dabi_script`, `Checking dabi_import`, `dabi_assets` (in 3a, `dabi_assets` and the rapier/parry deps already showed `Checking` lines before the build-script failures; no Rust error in any of the four in either run) |
| 4 | `dabi_platform` | plain | **FAIL** (exit 101, 15 s) in `android-activity 0.6.1` | `error[E0583]: file not found for module 'activity_impl'` + `error: Either "game-activity" or "native-activity" must be enabled as features …` (`logs/probe4-platform.log`) |
| 4b | `dabi_platform` | `--features winit/android-game-activity`, no CC env | **FAIL** (exit 101, ~0 s to first error) | `android-activity` build script: `failed to find tool "aarch64-linux-android-clang++"` (`logs/probe4b-platform-gameactivity.log`) |
| 4c | `dabi_platform` | game-activity feature + NDK CC/CXX/AR env (as 3b) | **PASS** (exit 0, 20 s) | `Compiling android-activity, winit … Checking wgpu … dabi_platform … Finished` (`logs/probe4c-platform-gameactivity-ndkcc.log`) |
| 5 | `dabi_ecs`, `dabi_core` (wasm32) | plain `cargo check --target wasm32-unknown-unknown` | **PASS** (exit 0, 1 s, cached) | `Checking dabi_core/dabi_ecs … Finished` (`logs/probe5-wasm.log`) |

Probe 3a first-error detail (verbatim core lines,
`logs/probe3a-combined-noenv.log`):

```text
warning: ufbx@0.11.7: Compiler family detection failed due to error: ToolNotFound: failed to find tool "aarch64-linux-android-clang": No such file or directory (os error 2)
error: failed to run custom build command for `ufbx v0.11.7`
  --- stderr
  error occurred in cc-rs: failed to find tool "aarch64-linux-android-clang": No such file or directory (os error 2)
warning: mlua-sys@0.14.0: Compiler family detection failed due to error: ToolNotFound: failed to find tool "aarch64-linux-android-clang++": No such file or directory (os error 2)
error: failed to run custom build command for `mlua-sys v0.14.0`
  --- stderr
  error occurred in cc-rs: failed to find tool "aarch64-linux-android-clang++": No such file or directory (os error 2)
```

Root cause: `cc` defaults to a suffix-less `aarch64-linux-android-clang`
for this target, but the NDK ships only API-suffixed wrappers
(`aarch64-linux-android28-clang` etc., §1). It does **not** fall back to
host gcc — so the no-env failure is a clean "tool not found", not a silent
wrong-arch build. The build-script stdout also confirms `cc` reads both
`CC_aarch64-linux-android` and `CC_aarch64_linux_android` (and `TARGET_CC`),
so the underscore env used in 3b is a supported spelling.

Probe 4 first-error detail (verbatim core lines,
`logs/probe4-platform.log`):

```text
error[E0583]: file not found for module `activity_impl`
   --> …/android-activity-0.6.1/src/lib.rs:381:1
error: Either "game-activity" or "native-activity" must be enabled as features
       If you have set one of these features then this error indicates that Cargo is trying to
       link together multiple implementations of android-activity (with incompatible versions)…
error[E0425]: cannot find type `PointerImpl` in this scope
error: could not compile `android-activity` (lib) due to 6 previous errors
```

Root cause (verified in the registry manifests): winit 0.30.13 depends on
`android-activity 0.6` for `cfg(target_os = "android")` unconditionally,
but neither backend feature is in winit's `default` set
(`default = [rwh_06, x11, wayland, …]`); `android-game-activity` /
`android-native-activity` are opt-in features forwarding to
`android-activity/game-activity` resp. `/native-activity`
(`winit-0.30.13/Cargo.toml:70-72,411-412`). `dabi_platform` enables neither,
so on Android the glue crate compiles with no backend and
`compile_error!`s. Probe 4c proves the fix is feature-only at check level:
`--features winit/android-game-activity` (CLI feature unification, **no
workspace file changed**) + NDK CXX env ⇒ PASS. Note the desktop host
check is unaffected either way in 4c's config because the feature was
passed only on the command line; baking it into `dabi_platform`'s manifest
is a Phase-6 slice decision (§8), not done here.

Per-crate summary for aarch64-linux-android, **as the workspace stands
today**: `dabi_core`/`dabi_math`/`dabi_ecs`/`dabi_assets` PASS plain;
`dabi_physics` (pure-Rust Rapier 0.36.1) PASS in the 3b configuration
(its deps were already `Checking` clean in 3a; the 3a failure was solely
the ufbx/mlua-sys build scripts); `dabi_import` (ufbx C) and
`dabi_script` (mlua/Luau C++) PASS only with NDK `CC_`/`CXX_`/`AR_` env;
`dabi_platform` FAILS plain and PASSes only with an activity feature +
NDK CXX env. `cargo check` does not link a final artifact, so §4 exists
to close that gap for the C/C++ crates.

wasm32 (probe 5): leaf crates `dabi_ecs`+`dabi_core` PASS, documenting the
web leaf status. Per instructions mlua-on-wasm was **not** re-probed: it
is known-blocked from the Luau probe (`docs/research/luau-mlua-probe.md`
§9: `cc` drives `clang++ --target=wasm32-unknown-unknown` → `'climits'
file not found`/`'string.h' file not found`, no `emcc`/wasi-sdk sysroot on
this host; luau-rs is the pure-Rust candidate, also §9). Status unchanged:
mlua wasm BLOCKED pending a wasi-sdk/emscripten probe.

## 4. Supplementary probe 6 — actual `.so` link (scratch, not in workspace)

`cargo check` never links, so a wrong-arch or libc++-missing C++ archive
could hide behind a PASS. A scratch cdylib crate
(`/tmp/opencode/android-probe/linkprobe/`, path-deps into the workspace
crates, **no workspace changes**) defines
`#[no_mangle] extern "C" fn android_main(app: AndroidApp)` using
`winit::platform::android::activity::AndroidApp` +
`EventLoopBuilderExtAndroid::with_android_app`, and references
`ScriptHost::new()`, `PhysicsWorld::new()`, `import_glb(&[])`,
`enumerate_adapters()`, `CookKey` so the linker must pull the Luau,
rapier, ufbx, wgpu archives. Backend chosen for the link test:
`android-native-activity` (winit feature, scratch manifest only).

- **6a, no linker config — FAIL (74 s):** rustc drove host `cc`
  (`/usr/bin/ld`, x86):
  `Relocations in generic ELF (EM: 183)` ×many →
  `error adding symbols: file in wrong format` (`logs/probe6-linkprobe.log`).
  EM 183 = EM_AARCH64: the objects were right, the linker was wrong.
- **6b, `.cargo/config.toml` in the scratch crate:
  `[target.aarch64-linux-android] linker = "…/aarch64-linux-android28-clang"`,
  plus the 3b CC/CXX/AR env — PASS (34 s):**
  `target/aarch64-linux-android/debug/libdabi_probe.so`: **ELF 64-bit LSB
  shared object, ARM aarch64, dynamically linked, for Android 28, built by
  NDK r28c (13676358)**, 174M (dev profile, unstripped — not a size claim).
  `llvm-readelf -d` NEEDED: `libdl.so`, **`libc++_shared.so`**, `libandroid.so`,
  `liblog.so`, `libm.so`, `libc.so`; `llvm-nm -D` shows exported
  `android_main` (`logs/probe6b-linkprobe.log`).

Independent arch spot-check of probe 3b's C++ output: extracting one
object from `libluauvm.a` (mlua-sys build dir) and running `file` gives
`ELF 64-bit LSB relocatable, ARM aarch64 … with debug_info` — the NDK
clang really produced ARM64 Luau objects, not mislabeled host objects.

Honest limits of probe 6: link-only, never executed (no device); the
`android_main` body builds but does not run an event loop; API level 28
came from the chosen `…28-clang` wrapper, **not** an engine minSdk
decision; `libc++_shared.so` must be shipped next to the engine `.so` in
any APK (§7) — rustc linked it dynamically by default.

## 5. What winit 0.30.13 requires on Android (docs fetched 2026-12-11)

Source: `https://docs.rs/winit/0.30.13/winit/platform/android/index.html`
(fetched this probe) + `winit-0.30.13/Cargo.toml` in the local registry.

- "Native Android applications need some form of 'glue' crate that is
  responsible for defining the main entry point … Winit uses the
  `android-activity` crate"; the glue version **must match** winit's
  (table: winit 0.30 → `android-activity = "0.6"`) or the two
  `android_main` implementations clash. Recommended: don't depend on
  `android-activity` directly; consume the re-export
  `winit::platform::android::activity::*`.
- "Running on an Android device needs a dynamic system library":
  `[lib] name = "main" crate-type = ["cdylib"]`.
- The application **must** pick a base Activity via feature:
  `android-native-activity` → `NativeActivity` (built into Android;
  "possible to use without compiling any Java or Kotlin code"; does not
  derive from AppCompat), or `android-game-activity` → `GameActivity`
  (derives from `AndroidAppCompat`, "wider range of Android versions";
  "Requires a build system that can compile Java or Kotlin and fetch
  Android dependencies from a Maven repository (or link with an embedded
  release of GameActivity)").
- Entry shape: define `android_main(AndroidApp)`, pass a clone to winit
  via `EventLoopBuilderExtAndroid::with_android_app` when building the
  `EventLoop`. `dabi_platform`'s existing `ApplicationHandler` runner
  (`run_windowed_full`, `EventLoop::new()` at lib.rs:685) is the right
  shape but hardcodes `EventLoop::new()`; the Android entry needs the
  builder-ext path with the `AndroidApp` — a small, contained change in
  the future runtime slice, not a redesign. (The `ndk-glue` → migration
  steps on the same page confirm this is the only new surface.)

Our probe evidence maps cleanly: 4c (`game-activity` feature) proves the
GameActivity C++ side cross-compiles/links at check level (the crate
embeds the AGDK C++ sources — `libgame_activity.a` was produced in the
workspace target dir), but the GameActivity **Java** side (the
`GameActivity` class + AndroidX deps, dexed into the APK) was **not**
probed and is the heavier packaging path (§7). Probe 6 linked with
`native-activity` instead, which needs no Java at all.

## 6. cargo-ndk census (crates.io API + README, fetched 2026-12-11)

| Field | Value (crates.io API `cargo-ndk`) |
|---|---|
| Latest stable | **4.1.2** (2025-08-09), not yanked; `max_stable_version`/`default_version` 4.1.2 |
| License | Apache-2.0 OR MIT |
| `rust_version` | 1.86 (workspace rustc 1.100.1 satisfies) |
| Downloads | 5,161,243 total; 1,409,234 recent |
| Bins | `cargo-ndk`, `cargo-ndk-env`, `cargo-ndk-runner`, `cargo-ndk-test` |
| Description | "Makes building Rust libraries for Android simpler" |

README (fetched `raw.githubusercontent.com/bbqsrc/cargo-ndk/main/README.md`)
behavior claims used here: `cargo ndk` is a cargo passthrough applying "all
the relevant environment variables to ensure a successful build against
the NDK" — i.e. precisely the three manual ingredients proven in §3–§4
(target triple mapping `arm64-v8a` → `aarch64-linux-android`, NDK
`CC_`/`CXX_`/`AR_` for `cc` deps — "derives which environment variables to
read the same way as the `cc` crate" — and the linker wrapper); detects
the newest installed NDK or uses `ANDROID_NDK_HOME`; `-o ./jniLibs`
places `.so`s in the Android layout (including, with
`--link-libcxx-shared`, the `libc++_shared.so` §4 shows we need);
`cargo ndk-env` exports the same env for rust-analyzer/CI;
`cargo ndk-test`/`ndk-runner` run binaries/tests on a connected device
via adb. **Not installed or run in this probe** — census + README only;
the manual env it automates is probe-verified (§3–§4), so adopting it is
low-risk, but the pin (`=4.1.2` or newer at install time) must be
re-verified then per repo policy.

## 7. APK packaging paths and signing (host facts, no packaging attempted)

Available today: build-tools 36.1.0 (`aapt2`, `d8`, `zipalign`,
`apksigner`), platform `android-36`/`android.jar`, JDK 21 (incl.
`keytool`), NDK 28.2, `~/.android/debug.keystore`. Missing: `gradle`
(not on PATH, no wrapper), `sdkmanager` (cannot fetch SDK packages or
`bundletool`), any manifest/templates in the repo, any ARM64 device.

Path A — **manual aapt2 (NativeActivity first slice)**: `aapt2 link` a
minimal manifest declaring `android.app.NativeActivity` +
`android:extractNativeLibs`/library name `main` (or the runtime crate's
cdylib name), add `lib/arm64-v8a/lib<name>.so` + `lib/arm64-v8a/libc++_shared.so`
(from the NDK sysroot), `zipalign`, `apksigner sign` with the debug
keystore, verify with `apksigner verify`/`aapt2 dump badging`. No Java
compile, no dex, no network — every tool is already on this host. Whether
a dex-less NativeActivity APK installs cleanly is **PLANNED/unverified**
(no device to install on); it is the standard native-only APK shape but
this probe does not claim it.

Path B — **Gradle + GameActivity**: the modern/recommended Activity, but
needs a Gradle build (wrapper download = network at first build, against
the repo's reproducibility stance), Java/Kotlin compile of GameActivity +
AndroidX AppCompat deps from Maven (network), `d8` dexing. Heavier;
justified only if NativeActivity limits (no AppCompat, older lifecycle
semantics) actually bite. The GameActivity C++ embedding in
android-activity 0.6 removes the *native* prefab fetch, not the Java one.

Path C — **AAB**: needs `bundletool` (separate download; no `sdkmanager`
to fetch it with) plus release signing. Blocked on tooling + user key.

Signing: **debug APKs are signable today** (`~/.android/debug.keystore`
exists). **Release/AAB signing is BLOCKED on a user-held upload key** —
none exists in the repo or home (searched `*.keystore`/`*.jks`), and per
spec §11 keys are user configuration, never to be generated silently into
the repo or committed. `dabi doctor` (§8 step 0 note) should eventually
report exactly this distinction.

## 8. Recommended Phase-6 first slice (and ordering vs Phases 3–5)

Compile+link are de-risked; the remaining work is entry-point, packaging,
and device evidence — in this order:

0. **Doctor depth (small, any time):** extend the env-only android check
   (lib.rs:384) toward spec §11: SDK dir from `ANDROID_HOME` *or*
   `~/Android/Sdk`, NDK presence + `aarch64-linux-androidNN-clang` names,
   rust target installed, JDK, `adb devices` count — each with the
   remediation strings §3–§6 of this note already enumerates. Pure
   additions to the existing injected-candidate test shape.
1. **Feature gate in `dabi_platform` (small):** enable one winit activity
   backend for the android target (decide native vs game per §5/§7 —
   recommendation: **native-activity for slice 1**, game-activity behind
   an explicit evaluation later), keep the desktop host build byte-clean
   (re-run the workspace gate), and add the `with_android_app` path next
   to `EventLoop::new()` (lib.rs:685) so `run_windowed_full` gains an
   AndroidApp-taking sibling instead of forking runners.
2. **Runtime entry crate (the real slice):** a `dabi_runtime` cdylib
   (`[lib] name="main" crate-type=["cdylib"]` per winit docs) whose
   `android_main` builds the event loop and runs the *same* clear/render
   loop the desktop samples use (asset_gallery/action_3d shapes), plus
   the desktop binary entry so PIE/export share one runtime (spec §8/§11:
   identical build/cook services, no editor-only shortcuts). Tier rules
   permit the crate once this slice justifies it — it now does.
3. **Build orchestration:** pin `cargo-ndk` (census §6; re-verify version
   at install, prefer `cargo binstall` to avoid a source build), target
   `arm64-v8a`, `-o jniLibs`, `--link-libcxx-shared`; choose the API
   level deliberately (this probe's 28 was the wrapper default, not a
   decision — NDK wrappers 21–35 are installed; wgpu/Vulkan and
   GameActivity support argue for a floor no lower than 24, to be
   recorded in the slice ADR). Manual-env fallback is known-good (§3–§4)
   if cargo-ndk misbehaves.
4. **Manual APK (Path A) + verification:** aapt2 → zipalign → apksigner
   (debug key) → `apksigner verify` + `aapt2 dump badging` evidence in
   PROGRESS.md. Install/run/**screenshot** only when an ARM64 device (or
   an arm64-v8a system image — none installed; fetching needs
   `sdkmanager`, currently absent) exists: **BLOCKED today**.
5. **ASTC device proof** rides along with step 4's device: upload the
   Mobile-cook ASTC KTX2 and read back (§12.1 named-device rule). Until
   then ASTC GPU upload stays BLOCKED, exactly as `PROGRESS.md` records.

Ordering against remaining Phase 3–5 work: Phase 3's windowed-runtime
confirmation and editor load-back, Phase 4's remaining gameplay/audio/
animation gaps, and all of Phase 5 (2D/UI) precede Phase 6 in ROADMAP
order, and step 2 above argues for it — the Android entry should wrap the
*finished* runtime loop, not a throwaway clear-color loop that Phase 5
would force us to redo. What can land **now**, cheaply and without
pre-empting that order, is steps 0–1 (doctor depth + the compile gate),
since they are pure additions with host-gate proof. The full APK slice
(steps 2–5) is realistically a post-Phase-5 item, gated additionally on
someone providing an ARM64 device and, for release, a signing key.

## 9. Status labels

- `aarch64-linux-android` target install — **VERIFIED** (15 s, 146M, §2).
- Leaf + physics/assets/script/import/platform `cargo check` matrix —
  **VERIFIED** with the exact env/feature conditions in §3 (plain-config
  failures verbatim, not hidden).
- Scratch cdylib **link** for Android 28 (incl. Luau/ufbx/wgpu archives,
  `android_main` exported, `libc++_shared.so` NEEDED) — **VERIFIED**
  (§4, link-only, never executed).
- cargo-ndk census/behavior — **VERIFIED (research)**, tool itself not
  installed/run (§6).
- APK assembly/signing (even debug) — **PLANNED** (tools present, no
  packaging attempted); install/run on device — **BLOCKED** (no ARM64
  device; only an x86_64 AVD; `adb devices` empty).
- ASTC GPU upload on device — **BLOCKED** (no ASTC-capable device here).
- Release/AAB signing — **BLOCKED** on user-held key (spec §11).
- mlua on wasm32 — **BLOCKED** (unchanged; Luau probe §9, not re-probed).

Logs retained: `/tmp/opencode/android-probe/logs/{host-verify,
probe1-rustup,probe2-leaf,probe3a-combined-noenv,probe3b-combined-ndkcc,
probe4-platform,probe4b-platform-gameactivity,
probe4c-platform-gameactivity-ndkcc,probe5-wasm,probe6-linkprobe,
probe6b-linkprobe}.log`; scratch crate
`/tmp/opencode/android-probe/linkprobe/` (src + Cargo.toml + .cargo/config).
