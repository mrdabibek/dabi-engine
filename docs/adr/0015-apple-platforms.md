# ADR 0015 — Apple platforms (iOS/macOS): deferred until a macOS host is available; `dabi doctor` reports target absence truthfully today

Status: **BLOCKED** (2026-12-12, current host: Linux x86_64,
kernel 7.3.6-arch1-1, `rustc 1.100.1`. Verified that day:
`rustup target list --installed` = `aarch64-linux-android`,
`wasm32-unknown-unknown`, `x86_64-linux-android`,
`x86_64-unknown-linux-gnu` — no Apple targets; no `xcodebuild`,
no macOS host, no Apple SDKs). `dabi doctor` now reports all six
tracked triples (`wasm32-unknown-unknown`, `aarch64-apple-ios`,
`aarch64-apple-ios-sim`, `aarch64-apple-darwin`,
`x86_64-apple-darwin`, `aarch64-linux-android`) as
`INSTALLED` / `NOT INSTALLED` / `UNKNOWN` in its `targets` check,
so the blocked state is visible to users instead of claimed.
Scope/gates: spec §11 (platform/toolchain prerequisites reported
by `dabi doctor` with remediation; no fake completeness), §4
(wgpu/winit platform paths per target).
Prior ADRs: 0003 (wgpu platform), 0008 (wgpu pin), 0013 (web
target), 0014 (networking — unaffected).

## Context

- **What exists and is verified on this host today** (PROGRESS.md):
  - *Web/wasm:* ADR-0013 ACCEPTED; `wasm32-unknown-unknown`
    installed (re-verified 2026-12-12); web runtime slice VERIFIED
    in headless Chromium via the WebGL2 fallback (`build_web.sh
    --verify` PASS); WebGPU execution in headless Chromium remains
    BLOCKED host-side (no adapter), per ADR-0013.
  - *Android:* `aarch64-linux-android` and `x86_64-linux-android`
    installed (re-verified 2026-12-12); Android SDK at
    `~/Android/Sdk` (platforms 34–37, NDK 28.2.13676358, JDK 21 per
    PROGRESS.md); runtime APK VERIFIED on an x86_64 AVD emulator
    (signed/installed/launched, rotating-capture evidence).
    GPU ASTC upload on a real ARM device remains unverified.
- **Apple is entirely absent on this host, structurally, not by a
  missing flag:** no macOS host (Linux cannot run Xcode, the Apple
  SDKs, the iOS Simulator, or Apple codesigning/notarization),
  no Apple Rust targets installed, no SDKs to link against.
  Cross-compiling a check from Linux can at best type-check
  (`cargo check` needs no linker) once targets are added — it
  cannot produce a runnable `.app`, sign it, or exercise wgpu's
  Metal backend. Per AGENTS.md ("no fake completeness"), that
  distinction is recorded here rather than papered over.
- **`dabi doctor` told only part of this story before this
  slice:** it probed `android-target` but said nothing about wasm
  or any Apple triple. The `targets` check (this slice) closes
  that reporting gap without claiming any Apple capability:
  missing targets are a `warn` (mirroring `android-target`), a
  failed rustup probe reports every target `UNKNOWN` with the
  error, and nothing is ever reported `INSTALLED` on guesswork.

## Decision

**Apple support is deferred until a macOS host is available.**
No Apple build, runtime, signing, or store claim is made until
the unblock steps below produce evidence on that host. Until
then: wasm and Android remain the verified non-desktop targets,
and `dabi doctor`'s `targets` check is the user-visible truth
about Apple target absence.

### Unblock steps (in order, on a macOS host)

1. **macOS host.** Apple Silicon preferred (native `aarch64`
   targets plus Intel cross targets available); an Intel Mac can
   also check `aarch64-apple-*` triples but simulator/device
   workflows differ per arch — record the host arch in the
   resulting evidence either way.
2. **Xcode + Command Line Tools:** install Xcode, accept the
   license (`sudo xcodebuild -license accept`), ensure CLT are
   present (`xcode-select --install`; `xcode-select -p`), and
   record `xcodebuild -version` / SDK roots
   (`xcrun --show-sdk-path --sdk iphoneos` and `--sdk iphonesimulator`).
3. **Rust targets:**
   `rustup target add aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin x86_64-apple-darwin`
   then confirm `dabi doctor` reports every tracked triple
   `INSTALLED` (`dabi doctor --json`, `targets` check `ok`).
4. **Compile gates, leaf-first:**
   `cargo check -p dabi_runtime --target aarch64-apple-ios`
   (and `--target aarch64-apple-ios-sim` / `aarch64-apple-darwin`),
   preceded by the same check for `dabi_platform`/`dabi_render`;
   fix `cfg` gates only where the compiler actually complains.
   Note: `cargo check` proves types, not linking — a `.app`
   bundle still needs step 5.
5. **Package + run (simulator before device):** build for
   `aarch64-apple-ios-sim`, assemble a minimal `.app` bundle,
   boot a simulator (`xcrun simctl boot`), install + launch
   (`xcrun simctl install` / `launch`), and capture the same
   pixel evidence bar used for Android/web. No new crate is
   created until this slice justifies it (no empty crates rule).
6. **Signing/notarization (device + distribution only):**
   simulator runs need no signing. Physical-device runs,
   TestFlight, and App Store distribution require an Apple
   Developer Program membership, a signing identity and
   provisioning profile (`codesign`); macOS distribution
   additionally requires Developer ID signing + notarization
   (`xcrun notarytool submit`, `xcrun stapler staple`) and a
   hardened-runtime-compatible binary. None of this exists or
   is claimed today.

### WebGPU-on-iOS caveat

Browser WebGPU and native iOS rendering are different paths and
must not be conflated (ADR-0013 covers the browser): a native
iOS/macOS runtime uses wgpu's **Metal** backend, not the web
`navigator.gpu` API. Whether that backend, its feature/limit
negotiation, and ASTC texture upload behave on real A-series
GPUs and specific iOS versions is **UNVERIFIED** until step 5
runs on named hardware — adapter/limits evidence per device and
OS version is required before any iOS graphics claim, exactly as
for the Android ASTC-upload gap. Safari's browser WebGPU support
on iOS is a separate, also-unprobed question and is not a
substitute for the native probe.

## Alternatives considered

- **Add Apple targets on this Linux host now**
  (`rustup target add aarch64-apple-ios` works on Linux) **and
  claim progress:** rejected. It would let `cargo check` type-
  check some crates but cannot link, sign, simulate, or run
  anything Apple; reporting that as Apple support would violate
  the no-fake-completeness rule. It may still be done later as a
  scoped compile-only probe — labelled as such, never as support.
- **Cross-compile a runnable iOS binary from Linux with a
  downloaded SDK:** rejected for this slice. SDK licensing
  restricts redistribution/use outside Apple tooling, and the
  result would still be unverifiable here (no simulator, no
  signing, no device). Revisit only with a macOS host to verify on.
- **Drop Apple from `dabi doctor` entirely:** rejected. Users on
  macOS/Linux alike benefit from doctor saying plainly which
  triples exist; the `targets` check reports absence truthfully
  at the cost of one `warn` on hosts without Apple targets.

## Consequences / deferred

- On any host lacking Apple targets (including this one),
  `dabi doctor` shows a `targets` **warn** listing each missing
  triple with its `rustup target add` remedy, and exits 1 only
  under `--strict` — mirroring `android-target`. Doctor's default
  exit code on this host is unchanged (warnings do not fail it).
- iOS/macOS runtime, editor, packaging (`.app`/`.ipa`), signing,
  notarization, and store submission remain **BLOCKED** until a
  macOS host executes the unblock steps above; each step's
  evidence (host arch, Xcode version, doctor output, sim/device
  captures) must be recorded in PROGRESS.md, not inferred here.
- The wasm (ADR-0013) and Android paths are unaffected by this
  deferral and remain the verified non-desktop targets.
