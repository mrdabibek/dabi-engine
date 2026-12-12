# Getting started with Dabi Engine

This guide is a **verified path**, not a feature tour: every command in the
core path (sections 2–5, plus the headless editor/runtime smokes in section 6)
was executed in a headless session and the expected output lines below are
copied from those real runs. Commands that need a desktop window, a browser,
or an emulator are explicitly labeled **desktop/GUI** or **external
prerequisite** — they were not claimed as verified headlessly.

Status vocabulary used across the repo (see `PROGRESS.md`):
VERIFIED / IMPLEMENTED-UNVERIFIED / FAILED / BLOCKED / PLANNED.

## 1. Prerequisites

Required for the core path (build, CLI, headless samples):

- **Rust, stable channel, edition 2024.** The exact toolchain is pinned by
  `rust-toolchain.toml` at the workspace root:

  ```toml
  [toolchain]
  channel = "stable"
  components = ["rustfmt", "clippy"]
  profile = "minimal"
  ```

  With rustup installed, `rustc`/`cargo` inside the repo automatically use
  that channel and components. Check what you have:

  ```sh
  rustc --version
  cargo --version
  git --version
  ```

  Example captured output (author machine — your patch version may differ):

  ```text
  rustc 1.100.1 (20ddd0171 2026-11-25)
  cargo 1.100.1 (3acc79c0c 2026-11-05)
  git version 2.56.1
  ```

- **git** — needed to obtain/update the checkout (and reported by
  `dabi doctor`, section 2).

Optional, **not** required for the core path:

- **Blender** — only for `.blend`/`.fbx`/`.usd` conversion via
  `dabi_import_worker` (see ADR-0007 in `docs/adr/`). Detection order:
  `$DABI_BLENDER_BIN`, then `blender` on `PATH` (probed with `--version`),
  then `~/.local/bin/blender`.
- **Android SDK** — only for the Android path (section 7).
- **Chromium + `wasm32-unknown-unknown` Rust target** — only for the web
  path (section 7).
- A GPU adapter is used when present, but the headless smokes in sections 5–6
  also pass on software Mesa paths (with harmless `MESA-EGL: warning: ...`
  noise on stderr; the exit code and the `runtime-smoke:`/`headless-smoke:`
  line are the signal).

The quickest environment check is the built-in doctor (built in section 2):

```sh
cargo run -q -p dabi_cli --locked -- doctor
```

Example output ends with a summary line; the crate list, tiers, and the
`[ok]`/`[warn]`/`[fail]` checks (`rustc`, `cargo`, `blender`, `gpu`, `git`,
`android-sdk`, `android-target`, `targets`, `java`, `project`) are the
report. Missing *optional* targets (e.g. Apple targets on a Linux host)
show as `[warn]`, not a failure of the core path. Options: `--json`,
`--strict`, `--project <path>` (`dabi doctor --help` prints the full CLI
help — see the note in section 3).

## 2. Clone and build

From the workspace root (the directory containing `Cargo.toml` and
`rust-toolchain.toml`), build everything:

```sh
cargo build --workspace --locked
```

Expected final checkpoint line:

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 24.59s
```

(The exact time and any pre-existing manifest warnings vary; the
`Finished` line and exit code 0 are the checkpoint. The workspace builds all
crates plus the five Tier-6 sample apps: `asset_gallery`, `action_3d`,
`platformer_2d`, `arena_mp`, `vehicle_drive`.)

Quick smoke test of the foundation crate:

```sh
cargo test -p dabi_core --locked
```

Expected tail (counts from the author run):

```text
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Doc-tests dabi_core

running 2 tests
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

Full quality gate (long-running — minutes; **not** run start-to-finish for
this guide, only its `--help` was exercised):

```sh
tools/gate.sh            # fmt, clippy, test, check, wasm-check, doc
tools/gate.sh --help     # stage list and env knobs (SKIP_WASM=1, SKIP_DOC=1, ONLY=...)
```

The first four stages are exactly the canonical commands in `AGENTS.md`
("Commands"); `wasm-check` and `doc` extend them. See the header of
`tools/gate.sh` for the stage contract (every stage always runs; exit 0 iff
every run stage is PASS or PASS-WITH-RETRY).

## 3. Create your first project

The CLI is `dabi` (crate `dabi_cli`). There is one consolidated help text —
`dabi --help`, `dabi doctor --help`, `dabi new --help`, etc. all print it;
`dabi --version` prints `dabi 0.1.0 (dabi_cli)`.

Create a starter project (a directory that must not exist yet, or be empty;
any path works — `/tmp/...` here is just scratch space):

```sh
cargo run -q -p dabi_cli --locked -- new /tmp/opencode/getting-started-verify/hello
```

Output:

```text
created project hello (hello.dabiproject, scenes/main.dabiscene)
```

Generated tree (verified with `find`):

```text
hello/hello.dabiproject
hello/scenes/main.dabiscene
```

i.e. exactly two files: `<name>.dabiproject` (name, `format_version`,
`engine_version`, `start_scene`) and `scenes/main.dabiscene` (the starter
cube scene, JSON).

Terrain variant — the starter scene additionally carries the default
terrain spec (`TerrainSpec::default()`):

```sh
cargo run -q -p dabi_cli --locked -- new /tmp/opencode/getting-started-verify/terrain_proj --terrain
```

Output:

```text
created project /tmp/opencode/getting-started-verify/terrain_proj (terrain_proj.dabiproject, scenes/main.dabiscene, terrain: default TerrainSpec)
```

In that scene file you can find the terrain block near the end:

```json
"terrain": {
  "size": 32.0,
  "resolution": 32,
  "seed": 1,
  "octaves": 4,
  "base_height": 0.0,
  "amplitude": 4.0,
  "base_color": [0.4, 0.8, 0.3, 1.0]
}
```

**Honesty note:** `dabi inspect` does **not** accept `.dabiscene` files
(it exits 1 with `dabi: unsupported inspect format: dabiscene`). Verify a
starter scene by reading its JSON (above) and/or by the headless runtime
smoke in section 5, which loads it for real.

## 4. Inspect and export

`dabi inspect <path>` summarizes importable assets (`.glb`/`.gltf`/`.fbx`/
`.obj`/`.usda`/`.wav`) and lists `.dabipak` bundles. Example with the repo's
Khronos Box fixture:

```sh
cargo run -q -p dabi_cli --locked -- inspect fixtures/glb/Box.glb
```

```text
path: fixtures/glb/Box.glb
format: glb
meshes: 1
nodes: 2
vertices: 24
triangles: 12
materials: 1
textures: 0
animations: 0
skins: 0
diagnostic: node 0: matrix transform is not imported in Phase 1; using TRS fields
```

Cook a project into a pack (default output `<project>/dist/`):

```sh
cargo run -q -p dabi_cli --locked -- export /tmp/opencode/getting-started-verify/hello
```

```text
project: hello
target: desktop
out_dir: /tmp/opencode/getting-started-verify/hello/dist
pak: /tmp/opencode/getting-started-verify/hello/dist/assets.dabipak
entries: 2
total_bytes: 5708
```

`dist/` then contains `assets.dabipak` plus `export.json` (project name,
target, `scene_key`, empty texture/audio lists for the starter scene).
Options: `--target desktop|mobile` (BC7 vs ASTC 4x4 textures), `--out <dir>`,
and `--bundle` variants that also copy a `dabi_runtime` binary (see
`dabi export --help`).

Inspect the resulting pack — entries are content-addressed by key (hashes
below are from the author run for a project named `hello`; yours differ if
the content differs):

```sh
cargo run -q -p dabi_cli --locked -- inspect /tmp/opencode/getting-started-verify/hello/dist/assets.dabipak
```

```text
format: dabipak
pack_entries: 2
pack_total_bytes: 5708
pack_manifest_present: true
pack_project: hello
pack_target: desktop
pack_scene_key: 110acb6eac477f64b2917629b3954717c73f5970db2c777df51b66958095971b
pack_entry: 110acb6eac477f64b2917629b3954717c73f5970db2c777df51b66958095971b (5209 bytes, scene)
pack_entry: b63739242de29ba5271b28f91ab2ec4c3ec318879fe5038b37c714ab9225cb26 (187 bytes, manifest)
```

So a starter export is exactly **2 entries: one `scene`, one `manifest`**
(the manifest entry's bytes are the `export.json` content). Add `--json`
for a machine-readable version of the same report.

`dabi run <scene>` launches the windowed `dabi_runtime` player on a scene —
**desktop/GUI only**, not exercised by this guide (section 6 covers the
headless runtime proof instead).

## 5. Run the headless samples

Deterministic, no window, exit 0 on success. All three were run via
`cargo run` from the workspace root; the relevant final line is the
checkpoint (per-run numbers like divergences/positions are deterministic for
the built sample, but treat the `*_OK` line as the pass signal):

Multiplayer simulation (`arena_mp sim`, also the no-arg default):

```sh
cargo run -q -p arena_mp --locked -- sim
```

```text
SIM_OK max_divergence=0.023163 steps=600 snapshot_bytes_sent=271712 full_bytes_baseline=314400 ratio_permille=864 decode_errors=16
```

Vehicle drive-to-target (no-arg default and the explicit `drive` subcommand
produce the same run):

```sh
cargo run -q -p vehicle_drive --locked
```

```text
DRIVE_OK ticks=585 distance_to_target=0.0003 target=(-28.1510, 0.0000, -12.6930)
```

Runtime player, headless render proof on the Box fixture (`--headless-smoke`
renders one offscreen frame and exits 0):

```sh
cargo run -q -p dabi_runtime --locked -- fixtures/glb/Box.glb --headless-smoke
```

```text
runtime-smoke: meshes=1 anim_clips=0 skins=0 viewport_nonclear=52549 skin_nonclear=0 audio_frames=0 audio_nonzero=0 bodies=0 adapter=NVIDIA GeForce RTX 3070 Laptop GPU
```

(`viewport_nonclear`/`adapter` vary with GPU/driver; `meshes=1` does not.)
The same binary accepts a `.dabiscene` path: the starter scene from
section 3 gives `runtime-smoke: meshes=1 ...`, and the `--terrain` starter
gives `meshes=2 ...` (cube + terrain), which is the practical "does my
generated scene load" check. Two more deterministic headless sims exist
with the same shape: `cargo run -q -p action_3d --locked -- --headless`
(ends `SIM_OK grounded=true ... steps=180`) and
`cargo run -q -p platformer_2d --locked -- --headless` (ends
`SIM_OK goal_reached=true grounded=true ... steps=600`).

## 6. Editor (Dabi Studio)

CLI surface (verified via `--help`):

```text
usage: dabi_editor [--model <path.glb|.dabiscene> | --project <dir>] [--headless-smoke | --help]
  --model <path>      .glb or .dabiscene model to show (default fixtures/glb/Box.glb, relative to cwd)
  --project <dir>     project directory holding one .dabiproject manifest; loads its start_scene (conflicts with --model)
  --headless-smoke    one headless egui frame + viewport render proof, then exit (summary includes project=<name|none>)
```

Headless proof (verified; no window opened):

```sh
cargo build -p dabi_editor --locked
./target/debug/dabi_editor --headless-smoke
./target/debug/dabi_editor --project /tmp/opencode/getting-started-verify/hello --headless-smoke
```

```text
headless-smoke: frames=1 shapes=57 paint_jobs=4 textures_updated=1 renderer_ok=true viewport_nonclear=52549 skin_nonclear=0 anim_clips=0 pie=0 project=none adapter=NVIDIA GeForce RTX 3070 Laptop GPU (DiscreteGpu) backend=vulkan ...
headless-smoke: frames=1 ... pie=0 project=hello adapter=...   # same line, with --project
```

**Windowed launch — desktop/GUI, IMPLEMENTED-UNVERIFIED by this guide.**
On a desktop session with a display, the launch command is:

```sh
cargo run -p dabi_editor --locked -- --project <your-project-dir>
# or, with no project (loads the default Box fixture):
cargo run -p dabi_editor --locked
```

This guide's author did **not** verify the windowed path (headless session),
so treat the first windowed run as a manual checklist, not a proven flow:

1. The editor hub/window opens without error output.
2. Opening the sample project from section 3 loads its `start_scene`
   (the starter cube; terrain project shows the terrain).
3. Play-in-editor (PIE) starts and stops cleanly.
4. If a vehicle scene is spawned/opened, WASD driving responds.

Report any failure with the exact command and stderr; do not assume a
square one merely looks plausible.

## 7. Web and Android pointers (external prerequisites)

These are opt-in verification scripts. **Neither was run end-to-end for this
guide** (only their `--help` output was exercised); they require the
prerequisites below. Missing prerequisites are loud failures, never silent
passes.

Web — `tools/build_web.sh` builds the `wasm32-unknown-unknown` runtime and,
with `--verify`, serves it and asserts canvas pixels + a clean console in
headless Chromium across three phases (embedded demo, a real cooked
`.dabipak`, a terrain `.dabipak`):

```sh
tools/build_web.sh --verify
```

Prerequisites: the `wasm32-unknown-unknown` Rust target
(`rustup target add wasm32-unknown-unknown`), the `wasm-bindgen` CLI pinned
to `=0.2.130` (the script locates it on `PATH`/`$WASM_BINDGEN_ROOT` or
installs it with `cargo install` into `${WASM_TOOLS_ROOT:-/tmp/opencode/wasm-tools}`),
and Chromium for the `--verify` phases. Probe with
`command -v chromium wasm-bindgen` and `rustup target list --installed`.
What it proves: the web bundle actually renders in headless Chromium
(WebGL2/SwiftShader path); WebGPU execution is a separate named-device gate
(see `docs/research/web-wasm-probe.md`).

Android — `tools/verify_android_terrain.sh` cooks a terrain scene with
`dabi export`, embeds the pak into a terrain APK, installs/launches it on a
headless x86_64 emulator, and applies screencap pixel gates:

```sh
tools/verify_android_terrain.sh
```

Prerequisites: an Android SDK (`$ANDROID_SDK_HOME`/`$ANDROID_HOME`, default
`$HOME/Android/Sdk`) with `emulator`, `platform-tools/adb`, and an AVD
(`emulator -list-avds`), the `aarch64-linux-android`/`x86_64-linux-android`
Rust targets, and Python PIL for the pixel gates. Missing emulator/adb/AVD/PIL
is a loud `BLOCKED` failure (exit 1). Probe with `command -v adb` (note:
`adb` may only exist inside the SDK's `platform-tools/`, not on `PATH` —
the script resolves it under the SDK root) and by listing the SDK directory.
What it proves: a packed terrain `.dabipak` renders from a real APK in the
emulator. See `docs/research/android-apk-slice.md`.

## 8. Troubleshooting

- **Dependency/lockfile errors:** builds in this guide use `--locked`
  (the repo commits `Cargo.lock`; `--locked` guarantees the pinned set).
  If `cargo` says the lockfile needs updating, that is a deliberate
  dependency change — do not paper over it by dropping `--locked` blindly;
  follow `AGENTS.md` ("pin stable dependencies after verifying").
- **`wasm-check` fails in the gate:** the `wasm32-unknown-unknown` target is
  probably not installed. The gate counts that as a loud FAIL (not a skip)
  unless `SKIP_WASM=1` is set explicitly. Fix:
  `rustup target add wasm32-unknown-unknown`.
- **Editor imports do nothing / worker not found:** the editor spawns a
  sibling `dabi_import_worker` binary (same directory as the editor exe,
  i.e. `target/debug/dabi_import_worker` for a debug build; override with
  the `DABI_IMPORT_WORKER_BIN` environment variable, falling back to a bare
  `dabi_import_worker` on `PATH`). Build it explicitly:
  `cargo build -p dabi_import_worker --locked`.
- **"Unsupported inspect format" on a `.dabiscene`:** expected — see the
  honesty note in section 3; check starter scenes via the runtime
  `--headless-smoke` (section 5) instead.
- **Environment confusion (which Blender/targets/SDK?):** run
  `cargo run -q -p dabi_cli --locked -- doctor` and read its `[ok]`/`[warn]`
  lines before guessing.
- **`MESA-EGL: warning:` noise on stderr:** observed on NVIDIA/Mesa systems
  during headless smokes; the smokes still exited 0. Judge by exit code and
  the `runtime-smoke:`/`headless-smoke:` summary line.

Where things live:

- `PROGRESS.md` — the honest status ledger (VERIFIED / IMPLEMENTED-UNVERIFIED / …).
- `ARCHITECTURE.md` — crate tiers and the dependency DAG.
- `ROADMAP.md` — phase gates.
- `docs/adr/` — architecture decision records (`NNNN-*.md`).
- `docs/research/` — dated research notes with sources and decisions.
- `AGENTS.md` — agent/repo policy and the canonical commands.
