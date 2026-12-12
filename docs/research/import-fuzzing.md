# Import parser fuzzing (`dabi_import`)

- **Date:** 2026-12-12
- **Status:** fallback harness **VERIFIED**; continuous cargo-fuzz **BLOCKED** on nightly + cargo-fuzz (not installed, see probe)
- **Requirement:** master spec §12.2 (`/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md`):
  "fuzz all parsers and command schemas" (Security bullet), and
  "When using nightly-only tooling such as Miri or fuzzing, pin and document the separate toolchain."
- **Decision:** take the deterministic-fallback path — ship the cargo-fuzz
  targets/corpus for future nightly use **and** a seeded mutation harness
  in the normal test suite now. Do not install heavy toolchains blindly.

## Probe (2026-12-12, this machine)

```text
$ rustup toolchain list
stable-x86_64-unknown-linux-gnu (active, default)
1.100.1-x86_64-unknown-linux-gnu

$ rustc --version   # rustc 1.100.1 (20ddd0171 2026-11-25)
$ cargo fuzz --version
error: no such command: `fuzz`

$ which cargo-fuzz  # not found on PATH
```

- No nightly toolchain installed; `cargo-fuzz` absent. Per task rules the
  fallback path was taken instead of installing them.
- Root `Cargo.toml` previously had **no** `workspace.exclude`. Added:
  `exclude = ["crates/dabi_import/fuzz"]` (verified: `dabi_import-fuzz`
  absent from `cargo metadata --no-deps` packages; workspace still has
  its 32 members).
- Dependency versions verified with `cargo search` (2026-12-12), not
  guessed: `libfuzzer-sys = "0.4.13"` (latest), `cargo-fuzz = "0.13.2"`
  (latest; **not** installed). The fuzz manifest pins
  `libfuzzer-sys = "=0.4.13"` exactly.

## What was created

### cargo-fuzz crate — `crates/dabi_import/fuzz/` (future nightly use, excluded from workspace)

- `Cargo.toml` — `dabi_import-fuzz`, `publish = false`, concrete
  edition/version fields (workspace inheritance cannot apply to an
  excluded crate), deps `libfuzzer-sys = "=0.4.13"` and
  `dabi_import = { path = ".." }`, five `[[bin]]` targets with
  `test = false`, `doc = false`, `harness = false`.
- `fuzz_targets/` — one target per public parser entry point:

  | Target | Entry point | Input handling |
  |---|---|---|
  | `import_glb` | `dabi_import::import_glb(&[u8])` | raw bytes |
  | `import_usd` | `dabi_import::import_usd(&[u8])` | raw bytes (byte-sniffing `#usda` entry) |
  | `import_obj` | `dabi_import::import_obj(&str, None)` | `String::from_utf8_lossy` inside the target |
  | `import_wav` | `dabi_import::import_wav(&[u8])` | raw bytes |
  | `import_fbx` | `dabi_import::import_fbx(&[u8])` | raw bytes (ufbx safe wrappers) |

  Every target ignores the `Ok`/`Err` result: a panic, abort, or
  sanitizer report is the finding.
- `corpus/<target>/` — seed files copied/synthesized from `fixtures/`:

  | Corpus file | Bytes | Source |
  |---|---|---|
  | `import_glb/seed-1.glb` | 1664 | `fixtures/glb/Box.glb` (copy) |
  | `import_glb/seed-2.glb` | 11944 | `fixtures/glb/BoxAnimated.glb` (copy) |
  | `import_usd/seed-1.usda` | 158 | synthesized one-triangle `#usda` layer (no `.usda` fixture exists in the repo) |
  | `import_obj/seed-1.obj` | 214 | `fixtures/obj/triangle.obj` (copy) |
  | `import_wav/seed-1.wav` | 484 | synthesized 220-frame PCM mono 22050 Hz WAV via Python `wave` (no `.wav` fixture exists in the repo) |
  | `import_fbx/seed-1.fbx` | 15164 | `fixtures/fbx/cube.fbx` (copy) |

- `.gitignore` — local cargo-fuzz outputs (`target/`, `artifacts/`,
  `crash-*`, `leak-*`, `oom-*`, `timeout-*`, `Cargo.lock`).

### Deterministic fallback harness — `crates/dabi_import/tests/fuzz_harness.rs`

Runs in normal `cargo test` on stable (no nightly needed):

- Seeded 64-bit LCG (Knuth MMIX constants, xorshift-folded output), one
  fixed seed per format — fully reproducible, platform-independent.
- **2000 iterations per parser** (10000 total). Each iteration mutates a
  fresh copy of the seed with exactly one operation: truncate to a random
  prefix, flip 1–8 random bits, insert 1–16 random bytes, or delete one
  random span. Inputs stay near seed size (no blow-up).
- Asserts only "returned `Ok` or `Err`, did not panic". A panic in any
  parser fails the test naming the format.
- `seeds_import_cleanly` first asserts every seed (GLB/OBJ/USD/WAV/FBX)
  imports successfully, so the mutation runs cannot pass vacuously
  against an already-broken seed. WAV/USD seeds are synthesized in-file
  (minimal valid WAV builder; one-triangle USDA text) because the repo
  ships no such fixture files; GLB/OBJ/FBX seeds are the committed
  fixtures above. FBX is included because its fixture load proved cheap
  (whole harness suite: ~0.15 s).

## How to run

Fallback harness (stable, today):

```sh
cargo test -p dabi_import --test fuzz_harness --locked -- --nocapture
# prints per-format ok/err counts
```

Continuous fuzzing (blocked until nightly + cargo-fuzz exist; re-probe
versions first, then pin the toolchain in `rust-toolchain.toml` docs):

```sh
rustup toolchain install nightly          # and pin when adopted
cargo install cargo-fuzz                  # re-verify version via cargo search
cd crates/dabi_import/fuzz
cargo +nightly fuzz run import_glb -- -max_total_time=30
cargo +nightly fuzz run import_usd -- -max_total_time=30
cargo +nightly fuzz run import_obj -- -max_total_time=30
cargo +nightly fuzz run import_wav -- -max_total_time=30
cargo +nightly fuzz run import_fbx -- -max_total_time=30
```

## Results (2026-12-12)

Fallback harness — `cargo test -p dabi_import --test fuzz_harness`:

```text
fuzz_harness import_glb: 2000 iterations, ok=80   err=1920
fuzz_harness import_obj: 2000 iterations, ok=1066 err=934
fuzz_harness import_usd: 2000 iterations, ok=46   err=1954
fuzz_harness import_wav: 2000 iterations, ok=360  err=1640
fuzz_harness import_fbx: 2000 iterations, ok=98   err=1902
test result: ok. 6 passed; 0 failed   (finished in ~0.15 s)
```

- **Crashes: none.** No panics, no aborts, no crash artifacts in either
  path — so there is no repro hex to report. (Low `ok` rates for
  GLB/USD/FBX are expected: most single mutations break the
  magic/header sniff and are rejected before deep parsing; OBJ's high
  `ok` rate reflects that empty/faceless OBJ text is a deliberate `Ok`
  with a diagnostic.)
- libFuzzer execs: **0** — `cargo +nightly fuzz run` was not executed
  (nightly/cargo-fuzz unavailable, per probe). The five fuzz targets are
  authored and rustfmt-clean but **IMPLEMENTED-UNVERIFIED** until a
  nightly run compiles and executes them.

Verification (all `--locked`, fuzz crate excluded):

| Command | Result |
|---|---|
| `cargo test -p dabi_import --test fuzz_harness` | 6 passed (incl. seed precondition test) |
| `cargo test -p dabi_import` | **208 passed, 0 failed** (31 unit + 177 integration incl. 6 harness + 0 doc-tests) |
| `cargo check --workspace --locked` | pass (one pre-existing unrelated warning: unused `dabi_scene` dep in `dabi_runtime`) |
| `cargo clippy -p dabi_import --all-targets --locked -- -D warnings` | clean (one harness lint fixed during authoring: `trivially_copy_pass_by_ref`) |
| `cargo fmt -p dabi_import -- --check` | clean; `rustfmt --edition 2024 --check crates/dabi_import/fuzz/fuzz_targets/*.rs` clean |

No `crates/dabi_import/src` files were touched; no fixes were needed
because no crashes were found.

## Limits / next steps

1. **Continuous fuzzing remains BLOCKED** on nightly + cargo-fuzz.
   Adopting them needs a version re-probe, a pinned nightly (master spec
   §12.2), and the bounded runs above (30 s/target planned). Only then do
   coverage-guided mutation, corpus minimization, and sanitizers
   (ASan/UBSan) apply.
2. The fallback has **no coverage guidance and no sanitizers**: it finds
   Rust panics (and would surface a C abort from ufbx as a test-process
   death, none observed), but cannot find memory errors that require
   ASan, nor deep-path bugs reachable only through many coordinated
   mutations. Most GLB/USD mutations die at the magic/header check, so
   deep-parser reach in the fallback is shallow by construction.
3. The fallback has **no timeout/OOM accounting**: a pathological input
   that burns CPU without panicking would hang the test rather than be
   reported. libFuzzer's `-max_total_time`/timeout handling is the fix.
4. `import_gltf` (filesystem path entry) is intentionally **not** a
   target: it takes a path, not bytes; fuzzing it needs a tempdir harness
   writing mutated buffer files. The byte-based GLB path shares the same
   JSON/accessor machinery and is covered. `import_usda` is reached via
   `import_usd` whenever the `#usda` sniff survives mutation.
5. Corpus seeds are minimal (one small valid file per format, two for
   GLB). Grow them when nightly corpus runs save interesting inputs;
   keep crash repros as corpus files and record their hex here.
