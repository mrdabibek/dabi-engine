# Research note — `dabi_import_worker` probe and NDJSON serve slice

Date: **2026-12-12**. Claim discipline: everything below was read from the
local tree or measured by running the local binaries on this date;
anything not measured is marked as such.

## Probe findings (before this slice)

- `crates/dabi_import_worker/` contained **one binary** (`src/main.rs`,
  ~1,295 lines) and **no library, no dependencies** (`Cargo.toml` had an
  empty `[dependencies]`). It is Tier 6 per `ARCHITECTURE.md` line 28
  (`dabi_editor`, `dabi_runtime`, `dabi_cli`, `dabi_import_worker`:
  "applications and isolation executables").
- The binary is a **complete one-shot Blender converter**, not a stub:
  `dabi_import_worker <input> <output.glb> [--blender <path>]
  [--timeout <secs>]` for `.blend`/`.fbx`/`.usd`/`.usdc`/`.usdz` inputs,
  spawning a user-installed Blender headless with an audited embedded
  Python script (`--disable-autoexec`, `--offline-mode`, isolated
  `BLENDER_USER_*`/`TMPDIR`, staged output validated before publish),
  ADR-0007. `--help` exits 0 with usage (measured:
  `cargo run -q -p dabi_import_worker -- --help`, exit 0); no-args is a
  usage error (exit 2, pinned by tests); it never reads stdin.
- Tests before this slice: 22 unit tests in `main.rs` + 6 integration
  tests in `tests/worker.rs` against a fake Blender script — all green
  (`cargo test -p dabi_import_worker`: 28 passed).
- What was missing relative to the master-spec background-import
  vision: **no long-lived job protocol**. The editor had no way to ask
  a worker process to import-and-summarize assets incrementally; the
  only import path was in-process (`dabi_import` via `dabi_cli inspect`).

## Decision: slice (b) — add `--serve`, keep the converter

The crate was neither an empty stub (slice a's premise) nor already
complete to the NDJSON-import contract (slice c's premise). Taken:
**extend the existing binary with a second mode**, preserving every
existing behavior and test:

- `dabi_import_worker --serve` (sole argument; combining it with
  conversion arguments is a usage error, exit 2) runs an NDJSON loop
  from the new library module `dabi_import_worker::serve`:
  `run_worker<R: BufRead, W: Write>(input, output) -> io::Result<usize>`.
- Job in (one line): `{"path": "...", "format": "glb|gltf|fbx|obj|usda|usd|wav"}`
  with `format` optional. Absent `format` dispatches by lowercased
  extension **mirroring `dabi_cli::run_inspect` exactly**: `glb`/`fbx`/
  `usda` read bytes into `dabi_import`, `gltf` calls
  `import_gltf(path)`, `obj` reads text plus the sibling `<stem>.mtl`
  heuristic, `wav` returns the single-clip audio summary, `.usd` by
  extension is `unsupported inspect format: usd` (an explicit
  `"format": "usd"` override selects the same `import_usd` path as
  `usda` — the one deliberate extension of the table, for jobs that
  name a format explicitly).
- Result out (one line per job, flushed per job):
  `{"ok": true, "result": {...}}` with a local `WorkerSummary` struct
  carrying the identical field set to `dabi_cli::InspectSummary`
  (path, format, meshes, nodes, vertices, triangles, materials,
  textures, animations, skins, audios, audio_sample_rate,
  audio_channels, audio_duration_secs, diagnostics), or
  `{"ok": false, "error": "..."}` with `run_inspect`-family strings
  (`failed to read <path>: ...`, `failed to import <path>: ...`,
  `unsupported inspect format: X`, `invalid job: ...` for malformed
  lines). JSON key order in output lines is serde_json's (map-sorted);
  consumers must not depend on it.
- Malformed lines never kill the loop; blank lines are skipped
  uncounted; EOF exits 0. Sequential v1 — no threads.
- Dependencies added (all already workspace-pinned, no new crates):
  `dabi_import` (path), `serde`, `serde_json`. Tier check: worker is
  Tier 6, `dabi_import` is Tier 3 — dependency direction legal.

## Parity evidence (measured 2026-12-12)

`dabi_cli inspect fixtures/glb/Box.glb --json` reports meshes 1,
nodes 2, vertices 24, triangles 12, materials 1, textures 0,
animations 0, skins 0, audios 0, audio fields null, one diagnostic
("node 0: matrix transform is not imported in Phase 1; using TRS
fields"). The same numbers are asserted for the worker's Box.glb job
in `src/serve.rs` unit tests and `tests/serve.rs` subprocess tests,
and were reproduced in a manual `--serve` run (good job → bad line →
obj job → bogus-format job, exit 0, four correct response lines).

Test totals after the slice: `cargo test -p dabi_import_worker` =
44 passed (8 new lib unit + 2 new binary unit + 6 new subprocess +
28 pre-existing), `cargo check --workspace --locked` green, clippy
and fmt clean (see the implementing agent's report for exact output).

## What remains (not in this slice)

- **Parallel/async job pool** behind the same NDJSON protocol
  (sequential v1 documented in `serve.rs`); ordering guarantees would
  need a job-id field then — deliberately not invented now.
- **Editor integration**: nothing consumes `--serve` yet; wiring the
  editor's asset import to spawn this worker is separate work.
- The Blender conversion role is unchanged; its known v1 limits
  (animation fidelity unverified, native USD via Blender importer)
  remain as documented in `src/main.rs` and
  `docs/research/blend-usd-converter-probe.md`.
- `ARCHITECTURE.md` line 28 still lists all Tier-6 crates as PLANNED;
  that table is stale wholesale (cli/editor/runtime/worker all exist),
  so it was left untouched rather than editing one cell — a lead-level
  refresh of the Phase-0-intended-graph table is the right fix.
