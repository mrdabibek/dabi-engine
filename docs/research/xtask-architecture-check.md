# Research — `xtask check-architecture`: dependency DAG tier check

Date: **2026-12-17**. Host: Linux x86_64, `rustc 1.100.1
(20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,
workspace toolchain channel `stable` (`rust-toolchain.toml`).

Scope: closes coverage row 11 ("Dependency DAG (tier rules) — no `xtask/`
dir; `xtask check-architecture` (§4) not implemented; DAG verified by review,
not script") with a real standalone `xtask/` crate, pure checker library,
tests, `.cargo` alias, and gate `arch` stage. Spec §4 / `AGENTS.md` rule:
"a crate may depend only on earlier tiers; ordered subtiers published by an
ADR count as earlier ordering (same-subtier edges remain forbidden)."

**Verdict: VERIFIED.** `cargo xtask check-architecture` passes on the live
workspace (39 workspace members, 95 internal normal-dependency edges, all
registered and ordered); `ONLY=arch ./tools/gate.sh` reports
`arch: PASS`; `bash -n tools/gate.sh` and `./tools/gate.sh --self-test`
(18 passed, 0 failed) pass; xtask tests pass 15 unit + 5 CLI tests.
`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked` are clean for
the standalone crate.

## 1. What exists

- `xtask/` — standalone Cargo crate (nested empty `[workspace]` opts out of the
  parent workspace, so `cargo clippy/test --workspace` never builds it as a
  workspace member). Package `xtask` 0.1.0, edition 2024, `#![forbid(unsafe_code)]`.
  Dependency: `serde_json = "1.0.157"` (matches root
  `[workspace.dependencies]`, crates.io record
  <https://crates.io/crates/serde_json/1.0.157>); `xtask/Cargo.lock` pins the
  resolved graph (`serde_json 1.0.157`, `serde 1.0.230`, `serde_core 1.0.230`,
  `serde_derive 1.0.230`, `zmij 1.0.23`, `itoa 1.0.19`, `memchr 2.8.4`,
  `proc-macro2 1.0.107`, `quote 1.0.47`, `syn 3.0.10`, `unicode-ident 1.0.27`).
- `xtask/src/lib.rs` — pure library:
  - `TIER_TABLE`: `&[(&str, Tier)]`, the single registered tier list for every
    workspace member (crates + samples).
  - `parse_metadata_json`: extracts workspace packages and their
    workspace-internal normal dependencies from `cargo metadata` JSON.
  - `check_graph`: pure, deterministic checker returning `CheckReport`.
- `xtask/src/main.rs` — CLI: `xtask check-architecture`, `--help`,
  `--version`, exit codes (0 clean, 1 violations/failures including cargo
  metadata failure, 2 usage error).
- `.cargo/config.toml` — workspace-root alias:
  `xtask = "run --quiet --manifest-path xtask/Cargo.toml --"`, so
  `cargo xtask check-architecture` works from the workspace root.
- `tools/gate.sh` — new default-on core stage `arch` (after `check`, before
  `wasm-check`) running
  `cargo run --quiet --manifest-path xtask/Cargo.toml --locked -- check-architecture`.
- Tests: 15 unit tests in `xtask/src/lib.rs` + 5 CLI contract tests in
  `xtask/tests/cli.rs`.

## 2. What the check does

`xtask check-architecture` runs
`cargo metadata --format-version 1 --no-deps --locked` (inherits the caller's
environment; does not force `--offline`), parses the JSON with `serde_json`,
and selects workspace members via `workspace_members` package ids (with
`--no-deps`, `packages` is the workspace member set). Cargo metadata schema:
<https://doc.rust-lang.org/cargo/commands/cargo-metadata.html>.

Dependency extraction filters `dependencies[]` to:

- `kind` is `null` (normal) or the string `"normal"` — Cargo emits `null` for
  normal dependencies in metadata JSON;
- the dependency's package name is a workspace member (external crates are
  ignored);
- dev dependencies (`kind: "dev"`, including bench/test-only entries) and
  build dependencies (`kind: "build"`) are excluded.

Edges are deduplicated and sorted; packages are sorted. The pure checker
then enforces, deterministically:

1. **Registered members:** every workspace member must appear in `TIER_TABLE`.
   Unknown member -> `[xtask] ERROR: unregistered workspace member: <name>
   (add it to xtask tier table + ARCHITECTURE.md)` and exit 1.
2. **Honest table:** every `TIER_TABLE` entry must exist in the workspace.
   Stale entry -> `[xtask] ERROR: registered crate not in workspace: <name>`
   and exit 1.
3. **Strict tier order:** for every workspace-internal normal edge
   `crate -> dep`, `tier(dep) < tier(crate)` is required. Same-tier edges,
   upward edges, and self-dependencies fail and print
   `VIOLATION <crate> (tier X) -> <dep> (tier Y)`.
4. **Tier distribution:** prints counts for every ordering tier (including
   zero counts) plus workspace member and checked edge totals.

## 3. Rule table and ordering encoding

Subtiers are encoded numerically so "strictly earlier" expresses the ordered
subtier rules without special cases:

| Order | Label | Meaning / crates |
|---|---|---|
| 0 | `0` | Contract leaves: `dabi_core`, `dabi_math` |
| 10 | `1` | Fundamentals: `dabi_ecs`, `dabi_input`, `dabi_jobs`, `dabi_platform`, `dabi_reflect`, `dabi_vfs` |
| 20 | `2a` | Stable data contracts (ADR-0018): `dabi_asset_types`, `dabi_commands`, `dabi_render_graph` |
| 21 | `2b` | Composite contracts over 2a (ADR-0018): `dabi_ai_protocol`, `dabi_scene_types` |
| 30 | `3a` | Subsystems: `dabi_anim`, `dabi_assets`, `dabi_audio`, `dabi_game_ai`, `dabi_import`, `dabi_net`, `dabi_physics`, `dabi_plugin`, `dabi_render`, `dabi_script` |
| 31 | `3b` | `dabi_ui` (ADR-0012 subtier after 3a) |
| 40 | `4` | Integration: `dabi_cook`, `dabi_scene` |
| 50 | `5` | Tool services: `dabi_copilot`, `dabi_skill_host` |
| 60 | `6` | Applications + samples: `dabi_cli`, `dabi_editor`, `dabi_import_worker`, `dabi_runtime`, `action_3d`, `ai_game_builder`, `arena_mp`, `asset_gallery`, `mobile_casual`, `platformer_2d`, `vehicle_drive` |

Effect of the numeric encoding:

- `2b` (21) may depend on `2a` (20): allowed; `2a` -> `2b` fails.
- `dabi_ui` `3b` (31) may depend on `3a` (30) (for example
  `dabi_ui -> dabi_render`): allowed; other Tier-3a crates are also order 30,
  so same-3a edges fail and `3a -> 3b` fails.
- Same-tier edges fail (including `2a -> 2a`, `2b -> 2b`, `3a -> 3a`,
  `6 -> 6`); self-dependencies fail because `tier >= tier`.

Registered members during this slice: **39** — the 30 original crates, the 2
new Tier-5 crates landed in parallel (`dabi_copilot`, `dabi_skill_host`,
registered per `ARCHITECTURE.md` row 5), and the 7 Tier-6 samples (samples are
workspace members and are checked at order 60). `dabi_export` (Tier 5) is
PLANNED and not registered until its package exists. `dabi_plugin` is
registered at Tier 3a (it depends only on external crates today; table order
30 matches ARCHITECTURE.md Tier 3).

Live output (2026-12-17, workspace at 39 members):

```text
[xtask] check-architecture: 39 workspace member(s), 95 internal normal dependency edge(s)
[xtask] tier distribution:
[xtask]   tier 0: 2
[xtask]   tier 1: 6
[xtask]   tier 2a: 3
[xtask]   tier 2b: 2
[xtask]   tier 3a: 10
[xtask]   tier 3b: 1
[xtask]   tier 4: 2
[xtask]   tier 5: 2
[xtask]   tier 6: 11
[xtask] PASS: 39 workspace member(s) match the tier table and every dependency points to an earlier tier
```

## 4. How to run

From the workspace root:

```sh
cargo xtask check-architecture
# or without the alias:
cargo run --quiet --manifest-path xtask/Cargo.toml --locked -- check-architecture

# xtask's own tests (standalone workspace, its own Cargo.lock):
cargo test --manifest-path xtask/Cargo.toml --locked

# gate stage only / self-test:
ONLY=arch ./tools/gate.sh
./tools/gate.sh --self-test
```

The full gate includes `arch` by default between `check` and `wasm-check`;
`ONLY=arch` selects only it; unknown `ONLY` names still exit 2 (validation uses
`STAGE_ORDER`). `CARGO=<path>` is honored by the gate and passed to xtask,
which uses the same `CARGO` env value when invoking `cargo metadata`.

Exit codes: `0` clean; `1` violations, unregistered/stale members, or
`cargo metadata` / parse failures; `2` usage errors (missing/unknown command,
unexpected argument).

## 5. Tests

`cargo test --manifest-path xtask/Cargo.toml --locked`:

- 15 library unit tests cover the pure checker and metadata parser:
  valid full 0..6 chain with per-tier counts; ordered subtier acceptance
  (`2b -> 2a`, `3b -> 3a`); same-tier violation; `2a -> 2b` violation; upward
  edge violation; self-dependency violation; unknown workspace member error
  (including edge to an unknown member not misreported as a violation);
  registered-but-missing table entry error; external dependency name ignored;
  metadata parser filtering (dev/build/external dropped, `kind: null` and
  `kind: "normal"` kept, `workspace_members` selection, duplicate edges
  collapsed, malformed inputs rejected); deterministic reports for shuffled
  input and duplicate edges; tier constants order; `TIER_TABLE` uniqueness and
  known tiers.
- 5 CLI integration tests cover `--help`/`-h`, `check-architecture --help`,
  missing command, unknown command, and unexpected argument exit codes.

The live metadata path (real `cargo metadata --no-deps --locked` invocation,
parsing, and report output) is exercised by the live command and the gate
`arch` stage rather than a unit test, because unit tests run with xtask's own
directory as the workspace context.

## 6. Limitations and maintenance

- **Manual table sync:** `TIER_TABLE` is a hand-maintained constant. A new
  workspace member fails loudly as unregistered until added there (and in
  `ARCHITECTURE.md`); a removed/renamed crate fails as a stale table entry.
  There is no parser of `ARCHITECTURE.md` — the doc and table are kept in sync
  by the failure message and review.
- **Normal dependencies only:** dev and build dependencies are ignored by
  policy (for example `dabi_ui`'s dev-dependency on `dabi_platform`). Optional
  normal dependencies on workspace members are listed by `cargo metadata` and
  are therefore checked as declared regardless of feature activation;
  feature/target cfg-gated normal dependencies are also checked as declared.
- **Workspace members only:** external crates are not tier-constrained (spec §4
  "external dependencies do not exempt internal layering" applies to internal
  edges). `cargo metadata --no-deps` limits package discovery to workspace
  members; `exclude`d crates such as the fuzz target are out of scope.
- **No separate cycle check needed:** strict `tier(dep) < tier(crate)` on every
  edge is a topological order, so a cycle among registered workspace crates
  cannot pass. A dependency edge to an unregistered member is not tier-checked
  directly, but the unregistered-member error fails the run.
- **Metadata invocation:** xtask passes `--locked` to `cargo metadata`; if the
  root `Cargo.lock` is stale the metadata command fails and xtask exits 1
  loudly (no fallback to unlocked resolution). `serde_json` is the only xtask
  dependency; xtask is not a workspace member and its `Cargo.lock` is
  independent of the root lockfile.
