# Contributing to Dabi Engine

Thanks for working on `dabi_engine`. The binding rules are in
[`AGENTS.md`](AGENTS.md); this file is the short version. If the two
disagree, `AGENTS.md` (and the master specification it points to)
win.

## Licence of contributions

Original engine code is dual-licensed **MIT OR Apache-2.0** — both
texts are at the repository root: [`LICENSE-MIT`](LICENSE-MIT) and
[`LICENSE-APACHE`](LICENSE-APACHE). There is no CLA and no separate
contributor agreement process in this repository; by contributing
you agree your contribution is licensed under those terms.

## Prerequisites

- Rust via `rust-toolchain.toml` (pinned channel `stable`, with the
  `rustfmt` and `clippy` components; minimal profile). `rustup` will
  honour it automatically in the repo root.
- Git.
- A C++ compiler toolchain: the scripting crate (`dabi_script`,
  mlua/vendored Luau) is built through `cc` and needs one.
- Optional, only for the opt-in gate stages: `cargo-audit`
  (`cargo install cargo-audit`), `cargo-sbom`
  (`cargo install cargo-sbom`), and `python3` (the sbom stage uses
  `python3 -m json.tool` to validate its output).

Verify your setup with the built CLI's doctor command
(`cargo run -p dabi_cli -- doctor`), or just run the gate below.

## Build, test, gate

From the workspace root (these are the canonical commands from
`AGENTS.md`):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo check --workspace --locked
```

The one-command wrapper runs all of those plus the wasm-check and
doc stages, continues past failures, and prints a per-stage summary:

```sh
./tools/gate.sh                 # full gate (see ./tools/gate.sh --help)
./tools/gate.sh --self-test     # classifier + stage-selection self-test
ONLY=fmt ./tools/gate.sh        # a single stage
```

Exit code is 0 iff every *run* stage passes (SKIP never fails).
Formatting and clippy are strict: `cargo fmt` clean and clippy with
`-D warnings` are required, not aspirational.

Two supply-chain stages exist but are **opt-in (default OFF)** —
they run only when explicitly selected, and FAIL loudly (never pass
silently) if their tool is not installed:

```sh
ONLY=audit ./tools/gate.sh      # or: GATE_AUDIT=1 ./tools/gate.sh
ONLY=sbom  ./tools/gate.sh      # or: GATE_SBOM=1 ./tools/gate.sh
                                # writes ${GATE_SBOM_OUT:-/tmp/opencode/dabi-sbom.json}
```

## Conventions (from AGENTS.md)

- **No fake completeness**: no empty bodies, `todo!()`, or
  `unimplemented!()` in shipping code; no mock performance numbers;
  test doubles only in explicitly-identified test code. A feature
  counts only when a user can exercise it through a working path and
  the checks passed.
- **Honest status** in `PROGRESS.md`: `VERIFIED` /
  `IMPLEMENTED-UNVERIFIED` / `FAILED` / `BLOCKED` / `PLANNED`. Update
  the ledger with every coherent change: what was implemented, what
  was verified, what failed or is blocked, and the next action.
- **Commits** (when committing is authorised): Conventional Commits.
  `Cargo.lock` is committed; Rust edition 2024 via the pinned
  toolchain file.
- **Architecture decisions** go in `docs/adr/NNNN-<slug>.md`.
  **Research notes** go in `docs/research/<topic>.md` with URL,
  version, date, claim, and decision. Respect the tier DAG in
  `ARCHITECTURE.md` / `docs/adr/0001-tech-stack.md`: a crate may
  depend only on earlier tiers.
- **Dependencies**: pin stable versions only after verifying them
  (`cargo search` / crates.io); do not invent versions or APIs.
  `thiserror` in libraries, `anyhow` only in executable
  orchestration; no `unwrap`/`expect` on untrusted data or in frame
  loops.
- **Security issues** are not public contributions: follow
  [`SECURITY.md`](SECURITY.md) instead of opening a public issue
  with exploit details.

## Before sending a change

1. Run `./tools/gate.sh` (or at least the stages your change
   touches, via `ONLY=`) and make sure everything you ran passes.
2. Update `PROGRESS.md` with the honest status of the change.
3. Keep the change scoped; preserve unrelated work in the tree.
