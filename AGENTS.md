# Dabi Engine — Repository Policy for Agents

Product: `dabi_engine`. CLI: `dabi`. Editor: Dabi Studio.
License: MIT OR Apache-2.0 for original engine code.

Master specification: `/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md` (source of truth for scope/gates).

## Non-negotiables

- No fake completeness: no empty/`todo!()`/`unimplemented!()` shipping code, no fake progress, no mock perf numbers. Test doubles only in explicitly-identified test code.
- A feature is real only when a user can exercise it through a working path and checks passed. Report status honestly: VERIFIED / IMPLEMENTED-UNVERIFIED / FAILED / BLOCKED / PLANNED (see `PROGRESS.md`).
- Preserve unrelated user work. Never reset/force-push/delete user assets.
- High-level crates: `#![forbid(unsafe_code)]`. Narrow unsafe needs `// SAFETY:` + tests.
- `thiserror` in libraries; `anyhow` only in executable orchestration. No `unwrap/expect` on untrusted data or frame loops.
- Pin stable dependencies after verifying with `cargo search`/crates.io; do not invent versions/APIs.

## Dependency DAG (tier rules)

A crate may depend only on earlier tiers. See `ARCHITECTURE.md` and `docs/adr/0001-tech-stack.md`.
Tier 0: `dabi_core`, `dabi_math` (no internal deps).
Tier 1: `dabi_ecs`, `dabi_jobs`, `dabi_reflect`, `dabi_platform`, `dabi_vfs`, `dabi_input`.
Ordered subtiers sanctioned by ADR count as earlier ordering (same-subtier
edges remain forbidden): Tier 2 `2a` = `dabi_asset_types`, `dabi_render_graph`,
`dabi_commands`; `2b` = `dabi_scene_types`, `dabi_ai_protocol` (ADR-0018).
Tier 3 `3b` = `dabi_ui` may depend on `3a` (ADR-0012).
Later tiers are created only when a vertical slice justifies them — no empty crates.

## Commands (workspace root)

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo check --workspace --locked
cargo bench -p dabi_ecs --bench ecs_transform_velocity   # when bench exists
```

## Conventions

- Coordinates: right-handed, Y-up, -Z forward, meters (3D). 2D: XY plane, explicit layering, configurable pixels-per-unit.
- Editions/toolchain: Rust edition 2024, `rust-toolchain.toml`, commit `Cargo.lock`.
- Conventional Commit messages when committing is authorized.
- Update `PROGRESS.md` ledger with every coherent change: implemented, verified, failed, blocked, next action.
- Research notes go to `docs/research/<topic>.md` with URL, version, date, claim, decision. ADRs to `docs/adr/NNNN-*.md`.
