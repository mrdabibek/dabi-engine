# Dabi Engine

AI-native, production-oriented, cross-platform 2D/3D game engine and professional
creative platform (editor: Dabi Studio, CLI: `dabi`).

**Status: Phase 0 (Foundation) in progress.** This is a greenfield Rust workspace;
features land in small verified vertical slices. See `PROGRESS.md` for the honest
ledger (VERIFIED / IMPLEMENTED-UNVERIFIED / FAILED / BLOCKED / PLANNED) and
`ROADMAP.md` for phase gates. Nothing here should be read as "production-ready".

## Current crates

| Crate | Tier | Purpose |
|---|---|---|
| `dabi_core` | 0 | Generational handles, typed errors |
| `dabi_math` | 0 | Vectors/matrices/transforms (glam-backed) |
| `dabi_ecs` | 1 | Data-oriented archetype ECS |

License: MIT OR Apache-2.0 for original engine code (see `LICENSE-MIT`, `LICENSE-APACHE`).

## Build & verify

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo check --workspace --locked
```

## Conventions

Right-handed, Y-up, -Z forward, meters in 3D. Rust edition 2024. See
`AGENTS.md` (agent policy), `ARCHITECTURE.md` (dependency DAG), `docs/adr/`.
