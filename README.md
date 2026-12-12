# Dabi Engine

AI-native, production-oriented, cross-platform 2D/3D game engine and professional
creative platform (editor: Dabi Studio, CLI: `dabi`).

**Status: foundation + Phase 1/2 vertical slices landed.** This is a greenfield Rust workspace;
features land in small verified vertical slices. See `PROGRESS.md` for the honest
ledger (VERIFIED / IMPLEMENTED-UNVERIFIED / FAILED / BLOCKED / PLANNED) and
`ROADMAP.md` for phase gates. Nothing here should be read as "production-ready".

## Current crates

| Crate | Tier | Purpose |
|---|---|---|
| `dabi_core` | 0 | Generational handles, typed errors |
| `dabi_math` | 0 | Vectors/matrices/transforms (glam-backed) |
| `dabi_ecs` | 1 | Data-oriented archetype ECS |
| `dabi_jobs` | 1 | Scoped thread pool |
| `dabi_reflect` | 1 | Runtime type/field registry |
| `dabi_platform` | 1 | Windowing, wgpu instance/adapter/device |
| `dabi_input` | 1 | Action maps, contexts, rebinding |
| `dabi_asset_types` | 2 | Canonical asset data contracts |
| `dabi_render_graph` | 2 | Render-graph seed (CPU ordering/hazards) |
| `dabi_scene_types` | 2 | Versioned `.dabiscene` file contracts |
| `dabi_commands` | 2 | Command/transaction registry + journal |
| `dabi_ai_protocol` | 2 | AI tool contracts + proposal machine |
| `dabi_assets` | 3 | Content-addressed asset cache, `.dabipak` packs |
| `dabi_import` | 3 | GLB/glTF/OBJ/FBX/USD importers |
| `dabi_render` | 3 | wgpu pipelines, offscreen render + readback |
| `dabi_physics` | 3 | Rapier facade behind own types |
| `dabi_audio` | 3 | Decode + offline mixer + RT ring sink |
| `dabi_anim` | 3 | Animation sampling, pose + skin matrices |
| `dabi_net` | 3 | UDP transport + packet simulation |
| `dabi_script` | 3 | Sandboxed Luau host |
| `dabi_ui` | 3b | Retained UI layout (taffy) + text (cosmic-text) |
| `dabi_scene` | 4 | Atomic `.dabiscene` save/load |
| `dabi_cook` | 4 | Texture cooking to KTX2 (BC7/ASTC) |
| `dabi_editor` | 6 | Dabi Studio editor (egui shell) |
| `dabi_runtime` | 6 | Runtime player (desktop/Android/web) |
| `dabi_cli` | 6 | `dabi` CLI: doctor/inspect/new/export/run |
| `dabi_import_worker` | 6 | Blender converter + `--serve` NDJSON worker |

Five Tier-6 sample apps (`asset_gallery`, `action_3d`, `platformer_2d`,
`arena_mp`, `vehicle_drive`) are also workspace members. Per-crate
verification status (VERIFIED / IMPLEMENTED-UNVERIFIED / …) is recorded in
`PROGRESS.md`; tier details and known DAG deviations in `ARCHITECTURE.md`.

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
