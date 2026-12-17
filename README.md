# Dabi Engine

AI-native, production-oriented, cross-platform 2D/3D game engine and creative
platform (editor: **Dabi Studio**, CLI: `dabi`, runtime: `dabi_runtime`).

This is a greenfield Rust workspace; features land in small, verified vertical
slices. `PROGRESS.md` is the honest ledger (VERIFIED / IMPLEMENTED-UNVERIFIED /
FAILED / BLOCKED / PLANNED), `ARCHITECTURE.md` the tier DAG, and
`docs/research/coverage-matrix.md` the spec-vs-tree coverage map. Nothing here
should be read as "production-ready": windowed/GUI paths are
IMPLEMENTED-UNVERIFIED pending a desktop sign-off run.

## What exists

32 crates + 7 samples (39 workspace members), Rust edition 2024, dual
MIT OR Apache-2.0.

| Tier | Crates |
|---|---|
| 0 | `dabi_core` (generational handles), `dabi_math` (glam-backed transforms) |
| 1 | `dabi_ecs` (archetype ECS), `dabi_jobs` (scoped pool), `dabi_reflect` (type/field registry), `dabi_platform` (window/wgpu), `dabi_vfs` (path-contained VFS), `dabi_input` (actions/contexts/rebinding) |
| 2a | `dabi_asset_types`, `dabi_render_graph`, `dabi_commands` (command registry + undo journal) |
| 2b | `dabi_scene_types` (`.dabiscene` v1 envelope), `dabi_ai_protocol` (21-tool catalog, proposals/approvals, runner, retrieval, skills, MCP stdio bridge, evals) |
| 3 | `dabi_assets` (content-addressed cache, `.dabipak`), `dabi_import` (GLB/glTF/FBX/OBJ/USDA/STL/PLY/XYZ/WAV), `dabi_render` (wgpu PBR/IBL/shadows/clustered Forward+/instancing + culling + LOD/sprites/particles/terrain/shader-graph), `dabi_physics` (Rapier facade: bodies, character, vehicle, joints, heightfield, ragdolls), `dabi_audio` (decode, mixer, buses, metering, DSP: biquad/reverb/compressor), `dabi_anim` (sampling, skinning, 1D blend tree, state machine + crossfades, two-bone IK, FABRIK, retargeting, root motion), `dabi_game_ai` (grid A* 4/8-connected, LOS smoothing, polygon navmesh + funnel, steering, perception, behavior trees), `dabi_ui` (taffy layout + cosmic-text + i18n string tables/RTL helpers), `dabi_net` (UDP transport, reliability, packet sim, snapshots/deltas, session tokens, prediction/reconciliation), `dabi_script` (sandboxed Luau host + visual-script codegen), `dabi_plugin` (manifest/capability contract + feature-gated Wasmtime WASM sandbox) |
| 4 | `dabi_scene` (atomic save/load + envelope), `dabi_cook` (texture cook to KTX2: uncompressed/BC7/ASTC) |
| 5 | `dabi_copilot` (AI copilot service: approval policies, journaled scene-plan/apply/undo tools), `dabi_skill_host` (VFS-backed skill manifest discovery + validation) |
| 6 | `dabi_editor` (Dabi Studio egui shell: hub, dock tabs, viewport/gizmos, PIE vehicle & Luau scripts, terrain authoring, autosave/recovery, AI panel, worker import), `dabi_runtime` (player: desktop/Android/web, save slots, spatial audio with occlusion muffling), `dabi_cli` (`dabi`: doctor/inspect/new/export/run/validate/formats/open/import/cook), `dabi_import_worker` (Blender converter + `--serve` NDJSON worker, `--root` sandbox) |

Samples: `asset_gallery`, `action_3d`, `platformer_2d`, `arena_mp` (8-client
real-UDP sim + server/client CLI), `vehicle_drive`, `mobile_casual`,
`ai_game_builder`.

Key docs: `docs/guides/getting-started.md` (every command run-verified),
`docs/api/README.md` (crate index + rustdoc generation), `docs/adr/` (0001–0018),
`docs/research/` (probes, coverage matrix, honest limits), `schemas/` (JSON
Schemas + validator), `SECURITY.md`, `CONTRIBUTING.md`, `ROADMAP.md`.

## Build & verify

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo check --workspace --locked
./tools/gate.sh                 # one-command gate: above + arch DAG + wasm check + rustdoc
cargo xtask check-architecture  # tier-DAG check (also the gate's `arch` stage)
```

Conventions: right-handed, Y-up, -Z forward, meters (3D). See `AGENTS.md`
(agent policy), `ARCHITECTURE.md` (dependency DAG), `tools/gate.sh` (CI-style
gate; opt-in `audit`/`sbom` stages), `.github/workflows/ci.yml`.

Linux prerequisites for building: Rust stable (see `rust-toolchain.toml`), a C/C++
toolchain (vendored `ufbx`, `ctt-astcenc`), and `libasound2-dev` + `pkg-config`
for audio. Optional: Blender 5.x (`dabi_import_worker`), Android SDK/NDK,
Chromium (web verification scripts).

## Status snapshot

- `cargo test --workspace --locked`: **2238 tests passing**, workspace gate green
  (fmt, clippy `-D warnings`, test, check, **arch DAG check**, wasm32 runtime check, rustdoc `-D warnings`).
  Optional WASM plugin host: `cargo test -p dabi_plugin --features wasm --locked` (22 tests).
- Verified headless: importers, texture cook, PBR/clustered/shadows/IBL/shaders,
  physics/vehicle/ragdoll, audio DSP, animation suite, game AI, networking,
  scripting, editor logic, runtime, CLI, Android emulator terrain render,
  WebGL2 web render (WebGPU adapter probe documented).
- Pending user/hardware: desktop windowed sign-off checklist C1–C9
  (`docs/research/coverage-matrix.md`), physical ARM64 run, macOS/iOS host,
  ADR-0016 (plugin ABI) / ADR-0017 (QUIC) decisions.
