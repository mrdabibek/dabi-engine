# Dabi Engine — Spec Coverage Matrix

**Date:** 2026-12-12 · **Spec:** `/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md` (V2.0) · **Tree:** main working tree, 27 crates + 5 samples (root `Cargo.toml` workspace members)

**Status vocabulary (spec §14):** VERIFIED = working path + checks passed with citable proof · IMPLEMENTED-UNVERIFIED = code exists, runtime/manual proof pending · PARTIAL = exists but scoped/v1 with named limits · BLOCKED = external prerequisite named · MISSING = no evidence found this session (searches named). Conservative rule applied: no evidence = MISSING; VERIFIED requires a check that can be pointed to (test file/function, script, or a `PROGRESS.md` gate line cross-checked against the tree).

## Method

1. Read the full spec (512 lines: §1–§15, incl. §13 phase gates, §14 acceptance, §6.1 format table, §11 CLI list, §12.1 budgets) and extracted deliverables per section.
2. Read `PROGRESS.md` in full (773 lines, last gate L734–773: 1627 tests, `tools/gate.sh` exit 0) and `ARCHITECTURE.md` tier table — treated as claims to verify, not proof.
3. Tree evidence per item: crate/file existence (`ls`), test-function existence (grep + `cargo test -- --list` spot-checks, below), script existence (`tools/`).
4. Where PROGRESS.md and the tree disagree, the tree wins and the drift is noted in-line (see "Drift findings").

**Cross-check commands run this session (2026-12-12):**

- `cargo test -p dabi_core -p dabi_math --locked -- --list` → 42 listed entries (unit + integration + doctests).
- `cargo test -p dabi_net --locked -- --list` → 73 `: test` entries, incl. `snapshot::tests::delta_*`, `reliable_*`, `udp_loopback_*`.
- `cargo test -p dabi_physics --locked -- --list` → 49 `: test` entries, incl. `vehicle_*`, `flat_heightfield_*`, `character_*`, `*_joint_*`.
- Root cause note: an early `grep` sweep used BRE alternation that silently returned 0 hits for physics/net/ai; all such claims were re-checked with ripgrep-style searches before classification. Full-workspace gate was **not** re-run this session (docs slice); the last lead-run gate is `PROGRESS.md:736-738` (1627 tests pass).

**Interpretations (spec ambiguities, one line each):** "Editor panes" = the six `EditorTab` tabs (§9) plus toolbar/PIE controls. "Worker" = `dabi_import_worker` (§6.2/§11 Tier 6). "Save system" = `dabi_runtime` save slots (§5 persistence + runtime). Phase rows (§13) are judged by their gate text, not by cumulative features.

## Matrix

| # | Item | Spec § | Status | Evidence path | Limit / next step |
|---|---|---|---|---|---|
| 1 | Workspace, toolchain pin, licenses, CI | §4, §13 Ph0 | VERIFIED | `Cargo.toml`, `rust-toolchain.toml`, `LICENSE-MIT/-APACHE`, `.github/workflows/ci.yml`; PROGRESS:22,28 | — |
| 2 | `dabi_core` generational handles | §5, §13 Ph0 | VERIFIED | `crates/dabi_core/tests/generational_store.rs`; `--list` spot-check (42 entries core+math); PROGRESS:23 | — |
| 3 | `dabi_math` (RH/Y-up/-Z, transforms) | §4, §5 | VERIFIED | `crates/dabi_math/`; PROGRESS:24 | f64/origin-rebasing deferred (ARCH:80) |
| 4 | Archetype ECS (migration, ticks, cmd buffer) | §5, §13 Ph0 | VERIFIED | `crates/dabi_ecs/tests/ecs_world.rs`; PROGRESS:25 | Removed-tick tracking, deferred spawn documented absent (PROGRESS:33) |
| 5 | Job system (scoped pool v1) | §5 | VERIFIED (scoped) | `crates/dabi_jobs/tests/job_pool.rs` (10 tests); PROGRESS:136 | No DAG scheduler/cancel-across-scopes beyond v1 |
| 6 | Reflection runtime registry | §4 Tier1, §5 | VERIFIED (scoped) | `crates/dabi_reflect/tests/registry.rs`; editor inspector integration `crates/dabi_editor/tests/reflect_inspector.rs`; PROGRESS:264,283 | Proc-macro derive crate not created (row 82) |
| 7 | Input action maps (chords/contexts/rebind) | §8 | VERIFIED (scoped) | `crates/dabi_input/tests/input_actions.rs`; PROGRESS:133 | Gamepad/touch/gyro surface not evidenced as separate tests |
| 8 | Platform headless probe (wgpu adapter enum) | §13 Ph1 | VERIFIED | `crates/dabi_platform/tests/headless_probe.rs`, `examples/gpu_probe.rs`; PROGRESS:47 | — |
| 9 | Platform windowed window | §13 Ph1 | IMPLEMENTED-UNVERIFIED | `crates/dabi_platform` windowed code; PROGRESS:48,179 (12 s survival run, no screenshot tool) | User-desktop visual run pending (checklist C1) |
| 10 | `dabi_vfs` crate (Tier 1) | §4 DAG | MISSING | No `crates/dabi_vfs` (`ls crates/`); ARCH:28 marks PLANNED | Create when a slice justifies (path containment currently per-subsystem) |
| 11 | Dependency DAG (tier rules) | §4 | PARTIAL | `ARCHITECTURE.md:10-42` tier table + subtiers ADR-0012/0018; no `xtask/` dir (`ls xtask` fails) | `xtask check-architecture` (§4) not implemented; DAG verified by review, not script |
| 12 | `unsafe` policy (`forbid` + SAFETY) | §4 | VERIFIED | Root `Cargo.toml` `[workspace.lints] unsafe_code=forbid`; 48 `forbid(unsafe_code)` hits in crates | Narrow-unsafe modules: none claimed this session |
| 13 | Scene format `.dabiscene` v1 (atomic, versioned) | §5 | VERIFIED | `crates/dabi_scene/tests/scene_roundtrip.rs`, `dabi_scene_types` envelope; PROGRESS:55 | `.dabiscene.bin` cooked binary not evidenced |
| 14 | Project manifest `.dabiproject` + settings | §5 | VERIFIED | `dabi new` scaffold + editor `--project` load; `crates/dabi_cli/tests/cli_commands.rs`; PROGRESS:134,157 | Template variants are a single starter cube (row 73) |
| 15 | Prefabs v1 (instantiate/extract/overrides) | §5 | VERIFIED (scoped) | `dabi_scene_types` prefab types + editor tests; PROGRESS:235,242 | Skin extraction all-or-nothing; remove-override does not revert (documented) |
| 16 | Command/journal + transactions (Undo/Redo) | §5 | VERIFIED (scoped) | `crates/dabi_commands/tests/command_journal.rs`; editor undo onto it (PROGRESS:153,170,178) | Editor surfaces: translation/scene-replace/material/TRS/prefab-override only |
| 17 | PIE isolated world (discard on stop) | §5, §9 | VERIFIED (headless) | Editor PIE tests `crates/dabi_editor/tests/pie_vehicle.rs` etc.; PROGRESS:150,442ff | Windowed PIE feel unverified (checklist C5) |
| 18 | GLB import (geometry/UV/textures/anim/skin) | §6.1-6.3 | VERIFIED (scoped) | `crates/dabi_import/tests/glb_import.rs`, `real_glb_fixture.rs` (Box.glb sha in PROGRESS:56), `real_anim_fixture.rs`, `real_skin_fixture.rs` (Fox); PROGRESS:80,88,92 | Morph weights skipped+diagnostic (PROGRESS:88) |
| 19 | glTF external (.gltf+.bin, URI containment) | §6.2 | VERIFIED (scoped) | `crates/dabi_import/tests/gltf_external.rs`; PROGRESS:73 | Images diagnostic-only (never read) in that path |
| 20 | FBX import (ufbx pinned, skins, textures) | §6.2, §13 Ph2 | VERIFIED (scoped) | `crates/dabi_import/src/fbx.rs` (`ufbx =0.11.7`), `tests/fbx_import.rs`; PROGRESS:76,95,716-719 | Wasm: typed unsupported stub (`fbx.rs` cfg-wasm) — by design |
| 21 | OBJ/MTL import (UV, usemtl, map_Kd) | §6.2 | VERIFIED (scoped) | `crates/dabi_import/tests/obj_import.rs`; PROGRESS:72,81 | — |
| 22 | USD ASCII (.usda subset + materials/textures) | §6.2 | VERIFIED (scoped) | `crates/dabi_import/src/usd.rs`, `tests/usda.rs` (28 tests); PROGRESS:340,389,475,510 | Binary USD → typed error; path-safety applied (510) |
| 23 | Blender `.blend` via worker binary | §6.2 | VERIFIED | `crates/dabi_import_worker/` converter; PROGRESS:101 (cube.fbx→GLB→render, 28 tests); ADR-0007 | Requires user-installed Blender (spec-sanctioned) |
| 24 | Import worker `--serve` NDJSON + editor consumption | §6.2, §11 | VERIFIED (headless) | `crates/dabi_import_worker/{src/serve.rs,tests/serve.rs}`, `crates/dabi_editor/tests/worker_import.rs`; PROGRESS:634-641,658-664,708-714 | Windowed responsiveness unverified (checklist C6) |
| 25 | Extended formats (dae/stl/ply/3ds/blend-direct/usd-binary/CAD/point-cloud) | §6.1 table | MISSING | Grep of `crates/dabi_import/src/lib.rs` dispatch: only glb/gltf/fbx/obj/usda/wav/dabipak (cli `run_inspect` L1554-1584); no assimp crate dep in root `Cargo.toml` | Each needs fixtures + adapter per §6.1; USD binary explicitly typed-error |
| 26 | Texture/audio/font/video format breadth | §6.1 table | PARTIAL | WAV import (`crates/dabi_import/src/audio.rs`, `import_wav`); PNG/JPEG decode via `image` crate pin; KTX2 read via `ktx2` pin (root Cargo.toml) | No evidence of OGG/FLAC/MP3 *importer* path, TTF/atlas, TMX/LDtk, video, PSD/EXR/TIFF as importer items |
| 27 | Texture cook: uncompressed KTX2 + BC7 + ASTC | §6.5 | VERIFIED (cook-side) | `crates/dabi_cook/tests/texture_cook.rs`; PROGRESS:98,100,112 | ASTC GPU *upload* unverified — no ASTC device (row 68) |
| 28 | Content-addressed cache + `.dabipak` bundles | §6.3, §6.5 | VERIFIED (scoped) | `crates/dabi_assets/tests/cache_store.rs`, `pack.rs`; PROGRESS:78,104 | — |
| 29 | Asset Lab (Studio §6.4 workflows) | §6.4, §9 | PARTIAL | Editor Assets tab + asset browser (PROGRESS:119); import via worker (row 24) | Drag-drop/turntable/thumbnail-cache/clip-controls not evidenced as working editor controls; GLB click-to-load is the proven path |
| 30 | Render graph (CPU topo/hazard) | §7, §13 Ph1 | VERIFIED (seed) | `crates/dabi_render_graph/tests/render_graph.rs`; PROGRESS:51 | No GPU execution of the graph — renderer records passes directly |
| 31 | WGSL offscreen renderer + golden images | §7, §13 Ph1 | VERIFIED | `crates/dabi_render/tests/offscreen_render.rs`, `golden_compare.rs`; `fixtures/golden/`; PROGRESS:53,102 | Adapter-gated skip elsewhere |
| 32 | PBR (metallic-roughness GGX) + ACES + exposure | §7 Desktop-High | VERIFIED (scoped) | `crates/dabi_render/tests/pbr.rs`; PROGRESS:210,218 | Lambert retained for skinned whole-frame (documented) |
| 33 | IBL (procedural gradient env) | §7 | VERIFIED (scoped) | `crates/dabi_render/src/lib.rs:99-110` IBL docs; PROGRESS:220 | No PMREM/image-based env assets |
| 34 | Directional shadows (PCF, key light) | §7 | VERIFIED (scoped) | Shadow rig in `dabi_render/src/lib.rs` (L817ff); PROGRESS:231 | Point/spot/CSM: no evidence — MISSING as named items |
| 35 | Clustered/Forward+ lighting, deferred path | §7 tiers | MISSING | Grep `cluster` in `crates/dabi_render/src/` returned no implementation hits (only shadow/IBL/PBR docs above) | Forward-only today |
| 36 | Hi-Z occlusion, instancing/indirect, LOD/impostors, GPU skinning | §7 | PARTIAL | GPU skinning VERIFIED (`crates/dabi_anim`, PROGRESS:128,188); sprite batching single-pass (PROGRESS:159) | Hi-Z/indirect/LOD generation: no evidence found in `dabi_render/src/` |
| 37 | Shader Graph (typed nodes → WGSL) | §7, §9 | MISSING | Grep `ShaderGraph|shader graph` in `crates/` → 0 hits | Material inspector edits fields only (PROGRESS:187) |
| 38 | Terrain: synthesis + heightfield collider + scene persistence + editor authoring | §7, §9 | VERIFIED (scoped) | `crates/dabi_render/src/terrain.rs` + `tests/terrain.rs`; `crates/dabi_physics/tests/heightfield.rs`; `crates/dabi_editor/tests/terrain_authoring.rs`; PROGRESS:239,266,323,362,414 | Sculpt/paint tools: slider authoring only; terrain edits not undo-journaled (PROGRESS:366) |
| 39 | Particles (compute/CPU) | §7 | VERIFIED (scoped) | `crates/dabi_render/src/particles.rs`, `tests/particles.rs`; PROGRESS:234 | Centroid-measured GPU proof; scope is the v1 emitter |
| 40 | Sprites/tilemaps/2D renderer | §7 2D, §13 Ph5 | VERIFIED (scoped) | `SpriteTexture/SpriteRenderer`, `draw_sprites`; `crates/dabi_render/tests/sprites.rs`, `sprite_anim.rs`; PROGRESS:154,436 | 2D lights/shadows, nine-slice, tilemap *editor*: no evidence as items |
| 41 | Physics: rigid bodies/colliders/CCD/determinism | §8, §13 Ph4 | VERIFIED (scoped) | `crates/dabi_physics/tests/physics_drop.rs`; `--list` spot-check; PROGRESS:126 | — |
| 42 | Physics: character controller (kinematic capsule) | §8 | VERIFIED (scoped) | `crates/dabi_physics/tests/character.rs` (`character_walk_determinism_bit_identical` listed); PROGRESS:177 | No step-up/autostep (documented None) |
| 43 | Physics: joints (fixed/spherical) | §8 | VERIFIED (scoped) | `crates/dabi_physics/tests/joints.rs` (`JointKind::Fixed/Spherical`); PROGRESS:233 | Revolute/prismatic: no evidence |
| 44 | Vehicles (raycast vehicle) + PIE vehicle + drive sample | §8 | VERIFIED (scoped) / windowed UNVERIFIED | `crates/dabi_physics/tests/vehicle.rs` (9+ tests, steer-sign fix PROGRESS:383); `samples/vehicle_drive`; editor `pie_vehicle.rs`; PROGRESS:334,569 | Drive *feel* in windowed PIE pending (checklist C5); not persisted, not script-attached |
| 45 | Ragdolls | §8 | MISSING | Grep `ragdoll` in `crates/` → 0 hits | — |
| 46 | Animation: sampling/pose/skin playback + editor transport | §8 | VERIFIED (scoped) | `crates/dabi_anim/tests/{world_transforms,skin_worlds}.rs`; editor `anim_transport.rs`; PROGRESS:145,629 | — |
| 47 | Animation: blend trees, state machines, IK, retargeting, root motion | §8 | MISSING | Grep `BlendTree|FABRIK|two-bone|retarget|root motion` in `crates/` → only bench/test fixture words ("retargeted at one material", two-bone *fixture*) | No runtime API evidenced |
| 48 | Audio: decode (symphonia) + mixer/buses/pan + ring | §8 | VERIFIED (scoped) | `crates/dabi_audio/{decode,mixer,ring}.rs`, `tests/{audio_decode_mix,buses_metering,buses_pan}.rs`; PROGRESS:163,165 | 9-channel cap Err (documented) |
| 49 | Audio: cpal sink playback | §8 | IMPLEMENTED-UNVERIFIED | `crates/dabi_audio/src/sink.rs`; PROGRESS:165,184 ("never played a sound in tests") | Checklist C3 (audible playback on user desktop) |
| 50 | Audio: spatial pan/gain + graded occlusion | §8 | PARTIAL | `crates/dabi_runtime/src/lib.rs:944-1245` (`spatial_pan_gain_occluded`, `OCCLUDED_GAIN=0.25`); `crates/dabi_runtime/tests/audio_occlusion.rs`; PROGRESS:394,480 | Pan inert for mono/stereo in v1 mixer-rate design (documented L1030); no HRTF/EQ/reverb/compression (`dabi_audio/src/lib.rs:18` defers them) |
| 51 | Luau scripting: sandboxed host (memory/interrupt/require) | §8, §13 Ph4 | VERIFIED (scoped) | `crates/dabi_script/src/host.rs` (64 MiB cap L456, interrupt L496), `tests/script_host.rs`; PROGRESS:131 | World on worker thread (Send bounds documented) |
| 52 | Script hot reload + editor script attach/persistence | §8, §9 | PARTIAL | `require` re-executes = hot-reload mechanism (`host.rs:536`, `lib.rs:92`); editor attach `crates/dabi_editor/tests/script_attach.rs`, `script_persistence.rs`; PROGRESS:430,469 | State migration on reload not evidenced; separate-world in editor panel (documented) |
| 53 | Visual scripting | §8, §9 | MISSING | Grep `visual script` in `crates/` → 0 hits | — |
| 54 | Plugins: native/WASM host | §8, §4 | MISSING (decision pending) | No wasmtime dep (root `Cargo.toml`), grep `wasmtime|WasmPlugin` → 0 hits; `docs/adr/0016-plugin-abi.md` PROPOSED | ADR-0016 acceptance = user/lead decision (BLOCKED-decision, §Blocked) |
| 55 | Runtime UI (layout/text/input/caret/virtual list) | §8, §13 Ph5 | VERIFIED (headless) | `crates/dabi_ui/src/lib.rs` (Theme L104, TextInput L264, virtual list L357); PROGRESS:175,181,196,224,234 | Windowed runtime UI unverified |
| 56 | UI i18n/RTL/IME/accessibility semantics | §8, §9 | PARTIAL | RTL shaping test exists (`lib.rs:3241` glyph draws); IME explicitly deferred (`lib.rs:19,35,338`); localization deferred (L293) | Editor localization (EN-first/Uzbek-extensible, §9): no evidence |
| 57 | Game AI (`dabi_game_ai`: navmesh/A*/steering/BT/perception) | §8 | MISSING | No `crates/dabi_game_ai`; grep `navmesh|pathfind|behavior tree|blackboard|perception` in `crates/` → only vehicle-"steering" hits | Entire subsystem absent |
| 58 | Networking: UDP transport + PacketSim + reliable lane | §8, §13 Ph8 | VERIFIED (scoped) | `crates/dabi_net/{transport,sim,reliable}.rs`; `--list` 73 net tests; PROGRESS:228,670 (92k-msg property runs) | — |
| 59 | Networking: snapshot/delta codec + tokens | §8 | VERIFIED (scoped) | `crates/dabi_net/src/snapshot.rs` (`delta_*` tests listed), `tests/session_token.rs`; PROGRESS:238,424 | Token is admission-only plaintext, **not** auth/encryption (rustdoc states it) |
| 60 | Networking: prediction/reconciliation, lobby/relay, QUIC | §8 | PARTIAL / MISSING | Arena divergence measured headless (PROGRESS:230,288) but no client prediction/reconciliation API evidenced (`grep prediction|reconciliation` in `dabi_net/src` → via snapshot/reliable only); QUIC = seam comment only (`transport.rs:28,144`), ADR-0017 PROPOSED | Lobby/relay interfaces: no evidence; QUIC flip = ADR-0017 decision |
| 61 | Headless authoritative server binary (`samples/arena_mp` server mode) | §8, §13 Ph8 | VERIFIED (scoped) | `samples/arena_mp/src/main.rs` real-socket modes; PROGRESS:287 (2-client×120-tick, divergence <0.5 m asserted) | Server-vs-reference 0.32–0.36 m printed, not asserted (honest limit) |
| 62 | Editor shell: docking tabs (Viewport/Hierarchy/Inspector/Assets/AI/Profiler) | §9, §13 Ph3 | VERIFIED (headless) | `initial_dock_state` (`crates/dabi_editor/src/lib.rs:587`), egui_dock; PROGRESS:107,116,119 | Windowed click paths unverified (checklist C1) |
| 63 | Editor viewport: orbit/gizmos (move/rotate/scale) | §9 | VERIFIED (headless logic) | Gizmo tests `crates/dabi_editor/tests/gizmo_scale.rs`; PROGRESS:172,191,222,284 | Pointer feel unverified; placement fixes pinned by projection tests |
| 64 | Editor hierarchy/inspector (reflect-driven) | §9 | VERIFIED (headless) | `crates/dabi_editor/tests/reflect_inspector.rs`; PROGRESS:281 | Hybrid: TRS/color keep bespoke widgets over registry |
| 65 | Editor material/script panels · terrain authoring · prefab override editing | §9 | VERIFIED (headless, scoped) | PROGRESS:187,242,362; tests `terrain_authoring.rs` | Terrain base_color not UI-editable; terrain add/remove not journaled |
| 66 | Editor project hub (open/recents/settings) | §9 | PARTIAL | `crates/dabi_editor/tests/editor_hub.rs`, `editor_settings.rs`; `settings.rs` (atomic save); PROGRESS:318,368 | In-editor Create honestly disabled ("use dabi new"); templates absent (row 73) |
| 67 | Editor autosave/recovery journal, crash logs | §9 persistence | VERIFIED (headless) / banner IMPLEMENTED-UNVERIFIED | `crates/dabi_editor/tests/autosave_recovery.rs` (12 tests: due/dirty incl. terrain+script-only edits, envelope roundtrip bit-exact, explicit restore/discard, corrupt-file banner data, manual-save clears, PIE-skip) | No unsaved-changes prompt on close; no project binding in autosave envelope (banner hints only); windowed banner look unverified (checklist C9) |
| 68 | AI protocol: tool catalog + proposal/approval machine | §10.4-10.5 | VERIFIED (scoped) | `crates/dabi_ai_protocol/tests/protocol.rs` (29 tests); PROGRESS:200 | Trait contract; no shipped tool *execution* beyond editor bridge (row 70) |
| 69 | AI provider client (OpenAI-compatible, feature-gated) | §10.1, §13 Ph7 | VERIFIED (loopback stub) / real-provider UNVERIFIED | `crates/dabi_ai_protocol/src/provider.rs` (ureq, Ollama-shaped L24), `tests/provider.rs`; PROGRESS:203 | No evidence of a run against a real configured cloud/local endpoint this session |
| 70 | AI runner (multi-turn, budgets) + retrieval (BM25-lite) | §10.2-10.3 | VERIFIED (scoped) | `src/runner.rs`, `src/retrieval.rs`; `tests/{runner_loop,runner_retrieval,retrieval}.rs`; PROGRESS:207,295,330 | Embeddings: MISSING (lexical only); runner auto-injection landed (330) |
| 71 | AI editor panel (ASK/approvals/mutations, undoable) | §10.6, §13 Ph7 | VERIFIED (headless logic) | PROGRESS:211,215,217 (threaded bridge tests: apply+undo, stale revalidation) | Windowed click path unverified (checklist C7) |
| 72 | AI specialists, skill marketplace/host, MCP, evals suite | §10.3, §3.3, §10.4, §10.6 | MISSING | `dabi_skill_host`/`dabi_copilot` crates absent; grep `MCP` in `crates/` → 0 hits; only `"skill.inspect"` tool *name* (`lib.rs:832`); no eval fixture dir (`ls` samples has no `ai_game_builder`) | ADR-registry/eval harness per §10.6 not evidenced |
| 73 | Project templates (2D platformer/3D action/mobile/mp) | §9 Project Hub | MISSING (single scaffold only) | `dabi new` writes one starter-cube (+`--terrain`) scene (`crates/dabi_cli/src/lib.rs:91,1739`); grep `template` in cli → starter-scene only | §13 samples are the nearer-term carriers |
| 74 | Save slots v1.1 (runtime persistence) | §5, §11 | VERIFIED (library) / windowed UNVERIFIED | `crates/dabi_runtime/tests/save_slots.rs`, `save_on_exit.rs` (20 save tests); PROGRESS:578,745,609 | Manual save-on-exit feel pending (checklist C4); `playing` persisted since v1.1 |
| 75 | CLI `dabi` (spec §11: 17 subcommands) | §11, §13 Ph6 | PARTIAL | Implemented (8/17): `doctor/inspect/new/export/run` + `validate`/`formats`/`open` (this session; `crates/dabi_cli/tests/cli_commands.rs` validate/formats/open binary tests, 158 CLI tests); doctor 6-target report (PROGRESS:299) | `build/import/cook/test/bench/profile/plugins/skills/server`: still MISSING as commands (deliberately not faked — no filesystem-layout/subsystem contract exists for them yet) |
| 76 | Export: cook→`.dabipak`, `--bundle` runtime copy | §11 | VERIFIED (scoped) | `crates/dabi_cli/tests/export.rs`; PROGRESS:160,185,414 (terrain-preserved export regression test) | Not a stripped/signing release (row 79) |
| 77 | Desktop Linux build/run | §11 | VERIFIED (headless) / windowed UNVERIFIED | Runtime smokes byte-identical counts (PROGRESS:148,189); release strip 12 MB vs 289 MB debug (PROGRESS:225) | Checklist C2 |
| 78 | Android (emulator) + ARM64 structural | §11, §13 Ph6 | VERIFIED (emulator) / PARTIAL (ARM64) | `tools/{build_android_apk,check_android_apk,verify_android_terrain}.sh`; PROGRESS:151 (x86_64 AVD screencap diff), 725-729 (arm64 structural grep, apksigner) | Physical ARM execution: BLOCKED-hardware (below) |
| 79 | Web (WASM + WebGL2 fallback) | §11 | VERIFIED (headless Chromium) | `tools/build_web.sh --verify` PASS (PROGRESS:197,199,236,421 — pak/terrain phases) | WebGL2 is the verified path; see row 80 |
| 80 | WebGPU rendering (web) | §11, §7 | BLOCKED | PROGRESS:524-533: Chromium 158 headless adapter exists only with `--enable-unsafe-webgpu`, swapchain backing broken (`SharedImageBackingFactory`) → black canvas on every flag combo | Upstream/Chromium fix (§Blocked) |
| 81 | macOS / iOS / Windows targets | §11 | BLOCKED | `docs/adr/0015-apple-platforms.md` (Apple BLOCKED until macOS host, PROGRESS:301); doctor reports Apple NOT INSTALLED; no Windows evidence in tree | macOS host + Apple tooling (§Blocked) |
| 82 | `dabi_reflect_derive`, `dabi_engine`, Tier-5 crates (copilot/skill_host/export-svc) | §4 DAG | MISSING (PLANNED in ARCH) | `ls crates/` — none exist; `ARCHITECTURE.md:27,32,33` marks PLANNED; export *command* lives in `dabi_cli` (row 76) | Create only when slices justify (repo no-empty-crates rule) |
| 83 | Benches (criterion) | §12.1, §12.2 | PARTIAL | Bench dirs: `crates/{dabi_ecs,dabi_net,dabi_ai_protocol,dabi_runtime,dabi_editor,dabi_import}/benches/`; PROGRESS:26,346,441,565,682 | All `--quick` mode indications; formal protocol PLANNED (row 84) |
| 84 | Perf budgets (§12.1: cold-start <3 s, 100k<1 ms formal, 60 FPS, mobile thermals, <15 MB, 0-alloc, 5% regression) | §12.1 | PARTIAL / MISSING | `benchmarks/BASELINES.md` exists but states formal protocol PLANNED and 100k figure is quick-mode indication (~538 µs, L11-24 of that file); no other budget has a baseline artifact | Each budget needs its named-device run (§12.1 contract) |
| 85 | Fuzzing (parsers/command schemas) | §12.2 | PARTIAL | `crates/dabi_import/fuzz/` (5 cargo-fuzz targets + seed corpora, workspace-excluded) + deterministic mutation harness `crates/dabi_import/tests/fuzz_harness.rs` (2000 iterations/parser × GLB/OBJ/USD/WAV/FBX, zero panics); `docs/research/import-fuzzing.md` | Continuous libFuzzer runs BLOCKED on nightly + cargo-fuzz (absent on this host, documented not installed); targets IMPLEMENTED-UNVERIFIED until a nightly run; no fuzz stage in `gate.sh` |
| 86 | Security audit tooling (cargo audit/deny, SBOM, license audit) | §12.2-12.3, §11 | PARTIAL | `tools/gate.sh` `audit`/`sbom` stages (default-OFF, loud FAIL when explicitly requested but tool absent; stub-verified branch logic, `--self-test` extended); `SECURITY.md` threat model | Real `cargo audit`/`cargo sbom` runs BLOCKED on tool installation (absent here, intentionally not installed); no committed SBOM artifact; license audit only via audit/sbom outputs when tools land |
| 87 | Workspace quality gate (fmt/clippy/test/check/wasm/doc) | §12.2, §14 | VERIFIED | `tools/gate.sh` (+sprite-retry classifier, `--self-test`); PROGRESS:736-738 (1627 tests, exit 0); this session re-listed 3 crates (Method) | Sprite-retry live trigger itself unexercised (PROGRESS:762) — that mechanism is IMPLEMENTED-UNVERIFIED |
| 88 | Samples: `platformer_2d` | §13 fixtures | VERIFIED (headless) | `samples/platformer_2d/`; PROGRESS:156 (goal@600 steps, grounded; GPU tiles 159) | HUD/menus/audio depth = runtime-UI scope, not a full game shell |
| 89 | Samples: `action_3d` | §13 fixtures | PARTIAL | `samples/action_3d/`; PROGRESS:140,223 (trajectory grounded, bit-deterministic) | Spec asks FBX/GLB props+rig+PBR+shadows+anim/IK+Luau+nav+spatial-audio in one scene — IK/nav rows (47,57) are MISSING, so the sample is partial against §13 text |
| 90 | Samples: `mobile_casual`, `ai_game_builder` | §13 fixtures | MISSING (PLANNED) | `ls samples/` = action_3d/arena_mp/asset_gallery/platformer_2d/vehicle_drive only; `ROADMAP.md:48,51` PLANNED | — |
| 91 | Samples: `arena_mp`, `asset_gallery` | §13 fixtures | VERIFIED (headless/scoped) | PROGRESS:58,230,287; `samples/{arena_mp,asset_gallery}/` | Arena prediction scope per row 60 |
| 92 | Docs set: PROGRESS/ARCH/ROADMAP/ADRs/research | §14, §4 layout | VERIFIED (delivered) | `docs/adr/0001..0018`, `docs/research/*.md` (incl. coverage matrix + import-fuzzing), `docs/compatibility/adapter-matrix.md`; root `README.md`, `SECURITY.md`, `CONTRIBUTING.md`; `docs/guides/getting-started.md` (every command executed in-session) | `docs/api/`, `schemas/`: still absent — MISSING sub-items (no stub docs shipped, per no-fake-completeness) |
| 93 | Phase gates §13 (0–10 roll-up) | §13 | PARTIAL (roll-up) | Rows above are the evidence; per-phase: Ph0 VERIFIED-core (debt rows 10,82 noted), Ph1 PARTIAL (resize+windowed pending), Ph2 PARTIAL (rows 25-26), Ph3 PARTIAL (rows 62-67), Ph4 PARTIAL (rows 45,47,49,53,57), Ph5 PARTIAL (row 56), Ph6 PARTIAL (rows 75,80,81), Ph7 PARTIAL (rows 69,72), Ph8 PARTIAL (rows 60-61), Ph9 PARTIAL (rows 35-37), Ph10 MISSING (templates/installers/SBOM/real-matrix rows 73,79,86) | No phase beyond Ph0 is claimable complete under §13 gate text |

## Summary counts

| Status | Count |
|---|---|
| VERIFIED (incl. scoped/headless-qualified) | 60 |
| IMPLEMENTED-UNVERIFIED (primary status) | 2 |
| PARTIAL | 16 |
| BLOCKED (primary status) | 2 |
| MISSING | 13 |
| **Total matrix items** | **93** |

(Items whose *primary* status is VERIFIED but carry a windowed/runtime caveat are counted once, under VERIFIED, with the caveat in the Limit column; the BLOCKED section below additionally lists decision/hardware blockers attached to PARTIAL/VERIFIED rows 54, 60, 78.)

## BLOCKED — what unblocks each

| Blocker | Items | Exactly what unblocks it |
|---|---|---|
| User desktop windowed sign-off | 9, 17, 44, 49, 55, 62-65, 71, 74, 77 (the "windowed IMPLEMENTED-UNVERIFIED" residue in PROGRESS:768-772) | A human runs checklist C1–C7 below on a real desktop session and reports pass/fail per pane (no agent can substitute: headless host has no screenshot/click path, PROGRESS:179) |
| Physical ARM64 device | 27 (ASTC upload), 78 (ARM execution) | A physical aarch64 Android device (or equivalent) for `tools/verify_android_terrain.sh` + ASTC upload smoke; emulator translation (swiftshader) is not evidence (PROGRESS:151) |
| macOS host | 81 (macOS/iOS) | A macOS machine with Xcode tooling; then ADR-0015 probes per architecture (PROGRESS:301) |
| Chromium swapchain (WebGPU) | 80 | Upstream fix in Chromium headless WebGPU (`SharedImageBackingFactory`); flip-to-gate condition documented in `tools/build_web.sh` webgpu_probe section (PROGRESS:532) |
| Nightly toolchain + cargo-fuzz | 85 (continuous runs) | `rustup toolchain install nightly` + `cargo install cargo-fuzz` (pinned), then `cargo +nightly fuzz run` per target in `crates/dabi_import/fuzz/`; deterministic harness covers the gap until then |
| User/lead decision: ADR-0016 (plugin ABI) | 54 | Accept/reject ADR-0016 (script-first now; wasmtime 51.0.1 future off-by-default) — PROPOSED since PROGRESS:590 |
| User/lead decision: ADR-0017 (QUIC) | 60 | Accept/reject ADR-0017 (custom UDP primary; quinn behind Transport seam, triggers T1–T4) |

## IMPLEMENTED-UNVERIFIED — user desktop checklist (concrete runs)

Run in order; record pass/fail + any crash log. Each item names the binary/command and what to look at. (Paths relative to repo root; build first with `cargo build -p dabi_editor -p dabi_runtime --locked` if binaries are stale.)

- [ ] **C1 — Editor windowed smoke:** launch the editor (`cargo run -p dabi_editor --locked`), confirm the six dock tabs (Viewport/Hierarchy/Inspector/Assets/AI/Profiler) render, drag a real `.glb` from the Assets tab into the viewport, orbit/zoom, resize the window (spec §13 Ph1 resize gate), press Esc/close cleanly. Look for: present (not black), no panic on resize, tab drag/split works.
- [ ] **C2 — Runtime windowed run:** `dabi run <scene>` (or runtime binary directly) on a `.dabiscene`/`.dabipak` scene; confirm the window presents the posed/skinned mesh, resize + close cleanly. (Headless counts already match editor: 52549/5300+5201 px, PROGRESS:148.)
- [ ] **C3 — Audio is audible:** play a scene/sample with WAV audio; confirm sound actually comes out of the speakers (cpal sink has only ever been build-verified, PROGRESS:184), spatial pan/gain changes with orbit, and occlusion dulls when a wall intervenes. Note any runaway volume.
- [ ] **C4 — Save-on-exit manual check:** run with `--save-slot hero` (via `dabi run --save-slot hero <scene>`), orbit to a distinctive angle, close the window normally; relaunch with the same slot and confirm orbit/clip/playhead restored. Repeat with an *invalid* slot name (must refuse before opening). Also force-kill mid-run and confirm no torn save file.
- [ ] **C5 — PIE vehicle drive:** in the editor, enter PIE, spawn the vehicle (toolbar), drive with WASD (W throttle/brake, A/D steer, Space brake) over the ground for ~10 s; confirm it steers left with A (post-fix sign, PROGRESS:383), does not flip, arrows still orbit the camera while driving, and Stop discards the run (bit-exact, PROGRESS:575).
- [ ] **C6 — Import worker responsiveness feel:** with a cold editor, open/import a large-ish GLB (Fox fixture) via the Assets tab; confirm the UI stays interactive during import (spinner/progress, cancel works), the model appears, and a second import reuses the parked worker (no flicker of new processes in `ps`). Set `DABI_IMPORT_WORKER_BIN` to a bogus path once and confirm in-process fallback still loads the model.
- [ ] **C7 — AI panel click path:** open the AI tab, run ASK mode against a local/loopback provider if configured (or confirm the honest "no provider" state), approve a staged mutation in BUILD mode, confirm the diff applies to the live scene and Undo restores it; deny one approval and confirm nothing mutates.
- [ ] **C8 — Editor basics:** Ctrl+Z/Ctrl+Y after a gizmo drag and an inspector edit (bit-identical undo claimed headless), material color edit visible in viewport next frame, script attach + PIE tick moves the entity (dx=0.5/30 ticks claimed, PROGRESS:435).
- [ ] **C9 — Autosave recovery:** edit a scene in the editor, wait >2 min (or force via enough edits/time), kill the editor process abruptly (SIGKILL), relaunch: confirm the recovery banner appears above the hub with scene/mesh/node counts, Restore reproduces the edits (incl. terrain/script attachments if set), and a second kill+relaunch after Discard shows no offer. Also confirm a normal Inspector Save removes the autosave (no offer after relaunch).

## Drift findings (tree vs PROGRESS.md/ARCHITECTURE.md)

1. **ARCHITECTURE.md Tier-6 row is stale:** it says editor consumption of the import worker is a "follow-up", but the tree proves consumption landed (`crates/dabi_editor/tests/worker_import.rs`, long-lived `WorkerProcess`; PROGRESS:658-664, 708-714, 751). Trust the tree; ARCH refresh is a lead follow-up (also self-noted at PROGRESS:640-641).
2. **PROGRESS.md internal stale row:** L93 lists "FBX skins — PLANNED", superseded at L95 (VERIFIED scoped, sha-pinned fixture). Tree agrees with L95 (`fbx_import.rs` skin tests). Harmless but should be struck in a future ledger pass.
3. **Duplicate rows:** PROGRESS:159 and :167 repeat the sprite-batching/export rows verbatim. No status impact.
4. **Spec §4 DAG vs tree:** `dabi_vfs` (Tier 1), `dabi_game_ai` (Tier 3), `dabi_engine` (Tier 4), Tier-5 `dabi_copilot`/`dabi_skill_host`/`dabi_export`, Tier-0 `dabi_reflect_derive` do not exist. ARCHITECTURE.md marks all PLANNED honestly — this is spec-vs-tree gap, not doc-vs-tree drift. Counted MISSING above.
5. **Gate coverage drift:** `tools/gate.sh` implements fmt/clippy/test/check/wasm/doc plus default-OFF `audit`/`sbom` stages (landed after this matrix was first written), but spec §12.2 also expects architecture checks and a fuzzing stage that the gate does not run (rows 11, 85, 86). PROGRESS's gate claims are accurate for what the script runs.
6. **CLI surface drift:** spec §11 names 17 subcommands; tree now implements 8 (`doctor/inspect/new/export/run/validate/formats/open`). PROGRESS claims only the implemented set — honest; the remaining nine are MISSING, not PLANNED-labelled anywhere except by absence (row 75).

## BLOCKED items for this slice itself

None. Docs-only slice; no build/test run beyond the three `--list` spot-checks above (which compiled and listed cleanly). No other files were modified.
