# Dabi Engine — Progress Ledger

Status labels: VERIFIED · IMPLEMENTED-UNVERIFIED · FAILED · BLOCKED · PLANNED.
Spec: `Dabi_Engine_MASTER_PROMPT_V2.md`. Policy: `AGENTS.md`.

## Environment audit (2026-12-11)

- Working dir `/home/xz/Projects/Dabi engine` was EMPTY, not a git repo → greenfield. Addendum: `git init` on `main` done 2026-12-11; initial Phase 0 commit `d2aba1d` created same day (user-authorized).
- VERIFIED: Linux x86_64 (Arch, kernel 7.3.6), 16 cores, 15 GiB RAM, Wayland (`DISPLAY=:0`), Vulkan 1.4.363 present (`vulkaninfo`).
- VERIFIED: `rustc/cargo 1.100.1` stable, edition 2024 compiles (probe in `/tmp/opencode/probe`).
- VERIFIED: network + crates.io reachable. Versions checked via crates.io API 2026-12-11:
  glam 0.34.3, serde 1.0.230 (pinned in Phase 1 — consumers exist), thiserror 2.0.21, criterion 0.8.2.
- VERIFIED (Phase 1 addendum 2026-12-11): wgpu 31.0.1, winit 0.30.13, serde_json 1.0.157, pollster 1.0.3 pinned; bytemuck 1.25.2 verified but unpinned (no consumer yet). GPU: NVIDIA RTX 3070 Laptop (driver 620.73.04, Vulkan) + AMD iGPU (GL/Mesa) enumerated by `gpu_probe --headless`.
- Git 2.56.1 present. No Android SDK/NDK, no macOS/iOS tooling on this Linux host (expected; later phases BLOCKED per target until SDKs exist).

## Phase 0 — Foundation (VERIFIED core slice, 2026-12-11)

Built by 4 parallel agents with disjoint ownership, integrated and re-verified by lead:

| Item | Status | Evidence |
|---|---|---|
| Workspace skeleton (`Cargo.toml`, toolchain, CI, licenses) | VERIFIED | `cargo check --workspace --locked` pass |
| `dabi_core` generational handles (`Store<T>`, `GenerationalId`, `HandleError`) | VERIFIED | 18 tests pass (6 unit + 10 integration + 2 doc); lead re-run |
| `dabi_math` (glam re-export + Transform3/2, Aabb3, projections) | VERIFIED | 14 tests pass; lead re-run. RH/Y-up/-Z verified by tests |
| `dabi_ecs` archetype slice (World, migration, ticks, CommandBuffer) | VERIFIED | 19 tests pass; lead re-run |
| ECS 100k integrate bench | VERIFIED (quick-mode indication) | lead re-run: ~538 µs for 100k entities (`--quick`); formal §12.1 baseline PLANNED — see `benchmarks/BASELINES.md` |
| `ARCHITECTURE.md`, ADR-0001/0002, research notes, `ROADMAP.md` | VERIFIED (delivered + spot-checked) | 6 files, 460 lines; unverified items explicitly marked |
| Workspace gate: fmt / clippy -D warnings / test / check --locked | VERIFIED | all pass, zero warnings (lead run 2026-12-11) |

### Known debt / limitations (honest)

- `dabi_ecs::Entity` duplicates `dabi_core::GenerationalId` semantics deliberately (parallel slices); unify when ECS depends on dabi_core (Tier 1 → Tier 0 allowed).
- ECS: deferred spawn unsupported (documented); no Removed tick tracking; `World` not `Send/Sync`; boxed columns cost pointer chase (measured fast enough for Phase 0 gate).
- Spec §4 Tier 0 lists `dabi_reflect_derive`; Phase 0 creates it only when reflection slice justifies (no empty crates rule). Noted in ARCHITECTURE.md.
- `serde` verified 1.0.230 but unpinned until first consumer crate (ADR-0001 updated at integration).

### Three biggest risks (unchanged)

1. Rust 1.100/edition-2024 + 2026 crate versions shifting APIs — mitigated by pinning verified versions + compiling tests.
2. Custom ECS correctness at scale — mitigated by migration/stale/tick tests; ADR-0002 fallback triggers (hecs/Bevy ECS) defined.
3. Scope explosion — mitigated by vertical slices + honest labels.

## Phase 1 — First interactive vertical slice (IN PROGRESS, 2026-12-11)

| Item | Status | Evidence |
|---|---|---|
| `dabi_platform` headless adapter/device probe (wgpu 31) | VERIFIED | lead re-run: RTX 3070 Laptop DiscreteGpu/Vulkan + AMD GL enumerated, device ready, exit 0 |
| `dabi_platform` windowed clear window (winit 0.30) | IMPLEMENTED-UNVERIFIED | compiles + clippy clean; deliberately not launched on user desktop; resize/Esc untested at runtime |
| `dabi_asset_types` canonical scene types | VERIFIED | 8 unit tests |
| `dabi_import` GLB parser (bounds-checked, required-ext reject) | VERIFIED (scoped) | 24 tests (4 unit + 20 integration, synthetic real-GLB); no textures/skins/animation yet (diagnostics) |
| `dabi_render_graph` CPU seed (topo-order + hazard validation) | VERIFIED (seed) | 29 tests; no GPU execution yet by design |
| ADR-0003 + wgpu capability research | VERIFIED (delivered) | runtime claims marked pending probe at writing; probe now landed above |
| `dabi_render` offscreen renderer (WGSL lambert-lite + readback) | VERIFIED | lead re-run: 14 tests on GPU pass; probe PPM parsed independently (256×256 P6, 2 colours, 20808 px, center 206,206,206) on RTX 3070/Vulkan |
| Golden baseline #1 | VERIFIED (evidence file) | `fixtures/golden/triangle_identity_256.ppm` + MANIFEST; automated comparison test PLANNED |
| `dabi_scene_types`/`dabi_scene` atomic save/load (.dabiscene v1 JSON) | VERIFIED | 15 tests; deterministic bytes, atomic replace, version hard-error |
| Real Khronos Box.glb fixture (CC-BY-4.0) | VERIFIED | sha256 `ed52f719…` matches; import test (1 mesh/24 verts/12 tris); license verbatim in `fixtures/glb/` |
| ADR-0004, golden protocol, adapter-matrix v1 | VERIFIED (delivered) | adapter-matrix updated with render evidence at integration |
| Imported-GLB end-to-end render (`samples/asset_gallery`) | VERIFIED | Box.glb → 3 red lambert face shades, 52549 non-clear px (golden #2); lead re-run after windowed refactor still identical |
| Windowed mesh viewport (`run_windowed` callback loop + `draw_mesh` + `asset_gallery --window`) | IMPLEMENTED-UNVERIFIED | compiles/clippy/headless tests pass; GUI deliberately not launched — runtime (present/resize/Esc) pending user-desktop run |
| Workspace gate (156 tests total) | VERIFIED | fmt/clippy -D warnings/test/check --locked all pass (lead run 2026-12-11) |

Remaining Phase 1 gate: windowed runtime confirmation (user desktop run),
resize runtime test, automated golden comparison test.
DONE: shader-error fallback in `dabi_render` — checked compile (error scope +
compilation-info), magenta pipeline on bad WGSL (injected-error GPU test:
centre pixel exactly (255,0,255)), real shader unaffected (52549 px regression).

## Phase 2 — Universal assets (started 2026-12-11)

| Item | Status | Evidence |
|---|---|---|
| OBJ importer (+MTL Kd subset) in `dabi_import` | VERIFIED (scoped) | 33 new tests (27 integration + 6 unit), fixture `fixtures/obj/triangle.obj`; no UV storage/material binding yet (diagnostics) |
| glTF external resources (.gltf + .bin) in `dabi_import` | VERIFIED (scoped) | 13 new tests incl. 7 URI-traversal rejections; lexical+symlink containment; images diagnostic-only (never read) |
| FBX feasibility probe (ufbx) | VERIFIED (research) | `docs/research/fbx-ufbx-probe.md`: official `ufbx` crate 0.11.7 (MIT OR Unlicense, bundles C 0.24.0) builds+loads real FBX in probe; recommendation adopt exact pin `=0.11.7`, safe API only |
| FBX fixture (generated) | VERIFIED (generated) | `fixtures/fbx/cube.fbx` via committed Blender generator script, sha256 in MANIFEST; probe proved same-method file loads via ufbx crate |
| FBX importer (`ufbx = "=0.11.7"` safe wrappers) in `dabi_import` | VERIFIED (scoped) | 10 new tests; Blender cube.fbx → 1 mesh/12 tris/bounds extent 2.0 m/material (0.8,0.2,0.1) via AdjustTransforms conversion; garbage/truncated → clean Err; textures/skin/anim diagnostics; no unsafe in our code |

| `dabi_assets` content-addressed cache (CookKey + integrity blob store) | VERIFIED (scoped) | 18 tests; length-prefix framing, Corrupt-on-tamper, traversal keys rejected |
| ADR-0005 canonical UV/texture/animation + types migration | VERIFIED (types) | additive serde-default fields (uvs/material/textures/animations/skins); legacy JSON compat test; 17 literals migrated |
| GLB UV + embedded-texture import | VERIFIED (scoped) | TEXCOORD_0 f32/u16/u8-normalized, embedded image copy-out w/ mime sniff, material texture binding; 34 GLB + 15 glTF tests |
| OBJ UV storage + usemtl binding + MTL map_Kd | VERIFIED (scoped) | vt dedup key, first-material binding, safe map_Kd External record; 39 OBJ tests |
| FBX UV + embedded textures + textured fixture | VERIFIED (scoped) | Blender-generated `textured_cube.fbx` (sha256 in MANIFEST): PNG texture copied out, binding verified; 7 FBX tests |

Phase 2 gate progress: real textured FBX ✓ (generated fixture), GLB/OBJ/FBX all
import geometry+UV+materials; remaining: skinning (Fox fixture candidate),
texture COOK (KTX2) not started, USD/Blend converters research.

| GLB animation import → AnimClip | VERIFIED (scoped) | 17 new tests (LINEAR/STEP/CUBICSPLINE, validation); weights channels skipped+diagnostic (morphs unsupported) |
| Real animated fixture BoxAnimated.glb (CC-BY-4.0) | VERIFIED | sha256 `ad0d18d9…`; lead-written integration test asserts clip wiring (node2 rotation/node0 translation, LINEAR) |

| GLB skin import (skins/JOINTS_0/WEIGHTS_0, IBM column-major verbatim) | VERIFIED (scoped) | 13 synthetic tests; post-validation joint ranges |
| Real Fox.glb fixture (CC0/CC-BY) + non-indexed support | VERIFIED | sha256 `d97044e7…`; lead integration test: 1 skin/24 joints, 1728 verts, weights≈1, 3 anim clips; non-indexed primitives now synthesize sequential indices |
| FBX skins | PLANNED | diagnostic remains in FBX importer |

| FBX skin import (ufbx clusters) + Blender skinned fixture | VERIFIED (scoped) | sha256 `50ad8d80…`; top-4 verbatim weights, IBM column conversion pinned by non-symmetric fixture matrix |
| Texture-cook feasibility (KTX2) | VERIFIED (research) | ADR-0006 PROPOSED + research note: `image` 0.25.10 decode/mips probe PASS, `ktx2` 0.5.0 reader-only, basis-universal native encode PASS in probe; Stage-1 uncompressed KTX2 writer is next implementation |

| Stage-1 texture cook `dabi_cook` (uncompressed KTX2 + linear mips) | VERIFIED (scoped) | 18 tests; Fox PNG -> 1024² KTX2/11 levels lead-verified (`file` identifies valid R8G8B8A8_SRGB; vkFormat 43) |

| BC7 Stage-2 cook (Desktop) | VERIFIED (scoped) | texture-compressor =0.2.4: Fox 1024² KTX2 BC7 1,398,528 B vs 5,592,840 B uncompressed (lead-verified); decode MAE≤8 gate; Mobile falls back uncompressed (ASTC Stage-3) |
| Blender converter worker `dabi_import_worker` (ADR-0007) | VERIFIED | lead re-run: cube.fbx -> 1964 B GLB -> asset_gallery render 52549 px; -Y autoexec-off, argv-only, timeout-kill, staged publish, fake-blender tests (28) |
| Automated golden comparison | VERIFIED | byte-exact on RTX 3070 (adapter-gated skip elsewhere) |

| `.dabipak` bundle v1 (in `dabi_assets::pack`) | VERIFIED (scoped) | 16 tests; deterministic sorted index, SHA-256 payload checks, overlap/OOB validation |
| egui editor-stack probe | VERIFIED (research) | egui 0.38 requires wgpu ^30 — NO wgpu-31-compatible release exists (compile probes A/B/C); ADR-0008 PROPOSED: manual egui-wgpu in our loop + workspace pin rollback 31→30.0.2 |

| Phase 3 editor shell (`dabi_editor`: egui 0.38 in `run_windowed_full` host) | VERIFIED (headless) / windowed IMPLEMENTED-UNVERIFIED | lead re-run smoke: shapes=22 renderer_ok=true on RTX 3070; clear sliders wired to real clear pass; GUI not launched (user-desktop proof pending) |

| Editor viewport mesh (orbit + imported GLB in egui) | VERIFIED (headless) / windowed IMPLEMENTED-UNVERIFIED | smoke viewport_nonclear=52549 (identical to samples), texture registration validation-clean on RTX 3070 |
| ASTC Stage-3 probe | VERIFIED (research) | ctt-astcenc 0.6.1 encode PASS (40.0 dB vs basis 37.2 dB), KTX2 ASTC_4x4_SRGB validated; GO for Mobile cook slice |

| ASTC 4×4 cook (Mobile path, ctt-astcenc) | VERIFIED (cook-side) | 10 new tests; Fox 1024² ASTC KTX2 1,398,528 B lead-verified; GPU upload unverified (no ASTC device on host) |
| Editor docking (egui_dock Viewport/Inspector tabs) | VERIFIED (headless) | smoke shapes=26 paint_jobs=4; tab-close-no-reopen documented v1 |

| `dabi doctor` CLI (rustc/cargo/blender/gpu/git/android/project) | VERIFIED | lead re-run: 6 ok 1 warn (android-sdk env unset); --strict exit1, --json valid |
| Editor Hierarchy + Inspector (real nodes, translation edit) | VERIFIED (headless) | smoke shapes=33 viewport 52549; Box/Fox hierarchy tests; node transforms not yet applied in viewport |
| Android toolchain discovery (lead, 2026-12-11) | VERIFIED (presence) | `~/Android/Sdk` EXISTS: platforms 34–37, build-tools 36/37, NDK 28.2.13676358, JDK 21 — doctor only probes env vars (documented contract); rust `aarch64-linux-android` target NOT installed yet |

| Editor asset browser (GLB listing + click-to-load) | VERIFIED (headless) | smoke shapes=40; replace-keeps-old-on-error semantics tested |

| Editor node world transforms in viewport | VERIFIED (headless) | Box smoke unchanged 52549 (identity world), Fox unchanged 5300 (mesh node is root w/o TRS, lead-note verified by agent JSON parse); inspector edits now visible next frame |

| Editor animation playback (samplers + posed viewport + transport) | VERIFIED (headless) | BoxAnimated two-time GPU renders differ 32566 px; Fox clips listed (skinning not evaluated, documented) |
| Rapier physics probe (Phase 4) | VERIFIED (research) | ADR-0009 ACCEPTED: pin rapier3d =0.36.1 enhanced-determinism; drop settle y=-0.500070, same-host bit-determinism PASS; dual-glam (0.33 via glamx vs workspace 0.34) flagged for impl slice |

| `dabi_physics` facade first slice (Rapier 0.36.1) | VERIFIED (scoped) | 10 tests: drop settle -0.50007, ECS sync+tick, awake bit-identical replay, CCD tunnel measured (off x=115 / on blocked −0.15 via `max_ccd_substeps` gate); dual-glam component-wise conversion |

| GPU skinning (dabi_render skinned pipeline + editor Fox walk) | VERIFIED (headless GPU) | rest-pose delta 0 px, Walk t=0.35 differs 1750 px (agent-measured); golden still byte-exact; lead smoke Fox skin_nonclear=5201 |
| Luau/mlua probe (Phase 4 scripting) | VERIFIED (research) | ADR-0010 ACCEPTED: mlua =0.12.3 [luau,vendored,send] no-JIT; CRITICAL: default FsRequirer reads sibling files — must replace require pre-sandbox; memory+interrupt probes PASS; piccolo rejected (not Luau) |

| `dabi_script` sandboxed Luau host (mlua =0.12.3) | VERIFIED (scoped) | 9 suites pass: VFS require (FsRequirer replaced, secret-file denial proven), 64MiB memory cap, 100ms interrupt (measured 100.05ms), dabi.* ECS bindings; world on worker thread (Send bounds documented) |

| `dabi_input` action maps (Tier 1) | VERIFIED (scoped) | 21 tests: chords/axes/contexts/rebind-conflicts/focus-lost |
| CLI `inspect` + `new` | VERIFIED | Fox inspect lead-verified (1 skin/3 anims/1728v); new project scaffold+scene load tests |

| `dabi_jobs` scoped pool v1 | VERIFIED (scoped) | 10 tests + doctest, 3× repeat-stable; structured scope, cooperative cancel, inline-after-shutdown |
| winit→input translation + WASD orbit (editor/gallery) | VERIFIED (headless) | feature-gated translator (26 tests winit mode); windowed runtime IMPLEMENTED-UNVERIFIED |

| Editor save-scene (`.dabiscene` sibling save) | VERIFIED (logic) / click UNVERIFIED | Box+Fox roundtrips in tests (skins/anims preserved); button click needs GUI run |
| `action_3d` headless sim sample | VERIFIED | lead re-run identical trajectory, grounded (-0.5001), bit-deterministic; script world separate (documented) |

| Editor `.dabiscene` load-back (save/load loop closed) | VERIFIED (headless) | smoke on saved dabiscene identical (52549); strict clippy after doc fix |
| Android aarch64 feasibility probe | VERIFIED (research) | leaf crates PASS plain; physics/import/script PASS with NDK CC/CXX/AR env; platform needs activity feature; scratch `.so` LINKED (ELF aarch64); device/ASTC/signing still BLOCKED |

| `dabi_anim` extraction (Tier-3 sampling/pose/skin) | VERIFIED | editor behavior identical (smoke counts unchanged); moved tests in new crate |
| Doctor Android-depth (sdk/target/java checks) | VERIFIED | lead re-run: 9/9 ok on host, --strict exit 0 |

| `dabi_runtime` desktop loop (posed+skinned playback player) | VERIFIED (headless) | lead smoke Fox identical to editor (5300/5201 cross-validated); windowed IMPLEMENTED-UNVERIFIED |

| Editor PIE physics play (isolated, discard-on-stop) | VERIFIED (headless) | Box settle y=-6.9e-5 measured; KNOWN deviation: skinned PIE normalization cancels rigid delta (bind-pose joints) — fix queued |
| Android APK (runtime cdylib, NativeActivity) | VERIFIED (emulator) | both ABIs signed/installed/launched on x86_64 AVD (-gpu host): rotating Box screencap diff 637,015 px/5s; arm64 via translation; swiftshader_indirect BLOCKED (host segfault on WGSL SPIR-V) |

| Editor undo journal (translation + scene-replace, Ctrl+Z/Y) | VERIFIED (headless) | drag-session capture via egui drag_started/stopped; PIE interplay documented |
| 2D sprite renderer (`SpriteTexture`/`SpriteRenderer` in dabi_render) | VERIFIED | 43 render tests, golden still byte-exact; tint is linear-space (187 not 127 — corrected with math in tests) |

| `platformer_2d` sample (tile sim + sprite view) | VERIFIED (headless) | lead re-run identical trajectory (goal at 600 steps, grounded); CPU-composite sprite workaround documented (draw_sprite clears per call) |
| Editor project open (`--project` .dabiproject→start scene) | VERIFIED (headless) | lead re-run: new scaffold (starter cube fix) smoke project=... viewport 52549; pure-empty scaffold failure documented pre-fix |

| Sprite batching (`draw_sprites` single pass) + platformer GPU tiles | VERIFIED (headless) | golden still byte-exact; CPU composite removed |
| `dabi export` (cook→.dabipak) + runtime load-from-pack | VERIFIED | lead re-run: pak smoke viewport_nonclear=52549; manifest types canonicalized in scene_types (editor duplicate parser = documented debt) |

| PIE skinning normalization fix | VERIFIED | proof-first: pre-fix delta error 2.0000064 → post-fix 9.98e-6; rest delta 1.0e-5 |
| Audio probe (cpal/symphonia) | VERIFIED (research) | ADR-0011 ACCEPTED with MPL linking condition (unmodified dep + NOTICE); cpal enumeration/build silent PASS, symphonia decode exact incl. FLAC=WAV checksum |

| `dabi_audio` first slice (decode/mixer/ring/cpal-sink) | VERIFIED (scoped) | decode exact (s16/32768 bit-exact, 9ch cap Err), mixer exact sums, SPSC ring scoped-thread proof; cpal runtime UNVERIFIED (build-only, never played) |

| Sprite batching (`draw_sprites` single pass) + platformer GPU tiles | VERIFIED (headless) | golden still byte-exact; CPU composite removed |
| `dabi export` (cook→.dabipak) + runtime load-from-pack | VERIFIED | lead re-run: pak smoke viewport_nonclear=52549 |
| Editor Alt-drag translation (journal-integrated) | VERIFIED (logic) | pointer-injection draw test; KNOWN visual limit: centre-fit re-centres translation away (freeze-fit fix next) |
| `dabi_commands` Tier-2 foundation (registry+journal) | VERIFIED (scoped) | 16 tests incl. rollback-failure broken policy; editor migration deferred (documented debt) |

| Viewport freeze-fit camera target | VERIFIED (headless) | GPU proof: +0.6x translation visible only with frozen centre (centre pixel exact clear vs mesh); auto-fit path byte-identical |
| Runtime-UI probe (taffy+cosmic-text) | VERIFIED (research) | ADR-0012 ACCEPTED (subtier 3b + alpha-blend prerequisite signed off); pins taffy =0.16.1, cosmic-text =0.19.0 |
| `dabi_render` sprite alpha-blend variant (ADR-0012 Decision 5) | VERIFIED | `SpriteBlend::{Replace,Alpha}` + `SpriteRenderer::new_with_blend`; `new`/`new_for_format` delegate Replace (golden byte-exact, editor 103 tests unchanged); alpha test measured centre [191,197,212,255] vs linear-derived [192,197,212,255] over clear [63,97,153,255] on RTX 3070/Vulkan |
| `dabi_ui` first slice (taffy layout + cosmic-text measure/shaping/atlas + offscreen HUD) | VERIFIED (headless) / windowed IMPLEMENTED-UNVERIFIED | 9 tests: sidebar 200+main 600@800, column stack, absolute badge (736,8); RTL mixed string 14 glyph draws (zero-width skipped); shelf atlas disjoint/full; HUD "Dabi" 711 non-clear px in text rect, red badge exact [255,0,0,255] @ (360,20), total 1511; 'L' orientation probe upright (throwaway, removed). No input/focus/IME/i18n; free fns recreate FontSystem+atlas per call, UiRenderer owns state (atlas page still re-uploaded per render) |

| Physics character controller (kinematic capsule) | VERIFIED (scoped) | position-based kinematic (source-verified); walk/land/wall/slope/ceiling measured; no step-up (autostep None documented) |
| Editor undo onto `dabi_commands` | VERIFIED (headless) | tolerant-OOB semantics documented; dual counters (journal revision vs model_generation) |
| Editor windowed runtime (lead 12s survival run) | IMPLEMENTED-UNVERIFIED (visual) | timeout-killed at 12s (exit 124), surface_compatible=true Vulkan, no crash; no screenshot tool on host — visual confirmation pending |

| `dabi_ui` slice 2 (hit-test/focus/button events) | VERIFIED (headless) | GPU hover Δ+17 measured; Button id in ElementKind (adaptation documented) |
| Canonical audio (AudioData + WAV import + export passthrough) | VERIFIED (scoped) | strict header validation; inspect/export lead-tested by agent manual runs |

| Runtime audio playback (mixer→ring→cpal sink) | VERIFIED (offline) / sink UNVERIFIED | smoke audio fields 0/0 on Box; rate-mismatch → NullSink fallback documented; never played a sound in tests |
| `dabi export --bundle` (runtime binary copy) | VERIFIED | bundled binary smoke on pak 52549 (agent manual runs); locate-fail writes nothing; not a stripped release |

| Editor material inspector + script panel | VERIFIED (headless logic) | material edits journal-integrated + live viewport color; script run via ScriptHost (separate world documented), logs in UI |

| Multi-mesh rendering (`NodeData.skin` + editor/runtime every-mesh draws) | VERIFIED (headless) | Box/Fox smokes byte-identical (52549; 5300/5201 both apps); BoxAnimated viewport 34348→52456 (inner+outer) in editor AND runtime smokes; single union-fit camera, per-node skin via stored `node.skin`, `draw_meshes` first-Clear/rest-Load; golden byte-exact; windowed paths IMPLEMENTED-UNVERIFIED (no GUI) |

| Viewport gizmo-lite (world-axis drag handles) | VERIFIED (headless logic) | pointer-injection + projection tests; orientation assumption documented (GUI-unverified, 1-line flip risk) |

| Editor rotation/scale inspector (Euler+scale journal commands) | VERIFIED (headless) | glam EulerRot YXZ source-verified; gimbal caveat tested |
| Web/wasm probe (Phase 6) | VERIFIED (research) | ADR-0013 ACCEPTED: WebGL2 fallback screenshot PASS headless Chromium (480k px exact clear); WebGPU headless BLOCKED; limits/async-entry traps documented |

| `dabi_ui` TextInput (focus/chars/backspace/submit) | VERIFIED (headless) | GPU placeholder-vs-value brightness ordering measured; IME/caret-move deferred documented |
| Web runtime slice (wasm + WebGL2 fallback) | VERIFIED (headless Chromium) | build_web.sh --verify PASS (clear 32%, red 286k px, rotating demo); WebGPU execution BLOCKED headless; async spawn_app entry + limits negotiation landed |

| Web content loading (`fetch()` .dabipak via `?scene=`) | VERIFIED (headless Chromium) | pak phase distinguishable (red<1000 gate, starter cube gray); 404 fallback to embedded demo with status text |
| `dabi_ai_protocol` Tier-2 foundation (21-tool catalog + proposal machine) | VERIFIED (scoped) | 29 tests; no provider impls yet (trait contract only) |

| Script input bindings (host-fed snapshot) | VERIFIED (scoped) | measured Lua tostring pins; unlisted actions invisible to scripts (sandbox surface control) |
| OpenAI-compatible provider (feature-gated ureq) | VERIFIED (loopback stub) | lead re-run --features provider-ureq: 39 pass; default build has zero ureq in tree; key never logged (redacted Debug) |

| Canonical scene physics bodies + runtime stepping | VERIFIED (headless/logic), windowed IMPLEMENTED-UNVERIFIED | additive `bodies: Vec<BodyDef>` (serde-default, `body_count()`), legacy JSON still loads empty; `build_runtime_physics`/`step_runtime_physics` (0.25s clamp, 5-step cap, editor-PIE mirror) + draw world override via `physics_worlds` in `runtime_mesh_draws` (skin normalization stays posed-reference so the rigid delta is not cancelled — editor PIE algebra); measured settle ball centre y=-0.50007 (expected -0.5±0.06); deterministic bit-identical re-runs; runtime smokes Box/Fox/BoxAnimated counts unchanged (52549 / 5300+5201 / 52456) + `bodies=0`, synthetic bodies scene `bodies=1`; invalid body data is fatal at windowed startup. Literal fixes: `dabi_import` (3), `dabi_cli` starter scene, `dabi_scene` roundtrip test. Limits: ball/cuboid node bodies only, no joints/character in runtime loop v1, no GUI launched |

| AI runner multi-turn loop (policy/budget gates) | VERIFIED (scoped) | loopback E2E incl. round-2 echo; assistant-echo approximation documented |
| Scene physics bodies + runtime stepping | VERIFIED (headless) | settle -0.50007 measured; skin-reference deviation (posed normalization) documented+tested |

| PBR pipeline v1 (`dabi_render`, metallic-roughness GGX) | VERIFIED (scoped) | white ceramic PBR 157 vs lambert 206 measured; metals near-black without IBL (documented); golden untouched |
| Editor AI panel (ASK mode, read-only tools) | VERIFIED (headless logic) | worker-thread runner + channel polish; windowed click path IMPLEMENTED-UNVERIFIED; no network in tests |

| PBR wiring (material fields + GLB fill + editor/runtime PBR draws) | VERIFIED (headless) | Box glTF metallic 0.0 measured; skinned scenes stay lambert whole-frame (documented); runtime local decode (ctt wasm rejection workaround) |

| AI interactive approvals (approver callback + editor bridge) | VERIFIED (headless) | channel bridge proven in threaded tests; windowed click path UNVERIFIED; mutations still rejected in-band (next slice) |

| AI mutation execution (approved apply/undo on main thread) | VERIFIED (headless) | threaded bridge test: apply mutates live doc + undo restores; stale-node revalidation proven |
| PBR ACES tonemapping + exposure | VERIFIED (scoped) | ceramic 157→184 measured; exposure 8.0 → 249 (shoulder, no clip); fallback magenta exact |

| PBR IBL gradient env (metals lit) | VERIFIED (scoped) | metal centre [1,1,1]→[227,228,230]; env=0 restores pre-IBL bytes |
| Networking probe (Phase 8) | VERIFIED (research) | ADR-0014 PROPOSED: custom UDP primary, QUIC seam; PacketSim bands measured |
| Gizmo rotation (Shift+drag axis) | VERIFIED (headless logic) | KNOWN BUG (E16): gizmo placement double-applies node world — fix next |
| action_3d windowed character view | VERIFIED (headless) | controller-unified sim (final y=-0.1903 measured); window IMPLEMENTED-UNVERIFIED |
| UI caret movement (Home/End/Delete/click-position) | VERIFIED (headless) | unicode char-index cursor; click-position via prefix shaping |
| CLI `run` + release strip | VERIFIED | release runtime 12MB vs 289MB debug (lead-verified sizes) |

| Gizmo placement fix (fit-only MVP) | VERIFIED (headless) | regression test: translated-node origin projects centre (400,300) vs old double-transform (2512,300) |
| `dabi_net` first slice (UDP transport + PacketSim + reliable lane) | VERIFIED (scoped) | 31 tests; virtual-time E2E 50/50 in-order under 2% loss; contiguous-ack bug found+fixed during slice |

| Arena replication sim (snapshot codec + 8-client headless) | VERIFIED (headless) | lead re-run identical: max_divergence 0.009953m, snapshots 94–100/100, bit-deterministic |
| Directional shadow map (PBR key light, PCF) | VERIFIED (scoped) | shadow pixel [115,118,123] vs lit [230,230,230] measured; existing PBR pixels unchanged (bias+front-cull) |

| Physics joints (fixed/spherical) | VERIFIED (scoped) | pendulum distance 2.0001 measured; fixed-frame coincidence semantics pinned by tripwire test |
| UI caret movement + virtual list + particles + audio buses/pan | VERIFIED (headless) | caret unicode/click tests; list virtualization GPU-verified; particle centroid measured; pan center-unity deviation documented |
| Prefab system v1 (types/scene/editor instantiate+extract) | VERIFIED (headless) | remap-exact instantiate tests; skin extraction all-or-nothing documented |
| Runtime manifest-guided pak load | VERIFIED (headless Chromium) | decoy-beating guided load + strict corrupt-manifest tests |

| Snapshot delta compression (`dabi_net`) | VERIFIED (scoped) | arena-size win asserted (392B full vs 64B delta); baseline-mismatch strictness + 60-tick resync |
| Terrain synthesis (`dabi_render::terrain`) | VERIFIED (scoped) | deterministic value-noise heightfield; winding/normals/UV pinned; GPU smoke 35k px |
| Runtime spatial audio (camera-relative pan/gain) | VERIFIED (offline) | gain post-scale documented; pan inert for prepared mono/stereo in v1 (mixer-rate design) |
| UI themes (colors-only `Theme`) | VERIFIED (scoped) | default theme bit-identical to legacy consts (computed hover/pressed) |
| Prefab override editing (Inspector) | VERIFIED (headless) | add/remove/set override commands journaled; remove-does-not-revert documented loud |

Workspace gate: 1206 tests pass, clippy -D warnings clean (lead run 2026-12-11).

DONE: wgpu rollback 31.0.1 → 30.0.2 executed + re-verified (382 tests then,
golden byte-identical, renders identical 52549 px); ADR-0008 ACCEPTED,
ADR-0003 amended. API deltas fixed: `TextureFormat::is_srgb` (was
`has_srgb_suffix`), `TextureDescriptor` field removed.

## Next action

Arena delta adoption (snapshot_any in arena_mp transport), terrain physics
heightfield collider + editor terrain preview, and reflection foundation
design (`dabi_reflect` Tier-1) — parallel candidates next. GPU ASTC upload
remains blocked (no ARM device; emulator translation only). Windowed runtime
still needs user-desktop confirmation.

## 2026-08 (joint gate) — reflect + heightfield + arena delta adoption + CLI run
- Status: mixed (reflect/heightfield/arena VERIFIED scoped; full gate below = VERIFIED).
- VERIFIED FULL GATE (lead-run): cargo fmt --check OK; clippy --workspace
  --all-targets -D warnings clean; cargo test --workspace = 1264 passed, 0
  failed; cargo check --workspace --locked OK; wasm32 runtime check OK.
- dabi_reflect crate (17 tests): runtime type registry (TypeInfo/TypeDef,
  field registration, value enum) — Tier-1 crate existence VERIFIED.
- dabi_physics heightfield collider (tests/heightfield.rs) VERIFIED.
- samples/arena_mp adopts delta snapshots (max_divergence 0.023163 m delta
  mode, bit-deterministic re-run) VERIFIED.
- CLI run/release paths improved (crates/dabi_cli changes) — included in
  the 1264-test gate above.
- Next: editor reflect integration, gizmo scale handle, iOS/macOS probes,
  multiplayer server binary, AI retrieval, runtime terrain proof.

## 2026-08 (joint gate) — reflect inspector, gizmo scale, real-socket arena, terrain runtime, AI retrieval, doctor targets
- Status: VERIFIED (full gate below, lead-run). 6 parallel agents, each
  scoped-verified by the lead before this gate.
- VERIFIED FULL GATE (lead-run): cargo fmt --all -- --check OK; clippy
  --workspace --all-targets --locked -D warnings clean; cargo test
  --workspace --locked = 1310 passed, 0 failed (was 1264); cargo check
  --workspace --locked OK; wasm32-unknown-unknown runtime check OK.
- Editor inspector is now dabi_reflect-driven (NodeData/MaterialData
  registered; hybrid: TRS/color keep existing journaled widgets, generic
  reflected fields render via registry setters) — 7 new tests VERIFIED.
- Gizmo Scale mode (Ctrl+drag axis = per-axis, centre handle = uniform,
  clamp 0.01..=5.0, one undoable transaction per gesture, bit-identical
  undo) — 12 new tests VERIFIED. Windowed pointer feel UNVERIFIED.
- samples/arena_mp real UDP server/client modes over loopback (bounded,
  idle-timeout exit): 2-client x 120-tick test, client-vs-server
  divergence 0.061/0.113 m (< 0.5 m headless threshold, not loosened);
  separate-process CLI smoke exit 0 (0.164 m). Server-vs-reference
  0.32-0.36 m printed, not asserted (input-timing, honest limit).
- Terrain runtime proof: build_terrain_demo_scene + PBR offscreen draw,
  measured viewport_nonclear=16137/65536 (256x256, RTX 3070 headless).
  Terrain persistence in .dabiscene/pak needs a scene-format field (later).
- dabi_ai_protocol retrieval: std-only BM25-lite index over PROGRESS.md,
  docs/adr, docs/research, crates/*/src symbol lines; deterministic;
  RetrievalContext -> system chat message hook (runner auto-injection is
  a follow-up). 9 new tests VERIFIED.
- dabi doctor now reports 6 toolchain targets (wasm/android INSTALLED,
  Apple NOT INSTALLED on this Linux host; probe failure = UNKNOWN, never
  faked). docs/adr/0015-apple-platforms.md: Apple BLOCKED until macOS host.
- Lead fix in this slice: clippy assert_is_empty x2 in
  crates/dabi_editor/tests/reflect_inspector.rs.
- Known pre-existing (not introduced here): cargo doc -D warnings fails
  on unresolved links in runner.rs/lib.rs (feature-gated provider) —
  fix separately; not part of the workspace gate.
- Next: editor project hub + reflect-driven component add, terrain scene
  format field, runner retrieval auto-injection, windowed visual sign-off
  on user desktop, real ARM device test when hardware is available.

## 2026-08 (joint gate) — editor hub, terrain format field, AI runner retrieval, vehicle, USD importer, benches
- Status: VERIFIED (full gate below, lead-run). 6 parallel agents, each
  scoped-verified by the lead before this gate.
- VERIFIED FULL GATE (lead-run): cargo fmt --all -- --check OK; clippy
  --workspace --all-targets --locked -D warnings clean; cargo test
  --workspace --locked = 1364 passed, 0 failed (was 1310); cargo check
  --workspace --locked OK; wasm32-unknown-unknown runtime check OK.
- Editor project hub: shown iff no project loaded; recents in-memory
  (dedupe/most-recent-first/cap 8, missing paths marked, retry-on-click);
  Open-project text field reuses the --project load path exactly;
  Create button honestly disabled ("use dabi new"). 9 new tests VERIFIED.
  Deferred: persistent recents, in-editor create wiring, close-project.
- TerrainSpec persisted on SceneFile (additive #[serde(default,
  skip_serializing_if=None)] within format v1, ADR-0005 pattern);
  legacy .dabiscene without the key loads None and re-serializes without
  it. Runtime expands spec -> mesh node on .dabiscene and .dabipak paths
  (load_scene_from_scene_file); terrain-only scenes now load there.
  Limit: dabi_scene::save_scene(&CanonicalScene) still drops the spec
  (envelope-blind) — editor/save-path follow-up.
- AiRunner retrieval injection: RetrievalConfig { Arc<Retriever>, top_k },
  opt-in, default None; injects one system message at position 0 before
  round 1 (latest user message as query, insert-once semantics, never
  duplicated); existing runner_loop tests unmodified. 6 new tests.
- Vehicle: rapier3d 0.36.1 DOES ship DynamicRayCastVehicleController
  (src/control/ray_cast_vehicle_controller.rs) — used via facade
  (VehicleSpec/VehicleControls, spawn_vehicle/set_vehicle_controls/
  vehicle_position/...). Measured: settle y=1.0366, 5 s full throttle
  -60.55 m @ 19.4 m/s, steer heading +1.007 rad no flip, brake to
  0.00003 m/s, parked drift exactly 0.0, bit-deterministic. 9 new tests.
- USD ASCII importer (dabi_import::usd): hand-written std-only parser for
  the .usda subset (Xform/Scope/Mesh, translate/rotateXYZ/scale,
  points/counts/indices fan-triangulated, optional vertex normals +
  primvars:st incl. indexed; Camera/Material subtrees skipped; binary
  USD -> typed error). 16 new tests; cube probe: 8 verts/12 tris via
  `dabi inspect` (lead wired "usda" dispatch in run_inspect).
- Benches: criterion 0.8.2 (workspace pin reused) snapshot_codec
  (encode 261 ns / decode 440 ns / delta ~1.1-1.8 us, 32 entities,
  --quick) + retrieval (build ~13-34 ms noisy, query 47 us-5.7 ms,
  200 docs, --quick estimates). Cargo.lock: +criterion edges only.
- Next: editor terrain authoring + dabi_scene envelope-aware save,
  persistent editor recents/settings, windowed visual sign-off on user
  desktop, real ARM device test, cargo doc link fixes (pre-existing).

## 2026-08 (joint gate) — terrain authoring, editor settings, doc hygiene, vehicle sample, USD materials, audio occlusion, steer-sign fix
- Status: VERIFIED (full gate below, lead-run) except workspace
  `cargo doc -D warnings` (59 diagnostics remain in editor/scene/
  runtime/samples doc comments — owned follow-up next round).
- VERIFIED FULL GATE (lead-run): cargo fmt --all -- --check OK; clippy
  --workspace --all-targets --locked -D warnings clean; cargo test
  --workspace --locked = 1413 passed, 0 failed (was 1364); cargo check
  --workspace --locked OK; wasm32 runtime check OK.
- dabi_scene envelope API: save_scene_file/load_scene_file_envelope (+
  json helpers); save_scene delegates (terrain=None, byte-identical).
  Editor terrain authoring: TerrainSpec state, Add/Remove + sliders,
  save button writes envelope, open_scene_envelope pair for host path.
  Limits (honest): not undo-journaled, other load paths leave spec
  untouched (documented stale-spec hazard), base_color not UI-editable.
- Editor settings persistence: settings.json (serde_json already a dep),
  XDG_CONFIG_HOME > HOME/.config > temp fallback; atomic tmp+rename
  save; load fail-soft + normalized; record_recent on successful hub
  open only. Hermetic test heuristic in default_settings_path (cargo
  test exes get temp path) — remove once legacy hub tests migrate to
  new_with_settings_path.
- Doc hygiene: 51+ diagnostics fixed in ai_protocol/import/input/cli/
  render/net/script/physics doc comments (real links corrected where
  possible, private/feature-gated targets demoted to text — no allows).
  cargo doc passes per-package for those incl. ai_protocol +/- ureq.
  Remaining 59: dabi_editor 23, dabi_runtime 20, dabi_scene 9,
  samples 7 (listed in the doc-fix agent report; next round).
- samples/vehicle_drive: heightfield course via real dabi_input wiring,
  DRIVE_OK final (-28.1511, 0.9535, -12.6932), 0.0003 m to target,
  max 13.24 m/s, heading 1.7022 rad, upright, no airborne. 5 tests.
- STEER SIGN FIX (lead, probe-verified): facade steer=+1 actually yawed
  RIGHT (forward.x=+0.077 @20 ticks); the vehicle slice's end-state
  measurement had misread a >180deg rotation. Removed the facade
  negation (now +1 = left as documented), corrected the physics test
  comment, removed the sample's compensating negation + flipped its
  pinned input-mapping assertion. Probe file deleted after verification.
- USD materials: UsdPreviewSurface diffuse/opacity/metallic/roughness ->
  MaterialData (GLB-mirrored defaults), material:binding with ancestor
  inheritance + purpose fallback, deferred resolution (forward refs
  work), non-preview skipped, unresolved -> per-target diagnostic.
  `dabi inspect` probe: materials=1. 12 new tests (usda total 28).
- Audio occlusion: new PhysicsWorld::raycast (only public query in the
  facade — mirrors vehicle QueryFilter pattern); runtime multiplies
  spatial gain by OCCLUDED_GAIN=0.25 when a hit lands >0.5 m short of
  the emitter (0.05 m numerical guard); old update_spatial delegates
  with None (bit-identical). Measured 0.5714 -> 0.1429 through a wall.
- Next round: doc-fix-2 (editor/scene/runtime/samples), web pak terrain
  verify, net session token, editor script attach (PIE), sprite anim
  clips, runtime draw-list bench.

## 2026-08 (joint gate) — doc hygiene complete, web terrain end-to-end, net token, script attach, sprite anim, runtime bench + O(n2) finding
- Status: VERIFIED (full gate below, lead-run) INCLUDING workspace
  `cargo doc -D warnings` (exit 0 — first time fully green).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1452 passed, 0 failed (was 1413); check --locked OK;
  wasm32 check OK; RUSTDOCFLAGSdoc --workspace --no-deps exit 0.
- Doc-fix-2: remaining 59 diagnostics fixed (51 demoted private links
  verified by grep, 8 corrected incl. NodeData::prefab_source path;
  platformer PLAYER_HALF_X/Y rewritten to the real PLAYER_HALF const).
  No allows added anywhere.
- Web terrain end-to-end: web agent extended tools/build_web.sh with a
  terrain phase that FAILED LOUDLY because `dabi export` dropped
  TerrainSpec (envelope-blind load_scene -> terrain=None). Loader
  itself proven by handwritten-pak probe (21.64% non-clear). LEAD FIX:
  run_export_core now loads load_scene_file_envelope and serializes
  scene_file_to_json; regression unit test
  export_preserves_terrain_spec_in_packed_scene added. Re-run:
  build_web.sh --verify ALL PASS (terrain: terrain_present=True,
  103863 non-clear px 21.64%, pale-green 63852, red 0; WebGL2/
  SwiftShader backend honestly reported).
- Net session token: PacketKind::Hello=3 (byte 2 still BadKind),
  SessionToken XOR-compare + redacted Debug, opt-in gate in
  UdpTransport::poll_recv (hellos consumed by gate, stats counters,
  re-hello idempotent/non-revoking documented). Admission-only,
  plaintext — NOT authentication/encryption (rustdoc states this).
  13 new tests; arena_mp API compat verified unmodified.
- Editor script attach: per-entity Luau attachments (session-only,
  deduped, missing-file rejected), one ScriptHost per attachment,
  wrapper-chunk entity binding bridge (dabi_script has no injection
  API) via %.17g TRS log round-trip, PIE ticks at FIXED_DT, errors
  contained per-script (disable + pie_error), document never mutated
  (bit-exact restore proven). Measured dx=0.5 over 30 ticks. 9 tests.
- Sprite anim: SpriteAnimClip/SpriteAnimMode (Once/Loop/PingPong,
  f64 step math) in dabi_render + runtime headless smoke helper
  (runtime has no sprite scene path — documented). Pixel proof:
  t=0 red [255,0,0], t=0.5 green [0,255,0], loop-period identical.
  11+5 tests.
- Runtime draws bench (criterion --quick): 100 nodes 140.93 ns/node,
  1000 -> 732 ns/node, 10000 -> 12.37 us/node (124 ms). FINDING:
  scene->draws is O(n^2) — dabi_anim::world_from_locals rebuilds
  parent_map (O(n) alloc) per node. Fix is Round 5 slice #1.
- Next round: parent_map hoist fix, editor settings-hub test migration
  (drop hermetic heuristic), script persistence in scene?, USD texture
  inputs, graded occlusion, arena token wiring (opt-in CLI flag).

## 2026-08 (joint gate) — O(n2) fix, settings hermeticity, script persistence, USD textures, graded occlusion, arena tokens
- Status: VERIFIED (full gate below, lead-run, incl. cargo doc).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1488 passed, 0 failed (was 1452); check --locked OK;
  wasm32 check OK; workspace cargo doc -D warnings exit 0.
- Perf fix (bench-proven): dabi_anim::world_transforms resolves all
  node worlds in one iterative O(n) pass (bit-exact vs old per-node
  world_from_locals incl. cycles/self-loops/missing parents/truncated
  locals); runtime_mesh_draws_with_pose + editor compute_mesh_draws +
  skin_matrices switched to it. Bench --quick 10000 nodes:
  123.7 ms -> 1.247 ms (~125 ns/node flat); 10000-deep chain 1.704 ms.
  Residues: skin_matrices still O(entries x n); editor
  static_union_bounds still per-node (fit-freeze only); huge cycles
  keep deliberate O(k^2) matmuls for bit-exactness.
- Editor settings: hermetic test-harness heuristic DELETED;
  editor_hub tests migrated to new_with_settings_path (0 new() left);
  double-run + XDG pollution checks pass, real config untouched.
  Residue: lib/terrain/gizmo/reflect tests still call new() (read-only
  seeding, inert — migrate in a later round for full hermeticity).
- Script persistence: SceneFile.scripts (additive v1, skip-if-empty,
  byte-identical legacy) of ScriptRef{node_name, script_path};
  Inspector save writes refs (index->name), envelope open restores by
  first-match name through attach_script validation (envelope-is-
  truth replacement; unresolved/missing counted into
  script_attach_error). Editor gained direct dabi_scene_types dep.
- USD textures: diffuseColorTexture asset -> External TextureData
  (OBJ-identical construction; dedupe by path; document-order indices;
  ../verbatim preserved — OBJ's path-safety rejection NOT mirrored,
  flagged: apply map_kd_path_is_safe policy to USD paths next round).
  `dabi inspect` probe textures=1.
- Graded occlusion: 3-ray fan (listener +/- right-perpendicular*0.35m
  converging on emitter), multiplier 1-f*(1-0.25); fully-blocked stays
  exactly 0.25 (v1 compatible), half-block measured exactly 0.75.
  Parallel/degenerate right -> centre-ray fallback (old tests pin it).
- Arena tokens: arena_mp server/client --token flags (empty=usage 2,
  secret never printed), hello before inputs, stats surfaced in
  SERVER_OK/CLIENT_OK; wrong-token CLI client exits 1 with
  snapshots_applied=0; headless sim output byte-identical
  (max_divergence=0.023163). real_socket.rs gained compile-only
  None adaptations (no logic change).
- Lead note: one agent saw a transient SIGSEGV in runtime sprite_anim
  GPU tests under parallel load; isolated + combined reruns passed
  5/5 — treated as flaky Mesa/EGL, watch at future gates.
- Next: static_union_bounds O(n) follow-up, USD texture path safety,
  remaining new() hermeticity migration, windowed visual sign-off
  (user desktop), real ARM device test when available.

## 2026-08 (joint gate) — editor fit O(n), USD path safety, full test hermeticity, skin worlds reuse, WebGPU probe, Android terrain LIVE
- Status: VERIFIED (full gate below, lead-run, incl. cargo doc).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1504 passed, 0 failed (was 1488); check --locked OK;
  wasm32 check OK; workspace cargo doc -D warnings exit 0. One
  pre-existing flake observed: dabi_cli
  run_scene_fake_runtime_records_argv... failed once under parallel
  load, passes isolated and on re-run (watch at future gates).
- Editor static_union_bounds: single world_transforms resolution
  (was per-node node_world_matrix O(n2)); hand-computed midpoint
  [12,2,1] equivalence test bit-exact; remaining node_world_matrix
  callers are single-shot (documented).
- USD texture path safety: OBJ map_kd_path_is_safe predicate reused
  via pub(crate) (one visibility line in obj.rs); unsafe USD paths
  (../, absolute, drive, %, ://, backslash) -> no entry + per-material
  diagnostic; safe paths preserved verbatim incl. ./ segments.
- Test hermeticity complete: all 86 lib mod-tests + 17 integration
  EditorState::new()/default() sites migrated to
  new_with_settings_path temp helpers; grep proofs 0 in tests;
  double-run + XDG pollution checks pass; real config untouched.
  (Lead fixed the last 2 sites in static_bounds_equiv.rs.)
- Skinning: dabi_anim::skin_matrices_with_worlds added (skin_matrices
  delegates, single implementation); runtime + both editor branches
  pass per-conversion worlds (O(entries x n) residue gone from draw
  conversion); 7 bit-exact equivalence tests; Fox/BoxAnimated pixel
  counts unchanged.
- WebGPU probe (ADR-0013 addendum + build_web.sh webgpu_probe
  section): runtime DOES attempt WebGPU first (platform
  new_instance_with_webgpu_detection); Chromium 158 headless exposes
  an adapter ONLY with --enable-unsafe-webgpu (google/swiftshader,
  device 0xc0de with developer-features) but the headless swapchain
  backing is broken (SharedImageBackingFactory error) -> black
  canvas on every flag combo. VERIFIED-negative; probe section is
  informational (never fails script), flip-to-gate condition doc'd.
  WebGL2 fallback remains the verified render path; full
  build_web.sh --verify still exit 0.
- ANDROID TERRAIN LIVE (lead fix after agent found android_main
  never loaded any pak — unconditionally embedded demo): runtime
  now embeds an optional pak at build time (DABI_ANDROID_PAK ->
  build.rs -> include_bytes -> android_initial_scene_with ->
  load_scene_from_pak_manifest, embedded fallback with error label);
  verify_android_terrain.sh builds terrain APK via
  build_android_apk.sh with env set (no zip surgery). End-to-end:
  logcat "android_main packed scene (meshes=1, source=<pak>)",
  RTX 3070/Goldfish Vulkan; screenshot 1080x2400 pale-green below
  status bar 822,909 px, red 0, VERIFY PASS exit 0. Limits:
  compile-time pak (rebuild to change), emulator x86_64 API37 only,
  debug-signed, no physical ARM yet.
- Next: windowed visual sign-off on user desktop (editor/runtime),
  physical ARM device run when available, remaining polish backlog
  (skin_matrices worlds for legacy viewport helper, script plugin
  persistence beyond envelope, QUIC seam decision revisit).

## 2026-08 (joint gate) — world-resolution audit complete, editor bench, PIE vehicle, save slots, dabi new --terrain, plugin/QUIC ADRs
- Status: VERIFIED (full gate below, lead-run, incl. cargo doc).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1530 passed, 0 failed (was 1504); check --locked OK;
  wasm32 check OK; workspace cargo doc -D warnings exit 0.
- World-resolution audit: fixed TWO more hot sites — editor
  viewport_skin_matrices internals (was double O(n) resolution per
  call; now one world_transforms + skin_matrices_with_worlds,
  bit-exact equivalence test) and runtime build_runtime_physics
  (per-body node_world_matrix loop -> worlds hoisted). Remaining
  production world_from_locals/node_world_matrix/skin_matrices calls
  are all classified COLD single-shot (per-frame single-node paths
  noted: viewport_world_per_pixel, main.rs mesh_node_snapshots).
- Editor bench (criterion --quick): compute_mesh_draws via pub
  viewport_mesh_worlds — static 84-89 ns/node flat (100/1000/10000),
  chain 99 ns/node, posed Fox 3.59 us; same band as runtime bench.
  Bare private core not benchable (documented in bench header).
- PIE vehicle: spawn/remove in PIE toolbar (VehicleSpec::default()
  on existing PieWorld ground, top recorded at build), WASD+Space
  via pure vehicle_controls_from_keys (egui poll, text-focus guard
  zeroes controls), controls set before step_fixed, chassis drawn
  as appended MeshDraw (node_index None) with union refit. Measured:
  spawn [3.5,4.0274,0] settle y 3.5366, W 150 ticks -> z -18.69 m
  @13.21 m/s, brake -> 0.0000355 m/s; stop bit-exact discard.
  Limits: WASD orbit overlap v1, not persisted, vehicles not
  script-attached. 5 tests.
- Runtime save slots v1 (library-only): RuntimeSaveData v1
  {scene_source, orbit{yaw,pitch}, clip_index, playhead_secs}
  (playing deliberately not persisted), strict read (version/
  finite/negative checks), atomic tmp+rename write (no fsync
  claim), sanitized slot names [A-Za-z0-9_-]{1,64}, list_saves.
  Hand-rolled over serde_json::Value (runtime has no serde derive
  dep — no dep added). 15 tests. CLI save-on-exit = follow-up
  (needs player_callbacks handle; documented).
- dabi new --terrain: flag plumbing (idempotent bool, =value is
  usage error), envelope-aware scaffold write (byte-identical
  without flag — pinned by test vs save_scene bytes), human line
  appends terrain note. 4 new CLI tests (121 CLI total).
- ADRs (PROPOSED, lead decision pending): 0016 plugin ABI —
  script-first now, wasmtime 51.0.1 (verified online) only as
  future off-by-default feature w/ triggers; native cdylib loading
  rejected for third-party. 0017 QUIC — keep custom UDP primary;
  quinn 0.11.12 behind Transport seam, flip triggers T1-T4 named.
  All version claims sourced 2026-12-12 in-doc.
- Next: CLI save-on-exit wiring, orbit/vehicle key split in PIE,
  windowed visual sign-off (user), physical ARM (user hardware).

## 2026-08 (joint gate) — save-on-exit, PIE orbit split, skinned bench, arena cap, anim transport scrub, import worker --serve
- Status: VERIFIED (full gate below, lead-run, incl. cargo doc).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1577 passed, 0 failed (was 1530); check --locked OK;
  wasm32 check OK; workspace cargo doc -D warnings 0 errors.
  KNOWN FLAKE (recurring): dabi_runtime sprite_anim GPU tests
  SIGSEGV under parallel load (Mesa EGL); passes isolated every
  time (5/5). Watch: consider adapter-probe guard or serial test
  flag for that binary in a future round.
- Save-on-exit: Arc<Mutex<Option<RuntimeSaveData>>> cell captured by
  draw closure (per-frame snapshot, only when enabled);
  run_windowed_loaded_scene_with_save validates slot BEFORE window,
  finalizes only after clean loop exit (window error wins, no save);
  finalize_save take-semantics (2nd call no-op). main.rs
  --save-slot/--slot-dir (exit 2 usage combos, exit 1 invalid slot).
  Desktop-only v1 (android/wasm pass None). 8+2 tests; windowed run
  IMPLEMENTED-UNVERIFIED (desktop sign-off pending).
- PIE orbit split: keyboard_orbit_suppressed(pie, vehicle_live) —
  WASD suppressed only when PIE+vehicle; arrows still orbit while
  driving (per-direction physical-key reads); mouse/R untouched.
  Measured yaw/pitch bit-identical under WASD while driving.
- Skinned bench: shared-skeleton synthetic fixtures (J=16):
  skinned_100/1000 entries ~=216-263 ns/entry (~13.5-16.5 ns/joint
  matrix) quick-mode under load; flat cases unchanged ~79-90 ns/node.
- Arena max-clients: RealServerConfig.max_clients (0=unlimited),
  sticky admission by distinct payload client-id within 0..8 wire
  range, rejected_over_cap counter separate from decode drops,
  expected>max bind validation, --max-clients CLI (exit2 on bad).
  Token layering pinned by test (net gate first, arena cap second).
- Anim transport: probe found full transport pre-existed
  (EditorState.playback + advance_playback mirroring runtime);
  added set_anim_time scrub (clamp semantics, preserves playing),
  stale-time pre-clamp on clip swap, "t / duration" label. 10 tests;
  mid-clip pose differs bit-wise (max delta 2.52).
- Import worker: probe found complete Blender converter binary
  (not a stub). Added --serve NDJSON mode (run_worker loop in new
  lib.rs/serve.rs): per-job dispatch mirroring run_inspect exactly
  (incl. obj sibling-MTL + explicit format=usd extension), bad line
  -> error line + continue, EOF exit 0. Parity vs dabi_cli inspect
  asserted (Box.glb identical counts). Editor consumption of
  --serve = follow-up. ARCHITECTURE.md tier table stale (lead-level
  refresh noted, not edited here).
- Lead fix: import_worker lib.rs broken [`main`] doc link demoted.
- Next: sprite_anim EGL flake hardening, editor --serve consumption,
  windowed sign-off (user), physical ARM (user hardware), ADR
  adoption decisions (0016/0017 PROPOSED — user/lead call).

## 2026-08 (joint gate) — sprite flake mitigation, editor worker import, ARCH refresh, net property tests, pak inspect, import benches
- Status: VERIFIED (full gate below, lead-run, incl. cargo doc).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1601 passed, 0 failed (was 1577); check --locked OK
  (16s cold-ish); wasm32 check OK; workspace cargo doc 0 errors.
- Sprite GPU flake: 3 GPU fns merged into ONE sequential test
  (stages w/ prefixed asserts, coverage verbatim); render file has
  1 GPU fn (untouched). Repro 9/9 clean pre-mitigation; stress 5x +
  9/9 concurrent clean post. Hypothesis PLAUSIBLE not confirmed
  (docs/research/sprite-gpu-test-flake.md). nextest not installed.
- Editor consumes import worker: serve protocol +include_scene
  (absent => byte-identical legacy responses; wrong-type => per-job
  error). Editor: per-import spawn, writer/reader threads + mpsc,
  generation-guarded apply via loaded_from_canonical +
  try_replace_model, 30s timeout kill, in-process fallback (worker
  error chained ONLY if fallback also fails), .dabiscene never
  queued. Windowed responsiveness IMPLEMENTED-UNVERIFIED.
- ARCHITECTURE.md + README.md refreshed to tree truth (27 crates,
  statuses mirror PROGRESS.md honesty). Two Tier-2 same-tier DAG
  violations recorded (scene_types->asset_types,
  ai_protocol->commands) — subtier ADR or restructure is a
  follow-up decision, recorded in ARCHITECTURE.md.
- Net property tests (tests-only): custom seeded FaultInjector over
  FakeTransport (PacketSim lacks dup + ack-split). 46 runs x 2000
  msgs = 92k: P1 loss10/dup5/reorder (20 seeds), P2 loss30/dup10
  (10 seeds), P3 zero-loss, P4 ack-loss 90% + 100% blackout> RTO,
  P5 burst, determinism — ALL PASS, faults verified injected.
  Finding: ReliableChannel ack scans are O(n^2) in backlog
  (process_ack_from + ack_fields_for) — optimization candidate.
- dabi inspect .dabipak: entries/manifest/scene_key/project/target
  + per-entry kind classification by content (manifest/scene/
  texture-KTX2/audio-RIFF/unknown), iterate+parse manifest discovery
  (target-agnostic), human cap 20 entries, JSON full detail.
  Smoke on real exported pak verified end-to-end (130 CLI tests).
- Import benches (--quick): Fox GLB 311us/~524MB/s, BoxAnimated
  37us/~323MB/s, FBX cube 43us/~353MB/s, OBJ 1.27us, USDA inline
  17.25us/~68MB/s. Fixtures in-tree only; WAV skipped (no fixture).
- Next: Tier-2 DAG subtier decision implementation, ReliableChannel
  ack-scan optimization, windowed sign-off (user), physical ARM.

## 2026-08 (joint gate) — Tier-2 subtiers sanctioned, reliable ack O(n) fix, worker e2e, FBX texture pins, run save forwarding, ARM64 structural
- Status: VERIFIED (full gate below, lead-run, incl. cargo doc).
- VERIFIED FULL GATE (lead-run): fmt OK; clippy --workspace
  --all-targets --locked -D warnings clean; cargo test --workspace
  --locked = 1615 passed, 0 failed (was 1601); check --locked OK;
  wasm32 check OK; workspace cargo doc 0 errors.
- ADR-0018 (ACCEPTED by 0012 precedent): Tier-2 ordered subtiers
  2a={asset_types, render_graph, commands} 2b={scene_types,
  ai_protocol}; script-verified against cargo tree (2 internal
  edges, acyclic, no T2->T3 or T1->T2 edges). ARCHITECTURE.md
  violation note replaced with subtier pointer. AGENTS.md tier
  list update remains a lead follow-up (not edited here).
- ReliableChannel ack-path optimization (wire-identical): ack
  processing via seq-indexed BTree ranges O(removed+set bits) was
  O(backlog) full scans; ack_fields_for visits only the <=31-entry
  window. Bench --quick 10k msgs: burst 243ms -> ~4-7ms, chunked
  lossless ~2.4-3.2ms, lossy10 ~11-12ms; reliable_props wall
  10.4s -> ~1.0s. 3 new wraparound/equivalence unit tests written
  against pre-change code as oracle. Residue: tick RTO due-scan
  remains O(backlog)/tick (time-keyed; no longer dominant).
- Editor worker e2e: DABI_IMPORT_WORKER_BIN env override (first in
  search order, empty=unset, bogus falls back in-process); real
  subprocess driven from editor test via child-process re-exec
  (edition-2024 set_var is unsafe + forbid) + wrapper-script marker
  proof (queued route, marker==1), negative control (bogus path ->
  fallback, marker unchanged). No lingering worker processes.
  Windowed responsiveness still IMPLEMENTED-UNVERIFIED.
- FBX embedded textures: premise outdated — extraction already
  implemented (ufbx Texture.content -> Embedded, 64MiB cap, magic
  sniff; External fallback). Tests strengthened to byte pins:
  textured_cube = 630B PNG, mime image/png, material ProbeMat
  base_color_texture=Some(0), import-twice determinism. No src change.
- dabi run --save-slot/--slot-dir: single spawn site appends flags
  after scene arg; CLI rejects empty/dangling/dir-without-slot
  (usage exit 2), duplicates last-wins (parser convention);
  charset validation stays runtime-side. Fake-runtime argv +
  binary-level tests (137 CLI tests). No-flags output byte-identical.
- ARM64 structural (tools/check_android_apk.sh): arm64 terrain APK
  builds; pak payload found verbatim in .so @offset 1,153,590
  (+scene_key/payload-sha hex), pristine negative control clean,
  zip entries match x86_64 modulo ABI, apksigner verifies.
  NO arm64 execution evidence (structural only, labeled as such).
- Next: tick RTO index (optional), AGENTS.md subtier line (lead),
  windowed sign-off (user desktop), physical ARM run (user hw),
  ADR-0016/0017 acceptance decision (user/lead).

## 2026-08 (joint gate) — tick index, save v1.1, long-lived worker, gate.sh, FBX bench case
- Status: VERIFIED (gate below, lead-run via the new tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt PASS,
  clippy PASS, test PASS (84s), check PASS, wasm-check PASS, doc
  PASS; 1627 tests listed in workspace (1615 + 12 new), 0 failed.
- ReliableChannel tick due-index: BTreeSet<(last_sent,seq)> mirrors
  unacked across send/retransmit/ack removals; due prefix seek +
  seq-order sort preserves exact retransmit order (zero observable
  delta, pinned by staggered-tick equivalence test). Tick-storm
  bench (20k backlog x 1000 empty ticks): ~55ms -> ~1.1-2.7ms
  (35-50x). Pump benches unchanged within load noise (honest A/B).
- Save v1.1: `playing` persisted additively within format v1
  (missing -> false; wrong type -> Err; both-direction compat
  pinned by tests); apply_save_data now restores playing (the one
  deliberate assertion change, documented). write_save fsyncs tmp
  before rename + best-effort parent-dir sync (cfg unix) — always
  on, no flag; wasm check still passes. 20 save-slot tests.
- Editor worker long-lived: per-import spawn replaced by parked
  WorkerProcess reused across opens (session only while busy —
  two-slot design preserving existing test semantics); pure
  WorkerQueue state machine (one outstanding, latest-wins queued,
  fresh deadline on promotion); death -> teardown+fallback+lazy
  respawn. Spawn-count proof: wrapper marker stays 1 across two
  opens; die-once wrapper e2e proves fallback+respawn (count 2).
  Windowed responsiveness still IMPLEMENTED-UNVERIFIED.
- tools/gate.sh: one-command gate (fmt/clippy/test/check/wasm/doc,
  continue-on-failure + summary + aggregate exit; sprite-only
  retry w/ strict log classifier, --self-test 4/4 fixtures,
  ONLY/SKIP knobs). Live sprite-retry trigger still unexercised
  (no flake in gate runs). This round's gate ran THROUGH gate.sh.
- Import bench: fbx_textured_cube case added (179us/102MiB/s
  quick; prior 7 cases within +1..9% load noise, criterion reports
  no change).
- AGENTS.md: subtier clause added (ADR-0018/0012 pointers).
- Remaining work is user-blocked or decision-blocked: windowed
  visual sign-off (editor/runtime/PIE vehicle/save-on-exit/worker
  responsiveness on the real desktop), physical ARM run, macOS
  host for Apple targets, ADR-0016/0017 acceptance, Chromium
  swapchain fix for WebGPU rendering. Engineering backlog from
  slice residues is otherwise exhausted at this gate.

## 2026-08 (joint gate) — worker hardening, coverage matrix, fuzz fallback, CLI validate/formats/open, gate audit stages, guide
- Status: VERIFIED (gate below, lead-run through tools/gate.sh
  after a first run hit only the known ETXTBSY fake-runtime flake;
  isolated + package reruns and the clean re-gate passed).
- VERIFIED FULL GATE (lead re-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design (default OFF); 1663 tests passed.
- Editor worker hardening: routing extended to glb/gltf/fbx/obj/
  usda (pure worker_route_for_path; wav/usd/dabiscene excluded and
  documented); injectable per-job deadline on WorkerQueue via
  EditorState.worker_import_timeout (30s production default);
  real-subprocess e2e now proves FBX-through-parked-session reuse
  (marker stays 1), idle-death respawn (proxy-once wrapper), and
  wedged-worker timeout teardown + in-process fallback with the
  wedged pid proven dead. 312 editor tests.
- Coverage matrix (docs/research/coverage-matrix.md): spec mapped
  in 93 items — 59 VERIFIED (incl. scoped/headless-qualified),
  14 PARTIAL, 16 MISSING, 2 BLOCKED plus attached user/hardware/
  decision blockers. This round closed several matrix gaps:
  fuzz harness for parsers, 3 CLI subcommands, audit/SBOM gate
  stages, SECURITY/CONTRIBUTING, getting-started guide.
- Fuzzing fallback: nightly + cargo-fuzz absent (probe recorded),
  so five cargo-fuzz targets + seed corpora were created but are
  IMPLEMENTED-UNVERIFIED; deterministic mutation harness in the
  normal suite runs 2000 iterations/parser (GLB/OBJ/USD/WAV/FBX)
  with zero panics. Continuous fuzzing remains blocked on nightly.
- CLI: validate (project/scene/pak, doctor-style report, exit
  0/1/2 semantics), formats (14 entries derived from actual
  dispatch/cook targets with drift-guard test), open (editor spawn
  with explicit/env/sibling/target/PATH locate precedence; fake
  editor argv tests). Remaining spec subcommands deliberately not
  faked: build/import/cook/test/bench/profile/plugins/skills/
  server need contracts/subsystems not yet present.
- tools/gate.sh: audit + sbom stages added default-OFF; explicit
  request without the tool FAILs loud with install hints (never a
  silent pass). Real cargo-audit/cargo-sbom runs are tool-blocked
  in this env (binaries absent, intentionally not installed);
  stage logic verified with stub cargo + --self-test (extended).
  SECURITY.md (honest threat model; maintainer reporting channel
  is a marked placeholder) and CONTRIBUTING.md added.
- Guide: docs/guides/getting-started.md with every command block
  executed in-session (doctor/build/new/inspect/export/pak inspect/
  headless samples/runtime+editor headless smokes). Honest gaps
  found by execution are documented (e.g. dabi inspect rejects
  .dabiscene today; windowed editor remains manual sign-off).
- Next: editor autosave/recovery slice, then final coverage
  matrix refresh; user-blocked items unchanged (desktop windowed
  sign-off, physical ARM, macOS host, ADR-0016/0017 decisions,
  Chromium WebGPU swapchain fix, nightly fuzz adoption).

## 2026-08 (joint gate) — editor autosave/recovery + coverage matrix refresh
- Status: VERIFIED (headless logic + file roundtrips; windowed
  banner IMPLEMENTED-UNVERIFIED pending user desktop check C9).
- VERIFIED FULL GATE (lead-run via tools/gate.sh): exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design (default OFF); 1675 tests passed.
- Editor autosave: envelope autosave to settings-adjacent
  `autosave.dabiscene` (atomic via dabi_scene save), 120s interval
  on the existing predicted_dt clock, skipped entirely while PIE
  runs. Dirty = journal WorldRevision + clamped terrain + script
  refs vs last-save baseline (documented limits: undo-to-saved
  still counts dirty, harmless extra write). Explicit recovery
  only (banner Restore/Discard above the hub; corrupt file shows
  unreadable state, never auto-applied, never panics). Manual
  Inspector save clears autosave. 12 new tests incl. bit-exact
  TRS roundtrip with terrain + script refs.
- Coverage matrix refreshed post-slices: autosave row -> VERIFIED
  (headless), fuzz -> PARTIAL (harness landed, continuous blocked
  on nightly), audit/SBOM -> PARTIAL (opt-in stages landed, tools
  absent), CLI -> 8/17 implemented. Tallies: 60 VERIFIED / 2
  IMPLEMENTED-UNVERIFIED / 16 PARTIAL / 2 BLOCKED / 13 MISSING
  (93 items). ARCHITECTURE.md Tier-6 worker-consumption cell
  corrected to landed reality.
- Engineering backlog from the coverage matrix is now exhausted
  except items blocked on user/hardware/upstream/toolchain:
  windowed sign-off checklist C1-C9 (docs/research/
  coverage-matrix.md), physical ARM64 run, macOS host (ADR-0015),
  ADR-0016/0017 acceptance, Chromium swapchain fix, nightly +
  cargo-fuzz adoption, cargo-audit/cargo-sbom installation for
  live gate stages. Everything else is implemented and gated.

## 2026-08 (joint gate) — STL/PLY importers, behavior tree, project templates, AI evals, ai_game_builder sample, docs/api index
- Status: VERIFIED (gate below, lead-run via tools/gate.sh; one
  gate attempt was interrupted by a host server restart and
  re-run clean — tree was intact).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 1820 tests passed.
- STL/PLY importers: STL ascii+binary (size-equation precedence,
  even over "solid" headers), PLY ascii+binary-LE (big-endian
  typed-error), OBJ-mirrored output policy (zero-normal diagnostic,
  fan triangulation, typed errors, fuzz-lite no-panic tests).
  Wired through dabi_cli inspect + formats (drift-guard green)
  and dabi_import_worker --serve dispatch (lead-added arms;
  live serve probe returns scene JSON). 12 new tests.
- Behavior tree in dabi_game_ai: Status/Blackboard (typed-lite,
  mismatch=>None)/BtContext, memoryful Sequence/Selector,
  Parallel (success-on-all), Inverter, Repeat (64-iteration
  per-tick cap), closure Action/Condition adapters, SeekGoal +
  DistanceLessThan leaves. Guard scenario measured (patrol 7.72m,
  chase closes 6.60m->0.60m, bit-identical traces). 25 new tests.
- Project templates: dabi new --template empty|platformer|action|
  multiplayer (platformer ground+platforms+bodies, action props+
  implied terrain, multiplayer spawn markers); mobile deliberately
  rejected (differentiation is export packaging, not scene content
  — usage error lists valid names). Byte-identical default pinned.
- AI evals: 8 golden deterministic cases in dabi_ai_protocol
  (ask read-only, build approve/reject, iteration/tool-call
  budgets, retrieval inject-once, malformed output, preset cancel)
  against the real 21-tool catalog. No docs-vs-code discrepancies
  found; two v1 API limits documented in-suite (provider text
  discard, adapter-layer arg validation).
- samples/ai_game_builder: offline stub-provider AiRunner loop ->
  scene.plan staged -> transaction.apply commits real
  dabi_commands journal mutations (documented subset) -> scaffold
  project written and reloaded. Measured: 4 mutations applied,
  journal revision 1, byte-deterministic output. No network/LLM.
- docs/api/README.md: verified index of all 35 workspace members
  (28 crates + 7 samples; completeness script-checked) with
  grep-verified entry points + cargo doc generation instructions.
  Lead fixed one broken intra-doc link in ai_game_builder.
- Coverage matrix updated: 63 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  18 PARTIAL / 2 BLOCKED / 7 MISSING (93 items). Remaining MISSING:
  dabi_vfs, dae/3ds/blend-direct/usd-binary/CAD formats, clustered
  lighting, shader graph, visual scripting, plugin/WASM host
  (ADR-0016 decision), QUIC/lobby (ADR-0017 decision), AI
  specialists/MCP/evals-marketplace, Tier-5 crates, docs/api
  generated pages (index landed; per-item HTML generated on
  demand). BLOCKED-on-user/hardware: windowed C1-C9, physical
  ARM64, macOS host, Chromium swapchain, nightly fuzz adoption,
  cargo-audit/sbom installation.

## 2026-08 (joint gate) — game_ai crate, ragdoll, two-bone IK, 1D blend tree, JSON schemas, mobile_casual, ETXTBSY de-flake
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 1759 tests passed in the preceding direct full run
  (gate re-run count in gate log). One gate attempt failed only
  on the recurring dabi_cli ETXTBSY fake-script race; root-caused
  to parallel test-thread write/exec churn and fixed in the test
  harness (atomic rename publish + FAKE_SCRIPT_LOCK serialization
  across the 7 fake-binary tests; 6/6 consecutive lib runs clean).
- dabi_game_ai (new Tier-3 crate, deps: dabi_math only): grid A*
  (4-connected, deterministic (f,h,counter) tie-break), steering
  suite (seek/flee/arrive/separation/pursuit/seeded wander +
  integrate), perception (distance+FOV, sorted stable output).
  44 tests incl. A*+seek scenario (602 steps, 0.199m) and pursuit
  intercept measured. Navmesh/BT/ECS integration are follow-ups.
- Ragdoll v1 (dabi_physics): cuboid segments + spherical joints
  (facade has no capsule shape; anchors at segment midpoints),
  validated spec -> spawn/query/impulse/remove with cascade.
  Measured: chain settle min_y 0.084 (no tunnelling), shin impulse
  +0.478m rise with root stable to 1.5e-6, bit-deterministic. 7 tests.
- dabi_anim: analytic two-bone IK (law of cosines, reach clamp,
  documented degenerate/pole fallbacks, 10 tests) and 1D blend
  tree (TRS decompose-blend over existing posed locals, same-time
  sampling v1, 11 tests; midpoint T=(2,1,-1), 45deg slerp exact).
  Pose application of IK / per-clip sync offsets are follow-ups.
- schemas/: project/scene/save JSON Schemas derived from serde
  structs (required == no-default fields), stdlib validator
  (29/29 self-test, real generated instances PASS, jsonschema
  4.26 cross-check agrees). Drift risk documented (schemars
  codegen is the future fix, no new deps now).
- samples/mobile_casual: deterministic headless target-rush
  (seeded spawner, dabi_input bot driver, combo scoring);
  measured demo score=1080 hits=17 expired=1, bit-deterministic.
  12 tests. ai_game_builder remains MISSING (row 90 PARTIAL).
- Coverage matrix updated: 62 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  18 PARTIAL / 2 BLOCKED / 9 MISSING (93 items). Remaining
  MISSING are large subsystems (vfs, shader graph, visual
  scripting, BT/navmesh-mesh, plugin host pending ADR-0016,
  QUIC pending ADR-0017, templates, tier-5 crates, docs/api) or
  user/hardware-blocked (windowed C1-C9, physical ARM, macOS).

## 2026-08 (joint gate) — shader graph, visual scripting, XYZ point clouds, skills, MCP bridge
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 1896 tests passed.
- Shader graph v1 (dabi_render): typed nodes/ports, validation
  (cycles/types/one-Surface/bindings), deterministic WGSL
  fragment codegen; 18 tests incl. GPU compile of 3 graphs on
  RTX 3070 (0 error messages). NOT wired into existing pipelines
  (integration is the documented follow-up).
- Visual scripting v1 (dabi_script): tree-model graph (events,
  set/add position, set scale, log, conditional) -> deterministic
  Luau for the editor entity contract; 15 tests incl. ScriptHost
  execution proof (position mutations + byte-exact log roundtrip
  through escaping). Free-form dataflow/else/loops are follow-ups.
- XYZ point-cloud import (+ vertex-only PLY pinning): >=3-column
  rows with aggregate extra-column diagnostic, non-finite rejected
  per line, zero-normals OBJ-mirrored diagnostic, no-faces
  diagnostic (not rendered as points in v1). CLI inspect/formats
  + worker --serve dispatch wired (lead-added serve arms verified
  live: meshes=1 triangles=0 scene returned).
- Skills (dabi_ai_protocol): SkillRegistry (fail-fast catalog
  validation, sorted deterministic list) + SkillConfig activation
  mirroring RetrievalConfig (prompts in activation order before
  retrieval; tool filtering enforced at the validation layer with
  ToolNotAllowedBySkills, offered-list intersection per round).
  18 tests; no-skill requests byte-identical.
- MCP bridge: src/mcp.rs run_mcp_bridge (spec 2025-11-25 fetched
  and cited; handshake negotiation, ping, tools/list verbatim
  from catalog, tools/call with -32602/-32601/-32700 mapping) +
  examples/mcp_bridge.rs (project.search executed for real;
  other tools honestly refuse in the example). 17 tests +
  subprocess smoke PASS. No approval policy in bridge (host
  executor is the enforcement point, documented).
- Coverage matrix: 64 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  21 PARTIAL / 2 BLOCKED / 4 MISSING (93 items). Remaining
  MISSING: dabi_vfs, clustered/deferred lighting, plugin/WASM
  host (ADR-0016 decision), Tier-5 crates. Everything else is
  implemented (scoped) or blocked on user/hardware/upstream/
  toolchain decisions recorded in the matrix.

## 2026-08 (joint gate) — shader-graph render integration, anim state machine, IK pose application, CLI import/cook, nav smoothing, visual-script else/repeat
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 1955 tests passed.
- Shader graph wired into rendering: render_shader_graph_offscreen
  (fixed vertex passthrough feeding GraphIn, two-group layout with
  fragment bindings verbatim + vertex uniforms in group 1).
  Pixel proofs on RTX 3070: constant albedo [255,137,0] (sRGB),
  fresnel centre-vs-corner delta, texture halves red/green.
  Per-call pipeline rebuild + no PBR lighting consumption are
  documented v1 limits.
- Anim state machine (dabi_anim): hard transitions, declaration
  order, one-per-tick, scaled clip time, Event/Param/AfterSeconds/
  Always conditions; failed ticks leave the machine unchanged.
  Integration proof via posed_local_matrices (event transition
  changes world translation bit-wise). 15 tests.
- IK pose application: apply_two_bone_ik rotates root/mid bone
  locals along a parent-child chain (solve-first atomicity,
  identity-arc bit-exact skip, uniform-scale/twist limits
  documented). End-effector error <=2.4e-7 on measured cases.
- CLI import/cook (10/17 subcommands): import writes
  <project>/scenes/<stem>.dabiscene (traversal-guarded --out-scene,
  overwrite refuse/--force, reload self-check; wav rejected);
  cook emits KTX2 via dabi_cook (BC7 desktop / ASTC mobile,
  atomic write, cook key reported). Smoke-verified end-to-end.
- Nav smoothing: LOS supercover DDA with exact rational corner
  rule (conservative pinch handling) + greedy string pulling;
  open-grid 9->2 cells, wall-gap 13->4 measured. find_path
  semantics untouched. Lead synced stale crate-doc lines.
- Visual scripting else/repeat: Conditional gains else_ (empty
  else byte-identical goldens preserved), Repeat counted loop
  (times>=1 validation, depth accounting). Execution proofs:
  else tick logs/positions exact, repeat adds 0.5/tick x3.
  Lead fixed stale crate-doc + mobile_casual doc link.
- Coverage matrix: 65 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  20 PARTIAL / 2 BLOCKED / 4 MISSING (93 items).

## 2026-08 (joint gate) — retarget/root-motion, shader-graph PBR mode, visual-script repeat-while/rotation/dt-scale, diagonal A*, MCP prompts/resources, state-machine crossfades
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 2018 tests passed.
- Retargeting (dabi_anim): name-matched world-delta rotation
  transfer with level-order parent resolution, dst-root
  translation delta 1:1, identity retarget bit-equal, atomic
  None on invalid inputs. Root-motion + yaw deltas from posed
  worlds. 10 tests (end-effector rotation tol 1e-5, lengths
  preserved per dst skeleton).
- Shader-graph PBR mode: generate_fragment_pbr + offscreen render
  with GGX/Smith-Schlick/Fresnel-Schlick, Narkowicz ACES, one
  directional light via fragment group-0 binding after textures/
  time; legacy albedo mode byte-identical (goldens unmodified).
  Measured centres: diffuse [222,146,146] vs metallic [145,57,57]
  vs normal-override blackout. 29 shader_graph tests.
- Visual scripting extensions: RepeatWhile (generated counter,
  per-entry reset, cap terminates infinite conditions), SetRotation
  (Const normalized at codegen; EulerDegrees via once-emitted
  Luau quat helper), Vec3Expr::Scale (dt-scaled deltas executed:
  x += 0.3 over 3x0.1s). 42 visual tests; lead added the missing
  QuatExpr crate re-export.
- Diagonal A*: find_path_diag 8-connected octile with corner-cut
  prevention matching the LOS supercover rule; tie-break pinned
  exactly. Open 5x5: 5 cells cost 4*sqrt2 vs 9 cells/8.0 (4-conn).
  find_path results bit-identical (existing tests unmodified).
- MCP prompts/resources: run_mcp_bridge_full adds conditional
  capabilities (prompts only with skills, resources always in
  full variant), skill prompts/list+get (system prompt verbatim
  as user-role message — documented mapping), dabi://catalog
  resource (all 21 tools JSON). Legacy run_mcp_bridge byte-
  compatible (-32601 for new methods). 28 mcp tests.
- State-machine crossfades: AnimTransition.fade_seconds (wall-
  clock, linear), frozen from-pose, one fade at a time with
  replacement chaining, failure-atomic ticks. Midpoint pose
  exact (1,0,0); progression 0.25/0.5/0.75/1.0 pinned. 27 tests.
- Coverage matrix: 66 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  19 PARTIAL / 2 BLOCKED / 4 MISSING (93 items). Remaining
  MISSING: dabi_vfs, clustered/deferred lighting, plugin/WASM
  host (ADR-0016 decision), Tier-5 crates. All other items are
  implemented (scoped) or blocked on user/hardware/upstream/
  toolchain decisions recorded in the matrix.

## 2026-08 (joint gate) — FABRIK chains, MCP file resources, visual-script AddRotation
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 2054 tests passed.
- FABRIK (dabi_anim): solve_fabrik_positions (backward/forward
  passes, straight stretch when unreachable, best-so-far on budget
  exhaustion, perpendicular seed for collinear rests) +
  apply_fabrik_chain (rotation-only write-back generalizing the
  two-bone path, solve-first atomicity). Measured: 12-node chain
  posed end error 6.4e-5 (no error growth with chain length),
  unreachable 2.4e-7. 19 tests.
- MCP file resources: McpBridgeConfig + run_mcp_bridge_cfg
  (existing entry points delegate, skills/resources behavior
  preserved); opt-in files_root enumerates dabiscene/dabiproject/
  md/json/toml/txt (256 cap, target/.git/symlinks skipped),
  reads are canonicalize+containment-checked with
  indistinguishable -32002 for escapes, 1MiB cap -> -32603,
  invalid UTF-8 -> base64 blob. Example gains --root (disabled by
  default). 37 mcp tests.
- Visual scripting AddRotation: world-premultiply delta
  (q_delta x q_current, renormalized, zero-product keeps current)
  via once-emitted Luau quat-mul helper; Euler deltas reuse the
  euler helper (each emitted once). Mixed-axis execution pins
  premultiply order against glam oracle (yaw-then-pitch tick
  sequence -> [0.5,0.5,0.5,0.5]). 50 visual tests.
- Coverage matrix row 47 -> VERIFIED (scoped): blend trees,
  state machines + crossfades, two-bone IK + pose application,
  FABRIK chains, retargeting, root motion all landed; remaining
  limits are documented v1 semantics. Tallies: 66 VERIFIED /
  2 IMPLEMENTED-UNVERIFIED / 19 PARTIAL / 2 BLOCKED / 4 MISSING
  (93 items; row 47 flip offset by row 37/53 recount in the same
  refresh — see matrix summary).

## 2026-12 (joint gate) — clustered Forward+ lighting, dabi_vfs + worker sandbox, audio DSP + occlusion muffling
- Status: VERIFIED (gate below, lead-run via tools/gate.sh; an
  earlier gate attempt stalled under another session's host-wide
  GPU load — load ~104/94 D-state — and was re-run cleanly once
  the host was idle; tree was intact).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 2117 tests passed (was 2054).
- Clustered Forward+ multi-light (dabi_render, 18 new tests in
  tests/clustered.rs): CPU deterministic light grid
  build_clusters (log-depth slice formula shared with WGSL; 64
  point lights + optional directional; conservative corner
  bounds; ClusterOverflow guard; stats) + WGSL storage-buffer
  cluster lookup PBR path (BRDF/ACES copied from existing PBR).
  RTX 3070 pixel proofs: single red [222,0,12], two lights
  left/right/center blend, radius-out black, 32-ring determinism,
  tile+slice boundary agreement, overlap-cluster refs. Limits:
  fixed dielectric material, no deferred path, no point shadows,
  helper-level API not yet wired into runtime/editor scenes.
- dabi_vfs Tier-1 crate (10 unit + 1 doctest): VfsPath (rejects
  absolute/drive/backslash/NUL/.. outright, drop "."),
  FsVfs/MemVfs behind object-safe Vfs trait, symlink components
  under root rejected (deterministic containment), write_atomic
  tmp+sync+rename, list_dir/walk_files (target/.git skipped),
  shared edge tests. Adoption: import worker `--serve --root <dir>`
  (WorkerOptions; run_worker_in; per-job containment errors
  `path outside serve root` / `invalid serve path`, OBJ MTL probe
  contained; no --root = byte-identical old behavior). ARCHITECTURE
  Tier-1 row + docs/api updated (29 crates + 7 samples).
- Audio DSP (dabi_audio::dsp, 21 new tests): Biquad RBJ
  low/high/peaking (measured -3.0103 dB at fc Butterworth,
  peaking ±6.0000 dB, DC -155 dB-ish tail), Freeverb-style
  Reverb (8 combs + 4 allpasses/channel, decay RMSe 2.66e-3 ->
  2.5e-5 over 1s, room 0.1 vs 0.9 5.8x tail, dry bit-exact,
  width 0 identical channels), stereo-linked Compressor
  (4:1 / 12 dB over -> 8.8 dB GR, attack/release trajectories,
  soft knee). Runtime occlusion muffling: SpatialOcclusionFilter
  20 kHz -> 800 Hz log map off blocked fraction (f=0 bypass
  bit-exact), 4 kHz -28.35 dB vs 200 Hz -0.017 dB under full
  block; patch 4-sample startup adjustment documented. Reverb/
  compressor not yet wired as runtime per-bus chains (follow-up).
- Coverage matrix: 69 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  18 PARTIAL / 2 BLOCKED / 2 MISSING (93 items). Remaining
  MISSING: plugin/WASM host (ADR-0016 decision), Tier-5 crates
  (copilot/skill_host/export-svc) — deferred/decision items.

## 2026-12 (joint gate) — instancing/LOD, net prediction, UI i18n, navmesh funnel, WASM plugin host
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, wasm-check, doc PASS; audit/sbom SKIP by
  design; 2188 tests passed (was 2117). Optional feature path:
  cargo test -p dabi_plugin --features wasm --locked = 22 tests
  (wasmtime 51.0.1, minimized features cranelift/runtime/std;
  default build without feature = 10 tests, zero wasmtime deps).
- Renderer instancing/culling/LOD (dabi_render, 24 tests): LodChain
  (1-4 levels, Arc<MeshData>, distance select), CPU 8-corner frustum
  cull + per-LOD buckets, render_instanced_offscreen (transform +
  tint per instance, VertexStepMode::Instance, 1 draw per non-empty
  LOD bucket, RenderStats). RTX 3070: 100->90 visible culled,
  LOD pixel footprints 100 vs 484 px, tint colour proofs,
  byte-identical determinism. Limits: lambert only, CPU cull, no
  Hi-Z/indirect/persistent cache.
- Net prediction/reconciliation (dabi_net, 8 tests + arena 2):
  PredictionBuffer<S,C> (apply_local seq, cap error, reconcile trims
  acked + replays pending with epsilon, idempotent acks); arena_mp
  client switches to it (headless + real socket): divergence
  0.023163 m -> 0.000094 m; delayed-snapshot test 1 correction,
  237 replays. Lobby/relay + QUIC remain follow-ups/decision.
- UI i18n (dabi_ui, 7 tests): LocaleId normalization, StringTable,
  Translator fallback chain (uz-Latn -> uz -> en), {placeholder}
  interpolation, EN-style plurals, direction_for_locale RTL set,
  starter English + Uzbek-Latin tables (15 keys). Editor label
  wiring, CLDR plurals, ICU MessageFormat, IME remain deferred.
- Navmesh (dabi_game_ai, 20 tests): convex CCW NavPolygon + NavMesh
  validation (symmetric neighbor links, convexity, zero-length
  edges), from_triangles, polygon_at, A* over polygon graph + SSFA
  funnel (left=b, right=a derivation pinned); straight line 2 pts,
  L-corridor length 3.162 vs centroid-chain 4.0, serpentine 12.23 vs
  16.0. Limits: no off-mesh links/tiles/radius clearance.
- WASM plugin host (new Tier-3 crate dabi_plugin, ADR-0016 direction;
  status stays PROPOSED): manifest + capability model (log/
  commands/state_read/state_write reserved), fuel per-call budget,
  StoreLimits memory cap, host imports env.log/get_tick/emit_command
  capability-gated, exports memory/on_tick/on_load, trap/fuel
  poisoning; 12 handcrafted-wasm integration tests (fuel exhaustion,
  memory grow refusal, missing exports, unknown imports, trap,
  determinism). No journal wiring / no WASI / no Android probe yet.
  ARCHITECTURE.md tier row + 30 crates + 7 samples; docs/api +
  docs/research/plugin-host-probe.md + ADR-0016 addendum updated.
- Coverage matrix: 69 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  19 PARTIAL / 2 BLOCKED / 1 MISSING (93 items). Remaining MISSING:
  Tier-5 crates (dabi_copilot/dabi_skill_host/dabi_export).
  Blocked on user/hardware: windowed C1-C9 sign-off, physical ARM64,
  macOS host, ADR-0016/0017 acceptance, Chromium WebGPU swapchain,
  nightly fuzz + cargo-audit/sbom tool installation.

## 2026-12 (joint gate) — xtask arch check, Tier-5 copilot + skill host, deferred lighting, editor i18n wiring
- Status: VERIFIED (gate below, lead-run via tools/gate.sh).
- VERIFIED FULL GATE (lead-run): ./tools/gate.sh exit 0 — fmt,
  clippy, test, check, arch, wasm-check, doc PASS; audit/sbom SKIP
  by design; 2238 tests passed (was 2188). New `arch` stage.
- xtask + DAG enforcement: standalone xtask/ crate (`cargo xtask
  check-architecture` via .cargo/config.toml); parses `cargo
  metadata` normal edges, checks TIER_TABLE (39 members, subtiers
  2a/2b/3a/3b, unknown/missing member errors), 95 live edges PASS;
  wired as default-on `arch` gate stage; 20 tests; docs/research/
  xtask-architecture-check.md; ARCHITECTURE updated.
- dabi_copilot (Tier 5, 14 tests): Copilot service over AiRunner
  with Box<dyn AiProvider>, ApprovalPolicy table (DenyAll/
  ReadOnlyOnly default/AllowMutations/AllowAll mapped to ToolRisk),
  scene.plan/transaction.preview/apply/undo executor backed by
  dabi_commands journal (ops add_node/set_translation/set_scale,
  atomic validation before journal, revision checks, stale-plan
  rejection), system preamble + scene summary, transcript history;
  measured apply rev 0->1 nodes 1->2, rollback untouched, undo
  rev 2 restores scene. No editor/CLI wiring yet.
- dabi_skill_host (Tier 5, 16+1 tests): VFS-backed discovery of
  `<dir>/skill.json` (MemVfs + FsVfs), hidden/target/nested dirs
  skipped, inline system_prompt or contained system_prompt_file,
  deny_unknown_fields, aggregated sorted SkillIssue list,
  SkillRegistry::register catalog validation, source paths,
  skill_config(active) bridge; symlink escape rejected.
- Deferred lighting path (dabi_render, 10 tests): render_deferred_
  offscreen — MRT G-buffer (RGBA8 albedo+metal / normal+rough) +
  Depth32Float, fullscreen light pass reconstructing world position
  from depth (inverse view_proj), per-draw material, 16 point
  lights + directional, GGX/ACES; RTX 3070 pixel proofs: depth
  occlusion (near red over far green), per-draw albedo + point
  lights, metallic 0 vs 1, empty -> clear, determinism. Limits:
  RGBA8 G-buffer precision, no shadows/IBL/SSAO/MSAA, helper-level
  not wired into scene renderer.
- Editor i18n wiring (dabi_editor, 9 tests + 3 mechanical settings
  literals): EN <-> uz-Latn translator state from settings.language
  (legacy JSON -> en, unknown -> en, uz* -> uz-Latn), 47
  supplemental keys (EN byte-identical to old labels), wired dock
  tab titles/hub/viewport/Inspector/Assets/AI labels, live EN/O'z
  toggle in hub + viewport toolbar persisted via settings JSON.
  Existing editor tests unmodified (English default unchanged).
- Coverage matrix: 70 VERIFIED / 2 IMPLEMENTED-UNVERIFIED /
  19 PARTIAL / 2 BLOCKED / 0 MISSING (93 items). Row 82 -> PARTIAL
  (dabi_copilot/dabi_skill_host landed; dabi_export service,
  dabi_engine, dabi_reflect_derive still PLANNED). Blocked on
  user/hardware/decision: windowed C1-C9, physical ARM64, macOS,
  ADR-0016/0017 acceptance, Chromium WebGPU swapchain, nightly fuzz
  + cargo-audit/sbom tools.
