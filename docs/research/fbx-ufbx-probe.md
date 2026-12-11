# Research note — FBX / ufbx feasibility probe (Phase 2)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: only facts actually seen on fetched pages / produced by the local probe
are stated; anything not fetched or not probed is marked NOT VERIFIED.
Probe scratch lives outside the workspace: `/tmp/opencode/fbx-probe/`
(`rust-probe/`, `c-smoke/`, `fixtures/`, generator scripts). No workspace
code was changed by this probe; no fixture was copied into the workspace.

Spec anchors (master prompt, `/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md`):

- §6.2 (line 232): "FBX: dedicated ufbx-based importer candidate, pinned
  release, audited FFI boundary; support ASCII/binary variants, hierarchy,
  pivots, units, axis mapping, mesh attributes, material conversion, skins,
  bind matrices, blend shapes and animation clips within tested coverage.
  Use actual FBX fixtures, not renamed GLB files."
- §6.6 (line 260): baseline requires imports of "real textured FBX, GLB,
  external-resource glTF and OBJ/MTL into one scene", with positive +
  malformed fixtures per format.

## 1. Upstream ufbx (C library) — fetched facts

| # | Source (URL) | Result 2026-12-11 | Facts actually seen |
|---|---|---|---|
| 1 | https://github.com/ufbx/ufbx | Fetched OK (web page) | "Single source file FBX loader"; README example uses `ufbx_load_file("thing.fbx", &opts, &error)`, walks `scene->nodes`, reads `node->mesh->faces.count`, calls `ufbx_free_scene(scene)`. Root listing shows single `ufbx.c` + `ufbx.h` + `LICENSE`. |
| 2 | https://raw.githubusercontent.com/ufbx/ufbx/main/LICENSE | HTTP 200, 2631 bytes | Verbatim opening: "This software is available under 2 licenses -- choose whichever you prefer." Alternative A = MIT (Copyright (c) 2020 Samuli Raivio). Alternative B = Public Domain (www.unlicense.org). LICENSE fetched from tag `v0.24.0` identically (2631 bytes). |
| 3 | https://api.github.com/repos/ufbx/ufbx/contents/ | HTTP 200 | `ufbx.c` = 1,184,521 bytes; `ufbx.h` = 224,137 bytes; `LICENSE` = 2631; `README.md` = 6582. |
| 4 | https://api.github.com/repos/ufbx/ufbx/tags?per_page=5 | HTTP 200 | Latest tags seen: `v0.24.0`, `v0.23.2`, `v0.23.1`, `v0.23.0`, `v0.22.0`. |
| 5 | https://raw.githubusercontent.com/ufbx/ufbx/v0.24.0/{ufbx.h,ufbx.c,LICENSE} | HTTP 200 each (224,137 / 1,184,521 / 2631 bytes) | Header in fetched `ufbx.h`: `#define UFBX_HEADER_VERSION ufbx_pack_version(0, 24, 0)`. |

README claims (upstream statements, **not independently re-verified** beyond
the probe in §4): "Copy `ufbx.h` and `ufbx.c` to your project, `ufbx.c` needs
to be compiled as C99/C++11 or more recent"; "Supports binary and ASCII FBX
files starting from version 3000"; goal "to be at feature parity with the
official FBX SDK"; meshes/skinning/blend shapes, lights/cameras, embedded
textures, NURBS, geometry caches, LOD groups; "Unified PBR material from
known vendor-specific materials"; utilities incl. polygon triangulation,
animation curve evaluation, CPU skinning; "Invalid files and out-of-memory
conditions are handled gracefully"; "Loaded scenes are sanitized by
default"; "592 test cases / 604 FBX files", AFL fuzzing layers; platform
list (Windows MSVC/Clang/MinGW, macOS Clang/GCC, Linux Clang/GCC/TCC
x64/x86/ARM/PowerPC, WASI) "tested on CI". Versioning note seen verbatim:
patch updates are ABI compatible within a minor; "`0.Y.Z` releases can
break for every minor release" — i.e. pinning matters. Header grep found no
general "limitations" section; version handling notes exist
(`UFBX_WARNING_UNSUPPORTED_VERSION`: "Unsupported version, loaded but may
be incorrect"; hard error `UFBX_ERROR_UNSUPPORTED_VERSION` when loading
fails).

## 2. Rust binding options — crates.io evidence

`cargo search ufbx` and `GET https://crates.io/api/v1/crates?q=ufbx`
(HTTP 200, `-A` header set) returned 8 hits. The primary one:

| Crate | Max stable | Published (latest) | License (crates.io/`cargo info`) | Downloads (search API) | Notes |
|---|---|---|---|---|---|
| `ufbx` | **0.11.7** | 2026-12-06T19:25:06Z (`/api/v1/crates/ufbx/0.11.7`, HTTP 200, `yanked:false`, `edition:2018`, `rust_version: null`) | **MIT OR Unlicense** | 767,654 total / 254,989 recent | "Bindings for ufbx", repo https://github.com/ufbx/ufbx-rust (fetched OK; same org as C repo; README: "Bindings for [ufbx/ufbx]"). 28 versions, created 2022-03-13. |
| `bevy_ufbx` | 0.19.0 | 2026-07-20 (search) | MIT OR Apache-2.0 (`cargo info`) | 1,760 | Bevy loader on top of ufbx; not a general binding. Bundling NOT VERIFIED. |
| `animsmith-fbx` | 0.14.0 | 2026-09-16 (search) | MIT OR Apache-2.0, rust-version 1.88 | 741 | "via the official ufbx bindings" (its description). |
| `dreamwell-ufbx` | 1.0.0 | 2026-03-30 (search) | Apache-2.0 (`cargo info`) | 148 | Self-described safe bindings; single version. |
| `load3d` | 0.1.4 | 2026-11-03 (search) | MIT (`cargo info`) | 948 | Pure-Rust FBX reader "as ufbx 0.23.1 reads them, ported whole" (its description). NOT PROBED. |
| `fbx-rs` | 0.1.4 | 2026-11-02 (search) | MIT OR Apache-2.0, rust-version 1.88 | 1,235 | Pure-Rust loader "verified against ufbx" (its description). NOT PROBED. |
| `fbx-reader` | 0.1.0 | 2026-11-02 (search) | MIT OR Apache-2.0, rust-version 1.95 | 721 | Safe-Rust FBX 7.x reader (its description). NOT PROBED. |

`ufbx` 0.11.7 package internals (read from the locally downloaded registry
source `~/.cargo/registry/src/*/ufbx-0.11.7/` after `cargo info ufbx`,
2026-12-11):

- **Bundles the C source**: `include = ["build.rs", "src/*", "ufbx/*"]`;
  `ufbx/ufbx.c` (1.2 MB, 33,305 lines) and `ufbx/ufbx.h` (219 KB, 6,074
  lines) ship in the crate. Bundled header version:
  `UFBX_HEADER_VERSION ufbx_pack_version(0, 24, 0)` — matches upstream tag
  `v0.24.0` (§1 #4/#5). No system ufbx library needed.
- `build.rs` is 8 lines: `cc::Build::new().file("ufbx/ufbx.c").compile("ufbx")`
  with `rerun-if-changed` for both files. Build-dependency: `cc = "1.0"`
  (resolved 1.13.0 in probe). Optional dep `mint 0.5.8` behind feature
  `mint`; dev-deps `libc`, `panic-message` (test-only).
- API surface (from `src/generated.rs`, 5,826 lines, bindgen-style, re-exported
  by `src/lib.rs` together with `src/prelude.rs` wrappers):
  safe wrappers `load_memory(data: &[u8], opts: LoadOpts) -> Result<SceneRoot>`,
  `load_file(filename: &str, opts: LoadOpts)`, `load_stdio`, `load_stream`;
  corresponding `*_raw` unsafe variants exist and must simply not be called.
  `SceneRoot` owns the `ufbx_scene*` (Drop = `ufbx_free_scene`, Clone retains)
  and derefs to `Scene` with `nodes`, `meshes`, `materials`, `textures`,
  `anim_stacks`, `anim_layers`, `bones`, `lights`, `cameras` lists.
  `Mesh` exposes `num_vertices/num_faces/num_triangles`, `faces`,
  `vertex_position`, `vertex_normal`, `vertex_uv`, `uv_sets`, `materials`.
  `Node` exposes `parent/children/mesh/materials/local_transform/is_root`.
  `Material` exposes `pbr` (`MaterialPbrMaps` incl. `base_color`) and
  `textures`; `Texture` exposes `filename`, embedded `content` blob,
  `has_file`. Anim evaluation helpers exist (`evaluate_transform`,
  `bake_anim`, …). `LoadOpts: Default` (derived) with fields incl.
  `target_axes`, `target_unit_meters`, `target_camera_axes`,
  `thread_opts` (memory limits), `ignore_animation`, `load_external_files`,
  `strict`, pivot/handedness handling — field names seen in source; their
  exact enum semantics were **not** probed (§7).
  Crate also exports `triangulate_face_vec(&mut Vec<u32>, &Mesh, Face)`.
  https://docs.rs/ufbx/0.11.7/ufbx/ fetched OK 2026-12-11 (platform shown:
  `x86_64-unknown-linux-gnu`).

## 3. Probe environment

`/tmp/opencode/fbx-probe/` (disposable, outside workspace):
Rust probe `rust-probe/` (`ufbx = "=0.11.7"`), C smoke test `c-smoke/`
(raw `v0.24.0` `ufbx.h/.c` + 40-line `probe.c` using `ufbx_load_memory`),
`fixtures/` (7 FBX files, §5), Blender generator scripts
`gen_blender_fbx.py`, `gen_blender_fbx_textured.py`.

Host (local commands 2026-12-11): `cc (GCC) 16.2.1 20260810`, clang 23.1.5,
`rustc/cargo 1.100.1`, Linux x86_64. `blender --version`: Blender 5.3.0
(build 2026-11-10) at `~/.local/bin/blender`.

## 4. Compile probe results

### 4a. Rust crate probe (primary route) — VERIFIED at garbage level + real loads

- `cargo clean && cargo build` (debug): **success in 9.86 s** (cc compiles
  bundled `ufbx.c`; lines: `Compiling cc v1.13.0`, `Compiling ufbx v0.11.7`).
- Garbage input (65-byte non-FBX bytes through safe `ufbx::load_memory`):
  clean error, no crash, process survives:
  `ERROR_CLEAN type=UnrecognizedFileFormat description="Unrecognized file format"`.
- Real files: all 7 fixtures (§5) loaded; counts in §5 table. Rust and C
  probe results agreed on every file.

### 4b. C-compilation smoke (own-FFI fallback evidence) — VERIFIED at garbage level + real loads

- `cc -std=c99 -O2 -Wall -Wextra -o probe probe.c ufbx.c -lm` with the raw
  `v0.24.0` sources: **success in 17.38 s**, no warnings shown in head of
  output. Garbage: `ERROR_CLEAN type=11 desc=Unrecognized file format`
  (type 11 = unrecognized-format enum in the C header).
- This sizes the own-wrapper fallback: vendoring ≈1.41 MB of upstream C
  (`ufbx.c` 1,184,521 B + `ufbx.h` 224,137 B) plus hand-written bindings —
  i.e. redoing what the official crate's generated `src/generated.rs`
  (5,826 lines) + `prelude.rs` already provide.

Probe level achieved: **both** (a) Rust-crate build+garbage+real loads and
(b) standalone C compile+garbage+real loads. NOT probed: large-file
performance/memory, malformed-input fuzzing (beyond 65-byte garbage),
animation evaluation, skinning translation, non-Linux targets.

## 5. Real-load results (probe evidence)

All loads via safe `ufbx::load_memory` (Rust) and `ufbx_load_memory` (C);
counts identical between the two probes. Mesh counts below are
`scene.meshes`; "tris" = `Mesh.num_triangles`.

| Fixture (in `/tmp` only) | Bytes | sha256 (prefix) | Origin/format (`file`) | nodes/meshes/materials/textures/anim_stacks | Mesh detail |
|---|---|---|---|---|---|
| `fixtures/box.fbx` (assimp) | 17,200 | `ad2d79fe…` | Kaydara FBX binary v7400 | 2 / 1 / 1 / 0 / 0 | 24 verts, 12 faces, 12 tris, 1 UV-less (0 uv sets, 1 color set), material `Material_50` |
| `fixtures/phong_cube.fbx` (assimp) | 17,084 | `49bb5960…` | Kaydara FBX binary v7400 | 2 / 1 / 1 / 0 / 0 | 8 verts, 6 faces, 12 tris, 1 uv set, material `phong1` |
| `fixtures/maxPbrMaterial_metalRough.fbx` (assimp) | 20,439 | `4b259489…` | ASCII FBX 7.7.0 | 2 / 1 / 1 / **7** / 0 | 8 verts, 12 tris; material `PBR Material`, `pbr.base_color.texture` present; textures are external refs (`Textures/albedo.png` etc., content_len=0, has_file=true) |
| `fixtures/blender_293_embedded_textures_7400_binary.fbx` (ufbx data/) | 33,212 | `0747b141…` | Kaydara FBX binary v7400 | 2 / 1 / 1 / **5** / 0 | 8 verts, 12 tris; 5 **embedded** textures (content_len 1589/1547/2283/2773/1729 > 0) |
| `fixtures/maya_textured_cube_7500_binary.fbx` (ufbx data/) | 49,808 | `634f5717…` | Kaydara FBX binary v7500 | 2 / 1 / 1 / **6** / **1** (`Take 001`) | 8 verts, 12 tris; 6 embedded textures (content_len > 0) |
| `fixtures/blender_generated_cube.fbx` (self-generated) | 15,164 | `19e65f4b…` | Kaydara FBX binary v7400 | 2 / 1 / 1 / 0 / 0 | 8 verts, 12 tris, material `ProbeMat` (no image texture) |
| `fixtures/blender_generated_textured_cube.fbx` (self-generated) | 19,228 | `5c1b2980…` | Kaydara FBX binary v7400 | 2 / 1 / 1 / **1** / 0 | 8 verts, 12 tris; 1 embedded texture (`ProbeChecker`, content_len=630 > 0), `pbr_base_color_texture=true` |

Self-generated files: created headless by local Blender 5.3.0
(`blender --background --factory-startup --python gen_blender_fbx*.py`;
first attempt failed on changed exporter kwargs — `export_materials` is no
longer a property in 5.3, corrected to `embed_textures=True` — then succeeded).
The textured variant builds a 4×4 image in-script, packs it, links it to
Principled BSDF base color, exports FBX binary with embedded texture.
Geometry/texture are procedural (probe script), so no third-party asset
license attaches to these two files.

## 6. Fixture hunt (license evidence actually seen)

| Candidate | What was fetched 2026-12-11 | License evidence actually seen | Verdict |
|---|---|---|---|
| **Khronos glTF-Sample-Assets** https://github.com/KhronosGroup/glTF-Sample-Assets | `git/trees/main?recursive=1` HTTP 200, `truncated:false`, 3,255 entries | Extension census of that tree: gltf 220, glb 125, jpg/png/md/… — **0 `.fbx` files** | **VERIFIED absence** of FBX in that repo at fetched HEAD. Not a fixture source. (Repo README describes glTF/.glb forms only.) |
| **Assimp test models** https://github.com/assimp/assimp/tree/master/test/models/FBX | Contents API HTTP 200: `box.fbx` 17,200 B, `phong_cube.fbx` 17,084 B, `maxPbrMaterial_metalRough.fbx` 20,439 B, etc. Raw downloads HTTP 200 (sizes/sha in §5, `/tmp` only) | https://raw.githubusercontent.com/assimp/assimp/master/LICENSE HTTP 200: BSD-style 3-clause license (assimp team) with explicit exception: "**AN EXCEPTION applies to all files in the ./test/models-nonbsd folder.** These are 3d models … copyright of their respective creators…" — i.e. the exception is scoped to `models-nonbsd`; `test/models/FBX/*` files above are outside it and presumptively under the Assimp license. No per-file `.source.txt` exists for `box.fbx` in that listing. | **Best external candidate.** Lead still must copy the Assimp LICENSE attribution into the fixtures dir and sign off acquisition; nothing was copied into the workspace by this probe. Provides binary v7400, ASCII 7.7.0, and PBR-material/external-texture-reference coverage. |
| **ufbx upstream `data/`** https://github.com/ufbx/ufbx/tree/main/data | Recursive tree HTTP 200, `truncated:false`, 3,213 entries, **1,564 `.fbx` files** (incl. `maya_*`, `max_*`, `blender_*`, `synthetic_*`); 2 textured files downloaded to `/tmp`, HTTP 200 (§5) | Repo `LICENSE` (§1) covers the software (MIT/Unlicense dual). **No LICENSE/README for `data/` found** in the tree listing (only `data/picort/*.txt` docs). Per-file license for data files therefore **not explicitly verified**; filenames indicate Maya/Max/Blender-generated test exports by the upstream author. | Probe-/tmp use recorded; **workspace adoption BLOCKED** pending lead clarification (treat as NOT VERIFIED license for committing). Uniquely offers embedded-texture + animation-stack files at tiny size. |
| **Blender test-data** https://projects.blender.org/blender/blender-test-data (`io_tests/fbx`, 92 entries) | Contents API HTTP 200 (root + `io_tests/fbx`); raw fetch of `bl_cube.fbx` HTTP 200 | Root listing contains **no LICENSE file** (dirs + `.gitignore`/`.gitattributes` only) → license **NOT VERIFIED**. Entries are Git LFS pointers: raw `bl_cube.fbx` is 130-byte LFS text (`size 26428` inside the pointer). | **BLOCKED** for adoption in this probe: unclear license + LFS acquisition step. Rich FBX test corpus exists there (skinned/animated/material cases seen in listing) if lead later clears license. |
| **Blender demo "Human Base Meshes"** https://download.blender.org/demo/asset-bundles/human-base-meshes/ | Index HTTP 200 lists `human-base-meshes-bundle-v1.4.1.zip`; HEAD HTTP 200, `content-length: 50643039` (50.6 MB). https://www.blender.org/download/demo-files/ → **HTTP 403** (webfetch and curl+Mozilla UA) | CC0 claim seen only in a websearch snippet of the demo page; the page itself could not be fetched (403), so per-bundle license **NOT VERIFIED** in this pass. Bundle contents/format split NOT VERIFIED. | **BLOCKED for this probe**: 50.6 MB > probe ~20 MB download rule (not downloaded) + license not directly verified. |
| **Autodesk official samples** | GitHub API search `org:Autodesk+fbx` HTTP 200, `total_count: 0` | No official Autodesk sample-FBX URL fetched/verified in this pass. | **NOT VERIFIED / not found** — no claim made. |
| **Self-generated (Blender headless)** | Local Blender 5.3.0 generation + ufbx load both VERIFIED (§4/§5) | Files generated by probe scripts from procedural geometry + in-script generated image; no external asset. Generator scripts are in `/tmp/opencode/fbx-probe/`. | **Cleanest license path**: lead can commit a generated FBX + its generator script + provenance note (record Blender version then). Limitation: Blender-exported FBX only; Maya/Max-origin diversity still desirable (assimp files). |

## 7. Comparison table

Evidence column distinguishes VERIFIED (this probe) from NOT VERIFIED.

| Criterion | Official `ufbx` crate 0.11.7 (FFI via `cc`) | Own FFI wrapper (vendored `ufbx.c`) | Assimp isolated worker | Blender CLI converter |
|---|---|---|---|---|
| License | MIT OR Unlicense (crates.io field + bundled repo LICENSE, fetched) — compatible with deciding under Dabi's MIT OR Apache-2.0 policy; lead confirms final pairing | Same upstream MIT/Unlicense for vendored C; our wrapper code ours | BSD-3-clause-style (LICENSE fetched) with `models-nonbsd` exception | Blender is GPL software used as external tool; generated *output files* from our own scripts carry no third-party asset license (our generation, §5) |
| Build complexity | **VERIFIED**: one build-dep (`cc` 1.13.0 resolved), bundled C compiled by `cc`; clean debug build 9.86 s here. Pin `=0.11.7` (bundles C 0.24.0) | C side **VERIFIED** standalone (17.4 s `-O2`); Rust side = write/maintain bindings for the subset we use + build.rs; duplicates generated.rs effort | **NOT PROBED** (no build attempted). Spec §6.2 positions it as optional isolated fallback; worker IPC/packaging cost is the spec's own framing | Zero in-process build. **VERIFIED**: headless FBX *export* works locally (Blender 5.3.0). FBX *import→glTF* conversion NOT PROBED |
| FFI unsafe surface | Unsafe lives **inside the dependency** (bindgen output + prelude). Our crates keep `#![forbid(unsafe_code)]` (workspace lint `unsafe_code = "forbid"`, `dabi_import`/`dabi_asset_types` both forbid) iff we call only safe wrappers (`load_memory`/`load_file`) and copy data out while `SceneRoot` lives; avoid `*_raw` fns by convention/review. No `unsafe` module of our own needed for slice 1 | **We own the unsafe**: struct-layout mirrors of `ufbx_scene/node/mesh/material`, pointer lifetimes, `ufbx_free_scene` ownership — a narrow `// SAFETY:` module + tests per AGENTS.md. Size: bindings for load/free + ≥4 structs | No Rust FFI if run as separate worker process (spec §6.6 least-privilege isolation fits); IPC contract is ours to design. **NOT PROBED** | No FFI (subprocess). Spec §6.2 forbids requiring Blender for basic FBX workflow, and mandates script-auto-exec disabled/isolated prefs if used as converter — fits fixture generation, not the primary importer |
| Platform targets | **VERIFIED host-only**: Linux x86_64 build here; docs.rs linux build seen. Upstream C platform list (§1) is an upstream claim. Windows/macOS/mobile/wasm builds of the crate: NOT VERIFIED (needs a `cc` toolchain per target) | Same C portability claim; same NOT VERIFIED targets + our layout risk per target | NOT VERIFIED (no probe) | Local Linux Blender VERIFIED; other platforms = whatever user has installed |
| Fixture availability | Upstream repo ships 1,564 FBX test files (§6, license for `data/` NOT VERIFIED); crate repo `tests/` exists upstream (not inspected beyond listing) | Same fixtures as crate route | Its `test/models/FBX` (§6) double as import fixtures with the clearest license evidence seen | Self-generation VERIFIED (§5); generation requires Blender at fixture-creation time only, not at runtime/test time if the FBX is committed |

Secondary crates (`load3d`, `fbx-rs`, `fbx-reader` — pure-Rust descriptions
on crates.io, §2) are recorded for completeness only: **not probed**, no
recommendation either way; the official crate wins on upstream backing
(same author/org, 767k downloads, C 0.24.0 currency) for a spec that
explicitly names ufbx (§6.2).

## 8. Recommendation

**Adopt the official `ufbx` crate pinned at `=0.11.7`** (bundles upstream
C 0.24.0) as the FBX backend behind `dabi_import`, calling only its safe
wrappers. Rationale: license dual MIT/Unlicense fetched verbatim; zero
system-dependency (C source bundled, `cc` build verified end-to-end here
including garbage-input clean error and 7 real loads agreeing with a raw-C
build); keeps `#![forbid(unsafe_code)]` in our crates because FFI stays
inside the audited dependency — the "audited FFI boundary" of §6.2 is this
pin + safe-API-only rule + copy-out translation, reviewed at adoption.
Own-FFI remains the documented fallback if the crate pin ever becomes a
problem (C smoke proves the vendored sources compile standalone).

### Next implementation slice (definition for lead)

1. **Dependency**: add `ufbx = "=0.11.7"` to `dabi_import` (Tier 3 importer;
   exact pin per AGENTS.md stable-dependency rule; commit `Cargo.lock`).
   No new crate initially; split out only if the FFI surface grows.
2. **Entry point**: `import_fbx(bytes: &[u8]) -> Result<ImportOutcome, ImportError>`
   mirroring `import_glb` (`crates/dabi_import/src/lib.rs:316`), using safe
   `ufbx::load_memory(bytes, LoadOpts::default() …)`. Map `ufbx::Error`
   (`type_` + `description`, fields seen in probe) into the existing
   `ImportError`/diagnostic channel — no `unwrap` on untrusted data.
3. **Scoped translation** to current `CanonicalScene`
   (`crates/dabi_asset_types/src/lib.rs:48-174` — positions/normals/indices,
   node T/R/S hierarchy, material base-color factor only):
   nodes (names, children, `local_transform` decomposed to
   translation/quaternion/scale — verify decomposition math against
   `dabi_math` in-slice), meshes (copy positions/normals out of
   `vertex_position`/`vertex_normal` while `SceneRoot` lives; triangulate
   faces via the crate's `triangulate_face_vec`), materials from
   `pbr.base_color` factor (read `MaterialMap` definition first — probe
   only checked texture presence). Everything else (UVs, textures, skins,
   animation, pivots) → diagnostics, per the Phase-1 scope note in
   `dabi_asset_types` (lines 19-22) and spec §6.3. Note `MeshData` today
   has **no UV or material-index field**, so even textured fixtures can
   only be *accepted with diagnostics* in slice 1 — naming that honestly
   matters for §6.6 (see BLOCKED).
4. **Axis/unit handling**: set `LoadOpts.target_axes/target_unit_meters`
   (fields exist) to Dabi convention (RH, Y-up, −Z, meters) *after*
   checking the `CoordinateAxes` enum definitions in the crate source and
   proving conversion on an asymmetric fixture (box fixtures are symmetric —
   weak evidence; a self-generated asymmetric Blender fixture is the cheap
   way to get a directional test).
5. **Validation regardless of upstream** (§6.2 line 238): finite-number
   checks, index/count bounds before allocation, §6.6 budgets via
   `LoadOpts.thread_opts` memory limits (fields seen; set + test in-slice).
6. **Tests**: garbage → clean error (probe-verified behavior, now as a
   committed test); assimp `box.fbx` (binary) semantic expectations
   (1 mesh, 24 verts, 12 tris — probe counts §5); malformed/truncated
   variant fails cleanly.

### What remains BLOCKED

- **Workspace fixture acquisition (lead decision, per probe rules)**:
  - Assimp files: license evidence is the strongest seen (§6), but copying
    them into `fixtures/` + LICENSE attribution is the lead's call.
  - ufbx `data/` files (the only embedded-texture/animation-stack samples
    found at tiny size): per-file license NOT VERIFIED — no `data/`
    LICENSE seen. Do not commit until clarified.
  - Blender test-data: license NOT VERIFIED + Git LFS acquisition.
  - Blender demo bundle: license NOT VERIFIED (page 403), 50.6 MB.
- **§6.6 "real textured FBX" gate**: probe proves ufbx *exposes* embedded
  texture content (5 files, §5) and a self-generated textured FBX exists;
  but `CanonicalScene` cannot represent textures/UVs yet, so the gate
  needs either a texture-representation slice or an explicit lead-scoped
  claim ("imported with texture diagnostics") — do not silently claim it.
- **Unprobed**: axis/unit/pivot conversion correctness; skinning/blend-shape/
  animation mapping to canonical types (types don't exist yet); large-file
  performance and memory limits; malformed-input robustness beyond garbage;
  Windows/macOS/mobile builds of the `cc`-based crate; `ufbx` crate upgrade
  cadence policy (C `0.Y.Z` minor-break warning, §1 — pin + deliberate bumps).

## Appendix — probe artifacts (all outside workspace)

- `/tmp/opencode/fbx-probe/rust-probe/` — `Cargo.toml` (`ufbx "=0.11.7"`),
  `src/main.rs` (garbage test + optional file arg; prints node/mesh/
  material/texture/anim counts), `Cargo.lock`, `target/` (~35 MB build).
- `/tmp/opencode/fbx-probe/c-smoke/` — raw `v0.24.0` `ufbx.h/.c`, `LICENSE`,
  `probe.c`, built `probe` binary.
- `/tmp/opencode/fbx-probe/fixtures/` — 7 FBX files (§5; assimp ×3 fetched
  HTTP 200, ufbx-data ×2 fetched HTTP 200, Blender-generated ×2 local).
- `/tmp/opencode/fbx-probe/gen_blender_fbx.py`, `gen_blender_fbx_textured.py`
  — headless Blender generators (Blender 5.3.0).
- Fetch logs/results retained as JSON/HTML in the same dir
  (`ufbx-contents.json`, `ufbx-tree.json`, `khronos-tree.json`,
  `assimp-fbx.json`, `ufbx-version.json`, `blender-*.json`).
