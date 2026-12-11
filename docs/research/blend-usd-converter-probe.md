# Research note — Blender (.blend) / USD converter probe (Phase 2)

Retrieval/probe date: **2026-12-11** (all external facts unless stated).
Rule: only facts actually seen on fetched pages, in the local Blender
install, or produced by the local probe are stated; everything else is
marked NOT VERIFIED / BLOCKED. Scratch lives outside the workspace:
`/tmp/opencode/converter-probe/` (`scripts/`, `out/`, `fetch/`,
`isolated/`). **No workspace code or fixtures were changed by this probe**;
the only workspace writes are this note and ADR-0007. Outgoing probe
scripts/logs are retained in `/tmp` (see Appendix).

Spec anchors (`/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md`):

- §6.2 line 235: "Blender `.blend`: use optional user-installed/approved
  compatible Blender in a background conversion worker with script
  auto-execution disabled, isolated preferences/filesystem, bounded
  resources, controlled network and only an audited conversion script.
  Generate intermediate glTF or canonical scene data. Report unsupported
  modifiers/material graphs/constraints or baking losses. Do not
  distribute or require Blender for basic GLB/FBX workflows."
- §6.2 line 236: "USD/USDZ/Alembic/CAD: evaluate dedicated SDK or
  converter with license audit, target-specific worker packaging and
  fidelity reporting. Bake/transcode into canonical runtime data; do not
  claim round-trip preservation of arbitrary authored graphs."
- §6.6 line 258: "Isolate native/third-party parsers and converters in
  least-privilege workers where feasible; enforce CPU, wall-time, memory,
  output-size, filesystem and network limits. No shell string
  interpolation, no arbitrary plugin auto-loading, no permission inherited
  from imported documents."

Prior probe: `docs/research/fbx-ufbx-probe.md` (Blender 5.3.0 headless
already proven for FBX *generation*; FBX *import→glTF* was NOT PROBED
there — it is probed here). Fixtures used read-only:
`fixtures/fbx/cube.fbx` (15,164 B, sha256 `6dee802e…876c086`),
`fixtures/fbx/textured_cube.fbx` (19,180 B, sha256 `267bb6da…c263377dde72`),
per `fixtures/fbx/MANIFEST.md`.

## 1. Host facts (probed 2026-12-11)

| Probe | Verbatim result |
|---|---|
| `blender --version` | `Blender 5.3.0`, build date 2026-11-10, build hash `02f0899d78e3`, branch `blender-v5.3-release`, at `~/.local/bin/blender` → `~/.local/opt/blender-5.3.0-linux-x64/blender` |
| `which usdcat usdchecker usdzip usdview assimp` | **none present** (all four USD tools and `assimp` missing from PATH) |
| System `python3 -c "import pxr"` | `ModuleNotFoundError: No module named 'pxr'` (system python3 3.14.10) |
| Blender-bundled python | `pxr` **present**: `/home/xz/.local/opt/blender-5.3.0-linux-x64/5.3/python/lib/python3.13/site-packages/pxr/__init__.py`; Blender python `3.13.13`; `from pxr import Usd` OK; `Usd.GetVersion()` → `(0, 26, 8)`. `pxr.Usd/UsdGeom/Sdf/Gf/UsdShade` all import OK inside Blender |
| USD binaries in Blender install | `find … -name "usd*"` found only `lib/libusd_ms.so`, `lib/usd/<plugin dirs>` (`usdGeom`, `usdShade`, `usdLux`, …) and python `pxr/` modules — **no `usdcat`/`usdview`/`usdzip` executable** in the install |
| Resource-limit tools | `/usr/bin/timeout` (coreutils 9.12), `/usr/bin/prlimit` (util-linux 2.42.4), `/usr/bin/systemd-run` present. `/usr/bin/time` absent |
| Workspace `doctor` | **No `doctor` command exists yet**; `ROADMAP.md:18` lists "`doctor` errors" as PLANNED for Phase 6. §6 below is therefore a *future* detection-report design, not an existing CLI |

Blender license/build identity (local install files): `copyright.txt`
in the install states "subject to the GNU GPL license"; `readme.html`
line 32: "released under the GNU GPL licence". The worker treats Blender
as a user-installed external tool (subprocess only, never linked or
distributed by Dabi) — consistent with spec §6.2 line 235.

## 2. Operator probe (Blender 5.3.0, `--factory-startup`)

Script `/tmp/opencode/converter-probe/scripts/probe_ops.py` → log
`out/probe_ops.log`. Key verbatim lines:

```text
BLENDER_VERSION 5.3.0
PYTHON_VERSION 3.13.13 (main, Apr 25 2025, 12:39:20) [GCC 14.2.1 …]
OP_EXISTS export_scene.gltf
OP_EXISTS export_scene.fbx
OP_EXISTS import_scene.fbx
OP_EXISTS export_scene.usd
OP_EXISTS wm.usd_export
OP_EXISTS wm.usd_import
OP_EXISTS import_mesh.usd
FOUND_OP wm.usd_export
FOUND_OP wm.usd_import
```

Notes that matter for worker code (all probed):

- **glTF export** is `bpy.ops.export_scene.gltf`. Its `export_format`
  RNA enum is *dynamic*: the probe dump showed `ENUM export_format: []`
  and a startup warning `current value '0' matches no enum`. The source
  in the install (`5.3/scripts/addons_core/io_scene_gltf2/__init__.py`,
  `get_format_items`, lines 137–155) returns `GLB` and
  `GLTF_SEPARATE` (plus `GLTF_EMBEDDED` only if an addon preference
  allows it). `bl_info` there: version `(5, 3, 43)`, blender `(5, 3, 0)`;
  exported GLBs carry `generator: "Khronos glTF Blender I/O v5.3.43"`.
  A worker must pass `export_format='GLB'` explicitly, never rely on
  the numeric default.
- Relevant probed glTF defaults: `export_apply=False`,
  `export_yup=True`, `export_materials='EXPORT'`,
  `export_image_format='AUTO'`, `export_texcoords=True`,
  `export_normals=True`, `export_animations=True`,
  `export_skins=True`, `export_morph=True`, `export_lights=False`,
  `export_cameras=False`.
- **USD operators**: `bpy.ops.wm.usd_export` / `bpy.ops.wm.usd_import`
  are the real operators (probed, §5). `export_scene.usd` /
  `import_scene.usd` attributes exist but `get_rna_type()` raises
  `KeyError: 'get_rna_type("EXPORT_SCENE_OT_usd") not found'` — a
  worker must call `wm.usd_export`/`wm.usd_import`, not the alias.
  Probed `wm.usd_export` props include `export_animation`,
  `export_uvmaps=True`, `export_normals=True`, `export_materials=True`,
  `evaluation_mode='RENDER'`, `root_prim_path='/root'`,
  `convert_orientation`, `export_global_forward_selection='NEGATIVE_Z'`,
  `export_global_up_selection='Y'`, `export_textures_mode='NEW'`,
  `triangulate_meshes=False`, `convert_scene_units='METERS'`.
  `wm.usd_import` props include `import_meshes/cameras/lights/materials/
  curves/volumes/skeletons/blendshapes=True`, `read_mesh_uvs=True`,
  `import_usd_preview=True`, `validate_meshes=False`.
- **FBX import** is `bpy.ops.import_scene.fbx` (probed defaults:
  `axis_forward='-Z'`, `axis_up='Y'`, `use_custom_normals=True`,
  `use_anim=True`, `global_scale=1.0`). A worker calling it with only
  `filepath=` gets those defaults; axis/unit correctness on asymmetric
  geometry is NOT VERIFIED here (probe cubes are symmetric, §3.2).
- **Auto-exec preference probed**: with `--factory-startup`,
  `bpy.context.preferences.filepaths.use_scripts_auto_execute` is
  `False`. `--help` verbatim: `-y or --enable-autoexec` "Enable
  automatic Python script execution", `-Y or --disable-autoexec`
  "Disable automatic Python script execution (Python-drivers & startup
  scripts), (default)"; `--offline-mode` "Disallow internet access,
  overriding the preference"; `--python-exit-code <code>` "Set the
  exit-code … if a Python exception is raised (only for scripts
  executed from the command line)"; env vars `BLENDER_USER_CONFIG`,
  `BLENDER_USER_SCRIPTS`, `BLENDER_USER_EXTENSIONS`,
  `BLENDER_USER_DATAFILES`, `BLENDER_SYSTEM_PYTHON`, `TMPDIR` are
  documented in `--help` output. All used in §6 probes.

## 3. Blender → glTF probe (FBX inputs, real conversion)

Conversion script (worker-shaped prototype, `/tmp/opencode/converter-probe/scripts/fbx_to_glb.py`):
`read_factory_settings(use_empty=True)` → `import_scene.fbx(filepath)` →
print objects/meshes/materials/images → `export_scene.gltf(filepath,
export_format='GLB', export_apply=True, export_yup=True,
export_materials='EXPORT', export_image_format='AUTO',
export_texcoords=True, export_normals=True, export_animations=False)`.
Note `export_animations=False` was set in *this probe's* script
(static-asset focus); animation fidelity through the funnel is NOT
VERIFIED here (§8).

### 3.1 Commands and verbatim outcomes

```sh
blender --background --factory-startup --disable-autoexec --offline-mode --python-exit-code 1 --python /tmp/opencode/converter-probe/scripts/fbx_to_glb.py -- "/home/xz/Projects/Dabi engine/fixtures/fbx/cube.fbx" /tmp/opencode/converter-probe/out/cube_from_blender.glb
# CONVERT_IN …cube.fbx … AFTER_IMPORT objects=[('ProbeCube', 'MESH')] meshes=1 materials=1 images=[]
# INFO … Finished glTF 2.0 export in 0.015322685241699219 s
# GLB_EXPORT_OK …/cube_from_blender.glb exists=True size=1964   EXIT:0

blender --background --factory-startup --disable-autoexec --offline-mode --python-exit-code 1 --python /tmp/opencode/converter-probe/scripts/fbx_to_glb.py -- "/home/xz/Projects/Dabi engine/fixtures/fbx/textured_cube.fbx" /tmp/opencode/converter-probe/out/textured_cube_from_blender.glb
# AFTER_IMPORT objects=[('ProbeCube', 'MESH')] meshes=1 materials=1 images=[('ProbeChecker', (4, 4))]
# GLB_EXPORT_OK …/textured_cube_from_blender.glb exists=True size=2756   EXIT:0
```

Logs: `out/cube_fbx_to_glb.log`, `out/textured_fbx_to_glb.log` (in
`/tmp/opencode/converter-probe/`).

### 3.2 Independent parse (system python3, stdlib only)

Script `scripts/parse_glb.py` → `out/parse_glb.log`:

| GLB | Bytes | sha256 | Header/chunks | Mesh/material/image |
|---|---|---|---|---|
| `cube_from_blender.glb` | 1,964 | `d5bbd4cd90e88f0dd7c944c54b8145cc95101a63f933d160c7251ddc4b1685df` | magic `glTF`, v2, length matches; JSON 1,096 B + BIN 840 B | 1 mesh `Cube`, node `ProbeCube`, 24 verts / 36 indices, POSITION ±1; material `ProbeMat` baseColor `[0.8,0.2,0.1,1]`, metallic 0.25, roughness 0.4; **no images** |
| `textured_cube_from_blender.glb` | 2,756 | `84b05dadbcc7e73e42344f5ffe26e95e7330ec1a47c1034f16eb374cceea2ec0` | magic `glTF`, v2, length matches; JSON 1,256 B + BIN 1,472 B | same geometry/material factors; `baseColorTexture index 0`; image `ProbeChecker`, `mimeType image/png`, **embedded** as bufferView 4, 630 B — exactly the FBX embedded PNG size recorded in the ufbx probe |

### 3.3 Through our own importer (read-only execution)

```sh
cargo run -q -p asset_gallery -- /tmp/opencode/converter-probe/out/cube_from_blender.glb /tmp/opencode/converter-probe/out/cube_from_blender.ppm
# import: meshes=1 nodes=1 vertices=24 triangles=12
# render: mesh 'Cube' bounds [-1.0,-1.0,-1.0] .. [1.0,1.0,1.0] base_color [0.8, 0.2, 0.1, 1.0]
# render: 256x256 non_clear_pixels=52549 center=Some([187, 99, 70, 255])   EXIT:0
cargo run -q -p asset_gallery -- /tmp/opencode/converter-probe/out/textured_cube_from_blender.glb /tmp/opencode/converter-probe/out/textured_cube_from_blender.ppm
# import: meshes=1 nodes=1 vertices=24 triangles=12
# diagnostic: texture samplers not imported (Phase 2): 1 texture(s) reference a sampler; sampler state dropped
# render: … base_color [1.0, 1.0, 1.0, 1.0] … non_clear_pixels=52549 center=Some([206, 206, 206, 255])   EXIT:0
```

Honest reading: both GLBs import and render through the existing
pipeline. The textured GLB's *conversion* is correct (embedded PNG +
`baseColorTexture` in the file, §3.2), but the current importer/render
path does not sample it (white base color + sampler diagnostic) — a
Phase-2 importer limitation, not a Blender-conversion loss. Symmetric
±1 cubes also do **not** verify axis/unit conversion (§2).

Extra (beyond the two required fixtures): `skinned_cube.fbx` through
the same script → 5,144 B GLB with `skins[0].joints=[2,1,0]`,
JOINTS_0/WEIGHTS_0 accessors, `animations: None` (because the probe
script sets `export_animations=False`). Skin survives FBX→Blender→GLB;
animation through the funnel remains NOT VERIFIED.
## 4. `.blend` input probe (native open + roundtrip)

Created in /tmp by `scripts/gen_blend.py` (cube `ProbeCube` size 2,
`ProbeMat` base (0.2,0.8,0.1), metallic 0, roughness 0.5, **plus a text
block `evil_marker.py`** whose body writes
`/tmp/opencode/converter-probe/out/AUTOEXEC_RAN.txt`, **plus a scripted
driver** on `location.x` calling `__import__('os').system('echo DRIVER > …/DRIVER_RAN.txt')`):
saved `out/cube.blend` (88,777 B, sha256 `cf1ad198…efe1335a72f04eec334`;
first bytes `28 b5 2f fd` — zstd-compressed blend as saved by 5.3).
At save time, with autoexec disabled, Blender logged
`BPY_driver_exec: restricted access disallows name '__import__', enable auto-execution to support`
and no marker existed.

Roundtrip (reopen + export, §6.2 trust sequence):

```sh
blender --background --factory-startup --disable-autoexec --offline-mode --python-exit-code 1 /tmp/opencode/converter-probe/out/cube.blend --python /tmp/opencode/converter-probe/scripts/export_current_glb.py -- /tmp/opencode/converter-probe/out/cube_from_blend.glb
# EXPORT_CURRENT objects=[('ProbeCube', 'MESH')] texts=['evil_marker.py'] use_scripts_auto_execute=False
# GLB_EXPORT_OK …/cube_from_blend.glb size=1948   EXIT:0   (no marker files)
```

Parsed GLB: 1,948 B, `glTF` v2, mesh `Cube` 24 verts ±1, material
`ProbeMat` baseColor `[0.2,0.8,0.1,1]`, metallic 0, roughness 0.5.
`cargo run -q -p asset_gallery -- …/cube_from_blend.glb …/cube_from_blend.ppm`
→ `import: meshes=1 nodes=1 vertices=24 triangles=12`,
`center=Some([99, 187, 70, 255])`, EXIT:0. So `.blend`→GLB→our importer
is VERIFIED at cube level (same-version 5.3.0 → 5.3.0 only).

Version-compat caveat (manual page fetched 2026-12-11,
https://docs.blender.org/manual/en/latest/files/blend/compatibility.html,
"Last updated on 2026-12-11" in page footer): backward compat "usually
straight-forward … very good and usable results" but only guaranteed for
a limited time ("never less than a full major release cycle");
forward compat: "loss of feature should always be expected when opening
a blend-file saved with a more recent version"; complete incompatibility
is possible across major versions ("older Blender will fail opening …
with a message stating which minimal version is needed"), with the
previous LTS kept as a converter bridge. A worker must therefore record
the Blender version used and expect silent feature loss — not failure —
on newer files; this was NOT probed with cross-version files (§8).

## 5. USD reality

### 5.1 Export via Blender (probed)

Script `scripts/export_usd.py` calls `bpy.ops.wm.usd_export` on the
§4 blend (driver refused under `-Y`, export unaffected):

| Output | Bytes | Header (python3 read) | Roundtrip |
|---|---|---|---|
| `cube_from_blend.usd` | 2,745 | `PXR-USDC` crate | pxr opens (§5.2); Blender re-imports → GLB (§5.2) |
| `cube_from_blend.usdc` | 2,745 | identical `PXR-USDC` | same size as `.usd` — extension `.usd` defaults to crate in this build |
| `cube_from_blend.usda` | 2,772 | `#usda 1.0\n(\n    defaultPrim = "root"\n    doc = "Blender v5.3.0"\n` | pxr opens |
| `cube_from_blend.usdz` | 2,911 | `PK\x03\x04` ZIP; single entry `cube_from_blend.usdc` (2,745 B, stored, compress_type 0) | pxr opens |

All four exports EXIT:0 (`USD_EXPORT_RESULT {'FINISHED'}`), ~26–62 ms
exporter-reported. Manual (fetched 2026-12-11,
https://docs.blender.org/manual/en/latest/files/import_export/usd.html)
states: "To export the Blender scene as a USDZ archive, set the file
extension of the output file to .usdz" — matches probe behaviour.

### 5.2 Parse + USD→GLB roundtrip (probed)

Inside Blender's python (`scripts/pxr_probe_usd.py`, pxr 26.8):
`Usd.Stage.Open` succeeds on `.usd`, `.usdz`, `.usda`; prims seen:
`/root` (Xform, defaultPrim), `/root/ProbeCube` (Xform),
`/root/ProbeCube/Cube` (Mesh), `/root/_materials` (Scope),
`…/ProbeMat` (Material), `…/Principled_BSDF` (Shader).

```sh
blender --background --factory-startup --disable-autoexec --offline-mode --python-exit-code 1 --python /tmp/opencode/converter-probe/scripts/fbx_to_glb.py -- /tmp/opencode/converter-probe/out/cube_from_blend.usd /tmp/opencode/converter-probe/out/cube_from_usd.glb
# AFTER_IMPORT objects=[('_materials', 'EMPTY'), ('Cube', 'MESH')] … size=1964 EXIT:0
cargo run -q -p asset_gallery -- …/cube_from_usd.glb …/cube_from_usd.ppm
# import: meshes=1 nodes=2 vertices=24 triangles=12 … base_color [0.2,0.8,0.1,1.0] EXIT:0
```

Note the USD→Blender import materialises the `_materials` Scope as an
EMPTY node (manual §5: Scopes import as empties at origin); the GLB
therefore has 2 nodes. pxr is usable **only inside Blender's python**
on this host (§1) — a native reader cannot assume it.

### 5.3 OpenUSD upstream facts (fetched 2026-12-11, for a future decision)

- https://openusd.org/release/ fetched OK: header "26.11 documentation";
  body states USD is "a high-performance extensible software platform
  for collaboratively constructing animated 3D scenes" (Pixar).
- GitHub API `repos/PixarAnimationStudios/OpenUSD/releases/latest`:
  **v26.11.1, published 2026-10-21**, no release assets listed.
- License — https://raw.githubusercontent.com/PixarAnimationStudios/OpenUSD/dev/LICENSE.txt
  fetched OK (49 KB). Verbatim opening: "Note: The Tomorrow Open
  Source Technology License 1.0 differs from the original Apache
  License 2.0 in the following manner. Section 6 ("Trademarks") is
  different." GitHub API reports the repo license as `Other` /
  `SPDX NOASSERTION`. **So the fetched license is an Apache-derived
  modified license, not plain Apache-2.0** — a license audit (spec
  §6.2 line 236) must record this precisely before any adoption.
- Building OpenUSD was **not attempted** (heavyweight C++ SDK +
  plugins; per task rules "do NOT attempt building OpenUSD"). A native
  reader is therefore DEFERRED in ADR-0007 with revisit triggers.
## 6. Security design (spec §6.6) — trust probes + worker contract

### 6.1 Blender trust model (manual, fetched 2026-12-11)

https://docs.blender.org/manual/en/latest/advanced/scripting/security.html
— verbatim substance: "Automatic execution is disabled by default";
auto-exec vectors are **Registered Text-Blocks** ("A text data-block can
have its Register option enabled which means it will load on start") and
**Animation Drivers** ("Python expressions … Drive values"); manual
vectors that run even with auto-exec off: running a script in the Text
editor, and Freestyle rendering; controls: per-file Trusted Source,
preference "Auto Run Python Scripts", command-line `-y/--enable-autoexec`
/ `-Y/--disable-autoexec` override preferences. Preference page
(https://docs.blender.org/manual/en/latest/editors/preferences/save_load.html):
"Python scripts (including driver expressions) are not executed by
default for security reasons"; untrusted-path exclusions exist.

### 6.2 Probe sequence (synthetic malicious `.blend`, §4)

Final consolidated run `out/final_trust_sequence.log` (markers deleted before):

| Step | Command (essence) | Result |
|---|---|---|
| A | `blender -b cube.blend --disable-autoexec --python-expr "print('OUR_EXPR_RAN')"` | OUR expr ran (`objects=['ProbeCube']`); driver **refused** (`restricted access disallows name '__import__'`); **no marker files**; text block present in `bpy.data.texts` but not executed |
| B | same with `--enable-autoexec` (`-y`) positive control | `DRIVER_RAN.txt` **created** ("DRIVER\n") — proof the test can detect execution; text marker still **absent** (our text block was not Register-enabled, consistent with §6.1) |
| C | `--disable-autoexec … --python-text evil_marker.py` | `AUTOEXEC_RAN.txt` created, `EVIL_TEXT_EXECUTED` printed — an *explicit* `--python-text` by name runs file-supplied code even under `-Y`. A worker must never use it |
| D | `--python-expr` with OUR expression | runs (A/B) — worker-supplied code via `--python <worker script>` / `--python-expr` is the intended channel, never file content |

Isolation probe (`out/isolation_env.log`): with `BLENDER_USER_CONFIG/
DATAFILES/SCRIPTS/EXTENSIONS` + `TMPDIR` pointed at empty `/tmp/…/isolated/`
dirs, `bpy.utils.user_resource(...)` returned those dirs,
`use_scripts_auto_execute=False`, `use_online_access=False`; dirs stayed
empty after a `--factory-startup` run. `--offline-mode` exists in
`--help`; on this host `use_online_access` was `False` both with and
without the flag (factory defaults), so flag *efficacy* is NOT VERIFIED —
worker must layer OS-level network denial, not trust the flag alone.

Resource probes: `timeout 3 blender … --python-expr "…time.sleep(30)…"`
→ killed, **exit 124**, `SLEEP_END` never printed (`out/timeout_probe.log`):
wall-time enforcement must be external (Blender exposed no self-timeout
in `--help`). `prlimit --as=8589934592 blender … print('PRLIMIT_AS_8G_OK')`
→ OK (`out/prlimit_probe.log`): an 8 GiB address-space limit permits
startup here, but efficacy/sizing at scene scale is NOT VERIFIED (AS
limits interact with Blender thread reservations; RSS/cgroup accounting
belongs to the implementation slice).

Malformed inputs (worker must fail closed, publish nothing):

```text
garbage.blend (18 B):  ERROR File format is not supported …   EXIT:1, no output GLB
truncated.fbx (500 B): OSError: failed to read complete nested block, expected 1884 bytes, but only got 442
                       RuntimeError: Error: Couldn't open file …   EXIT:1, no output GLB
```

### 6.3 Converter worker contract (draft for ADR-0007)

Future Tier-6 `dabi_import_worker` (`ARCHITECTURE.md:28`, PLANNED),
separate least-privilege process holding no engine state:

1. **Invocation**: argv array (no shell string, spec §6.6). Blend:
   `blender --background --disable-autoexec --offline-mode --python-exit-code 1 <staged-input.blend> --python <worker-script> -- <output.glb>`.
   FBX/USD: add `--factory-startup`, worker script imports then exports.
   Argument **order matters** in Blender (executed in order given) —
   input file before `--python`, per probes above.
2. **Code provenance**: only the worker's own audited script runs.
   Never `--python-text`, never `--python-expr` containing
   file-derived text, never `-y`. No `--python-use-system-env` /
   `--python-use-user-env` (keeps Blender's bundled python isolated).
3. **Environment**: `BLENDER_USER_CONFIG/DATAFILES/SCRIPTS/EXTENSIONS`
   + `TMPDIR` = fresh per-job temp dir (probed §6.2); strip
   `PYTHONPATH`-style leaks from the inherited env; absolute Blender
   path resolved at detection time, not searched per job.
4. **Staging**: copy input (+ worker-declared dependencies only, path-
   checked) into the temp dir; worker writes exactly one expected
   `.glb` there; host reads only that file, then deletes the dir.
   External relative textures/libraries a `.blend` references resolve
   relative to the staged copy — dependency behaviour NOT VERIFIED (§8),
   so v1 supports self-contained inputs and reports missing deps.
5. **Limits (fail-closed)**: input-size pre-check; wall timeout killing
   the process group (probe exit 124); memory via prlimit/cgroup where
   available; output-size cap checked before and after; CPU via
   timeout + optional `nice`/cgroup CPU quota (design only).
6. **Network**: `--offline-mode` plus OS sandbox/no-egress where the
   platform allows; worker script performs no downloads (spec §6.6
   "Reject remote texture fetches by default").
7. **Trust boundary**: Blender output is untrusted. Host checks exit
   status (`--python-exit-code 1`; malformed probes exit 1), output
   existence/size, GLB magic/version/length, then feeds bytes to the
   existing bounds-checked `import_glb`
   (`crates/dabi_import/src/lib.rs`: buffer reads bounded by declared
   `byteLength` lines 143–149; accessor out-of-bounds errors lines
   290–317; `import_glb` line 452). No partial output is published to
   the cache (spec §6.3 atomic publication direction).
8. **Provenance/cache key**: `importer_id="blender_cli"`,
   `importer_version` = Blender version + glTF addon version + worker
   script version; settings JSON = the fixed export settings (§3).
   Version changes re-convert (spec §6.3 line 244).
9. **Detection (opt-in, future `dabi doctor`)**: report Blender path,
   `--version`, and operator presence (`export_scene.gltf`,
   `import_scene.fbx`, `wm.usd_import`, `wm.usd_export`) exactly as
   probed in §2. Absence disables only converter backends; native
   GLB/FBX/OBJ paths are unaffected (ADR-0007 (c)).

## 7. Fidelity losses — probe observations + manual statements

Required reporting per conversion (spec §6.2 line 235). `VERIFIED` =
this probe; `MANUAL` = fetched 5.3 manual statement, not re-probed.

- **Modifiers evaluated, stack lost (VERIFIED).** Cube + Subsurf(2) +
  Bevel(0.1, seg 2): `export_apply=False` → GLB 1,732 B, 24 verts,
  bounds ±1 (modifiers silently dropped — the default!). `export_apply=True`
  → GLB 14,448 B, 384 verts, bounds ±0.8395 (subdivision shrink baked).
  Manual (…/addons/scene_gltf2.html, fetched): "Apply Modifiers — Export
  objects using the evaluated mesh, meaning the resulting mesh after all
  Modifiers have been calculated." Worker default MUST be
  `export_apply=True` and MUST report evaluated modifiers + vertex-count
  deltas; evaluation can explode size → resource limits (§6.3).
- **Constraints baked, concept lost (VERIFIED).** Copy-Location
  constraint to an empty at (5,7,0): after `view_layer.update()` the
  evaluated matrix is (5,7,0); exported GLB node translation is
  `[5, 0, -7]` (Y-up conversion) and no constraint exists in glTF JSON.
  Animated constraints would need sampling; our probe used static
  export with `export_animations=False` — animated-constraint fidelity
  NOT VERIFIED.
- **Drivers refused under `-Y` (VERIFIED, §6.2).** Driver-driven values
  silently stay at their non-driven defaults (probe cube exported at
  origin). Worker script should *enumerate* drivers/texts (data only)
  and report "N drivers not evaluated (auto-exec disabled)" as a loss.
- **Materials approximated (MANUAL).** glTF exporter recognises
  Principled-BSDF arrangements (base color/metallic/roughness/normal/
  emissive) and builds metal/rough PBR; arbitrary node graphs are
  approximated or dropped. Image textures must end up PNG/JPEG (addon
  converts others, slower).
- **Non-mesh data (MANUAL):** "curves and other non-mesh data are not
  preserved, and must be converted to meshes prior to export"; quads/
  n-gons triangulated; discontinuous UVs/flat edges split vertices
  (vertex counts grow — report counts, don't hide it).
- **USD-specific (MANUAL, …/files/import_export/usd.html):** importer
  "does not yet handle certain USD composition concepts, such as layers
  and references"; file sequences unsupported; PreviewSurface→Principled
  conversion "can be lossy"; exporter does not support invisible
  objects/layers/variants, perspective cameras only, absolute shape
  keys unsupported, "Modifiers in addition to Armature modifiers will
  not be applied" (USD export), MaterialX export "currently not
  supported". USD→Blender→GLB therefore double-converts: report both
  hops' losses; never claim authored-graph round-trip (spec line 236).
- **Our importer stage (VERIFIED, §3.3):** textures/samplers dropped
  with diagnostic in current `asset_gallery` path — conversion success
  ≠ render fidelity; gate claims must name the stage.
## 8. NOT VERIFIED / BLOCKED (honest list)

- **Native USD reader / OpenUSD build: BLOCKED (not attempted)** per
  task rules — heavyweight SDK; only upstream facts fetched (§5.3).
  Alembic/CAD: not probed at all; no claims.
- **Assimp CLI conversion: BLOCKED-that-probe** — `assimp` binary
  absent on host; only its LICENSE was fetched (§5.3/ADR table).
  No installs performed (per rules).
- **Animation through the Blender funnel**: probe script set
  `export_animations=False` throughout; skinned FBX kept its skin but
  `animations: None`. Animated transforms/geometry, USD time samples,
  constraint/driver-driven animation: NOT VERIFIED.
- **Axis/unit/pivot conversion correctness**: probe geometry is
  symmetric cubes; directional tests (asymmetric, scaled, pivoted)
  are still owed (same caveat as the ufbx probe).
- **Cross-version `.blend` compat**: created+reopened with 5.3.0 only;
  backward/forward loss claims are manual statements (§4), not probed.
  Registered text blocks (Register option) were not probed — our text
  block was unregistered; §6.1 manual says registered ones auto-load
  when auto-exec is allowed, which is precisely why `-Y` is mandatory.
- **External dependencies**: relative textures, linked libraries,
  USD references/layers, USDZ texture-copy modes — not probed.
- **Resource-limit efficacy at scale**: timeout kill probed (exit
  124); `prlimit --as=8GiB` startup probed; memory/CPU enforcement on
  real scenes, Blender VA behaviour under tight limits, and
  `systemd-run`/cgroup paths: NOT VERIFIED.
- **Network isolation efficacy**: `--offline-mode` flag exists;
  `use_online_access=False` with/without it on this host (factory
  defaults) — actual egress blocking NOT VERIFIED. No network probe
  was run inside the worker shape.
- **Other platforms**: Blender paths/flags are Linux-probed here;
  Windows/macOS worker invocation NOT VERIFIED.
- **USD composition fidelity** (layers/references/variants, MaterialX
  graphs): MANUAL statements only (§7); the probed USD was a trivial
  single-layer cube stage.

## Appendix — probe artifacts (all outside workspace)

Root: `/tmp/opencode/converter-probe/`

- `scripts/probe_ops.py` → `out/probe_ops.log` (§2 operator/RNA dump,
  pxr-in-Blender imports, autoexec pref).
- `scripts/fbx_to_glb.py` — FBX/USD/GLB→GLB converter prototype (§3, §5.2).
- `scripts/parse_glb.py` → `out/parse_glb.log`, `out/parse_blend_glb.log`,
  `out/parse_usd_glb.log`, `out/parse_skinned.log`, `out/parse_modifier.log`,
  `out/parse_constraint.log` (stdlib GLB parser used for §3.2/§4/§5/§7).
- `scripts/gen_blend.py`, `scripts/export_current_glb.py`,
  `scripts/export_current_glb_param.py` — §4 blend + §7 modifier/constraint
  generation/exports (`out/cube.blend`, `out/modifier_cube.blend`,
  `out/constraint_cube.blend`).
- `scripts/export_usd.py`, `scripts/pxr_probe_usd.py` →
  `out/usd_export_*.log`, `out/pxr_probe.log`, `out/pxr_version.log` (§5).
- `out/final_trust_sequence.log`, `out/blend_open_*.log`,
  `out/blend_python_text.log`, `out/isolation_env.log`,
  `out/timeout_probe.log`, `out/prlimit_probe.log`,
  `out/garbage_blend.log`, `out/truncated_fbx.log` (§6).
- `out/*.glb|*.usd|*.usdz|*.ppm` — conversion outputs (§3–§5, §7);
  note `AUTOEXEC_RAN.txt`/`DRIVER_RAN.txt` in `out/` reflect the last
  deliberate `-y`/`--python-text` positive-control runs (§6.2).
- `fetch/` — raw fetched pages (`openusd-release.html`,
  `openusd-LICENSE.txt`, Blender manual HTML + extracted `.txt`):
  USD manual, blend compatibility, scripting security, preferences
  save/load, glTF 2.0 addon page (all docs.blender.org, 5.3 manual,
  fetched 2026-12-11).

Decision record: `docs/adr/0007-blend-usd-converters.md` (PROPOSED).



