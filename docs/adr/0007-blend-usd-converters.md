# ADR 0007 — Blend/USD converters: opt-in Blender CLI worker → glTF-Binary (native USD reader deferred)

Status: **PROPOSED** (2026-12-11). Design + evidence only; no code in
this ADR. Implementation slices follow separately (Tier-6 worker, see
`ARCHITECTURE.md:28`: `dabi_import_worker` is PLANNED there).
Scope/gates: spec §6.2 lines 235–236 (Blender `.blend` worker; USD/USDZ
SDK/converter evaluation), §6.6 line 258 (least-privilege workers,
CPU/wall-time/memory/output/filesystem/network limits, no shell
interpolation), §6.3 line 244 (content-addressed cache keyed by source +
importer version + settings). Evidence: `docs/research/blend-usd-converter-probe.md`
(this change; Blender 5.3.0 headless probes in `/tmp/opencode/converter-probe/`,
fetches 2026-12-11). Native GLB/FBX/OBJ paths are unaffected and stay
primary (§6.2 lines 231–233; FBX via pinned `ufbx` per
`docs/research/fbx-ufbx-probe.md`).

## Context

Phase 2 needs `.blend` and USD/USDZ/Alembic-class inputs without putting
a heavyweight native parser into the engine or runtime. The probe
established, on this host (Blender 5.3.0):

- **FBX→glTF-Binary via Blender works and lands in our own importer**:
  `cube.fbx` → 1,964 B GLB, `textured_cube.fbx` → 2,756 B GLB with the
  630 B PNG embedded; both pass `asset_gallery` import + offscreen
  render (research §3). A third fixture, `skinned_cube.fbx`, also
  converts with its skin intact (research §3.3).
- **`.blend` round-trips natively**: a probe-created `.blend` reopens
  headless and exports to GLB, which imports/renders in `asset_gallery`
  (research §4).
- **USD works through Blender both ways**: `wm.usd_export` writes
  `.usd`/`.usdc` (`PXR-USDC` crate), `.usda` (text), and `.usdz`
  (ZIP containing one `.usdc`); `wm.usd_import` reads them back to GLB,
  which imports/renders. Blender bundles `pxr` 26.8 usable from its
  python; the system python and PATH have **no** `pxr`, `usdcat`,
  `usdchecker`, `usdzip`, or `usdview` (research §1/§5).
- **Trust model is probe-verified, not assumed**: with
  `--disable-autoexec` a scripted driver in a synthetic `.blend` is
  refused (`BPY_driver_exec: restricted access disallows name
  '__import__'`) and writes nothing; our own `--python-expr` still runs;
  with `--enable-autoexec` the same driver *did* execute (positive
  control); `--python-text <name>` executed a text block on demand
  (research §6.2). The manual (fetched 2026-12-11) confirms automatic
  execution is disabled by default, auto-exec vectors are registered
  text blocks + animation drivers, `-y`/`-Y` override preferences, and
  manual vectors (Text-editor run, Freestyle rendering) exist outside
  auto-exec.
- **Fidelity losses are concrete, not hypothetical**: `export_apply=False`
  (the default) silently dropped Subsurf+Bevel (24 verts); `True` baked
  them (384 verts, shrunk bounds). A Copy-Location constraint was baked
  into static node translation and lost as a concept. Driver-driven
  values are refused under `-Y`. glTF material export only recognizes
  Principled-BSDF node arrangements; USD import does not handle USD
  layers/references, and USD export does not support layers/variants/
  invisible objects (manual statements, research §7).
- **OpenUSD licensing is not plain Apache-2.0 as fetched**: upstream
  `LICENSE.txt` is "Tomorrow Open Source Technology License 1.0" —
  Apache-2.0-derived with a modified Trademarks §6; GitHub reports
  license `Other`/`NOASSERTION`. Latest release fetched:
  v26.11.1 (2026-10-21); docs site is 26.11; Blender bundles pxr 26.8
  (research §5.3). A native build was not attempted (heavyweight C++
  SDK + plugins; per-probe rules).

## Decision (PROPOSED)

### (a) Phase-2 converters = opt-in Blender CLI worker → glTF-Binary intermediate

A future Tier-6 `dabi_import_worker` (separate process, `ARCHITECTURE.md:28`)
runs user-installed Blender headless to transcode into **glTF-Binary
(.glb)**, which then enters the existing bounds-checked `import_glb`
path. Blender is the funnel for:

1. **`.blend` (primary for this format)** — Blender opens it natively;
   worker = `blender -b <input.blend> --python <worker script> -- <out.glb>`
   (research §4). No other probed tool reads `.blend`.
2. **USD/USDZ (via Blender)** — `bpy.ops.wm.usd_import` →
   `export_scene.gltf(GLB)`; probed `.usd`→GLB end-to-end (research §5.2).
   Alembic/CAD are **not** claimed: not probed here; they join this
   funnel only with their own probe + fixtures.
3. **FBX-via-Blender (secondary fallback only)** — probed working
   (research §3), but the **native `ufbx` importer remains the primary
   FBX path** (spec §6.2 line 232, prior probe/ADR). The Blender FBX
   route exists for cases the ufbx slice reports unsupported, and as a
   diagnostic cross-check. It must never become required for FBX.

Worker invocation contract (full draft in research §6.3; summary):

- argv array, no shell interpolation (spec §6.6); absolute Blender path
  resolved at detection time; flags `--background --factory-startup
  --disable-autoexec --offline-mode --python-exit-code 1`; env
  `BLENDER_USER_{CONFIG,DATAFILES,SCRIPTS,EXTENSIONS}` + `TMPDIR`
  pointed at a fresh worker temp dir; no `--python-use-system-env`,
  no `--enable-autoexec`, **never** `--python-text`/`--python-expr`
  built from file contents. Only the worker's own audited conversion
  script (`--python <path>`, inputs via `--` argv) runs.
- glTF settings fixed by the worker and recorded in provenance:
  `export_format='GLB', export_apply=True, export_yup=True,
  export_materials='EXPORT', export_image_format='AUTO',
  export_texcoords=True, export_normals=True` (`export_animations`
  per import settings; animation was NOT PROBED in this probe —
  research §6.1/§8 — so animation-enabled conversion needs its own
  slice probe before being claimed).
- Resource limits enforced by the worker host, fail-closed: input-size
  pre-check, wall-time timeout killing the process group (probe:
  GNU `timeout` → exit 124), memory via `prlimit`/cgroup where the
  platform offers it (8 GiB AS limit let Blender start on this host;
  efficacy at scene scale NOT VERIFIED), output-size cap, temp-dir
  staging (inputs copied in, only the expected `.glb` read out),
  no network (`--offline-mode` + OS sandbox where available;
  flag-only efficacy NOT VERIFIED — research §6.2).
- Trust boundary = our GLB importer: Blender output is untrusted bytes
  until `import_glb` bounds-checks it (`crates/dabi_import/src/lib.rs`
  accessor/bufferView validation, e.g. lines 143–149, 290–317, 452).
  Worker additionally checks exit status (malformed `.blend`/FBX
  probed → exit 1, no output), GLB magic/version/length, and output
  size before handing bytes over. No partial output is published.
- Cache/provenance (spec §6.3 line 244): `importer_id = "blender_cli"`,
  `importer_version` includes Blender version + glTF addon version +
  worker-script version (probe: Blender 5.3.0 / addon v5.3.43), and
  `settings_json` records the fixed export settings above. A Blender
  upgrade therefore re-converts instead of silently reusing blobs.
- **Fidelity-loss reporting is part of the conversion report, not
  optional** (spec §6.2 line 235): the worker script enumerates
  (without executing) modifiers, constraints, drivers, and text
  blocks, and the report must state, per asset: modifiers evaluated
  (`export_apply=True`) with before/after vertex counts when they
  change geometry; constraints/drivers baked at the current frame or
  refused (driver-dependent values under `-Y` are a *loss to report*,
  research §6.2/§7); material-graph approximations to metal/rough PBR;
  curves/non-mesh converted to meshes; USD layers/references/variants
  not carried (manual); textures embedded vs external. Losses are
  diagnostics on a successful import, mirroring existing importer
  diagnostics — never silent substitution.

### (b) Native USD reader DEFERRED

No OpenUSD/pxr native reader is adopted in Phase 2. Rationale from
probe evidence: (i) Blender already provides a probed USD→GLB path on
this host with bundled pxr 26.8; (ii) no system OpenUSD (`usdcat` etc.
absent) and building OpenUSD was not attempted — it is a large C++
SDK with plugin/runtime packaging per target (spec §6.2 line 236
"target-specific worker packaging"), which Phase 2 does not need
while (a) works; (iii) licensing needs the spec's license audit first:
as fetched, OpenUSD is Tomorrow License 1.0 (Apache-derived, modified
trademark clause), **not** plain Apache-2.0, and Dabi is MIT OR
Apache-2.0 — a lead/legal determination is required before vendoring
(ADR records the fetched text; it does not give legal advice).

Revisit triggers for a native reader: Blender absent/unacceptable in a
target environment (no-3D-tool installs, CI lanes); real USD fixtures
whose layers/references/variants or PreviewSurface graphs lose data
through the Blender funnel beyond acceptable diagnostics; a probed,
maintained Rust USD subset reader appears; or OpenUSD packaging
shrinks to a probed, license-cleared worker. Any revisit starts with
fixtures + the §6.6 positive/malformed gates (spec line 260), not by
inference.

### (c) Converter availability is opt-in detection, never a requirement

- Detection is a **report**, in the spirit of the planned `dabi doctor`
  (`ROADMAP.md:18`, PLANNED — no such command exists yet): resolve
  Blender on PATH/config, run `blender --version`, and probe the
  operators (`export_scene.gltf`, `import_scene.fbx`, `wm.usd_import`,
  `wm.usd_export`) the way research §2 did. Report found/version/
  operators per format. Detection failure disables only the affected
  converter backend with a clear diagnostic.
- **Native paths never depend on it**: GLB/glTF, FBX (ufbx), OBJ/MTL
  import must work identically with Blender absent (spec §6.2
  line 235: "Do not distribute or require Blender for basic GLB/FBX
  workflows"). Studio/CLI surfaces show "converter unavailable:
  install Blender ≥ <probed version>" for `.blend`/USD, and still
  import everything else.
- Blender is **not distributed** with Dabi (GPL external tool,
  subprocess-only; no linking, no bundling). The worker script is
  ours (MIT OR Apache-2.0) and is the only python Blender runs.

## Alternatives considered

| Option | Evidence (2026-12-11) | Verdict |
|---|---|---|
| **Blender CLI worker → GLB (chosen, (a))** | Probed end-to-end: FBX×2, `.blend`, USD→GLB, all imported+rendered by `asset_gallery`; trust flags probed with positive controls; zero native build. Costs: heavyweight external dependency (~install size), fidelity losses (§7), version churn (`export_format` dynamic enum already bit the RNA dump) | **Adopt for Phase 2**, opt-in, with fidelity reporting + version-keyed cache |
| **Assimp CLI worker** | `which assimp` → absent on this host; conversion **NOT PROBED**. License fetched: BSD-3-clause-style (assimp team, 2006–2026) with an explicit exception for `./test/models-nonbsd` (research §5 fetch). Spec §6.2 line 234 already positions Assimp as "optional isolated broad-format fallback" | **Deferred alternative**, not Phase-2 primary: would be a second worker + format mapping to probe/package, and it does not replace the `.blend` path. Revisit if a format appears that neither ufbx nor Blender covers, starting with a binary-present probe |
| **OpenUSD native build / native USD reader** | Upstream v26.11.1 fetched; license is Tomorrow License 1.0 (Apache-derived, modified trademarks), GitHub `NOASSERTION`; Blender bundles pxr 26.8 but no `usdcat` binary; **build not attempted** (heavyweight) | **Deferred** per (b); revisit triggers listed there |
| **ufbx-only (no Blender funnel)** | FBX via ufbx is already the primary path (prior probe). But ufbx reads FBX only — it cannot open `.blend` or USD, which §6.2 explicitly scopes | **Rejected as sole strategy**; ufbx stays primary for FBX, Blender funnel covers blend/USD and FBX fallback |
| **UnrealInterchange / engine-specific importers** | Not evaluated; no Unreal assets or UE toolchain in scope/host evidence | **Not needed**; recorded so the omission is explicit, not accidental |

## Consequences

- New Tier-6 executable `dabi_import_worker` (planned in
  `ARCHITECTURE.md:28`) + a doctor-style detection report (future
  `dabi doctor`, `ROADMAP.md:18` PLANNED). No new Tier 0–5 dependency;
  `dabi_import` keeps only the native importers and gains a backend
  selector/diagnostic for "converter" results (GLB bytes → existing
  `import_glb`), per spec §6.2 line 238 contract direction
  (`probe/inspect/import`, diagnostics, provenance).
- Phase-2 gate impact: `.blend` and USD/USDZ become importable *where
  Blender is installed*, with the fidelity report attached. The §6.6
  baseline (spec line 260) native formats are unchanged. Claiming
  Alembic/CAD, animation-through-Blender, or USD layer/reference
  fidelity from this ADR alone would be false — each needs its own
  probe/fixture slice (research §8).
- Risks accepted explicitly: Blender version drift (pin/record
  version in cache key; probe operators at detection, fail closed on
  missing ops); worker resource-limit efficacy at scene scale is
  designed (§6.3) but NOT VERIFIED until the implementation slice
  measures it; driver-dependent `.blend` rigs lose evaluated values
  under `-Y` (reported, never executed).
- Security posture: untrusted documents never supply code, shell
  strings, or permissions (spec §6.6 line 258). The audited worker
  script is the only code; `-Y` + isolated env + offline + timeouts +
  temp staging + GLB validation are layered, with the GLB importer as
  the final trust boundary.

## Explicit non-goals

Distributing or vendoring Blender/OpenUSD; requiring Blender for
GLB/FBX/OBJ; executing `.blend` scripts/drivers (incl. "trusted"
per-file opt-in in the worker); round-trip USD authoring or graph
preservation; network fetching inside the worker; rendering/Freestyle
in the worker; a native USD reader in Phase 2.

## Revisit triggers

- Implementation slice probes animation-enabled Blender conversion
  (`export_animations=True`) on animated/skinned fixtures → then
  animation fidelity may be claimed, with settings-version bumped.
- Real `.blend`/USD fixtures with external textures, libraries, or
  USD references/layers → dependency-staging design + probes (NOT
  VERIFIED in research §8).
- Blender major-version bump on the host → re-run research §2/§3
  probes; operator/argv changes recorded here before re-claiming.
- OpenUSD license audit concludes (lead/legal) **and** a (b) trigger
  fires → native-reader ADR superseding the deferral.
- `dabi doctor` lands → detection moves there; this ADR's report
  fields become its converter section.
