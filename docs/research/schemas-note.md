# Schemas note — JSON Schema files for `.dabiproject` / `.dabiscene` / runtime saves

**Date:** 2026-12-12 · **Covers:** coverage-matrix row 92 (`schemas/` was MISSING; spec §4 layout expects the directory).

## Deliverables

| File | Format mirrored | Source structs / code |
|---|---|---|
| `schemas/project.schema.json` | `.dabiproject` | `dabi_scene_types::ProjectManifest` (`crates/dabi_scene_types/src/lib.rs:77-89`); identical duplicate in `dabi_editor` |
| `schemas/scene.schema.json` | `.dabiscene` | `dabi_scene_types::{SceneFile, TerrainSpec, ScriptRef}` + `dabi_asset_types::{CanonicalScene, NodeData, MeshData, MaterialData, TextureData, AudioData, AnimClip, SkinData, BodyDef, PrefabData, …}` (`crates/dabi_asset_types/src/lib.rs`) |
| `schemas/save.schema.json` | runtime save slot JSON | `dabi_runtime::RuntimeSaveData` + hand-written `write_save`/`read_save` (`crates/dabi_runtime/src/lib.rs:3890,4073,4198`) |
| `tools/validate_schemas.py` | validator (stdlib-only) | see “Validator subset” below |

## Derivation method

1. **Read the structs field-by-field**, including every `#[serde(...)]` attribute, rather than inferring shapes from example files.
2. **Generated real instances** in `/tmp`: `cargo run -p dabi_cli -- new` (plain and `--terrain`) produced the `.dabiproject` + `.dabiscene` instances used for the key diff below.
3. **Generated a fully-populated scene via real serde** (throwaway `/tmp` probe crate depending on `dabi_asset_types`/`dabi_scene_types` by path): this pinned the externally-tagged enum spellings (`{"Embedded":{bytes,mime}}`, `{"Ball":{radius}}`, `{"Translation":[…]}`, …) against actual serializer output instead of assumptions.
4. **Save instance is test-fixture-derived**: `save_slots.rs::sample_data()` values (`scenes/demo.glb`, yaw −2.75, pitch 1.25, clip 3, playhead 12.5, playing true), cross-checked against the `write_save` payload keys and the doc-example JSON on `RuntimeSaveData`. The legacy no-`playing` instance mirrors `legacy_v1_without_playing_key_loads_as_paused`.

## Required-vs-default rule (the schema contract)

Required mirrors **reader** reality, not writer output:

- A field with `#[serde(default)]` (scene: `SceneFile.terrain/scripts`, `CanonicalScene.textures/animations/skins/audios/bodies/prefabs`, `MeshData.uvs/material/joint_*`, `MaterialData.base_color_texture/metallic_factor/roughness_factor`, `NodeData.skin/prefab_*`) is **not required** — current readers load files omitting it (the legacy-JSON tests in both crates prove this).
- A field without `#[serde(default)]` **is required**, even when `Option<…>` (key present, value may be `null`).
- Top-level scene: required [`format_version`, `scene`] (both have no serde default); `terrain`/`scripts` carry `#[serde(default, skip_serializing_if)]`, hence optional, and explicit `terrain: null` is accepted.
- `TerrainSpec` has no serde defaults (its `impl Default` is not a serde default): the six heightfield fields are required and either `base_color` (written) or its read alias `base_color_factor` (`#[serde(alias)]`) must be present (`anyOf`).
- Save: required is the five **reader-required** keys [`format_version`, `scene_source`, `orbit`, `clip_index`, `playhead_secs`]. `playing` is deliberately **not required**: the writer always emits it, but the reader defaults a missing key to `false` (legacy v1). This is the same reader-default principle as the scene `#[serde(default)]` fields; flip one line if a future decision wants writer-shaped strictness. `orbit` requires numeric `yaw`+`pitch`; `playhead_secs` encodes the reader’s `>= 0` rule as `minimum: 0`.
- `additionalProperties: true` everywhere: no involved struct uses `deny_unknown_fields`, and readers ignore unknown keys (save test `read_ignores_unknown_extra_fields`).
- `format_version` is `const: 1` in all three schemas (`PROJECT_FORMAT_VERSION`, `SCENE_FORMAT_VERSION`, `RUNTIME_SAVE_FORMAT_VERSION`, each `= 1`).
- Semantic ranges the Rust docs mention but serde does not enforce (metallic/roughness `0..=1`, terrain `size > 0`, ball radius `> 0`) are **not encoded** — the schemas describe the serde format, not downstream generation-time validation. Unsigned-integer `minimum: 0` *is* encoded (serde rejects negatives), plus exact arity for fixed tuple arrays (`[f32; 3]`, …).

## Validator subset (`tools/validate_schemas.py`)

Probe (2026-12-12): `python3 -c "import jsonschema"` → importable, **4.26.0** (Python 3.14.10). The script nevertheless implements its own subset and imports only the stdlib, so it runs anywhere `python3` does; the schemas were additionally cross-checked with the real library (below).

Implemented: `$ref` (local pointers, incl. `#/$defs/…`, recursive prefab templates), `type` (incl. type lists and nullable ints), `const`, `enum`, `required`, `properties`, `additionalProperties` (bool or schema), `items`, `minItems`/`maxItems`, `minLength`/`maxLength`, `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`, `anyOf`, `oneOf`, `allOf`, `not`. Boolean schemas (`true`/`false`) are honoured. Non-finite floats (Python’s `json` accepts `Infinity`/`NaN`/`1e999`) are rejected for numeric types, matching the Rust readers’ finiteness checks.

Limitations: local `$ref`s only (no remote/file refs); annotation keywords ignored; no `format` assertions, no `pattern`/`propertyNames`/`dependencies`/`if-then-else`, no `prefixItems` tuple form (fixed arrays use `minItems`+`maxItems`+`items` instead); first-error reporting only. Finiteness and other non-JSON-Schema reader rules (e.g. save `finite` floats, project `start_scene` path containment) are documented in the schemas, not encoded.

## Verification run (2026-12-12)

`python3 tools/validate_schemas.py --self-test` → **29/29 cases passed** (accept/reject in-memory: wrong type, missing required, bad enum, bad const, negative playhead, terrain alias, legacy-without-`playing`, tuple arity). Real/generated instances (mini-validator; identical outcome with `jsonschema` 4.26 `Draft202012Validator`, whose metaschema check also passes for all three schemas):

| Instance | Schema | Expected | Actual |
|---|---|---|---|
| `dabi new` `.dabiproject` | project | PASS | PASS |
| `dabi new` `.dabiscene` | scene | PASS | PASS |
| `dabi new --terrain` `.dabiscene` | scene | PASS | PASS |
| serde-generated rich `.dabiscene` (textures/audios/anims/skins/bodies/prefab/terrain/scripts) | scene | PASS | PASS |
| save fixture (`sample_data` values, incl. `playing`) | save | PASS | PASS |
| legacy save (no `playing` key) | save | PASS | PASS |
| project minus `engine_version` | project | FAIL | FAIL (`$: missing required property 'engine_version'`) |
| project with `"format_version": "1"` | project | FAIL | FAIL (`$.format_version: must equal constant 1`) |
| scene minus `format_version` | scene | FAIL | FAIL (`$: missing required property 'format_version'`) |
| scene material with string `metallic_factor` | scene | FAIL | FAIL (`$.scene.materials[0].metallic_factor: expected type number`) |
| save minus `orbit` | save | FAIL | FAIL (`$: missing required property 'orbit'`) |
| save with `playhead_secs: -1.5` | save | FAIL | FAIL (`$.playhead_secs: must be >= 0`) |

Key diff vs generated instances: project required ≡ instance keys; scene top required ≡ terrain-less instance keys; `CanonicalScene` required `[name, nodes, meshes, materials]` ⊆ instance keys (writers emit the defaulted vecs too — by design they stay optional); save required (5) ⊆ writer instance keys (6, incl. `playing`).

Regenerate/check:

```sh
cargo run -q -p dabi_cli --locked -- new /tmp/demo
cargo run -q -p dabi_cli --locked -- new --terrain /tmp/demo_terrain
python3 tools/validate_schemas.py /tmp/demo/demo.dabiproject schemas/project.schema.json \
    /tmp/demo/scenes/main.dabiscene schemas/scene.schema.json
python3 tools/validate_schemas.py --self-test
```

## Drift warning / future codegen

These schemas are **hand-derived mirrors**; they drift silently when serde structs change. Any change to `ProjectManifest`, `SceneFile`, `TerrainSpec`, `ScriptRef`, `CanonicalScene` (or nested types), or the `RuntimeSaveData` hand-rolled JSON must update the matching schema in the same change and re-run the checks above. Recommended future step (deliberately **not** done here): generate schemas with `schemars` — rejected for now because the no-new-dependencies policy requires pinned, verified deps and this slice is docs/tools-only; revisit when a codegen slice justifies the dependency.

Status: VERIFIED for the three formats above against generated instances and the real `jsonschema` library. Not covered (no engine JSON format exists for them in-tree): `.dabiprefab` envelope (struct exists, out of this slice’s scope), editor settings/autosave JSON, export manifests. No BLOCKED items.
