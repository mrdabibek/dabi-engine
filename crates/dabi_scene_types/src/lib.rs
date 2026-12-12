//! Dabi Engine scene file contracts (Tier 2): the versioned `.dabiscene`
//! envelope.
//!
//! The on-disk scene format is a deterministically serialized
//! [`SceneFile`](struct@SceneFile): a `format_version` header plus a
//! [`CanonicalScene`]. There are no hash maps anywhere in the schema
//! (`CanonicalScene` is name/nodes/meshes/materials vectors, and every
//! nested type is a struct with fixed field order), and the persistence
//! tier serializes with field/vec order fixed, so the same scene always
//! produces byte-identical output (diff-friendly; spec §5).
//!
//! Phase 1 scope: only format version 1 exists. A version mismatch is a
//! hard error ([`SceneFormatError::UnsupportedVersion`]) by design this
//! slice — there are no migrations and no unknown-field preservation yet.
//! Both are later-phase work per spec §5.
//!
//! Additive fields within v1 follow the established `CanonicalScene`
//! pattern (ADR-0005 and later slices: `#[serde(default)]`, no version
//! bump): the envelope's optional [`TerrainSpec`] and its
//! [`ScriptRef`] list live on [`SceneFile`] (not on `CanonicalScene`)
//! and are absent in files written before those persistence slices
//! existed.
//!
//! This crate is also the canonical home of the `.dabiproject`
//! project-manifest contract ([`ProjectManifest`]): the manifest
//! `dabi new` writes and the editor / export tooling read. The
//! editor still carries its own duplicate v1 parser (tech debt,
//! documented in `dabi_scene`); new manifest consumers should use
//! the types here plus `dabi_scene::load_project_manifest`.

#![forbid(unsafe_code)]

use dabi_asset_types::{CanonicalScene, PrefabData};
use serde::{Deserialize, Serialize};

/// Current `.dabiscene` format version written by
/// [`SceneFile::new`] and required by [`SceneFile::validate`].
pub const SCENE_FORMAT_VERSION: u32 = 1;

/// Current `.dabiprefab` format version written by
/// [`PrefabFile::new`] and required by the prefab loader in
/// `dabi_scene` (whose error is its own
/// `UnsupportedPrefabVersion` variant).
pub const PREFAB_FORMAT_VERSION: u32 = 1;

/// The only supported `.dabiproject` manifest `format_version`
/// (v1, as written by `dabi new`).
pub const PROJECT_FORMAT_VERSION: u32 = 1;

/// Maximum accepted size of a `.dabiproject` manifest file in
/// bytes (16 MiB, the same cap style as the external glTF JSON cap
/// in `dabi_import` in the editor slice). Manifest readers reject
/// larger files before parsing them.
pub const MAX_PROJECT_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

/// A `.dabiproject` project manifest: the JSON document `dabi new`
/// writes into a project directory (pretty JSON, exactly these
/// four fields at v1).
///
/// - `name`: project name (`dabi new` derives it from the project
///   directory's file name).
/// - `format_version`: manifest format version; only
///   [`PROJECT_FORMAT_VERSION`] (= 1) is accepted by manifest
///   readers such as `dabi_scene::load_project_manifest`.
/// - `engine_version`: engine version stamp (`"0.1.0"` at v1).
///   Recorded for information only — it is not compared against
///   the running engine version in this slice.
/// - `start_scene`: path of the scene to open at startup, relative
///   to the project directory (e.g. `"scenes/main.dabiscene"`);
///   validated by manifest readers so it cannot escape the
///   project directory.
///
/// Unknown JSON fields are ignored by `serde`'s default struct
/// behaviour (forward-compatible reading of additive fields); a
/// missing or mistyped required field is a parse error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectManifest {
    /// Project name from the manifest (`name` field).
    pub name: String,
    /// Manifest format version (`format_version` field; only
    /// [`PROJECT_FORMAT_VERSION`] is accepted).
    pub format_version: u32,
    /// Engine version stamp recorded in the manifest
    /// (`engine_version` field; informational in v1).
    pub engine_version: String,
    /// Start-scene path relative to the project directory
    /// (`start_scene` field).
    pub start_scene: String,
}

/// Persisted procedural-terrain specification: the plain-data mirror of
/// the render crate's terrain configuration needed to regenerate an
/// identical terrain mesh, plus the base color of the material bound to
/// the generated mesh.
///
/// The heightfield fields (`size`, `resolution`, `seed`, `octaves`,
/// `base_height`, `amplitude`) mirror `dabi_render::TerrainConfig`
/// field-for-field. This crate stays dependency-free of the render
/// crate (Tier 2), so the spec is plain serde data with no conversion
/// here: consumers map it onto their terrain mesh builder. No values
/// are validated at this layer (like `TerrainConfig` itself, which is
/// a data bag) — generation validates them (finite/`> 0` size,
/// `resolution`/`octaves` ranges, finite non-negative `amplitude`,
/// finite `base_height ± amplitude`) and errors on invalid specs.
///
/// `base_color` is the linear RGBA base-color factor of the material
/// created for the generated terrain mesh (the material's
/// `base_color_factor` once bound; the JSON alias `base_color_factor`
/// is accepted on read for symmetry with `MaterialData`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TerrainSpec {
    /// World width/depth of the square terrain in meters.
    pub size: f32,
    /// Segments per side (`resolution + 1` vertices per side).
    pub resolution: u32,
    /// Noise seed salt (any `u32`; `0` is a valid, distinct seed).
    pub seed: u32,
    /// Value-noise octaves.
    pub octaves: u32,
    /// Center height in meters.
    pub base_height: f32,
    /// Half-range of heights around `base_height` (`0.0` = flat).
    pub amplitude: f32,
    /// Linear RGBA base-color factor for the generated terrain mesh's
    /// material.
    #[serde(alias = "base_color_factor")]
    pub base_color: [f32; 4],
}

impl Default for TerrainSpec {
    /// Mirrors the render terrain defaults (`size = 32`,
    /// `resolution = 32`, `seed = 1`, `octaves = 4`, `base_height = 0`,
    /// `amplitude = 4`) with the terrain-demo material color
    /// `[0.4, 0.8, 0.3, 1.0]`.
    fn default() -> Self {
        Self {
            size: 32.0,
            resolution: 32,
            seed: 1,
            octaves: 4,
            base_height: 0.0,
            amplitude: 4.0,
            base_color: [0.4, 0.8, 0.3, 1.0],
        }
    }
}

/// One persisted per-node Luau script attachment: the script that
/// drives the scene node named `node_name` at runtime/PIE start.
///
/// Attachments are keyed by node **name**, not by node index: indices
/// are unstable across scene edits (nodes are inserted, removed, and
/// reordered), while names usually survive them. `CanonicalScene`
/// does **not** guarantee unique node names (`NodeData::name` may be
/// empty or duplicated), so consumers resolving a `ScriptRef` back to
/// a node must pick a deterministic rule — the editor resolves to the
/// **first** node with a matching name and documents that limit.
///
/// `script_path` is stored as the path string exactly as attached,
/// verbatim: a relative path stays relative (and resolves against the
/// consumer's working directory at restore time), and an absolute
/// path stays absolute. Absolute paths are preserved faithfully but
/// are not portable — they break when the project/scene moves to
/// another machine or directory; relative paths are the portable
/// form. No existence or extension validation happens at this layer
/// (mirroring [`TerrainSpec`], which also validates nothing here):
/// consumers validate when they restore attachments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptRef {
    /// Name of the scene node the script attaches to (see the type
    /// docs for the duplicate/empty-name resolution rule).
    pub node_name: String,
    /// Script file path as attached, stored verbatim (relative
    /// preserved, absolute preserved with the portability caveat in
    /// the type docs).
    pub script_path: String,
}

/// A versioned scene file: the `.dabiscene` envelope (spec §5).
///
/// Serializes as JSON with `format_version` first, then `scene`, then
/// `terrain` (only when present), then `scripts` (only when
/// non-empty; see the field docs). The field order is fixed by the
/// struct definition, which is one half of the determinism argument
/// (the other half is that the schema contains no hash maps, so no
/// iteration order can leak into the output).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneFile {
    /// Schema version of the envelope; see [`SCENE_FORMAT_VERSION`].
    pub format_version: u32,
    /// The persisted canonical scene.
    pub scene: CanonicalScene,
    /// Persisted procedural-terrain specification, if the scene carries
    /// generated terrain (`None` in every file written before terrain
    /// persistence existed).
    ///
    /// Additive within format v1, following the established
    /// `CanonicalScene` pattern (ADR-0005: additive `#[serde(default)]`
    /// fields, old binaries silently drop the field): legacy files
    /// without the key load as `None`, and `None` is skipped on write
    /// so terrain-less scenes serialize byte-identically to before.
    /// No format-version bump accompanies this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<TerrainSpec>,
    /// Persisted per-node Luau script attachments (empty in every
    /// file written before script persistence existed).
    ///
    /// Additive within format v1, following the established
    /// `CanonicalScene` pattern (ADR-0005: additive `#[serde(default)]`
    /// fields, old binaries silently drop the field): legacy files
    /// without the key load as an empty vec, and an empty vec is
    /// skipped on write so script-less scenes serialize
    /// byte-identically to before. No format-version bump accompanies
    /// this field. Order is attach order, as recorded by the writer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scripts: Vec<ScriptRef>,
}

impl SceneFile {
    /// Wraps `scene` in an envelope stamped with
    /// [`SCENE_FORMAT_VERSION`], no terrain specification, and no
    /// script attachments.
    pub fn new(scene: CanonicalScene) -> Self {
        Self {
            format_version: SCENE_FORMAT_VERSION,
            scene,
            terrain: None,
            scripts: Vec::new(),
        }
    }

    /// Checks that the envelope uses the current format version.
    ///
    /// # Errors
    ///
    /// Returns [`SceneFormatError::UnsupportedVersion`] carrying the
    /// actual version found when it differs from
    /// [`SCENE_FORMAT_VERSION`]. There are no migrations in this slice:
    /// any mismatch is an error.
    pub fn validate(&self) -> Result<(), SceneFormatError> {
        if self.format_version == SCENE_FORMAT_VERSION {
            Ok(())
        } else {
            Err(SceneFormatError::UnsupportedVersion(self.format_version))
        }
    }
}

/// A versioned prefab file: the `.dabiprefab` envelope (prefab slice).
/// Serializes as JSON with `format_version` first, then `prefab`
/// (mirrors [`SceneFile`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabFile {
    /// Schema version of the envelope; see [`PREFAB_FORMAT_VERSION`].
    pub format_version: u32,
    /// The persisted prefab (name + template scene).
    pub prefab: PrefabData,
}

impl PrefabFile {
    /// Wraps `prefab` in an envelope stamped with
    /// [`PREFAB_FORMAT_VERSION`].
    #[must_use]
    pub fn new(prefab: PrefabData) -> Self {
        Self {
            format_version: PREFAB_FORMAT_VERSION,
            prefab,
        }
    }
}

/// Errors arising from the scene-file envelope (Tier 2 contract).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SceneFormatError {
    /// The file's `format_version` is not [`SCENE_FORMAT_VERSION`].
    /// The payload is the actual version found in the file; the expected
    /// (current) version is named in the message.
    #[error(
        "unsupported scene format version {0} (expected {expected})",
        expected = SCENE_FORMAT_VERSION
    )]
    UnsupportedVersion(u32),
    /// The envelope data is structurally invalid for a reason other than
    /// its version (reserved for later slices; version is currently the
    /// only envelope-level invariant).
    #[error("invalid scene data: {0}")]
    InvalidData(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_stamps_current_version_and_validates() {
        let file = SceneFile::new(CanonicalScene::default());
        assert_eq!(file.format_version, SCENE_FORMAT_VERSION);
        assert_eq!(file.format_version, 1);
        assert_eq!(file.scene, CanonicalScene::default());
        assert_eq!(file.terrain, None);
        assert_eq!(file.scripts, Vec::<ScriptRef>::new());
        assert_eq!(file.validate(), Ok(()));
    }

    #[test]
    fn validate_rejects_other_versions_with_actual_in_error() {
        for actual in [0_u32, 2, 999, u32::MAX] {
            let file = SceneFile {
                format_version: actual,
                scene: CanonicalScene::default(),
                terrain: None,
                scripts: Vec::new(),
            };
            let err = file
                .validate()
                .expect_err("non-current version must be rejected");
            assert_eq!(err, SceneFormatError::UnsupportedVersion(actual));
            // The message names both the actual and the expected version.
            let message = err.to_string();
            assert!(
                message.contains(&actual.to_string()),
                "message must name actual version {actual}: {message}"
            );
            assert!(
                message.contains(&SCENE_FORMAT_VERSION.to_string()),
                "message must name expected version: {message}"
            );
        }
    }

    #[test]
    fn validate_accepts_current_version_after_manual_construction() {
        let file = SceneFile {
            format_version: SCENE_FORMAT_VERSION,
            scene: CanonicalScene {
                name: "manual".to_string(),
                ..CanonicalScene::default()
            },
            terrain: None,
            scripts: Vec::new(),
        };
        assert_eq!(file.validate(), Ok(()));
    }

    #[test]
    fn project_manifest_constants_are_v1_and_16mib() {
        assert_eq!(PROJECT_FORMAT_VERSION, 1);
        assert_eq!(MAX_PROJECT_MANIFEST_BYTES, 16 * 1024 * 1024);
    }

    #[test]
    fn project_manifest_roundtrips_json() {
        let manifest = ProjectManifest {
            name: "game1".to_owned(),
            format_version: PROJECT_FORMAT_VERSION,
            engine_version: "0.1.0".to_owned(),
            start_scene: "scenes/main.dabiscene".to_owned(),
        };
        let json = serde_json::to_string_pretty(&manifest).expect("manifest serializes");
        // Field order is declaration order (name, format_version,
        // engine_version, start_scene), matching `dabi new` output.
        assert!(
            json.find("\"name\"").expect("name field")
                < json.find("\"format_version\"").expect("fv field"),
            "name must precede format_version: {json}"
        );
        let back: ProjectManifest = serde_json::from_str(&json).expect("manifest parses back");
        assert_eq!(back, manifest);
    }

    #[test]
    fn prefab_file_stamps_version_and_roundtrips() {
        let prefab = PrefabData {
            name: "crate".to_owned(),
            template: CanonicalScene {
                name: "crate_template".to_owned(),
                ..CanonicalScene::default()
            },
        };
        let file = PrefabFile::new(prefab.clone());
        assert_eq!(file.format_version, PREFAB_FORMAT_VERSION);
        assert_eq!(file.format_version, 1);
        let text = serde_json::to_string_pretty(&file).expect("prefab serializes");
        assert!(
            text.find("\"format_version\"").expect("fv field")
                < text.find("\"prefab\"").expect("prefab field"),
            "format_version must precede prefab: {text}"
        );
        let back: PrefabFile = serde_json::from_str(&text).expect("prefab parses back");
        assert_eq!(back, file);
    }

    fn sample_terrain_spec() -> TerrainSpec {
        TerrainSpec {
            size: 14.0,
            resolution: 32,
            seed: 4,
            octaves: 4,
            base_height: 0.5,
            amplitude: 1.5,
            base_color: [0.2, 0.6, 0.9, 1.0],
        }
    }

    #[test]
    fn terrain_spec_default_matches_terrain_and_demo_defaults() {
        let spec = TerrainSpec::default();
        assert_eq!(spec.size.to_bits(), 32.0_f32.to_bits());
        assert_eq!(spec.resolution, 32);
        assert_eq!(spec.seed, 1);
        assert_eq!(spec.octaves, 4);
        assert_eq!(spec.base_height.to_bits(), 0.0_f32.to_bits());
        assert_eq!(spec.amplitude.to_bits(), 4.0_f32.to_bits());
        assert_eq!(spec.base_color, [0.4, 0.8, 0.3, 1.0]);
    }

    #[test]
    fn scene_file_without_terrain_omits_key_and_roundtrips() {
        let file = SceneFile::new(CanonicalScene {
            name: "plain".to_string(),
            ..CanonicalScene::default()
        });
        assert_eq!(file.terrain, None);
        let text = serde_json::to_string_pretty(&file).expect("scene file serializes");
        assert!(
            !text.contains("\"terrain\""),
            "terrain-less files must not serialize the key: {text}"
        );
        let back: SceneFile = serde_json::from_str(&text).expect("scene file parses back");
        assert_eq!(back, file);
        assert_eq!(back.terrain, None);
    }

    #[test]
    fn scene_file_with_terrain_roundtrips_through_json() {
        let spec = sample_terrain_spec();
        let mut file = SceneFile::new(CanonicalScene {
            name: "with_terrain".to_string(),
            ..CanonicalScene::default()
        });
        file.terrain = Some(spec);
        assert_eq!(file.validate(), Ok(()));
        let text = serde_json::to_string_pretty(&file).expect("scene file serializes");
        assert!(text.contains("\"terrain\""), "terrain key present: {text}");
        // Field order: format_version, scene, terrain (declaration order).
        assert!(
            text.find("\"scene\"").expect("scene field")
                < text.find("\"terrain\"").expect("terrain field"),
            "scene must precede terrain: {text}"
        );
        let back: SceneFile = serde_json::from_str(&text).expect("scene file parses back");
        assert_eq!(back, file);
        assert_eq!(back.terrain, Some(spec));
    }

    fn sample_script_refs() -> Vec<ScriptRef> {
        vec![
            ScriptRef {
                node_name: "mover".to_owned(),
                script_path: "scripts/mover.luau".to_owned(),
            },
            ScriptRef {
                node_name: "enemy".to_owned(),
                script_path: "/absolute/path/enemy.luau".to_owned(),
            },
        ]
    }

    #[test]
    fn scene_file_without_scripts_omits_key_and_roundtrips() {
        let file = SceneFile::new(CanonicalScene {
            name: "scriptless".to_string(),
            ..CanonicalScene::default()
        });
        assert_eq!(file.scripts, Vec::<ScriptRef>::new());
        let text = serde_json::to_string_pretty(&file).expect("scene file serializes");
        assert!(
            !text.contains("\"scripts\""),
            "script-less files must not serialize the key: {text}"
        );
        let back: SceneFile = serde_json::from_str(&text).expect("scene file parses back");
        assert_eq!(back, file);
        assert_eq!(back.scripts, Vec::<ScriptRef>::new());
    }

    #[test]
    fn scene_file_with_scripts_roundtrips_through_json() {
        let scripts = sample_script_refs();
        let mut file = SceneFile::new(CanonicalScene {
            name: "with_scripts".to_string(),
            ..CanonicalScene::default()
        });
        file.terrain = Some(sample_terrain_spec());
        file.scripts = scripts.clone();
        assert_eq!(file.validate(), Ok(()));
        let text = serde_json::to_string_pretty(&file).expect("scene file serializes");
        assert!(text.contains("\"scripts\""), "scripts key present: {text}");
        // Field order: format_version, scene, terrain, scripts
        // (declaration order); relative and absolute paths are both
        // stored verbatim.
        assert!(
            text.find("\"terrain\"").expect("terrain field")
                < text.find("\"scripts\"").expect("scripts field"),
            "terrain must precede scripts: {text}"
        );
        assert!(
            text.contains("\"scripts/mover.luau\""),
            "relative path stored verbatim: {text}"
        );
        assert!(
            text.contains("\"/absolute/path/enemy.luau\""),
            "absolute path stored verbatim: {text}"
        );
        let back: SceneFile = serde_json::from_str(&text).expect("scene file parses back");
        assert_eq!(back, file);
        assert_eq!(back.scripts, scripts);
    }

    #[test]
    fn legacy_scene_file_json_without_scripts_loads_empty() {
        // Hand-written pre-scripts v1 envelope (also pre-terrain):
        // must load within the same format version with an empty
        // scripts vec, and re-serialize without either additive key.
        let legacy = r#"{"format_version":1,"scene":{"name":"legacy","nodes":[],"meshes":[],"materials":[]}}"#;
        let file: SceneFile = serde_json::from_str(legacy).expect("legacy scene file must load");
        assert_eq!(file.format_version, SCENE_FORMAT_VERSION);
        assert_eq!(file.validate(), Ok(()));
        assert_eq!(file.terrain, None);
        assert_eq!(file.scripts, Vec::<ScriptRef>::new());
        let text = serde_json::to_string(&file).expect("legacy scene re-serializes");
        assert!(
            !text.contains("\"scripts\"") && !text.contains("\"terrain\""),
            "re-serialized legacy file must omit both additive keys: {text}"
        );
    }

    #[test]
    fn legacy_scene_file_json_without_terrain_loads_none() {
        // Hand-written pre-terrain v1 envelope: the exact current
        // SceneFile/CanonicalScene/MeshData shape minus the `terrain`
        // key (every other additive field already defaults). Must load
        // within the same format version (no bump) with terrain None.
        let legacy = r#"{"format_version":1,"scene":{"name":"legacy","nodes":[],"meshes":[{"name":"m","positions":[[0.0,0.0,0.0]],"normals":[[0.0,0.0,1.0]],"indices":[0],"bounds_min":[0.0,0.0,0.0],"bounds_max":[0.0,0.0,0.0]}],"materials":[]}}"#;
        let file: SceneFile = serde_json::from_str(legacy).expect("legacy scene file must load");
        assert_eq!(file.format_version, SCENE_FORMAT_VERSION);
        assert_eq!(file.validate(), Ok(()));
        assert_eq!(file.terrain, None);
        assert_eq!(file.scene.name, "legacy");
        assert_eq!(file.scene.meshes.len(), 1);
        assert_eq!(file.scene.meshes[0].name, "m");
        // Re-serializing the legacy load omits the key again (the
        // pre-terrain byte shape is preserved).
        let text = serde_json::to_string(&file).expect("legacy scene re-serializes");
        assert!(
            !text.contains("\"terrain\""),
            "re-serialized legacy file must omit terrain: {text}"
        );
    }

    #[test]
    fn scene_file_with_explicit_null_terrain_loads_none() {
        let text = r#"{"format_version":1,"scene":{"name":"legacy","nodes":[],"meshes":[],"materials":[]},"terrain":null}"#;
        let file: SceneFile = serde_json::from_str(text).expect("null terrain must load");
        assert_eq!(file.terrain, None);
    }

    #[test]
    fn terrain_spec_accepts_base_color_factor_alias() {
        let spec: TerrainSpec = serde_json::from_str(
            r#"{"size":8.0,"resolution":4,"seed":7,"octaves":2,"base_height":0.0,"amplitude":1.0,"base_color_factor":[0.1,0.2,0.3,1.0]}"#,
        )
        .expect("alias key must parse");
        assert_eq!(spec.base_color, [0.1, 0.2, 0.3, 1.0]);
        let text = serde_json::to_string(&spec).expect("spec serializes");
        assert!(
            text.contains("\"base_color\":"),
            "canonical key is base_color: {text}"
        );
    }

    #[test]
    fn invalid_data_error_message_includes_detail() {
        let err = SceneFormatError::InvalidData("missing scene".to_string());
        assert!(err.to_string().contains("missing scene"));
    }
}
