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

/// A versioned scene file: the `.dabiscene` envelope (spec §5).
///
/// Serializes as JSON with `format_version` first, then `scene`. The field
/// order is fixed by the struct definition, which is one half of the
/// determinism argument (the other half is that the schema contains no
/// hash maps, so no iteration order can leak into the output).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneFile {
    /// Schema version of the envelope; see [`SCENE_FORMAT_VERSION`].
    pub format_version: u32,
    /// The persisted canonical scene.
    pub scene: CanonicalScene,
}

impl SceneFile {
    /// Wraps `scene` in an envelope stamped with
    /// [`SCENE_FORMAT_VERSION`].
    pub fn new(scene: CanonicalScene) -> Self {
        Self {
            format_version: SCENE_FORMAT_VERSION,
            scene,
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
        assert_eq!(file.validate(), Ok(()));
    }

    #[test]
    fn validate_rejects_other_versions_with_actual_in_error() {
        for actual in [0_u32, 2, 999, u32::MAX] {
            let file = SceneFile {
                format_version: actual,
                scene: CanonicalScene::default(),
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

    #[test]
    fn invalid_data_error_message_includes_detail() {
        let err = SceneFormatError::InvalidData("missing scene".to_string());
        assert!(err.to_string().contains("missing scene"));
    }
}
