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

#![forbid(unsafe_code)]

use dabi_asset_types::CanonicalScene;
use serde::{Deserialize, Serialize};

/// Current `.dabiscene` format version written by
/// [`SceneFile::new`] and required by [`SceneFile::validate`].
pub const SCENE_FORMAT_VERSION: u32 = 1;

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
    fn invalid_data_error_message_includes_detail() {
        let err = SceneFormatError::InvalidData("missing scene".to_string());
        assert!(err.to_string().contains("missing scene"));
    }
}
