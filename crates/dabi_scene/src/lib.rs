//! Dabi Engine scene persistence (Tier 4): deterministic, atomic
//! save/load of versioned `.dabiscene` files (Phase 1 slice).
//!
//! The on-disk form is pretty JSON of a
//! [`SceneFile`](dabi_scene_types::SceneFile) envelope
//! (`format_version` + canonical scene). Serialization is deterministic:
//! the schema (see `dabi_scene_types`) contains no hash maps and every
//! struct field / vector order is fixed by construction, so saving the
//! same scene always yields byte-identical bytes (diff-friendly, spec §5).
//!
//! Saving is atomic at the file level: the scene is fully serialized in
//! memory first (a serialization failure writes nothing), the bytes go to
//! a sibling temporary file (`<path>.tmp`, same directory), the temp file
//! is `sync_all`ed, and it is then renamed over the destination. On any
//! error the temp file is removed best-effort and an existing destination
//! is left untouched. `std::fs::rename` is atomic over the destination on
//! POSIX when source and destination are on the same filesystem — which
//! the sibling-temp placement guarantees. Caveat (honest): on Windows,
//! `rename` onto an existing destination fails rather than replacing it
//! (Rust std does not paper over this), so the final replace step is
//! POSIX-atomic and Windows-best-effort until a later slice adds a
//! platform-specific replace. Durability caveat: the file contents are
//! synced before rename, but the containing directory entry is not
//! synced, so a power loss could still lose the rename itself on some
//! filesystems.
//!
//! Phase 1 limitations (documented, later phases per spec §5): JSON pretty
//! text is the only authoring form (no cooked `.dabiscene.bin`), there are
//! no backups/`.bak` files and no format migrations — a version mismatch
//! is a hard [`SceneFormatError`](dabi_scene_types::SceneFormatError).

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use dabi_asset_types::CanonicalScene;
use dabi_scene_types::{SceneFile, SceneFormatError};

/// Errors from scene save/load.
#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    /// Filesystem I/O failed (read, temp write, sync, or rename).
    #[error("scene I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The scene envelope failed format validation (e.g. an unsupported
    /// `format_version`).
    #[error("scene format error: {0}")]
    Format(#[from] SceneFormatError),
    /// The text is not valid JSON for a [`SceneFile`] (parse error), or —
    /// for [`scene_to_json`] — serialization failed. The payload is the
    /// underlying `serde_json` message.
    #[error("invalid scene JSON: {0}")]
    InvalidJson(String),
}

/// Serializes `scene` to deterministic pretty JSON.
///
/// Determinism argument: the [`SceneFile`] schema has no hash maps and
/// all field/vector orders are fixed, and `serde_json::to_string_pretty`
/// emits struct fields in declaration order with fixed indentation, so
/// equal scenes serialize to identical bytes.
///
/// # Errors
///
/// Returns [`SceneError::InvalidJson`] if serialization fails (not
/// expected for this schema, which contains only plain data).
pub fn scene_to_json(scene: &CanonicalScene) -> Result<String, SceneError> {
    let file = SceneFile::new(scene.clone());
    serde_json::to_string_pretty(&file).map_err(|err| SceneError::InvalidJson(err.to_string()))
}

/// Parses a [`SceneFile`] envelope from `text` and returns its scene.
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if `text` is not JSON for a `SceneFile`.
/// - [`SceneError::Format`] with
///   [`SceneFormatError::UnsupportedVersion`] if the envelope's
///   `format_version` is not the current version.
pub fn scene_from_json(text: &str) -> Result<CanonicalScene, SceneError> {
    let file: SceneFile =
        serde_json::from_str(text).map_err(|err| SceneError::InvalidJson(err.to_string()))?;
    file.validate()?;
    Ok(file.scene)
}

/// Atomically saves `scene` to `path` as a `.dabiscene` JSON file.
///
/// Steps (see crate docs for the full argument and platform caveat):
/// fully serialize in memory first, write to the sibling temp file
/// `<path>.tmp`, `sync_all` it, then rename it over `path`. On any error
/// the temp file is cleaned up best-effort and an existing destination
/// is left untouched.
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if serialization fails (nothing is
///   written in that case).
/// - [`SceneError::Io`] if creating/writing/syncing the temp file or the
///   rename fails (e.g. the parent directory does not exist).
pub fn save_scene(path: &Path, scene: &CanonicalScene) -> Result<(), SceneError> {
    // Serialize fully first: a serialization error writes nothing.
    let bytes = scene_to_json(scene)?.into_bytes();

    // Sibling temp file: same directory (hence same filesystem) as the
    // destination, which is what makes the final rename atomic on POSIX.
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp_path = PathBuf::from(tmp_name);

    // Write + sync the temp file. Any failure: clean up, destination
    // untouched.
    let write_result = (|| -> Result<(), SceneError> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    // Replace the destination. On failure the destination is unchanged
    // (rename either happens or it doesn't) and the temp file is removed.
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SceneError::Io(err));
    }
    Ok(())
}

/// Loads a scene previously written by [`save_scene`].
///
/// # Errors
///
/// - [`SceneError::Io`] if the file cannot be read (missing file,
///   permission, invalid UTF-8 — `read_to_string` reports the latter as
///   an I/O error).
/// - [`SceneError::InvalidJson`] if the contents are not valid JSON for
///   a scene envelope.
/// - [`SceneError::Format`] if the `format_version` is unsupported.
pub fn load_scene(path: &Path) -> Result<CanonicalScene, SceneError> {
    let text = std::fs::read_to_string(path)?;
    scene_from_json(&text)
}
