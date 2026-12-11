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
//!
//! Project manifests: [`load_project_manifest`] is the canonical
//! `.dabiproject` reader (the [`ProjectManifest`](dabi_scene_types::ProjectManifest)
//! type lives in `dabi_scene_types`). Its discovery/validation
//! semantics deliberately mirror the editor's E11
//! `dabi_editor::load_project_manifest` exactly (single
//! `*.dabiproject` case-insensitive, 16 MiB cap, `format_version`
//! checked, `start_scene` traversal guard).
//!
//! Tech debt (documented, not hidden): `dabi_editor` still carries
//! its own duplicate manifest parser/struct from E11, which stays
//! at v1 semantics until the editor migrates to this canonical
//! home. The two implementations must stay behaviourally in sync
//! until that migration lands; the scene-crate unit tests mirror
//! the editor's E11 cases (traversal, multiple, version, uppercase
//! extension) to pin the shared contract.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read as _, Write};
use std::path::{Component, Path, PathBuf};

use dabi_asset_types::CanonicalScene;
use dabi_scene_types::{
    MAX_PROJECT_MANIFEST_BYTES, PROJECT_FORMAT_VERSION, ProjectManifest, SceneFile,
    SceneFormatError,
};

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
    /// Project-manifest discovery/validation failed (see
    /// [`load_project_manifest`]). This single variant carries the
    /// whole human-readable message (the editor E11 strings,
    /// verbatim: `no .dabiproject manifest in …`, `multiple …`,
    /// `unsupported project format_version …`, `invalid
    /// start_scene …`, `parse …`, `read …`, the size-cap text) so
    /// callers get one stable error class for every manifest
    /// failure mode instead of a variant per case. I/O and parse
    /// details stay inside the message rather than reusing
    /// [`Self::Io`] / [`Self::InvalidJson`], because they are
    /// manifest-scoped, not scene-scoped.
    #[error("project manifest error: {0}")]
    Manifest(String),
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

/// Validate a manifest `start_scene` against `project_dir` and
/// return `project_dir.join(start_scene)`.
///
/// Guard (documented, strict; mirrors the editor E11 guard
/// exactly): the path must be non-empty and relative, and it must
/// contain no `..` component at all — even one that would stay
/// inside the project directory (`scenes/../scenes/main.dabiscene`
/// is rejected). `.` components are allowed. Absolute paths, an
/// empty path, and any `..` component are rejected, so the
/// returned path cannot escape `project_dir` through the manifest
/// text (symlinks inside the project are a filesystem-level
/// concern outside this guard).
fn project_start_scene_path(project_dir: &Path, start_scene: &str) -> Result<PathBuf, SceneError> {
    let manifest_err = |message: String| SceneError::Manifest(message);
    if start_scene.is_empty() {
        return Err(manifest_err(format!(
            "invalid start_scene \"\": empty path (project directory {})",
            project_dir.display()
        )));
    }
    let relative = Path::new(start_scene);
    if relative.is_absolute() {
        return Err(manifest_err(format!(
            "invalid start_scene {start_scene:?}: absolute paths are not allowed (project directory {})",
            project_dir.display()
        )));
    }
    for component in relative.components() {
        match component {
            Component::ParentDir => {
                return Err(manifest_err(format!(
                    "invalid start_scene {start_scene:?}: escapes project directory {}",
                    project_dir.display()
                )));
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err(manifest_err(format!(
                    "invalid start_scene {start_scene:?}: absolute paths are not allowed (project directory {})",
                    project_dir.display()
                )));
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    Ok(project_dir.join(relative))
}

/// Find and parse the single `.dabiproject` manifest in
/// `project_dir` and return it together with the resolved
/// start-scene path (`project_dir.join(manifest.start_scene)`).
///
/// This is the canonical manifest reader: the
/// [`ProjectManifest`] type lives in `dabi_scene_types`, and this
/// function mirrors the editor's E11 `load_project_manifest`
/// semantics exactly (see the crate-level tech-debt note about
/// the editor's still-duplicated v1 parser).
///
/// Discovery and error rules (all failures are the single
/// [`SceneError::Manifest`] variant carrying these messages):
/// - Exactly one file directly inside `project_dir` whose
///   extension is `dabiproject` (case-insensitive, so
///   `proj.DABIPROJECT` counts; directories with that extension
///   are ignored) is expected:
///   - zero → exactly `"no .dabiproject manifest in <dir>"`;
///   - more than one → `multiple .dabiproject manifests in <dir>: a, b`
///     with the bare file names sorted ascending, joined by `", "`.
/// - The manifest is read bounded by
///   [`MAX_PROJECT_MANIFEST_BYTES`](dabi_scene_types::MAX_PROJECT_MANIFEST_BYTES)
///   (16 MiB): a file larger than the cap is rejected before
///   parsing with `"project manifest <path> exceeds <cap>-byte
///   limit …"`. I/O failures reading the directory or the file
///   are reported as `"read project directory <dir>: …"` /
///   `"read <path>: …"`.
/// - JSON that does not parse as a [`ProjectManifest`] fails as
///   `"parse <path>: …"`.
/// - `format_version` other than
///   [`PROJECT_FORMAT_VERSION`](dabi_scene_types::PROJECT_FORMAT_VERSION)
///   fails as exactly
///   `"unsupported project format_version N (expected 1)"`.
/// - `start_scene` is validated by the documented strict guard
///   in [`project_start_scene_path`] (non-empty, relative, no
///   `..` component), failing as `"invalid start_scene …"`; the
///   version check runs before the guard.
///
/// The returned start-scene path is **not** checked for existence
/// here: the pair this returns is exactly
/// `(manifest, project_dir.join(manifest.start_scene))`, so a
/// missing start-scene file surfaces at the caller's scene load.
///
/// # Errors
///
/// [`SceneError::Manifest`] for every failure mode above.
pub fn load_project_manifest(project_dir: &Path) -> Result<(ProjectManifest, PathBuf), SceneError> {
    let manifest_err = |message: String| SceneError::Manifest(message);
    let read_dir = std::fs::read_dir(project_dir).map_err(|error| {
        manifest_err(format!(
            "read project directory {}: {error}",
            project_dir.display()
        ))
    })?;
    let mut manifests: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|error| {
            manifest_err(format!(
                "read project directory {}: {error}",
                project_dir.display()
            ))
        })?;
        let path = entry.path();
        let is_manifest = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("dabiproject"));
        if is_manifest && path.is_file() {
            manifests.push(path);
        }
    }
    manifests.sort();
    if manifests.is_empty() {
        return Err(manifest_err(format!(
            "no .dabiproject manifest in {}",
            project_dir.display()
        )));
    }
    if manifests.len() > 1 {
        let names: Vec<String> = manifests
            .iter()
            .map(|path| {
                path.file_name().map_or_else(
                    || path.display().to_string(),
                    |name| name.to_string_lossy().into_owned(),
                )
            })
            .collect();
        return Err(manifest_err(format!(
            "multiple .dabiproject manifests in {}: {}",
            project_dir.display(),
            names.join(", ")
        )));
    }
    let Some(manifest_path) = manifests.first() else {
        // Unreachable after the emptiness check above; reported
        // with the same text rather than panicking.
        return Err(manifest_err(format!(
            "no .dabiproject manifest in {}",
            project_dir.display()
        )));
    };

    let file = std::fs::File::open(manifest_path)
        .map_err(|error| manifest_err(format!("read {}: {error}", manifest_path.display())))?;
    if let Ok(metadata) = file.metadata()
        && metadata.len() > MAX_PROJECT_MANIFEST_BYTES
    {
        return Err(manifest_err(format!(
            "project manifest {} exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit ({} bytes)",
            manifest_path.display(),
            metadata.len()
        )));
    }
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| manifest_err(format!("read {}: {error}", manifest_path.display())))?;
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if byte_len > MAX_PROJECT_MANIFEST_BYTES {
        return Err(manifest_err(format!(
            "project manifest {} exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit ({} bytes)",
            manifest_path.display(),
            bytes.len()
        )));
    }

    let manifest: ProjectManifest = serde_json::from_slice(&bytes)
        .map_err(|error| manifest_err(format!("parse {}: {error}", manifest_path.display())))?;
    if manifest.format_version != PROJECT_FORMAT_VERSION {
        return Err(manifest_err(format!(
            "unsupported project format_version {} (expected {PROJECT_FORMAT_VERSION})",
            manifest.format_version
        )));
    }
    let start_scene_path = project_start_scene_path(project_dir, &manifest.start_scene)?;
    Ok((manifest, start_scene_path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique temp directory, removed best-effort on drop (same
    /// pattern as the editor E11 tests; no `tempfile` dependency).
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "dabi_scene_manifest_{tag}_{}_{nanos}_{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("temp dir must be creatable");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn manifest(start_scene: &str) -> ProjectManifest {
        ProjectManifest {
            name: "testproj".to_owned(),
            format_version: PROJECT_FORMAT_VERSION,
            engine_version: "0.1.0".to_owned(),
            start_scene: start_scene.to_owned(),
        }
    }

    fn write_manifest(dir: &Path, file_name: &str, value: &ProjectManifest) -> PathBuf {
        let text = serde_json::to_string_pretty(value).expect("manifest serializes");
        let path = dir.join(file_name);
        std::fs::write(&path, format!("{text}\n")).expect("write manifest");
        path
    }

    fn manifest_message(error: &SceneError) -> &str {
        match error {
            SceneError::Manifest(message) => message,
            other => panic!("expected Manifest error, got {other:?}"),
        }
    }

    #[test]
    fn load_project_manifest_roundtrips_and_resolves_start_scene() {
        let dir = TempDir::new("roundtrip");
        let value = manifest("scenes/main.dabiscene");
        write_manifest(&dir.path, "testproj.dabiproject", &value);

        let (loaded, start_path) = load_project_manifest(&dir.path).expect("manifest must load");
        assert_eq!(loaded, value);
        assert_eq!(start_path, dir.path.join("scenes").join("main.dabiscene"));
        // Existence is not checked here (mirrors E11): the start
        // scene file does not exist in this temp dir.
        assert!(!start_path.exists());
    }

    #[test]
    fn load_project_manifest_rejects_escaping_and_absolute_start_scene() {
        let dir = TempDir::new("traversal");
        for start_scene in ["../evil.dabiscene", "scenes/../../evil.dabiscene"] {
            write_manifest(&dir.path, "testproj.dabiproject", &manifest(start_scene));
            let error =
                load_project_manifest(&dir.path).expect_err("escaping start_scene must be Err");
            let message = manifest_message(&error);
            assert!(
                message.contains("invalid start_scene") && message.contains("escapes"),
                "error must name the traversal guard: {message}"
            );
            assert!(
                message.contains(start_scene),
                "error must show the start_scene {start_scene:?}: {message}"
            );
        }
        let absolute = dir.path.join("evil.dabiscene");
        write_manifest(
            &dir.path,
            "testproj.dabiproject",
            &manifest(&absolute.to_string_lossy()),
        );
        let error = load_project_manifest(&dir.path).expect_err("absolute start_scene must be Err");
        let message = manifest_message(&error);
        assert!(
            message.contains("invalid start_scene") && message.contains("absolute"),
            "error must name the absolute-path rejection: {message}"
        );
    }

    #[test]
    fn load_project_manifest_errors_on_zero_and_multiple() {
        let dir = TempDir::new("count");
        let error = load_project_manifest(&dir.path).expect_err("zero manifests must be Err");
        assert_eq!(
            manifest_message(&error),
            format!("no .dabiproject manifest in {}", dir.path.display())
        );

        // Written reverse-alphabetical on purpose: the error lists
        // bare names sorted ascending (E11 behaviour).
        write_manifest(
            &dir.path,
            "b.dabiproject",
            &manifest("scenes/main.dabiscene"),
        );
        write_manifest(
            &dir.path,
            "a.dabiproject",
            &manifest("scenes/main.dabiscene"),
        );
        let error = load_project_manifest(&dir.path).expect_err("two manifests must be Err");
        assert_eq!(
            manifest_message(&error),
            format!(
                "multiple .dabiproject manifests in {}: a.dabiproject, b.dabiproject",
                dir.path.display()
            )
        );
    }

    #[test]
    fn load_project_manifest_rejects_bad_version_and_malformed_json() {
        let dir = TempDir::new("bad_version");
        let mut future = manifest("scenes/main.dabiscene");
        future.format_version = 99;
        write_manifest(&dir.path, "testproj.dabiproject", &future);
        let error = load_project_manifest(&dir.path).expect_err("format_version 99 must be Err");
        assert_eq!(
            manifest_message(&error),
            "unsupported project format_version 99 (expected 1)"
        );

        std::fs::write(dir.path.join("testproj.dabiproject"), "{ not json")
            .expect("write malformed manifest");
        let error = load_project_manifest(&dir.path).expect_err("malformed JSON must be Err");
        let message = manifest_message(&error);
        assert!(
            message.contains("parse ") && message.contains("testproj.dabiproject"),
            "parse error must carry path context: {message}"
        );
    }

    #[test]
    fn load_project_manifest_matches_extension_case_insensitively() {
        let dir = TempDir::new("uppercase_ext");
        write_manifest(
            &dir.path,
            "proj.DABIPROJECT",
            &manifest("scenes/main.dabiscene"),
        );
        let (loaded, start_path) =
            load_project_manifest(&dir.path).expect("uppercase .DABIPROJECT must be found");
        assert_eq!(loaded.name, "testproj");
        assert_eq!(start_path, dir.path.join("scenes").join("main.dabiscene"));
    }

    #[test]
    fn load_project_manifest_rejects_oversized_manifest() {
        let dir = TempDir::new("oversized");
        let size = usize::try_from(MAX_PROJECT_MANIFEST_BYTES).expect("cap fits in usize") + 1;
        std::fs::write(dir.path.join("testproj.dabiproject"), vec![b' '; size])
            .expect("write oversized manifest");
        let error = load_project_manifest(&dir.path).expect_err("oversized manifest must be Err");
        let message = manifest_message(&error);
        assert!(
            message.contains(&format!("exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit")),
            "error must name the size cap: {message}"
        );
    }
}
