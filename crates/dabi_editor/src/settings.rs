//! Editor settings persistence: the project hub's recent-projects
//! list ([`EditorSettings::recent_projects`], most-recent-first,
//! deduped, capped at [`crate::RECENT_PROJECTS_CAP`]) and the
//! optional UI language preference ([`EditorSettings::language`]).
//!
//! # Format
//!
//! `serde_json` is already a `dabi_editor` dependency, so the
//! settings file is JSON:
//!
//! ```json
//! {"recent_projects": ["/projects/newest", "/projects/older"], "language": "uz-Latn"}
//! ```
//!
//! `language` is **optional and additive**: legacy files without the
//! field load as `language: None` (the editor defaults to English
//! `en`), and [`EditorSettings::save`] omits the key when `language`
//! is `None` so the legacy JSON shape is preserved unchanged. The
//! value is stored verbatim as a string; unknown or malformed locale
//! tags are tolerated on load and normalized by the editor
//! ([`crate::editor_locale_from_setting`]) to English.
//!
//! Paths are stored as JSON strings (project directories recorded
//! by the hub come from its UTF-8 text field, so project paths are
//! UTF-8 in practice; a non-UTF-8 path serializes via serde's
//! `PathBuf` impl and is skipped — never panics — on load). A bare
//! top-level JSON array of strings is also accepted on load (with
//! `language: None`).
//!
//! # Location
//!
//! `$XDG_CONFIG_HOME/dabi-studio/settings.json` when
//! `XDG_CONFIG_HOME` is set and non-empty, else
//! `$HOME/.config/dabi-studio/settings.json` when `HOME` is set and
//! non-empty, else `std::env::temp_dir()/dabi-studio/settings.json`
//! (see [`settings_path_from`]). [`default_settings_path`] wires the
//! real environment into that pure resolution, with no exceptions;
//! tests that must not touch the developer's real config pass an
//! explicit temp path instead (see
//! [`crate::EditorState::new_with_settings_path`]).
//!
//! # Failure model
//!
//! - [`EditorSettings::load`] never fails: a missing/unreadable file,
//!   invalid JSON, or binary garbage yields the default (empty), and
//!   individually corrupt entries (non-strings, empty strings,
//!   duplicates past the first occurrence, entries beyond the cap)
//!   are skipped/normalized away. Loading is therefore always safe
//!   to call from editor-state construction.
//! - [`EditorSettings::save`] is atomic-ish: parent directories are
//!   created, the JSON is written to a temporary sibling file, then
//!   renamed over the target (an atomic replace on POSIX). On any
//!   failure the temporary file is removed and the error returned;
//!   callers in the hub treat a save failure as best-effort (the
//!   in-memory recents still update and the open still succeeds).

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};

/// Settings subdirectory name under the config root.
pub const SETTINGS_DIR_NAME: &str = "dabi-studio";

/// Settings file name inside [`SETTINGS_DIR_NAME`].
pub const SETTINGS_FILE_NAME: &str = "settings.json";

/// Persisted editor settings: hub recents plus the optional UI
/// language preference.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EditorSettings {
    /// Project-hub recents: most-recent-first, deduped, capped at
    /// [`crate::RECENT_PROJECTS_CAP`] (normalization is applied on
    /// both load and save; see the module docs).
    pub recent_projects: Vec<PathBuf>,
    /// Optional UI language tag stored verbatim (for example
    /// `"uz-Latn"` or `"en"`). `None` (missing field or legacy file)
    /// means the editor default English; unknown/invalid tags are
    /// tolerated on load and normalized by
    /// [`crate::editor_locale_from_setting`] (unsupported -> `en`).
    /// `save` omits the JSON key when this is `None` (additive,
    /// backward-compatible format).
    pub language: Option<String>,
}

/// Resolve the settings file path from explicit environment values
/// (pure; production wiring passes `std::env::var_os` results):
///
/// - `xdg_config_home` set and non-empty →
///   `<xdg_config_home>/dabi-studio/settings.json`
/// - else `home` set and non-empty →
///   `<home>/.config/dabi-studio/settings.json`
/// - else → `<temp_dir>/dabi-studio/settings.json`
///
/// Empty values count as unset (matching the XDG basedir spec).
#[must_use]
pub fn settings_path_from(xdg_config_home: Option<&OsStr>, home: Option<&OsStr>) -> PathBuf {
    if let Some(xdg) = xdg_config_home.filter(|value| !value.is_empty()) {
        return Path::new(xdg)
            .join(SETTINGS_DIR_NAME)
            .join(SETTINGS_FILE_NAME);
    }
    if let Some(home) = home.filter(|value| !value.is_empty()) {
        return Path::new(home)
            .join(".config")
            .join(SETTINGS_DIR_NAME)
            .join(SETTINGS_FILE_NAME);
    }
    std::env::temp_dir()
        .join(SETTINGS_DIR_NAME)
        .join(SETTINGS_FILE_NAME)
}

/// The settings path for this process: [`settings_path_from`] over
/// the real `XDG_CONFIG_HOME`/`HOME` environment, with no
/// exceptions. Tests that must not touch the developer's real
/// config pass an explicit temp path to
/// [`crate::EditorState::new_with_settings_path`] instead of
/// relying on this resolution.
#[must_use]
pub fn default_settings_path() -> PathBuf {
    let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME");
    let home = std::env::var_os("HOME");
    settings_path_from(xdg_config_home.as_deref(), home.as_deref())
}

/// Normalize a recents list for storage/loading: drop empty paths,
/// dedupe keeping the first (most recent) occurrence, preserve
/// order, cap at [`crate::RECENT_PROJECTS_CAP`].
fn normalize_recents(entries: &[PathBuf]) -> Vec<PathBuf> {
    let mut normalized: Vec<PathBuf> = Vec::new();
    for entry in entries {
        if entry.as_os_str().is_empty() || normalized.contains(entry) {
            continue;
        }
        normalized.push(entry.clone());
        if normalized.len() >= crate::RECENT_PROJECTS_CAP {
            break;
        }
    }
    normalized
}

/// Temporary sibling path for atomic saves of `path`
/// (`<file_name>.<pid>.tmp` in the same directory).
fn temp_sibling_path(path: &Path) -> PathBuf {
    if let Some(file_name) = path.file_name() {
        let mut name = file_name.to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        path.with_file_name(name)
    } else {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        PathBuf::from(name)
    }
}

impl EditorSettings {
    /// Load settings from `path`. Never errors and never panics: a
    /// missing/unreadable file, invalid JSON, or binary garbage
    /// yields the default (empty recents, no language preference); a
    /// valid file's entries are normalized (non-string and empty
    /// entries skipped, duplicates dropped keeping the first
    /// occurrence, capped at [`crate::RECENT_PROJECTS_CAP`] — see the
    /// module docs). A legacy JSON object without `"language"` (and
    /// the bare-array form) loads `language: None`; a `"language"`
    /// non-string value is ignored (`None`), while any string is kept
    /// verbatim for the editor's locale normalization.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let Ok(raw) = std::fs::read(path) else {
            return Self::default();
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&raw) else {
            return Self::default();
        };
        // Primary format: {"recent_projects": [...], "language": ...}.
        // A bare array is accepted too, for hand-edited files.
        let (entries, language) = match &value {
            serde_json::Value::Object(object) => (
                object.get("recent_projects"),
                object
                    .get("language")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
            ),
            other @ serde_json::Value::Array(_) => (Some(other), None),
            _ => return Self::default(),
        };
        let paths: Vec<PathBuf> = match entries {
            Some(serde_json::Value::Array(items)) => items
                .iter()
                .filter_map(serde_json::Value::as_str)
                .filter(|text| !text.is_empty())
                .map(PathBuf::from)
                .collect(),
            _ => Vec::new(),
        };
        Self {
            recent_projects: normalize_recents(&paths),
            language,
        }
    }

    /// Save settings to `path` atomically: create parent
    /// directories, write the normalized JSON to a temporary
    /// sibling file, then rename it over `path` (atomic replace on
    /// POSIX). The `language` key is written only when
    /// [`Self::language`] is `Some`, so `language: None` serializes
    /// to the exact legacy JSON shape. On failure the temporary
    /// file is removed (best effort) and the error returned; no
    /// temporary file is left behind on success either (the rename
    /// consumes it).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut payload = serde_json::json!({
            "recent_projects": normalize_recents(&self.recent_projects),
        });
        if let Some(language) = &self.language
            && let Some(object) = payload.as_object_mut()
        {
            object.insert(
                "language".to_owned(),
                serde_json::Value::String(language.clone()),
            );
        }
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        let temp_path = temp_sibling_path(path);
        if let Err(error) = std::fs::write(&temp_path, text) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(error);
        }
        match std::fs::rename(&temp_path, path) {
            Ok(()) => Ok(()),
            Err(error) => {
                let _ = std::fs::remove_file(&temp_path);
                Err(error)
            }
        }
    }
}
