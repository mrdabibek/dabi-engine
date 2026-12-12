//! Editor settings persistence: the project hub's recent-projects
//! list ([`EditorSettings::recent_projects`], most-recent-first,
//! deduped, capped at [`crate::RECENT_PROJECTS_CAP`]).
//!
//! # Format
//!
//! `serde_json` is already a `dabi_editor` dependency, so the
//! settings file is JSON:
//!
//! ```json
//! {"recent_projects": ["/projects/newest", "/projects/older"]}
//! ```
//!
//! Paths are stored as JSON strings (project directories recorded
//! by the hub come from its UTF-8 text field, so project paths are
//! UTF-8 in practice; a non-UTF-8 path serializes via serde's
//! `PathBuf` impl and is skipped — never panics — on load). A bare
//! top-level JSON array of strings is also accepted on load.
//!
//! # Location
//!
//! `$XDG_CONFIG_HOME/dabi-studio/settings.json` when
//! `XDG_CONFIG_HOME` is set and non-empty, else
//! `$HOME/.config/dabi-studio/settings.json` when `HOME` is set and
//! non-empty, else `std::env::temp_dir()/dabi-studio/settings.json`
//! (see [`settings_path_from`]). [`default_settings_path`] wires the
//! real environment into that pure resolution, with one hermeticity
//! exception documented there.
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
use std::sync::atomic::{AtomicU64, Ordering};

/// Settings subdirectory name under the config root.
pub const SETTINGS_DIR_NAME: &str = "dabi-studio";

/// Settings file name inside [`SETTINGS_DIR_NAME`].
pub const SETTINGS_FILE_NAME: &str = "settings.json";

/// Persisted editor settings (currently just the hub recents).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EditorSettings {
    /// Project-hub recents: most-recent-first, deduped, capped at
    /// [`crate::RECENT_PROJECTS_CAP`] (normalization is applied on
    /// both load and save; see the module docs).
    pub recent_projects: Vec<PathBuf>,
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
/// the real `XDG_CONFIG_HOME`/`HOME` environment, with one
/// hermeticity exception — when `XDG_CONFIG_HOME` is unset and the
/// process is a cargo test binary (see
/// `running_under_test_harness`), a per-construction path under the temp dir
/// is returned instead of the real `~/.config/...` location. Headless
/// tests construct `EditorState` through `new()` (including the
/// pre-existing hub tests this persistence slice must keep green and
/// hermetic); without the exception they would read — and, on a
/// successful hub open, write — the developer's real config, and a
/// second test run would then observe the first run's recents. An
/// explicitly set `XDG_CONFIG_HOME` is always honored (production
/// and tests alike), so pointing it at a temp dir remains the
/// supported way to redirect settings wholesale.
#[must_use]
pub fn default_settings_path() -> PathBuf {
    let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME");
    let home = std::env::var_os("HOME");
    let xdg_set = xdg_config_home
        .as_deref()
        .is_some_and(|value| !value.is_empty());
    if !xdg_set && running_under_test_harness() {
        return test_hermetic_settings_path();
    }
    settings_path_from(xdg_config_home.as_deref(), home.as_deref())
}

/// Whether this process is a cargo test binary, unlike the editor
/// binary (`dabi_editor`, no hash suffix, run from
/// `target/<profile>/` or an installed location). Cargo test
/// executables are named `<name>-<metadata-hash>` (unit tests:
/// `dabi_editor-<hash>`; integration tests: `<test>-<hash>`) and
/// usually sit under a `deps/` directory — though some workspace
/// layouts place them under `build/<crate>/<hash>/out/` instead,
/// hence checking the file name as well as the path.
fn running_under_test_harness() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    if exe
        .components()
        .any(|component| component.as_os_str() == "deps")
    {
        return true;
    }
    let Some(stem) = exe.file_stem().and_then(OsStr::to_str) else {
        return false;
    };
    let Some((_prefix, hash)) = stem.rsplit_once('-') else {
        return false;
    };
    hash.len() >= 8 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Unique-per-construction settings path under the temp dir for
/// test-harness processes (see [`default_settings_path`]): each
/// `EditorState::new()` gets a fresh, empty settings slot, so tests
/// can neither observe nor pollute each other's (or the developer's)
/// persisted recents. No directory is created here — loading a
/// missing file yields empty settings, and a save creates parents.
fn test_hermetic_settings_path() -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let ordinal = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir()
        .join(format!("dabi-studio-test-{}-{ordinal}", std::process::id()))
        .join(SETTINGS_FILE_NAME)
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
    /// yields the default (empty recents); a valid file's entries
    /// are normalized (non-string and empty entries skipped,
    /// duplicates dropped keeping the first occurrence, capped at
    /// [`crate::RECENT_PROJECTS_CAP`] — see the module docs).
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let Ok(raw) = std::fs::read(path) else {
            return Self::default();
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&raw) else {
            return Self::default();
        };
        // Primary format: {"recent_projects": [...]}. A bare array
        // is accepted too, for hand-edited files.
        let entries = match &value {
            serde_json::Value::Object(object) => object.get("recent_projects"),
            other @ serde_json::Value::Array(_) => Some(other),
            _ => None,
        };
        let Some(serde_json::Value::Array(items)) = entries else {
            return Self::default();
        };
        let paths: Vec<PathBuf> = items
            .iter()
            .filter_map(serde_json::Value::as_str)
            .filter(|text| !text.is_empty())
            .map(PathBuf::from)
            .collect();
        Self {
            recent_projects: normalize_recents(&paths),
        }
    }

    /// Save settings to `path` atomically: create parent
    /// directories, write the normalized JSON to a temporary
    /// sibling file, then rename it over `path` (atomic replace on
    /// POSIX). On failure the temporary file is removed (best
    /// effort) and the error returned; no temporary file is left
    /// behind on success either (the rename consumes it).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let payload = serde_json::json!({
            "recent_projects": normalize_recents(&self.recent_projects),
        });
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
