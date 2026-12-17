//! Settings persistence tests: hub recents survive editor
//! restarts. Covers pure path resolution
//! ([`settings_path_from`]), [`EditorSettings`] save/load
//! (roundtrip, normalization, corrupt/missing files, parent-dir
//! creation, atomic-save temp cleanup), and integration with hub
//! state ([`EditorState::new_with_settings_path`] +
//! [`record_recent`] / [`try_open_project`]). Every state here is
//! built on an explicit temp settings path — never the developer's
//! real config.

use std::path::{Path, PathBuf};

use dabi_editor::settings::{EditorSettings, SETTINGS_FILE_NAME, settings_path_from};
use dabi_editor::{
    EditorState, RECENT_PROJECTS_CAP, SceneDocument, record_recent, try_open_project,
};

/// Unique temp subdir under `std::env::temp_dir`, removed on drop
/// (mirrors the `editor_hub.rs` helper: pid + per-test tag).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "dabi_editor_settings_{}_{}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    /// Settings path inside this temp dir (parent intentionally
    /// not pre-created deeper than the temp root).
    fn settings_path(&self) -> PathBuf {
        self.path.join("dabi-studio").join(SETTINGS_FILE_NAME)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn box_glb_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb")
}

/// Write a minimal loadable project (same fixture recipe as the
/// hub tests) so `try_open_project` succeeds for real.
fn write_loadable_project(project_dir: &Path) {
    let scenes = project_dir.join("scenes");
    std::fs::create_dir_all(&scenes).expect("create scenes dir");
    std::fs::copy(box_glb_path(), scenes.join("Box.glb")).expect("copy Box.glb fixture");
    let manifest = "{\"name\":\"settingstest\",\"format_version\":1,\
                    \"engine_version\":\"0.1.0\",\"start_scene\":\"scenes/Box.glb\"}\n";
    std::fs::write(project_dir.join("settingstest.dabiproject"), manifest).expect("write manifest");
}

#[test]
fn path_resolution_xdg_wins_over_home() {
    let resolved = settings_path_from(
        Some(Path::new("/xdg").as_os_str()),
        Some(Path::new("/home/u").as_os_str()),
    );
    assert_eq!(resolved, Path::new("/xdg/dabi-studio/settings.json"));
}

#[test]
fn path_resolution_unset_xdg_uses_home_dot_config() {
    let resolved = settings_path_from(None, Some(Path::new("/home/u").as_os_str()));
    assert_eq!(
        resolved,
        Path::new("/home/u/.config/dabi-studio/settings.json")
    );
    // An empty XDG value counts as unset (XDG basedir spec).
    let resolved_empty = settings_path_from(
        Some(Path::new("").as_os_str()),
        Some(Path::new("/home/u").as_os_str()),
    );
    assert_eq!(resolved_empty, resolved);
    // An empty HOME value also counts as unset.
    assert!(
        settings_path_from(None, Some(Path::new("").as_os_str()))
            .ends_with(Path::new("dabi-studio/settings.json"))
    );
}

#[test]
fn path_resolution_both_unset_falls_back_to_temp_dir() {
    let resolved = settings_path_from(None, None);
    assert!(resolved.is_absolute());
    assert!(resolved.ends_with(Path::new("dabi-studio/settings.json")));
}

#[test]
fn save_load_roundtrip_preserves_order_and_format() {
    let dir = TempDir::new("roundtrip");
    let path = dir.settings_path();
    let settings = EditorSettings {
        recent_projects: vec![
            PathBuf::from("/projects/newest"),
            PathBuf::from("/projects/middle"),
            PathBuf::from("/projects/oldest"),
        ],
        language: None,
    };
    settings.save(&path).expect("save settings");

    // On-disk format is the documented JSON object.
    let raw = std::fs::read_to_string(&path).expect("read settings file");
    assert!(
        raw.contains("\"recent_projects\""),
        "unexpected format: {raw}"
    );

    let loaded = EditorSettings::load(&path);
    assert_eq!(loaded, settings);
}

#[test]
fn load_normalizes_dupes_blanks_non_strings_and_cap() {
    let dir = TempDir::new("normalize");
    let path = dir.settings_path();
    std::fs::create_dir_all(path.parent().expect("settings parent dir"))
        .expect("create settings dir");
    // Hand-written file: blank string, a duplicate, non-string
    // entries, and 11 distinct paths (cap is 8).
    let distinct: Vec<String> = (0..11).map(|i| format!("/projects/p{i}")).collect();
    let mut entries: Vec<String> = vec![String::new(), distinct[0].clone()];
    entries.extend(distinct.iter().skip(1).cloned());
    entries.push(distinct[0].clone()); // duplicate of the first entry
    let json = format!(
        "{{\"recent_projects\":[\"{}\",42,null,\"{}\"]}}",
        entries.join("\",\""),
        distinct[1]
    );
    std::fs::write(&path, json).expect("write hand-made settings");

    let loaded = EditorSettings::load(&path);
    // First occurrence wins (p0 stays first despite the later
    // duplicate), blanks/non-strings dropped, capped at 8.
    let expected: Vec<PathBuf> = distinct[..RECENT_PROJECTS_CAP]
        .iter()
        .map(PathBuf::from)
        .collect();
    assert_eq!(loaded.recent_projects, expected);
    assert_eq!(loaded.recent_projects.len(), RECENT_PROJECTS_CAP);
}

#[test]
fn corrupt_and_missing_files_load_empty_without_panic() {
    let dir = TempDir::new("corrupt");
    let path = dir.settings_path();

    // Missing file (and missing parent): empty, no panic.
    assert_eq!(EditorSettings::load(&path), EditorSettings::default());

    std::fs::create_dir_all(path.parent().expect("settings parent dir"))
        .expect("create settings dir");
    // Binary garbage.
    std::fs::write(&path, [0xff, 0xfe, 0x00, 0x01, 0x7f]).expect("write garbage");
    assert_eq!(EditorSettings::load(&path), EditorSettings::default());
    // Invalid JSON text.
    std::fs::write(&path, "not json {{{").expect("write invalid json");
    assert_eq!(EditorSettings::load(&path), EditorSettings::default());
    // Valid JSON, wrong shape.
    std::fs::write(&path, "{\"other\":[]}").expect("write wrong-shape json");
    assert_eq!(EditorSettings::load(&path), EditorSettings::default());
    // A directory where the file should be: unreadable as a file.
    std::fs::remove_file(&path).expect("remove settings file");
    std::fs::create_dir(&path).expect("create dir at settings path");
    assert_eq!(EditorSettings::load(&path), EditorSettings::default());
}

#[test]
fn save_creates_parent_dirs_and_leaves_no_tmp_behind() {
    let dir = TempDir::new("atomic");
    let path = dir.path.join("deep/nested/dabi-studio/settings.json");
    assert!(!path.parent().expect("parent").exists());

    let settings = EditorSettings {
        recent_projects: vec![PathBuf::from("/projects/p1")],
        language: None,
    };
    settings.save(&path).expect("save creates parents");
    assert!(path.is_file());

    // Only the settings file exists in its directory — the
    // temporary sibling was consumed by the rename.
    let mut names: Vec<String> = std::fs::read_dir(path.parent().expect("parent"))
        .expect("read settings dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(names, vec![SETTINGS_FILE_NAME.to_owned()]);

    // A second save atomically replaces the first, still clean.
    let updated = EditorSettings {
        recent_projects: vec![PathBuf::from("/projects/p2"), PathBuf::from("/projects/p1")],
        language: None,
    };
    updated.save(&path).expect("overwrite save");
    assert_eq!(EditorSettings::load(&path), updated);
    let remaining: Vec<_> = std::fs::read_dir(path.parent().expect("parent"))
        .expect("read settings dir")
        .collect();
    assert_eq!(remaining.len(), 1, "no temp file may survive a save");
}

#[test]
fn fresh_state_on_missing_settings_file_starts_empty() {
    let dir = TempDir::new("fresh_state");
    let path = dir.settings_path();
    let state = EditorState::new_with_settings_path(path.clone());
    assert_eq!(state.settings_path, path);
    assert_eq!(state.recent_projects, Vec::<PathBuf>::new());
}

#[test]
fn construction_seeds_recents_from_settings_file_normalized() {
    let dir = TempDir::new("seeded");
    let path = dir.settings_path();
    std::fs::create_dir_all(path.parent().expect("settings parent dir"))
        .expect("create settings dir");
    // Duplicates, a blank, and more than the cap, in file order.
    let mut entries: Vec<String> = (0..10).map(|i| format!("/projects/p{i}")).collect();
    entries.push(entries[1].clone());
    entries.insert(0, String::new());
    let json = format!("{{\"recent_projects\":[\"{}\"]}}", entries.join("\",\""));
    std::fs::write(&path, json).expect("write settings");

    let state = EditorState::new_with_settings_path(path);
    let expected: Vec<PathBuf> = (0..RECENT_PROJECTS_CAP)
        .map(|i| PathBuf::from(format!("/projects/p{i}")))
        .collect();
    assert_eq!(state.recent_projects, expected);
}

#[test]
fn recorded_recents_restore_across_state_instances_in_order() {
    let dir = TempDir::new("restore");
    let path = dir.settings_path();

    let mut state = EditorState::new_with_settings_path(path.clone());
    record_recent(&mut state, PathBuf::from("/projects/first"));
    record_recent(&mut state, PathBuf::from("/projects/second"));
    assert_eq!(
        state.recent_projects,
        vec![
            PathBuf::from("/projects/second"),
            PathBuf::from("/projects/first")
        ]
    );
    assert!(path.is_file(), "record_recent must persist to disk");

    // A fresh state on the same path (the "restart") restores the
    // recents in the same order.
    let restarted = EditorState::new_with_settings_path(path);
    assert_eq!(
        restarted.recent_projects,
        vec![
            PathBuf::from("/projects/second"),
            PathBuf::from("/projects/first")
        ]
    );
}

#[test]
fn record_recent_ignores_empty_path_and_writes_nothing() {
    let dir = TempDir::new("record_empty");
    let path = dir.settings_path();
    let mut state = EditorState::new_with_settings_path(path.clone());
    record_recent(&mut state, PathBuf::new());
    assert_eq!(state.recent_projects, Vec::<PathBuf>::new());
    assert!(!path.exists(), "an empty record must not create the file");
}

#[test]
fn failed_open_persists_nothing_successful_open_persists() {
    let dir = TempDir::new("open_paths");
    let settings_path = dir.settings_path();
    let project = dir.path.join("myproject");
    std::fs::create_dir(&project).expect("create project dir");
    write_loadable_project(&project);
    let absent = dir.path.join("no_such_project");

    let mut state = EditorState::new_with_settings_path(settings_path.clone());
    let mut document = SceneDocument::default();

    // Failed open: error surfaces, nothing recorded, nothing saved.
    try_open_project(&mut state, &mut document, &absent);
    assert!(state.load_error.is_some());
    assert_eq!(state.recent_projects, Vec::<PathBuf>::new());
    assert!(
        !settings_path.exists(),
        "a failed open must not create/persist settings"
    );

    // Successful open: recorded in memory AND persisted.
    try_open_project(&mut state, &mut document, &project);
    assert_eq!(state.load_error, None);
    assert!(document.loaded.is_some());
    assert_eq!(state.recent_projects, vec![project.clone()]);
    assert!(settings_path.is_file(), "a successful open must persist");

    // Restart: the successful open's recent is restored.
    let restarted = EditorState::new_with_settings_path(settings_path);
    assert_eq!(restarted.recent_projects, vec![project]);
}

#[test]
fn reopen_through_open_path_persists_new_order() {
    let dir = TempDir::new("reopen_order");
    let settings_path = dir.settings_path();
    let first = dir.path.join("first");
    let second = dir.path.join("second");
    for project in [&first, &second] {
        std::fs::create_dir(project).expect("create project dir");
        write_loadable_project(project);
    }

    let mut state = EditorState::new_with_settings_path(settings_path.clone());
    let mut document = SceneDocument::default();
    try_open_project(&mut state, &mut document, &first);
    try_open_project(&mut state, &mut document, &second);
    try_open_project(&mut state, &mut document, &first);
    assert_eq!(state.recent_projects, vec![first.clone(), second.clone()]);

    let restarted = EditorState::new_with_settings_path(settings_path);
    assert_eq!(restarted.recent_projects, vec![first, second]);
}
