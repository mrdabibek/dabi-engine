//! Headless tests for the project hub (Viewport-tab start
//! screen): recents list logic ([`push_recent`]), visibility
//! rule ([`hub_should_show`] / [`hub_has_project`]), missing-path
//! marking, and the hub open path ([`try_open_project`] through
//! the real [`resolve_start_scene`] load) — plus one egui frame
//! with hub state live, mirroring the in-crate headless draw
//! tests. No GPU/window is involved except egui's own headless
//! `Context::run_pass`. Every state here is built on an
//! explicit temp settings path
//! ([`EditorState::new_with_settings_path`]) — never the
//! developer's real config — so hub opens cannot read or
//! pollute persisted recents outside the test's temp dir.

use std::path::{Path, PathBuf};

use dabi_editor::settings::SETTINGS_FILE_NAME;
use dabi_editor::{
    EditorState, HUB_CREATE_PROJECT_HINT, RECENT_PROJECTS_CAP, SceneDocument, draw_editor_ui,
    hub_has_project, hub_should_show, push_recent, recent_project_is_missing, recent_project_label,
    try_open_project,
};

/// Unique temp subdir under `std::env::temp_dir`, removed on
/// drop (mirrors the in-crate `TempDir` test helper's approach:
/// process-unique name via pid + a per-test tag).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("dabi_editor_hub_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    /// Settings path inside this temp dir (mirrors the
    /// `editor_settings.rs` helper; parent intentionally not
    /// pre-created deeper than the temp root).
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

/// Write a minimal loadable project into `project_dir`: a
/// manifest whose start scene is a copy of the Box fixture
/// (mesh-bearing, so [`dabi_editor::resolve_start_scene`]
/// succeeds — the same fixture the in-crate project tests use).
fn write_loadable_project(project_dir: &Path) {
    let scenes = project_dir.join("scenes");
    std::fs::create_dir_all(&scenes).expect("create scenes dir");
    std::fs::copy(box_glb_path(), scenes.join("Box.glb")).expect("copy Box.glb fixture");
    let manifest = "{\"name\":\"hubtest\",\"format_version\":1,\
                    \"engine_version\":\"0.1.0\",\"start_scene\":\"scenes/Box.glb\"}\n";
    std::fs::write(project_dir.join("hubtest.dabiproject"), manifest).expect("write manifest");
}

#[test]
fn push_recent_dedupes_moves_to_front_and_caps_at_eight() {
    assert_eq!(RECENT_PROJECTS_CAP, 8);
    let mut list: Vec<PathBuf> = Vec::new();
    for i in 0..10 {
        push_recent(&mut list, PathBuf::from(format!("/projects/p{i}")));
    }
    // Cap: only the 8 most recent survive, most-recent-first.
    assert_eq!(list.len(), RECENT_PROJECTS_CAP);
    assert_eq!(list[0], PathBuf::from("/projects/p9"));
    assert_eq!(list[7], PathBuf::from("/projects/p2"));

    // Re-opening an older entry dedupes it to the front without
    // growing the list.
    push_recent(&mut list, PathBuf::from("/projects/p5"));
    assert_eq!(list.len(), RECENT_PROJECTS_CAP);
    assert_eq!(list[0], PathBuf::from("/projects/p5"));
    assert_eq!(
        list.iter()
            .filter(|p| p.as_path() == Path::new("/projects/p5"))
            .count(),
        1
    );
    assert_eq!(list[1], PathBuf::from("/projects/p9"));

    // Blank paths are ignored.
    let before = list.clone();
    push_recent(&mut list, PathBuf::new());
    assert_eq!(list, before);
}

#[test]
fn fresh_state_recents_empty_and_hub_visible() {
    let dir = TempDir::new("fresh_state");
    let state = EditorState::new_with_settings_path(dir.settings_path());
    let document = SceneDocument::default();
    assert_eq!(state.recent_projects, Vec::<PathBuf>::new());
    assert_eq!(state.current_project_dir, None);
    assert_eq!(state.hub_project_dir_text, "");
    // Nothing loaded: no project, hub shows.
    assert!(!hub_has_project(&state, &document));
    assert!(hub_should_show(hub_has_project(&state, &document)));
    assert!(!hub_should_show(true));
    assert!(hub_should_show(false));
}

#[test]
fn missing_path_marking_uses_existence_at_label_time() {
    let dir = TempDir::new("missing_marking");
    let present = dir.path.join("here");
    std::fs::create_dir(&present).expect("create present dir");
    let absent = dir.path.join("gone");

    assert!(!recent_project_is_missing(&present));
    assert_eq!(
        recent_project_label(&present),
        present.display().to_string()
    );

    assert!(recent_project_is_missing(&absent));
    assert_eq!(
        recent_project_label(&absent),
        format!("{} (missing)", absent.display())
    );

    // Removing the directory flips the label to "(missing)".
    std::fs::remove_dir(&present).expect("remove present dir");
    assert!(recent_project_is_missing(&present));
    assert!(recent_project_label(&present).ends_with(" (missing)"));
}

#[test]
fn opening_a_project_hides_hub_and_records_recent() {
    let dir = TempDir::new("open_project");
    let project = dir.path.join("myproject");
    std::fs::create_dir(&project).expect("create project dir");
    write_loadable_project(&project);

    let mut state = EditorState::new_with_settings_path(dir.settings_path());
    let mut document = SceneDocument::default();
    assert!(hub_should_show(hub_has_project(&state, &document)));

    try_open_project(&mut state, &mut document, &project);

    // Loaded through the existing resolve path: scene present,
    // no load error, project recorded, hub hidden.
    assert!(document.loaded.is_some(), "start scene must load");
    assert_eq!(state.load_error, None);
    assert_eq!(state.current_project_dir, Some(project.clone()));
    assert_eq!(state.recent_projects, vec![project.clone()]);
    assert!(hub_has_project(&state, &document));
    assert!(!hub_should_show(hub_has_project(&state, &document)));
}

#[test]
fn opening_a_missing_project_surfaces_error_and_keeps_hub() {
    let dir = TempDir::new("open_missing");
    let absent = dir.path.join("no_such_project");

    let mut state = EditorState::new_with_settings_path(dir.settings_path());
    let mut document = SceneDocument::default();
    try_open_project(&mut state, &mut document, &absent);

    // Existing error surfacing: load_error set (hub shows it
    // red), nothing recorded, hub still showing.
    assert!(document.loaded.is_none());
    assert!(
        state.load_error.is_some(),
        "failure must surface in load_error"
    );
    assert_eq!(state.current_project_dir, None);
    assert_eq!(state.recent_projects, Vec::<PathBuf>::new());
    assert!(hub_should_show(hub_has_project(&state, &document)));
}

#[test]
fn loaded_scene_alone_hides_hub_even_without_hub_open() {
    // Host-seeded loads (--project/--model) only fill the
    // document slot; the hub must still hide (documented v1:
    // they are not recorded as recents).
    let dir = TempDir::new("loaded_scene_hides");
    let project = dir.path.join("seeded");
    std::fs::create_dir(&project).expect("create project dir");
    write_loadable_project(&project);

    let state = EditorState::new_with_settings_path(dir.settings_path());
    // Simulate the host seed: a loaded scene, no hub state.
    let document = SceneDocument {
        loaded: dabi_editor::resolve_start_scene(&project).ok(),
    };
    assert!(document.loaded.is_some());
    assert_eq!(state.current_project_dir, None);
    assert_eq!(state.recent_projects, Vec::<PathBuf>::new());
    assert!(hub_has_project(&state, &document));
    assert!(!hub_should_show(hub_has_project(&state, &document)));
}

#[test]
fn recent_entry_reopen_moves_to_front_through_open_path() {
    let dir = TempDir::new("recent_reopen");
    let first = dir.path.join("first");
    let second = dir.path.join("second");
    for project in [&first, &second] {
        std::fs::create_dir(project).expect("create project dir");
        write_loadable_project(project);
    }

    let mut state = EditorState::new_with_settings_path(dir.settings_path());
    let mut document = SceneDocument::default();
    try_open_project(&mut state, &mut document, &first);
    try_open_project(&mut state, &mut document, &second);
    assert_eq!(state.recent_projects, vec![second.clone(), first.clone()]);

    // Clicking the older recent again reopens it and fronts it.
    try_open_project(&mut state, &mut document, &first);
    assert_eq!(state.recent_projects, vec![first.clone(), second]);
    assert_eq!(state.current_project_dir, Some(first));
    assert_eq!(state.load_error, None);
}

#[test]
fn create_project_hint_points_at_cli() {
    // Honest v1 wiring: no in-editor create path; the disabled
    // button's tooltip names the real CLI route.
    assert!(HUB_CREATE_PROJECT_HINT.contains("dabi new"));
}

#[test]
fn draw_with_hub_state_runs_headless_without_panic() {
    // Mirror of the in-crate `draw_editor_ui_runs_without_gpu`
    // pattern: one egui pass, no GPU/window, with nothing
    // loaded so the Viewport tab draws the hub panel (recents
    // list + open field + disabled create), plus a load error
    // present so the hub's error label executes too.
    let dir = TempDir::new("draw_hub_state");
    let ctx = egui::Context::default();
    let mut state = EditorState::new_with_settings_path(dir.settings_path());
    push_recent(
        &mut state.recent_projects,
        PathBuf::from("/no/such/project"),
    );
    state.load_error = Some("no .dabiproject manifest in /no/such/project".to_owned());
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        time: Some(0.0),
        ..Default::default()
    };
    let mut document = SceneDocument::default();
    let output = ctx.run_pass(raw_input, |inner_ctx| {
        draw_editor_ui(
            inner_ctx,
            &mut state,
            &mut document,
            "Test Adapter (fake) backend=test",
            None,
            None,
        );
    });
    assert!(!output.shapes.is_empty(), "expected non-empty shapes");
    output.drop_without_applying_deltas();
    // The pass neither loaded nor recorded anything.
    assert!(document.loaded.is_none());
    assert_eq!(state.current_project_dir, None);
    assert!(hub_should_show(hub_has_project(&state, &document)));
}
