//! Editor localization wiring tests: locale normalization, translator
//! table construction/fallback, supplemental key parity, live
//! language switching with settings persistence, and a headless egui
//! pass in Uzbek. Every state uses an explicit temp settings path —
//! never the developer's real config.

use std::collections::BTreeSet;
use std::path::PathBuf;

use dabi_editor::settings::{EditorSettings, SETTINGS_FILE_NAME};
use dabi_editor::{
    EditorState, EditorTab, HUB_CREATE_PROJECT_HINT, LocaleId, SceneDocument, cycle_language,
    draw_editor_ui, editor_extra_strings, editor_label, editor_label_for,
    editor_locale_from_setting, editor_tab_title, editor_translator, record_recent,
    set_editor_language,
};

/// Unique temp subdir under `std::env::temp_dir`, removed on drop
/// (mirrors the `editor_settings.rs` / `editor_hub.rs` helpers: pid +
/// per-test tag).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("dabi_editor_i18n_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn settings_path(&self) -> PathBuf {
        self.path.join("dabi-studio").join(SETTINGS_FILE_NAME)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn locale(tag: &str) -> LocaleId {
    LocaleId::parse(tag).expect("valid test locale tag")
}

#[test]
fn locale_from_setting_normalizes_supported_and_falls_back_to_en() {
    let cases: &[(Option<&str>, &str)] = &[
        (None, "en"),
        (Some(""), "en"),
        (Some("   "), "en"),
        (Some("en"), "en"),
        (Some("EN"), "en"),
        (Some("en-US"), "en"),
        (Some("en_GB"), "en"),
        (Some("uz"), "uz-Latn"),
        (Some("uz-Latn"), "uz-Latn"),
        (Some("uz_latn"), "uz-Latn"),
        (Some("uz-UZ"), "uz-Latn"),
        (Some("uz_UZ"), "uz-Latn"),
        (Some("fr"), "en"),
        (Some("fr-FR"), "en"),
        (Some("!!"), "en"),
        (Some("en--US"), "en"),
    ];
    for &(input, expected) in cases {
        let resolved = editor_locale_from_setting(input);
        assert_eq!(
            resolved.as_str(),
            expected,
            "input {input:?} must normalize to {expected}"
        );
    }
}

#[test]
fn translator_resolves_starter_keys_in_en_and_uz_with_en_fallback() {
    let en = editor_translator(&locale("en"));
    assert_eq!(en.primary_locale().as_str(), "en");
    assert_eq!(en.fallbacks(), &[] as &[LocaleId]);
    assert_eq!(
        editor_label(&en, "hub.open_project", "fallback"),
        "Open Project"
    );
    assert_eq!(
        editor_label(&en, "inspector.transform", "fallback"),
        "Transform"
    );

    let uz = editor_translator(&locale("uz-Latn"));
    assert_eq!(uz.primary_locale().as_str(), "uz-Latn");
    assert_eq!(uz.fallbacks(), &[locale("en")]);
    assert_eq!(
        editor_label(&uz, "hub.open_project", "fallback"),
        "Loyihani ochish"
    );
    assert_eq!(editor_label(&uz, "pie.play", "fallback"), "O‘ynash");
    assert_eq!(editor_label(&uz, "pie.stop", "fallback"), "To‘xtatish");

    // `uz` policy: every Uzbek tag maps to the same uz-Latn translator.
    for tag in ["uz", "uz-UZ", "uz_latn"] {
        let translated = editor_translator(&locale(tag));
        assert_eq!(translated.primary_locale().as_str(), "uz-Latn");
        assert_eq!(
            editor_label(&translated, "hub.open_project", "fallback"),
            "Loyihani ochish"
        );
    }

    // Unsupported/invalid primary locales normalize to English.
    let fr = editor_translator(&locale("fr"));
    assert_eq!(fr.primary_locale().as_str(), "en");
    assert_eq!(
        editor_label(&fr, "hub.open_project", "fallback"),
        "Open Project"
    );

    // Missing key -> caller-provided default label (both locales).
    assert_eq!(
        editor_label(&en, "missing.key", "Default Label"),
        "Default Label"
    );
    assert_eq!(
        editor_label(&uz, "missing.key", "Default Label"),
        "Default Label"
    );
}

#[test]
fn supplemental_keys_have_parity_and_never_override_starter_keys() {
    let (en_pairs, uz_pairs) = editor_extra_strings();
    assert!(
        en_pairs.len() >= 15,
        "editor supplemental table must cover the wired labels"
    );
    assert_eq!(en_pairs.len(), uz_pairs.len());
    assert!(
        en_pairs.iter().all(|(_, message)| !message.is_empty()),
        "every English supplemental message must be non-empty"
    );

    let en_keys: Vec<&str> = en_pairs.iter().map(|(key, _)| *key).collect();
    let uz_keys: Vec<&str> = uz_pairs.iter().map(|(key, _)| *key).collect();
    let en_set: BTreeSet<&str> = en_keys.iter().copied().collect();
    let uz_set: BTreeSet<&str> = uz_keys.iter().copied().collect();
    assert_eq!(
        en_set, uz_set,
        "supplemental EN/UZ key sets must match exactly"
    );
    assert_eq!(en_set.len(), en_keys.len(), "no duplicate EN key");
    assert_eq!(uz_set.len(), uz_keys.len(), "no duplicate UZ key");

    // Supplemental keys are new keys only: never duplicate a starter key.
    let starter_keys: BTreeSet<String> = dabi_ui::i18n::starter_english()
        .keys()
        .map(str::to_owned)
        .collect();
    for key in &en_set {
        assert!(
            !starter_keys.contains(*key),
            "supplemental key {key} must not duplicate a starter key"
        );
    }

    // Every supplemental key resolves in both translators from its own
    // table (not accidentally through the other locale's fallback).
    let en = editor_translator(&locale("en"));
    let uz = editor_translator(&locale("uz"));
    for (key, message) in en_pairs {
        assert_eq!(
            en.resolve(key),
            Some(*message),
            "EN lookup for {key} mismatch"
        );
        assert_eq!(en.resolve_locale(key), Some(&locale("en")));
    }
    for (key, message) in uz_pairs {
        assert!(
            !message.is_empty(),
            "Uzbek supplemental message for {key} must be non-empty"
        );
        assert_eq!(
            uz.resolve(key),
            Some(*message),
            "UZ lookup for {key} mismatch"
        );
        assert_eq!(uz.resolve_locale(key), Some(&locale("uz-Latn")));
    }

    // Sample pair: Viewport tab title is English in `en` and a distinct
    // Uzbek string in `uz-Latn`.
    let viewport_en = en_pairs
        .iter()
        .find(|(key, _)| *key == "tab.viewport")
        .map(|(_, message)| *message);
    let viewport_uz = uz_pairs
        .iter()
        .find(|(key, _)| *key == "tab.viewport")
        .map(|(_, message)| *message);
    assert_eq!(viewport_en, Some("Viewport"));
    let viewport_uz = viewport_uz.expect("tab.viewport uz pair");
    assert_ne!(viewport_uz, "");
    assert_ne!(viewport_uz, "Viewport");

    // The hub create-project hint supplemental value matches the exported
    // English fallback constant byte-for-byte (default English unchanged).
    let hint_en = en_pairs
        .iter()
        .find(|(key, _)| *key == "hub.create_project_hint")
        .map(|(_, message)| *message);
    assert_eq!(hint_en, Some(HUB_CREATE_PROJECT_HINT));
}

#[test]
fn set_editor_language_rebuilds_labels_and_persists() {
    let dir = TempDir::new("persist");
    let settings_path = dir.settings_path();
    let mut state = EditorState::new_with_settings_path(settings_path.clone());

    // Fresh state defaults to English.
    assert_eq!(state.translator.primary_locale().as_str(), "en");
    assert_eq!(
        editor_label_for(&state, "tab.viewport", "Viewport"),
        "Viewport"
    );
    assert_eq!(
        editor_tab_title(&state.translator, EditorTab::Viewport),
        "Viewport"
    );
    assert_eq!(
        editor_label_for(&state, "hub.open_project", "Open Project"),
        "Open Project"
    );

    let normalized = set_editor_language(&mut state, &locale("uz-UZ"));
    assert_eq!(normalized.as_str(), "uz-Latn");
    assert_eq!(state.translator.primary_locale().as_str(), "uz-Latn");
    assert_eq!(
        editor_label_for(&state, "tab.viewport", "Viewport"),
        "Ko‘rinish oynasi"
    );
    assert_eq!(
        editor_tab_title(&state.translator, EditorTab::Viewport),
        "Ko‘rinish oynasi"
    );
    assert_eq!(state.translator.msg("hub.open_project"), "Loyihani ochish");

    // Settings JSON carries the language field (and keeps recents).
    let raw = std::fs::read_to_string(&settings_path).expect("settings file persisted");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("settings JSON");
    assert_eq!(parsed["language"], "uz-Latn");
    assert!(parsed["recent_projects"].is_array());

    // A fresh state on the same path loads Uzbek.
    let fresh = EditorState::new_with_settings_path(settings_path.clone());
    assert_eq!(fresh.translator.primary_locale().as_str(), "uz-Latn");
    assert_eq!(
        editor_label_for(&fresh, "hub.open_project", "fallback"),
        "Loyihani ochish"
    );

    // Toggle back to English persists `"en"` and restores English labels.
    let back = cycle_language(&mut state);
    assert_eq!(back.as_str(), "en");
    assert_eq!(state.translator.primary_locale().as_str(), "en");
    assert_eq!(
        editor_label_for(&state, "tab.viewport", "Viewport"),
        "Viewport"
    );
    let raw_en = std::fs::read_to_string(&settings_path).expect("settings file after toggle");
    let parsed_en: serde_json::Value = serde_json::from_str(&raw_en).expect("settings JSON");
    assert_eq!(parsed_en["language"], "en");
}

#[test]
fn cycle_language_toggles_en_uz_en() {
    let dir = TempDir::new("cycle");
    let mut state = EditorState::new_with_settings_path(dir.settings_path());
    assert_eq!(state.translator.primary_locale().as_str(), "en");
    assert_eq!(cycle_language(&mut state).as_str(), "uz-Latn");
    assert_eq!(
        editor_label_for(&state, "hub.open_project", "fallback"),
        "Loyihani ochish"
    );
    assert_eq!(cycle_language(&mut state).as_str(), "en");
    assert_eq!(
        editor_label_for(&state, "hub.open_project", "fallback"),
        "Open Project"
    );
    assert_eq!(cycle_language(&mut state).as_str(), "uz-Latn");
    assert_eq!(cycle_language(&mut state).as_str(), "en");
}

#[test]
fn legacy_settings_without_language_load_english_and_unknown_loads_english() {
    let dir = TempDir::new("legacy");
    let path = dir.settings_path();
    std::fs::create_dir_all(path.parent().expect("settings parent")).expect("create settings dir");
    std::fs::write(&path, r#"{"recent_projects":["/projects/p1"]}"#).expect("write legacy");
    assert_eq!(EditorSettings::load(&path).language, None);
    let state = EditorState::new_with_settings_path(path.clone());
    assert_eq!(state.translator.primary_locale().as_str(), "en");
    assert_eq!(
        editor_label_for(&state, "hub.open_project", "fallback"),
        "Open Project"
    );
    assert_eq!(state.recent_projects, vec![PathBuf::from("/projects/p1")]);

    // Unknown/invalid stored tags fall back to English in the editor.
    for bad in ["fr", "!!"] {
        std::fs::write(
            &path,
            format!(r#"{{"recent_projects":[],"language":"{bad}"}}"#),
        )
        .expect("write settings");
        let state = EditorState::new_with_settings_path(path.clone());
        assert_eq!(
            state.translator.primary_locale().as_str(),
            "en",
            "stored language {bad:?}"
        );
    }
}

#[test]
fn settings_language_field_is_additive_and_roundtrips() {
    let dir = TempDir::new("roundtrip");
    let path = dir.settings_path();

    // Legacy-shaped settings (language None) save without the key.
    let legacy = EditorSettings {
        recent_projects: vec![PathBuf::from("/projects/a")],
        language: None,
    };
    legacy.save(&path).expect("save legacy shape");
    let raw = std::fs::read_to_string(&path).expect("read saved");
    assert!(
        !raw.contains("language"),
        "language: None must preserve the legacy JSON shape: {raw}"
    );
    assert_eq!(EditorSettings::load(&path), legacy);

    // With a language the key is written and roundtrips.
    let with_language = EditorSettings {
        recent_projects: vec![PathBuf::from("/projects/a")],
        language: Some("uz-Latn".to_owned()),
    };
    with_language.save(&path).expect("save with language");
    let raw = std::fs::read_to_string(&path).expect("read saved");
    assert!(raw.contains("\"language\""), "missing language key: {raw}");
    assert_eq!(EditorSettings::load(&path), with_language);
}

#[test]
fn record_recent_preserves_selected_language() {
    let dir = TempDir::new("record_lang");
    let path = dir.settings_path();
    let mut state = EditorState::new_with_settings_path(path.clone());
    let _set = set_editor_language(&mut state, &locale("uz-Latn"));
    record_recent(&mut state, PathBuf::from("/projects/keep"));

    let raw = std::fs::read_to_string(&path).expect("read persisted settings");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("settings JSON");
    assert_eq!(parsed["language"], "uz-Latn");
    assert_eq!(parsed["recent_projects"][0], "/projects/keep");

    let fresh = EditorState::new_with_settings_path(path);
    assert_eq!(fresh.translator.primary_locale().as_str(), "uz-Latn");
    assert_eq!(fresh.recent_projects, vec![PathBuf::from("/projects/keep")]);
}

#[test]
fn draw_editor_ui_runs_headless_in_uzbek() {
    let dir = TempDir::new("draw_uz");
    let ctx = egui::Context::default();
    let mut state = EditorState::new_with_settings_path(dir.settings_path());
    let _set = set_editor_language(&mut state, &locale("uz-Latn"));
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
    assert_eq!(state.translator.primary_locale().as_str(), "uz-Latn");
    assert!(document.loaded.is_none());
}
