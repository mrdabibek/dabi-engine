//! Integration tests for runtime save slots (v1): versioned,
//! atomic-rename JSON persistence of player progress scalars
//! ([`dabi_runtime::RuntimeSaveData`]). Headless only — plain
//! filesystem operations in unique temp directories, cleaned up on
//! drop.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_runtime::{
    OrbitState, PITCH_LIMIT, PlaybackState, RUNTIME_SAVE_FORMAT_VERSION, RuntimeSaveData,
    RuntimeSaveOrbit, apply_save_data, list_saves, read_save, save_data_from_state, save_path_for,
    write_save,
};

fn sample_data() -> RuntimeSaveData {
    RuntimeSaveData::new(
        "scenes/demo.glb".to_owned(),
        RuntimeSaveOrbit {
            yaw: -2.75,
            pitch: 1.25,
        },
        3,
        12.5,
        true,
    )
}

/// Unique temp directory under `std::env::temp_dir()`, removed on
/// drop (including panic unwind).
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dabi-runtime-save-slots-{}-{tag}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Sorted file names directly inside `dir` (for tmp-leftover checks).
fn entry_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read temp dir")
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

fn write_text(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, text).expect("write fixture");
}

#[test]
fn roundtrip_write_then_read_is_exact() {
    let dir = TempDir::new("roundtrip");
    let path = save_path_for(dir.path(), "slot-1").expect("valid slot");
    let data = sample_data();
    assert_eq!(data.format_version, RUNTIME_SAVE_FORMAT_VERSION);

    write_save(&path, &data).expect("write save");
    let loaded = read_save(&path).expect("read save");

    assert_eq!(loaded, data);
    // No temp sibling is left behind by a successful publish.
    assert_eq!(entry_names(dir.path()), ["slot-1.json"]);
}

#[test]
fn write_creates_nested_parent_directories() {
    let dir = TempDir::new("nested");
    let path = dir.path().join("deep").join("deeper").join("slot.json");

    write_save(&path, &sample_data()).expect("write into nested dir");

    assert_eq!(read_save(&path).expect("read back"), sample_data());
    let names = entry_names(path.parent().expect("parent"));
    assert_eq!(names, ["slot.json"]);
    assert!(names.iter().all(|name| {
        std::path::Path::new(name)
            .extension()
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("tmp"))
    }));
}

#[test]
fn overwrite_replaces_existing_slot_content() {
    let dir = TempDir::new("overwrite");
    let path = save_path_for(dir.path(), "slot").expect("valid slot");
    write_save(&path, &sample_data()).expect("first write");

    let mut updated = sample_data();
    updated.scene_source = "scenes/other.dabiscene".to_owned();
    updated.clip_index = 7;
    updated.playhead_secs = 0.25;
    write_save(&path, &updated).expect("overwrite");

    assert_eq!(read_save(&path).expect("read back"), updated);
    assert_eq!(entry_names(dir.path()), ["slot.json"]);
}

#[test]
fn write_rejects_nonfinite_without_touching_filesystem() {
    let dir = TempDir::new("nonfinite-write");
    let path = save_path_for(dir.path(), "slot").expect("valid slot");
    let mut data = sample_data();
    data.playhead_secs = f32::INFINITY;

    let error = write_save(&path, &data).expect_err("non-finite must Err");
    assert!(error.contains("finite"), "error was: {error}");
    assert!(!path.exists());
    assert_eq!(entry_names(dir.path()), Vec::<String>::new());
}

#[test]
fn read_missing_file_has_distinct_error() {
    let dir = TempDir::new("missing");
    let path = save_path_for(dir.path(), "nope").expect("valid slot");

    let error = read_save(&path).expect_err("missing file must Err");
    assert!(error.contains("not found"), "error was: {error}");
    assert!(error.contains("nope.json"), "error was: {error}");
}

#[test]
fn read_rejects_truncated_and_garbage_json() {
    let dir = TempDir::new("corrupt");
    let truncated = dir.path().join("truncated.json");
    write_text(
        &truncated,
        r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 0.7"#,
    );
    assert!(read_save(&truncated).is_err());

    let garbage = dir.path().join("garbage.json");
    std::fs::write(&garbage, [0xff, 0xfe, 0x00, 0x80]).expect("write garbage");
    assert!(read_save(&garbage).is_err());
}

#[test]
fn read_rejects_unsupported_version_naming_it() {
    let dir = TempDir::new("version99");
    let path = dir.path().join("v99.json");
    write_text(
        &path,
        r#"{"format_version": 99, "scene_source": "x.glb", "orbit": {"yaw": 0.7, "pitch": 0.5}, "clip_index": 0, "playhead_secs": 0.0}"#,
    );

    let error = read_save(&path).expect_err("version 99 must Err");
    assert!(error.contains("99"), "error was: {error}");
}

#[test]
fn read_rejects_missing_fields_and_bad_values() {
    let dir = TempDir::new("strict");
    let cases: [(&str, &str, &str); 4] = [
        (
            "no-orbit.json",
            r#"{"format_version": 1, "scene_source": "x.glb", "clip_index": 0, "playhead_secs": 0.0}"#,
            "orbit",
        ),
        (
            "no-scene.json",
            r#"{"format_version": 1, "orbit": {"yaw": 0.7, "pitch": 0.5}, "clip_index": 0, "playhead_secs": 0.0}"#,
            "scene_source",
        ),
        (
            "negative-playhead.json",
            r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 0.7, "pitch": 0.5}, "clip_index": 0, "playhead_secs": -1.5}"#,
            "playhead_secs",
        ),
        (
            "mistyped-clip.json",
            r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 0.7, "pitch": 0.5}, "clip_index": "zero", "playhead_secs": 0.0}"#,
            "clip_index",
        ),
    ];
    for (name, text, needle) in cases {
        let path = dir.path().join(name);
        write_text(&path, text);
        let error = read_save(&path).expect_err("must Err");
        assert!(error.contains(needle), "{name}: error was: {error}");
    }
}

#[test]
fn read_rejects_nonfinite_orbit_value() {
    // 1e999 overflows f64; serde_json surfaces it as non-finite/null,
    // and read_save's finite check rejects either way (never panics).
    let dir = TempDir::new("overflow");
    let path = dir.path().join("overflow.json");
    write_text(
        &path,
        r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 1e999, "pitch": 0.5}, "clip_index": 0, "playhead_secs": 0.0}"#,
    );

    assert!(read_save(&path).is_err());
}

#[test]
fn read_ignores_unknown_extra_fields() {
    let dir = TempDir::new("extra");
    let path = dir.path().join("extra.json");
    write_text(
        &path,
        r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 0.7, "pitch": 0.5, "distance": 9.9}, "clip_index": 2, "playhead_secs": 3.25, "future_field": true}"#,
    );

    let loaded = read_save(&path).expect("extra fields are ignored in v1");
    assert_eq!(loaded.scene_source, "x.glb");
    assert_eq!(loaded.orbit.yaw, 0.7);
    assert_eq!(loaded.clip_index, 2);
    assert_eq!(loaded.playhead_secs, 3.25);
}

#[test]
fn slot_sanitizer_accepts_only_safe_names() {
    let dir = TempDir::new("sanitize");
    let ok = save_path_for(dir.path(), "slot-1_X").expect("safe slot name");
    assert_eq!(ok, dir.path().join("slot-1_X.json"));

    // Exactly 64 safe chars pass; 65 fail.
    let longest = "a".repeat(dabi_runtime::RUNTIME_SAVE_MAX_SLOT_LEN);
    assert!(save_path_for(dir.path(), &longest).is_ok());
    let too_long = "a".repeat(dabi_runtime::RUNTIME_SAVE_MAX_SLOT_LEN + 1);
    assert!(save_path_for(dir.path(), &too_long).is_err());

    for bad in [
        "",
        ".",
        "..",
        "../evil",
        "a/b",
        "a\\b",
        "a b",
        "a.json",
        "café",
        "-leading-dash-is-ok-but-slash/bad",
    ] {
        assert!(
            save_path_for(dir.path(), bad).is_err(),
            "slot {bad:?} must be rejected"
        );
    }
}

#[test]
fn list_saves_sorts_and_filters() {
    let dir = TempDir::new("list");
    // Missing dir -> empty, no error.
    assert_eq!(
        list_saves(&dir.path().join("does-not-exist")),
        Vec::<String>::new()
    );
    assert_eq!(list_saves(dir.path()), Vec::<String>::new());

    write_text(&dir.path().join("b-slot.json"), "{}");
    write_text(&dir.path().join("a_slot.json"), "{}");
    write_text(&dir.path().join("notes.txt"), "not a save");
    write_text(&dir.path().join("bad name.json"), "{}");
    write_text(&dir.path().join("a_slot.json.123.tmp"), "{}");
    std::fs::create_dir_all(dir.path().join("dir.json")).expect("subdir");
    write_text(&dir.path().join("nested").join("inner.json"), "{}");

    assert_eq!(list_saves(dir.path()), ["a_slot", "b-slot"]);
}

#[test]
fn state_converters_roundtrip_bit_exact() {
    let orbit = OrbitState {
        yaw: -2.75,
        pitch: 1.25,
    };
    let playback = PlaybackState {
        playing: false,
        time: 12.5,
        clip_index: 3,
    };

    let data = save_data_from_state(Path::new("scenes/demo.glb"), &orbit, &playback);
    assert_eq!(data.format_version, RUNTIME_SAVE_FORMAT_VERSION);
    assert_eq!(data.scene_source, "scenes/demo.glb");
    assert_eq!(
        data.orbit,
        RuntimeSaveOrbit {
            yaw: -2.75,
            pitch: 1.25
        }
    );
    assert_eq!(data.clip_index, 3);
    assert_eq!(data.playhead_secs, 12.5);
    assert_eq!(data.playing, playback.playing);

    let mut restored_orbit = OrbitState::default();
    let mut restored_playback = PlaybackState::default();
    apply_save_data(&data, &mut restored_orbit, &mut restored_playback).expect("apply");

    assert_eq!(restored_orbit, orbit);
    assert_eq!(restored_playback.clip_index, playback.clip_index);
    assert_eq!(restored_playback.time, playback.time);
    // `playing` is persisted (additive v1): the saved `false`
    // restores as paused, overriding the fresh state's `true`.
    assert!(!restored_playback.playing);
}

#[test]
fn apply_clamps_pitch_and_wraps_yaw() {
    let mut data = sample_data();
    data.orbit = RuntimeSaveOrbit {
        yaw: 7.0,
        pitch: 9.0,
    };
    let mut orbit = OrbitState::default();
    let mut playback = PlaybackState::default();
    apply_save_data(&data, &mut orbit, &mut playback).expect("apply");

    assert_eq!(orbit.pitch, PITCH_LIMIT);
    let pi = core::f32::consts::PI;
    assert!((-pi..pi).contains(&orbit.yaw), "yaw was {}", orbit.yaw);
    // 7.0 rad wraps by exactly one turn into [-pi, pi).
    let expected = 7.0 - core::f32::consts::TAU;
    assert!((orbit.yaw - expected).abs() < 1e-6);
}

#[test]
fn apply_invalid_data_leaves_state_unchanged() {
    let mut data = sample_data();
    data.orbit.yaw = f32::NAN;
    let orbit_before = OrbitState {
        yaw: 0.25,
        pitch: -0.5,
    };
    let playback_before = PlaybackState {
        playing: false,
        time: 4.0,
        clip_index: 2,
    };
    let mut orbit = orbit_before;
    let mut playback = playback_before;

    assert!(apply_save_data(&data, &mut orbit, &mut playback).is_err());
    assert_eq!(orbit, orbit_before);
    assert_eq!(playback, playback_before);
}

#[test]
fn playing_true_roundtrips_exact_and_is_emitted() {
    let dir = TempDir::new("playing-true");
    let path = save_path_for(dir.path(), "slot").expect("valid slot");
    let mut data = sample_data();
    data.playing = true;

    write_save(&path, &data).expect("write save");

    // The writer always emits the flag (not merely a reader
    // default), and the synced publish leaves no temp file.
    let text = std::fs::read_to_string(&path).expect("read written JSON");
    assert!(text.contains("\"playing\": true"), "written JSON: {text}");
    assert_eq!(read_save(&path).expect("read save"), data);
    assert_eq!(entry_names(dir.path()), ["slot.json"]);
}

#[test]
fn legacy_v1_without_playing_key_loads_as_paused() {
    // A v1 file written before `playing` existed: no key at all.
    let dir = TempDir::new("legacy");
    let path = dir.path().join("legacy.json");
    write_text(
        &path,
        r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 0.7, "pitch": 0.5}, "clip_index": 2, "playhead_secs": 3.25}"#,
    );

    let loaded = read_save(&path).expect("legacy v1 without playing must load");
    assert!(!loaded.playing, "missing playing key defaults to paused");
    assert_eq!(
        loaded,
        RuntimeSaveData::new(
            "x.glb".to_owned(),
            RuntimeSaveOrbit {
                yaw: 0.7,
                pitch: 0.5,
            },
            2,
            3.25,
            false,
        )
    );
}

#[test]
fn read_rejects_wrong_typed_playing() {
    let dir = TempDir::new("bad-playing");
    let path = dir.path().join("bad-playing.json");
    write_text(
        &path,
        r#"{"format_version": 1, "scene_source": "x.glb", "orbit": {"yaw": 0.7, "pitch": 0.5}, "clip_index": 0, "playhead_secs": 0.0, "playing": "yes"}"#,
    );

    let error = read_save(&path).expect_err("non-boolean playing must Err");
    assert!(error.contains("playing"), "error was: {error}");
}

#[test]
fn save_data_from_state_copies_playing_flag() {
    let orbit = OrbitState::default();
    for playing in [true, false] {
        let playback = PlaybackState {
            playing,
            time: 1.5,
            clip_index: 1,
        };
        let data = save_data_from_state(Path::new("scenes/demo.glb"), &orbit, &playback);
        assert_eq!(data.playing, playing);
    }
}

#[test]
fn apply_restores_playing_in_both_directions() {
    // Saved playing=true resumes a paused state; the other playback
    // fields are still applied.
    let mut data = sample_data();
    data.playing = true;
    let mut orbit = OrbitState::default();
    let mut playback = PlaybackState {
        playing: false,
        time: 0.0,
        clip_index: 0,
    };
    apply_save_data(&data, &mut orbit, &mut playback).expect("apply playing=true");
    assert!(playback.playing);
    assert_eq!(playback.clip_index, data.clip_index);
    assert_eq!(playback.time, data.playhead_secs);

    // Saved playing=false pauses a playing state.
    data.playing = false;
    let mut playback = PlaybackState {
        playing: true,
        time: 0.0,
        clip_index: 0,
    };
    apply_save_data(&data, &mut orbit, &mut playback).expect("apply playing=false");
    assert!(!playback.playing);
    assert_eq!(playback.clip_index, data.clip_index);
    assert_eq!(playback.time, data.playhead_secs);
}
