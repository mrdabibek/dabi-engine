//! Integration tests for save-on-exit finalization
//! ([`dabi_runtime::finalize_save`] + [`dabi_runtime::SaveOnExit`]):
//! the headless seam of the desktop `--save-slot` wiring. The
//! windowed loop itself cannot run headless (no GUI launch in
//! tests), so these tests seed the shared snapshot cell directly
//! — exactly the state the draw closure leaves behind — and pin
//! the post-loop publish semantics in unique temp directories,
//! cleaned up on drop.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dabi_runtime::{
    OrbitState, PlaybackState, RuntimeSaveData, RuntimeSaveOrbit, SaveOnExit, apply_save_data,
    finalize_save, list_saves, read_save, save_data_from_state, save_path_for, write_save,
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
/// drop (including panic unwind). Mirrors `tests/save_slots.rs`.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dabi-runtime-save-on-exit-{}-{tag}-{unique}",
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

fn seeded_cell(data: RuntimeSaveData) -> Arc<Mutex<Option<RuntimeSaveData>>> {
    Arc::new(Mutex::new(Some(data)))
}

fn empty_cell() -> Arc<Mutex<Option<RuntimeSaveData>>> {
    Arc::new(Mutex::new(None))
}

fn config(dir: &Path, slot: &str) -> SaveOnExit {
    SaveOnExit {
        slot_dir: dir.to_path_buf(),
        slot: slot.to_owned(),
    }
}

#[test]
fn seeded_cell_finalize_writes_file_reading_back_equal() {
    let dir = TempDir::new("seeded");
    let cell = seeded_cell(sample_data());

    finalize_save(&cell, &config(dir.path(), "slot-1")).expect("finalize seeded cell");

    let path = save_path_for(dir.path(), "slot-1").expect("valid slot");
    assert_eq!(read_save(&path).expect("read back"), sample_data());
    assert_eq!(list_saves(dir.path()), ["slot-1"]);
}

#[test]
fn empty_cell_finalize_is_ok_noop_without_file() {
    let dir = TempDir::new("empty");
    // The slot dir itself need not exist: an empty snapshot (loop
    // exited before the first presented frame) creates nothing.
    let slot_dir = dir.path().join("saves");

    finalize_save(&empty_cell(), &config(&slot_dir, "slot-1")).expect("empty cell is Ok");

    assert!(!slot_dir.exists(), "no directory must be created");
    assert_eq!(list_saves(dir.path()), Vec::<String>::new());
}

#[test]
fn invalid_slot_finalize_err_without_file() {
    let dir = TempDir::new("invalid-slot");
    for bad in ["../evil", "a/b", "bad name", ""] {
        let cell = seeded_cell(sample_data());
        let error =
            finalize_save(&cell, &config(dir.path(), bad)).expect_err("invalid slot must Err");
        assert!(
            error.contains("invalid save slot"),
            "slot {bad:?}: error was: {error}"
        );
    }
    // Nothing was written or created for any rejected slot.
    assert_eq!(list_saves(dir.path()), Vec::<String>::new());
    assert!(!dir.path().join("evil.json").exists());
}

#[test]
fn invalid_slot_errs_even_with_empty_cell() {
    // Pinned ordering: slot validation happens before the
    // empty-cell no-op, so a bad save config is never silent.
    let dir = TempDir::new("invalid-empty");
    let error = finalize_save(&empty_cell(), &config(dir.path(), "../evil"))
        .expect_err("invalid slot must Err even when empty");
    assert!(error.contains("invalid save slot"), "error was: {error}");
    assert_eq!(list_saves(dir.path()), Vec::<String>::new());
}

#[test]
fn state_to_cell_to_finalize_roundtrip_equal() {
    let dir = TempDir::new("roundtrip");
    let orbit = OrbitState {
        yaw: -2.75,
        pitch: 1.25,
    };
    let playback = PlaybackState {
        playing: false,
        time: 12.5,
        clip_index: 3,
    };
    // The exact construction the draw closure performs per frame.
    let data = save_data_from_state(Path::new("scenes/demo.glb"), &orbit, &playback);
    let cell = seeded_cell(data.clone());

    finalize_save(&cell, &config(dir.path(), "hero")).expect("finalize roundtrip");

    let path = save_path_for(dir.path(), "hero").expect("valid slot");
    let loaded = read_save(&path).expect("read back");
    assert_eq!(loaded, data);

    // And the published payload still restores the live state.
    let mut restored_orbit = OrbitState::default();
    let mut restored_playback = PlaybackState::default();
    apply_save_data(&loaded, &mut restored_orbit, &mut restored_playback).expect("apply");
    assert_eq!(restored_orbit, orbit);
    assert_eq!(restored_playback.clip_index, playback.clip_index);
    assert_eq!(restored_playback.time, playback.time);
}

#[test]
fn finalize_takes_snapshot_second_call_is_noop() {
    let dir = TempDir::new("take");
    let cell = seeded_cell(sample_data());
    let cfg = config(dir.path(), "slot");

    finalize_save(&cell, &cfg).expect("first finalize");
    // The snapshot was taken: the cell is empty now.
    assert!(cell.lock().expect("cell lock").is_none());

    // Prove the second call writes nothing: replace the published
    // file with different valid content, finalize again, and the
    // replacement must survive untouched.
    let path = save_path_for(dir.path(), "slot").expect("valid slot");
    let mut replacement = sample_data();
    replacement.clip_index = 9;
    replacement.playhead_secs = 0.25;
    write_save(&path, &replacement).expect("overwrite fixture");

    finalize_save(&cell, &cfg).expect("second finalize is an Ok no-op");
    assert_eq!(read_save(&path).expect("read back"), replacement);
}

#[test]
fn invalid_snapshot_finalize_err_without_file() {
    let dir = TempDir::new("invalid-data");
    let mut data = sample_data();
    data.playhead_secs = f32::NAN;
    let cell = seeded_cell(data);

    let error = finalize_save(&cell, &config(dir.path(), "slot"))
        .expect_err("non-finite snapshot must Err");
    assert!(error.contains("finite"), "error was: {error}");
    assert_eq!(list_saves(dir.path()), Vec::<String>::new());
}

#[test]
fn poisoned_cell_finalize_recovers_and_writes() {
    let dir = TempDir::new("poisoned");
    let cell = seeded_cell(sample_data());
    // Poison the mutex: panic while holding the lock (a thread, so
    // the test runner survives; its panic output is harness noise).
    let poison_cell = Arc::clone(&cell);
    let handle = std::thread::spawn(move || {
        let _guard = poison_cell.lock().expect("lock before poison");
        panic!("intentional poison for finalize_save recovery test");
    });
    assert!(handle.join().is_err(), "poisoning thread must panic");

    finalize_save(&cell, &config(dir.path(), "slot")).expect("finalize recovers poison");

    let path = save_path_for(dir.path(), "slot").expect("valid slot");
    assert_eq!(read_save(&path).expect("read back"), sample_data());
}
