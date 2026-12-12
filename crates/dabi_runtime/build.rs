//! Build-time embedding of an optional cooked `.dabipak` for the
//! Android entry point (`android_main` / `android_initial_scene_with`
//! in `src/lib.rs`).
//!
//! Set `DABI_ANDROID_PAK` to a `.dabipak` path before building
//! `dabi_runtime` for Android and its bytes are copied verbatim to
//! `OUT_DIR/android_pak.bin`, which `src/lib.rs` pulls in with
//! `include_bytes!`. Unset, empty, or unreadable writes an empty
//! blob and the runtime falls back to the embedded Box demo scene.
//! `tools/verify_android_terrain.sh` drives this env var to embed
//! the exported terrain pak into the terrain-test APK.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=DABI_ANDROID_PAK");
    let out_dir = std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR");
    let dest = PathBuf::from(out_dir).join("android_pak.bin");
    let bytes = std::env::var_os("DABI_ANDROID_PAK")
        .filter(|value| !value.is_empty())
        .and_then(|path| std::fs::read(path).ok())
        .unwrap_or_default();
    std::fs::write(&dest, &bytes).unwrap_or_else(|error| {
        panic!(
            "dabi_runtime build: writing {} failed: {error}",
            dest.display()
        )
    });
}
