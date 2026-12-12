#![no_main]
//! Fuzz target: FBX parser entry point (ufbx safe wrappers only).
//! Ok/Err are both acceptable outcomes; a panic, abort, or sanitizer
//! report on mutated bytes is the finding. See docs/research/import-fuzzing.md.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = dabi_import::import_fbx(data);
});
