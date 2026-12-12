#![no_main]
//! Fuzz target: binary glTF (GLB) parser entry point.
//! Ok/Err are both acceptable outcomes; a panic, abort, or sanitizer
//! report on mutated bytes is the finding. See docs/research/import-fuzzing.md.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = dabi_import::import_glb(data);
});
