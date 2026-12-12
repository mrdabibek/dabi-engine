#![no_main]
//! Fuzz target: Wavefront OBJ parser entry point.
//! `import_obj` takes `&str`, so arbitrary fuzzer bytes are lossily
//! decoded as UTF-8 inside the target (never in the parser itself).
//! Ok/Err are both acceptable outcomes; a panic, abort, or sanitizer
//! report on mutated bytes is the finding. See docs/research/import-fuzzing.md.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let _ = dabi_import::import_obj(&text, None);
});
