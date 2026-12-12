//! Dabi import worker library (Tier 6 app support crate).
//!
//! The worker binary (`main` role is documented in `src/main.rs`) has two
//! roles:
//!
//! 1. One-shot Blender conversion CLI (default mode of the binary):
//!    `<input> <output.glb>` via a user-installed Blender headless
//!    (ADR-0007). That logic lives in the binary crate root.
//! 2. `--serve` NDJSON inspect loop (this library, [`serve`]): reads
//!    newline-delimited JSON import jobs from a buffered reader and writes
//!    one JSON result line per job to a writer, dispatching through
//!    `dabi_import` exactly like `dabi_cli`'s `run_inspect`. This is the
//!    background-job shape the editor consumes so interactive import work
//!    stays off the editor's responsiveness path.
//!
//! The library intentionally exposes only the serve loop; the Blender
//! conversion path stays binary-only (it is a process orchestration
//! concern, and its unit tests live in `main.rs`).

#![forbid(unsafe_code)]

pub mod serve;
