//! Wasm stub host (ADR-0013): same public API as the desktop mlua
//! host in `host.rs`, no VM behind it. mlua's vendored Luau C++
//! needs a wasm C++ sysroot this toolchain does not have (probed in
//! `docs/research/web-wasm-probe.md` §3), so scripting on web is a
//! documented `UnsupportedPlatform` error — never a silent no-op
//! that pretends a chunk ran.

use dabi_ecs::World;

/// Errors reported by [`ScriptHost`] (wasm stub profile; variant set
/// identical to the desktop host so downstream matches compile on
/// both cfgs).
#[derive(Debug, thiserror::Error)]
pub enum ScriptError {
    /// A chunk failed to load or run — unreachable on the stub
    /// (kept for API parity with the desktop host).
    #[error("{0}")]
    Lua(String),
    /// Host construction failed — unreachable on the stub (kept for
    /// API parity; construction reports `UnsupportedPlatform`).
    #[error("script host setup failed: {0}")]
    HostError(String),
    /// Scripting is unsupported on this target platform.
    #[error("scripting unsupported on this platform: {0}")]
    UnsupportedPlatform(&'static str),
}

/// The one message every entry point reports on wasm.
const WASM_MESSAGE: &str =
    "scripting unsupported on wasm target (mlua C++ sysroot absent, ADR-0013)";

/// Stub host: construction always fails, so no instance can exist
/// through the public API. The methods below mirror the desktop
/// signatures exactly; `run` reports the unsupported-platform error
/// and the world accessors panic with the same message (they cannot
/// fabricate a caller-supplied result type honestly).
pub struct ScriptHost {
    logs: Vec<String>,
}

impl ScriptHost {
    /// Create a host — always fails on wasm with
    /// [`ScriptError::UnsupportedPlatform`].
    ///
    /// # Errors
    /// Always `UnsupportedPlatform(WASM_MESSAGE)` on this target.
    pub fn new() -> Result<Self, ScriptError> {
        Err(ScriptError::UnsupportedPlatform(WASM_MESSAGE))
    }

    /// Run one chunk — always fails on wasm (see [`ScriptHost::new`]).
    ///
    /// # Errors
    /// Always `UnsupportedPlatform(WASM_MESSAGE)` on this target.
    pub fn run(&mut self, _chunk_name: &str, _source: &str) -> Result<(), ScriptError> {
        Err(ScriptError::UnsupportedPlatform(WASM_MESSAGE))
    }

    /// Register a VFS module source. Ignored (never executed:
    /// there is no VM to `require` it, and `run` always fails
    /// first). No state is retained — with no VM there is nothing
    /// a module registry could honestly feed.
    pub fn register_module(&mut self, _name: &str, _source: &str) {}

    /// Set the clock `dabi.time()` would report. Ignored (no VM
    /// ever reads it).
    pub fn set_time(&mut self, _t: f32) {}

    /// Set the input snapshot `dabi.input_*` would read. Ignored
    /// (no VM ever reads it); kept for API parity with the desktop
    /// host.
    pub fn set_input_snapshot(&mut self, _snapshot: crate::InputSnapshot) {}

    /// Drain captured `dabi.log` lines. Always empty on wasm (no
    /// chunk ever runs).
    pub fn take_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.logs)
    }

    /// # Panics
    /// Always panics on wasm: there is no world worker and no honest
    /// value of the caller's result type can be produced. Reachable
    /// only on a manually constructed host, which the public API
    /// forbids (`new` always errs).
    pub fn with_world<R, F>(&self, _f: F) -> R
    where
        F: FnOnce(&World) -> R + Send + 'static,
        R: Send + 'static,
    {
        panic!("{WASM_MESSAGE}")
    }

    /// Mutable counterpart of [`ScriptHost::with_world`].
    ///
    /// # Panics
    /// Always panics on wasm, for the same reason as
    /// [`ScriptHost::with_world`].
    pub fn with_world_mut<R, F>(&self, _f: F) -> R
    where
        F: FnOnce(&mut World) -> R + Send + 'static,
        R: Send + 'static,
    {
        panic!("{WASM_MESSAGE}")
    }
}
