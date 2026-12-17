//! Dabi Engine plugin host contract (Tier 3): manifest + capability model,
//! pure host bookkeeping, and a feature-gated sandboxed Wasm backend.
//!
//! Status: implements the ADR-0016 plugin ABI slice behind the off-by-default
//! `wasm` Cargo feature (Wasmtime pinned `=51.0.1`). ADR-0016 itself remains
//! PROPOSED; default builds contain zero Wasmtime code and the crate still
//! compiles with only the manifest/capability/bookkeeping contract.
//!
//! # Feature flags
//!
//! - default (`[]`): manifest parsing/validation ([`PluginManifest`],
//!   [`PluginCapability`]), typed [`PluginError`], pure [`HostState`]
//!   bookkeeping and caps. No external runtime dependency.
//! - `wasm`: adds the Wasmtime-backed host (`PluginHost`, `LoadedPlugin`,
//!   `PluginTickReport`) plus `env.log` / `env.get_tick` / `env.emit_command`
//!   imports, fuel and memory bounds. Never enable this feature in wasm32
//!   builds (Wasmtime's `runtime` feature does not support executing guests
//!   when compiled to wasm32) or minimal profiles.
//!
//! # Plugin ABI v1
//!
//! ## Host imports (the complete allowlist; no WASI, no component model)
//!
//! | Import | Signature | Behaviour |
//! |---|---|---|
//! | `env.log` | `(level: i32, ptr: i32, len: i32) -> ()` | Needs capability `log`. Level must be `0..=4` (else trap). Reads `len` bytes from guest `memory[ptr..ptr+len]` (out-of-bounds traps). UTF-8 is decoded lossy, text is capped at [`MAX_LOG_BYTES`] bytes and at most [`MAX_LOGS_PER_TICK`] entries are kept per tick. Without the capability the call is a no-op and increments `denied_calls`. |
//! | `env.get_tick` | `() -> i64` | Always available (redundant with the `on_tick` argument); returns the current tick index. |
//! | `env.emit_command` | `(ptr: i32, len: i32) -> i32` | Needs capability `commands`. Reads strict UTF-8 from guest `memory[ptr..ptr+len]` (out-of-bounds traps). Returns `0` queued, `-1` capability denied (no memory read, increments `denied_calls`), `-2` invalid UTF-8, `-3` more than [`MAX_COMMANDS_PER_TICK`] commands this tick. |
//!
//! Any other import (any `wasi_snapshot_preview1` function, unknown module, or
//! unknown `env` name) is rejected at instantiation with
//! [`PluginError::ImportDenied`] before the guest runs. Unknown module fields
//! of non-function kind are rejected the same way; function signature
//! mismatches surface as [`PluginError::Instantiate`].
//!
//! ## Guest exports
//!
//! - `memory` (required): linear memory; initial pages times page size must
//!   fit inside `memory_limit_bytes` or instantiation fails with
//!   [`PluginError::MemoryLimit`].
//! - `on_tick` (required): `(tick: i64) -> ()`.
//! - `on_load` (optional): `() -> ()`; called once before the first tick with
//!   a fresh per-call fuel budget. Its logs/commands/denials are delivered
//!   with the first [`TickOutput`] (or first report from `run_ticks`).
//!
//! ## Lifecycle and outputs
//!
//! `PluginHost::new` builds an engine with fuel consumption enabled and
//! copy-on-write memory initialization disabled (so data-segment
//! initialization burns identical fuel across platforms, per ADR-0016).
//! `PluginHost::instantiate(manifest, wasm_bytes)` validates the manifest,
//! compiles the module, checks the import/export contract, applies
//! `StoreLimits` (memory size = `memory_limit_bytes`, 1 instance, 4 tables,
//! 1 memory, 1024 table elements), and instantiates. A module `start` section
//! (if any) runs during instantiation under the same `fuel_limit` budget; its
//! logs/commands are discarded because outputs are tick-scoped.
//!
//! Each `tick()` resets fuel to `manifest.fuel_limit` before `on_tick` (and
//! before the one-time `on_load`), increments the tick counter after success,
//! and drains commands/logs/denied calls into [`TickOutput`]. Fuel is a
//! deterministic bound: running out returns [`PluginError::FuelExhausted`].
//! Memory growth past `memory_limit_bytes` makes Wasm `memory.grow` return
//! `-1` to the guest (the host never traps on growth) and the host-observed
//! memory size stays at or below the limit.
//!
//! Any trap, fuel exhaustion, or host-call error poisons the instance
//! ([`PluginError::Poisoned`] on every later call): a trapped store is never
//! reused for accounting (ADR-0016).
//!
//! ## Boundary and non-goals for v1
//!
//! Commands are opaque journal candidates: this crate does not execute them
//! or touch the World. Wiring them into a `dabi_commands` transaction is the
//! editor/runtime integration's responsibility. There is no host state read
//! beyond the tick, no filesystem/network/GPU host function, no WASI linker,
//! no component model, no async, no threads, and no epoch interruption (fuel
//! alone is the deterministic bound). `state_read` / `state_write`
//! capabilities are reserved names that currently grant nothing.

#![forbid(unsafe_code)]

mod error;
mod host;
mod manifest;

pub use error::PluginError;
pub use host::{
    EMIT_COMMAND_DENIED, EMIT_COMMAND_INVALID_UTF8, EMIT_COMMAND_OK, EMIT_COMMAND_QUEUE_FULL,
    HostState, MAX_COMMANDS_PER_TICK, MAX_LOG_BYTES, MAX_LOGS_PER_TICK, PluginLog, TickOutput,
};
pub use manifest::{PluginCapability, PluginManifest};

#[cfg(feature = "wasm")]
mod wasm;

#[cfg(feature = "wasm")]
pub use wasm::{LoadedPlugin, PluginHost, PluginTickReport};
