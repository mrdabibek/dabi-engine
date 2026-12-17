//! Typed errors for the plugin host contract and the feature-gated Wasm backend.

use thiserror::Error;

/// Everything that can go wrong parsing a manifest, loading a plugin or
/// running guest code.
#[derive(Debug, Error)]
pub enum PluginError {
    /// The manifest JSON is malformed or a field failed validation.
    #[error("invalid plugin manifest: {0}")]
    Manifest(String),
    /// A capability string in the manifest is not part of the v1 vocabulary.
    #[error("unknown plugin capability `{0}`")]
    UnknownCapability(String),
    /// The guest ran out of its per-call fuel budget (deterministic trap).
    #[error("plugin fuel budget exhausted")]
    FuelExhausted,
    /// The guest's initial linear memory or a growth request exceeds the
    /// manifest's memory budget.
    #[error("plugin memory limit exceeded: {0}")]
    MemoryLimit(String),
    /// The guest trapped (explicit `unreachable`, out-of-bounds host-call
    /// arguments, stack overflow, or a host-function error).
    #[error("plugin trapped: {0}")]
    Trap(String),
    /// The module imports something outside the v1 host allowlist (`env.log`,
    /// `env.get_tick`, `env.emit_command`). WASI and all other imports are
    /// rejected before instantiation.
    #[error("plugin import denied (not in the v1 host allowlist): {0}")]
    ImportDenied(String),
    /// Compiling the Wasm bytes or creating the engine/store/linker failed.
    #[error("plugin instantiation failed: {0}")]
    Instantiate(String),
    /// The guest bytes failed Wasm validation/compilation.
    #[error("plugin compilation failed: {0}")]
    Compile(String),
    /// A required export (`memory`, `on_tick`) is missing, or an export has the
    /// wrong kind/signature.
    #[error("plugin export missing or invalid: {0}")]
    Export(String),
    /// A previous call trapped or exhausted fuel; the store is discarded and
    /// this instance cannot be reused (ADR-0016 fuel-accounting rule).
    #[error("plugin instance trapped earlier and cannot be reused")]
    Poisoned,
}
