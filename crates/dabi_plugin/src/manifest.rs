//! Plugin manifest v1: identity, declared capabilities and resource budgets.

use serde::Deserialize;

use crate::error::PluginError;

/// Capability vocabulary of the v1 manifest.
///
/// v1 host imports map to capabilities as follows:
///
/// - [`PluginCapability::Log`] gates `env.log`.
/// - [`PluginCapability::Commands`] gates `env.emit_command`.
/// - [`PluginCapability::StateRead`] and [`PluginCapability::StateWrite`] are
///   reserved names: they parse and validate, but v1 exposes no host import
///   for them (no silent grant — they currently grant nothing). `env.get_tick`
///   needs no capability because it only echoes the tick argument the host
///   already passes to `on_tick`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PluginCapability {
    /// Allow `env.log(level, ptr, len)`.
    Log,
    /// Reserved for a future snapshot read import (no v1 host function).
    StateRead,
    /// Reserved for a future journaled state write import (no v1 host function).
    StateWrite,
    /// Allow `env.emit_command(ptr, len)`; commands are journal candidates only.
    Commands,
}

impl PluginCapability {
    /// Every capability name accepted in a v1 manifest, in declaration order.
    pub const ALL: [Self; 4] = [Self::Log, Self::StateRead, Self::StateWrite, Self::Commands];

    /// Canonical manifest string for this capability.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Log => "log",
            Self::StateRead => "state_read",
            Self::StateWrite => "state_write",
            Self::Commands => "commands",
        }
    }

    /// Parse a manifest capability string; unknown strings return `None`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "log" => Some(Self::Log),
            "state_read" => Some(Self::StateRead),
            "state_write" => Some(Self::StateWrite),
            "commands" => Some(Self::Commands),
            _ => None,
        }
    }
}

/// v1 plugin manifest (JSON schema is exactly these five fields; unknown
/// fields are rejected).
///
/// Validation rules (enforced by [`PluginManifest::parse`] and again by
/// [`PluginManifest::validate`] before instantiation):
///
/// - `name`: non-empty, bytes restricted to `[a-z0-9_-]`.
/// - `version`: non-empty semver-ish `MAJOR.MINOR.PATCH` (ASCII digits), with
///   an optional non-empty `-`/`+` suffix of ASCII alphanumerics, `.`, `-`,
///   `+`.
/// - `capabilities`: every entry must be one of [`PluginCapability::ALL`]'s
///   string forms; duplicates are collapsed keeping first occurrence.
/// - `fuel_limit`: non-zero per-call fuel budget (wasm instructions consume
///   fuel; the guest traps with [`PluginError::FuelExhausted`] when it runs
///   out).
/// - `memory_limit_bytes`: non-zero linear-memory ceiling in bytes (enforced
///   by Wasmtime's `StoreLimits`; wasm pages are 64 KiB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginManifest {
    /// Plugin identifier (`[a-z0-9_-]+`).
    pub name: String,
    /// Plugin version (`MAJOR.MINOR.PATCH` plus optional suffix).
    pub version: String,
    /// Declared capabilities; nothing is granted unless listed here.
    pub capabilities: Vec<PluginCapability>,
    /// Per-call fuel budget (also bounding the module `start` function at
    /// instantiation).
    pub fuel_limit: u64,
    /// Linear-memory ceiling in bytes, applied via `StoreLimits` to both
    /// initial memory allocation and every `memory.grow`.
    pub memory_limit_bytes: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    name: String,
    version: String,
    capabilities: Vec<String>,
    fuel_limit: u64,
    memory_limit_bytes: u64,
}

impl PluginManifest {
    /// Parse and validate a v1 manifest from JSON.
    pub fn parse(json: &str) -> Result<Self, PluginError> {
        let raw: RawManifest =
            serde_json::from_str(json).map_err(|err| PluginError::Manifest(err.to_string()))?;
        let mut capabilities = Vec::with_capacity(raw.capabilities.len());
        for name in raw.capabilities {
            let Some(capability) = PluginCapability::parse(&name) else {
                return Err(PluginError::UnknownCapability(name));
            };
            if !capabilities.contains(&capability) {
                capabilities.push(capability);
            }
        }
        let manifest = Self {
            name: raw.name,
            version: raw.version,
            capabilities,
            fuel_limit: raw.fuel_limit,
            memory_limit_bytes: raw.memory_limit_bytes,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate the manifest fields (callable on manually constructed values).
    pub fn validate(&self) -> Result<(), PluginError> {
        if self.name.is_empty()
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        {
            return Err(PluginError::Manifest(format!(
                "name `{}` must be non-empty [a-z0-9_-]",
                self.name
            )));
        }
        if !is_semver_ish(&self.version) {
            return Err(PluginError::Manifest(format!(
                "version `{}` must look like MAJOR.MINOR.PATCH with optional suffix",
                self.version
            )));
        }
        if self.fuel_limit == 0 {
            return Err(PluginError::Manifest(
                "fuel_limit must be greater than zero".to_owned(),
            ));
        }
        if self.memory_limit_bytes == 0 {
            return Err(PluginError::Manifest(
                "memory_limit_bytes must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }

    /// Whether the manifest explicitly declares `capability`.
    #[must_use]
    pub fn has_capability(&self, capability: PluginCapability) -> bool {
        self.capabilities.contains(&capability)
    }
}

fn is_semver_ish(version: &str) -> bool {
    if version.is_empty() || !version.is_ascii() {
        return false;
    }
    let (core, suffix) = match version.find(['-', '+']) {
        Some(index) => (&version[..index], Some(&version[index + 1..])),
        None => (version, None),
    };
    if let Some(suffix) = suffix
        && (suffix.is_empty()
            || !suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+')))
    {
        return false;
    }
    let mut parts = core.split('.');
    let (Some(major), Some(minor), Some(patch), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    [major, minor, patch]
        .iter()
        .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}
