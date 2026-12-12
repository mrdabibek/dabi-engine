//! Skill registry and activation (spec §10.3, in-crate core): a
//! [`SkillManifest`] is plain data — a name, a system-prompt
//! fragment, and an allowed-tool subset — held in a
//! [`SkillRegistry`]; a [`SkillConfig`] (an
//! [`Arc`]-shared registry plus the names to activate, in order)
//! is attached to the generic host loop
//! ([`AiRunner`]) with
//! [`AiRunner::with_skills`] /
//! [`AiRunner::set_skills`],
//! mirroring the opt-in retrieved-context configuration
//! ([`RetrievalConfig`]). This
//! module owns the registry/activation *semantics*; the runner
//! wiring lives in the `runner` module docs ("Skills").
//!
//! # Manifest format
//!
//! A [`SkillManifest`] carries:
//!
//! - `name` — the unique activation key (non-empty, see below;
//!   matched exactly, no normalization);
//! - `description` — human/model-readable metadata (e.g. for the
//!   `skill.inspect` catalog tool). It is **not** injected into a
//!   run's messages;
//! - `system_prompt` — the prompt fragment injected as a system
//!   [`ChatMessage`] when the skill is active (non-empty);
//! - `tools` — the allowed tool names for this skill. **An empty
//!   list means unrestricted**: the skill allows every tool in the
//!   runner's catalog. A non-empty list allows exactly those tools
//!   (intersected with the catalog at activation time);
//! - `version` — an opaque host-managed string. v1 never parses it
//!   and performs no compatibility check at activation.
//!
//! Manifests and the registry derive serde, so a host may persist
//! or transport them as data — but deserialization bypasses
//! [`SkillRegistry::register`] validation (the same caveat as
//! [`ToolCatalog`]); a host that accepts
//! manifests from any untrusted source must route them through
//! `register` against its catalog before activating them.
//!
//! # Registration (fail fast, against a catalog)
//!
//! [`SkillRegistry::register`] validates, in this order, before
//! storing anything (a failure registers nothing):
//!
//! 1. `name` must be non-empty (empty or whitespace-only is
//!    [`SkillError::EmptyName`]);
//! 2. `system_prompt` must be non-empty (empty or whitespace-only
//!    is [`SkillError::EmptySystemPrompt`]);
//! 3. `name` must not already be registered
//!    ([`SkillError::DuplicateSkill`]);
//! 4. every entry of `tools` must name a tool in the supplied
//!    catalog — the first unknown entry, in manifest order, is
//!    [`SkillError::UnknownTool`] naming both the skill and the
//!    tool.
//!
//! Validating the tool subset at registration (fail fast against
//! the catalog the host passes in) means a typo'd tool name is a
//! build-time [`SkillError`] for the host, never a silently
//! smaller tool offer at run time. Registration-time is the only
//! subset validation: activation intersects the union of active
//! skills' tools with the *runner's* catalog, so a registry built
//! against a different catalog degrades to a smaller offered set
//! rather than failing a run (see the runner docs).
//!
//! # Activation semantics
//!
//! A host builds a registry mutably, then shares it behind an
//! [`Arc`] in a [`SkillConfig`] (the registry has no interior
//! mutability: once shared it is immutable for the config's
//! lifetime). Activation happens **once per run**, at run start,
//! before the first provider round (and before the runner's
//! budget/cancellation gates — skill resolution is run-start
//! validation, see the runner docs):
//!
//! - Active names resolve in activation order
//!   ([`SkillRegistry::resolve_active`]). The first missing name
//!   fails the run with
//!   [`ProtocolError::UnknownSkill`]
//!   **before any provider call** — a typo'd skill silently not
//!   applying is worse than a loud failure. Duplicate entries in
//!   the active list activate once (first occurrence wins).
//! - Each resolved skill's `system_prompt` is appended as a
//!   system message at the front of the request, in activation
//!   order, ahead of the host's own messages. The messages then
//!   persist in the (mutated) request for later rounds like any
//!   other message; they are never re-inserted, so a continuation
//!   round carries exactly one copy per skill.
//! - Ordering against retrieved context is total:
//!   `[skill prompts…, retrieved context?, host messages…]`.
//!   Retrieved context inserts after the skill messages when
//!   skills are active, and at position 0 — bit-identical to the
//!   pre-skills behaviour — when they are not (see the runner
//!   docs).
//! - Tool filtering: when skills are active, every round's
//!   offered tools are the intersection of the runner catalog
//!   with the union of the active skills' `tools` (any active
//!   skill with an empty `tools` list makes the union
//!   unrestricted). The filter is also *enforced* at the runner's
//!   validation layer — a proposed call to an in-catalog tool
//!   outside the union aborts the run with
//!   [`ProtocolError::ToolNotAllowedBySkills`]
//!   before staging, approval, or execution (the catalog check
//!   still runs first, so a tool unknown to the catalog at all
//!   remains `UnknownTool`). Offering fewer tools alone would not
//!   enforce anything: catalog validation is against the full
//!   catalog, not the offered list.
//! - With no [`SkillConfig`], an empty registry, or an empty
//!   active list, activation is a no-op: requests are identical
//!   to a skills-less run.
//!
//! # Determinism
//!
//! The registry is a `BTreeMap`, so [`SkillRegistry::list`] is
//! sorted by skill name regardless of registration order; only
//! activation order ([`SkillConfig::active`]) affects injection
//! order, and the allowed-tool union is a `BTreeSet`.
//!
//! # Non-goals (follow-up slices)
//!
//! No marketplace/discovery/installation, no on-disk skill format
//! or loader, no host/skill-host process, and no MCP transport
//! (the broader spec §10.3 surface and the coverage goal of
//! 72 specialists / skill host / MCP are **not** this slice). No
//! built-in skills ship in v1: an empty registry is the default
//! and activation with one is a no-op. Manifests are data the
//! *host* constructs and registers; nothing here loads skill
//! code or prompts from disk or network.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{ChatMessage, ChatRole, ProtocolError, ToolCatalog};

/// Build/registration failures for a [`SkillRegistry`]. These are
/// host build-time errors (raised while a host assembles its
/// registry), distinct from run-time [`ProtocolError`] failures:
/// an unknown *active* skill at run start is
/// [`ProtocolError::UnknownSkill`], and a proposed tool outside
/// the active skills' subset is
/// [`ProtocolError::ToolNotAllowedBySkills`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SkillError {
    /// The manifest's `name` is empty or whitespace-only.
    #[error("empty skill name")]
    EmptyName,
    /// The manifest's `system_prompt` is empty or whitespace-only.
    /// The payload is the skill's `name`.
    #[error("empty system prompt for skill: {0}")]
    EmptySystemPrompt(String),
    /// A skill with this name is already registered. The payload
    /// is the duplicate `name`.
    #[error("duplicate skill: {0}")]
    DuplicateSkill(String),
    /// The manifest lists a tool that is not in the catalog the
    /// registration was validated against.
    #[error("skill {skill:?} lists unknown tool: {tool}")]
    UnknownTool {
        /// Name of the skill being registered.
        skill: String,
        /// The first listed tool (in manifest order) that the
        /// catalog does not contain.
        tool: String,
    },
}

/// One skill as plain data (see the module docs for the field
/// semantics). Construct one and
/// [`register`](SkillRegistry::register) it against the host's
/// catalog; there is no shipped built-in skill in v1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillManifest {
    /// Unique activation key; matched exactly (no normalization).
    pub name: String,
    /// Human/model-readable description (metadata only — never
    /// injected into a run's messages).
    pub description: String,
    /// System-prompt fragment injected as a system
    /// [`ChatMessage`] when this skill is active.
    pub system_prompt: String,
    /// Allowed tool names; **empty means unrestricted** (every
    /// catalog tool is allowed). Each entry must exist in the
    /// catalog passed to [`SkillRegistry::register`].
    pub tools: Vec<String>,
    /// Opaque version string, never interpreted in v1 (no
    /// compatibility check at activation).
    pub version: String,
}

impl SkillManifest {
    /// This skill's `system_prompt` as a system [`ChatMessage`] —
    /// the message activation prepends to a run (mirrors
    /// [`RetrievalContext::to_chat_message`](crate::RetrievalContext::to_chat_message)).
    #[must_use]
    pub fn to_chat_message(&self) -> ChatMessage {
        ChatMessage {
            role: ChatRole::System,
            content: self.system_prompt.clone(),
        }
    }
}

/// Registered skills keyed by name. Backed by a `BTreeMap`, so
/// iteration (and therefore [`SkillRegistry::list`]) is sorted by
/// skill name — deterministic across runs and hosts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRegistry {
    skills: BTreeMap<String, SkillManifest>,
}

impl SkillRegistry {
    /// An empty registry (activation over it is a no-op).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `manifest`, validated against `catalog` (see the
    /// module docs for the exact checks and their order). On
    /// failure nothing is registered and the previously stored
    /// manifest for a duplicate name is left untouched.
    pub fn register(
        &mut self,
        manifest: SkillManifest,
        catalog: &ToolCatalog,
    ) -> Result<(), SkillError> {
        if manifest.name.trim().is_empty() {
            return Err(SkillError::EmptyName);
        }
        if manifest.system_prompt.trim().is_empty() {
            return Err(SkillError::EmptySystemPrompt(manifest.name.clone()));
        }
        if self.skills.contains_key(&manifest.name) {
            return Err(SkillError::DuplicateSkill(manifest.name.clone()));
        }
        for tool in &manifest.tools {
            if catalog.get(tool).is_none() {
                return Err(SkillError::UnknownTool {
                    skill: manifest.name.clone(),
                    tool: tool.clone(),
                });
            }
        }
        self.skills.insert(manifest.name.clone(), manifest);
        Ok(())
    }

    /// The manifest registered as `name`, if any.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&SkillManifest> {
        self.skills.get(name)
    }

    /// All manifests, sorted by name (the `BTreeMap` iteration
    /// order), regardless of registration order.
    #[must_use]
    pub fn list(&self) -> Vec<&SkillManifest> {
        self.skills.values().collect()
    }

    /// Remove the skill registered as `name`; returns whether one
    /// was present.
    pub fn unregister(&mut self, name: &str) -> bool {
        self.skills.remove(name).is_some()
    }

    /// Number of registered skills.
    #[must_use]
    pub fn len(&self) -> usize {
        self.skills.len()
    }

    /// Whether no skills are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// Resolve `active` names to manifests **in activation
    /// order** (not sorted order): duplicate entries activate
    /// once (first occurrence wins). The first name that is not
    /// registered fails with
    /// [`ProtocolError::UnknownSkill`] — the runner surfaces this
    /// before any provider call. An empty `active` resolves to an
    /// empty vec (a no-op activation).
    pub fn resolve_active(&self, active: &[String]) -> Result<Vec<&SkillManifest>, ProtocolError> {
        let mut resolved: Vec<&SkillManifest> = Vec::new();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for name in active {
            if !seen.insert(name.as_str()) {
                continue;
            }
            match self.skills.get(name) {
                Some(manifest) => resolved.push(manifest),
                None => return Err(ProtocolError::UnknownSkill(name.clone())),
            }
        }
        Ok(resolved)
    }
}

/// Opt-in skill configuration for an
/// [`AiRunner`](crate::runner::AiRunner): the shared
/// [`SkillRegistry`] and the skill names to activate, in order,
/// at the start of every run. Shared via [`Arc`] so one registry
/// can back several runners — the same sharing pattern as
/// [`RetrievalConfig`](crate::runner::RetrievalConfig) — and the
/// registry is plain `Send + Sync` data, so a runner carrying a
/// skill config keeps its `Send`/`Sync` bounds.
///
/// Construction is infallible and does not validate `active`
/// against the registry: resolution happens at run start
/// ([`SkillRegistry::resolve_active`]), where an unknown name
/// fails the run before any provider call. Activation and
/// tool-filtering semantics are documented in the module docs
/// and the `runner` module docs ("Skills").
#[derive(Clone, Debug)]
pub struct SkillConfig {
    /// The shared registry active names resolve against.
    pub registry: Arc<SkillRegistry>,
    /// Skill names to activate, in activation order (duplicates
    /// activate once — first occurrence wins).
    pub active: Vec<String>,
}

impl SkillConfig {
    /// A skill configuration activating `active` (in order) from
    /// `registry`. Names are not validated here; an unknown name
    /// fails the run at activation (see the type docs).
    #[must_use]
    pub fn new(registry: Arc<SkillRegistry>, active: Vec<String>) -> Self {
        Self { registry, active }
    }
}

/// The allowed-tool union of `manifests`: `None` when the union
/// is unrestricted — no manifests at all, or any manifest with an
/// empty `tools` list ("empty means all") — otherwise `Some` set
/// of the listed tool names. The runner intersects this set with
/// its catalog when offering tools and gates proposals against
/// it, so names absent from the runner's catalog simply never
/// appear in offers (and can never be proposed validly).
pub(crate) fn allowed_tool_names(manifests: &[&SkillManifest]) -> Option<BTreeSet<String>> {
    if manifests.is_empty() {
        return None;
    }
    let mut allowed: BTreeSet<String> = BTreeSet::new();
    for manifest in manifests {
        if manifest.tools.is_empty() {
            return None;
        }
        allowed.extend(manifest.tools.iter().cloned());
    }
    Some(allowed)
}
