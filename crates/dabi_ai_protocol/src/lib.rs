//! Dabi Engine AI protocol contracts (Tier 2): permissioned AI tool
//! specs, a default tool catalog, and a proposal/approval state
//! machine built over the `dabi_commands` transaction contracts
//! (spec §10.1–§10.5, implemented as a foundation slice).
//!
//! # Scope of this slice (honest limits)
//!
//! This crate is **contracts and pure state-machine logic only**:
//!
//! - Provider networking is **feature-gated**: the default build
//!   ships only the [`AiProvider`] trait contract. With the
//!   `provider-ureq` feature, `OpenAiCompatibleProvider` (spec
//!   §10.1/§10.6, Phase 7) POSTs to an OpenAI-compatible
//!   `/chat/completions` endpoint (cloud or local such as Ollama via
//!   its OpenAI-compatible `/v1`) and emits
//!   [`AiEvent::ToolProposed`] for each returned tool call; see the
//!   `provider` module docs for its honest v1 limits (single round,
//!   no streaming, no retries). A deterministic stub provider exists
//!   only as an explicitly-labeled test double inside
//!   `tests/protocol.rs`.
//! - No tool execution engine: [`ToolProposal`] models the
//!   propose → stage → approve → execute bookkeeping of spec §10.5,
//!   but nothing here runs a tool, computes a diff, or commits a
//!   `dabi_commands::CommandJournal` transaction. The host executes
//!   approved tools and reports the outcome back through
//!   [`ToolProposal::mark_executed`]/[`ToolProposal::mark_failed`].
//!   The generic multi-turn host loop ([`AiRunner`], `runner`
//!   module) drives a provider ⇄ [`ToolExecutor`] pair under
//!   [`ApprovalPolicy`]/[`RunnerLimits`] gates; it computes no
//!   plans/diffs itself (staging is bookkeeping only there) and
//!   editor wiring is a later slice.
//! - No editor UI, no provider streaming transport: [`AiEvent`] is
//!   the event vocabulary a future transport would carry; this
//!   slice defines the types only. The one transport shipped here
//!   is the `mcp` module: a synchronous, newline-delimited MCP
//!   stdio bridge over [`default_catalog`] + [`ToolExecutor`]
//!   (see its docs for the negotiated protocol version, the error
//!   mapping, and the executor-as-enforcement-point contract); it
//!   applies no approval policy itself.
//! - Local keyword retrieval (the `retrieval` module): a std-only
//!   `BM25`-lite index over `PROGRESS.md`, `docs/adr/*.md`,
//!   `docs/research/*.md`, and symbol-ish lines of
//!   `crates/*/src/**/*.rs`, returning ranked snippets as
//!   [`RetrievalContext`]. **No embeddings** and no semantic
//!   search — exact lowercase tokens only. A host may either push
//!   [`RetrievalContext::to_chat_message`] onto
//!   [`AiRunRequest::messages`] itself, or opt in to runner-side
//!   injection ([`RetrievalConfig`], off by default): the runner
//!   then inserts the context for the latest user message as a
//!   system message at the start of the first provider round's
//!   request, at most once per run (see the `runner` module docs).
//! - Skill registry and activation (the `skills` module, spec
//!   §10.3 in-crate core): a [`SkillManifest`] is plain data (a
//!   name, a system-prompt fragment, an allowed-tool subset)
//!   validated at registration against a [`ToolCatalog`] and held
//!   in a [`SkillRegistry`]; a [`SkillConfig`] attached to
//!   [`AiRunner`] (off by default) prepends the active skills'
//!   system prompts once per run and filters offered/enforced
//!   tools to their allowed union. **No marketplace, install, or
//!   host/skill-host process in this slice** — those are
//!   follow-up slices (see the `skills` module docs).
//! - Catalog input/output schemas are hand-authored and minimal
//!   (object with `properties` + `required` per spec §10.4). They are
//!   real JSON Schemas a host can display and validate against later;
//!   they are not generated from reflection/command registries yet
//!   (that generation is a later slice, see spec §10.4).
//!
//! # Risk and permission model (spec §10.4/§10.5)
//!
//! Every tool carries a [`ToolRisk`] (ordered by
//! [`ToolRisk::severity`]) and a [`PermissionRequirement`] saying what
//! consent the host must hold before the tool may run. The default
//! risk→permission mapping is [`PermissionRequirement::required_for`]:
//! read-only tools need a read scope, staging needs stage consent,
//! local mutation needs mutation consent, and local execution,
//! remote/paid, and irreversible actions need explicit per-proposal
//! approval. [`PermissionRequirement::journal_permission`] bridges
//! this to the `dabi_commands` [`Permission`] used at commit time:
//! only mutation/explicit-approval tools may execute under
//! [`Permission::Write`]; everything else runs read-only.
//!
//! # Default catalog risk choices (spec §10.4 representative tools)
//!
//! - The ten read-only tools are [`ToolRisk::ReadOnly`].
//! - The five stage-only tools are [`ToolRisk::StageOnly`]: they
//!   produce a plan/patch against a base revision without mutating
//!   the project.
//! - Policy-controlled tools are assigned per actual effect:
//!   `transaction.preview` is [`ToolRisk::StageOnly`] (it computes a
//!   prospective diff against a base revision — the staging step of
//!   spec §10.5 — and mutates nothing), `transaction.apply` and
//!   `transaction.undo` are [`ToolRisk::LocalMutation`],
//!   `test.run`/`pie.run`/`build.export` are
//!   [`ToolRisk::LocalExecution`] (they run code/builds locally),
//!   and no default tool is remote/paid or irreversible.
//!
//! See [`default_catalog`] for the full 21-tool list and
//! `tests/protocol.rs` for the asserted name/risk/permission table.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, json};
use thiserror::Error;

/// Re-exported from `dabi_commands`: commit-time permission. Distinct
/// from [`PermissionRequirement`], which describes the consent an AI
/// tool needs before it may run at all.
pub use dabi_commands::Permission;
/// Re-exported from `dabi_commands`: the journal revision a
/// [`ToolProposal`] is staged against (stale-plan check, spec §10.5).
pub use dabi_commands::WorldRevision;

/// Identifier of one AI run, allocated sequentially by
/// [`AiSession::new_run`] starting at `1`.
///
/// `AiRunId(0)` is reserved and never issued by [`AiSession`]
/// (wrapping skips `0`); it exists as the [`Default`] sentinel.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct AiRunId(
    /// The raw sequential counter value.
    pub u64,
);

/// How dangerous a tool is, ordered by severity (spec §10.4:
/// "Distinguish local inspection, staged writes, local reversible
/// mutations, local code execution, remote/paid/irreversible
/// actions").
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ToolRisk {
    /// Inspects the project/scene/assets; mutates nothing.
    #[default]
    ReadOnly,
    /// Computes a plan, patch, or prospective diff against a base
    /// revision; mutates nothing until separately approved/applied.
    StageOnly,
    /// Mutates local project state reversibly (e.g. applying or
    /// undoing a committed transaction).
    LocalMutation,
    /// Runs local code or builds (tests, PIE, export).
    LocalExecution,
    /// Reaches the network, spends money, or both (paid generation,
    /// publishing, dependency installation).
    RemoteOrPaid,
    /// Cannot be undone (deletion of unbacked-up data, irreversible
    /// external actions).
    Irreversible,
}

impl ToolRisk {
    /// Severity rank, monotonic with declaration order:
    /// `ReadOnly`=0, `StageOnly`=1, `LocalMutation`=2,
    /// `LocalExecution`=3, `RemoteOrPaid`=4, `Irreversible`=5.
    #[must_use]
    pub const fn severity(self) -> u8 {
        match self {
            Self::ReadOnly => 0,
            Self::StageOnly => 1,
            Self::LocalMutation => 2,
            Self::LocalExecution => 3,
            Self::RemoteOrPaid => 4,
            Self::Irreversible => 5,
        }
    }
}

/// Consent the host must hold before a tool may run. This is the
/// AI-facing permission vocabulary; see
/// [`PermissionRequirement::journal_permission`] for the mapping to
/// the commit-time `dabi_commands` [`Permission`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PermissionRequirement {
    /// No consent needed (tools individually classified trivial;
    /// unused by the default risk mapping).
    #[default]
    None_,
    /// May run automatically within a configured read scope
    /// (spec §10.5: "Read-only actions may be automatically permitted
    /// within configured scope").
    ReadOnlyScope,
    /// Task-scoped consent to stage plans/patches (not to mutate).
    StageConsent,
    /// Task-scoped consent to mutate local state reversibly.
    MutationConsent,
    /// Distinct, per-proposal explicit approval by the user.
    ExplicitApproval,
}

impl PermissionRequirement {
    /// Default risk→permission mapping (documented policy):
    ///
    /// - [`ToolRisk::ReadOnly`] → [`PermissionRequirement::ReadOnlyScope`]
    /// - [`ToolRisk::StageOnly`] → [`PermissionRequirement::StageConsent`]
    /// - [`ToolRisk::LocalMutation`] → [`PermissionRequirement::MutationConsent`]
    /// - [`ToolRisk::LocalExecution`] → [`PermissionRequirement::ExplicitApproval`]
    ///   (running model-proposed tests/PIE/builds is code execution;
    ///   spec §10.5 lists untrusted script execution among the actions
    ///   requiring distinct approval)
    /// - [`ToolRisk::RemoteOrPaid`] → [`PermissionRequirement::ExplicitApproval`]
    /// - [`ToolRisk::Irreversible`] → [`PermissionRequirement::ExplicitApproval`]
    ///
    /// Individual tools may declare a stronger requirement than this
    /// default; hosts must never weaken below it for a given risk.
    #[must_use]
    pub const fn required_for(risk: ToolRisk) -> Self {
        match risk {
            ToolRisk::ReadOnly => Self::ReadOnlyScope,
            ToolRisk::StageOnly => Self::StageConsent,
            ToolRisk::LocalMutation => Self::MutationConsent,
            ToolRisk::LocalExecution | ToolRisk::RemoteOrPaid | ToolRisk::Irreversible => {
                Self::ExplicitApproval
            }
        }
    }

    /// The `dabi_commands` commit-time [`Permission`] this consent
    /// corresponds to: only [`PermissionRequirement::MutationConsent`]
    /// and [`PermissionRequirement::ExplicitApproval`] authorize
    /// mutation ([`Permission::Write`]); read/stage consent executes
    /// under [`Permission::ReadOnly`] (staging computes a plan, it
    /// does not commit).
    #[must_use]
    pub const fn journal_permission(self) -> Permission {
        match self {
            Self::None_ | Self::ReadOnlyScope | Self::StageConsent => Permission::ReadOnly,
            Self::MutationConsent | Self::ExplicitApproval => Permission::Write,
        }
    }
}

/// One AI tool as exposed to a model (spec §10.4: explicit
/// input/output JSON schemas, risk class, permission).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Dotted tool name, e.g. `scene.inspect` (see
    /// [`is_valid_tool_name`]).
    pub name: String,
    /// Human/model-readable description of what the tool does.
    pub description: String,
    /// JSON Schema for the tool arguments (a JSON object schema).
    pub input_schema: Value,
    /// JSON Schema for the tool result output.
    pub output_schema: Value,
    /// Risk class of invoking this tool.
    pub risk: ToolRisk,
    /// Consent required before this tool may run.
    pub required_permission: PermissionRequirement,
}

/// One model-proposed invocation of a tool. `arguments` must be a
/// JSON object (enforced by [`ToolCatalog::validate_call`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Host- or model-assigned call identifier, echoed back in the
    /// [`ToolResult`] and used to match results to proposals.
    pub id: String,
    /// Dotted tool name; must match a registered [`ToolSpec::name`].
    pub tool: String,
    /// Tool arguments as a JSON object.
    pub arguments: Value,
}

/// Outcome of executing one [`ToolCall`], reported by the host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    /// [`ToolCall::id`] this result answers.
    pub call_id: String,
    /// Whether the tool succeeded.
    pub ok: bool,
    /// Tool output (schema: the tool's `output_schema`).
    pub output: Value,
    /// Human-readable failure detail when `ok` is false.
    pub error: Option<String>,
}

/// What a provider/model can do (capability negotiation, spec §10.1).
/// The four boolean flags are independent capability dimensions, not
/// a redundant encoding of one another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct ProviderCapabilities {
    /// Whether the provider can stream partial responses/events.
    pub streaming: bool,
    /// Whether the provider can emit structured tool calls.
    pub tool_calling: bool,
    /// Whether the provider supports structured/JSON-schema output.
    pub structured_output: bool,
    /// Whether the provider accepts image input.
    pub vision: bool,
    /// Maximum context window in tokens (`0` = unknown/unbounded).
    pub max_context_tokens: u32,
}

/// User-chosen provider/model endpoint configuration. `local_only`
/// forbids any silent fallback from a local endpoint to the cloud
/// (spec §10.1: "No silent fallback from local-only to cloud").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Provider identifier, e.g. `openai` or `ollama`.
    pub provider_id: String,
    /// Model name within the provider.
    pub model: String,
    /// Endpoint base URL chosen by the user.
    pub endpoint: String,
    /// When true, requests must never leave this machine.
    pub local_only: bool,
}

/// Token/cost accounting for one run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageReport {
    /// Prompt tokens consumed.
    pub prompt_tokens: u64,
    /// Completion tokens generated.
    pub completion_tokens: u64,
    /// Number of tool calls made during the run.
    pub tool_calls: u32,
    /// Estimated cost in USD, when the provider reports pricing.
    pub estimated_cost_usd: Option<f64>,
}

/// Events a provider/host emits during a run, in order. Serialized
/// with an internal `type` tag (the variant name).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum AiEvent {
    /// A run has started.
    RunStarted {
        /// Run that started.
        run: AiRunId,
    },
    /// The model proposed a tool call (not yet staged/approved).
    ToolProposed {
        /// The proposed call.
        call: ToolCall,
    },
    /// A proposed call was staged against a base revision.
    ToolStaged {
        /// [`ToolCall::id`] of the staged call.
        call_id: String,
    },
    /// A staged/proposed call was approved for execution.
    ToolApproved {
        /// [`ToolCall::id`] of the approved call.
        call_id: String,
    },
    /// A call was rejected; it will not execute or mutate state.
    ToolRejected {
        /// [`ToolCall::id`] of the rejected call.
        call_id: String,
    },
    /// A call finished executing; `result.ok` says whether it worked.
    ToolExecuted {
        /// The execution result.
        result: ToolResult,
    },
    /// The run finished with its final usage accounting.
    RunFinished {
        /// Run that finished.
        run: AiRunId,
        /// Final usage for the run.
        usage: UsageReport,
    },
}

/// Cloneable cancellation flag shared between the host and a running
/// provider: cloning shares the same underlying flag, so cancelling
/// through any clone is visible to all others. `Send + Sync` (an
/// `Arc<AtomicBool>`), so a token can cross threads; providers are
/// expected to poll [`CancellationToken::is_cancelled`] between
/// steps and stop promptly instead of producing further events.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
}

impl CancellationToken {
    /// A fresh, not-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Idempotent; visible to every clone.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested through any clone.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

/// Errors of the AI protocol contracts: catalog registration/call
/// validation, proposal state-machine transitions, and (added by the
/// provider slice) transport-level provider failures — cancellation,
/// non-2xx HTTP responses, and network/malformed-response errors.
/// This enum is not frozen: provider adapters extend it as their
/// transports require.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtocolError {
    /// A call or lookup named a tool that is not registered.
    #[error("unknown tool: {0}")]
    UnknownTool(String),
    /// A run's active-skill list named a skill that is not in the
    /// configured [`SkillRegistry`]. Raised at run start, before
    /// any provider call (see the `skills` module docs).
    #[error("unknown skill: {0}")]
    UnknownSkill(String),
    /// A provider proposed a tool that is registered in the
    /// catalog but outside the union of the active skills'
    /// allowed tools. Raised by [`AiRunner`] at its validation
    /// layer, before staging/approval/execution (see the
    /// `skills` module docs).
    #[error("tool not allowed by active skills: {0}")]
    ToolNotAllowedBySkills(String),
    /// Registration used a name that is already registered.
    #[error("duplicate tool: {0}")]
    DuplicateTool(String),
    /// Tool name does not match the dotted naming rule
    /// (`^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$`), or is empty.
    #[error("invalid tool name: {0:?}")]
    InvalidToolName(String),
    /// Tool arguments are not a JSON object, or (host-side) do not
    /// satisfy the tool's input schema. The payload is a
    /// human-readable reason.
    #[error("invalid arguments: {0}")]
    InvalidArguments(String),
    /// Serialized arguments exceed the configured size limit.
    #[error("tool call too large: {bytes} bytes exceeds limit of {limit} bytes")]
    ToolCallTooLarge {
        /// Actual serialized argument size in bytes.
        bytes: usize,
        /// Configured maximum in bytes.
        limit: usize,
    },
    /// A proposal state transition that the state machine forbids.
    /// `from`/`to` are [`ProposalState::name`] strings.
    #[error("invalid transition: {from} -> {to}")]
    InvalidTransition {
        /// State the proposal was in.
        from: &'static str,
        /// State the rejected transition targeted.
        to: &'static str,
    },
    /// A [`ToolResult`] whose `call_id` does not match the proposal's
    /// call.
    #[error("call id mismatch")]
    CallIdMismatch,
    /// Cancellation was requested through the run's
    /// [`CancellationToken`] before the provider produced its result.
    /// Checked before the HTTP round-trip and again after it returns;
    /// a cancelled run emits no events.
    #[error("run cancelled")]
    Cancelled,
    /// The provider endpoint answered with a non-2xx HTTP status.
    /// `body` is the response body text truncated to 8192 bytes; it
    /// is empty when the HTTP client was configured to surface status
    /// codes as errors (so no response body is available).
    #[error("provider HTTP error {status}: {body}")]
    ProviderHttp {
        /// HTTP status code returned by the provider endpoint.
        status: u16,
        /// Response body text, capped at 8192 bytes (see variant docs).
        body: String,
    },
    /// Transport-level provider failure: a network error, a timeout,
    /// or a 2xx response whose body was not the expected JSON shape
    /// (`malformed response: ...`). The string is human-readable
    /// detail and never contains credentials.
    #[error("provider transport error: {0}")]
    ProviderTransport(String),
}

/// Whether `name` is a valid dotted tool name:
/// `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$` — at least two
/// dot-separated segments, each starting with a lowercase ASCII
/// letter followed by lowercase ASCII letters, digits, or
/// underscores. E.g. `scene.inspect` is valid; `Scene`, `a..b`,
/// `.a.b`, `a.`, `a_b`, and the empty string are not.
#[must_use]
pub fn is_valid_tool_name(name: &str) -> bool {
    fn valid_segment(segment: &str) -> bool {
        let mut bytes = segment.bytes();
        match bytes.next() {
            Some(first) if first.is_ascii_lowercase() => {}
            _ => return false,
        }
        bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    }

    let mut segments = 0_usize;
    for segment in name.split('.') {
        segments += 1;
        if !valid_segment(segment) {
            return false;
        }
    }
    segments >= 2
}

/// Default maximum serialized tool-argument size: 64 KiB.
pub const DEFAULT_MAX_ARGS_BYTES: usize = 64 * 1024;

/// Size limits applied to tool calls by
/// [`ToolCatalog::validate_call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallLimits {
    /// Maximum size of the serialized arguments JSON object, in
    /// bytes.
    pub max_args_bytes: usize,
}

impl Default for CallLimits {
    fn default() -> Self {
        Self {
            max_args_bytes: DEFAULT_MAX_ARGS_BYTES,
        }
    }
}

/// Registered tool specs keyed by name. Backed by a `BTreeMap`, so
/// iteration (and therefore [`ToolCatalog::list`]) is sorted by tool
/// name — deterministic across runs and hosts, which matters when
/// the catalog is sent to a model as its tool list.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCatalog {
    specs: BTreeMap<String, ToolSpec>,
}

impl ToolCatalog {
    /// An empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `spec`. Fails with
    /// [`ProtocolError::InvalidToolName`] when `spec.name` is empty
    /// or not a valid dotted name (see [`is_valid_tool_name`]), and
    /// with [`ProtocolError::DuplicateTool`] when the name is already
    /// registered. Failures register nothing.
    pub fn register(&mut self, spec: ToolSpec) -> Result<(), ProtocolError> {
        if !is_valid_tool_name(&spec.name) {
            return Err(ProtocolError::InvalidToolName(spec.name.clone()));
        }
        if self.specs.contains_key(&spec.name) {
            return Err(ProtocolError::DuplicateTool(spec.name.clone()));
        }
        self.specs.insert(spec.name.clone(), spec);
        Ok(())
    }

    /// The spec registered as `name`, if any.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ToolSpec> {
        self.specs.get(name)
    }

    /// All specs, sorted by name (the `BTreeMap` iteration order).
    #[must_use]
    pub fn list(&self) -> Vec<&ToolSpec> {
        self.specs.values().collect()
    }

    /// Number of registered tools.
    #[must_use]
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Whether no tools are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Validate a model-proposed `call` against this catalog and
    /// `limits`, in this order:
    ///
    /// 1. `call.tool` must be registered, else
    ///    [`ProtocolError::UnknownTool`].
    /// 2. `call.arguments` must be a JSON object (not an array or
    ///    scalar), else [`ProtocolError::InvalidArguments`].
    /// 3. The serialized arguments must fit
    ///    `limits.max_args_bytes`, else
    ///    [`ProtocolError::ToolCallTooLarge`].
    ///
    /// Note: validating argument *properties* against the tool's
    /// `input_schema` is deliberately not done here — this slice has
    /// no JSON-Schema validator dependency. The host/provider
    /// validates properties against `ToolSpec::input_schema` before
    /// staging; this fn enforces the catalog/shape/size contract.
    pub fn validate_call(&self, call: &ToolCall, limits: &CallLimits) -> Result<(), ProtocolError> {
        if !self.specs.contains_key(&call.tool) {
            return Err(ProtocolError::UnknownTool(call.tool.clone()));
        }
        if !call.arguments.is_object() {
            return Err(ProtocolError::InvalidArguments(
                "tool arguments must be a JSON object".to_owned(),
            ));
        }
        let bytes = serde_json::to_vec(&call.arguments)
            .map_err(|err| ProtocolError::InvalidArguments(err.to_string()))?
            .len();
        if bytes > limits.max_args_bytes {
            return Err(ProtocolError::ToolCallTooLarge {
                bytes,
                limit: limits.max_args_bytes,
            });
        }
        Ok(())
    }
}

/// Build a minimal object JSON Schema with the given `properties`
/// value and `required` property names.
fn object_schema(properties: &Value, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

fn str_prop() -> Value {
    json!({ "type": "string" })
}

fn int_prop() -> Value {
    json!({ "type": "integer" })
}

fn num_prop() -> Value {
    json!({ "type": "number" })
}

fn bool_prop() -> Value {
    json!({ "type": "boolean" })
}

fn str_array_prop() -> Value {
    json!({ "type": "array", "items": { "type": "string" } })
}

fn any_array_prop() -> Value {
    json!({ "type": "array", "items": { "type": "object" } })
}

fn obj_prop() -> Value {
    json!({ "type": "object" })
}

/// Assemble a spec, deriving the default permission for its risk
/// (see [`PermissionRequirement::required_for`]).
fn spec(
    name: &str,
    description: &str,
    risk: ToolRisk,
    input_schema: Value,
    output_schema: Value,
) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: description.to_owned(),
        input_schema,
        output_schema,
        risk,
        required_permission: PermissionRequirement::required_for(risk),
    }
}

/// The spec §10.4 read-only tools (10), split by subject so each
/// builder stays reviewable. Schemas are hand-authored and minimal:
/// a real object schema per tool, refined by adapters when the
/// corresponding inspection features land.
fn read_only_specs() -> Vec<ToolSpec> {
    project_scene_asset_read_only_specs()
        .into_iter()
        .chain(diagnostics_read_only_specs())
        .collect()
}

fn project_scene_asset_read_only_specs() -> Vec<ToolSpec> {
    vec![
        spec(
            "project.describe",
            "Describe the open project (name, settings keys, roots).",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "include_settings": bool_prop() }), &[]),
            object_schema(
                &json!({ "name": str_prop(), "settings_keys": str_array_prop() }),
                &["name"],
            ),
        ),
        spec(
            "project.search",
            "Search project files/text for a query string.",
            ToolRisk::ReadOnly,
            object_schema(
                &json!({
                    "query": str_prop(),
                    "scope": str_prop(),
                    "max_results": int_prop(),
                }),
                &["query"],
            ),
            object_schema(
                &json!({
                    "matches": {
                        "type": "array",
                        "items": object_schema(&
                            json!({
                                "path": str_prop(),
                                "line": int_prop(),
                                "snippet": str_prop(),
                            }),
                            &["path", "line", "snippet"],
                        ),
                    }
                }),
                &["matches"],
            ),
        ),
        spec(
            "scene.inspect",
            "Inspect entities/components in the current scene.",
            ToolRisk::ReadOnly,
            object_schema(
                &json!({ "entity_id": str_prop(), "include_children": bool_prop() }),
                &[],
            ),
            object_schema(
                &json!({
                    "entities": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "id": str_prop(), "name": str_prop() }),
                            &["id", "name"],
                        ),
                    }
                }),
                &["entities"],
            ),
        ),
        spec(
            "asset.inspect",
            "Inspect one asset's metadata (kind, path, dependencies).",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "asset_id": str_prop() }), &["asset_id"]),
            object_schema(
                &json!({
                    "asset_id": str_prop(),
                    "kind": str_prop(),
                    "path": str_prop(),
                }),
                &["asset_id", "kind"],
            ),
        ),
        spec(
            "schema.describe",
            "Describe a named component/type schema and its fields.",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "schema": str_prop() }), &["schema"]),
            object_schema(
                &json!({ "name": str_prop(), "fields": str_array_prop() }),
                &["name", "fields"],
            ),
        ),
    ]
}

fn diagnostics_read_only_specs() -> Vec<ToolSpec> {
    vec![
        spec(
            "script.diagnose",
            "Run diagnostics for one script file.",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "path": str_prop() }), &["path"]),
            object_schema(
                &json!({
                    "diagnostics": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "message": str_prop(), "severity": str_prop() }),
                            &["message", "severity"],
                        ),
                    }
                }),
                &["diagnostics"],
            ),
        ),
        spec(
            "logs.query",
            "Query recent engine/editor logs.",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "level": str_prop(), "limit": int_prop() }), &[]),
            object_schema(
                &json!({
                    "entries": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "level": str_prop(), "message": str_prop() }),
                            &["level", "message"],
                        ),
                    }
                }),
                &["entries"],
            ),
        ),
        spec(
            "profiler.read",
            "Read measured profiler samples/metrics.",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "metric": str_prop(), "seconds": num_prop() }), &[]),
            object_schema(
                &json!({
                    "samples": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "name": str_prop(), "value": num_prop() }),
                            &["name", "value"],
                        ),
                    }
                }),
                &["samples"],
            ),
        ),
        spec(
            "docs.search",
            "Search bundled engine/API documentation.",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "query": str_prop() }), &["query"]),
            object_schema(
                &json!({
                    "results": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "title": str_prop(), "path": str_prop() }),
                            &["title", "path"],
                        ),
                    }
                }),
                &["results"],
            ),
        ),
        spec(
            "skill.inspect",
            "Inspect one named AI skill (prompt/tools/scopes).",
            ToolRisk::ReadOnly,
            object_schema(&json!({ "skill": str_prop() }), &["skill"]),
            object_schema(
                &json!({ "name": str_prop(), "description": str_prop() }),
                &["name", "description"],
            ),
        ),
    ]
}

/// The spec §10.4 stage-only tools (5): each produces a plan/patch
/// against a base revision and mutates nothing.
fn stage_only_specs() -> Vec<ToolSpec> {
    vec![
        spec(
            "scene.plan",
            "Plan scene operations against a base revision (no mutation).",
            ToolRisk::StageOnly,
            object_schema(
                &json!({ "operations": any_array_prop(), "description": str_prop() }),
                &["operations"],
            ),
            object_schema(
                &json!({ "plan_id": str_prop(), "base_revision": int_prop() }),
                &["plan_id", "base_revision"],
            ),
        ),
        spec(
            "material.plan",
            "Plan a material change against a base revision (no mutation).",
            ToolRisk::StageOnly,
            object_schema(
                &json!({ "material": str_prop(), "parameters": obj_prop() }),
                &["material"],
            ),
            object_schema(
                &json!({ "plan_id": str_prop(), "base_revision": int_prop() }),
                &["plan_id", "base_revision"],
            ),
        ),
        spec(
            "script.stage_patch",
            "Stage a script patch for review (does not write the file).",
            ToolRisk::StageOnly,
            object_schema(
                &json!({ "path": str_prop(), "patch": str_prop() }),
                &["path", "patch"],
            ),
            object_schema(
                &json!({ "plan_id": str_prop(), "base_revision": int_prop() }),
                &["plan_id", "base_revision"],
            ),
        ),
        spec(
            "asset.plan_import",
            "Plan importing an asset (no files written yet).",
            ToolRisk::StageOnly,
            object_schema(
                &json!({ "source": str_prop(), "target": str_prop() }),
                &["source", "target"],
            ),
            object_schema(
                &json!({ "plan_id": str_prop(), "base_revision": int_prop() }),
                &["plan_id", "base_revision"],
            ),
        ),
        spec(
            "build.plan",
            "Plan a build profile (steps only, nothing runs yet).",
            ToolRisk::StageOnly,
            object_schema(&json!({ "profile": str_prop() }), &["profile"]),
            object_schema(
                &json!({ "plan_id": str_prop(), "steps": str_array_prop() }),
                &["plan_id", "steps"],
            ),
        ),
    ]
}

/// The spec §10.4 policy-controlled tools (6), with risk assigned by
/// actual effect (see the crate docs): `transaction.preview` =
/// [`ToolRisk::StageOnly`] (computes a prospective diff, mutates
/// nothing), `transaction.apply`/`transaction.undo` =
/// [`ToolRisk::LocalMutation`], `test.run`/`pie.run`/`build.export` =
/// [`ToolRisk::LocalExecution`] (each runs code or a build locally;
/// export is classed as execution because producing the artifact
/// requires running the build, even though the artifact itself is a
/// local file).
fn policy_controlled_specs() -> Vec<ToolSpec> {
    vec![
        spec(
            "transaction.preview",
            "Compute the prospective diff of a staged transaction (no mutation).",
            ToolRisk::StageOnly,
            object_schema(&json!({ "operations": any_array_prop() }), &["operations"]),
            object_schema(
                &json!({ "diff": obj_prop(), "base_revision": int_prop() }),
                &["diff", "base_revision"],
            ),
        ),
        spec(
            "transaction.apply",
            "Apply a staged transaction to the project (atomic commit).",
            ToolRisk::LocalMutation,
            object_schema(
                &json!({ "plan_id": str_prop(), "base_revision": int_prop() }),
                &["plan_id", "base_revision"],
            ),
            object_schema(&json!({ "revision": int_prop() }), &["revision"]),
        ),
        spec(
            "transaction.undo",
            "Undo the most recent transaction with the given label.",
            ToolRisk::LocalMutation,
            object_schema(&json!({ "label": str_prop() }), &["label"]),
            object_schema(&json!({ "revision": int_prop() }), &["revision"]),
        ),
        spec(
            "test.run",
            "Run project tests, optionally filtered (local execution).",
            ToolRisk::LocalExecution,
            object_schema(&json!({ "filter": str_prop() }), &[]),
            object_schema(
                &json!({
                    "passed": int_prop(),
                    "failed": int_prop(),
                    "failures": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "message": str_prop() }),
                            &["message"],
                        ),
                    }
                }),
                &["passed", "failed"],
            ),
        ),
        spec(
            "pie.run",
            "Enter play-in-editor for a scene (local execution).",
            ToolRisk::LocalExecution,
            object_schema(&json!({ "scene": str_prop() }), &["scene"]),
            object_schema(
                &json!({
                    "entered": bool_prop(),
                    "diagnostics": {
                        "type": "array",
                        "items": object_schema(&
                            json!({ "message": str_prop() }),
                            &["message"],
                        ),
                    }
                }),
                &["entered", "diagnostics"],
            ),
        ),
        spec(
            "build.export",
            "Build and export an artifact for a profile (local execution).",
            ToolRisk::LocalExecution,
            object_schema(
                &json!({ "profile": str_prop(), "output": str_prop() }),
                &["profile", "output"],
            ),
            object_schema(&json!({ "path": str_prop() }), &["path"]),
        ),
    ]
}

/// The spec §10.4 representative catalog: 21 tools (10 read-only,
/// 5 stage-only, 6 policy-controlled) with hand-authored minimal
/// JSON Schemas and the risk choices documented in the crate docs.
/// Registration order here does not matter — the catalog is a
/// `BTreeMap`, so [`ToolCatalog::list`] is sorted by name regardless.
///
/// # Panics
///
/// Panics if a built-in spec fails registration: a programming
/// error in the static catalog above (pinned by
/// `tests/protocol.rs`), never reachable from user input.
#[must_use]
pub fn default_catalog() -> ToolCatalog {
    let mut catalog = ToolCatalog::new();
    for tool_spec in read_only_specs()
        .into_iter()
        .chain(stage_only_specs())
        .chain(policy_controlled_specs())
    {
        // Built-in specs are static literals above, validated by the
        // tests in `tests/protocol.rs` (count, names, risks); a
        // failure here is a programming error, not user input.
        catalog
            .register(tool_spec)
            .expect("static built-in catalog specs must register");
    }
    catalog
}

/// Lifecycle state of one [`ToolProposal`] (spec §10.5 pipeline:
/// propose → stage → approve → commit/execute, with reject/fail
/// exits that mutate nothing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProposalState {
    /// The model proposed the call; nothing staged yet.
    #[default]
    Proposed,
    /// Staged against `base_revision` (plan/diff computed).
    Staged,
    /// Approved for execution under the host's consent policy.
    Approved,
    /// Rejected by the user/policy; terminal, mutates nothing.
    Rejected,
    /// Executed and reported via [`ToolProposal::mark_executed`];
    /// terminal.
    Executed,
    /// Execution/reporting failed; see `ToolProposal::failure`;
    /// terminal.
    Failed,
}

impl ProposalState {
    /// Stable string name used in [`ProtocolError::InvalidTransition`]
    /// and host UI/logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Proposed => "Proposed",
            Self::Staged => "Staged",
            Self::Approved => "Approved",
            Self::Rejected => "Rejected",
            Self::Executed => "Executed",
            Self::Failed => "Failed",
        }
    }

    /// Whether no further transitions are allowed from this state
    /// (`Rejected`/`Executed`/`Failed` are terminal).
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Rejected | Self::Executed | Self::Failed)
    }
}

// serde's `serialize_with` contract calls this with `&field`.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn serialize_world_revision<S>(revision: &WorldRevision, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_u64(revision.0)
}

fn deserialize_world_revision<'de, D>(deserializer: D) -> Result<WorldRevision, D::Error>
where
    D: Deserializer<'de>,
{
    u64::deserialize(deserializer).map(WorldRevision)
}

/// One model-proposed tool call being staged/approved/executed under
/// the spec §10.5 transaction protocol. Pure bookkeeping: this type
/// never executes anything itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolProposal {
    /// The proposed call.
    pub call: ToolCall,
    /// Risk copied from the tool's [`ToolSpec::risk`] at proposal
    /// time (so later catalog changes cannot reclassify an in-flight
    /// proposal).
    pub risk: ToolRisk,
    /// Journal revision this proposal was staged against. Applying
    /// it after the journal revision moved on must be refused by the
    /// host (stale-plan rule, spec §10.5). Serialized as a bare `u64`
    /// because `dabi_commands::WorldRevision` has no serde derive.
    #[serde(
        serialize_with = "serialize_world_revision",
        deserialize_with = "deserialize_world_revision"
    )]
    pub base_revision: WorldRevision,
    /// Current lifecycle state.
    pub state: ProposalState,
    /// Run that created this proposal.
    pub created_run: AiRunId,
    /// Failure detail recorded by [`ToolProposal::mark_failed`].
    pub failure: Option<String>,
}

/// Which risks the host may approve automatically without asking the
/// user per proposal (spec §10.5: read-only may be auto-permitted
/// within scope; staging consent is host-configurable). Risks above
/// [`ToolRisk::StageOnly`] are **never** auto-approved, regardless of
/// these flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalPolicy {
    /// Auto-approve [`ToolRisk::ReadOnly`] proposals.
    pub auto_approve_read_only: bool,
    /// Auto-approve [`ToolRisk::StageOnly`] proposals.
    pub auto_approve_stage: bool,
}

impl Default for ApprovalPolicy {
    /// `{ auto_approve_read_only: true, auto_approve_stage: false }`:
    /// read-only auto-approval on (spec §10.5 default), staging asks.
    fn default() -> Self {
        Self {
            auto_approve_read_only: true,
            auto_approve_stage: false,
        }
    }
}

impl ToolProposal {
    /// Create a proposal in [`ProposalState::Proposed`], taking the
    /// risk from `spec`. Precondition (host-enforced via
    /// [`ToolCatalog::validate_call`]): `call.tool` names `spec` and
    /// the arguments are a size-bounded JSON object — staging/expiry
    /// checks are the host's next pipeline steps (spec §10.5).
    #[must_use]
    pub fn new(
        call: ToolCall,
        spec: &ToolSpec,
        base_revision: WorldRevision,
        run: AiRunId,
    ) -> Self {
        Self {
            call,
            risk: spec.risk,
            base_revision,
            state: ProposalState::Proposed,
            created_run: run,
            failure: None,
        }
    }

    /// Move to `to` when the current state is in `allowed`, else
    /// [`ProtocolError::InvalidTransition`] with no state change.
    fn transition(
        &mut self,
        allowed: &[ProposalState],
        to: ProposalState,
    ) -> Result<(), ProtocolError> {
        if allowed.contains(&self.state) {
            self.state = to;
            Ok(())
        } else {
            Err(ProtocolError::InvalidTransition {
                from: self.state.name(),
                to: to.name(),
            })
        }
    }

    /// `Proposed` → [`ProposalState::Staged`]: the exact operations
    /// are staged against `base_revision` for diff/approval.
    pub fn stage(&mut self) -> Result<(), ProtocolError> {
        self.transition(&[ProposalState::Proposed], ProposalState::Staged)
    }

    /// Explicit (human) approval: `Proposed`/`Staged` →
    /// [`ProposalState::Approved`], for **any** risk.
    ///
    /// This is the user pressing approve on a specific proposal, so
    /// it is always allowed from a non-terminal pre-execution state
    /// and deliberately does not consult `policy` — the policy gates
    /// the *automatic* path ([`ToolProposal::auto_approve`]), never
    /// the explicit human decision. The parameter is part of the API
    /// so call sites pass the policy in force (audit/future
    /// deny-rules) without a signature change.
    pub fn approve(&mut self, policy: &ApprovalPolicy) -> Result<(), ProtocolError> {
        let _ = policy;
        self.transition(
            &[ProposalState::Proposed, ProposalState::Staged],
            ProposalState::Approved,
        )
    }

    /// Whether `policy` auto-allows this proposal: read-only when
    /// `policy.auto_approve_read_only`, stage-only when
    /// `policy.auto_approve_stage`, and **never** any higher risk.
    /// Pure predicate — the host calls
    /// [`ToolProposal::approve`] when this returns `true`, and asks
    /// the user otherwise.
    #[must_use]
    pub fn auto_approve(&self, policy: &ApprovalPolicy) -> bool {
        match self.risk {
            ToolRisk::ReadOnly => policy.auto_approve_read_only,
            ToolRisk::StageOnly => policy.auto_approve_stage,
            ToolRisk::LocalMutation
            | ToolRisk::LocalExecution
            | ToolRisk::RemoteOrPaid
            | ToolRisk::Irreversible => false,
        }
    }

    /// `Proposed`/`Staged`/`Approved` → [`ProposalState::Rejected`].
    /// A rejected proposal mutates nothing (spec §10.5).
    pub fn reject(&mut self) -> Result<(), ProtocolError> {
        self.transition(
            &[
                ProposalState::Proposed,
                ProposalState::Staged,
                ProposalState::Approved,
            ],
            ProposalState::Rejected,
        )
    }

    /// `Approved` → [`ProposalState::Executed`] after the host ran
    /// the tool. Fails with [`ProtocolError::CallIdMismatch`] (state
    /// unchanged) when `result.call_id` is not this proposal's call
    /// id — checked before the state transition. `result.ok` is not
    /// inspected: for a failed execution the host calls
    /// [`ToolProposal::mark_failed`] instead, and the outcome itself
    /// travels in the `ToolExecuted` [`AiEvent`].
    pub fn mark_executed(&mut self, result: &ToolResult) -> Result<(), ProtocolError> {
        if result.call_id != self.call.id {
            return Err(ProtocolError::CallIdMismatch);
        }
        self.transition(&[ProposalState::Approved], ProposalState::Executed)
    }

    /// `Proposed`/`Staged`/`Approved` → [`ProposalState::Failed`],
    /// recording `msg` in [`ToolProposal::failure`].
    pub fn mark_failed(&mut self, msg: &str) -> Result<(), ProtocolError> {
        self.transition(
            &[
                ProposalState::Proposed,
                ProposalState::Staged,
                ProposalState::Approved,
            ],
            ProposalState::Failed,
        )?;
        self.failure = Some(msg.to_owned());
        Ok(())
    }
}

/// Host-side run-id counter. [`AiSession::new_run`] allocates
/// sequentially from `1`, wrapping at `u64::MAX` back to `1`
/// (`0` is skipped — it is the reserved [`AiRunId`] sentinel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AiSession {
    next_run: u64,
}

impl Default for AiSession {
    fn default() -> Self {
        Self { next_run: 1 }
    }
}

impl AiSession {
    /// A fresh session whose first run id is `AiRunId(1)`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate the next run id: `1, 2, 3, …`, wrapping from
    /// `u64::MAX` to `1` (skipping the reserved `0`).
    pub fn new_run(&mut self) -> AiRunId {
        let run = AiRunId(self.next_run);
        self.next_run = self.next_run.wrapping_add(1);
        if self.next_run == 0 {
            self.next_run = 1;
        }
        run
    }
}

/// Role of one [`ChatMessage`] in an [`AiRunRequest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChatRole {
    /// System/developer instructions.
    #[default]
    System,
    /// User input.
    User,
    /// Prior model output.
    Assistant,
    /// Tool result fed back to the model.
    Tool,
}

/// One message in an [`AiRunRequest::messages`] conversation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Who produced the message.
    pub role: ChatRole,
    /// Message text (this slice has no multimodal content parts;
    /// vision-capable providers are negotiated via
    /// [`ProviderCapabilities::vision`] later).
    pub content: String,
}

/// Everything a provider needs for one run: which run this is, which
/// model/endpoint the user configured (never silently substituted —
/// see [`ModelConfig::local_only`]), the conversation, and the tool
/// specs the model may call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AiRunRequest {
    /// Run this request belongs to.
    pub run_id: AiRunId,
    /// User-chosen model/endpoint configuration.
    pub model: ModelConfig,
    /// Conversation history (system/user/assistant/tool messages).
    pub messages: Vec<ChatMessage>,
    /// Tool catalog subset offered to the model for this run.
    pub tools: Vec<ToolSpec>,
}

/// OpenAI-compatible provider client (spec §10.1), available only
/// with the `provider-ureq` feature so the default build pulls no
/// HTTP stack. See the module docs for the request/response mapping
/// and v1 limits.
#[cfg(feature = "provider-ureq")]
pub mod provider;

/// [`provider::OpenAiCompatibleProvider`], re-exported at the crate
/// root when the `provider-ureq` feature is enabled.
#[cfg(feature = "provider-ureq")]
pub use provider::OpenAiCompatibleProvider;

/// Generic multi-turn host loop (spec §10.5): [`AiRunner`] drives a
/// provider ⇄ [`ToolExecutor`] pair under approval-policy and
/// budget gates. See the module docs for event ownership, budget
/// semantics, and the v1 assistant-echo limitation.
pub mod runner;

/// [`runner::AiRunner`] and friends, re-exported at the crate
/// root.
pub use runner::{
    AiRunner, ApprovalDecision, PolicyApprover, ProposalApprover, RetrievalConfig, RunnerLimits,
    RunnerOutcome, ToolExecutor,
};

/// Minimal MCP (Model Context Protocol) stdio bridge: serves a
/// [`ToolCatalog`] over newline-delimited JSON-RPC (`initialize`,
/// `ping`, `tools/list`, `tools/call`) through a host-supplied
/// [`ToolExecutor`]. Transport only — no approval policy (the
/// executor is the enforcement point) and no execution of its
/// own. See the module docs for the fetched protocol facts
/// (2025-11-25), the error mapping, and the non-goals.
pub mod mcp;

/// [`mcp::run_mcp_bridge`] and the negotiated-version constants,
/// re-exported at the crate root.
pub use mcp::{LATEST_PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS, run_mcp_bridge};

/// Skill registry and activation (spec §10.3 in-crate core):
/// [`SkillManifest`] data validated against a [`ToolCatalog`] at
/// registration, held in a [`SkillRegistry`], and activated per
/// run through [`SkillConfig`] on [`AiRunner`] (system-prompt
/// injection + allowed-tool filtering). Marketplace/host-process/
/// MCP surfaces are follow-ups, not this slice; see the module
/// docs for the manifest format and activation semantics.
pub mod skills;

/// [`skills::SkillManifest`], [`skills::SkillRegistry`],
/// [`skills::SkillConfig`], and [`skills::SkillError`],
/// re-exported at the crate root.
pub use skills::{SkillConfig, SkillError, SkillManifest, SkillRegistry};

/// Local keyword retrieval over the repository for AI context
/// (std-only `BM25`-lite, no embeddings): [`Retriever`] indexes
/// `PROGRESS.md`, `docs/adr/*.md`, `docs/research/*.md`, and
/// symbol-ish lines of `crates/*/src/**/*.rs` at build time;
/// [`Retriever::retrieve`] returns ranked [`Hit`] snippets and
/// [`Retriever::context_for`] packages them as a
/// [`RetrievalContext`] a host can insert into a run (see the
/// module docs for the consumption path and honest limits).
pub mod retrieval;

/// [`retrieval::Retriever`], [`retrieval::Hit`],
/// [`retrieval::RetrievalContext`], and
/// [`retrieval::RetrieveError`], re-exported at the crate root.
pub use retrieval::{Hit, RetrievalContext, RetrieveError, Retriever};

/// Provider contract (spec §10.1). The shipped implementation is
/// `OpenAiCompatibleProvider` behind the `provider-ureq` feature.
/// Every adapter must honor the user's [`ModelConfig::local_only`]
/// (no silent local→cloud fallback), poll the
/// [`CancellationToken`], and emit [`AiEvent`]s in causal order
/// through the callback. Object-safe: usable as
/// `Box<dyn AiProvider>`; the `events` sink is a `dyn FnMut` so
/// hosts can collect, log, or stream events without generics.
pub trait AiProvider: Send {
    /// Stable provider identifier (matches
    /// [`ModelConfig::provider_id`] for this provider's runs).
    fn id(&self) -> &str;

    /// Capabilities negotiated for this provider/model.
    fn capabilities(&self) -> ProviderCapabilities;

    /// Execute one run, invoking `events` synchronously (in order)
    /// as things happen, and returning the final usage accounting.
    ///
    /// Implementations must stop promptly when `cancel` is cancelled
    /// and must not emit execution events for calls that were not
    /// approved/staged by the host — this trait only *drives* the
    /// model conversation; the host owns tool execution and the
    /// [`ToolProposal`] state machine.
    fn run(
        &mut self,
        req: &AiRunRequest,
        cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<UsageReport, ProtocolError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_name_validation_table() {
        for valid in [
            "scene.inspect",
            "a.b",
            "project.describe",
            "transaction.apply",
            "a1.b_2",
            "x.y.z",
        ] {
            assert!(is_valid_tool_name(valid), "{valid:?} must be valid");
        }
        for invalid in [
            "",
            "Scene",
            "scene",
            "scene.",
            ".scene.inspect",
            "scene..inspect",
            "a..b",
            "Scene.Inspect",
            "scene.Inspect",
            "1scene.inspect",
            "scene.1inspect",
            "scene.inspect-now",
            "scene inspect",
            "a_b",
            "a.b ",
            " a.b",
        ] {
            assert!(!is_valid_tool_name(invalid), "{invalid:?} must be invalid");
        }
    }

    #[test]
    fn risk_severity_is_strictly_increasing_in_declaration_order() {
        let risks = [
            ToolRisk::ReadOnly,
            ToolRisk::StageOnly,
            ToolRisk::LocalMutation,
            ToolRisk::LocalExecution,
            ToolRisk::RemoteOrPaid,
            ToolRisk::Irreversible,
        ];
        for (index, risk) in risks.iter().enumerate() {
            assert_eq!(risk.severity(), u8::try_from(index).expect("index fits u8"));
        }
        for pair in risks.windows(2) {
            assert!(pair[0] < pair[1]);
            assert!(pair[0].severity() < pair[1].severity());
        }
    }

    #[test]
    fn default_permission_mapping_per_risk() {
        assert_eq!(
            PermissionRequirement::required_for(ToolRisk::ReadOnly),
            PermissionRequirement::ReadOnlyScope
        );
        assert_eq!(
            PermissionRequirement::required_for(ToolRisk::StageOnly),
            PermissionRequirement::StageConsent
        );
        assert_eq!(
            PermissionRequirement::required_for(ToolRisk::LocalMutation),
            PermissionRequirement::MutationConsent
        );
        assert_eq!(
            PermissionRequirement::required_for(ToolRisk::LocalExecution),
            PermissionRequirement::ExplicitApproval
        );
        assert_eq!(
            PermissionRequirement::required_for(ToolRisk::RemoteOrPaid),
            PermissionRequirement::ExplicitApproval
        );
        assert_eq!(
            PermissionRequirement::required_for(ToolRisk::Irreversible),
            PermissionRequirement::ExplicitApproval
        );
    }

    #[test]
    fn journal_permission_only_mutation_tiers_write() {
        assert_eq!(
            PermissionRequirement::None_.journal_permission(),
            Permission::ReadOnly
        );
        assert_eq!(
            PermissionRequirement::ReadOnlyScope.journal_permission(),
            Permission::ReadOnly
        );
        assert_eq!(
            PermissionRequirement::StageConsent.journal_permission(),
            Permission::ReadOnly
        );
        assert_eq!(
            PermissionRequirement::MutationConsent.journal_permission(),
            Permission::Write
        );
        assert_eq!(
            PermissionRequirement::ExplicitApproval.journal_permission(),
            Permission::Write
        );
    }
}
