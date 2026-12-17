//! Dabi Engine Copilot service (Tier 5): a reusable, headless
//! orchestration layer over the AI tool protocol
//! ([`dabi_ai_protocol`]), the command journal
//! ([`dabi_commands`]), and the canonical scene types
//! ([`dabi_asset_types`]).
//!
//! # Role of this crate
//!
//! [`Copilot`] owns one in-memory [`CanonicalScene`], one
//! [`CommandJournal`], one [`ToolCatalog`] (the protocol's
//! [`default_catalog`] unless replaced with
//! [`Copilot::with_catalog`]), and one caller-supplied
//! [`AiProvider`]. Each [`Copilot::ask`] call builds a deterministic
//! system preamble (tool names/risks + scene summary + journal
//! revision), optional compact history of prior turns, and the user
//! prompt, then drives the protocol's [`AiRunner`] with a real
//! scene/plan executor and a policy approver.
//!
//! See [`dabi_asset_types::CanonicalScene`] and
//! [`dabi_commands::CommandJournal`] for the data and transaction
//! contracts this crate consumes.
//!
//! # Approval policy table
//!
//! [`ApprovalPolicy`] is this service's per-proposal admission
//! policy. [`approval_decision`] is the pure mapping from
//! `(policy, risk)` to an [`ApprovalDecision`], and
//! [`CopilotApprover`] adapts it to the runner's
//! [`ProposalApprover`] callback (consulted for every staged
//! proposal; [`Copilot::ask`] uses it via
//! [`AiRunner::run_with_approver`]).
//!
//! | Policy | `ReadOnly` | `StageOnly` | `LocalMutation` | `LocalExecution` | `RemoteOrPaid` | `Irreversible` |
//! |---|---|---|---|---|---|---|
//! | [`ApprovalPolicy::DenyAll`] | reject | reject | reject | reject | reject | reject |
//! | [`ApprovalPolicy::ReadOnlyOnly`] (default) | approve | reject | reject | reject | reject | reject |
//! | [`ApprovalPolicy::AllowMutations`] | approve | approve | approve | reject | reject | reject |
//! | [`ApprovalPolicy::AllowAll`] | approve | approve | approve | approve | approve | approve |
//!
//! A rejected proposal never reaches the executor and mutates
//! nothing; the runner feeds a synthetic `approval required` tool
//! result back to the model, emits `ToolRejected`, and continues
//! (so a run can still end `Completed` with zero applied operations).
//! Read-only catalog tools (`project.search`, etc.) are approved
//! under most policies but still return a structured "not available
//! in copilot service" tool error, because this service implements
//! only the scene/transaction tools below.
//!
//! # Executor subset and journal mapping
//!
//! The executor handles exactly four catalog tools and reports every
//! other catalog tool as an in-band error result (`ok: false`,
//! `output: {"error": "..."}`, `error: Some(...)`) without mutating
//! state. Tool-level failures never abort the run with a protocol
//! error and never panic on malformed arguments.
//!
//! * `scene.plan` — validates `operations` (and optional
//!   `description`) structurally against the operation subset,
//!   allocates a monotonic `plan-N` id, records the current journal
//!   revision as `base_revision`, stores the plan as pending, and
//!   returns `{plan_id, base_revision}`. No mutation.
//! * `transaction.preview` — validates `operations` and returns
//!   `{diff: {operations, effects, node_count_before,
//!   node_count_after}, base_revision}`. No mutation.
//! * `transaction.apply` — requires `{plan_id, base_revision}`;
//!   rejects unknown plan ids and stale revisions without mutation;
//!   builds one `dabi_commands::Transaction` labelled
//!   `copilot apply <plan_id>` containing one [`dabi_commands::DynCommand`] per
//!   operation, commits it through [`CommandJournal::execute`] under
//!   `Permission::Write`, and returns `{revision}` (the transaction
//!   label and output match the catalog schema). On success the plan
//!   is consumed; on any journal failure the atomic compensation in
//!   `dabi_commands` restores the document and the journal revision,
//!   and the tool returns an error result. The number of committed
//!   operations is surfaced on [`CopilotReply::applied_ops`].
//! * `transaction.undo` — requires `{label}`; when the label matches
//!   the newest committed copilot transaction label, calls
//!   [`CommandJournal::undo`] and returns `{revision}`. A mismatch
//!   or empty undo stack is an error result with no mutation.
//!
//! Supported operation shapes (at most 16 per plan, non-empty):
//!
//! * `add_node`: `name` (non-empty), `translation` (finite
//!   `[x, y, z]`), optional `mesh` (default `"cube"`, resolved to the
//!   first mesh named `StarterCube`; any other token resolves to the
//!   first mesh with that exact name), optional `scale` (default
//!   `[1, 1, 1]`), optional `rotation_xyzw` (default
//!   `[0, 0, 0, 1]`). Journal command:
//!   `scene.add_node:<name>` (duplicate names fail at apply time).
//! * `set_translation`: `node` (non-empty), `translation` (finite
//!   `[x, y, z]`). Journal command:
//!   `scene.set_translation:<node>` (sets/reverts the first matching
//!   node).
//! * `set_scale`: `node` (non-empty), `scale` (finite
//!   `[x, y, z]`). Journal command: `scene.set_scale:<node>`.
//!
//! Parsing is structural only: `set_translation`/`set_scale` target
//! existence and `add_node` duplicate names are checked when the
//! journal applies each command, so a failure partway through a
//! transaction exercises real `dabi_commands` compensation (atomic
//! rollback, revision unchanged). Unsupported operations (`remove_node`,
//! etc.) are rejected at plan/preview time.
//!
//! # Honest limits
//!
//! * One canonical scene held in memory; no file loading/saving
//!   (the caller loads/persists scenes via `dabi_scene`), no editor
//!   UI, no thread/worker bridge, and no runtime (Tier 6) coupling.
//! * No built-in network provider: the caller supplies
//!   `Box<dyn AiProvider>` (for example a stub or the feature-gated
//!   OpenAI-compatible provider from `dabi_ai_protocol`).
//! * The journal is owned fresh per `Copilot` with an unbounded undo
//!   stack (`CommandJournal::new(0)`); tracking of committed
//!   transaction labels mirrors that stack so `transaction.undo` can
//!   match the required `label` argument against the newest commit.
//! * Redo, diff rendering, multi-scene projects, asset/material
//!   planning, script patches, and project search are not
//!   implemented; unsupported catalog tools return structured errors.
//! * `Copilot` has no cancellation parameter on [`Copilot::ask`]; each
//!   ask creates a fresh [`CancellationToken`] that is never
//!   cancelled externally. A provider may still return
//!   `ProtocolError::Cancelled`, which surfaces as
//!   [`CopilotError::Protocol`].

#![forbid(unsafe_code)]

mod executor;

use std::collections::BTreeMap;
use std::fmt::Write as _;

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, AiSession, ApprovalDecision,
    CancellationToken, ChatMessage, ChatRole, ModelConfig, ProposalApprover, ProtocolError,
    RetrievalConfig, RunnerLimits, RunnerOutcome, SkillConfig, ToolCatalog, ToolProposal, ToolRisk,
    default_catalog,
};
use dabi_asset_types::CanonicalScene;
use dabi_commands::CommandJournal;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use executor::{APPLY_LABEL_PREFIX, CopilotExecutor, MAX_OPERATIONS, StoredPlan};

/// Maximum number of operations accepted by `scene.plan` or
/// `transaction.preview` (mirrors the `ai_game_builder` sample bound).
pub const MAX_OPERATIONS_PER_PLAN: usize = MAX_OPERATIONS;

/// Admission policy for model-proposed tool calls, evaluated per
/// staged proposal by [`approval_decision`] / [`CopilotApprover`].
///
/// This is the copilot service's policy, distinct from the protocol
/// crate's boolean `ApprovalPolicy` flags. See the crate docs for
/// the full policy × risk table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ApprovalPolicy {
    /// Approve every risk class. Use only when the caller trusts the
    /// provider with mutations, local execution, paid actions, and
    /// irreversible operations.
    AllowAll,
    /// Approve `ReadOnly`, `StageOnly`, and `LocalMutation`; reject
    /// `LocalExecution`, `RemoteOrPaid`, and `Irreversible`.
    AllowMutations,
    /// Reject every proposal (the executor is never called).
    DenyAll,
    /// Approve `ReadOnly` only; reject `StageOnly` and every higher
    /// risk. This is the default and mirrors the protocol's default
    /// "read-only auto-approval on, staging asks" stance.
    #[default]
    ReadOnlyOnly,
}

/// Pure policy table: whether `policy` approves a proposal with
/// `risk`.
///
/// | Policy | Approved risks |
/// |---|---|
/// | [`ApprovalPolicy::DenyAll`] | none |
/// | [`ApprovalPolicy::ReadOnlyOnly`] | `ReadOnly` |
/// | [`ApprovalPolicy::AllowMutations`] | `ReadOnly`, `StageOnly`, `LocalMutation` |
/// | [`ApprovalPolicy::AllowAll`] | all six risk classes |
#[must_use]
pub const fn approval_decision(policy: ApprovalPolicy, risk: ToolRisk) -> ApprovalDecision {
    let approved = match policy {
        ApprovalPolicy::DenyAll => false,
        ApprovalPolicy::ReadOnlyOnly => matches!(risk, ToolRisk::ReadOnly),
        ApprovalPolicy::AllowMutations => matches!(
            risk,
            ToolRisk::ReadOnly | ToolRisk::StageOnly | ToolRisk::LocalMutation
        ),
        ApprovalPolicy::AllowAll => true,
    };
    if approved {
        ApprovalDecision::Approve
    } else {
        ApprovalDecision::Reject
    }
}

/// [`ProposalApprover`] adapter over an [`ApprovalPolicy`]:
/// [`ProposalApprover::decide`] returns [`approval_decision`] for the
/// proposal's risk class. [`Copilot::ask`] constructs one from
/// [`CopilotConfig::approval`] for every run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopilotApprover {
    policy: ApprovalPolicy,
}

impl CopilotApprover {
    /// An approver following `policy`.
    #[must_use]
    pub const fn new(policy: ApprovalPolicy) -> Self {
        Self { policy }
    }

    /// The policy this approver applies.
    #[must_use]
    pub const fn policy(&self) -> ApprovalPolicy {
        self.policy
    }
}

impl ProposalApprover for CopilotApprover {
    fn decide(&mut self, proposal: &ToolProposal) -> ApprovalDecision {
        approval_decision(self.policy, proposal.risk)
    }
}

/// Configuration for one [`Copilot`] service instance.
#[derive(Clone, Debug)]
pub struct CopilotConfig {
    /// Runner budgets (iterations, tool calls, tokens). Defaults to
    /// [`RunnerLimits::default`].
    pub limits: RunnerLimits,
    /// Optional skill activation forwarded to the runner
    /// (`AiRunner::set_skills`).
    pub skills: Option<SkillConfig>,
    /// Optional retrieved-context injection forwarded to the runner
    /// (`AiRunner::set_retrieval`).
    pub retrieval: Option<RetrievalConfig>,
    /// Per-proposal admission policy (see [`ApprovalPolicy`]).
    pub approval: ApprovalPolicy,
    /// Optional model/endpoint configuration. When `None`,
    /// [`Copilot::ask`] builds a deterministic local default using
    /// the provider's [`AiProvider::id`] with model
    /// `"copilot-default"`, empty endpoint, and `local_only: true`.
    pub model: Option<ModelConfig>,
}

impl Default for CopilotConfig {
    /// Safe defaults: default runner limits, no skills, no
    /// retrieval, [`ApprovalPolicy::ReadOnlyOnly`], and a
    /// provider-derived model config (`None`).
    fn default() -> Self {
        Self {
            limits: RunnerLimits::default(),
            skills: None,
            retrieval: None,
            approval: ApprovalPolicy::ReadOnlyOnly,
            model: None,
        }
    }
}

/// Compact scene/state snapshot embedded in the deterministic system
/// preamble and returned by [`Copilot::scene_summary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneSummary {
    /// Number of meshes in the scene (`CanonicalScene::mesh_count`).
    pub meshes: usize,
    /// Number of nodes in the scene (`CanonicalScene::node_count`).
    pub nodes: usize,
    /// Current journal revision (`CommandJournal::revision().0`).
    pub journal_revision: u64,
}

/// One completed (or failed) [`Copilot::ask`] turn, appended to
/// [`Copilot::history`] and inserted into the next ask's request as a
/// compact history message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotTurn {
    /// Run id allocated by the copilot session for this ask.
    pub run_id: AiRunId,
    /// Exact user prompt supplied to [`Copilot::ask`].
    pub prompt: String,
    /// Deterministic outcome label: `"Completed"`,
    /// `"BudgetExhausted(<reason>)"`, `"Cancelled"`, or
    /// `"error: <message>"` when the runner returned an error.
    pub outcome: String,
    /// Number of scene operations committed by successful
    /// `transaction.apply` calls during this ask (does not decrement
    /// on undo).
    pub applied_ops: u32,
    /// Journal revision before the ask.
    pub revision_before: u64,
    /// Journal revision after the ask.
    pub revision_after: u64,
}

/// Result of one successful (runner-level) [`Copilot::ask`] call.
#[derive(Clone, Debug, PartialEq)]
pub struct CopilotReply {
    /// Runner outcome (completed with accumulated usage, budget
    /// exhausted, or cancelled). Tool-level failures such as rejected
    /// proposals or invalid arguments do not make the outcome an
    /// error; they appear in [`CopilotReply::events`].
    pub outcome: RunnerOutcome,
    /// Total scene operations committed by successful
    /// `transaction.apply` calls during this ask.
    pub applied_ops: u32,
    /// Journal revision after the ask.
    pub final_revision: u64,
    /// Every [`AiEvent`] emitted during the run, in order
    /// (`ToolProposed`, `ToolStaged`, `ToolApproved`/`ToolRejected`,
    /// `ToolExecuted`, and any provider-emitted events).
    pub events: Vec<AiEvent>,
    /// The transcript turn appended to [`Copilot::history`].
    pub turn: CopilotTurn,
}

/// Errors returned by [`Copilot::ask`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CopilotError {
    /// The AI runner or provider returned a protocol error (provider
    /// transport failure, unknown tool, catalog validation failure,
    /// skill validation failure, or cancellation). Tool-level errors
    /// reported by the copilot executor are in-band
    /// [`ToolResult`](dabi_ai_protocol::ToolResult) failures and do
    /// not produce this error.
    #[error("copilot protocol error: {0}")]
    Protocol(#[from] ProtocolError),
}

/// Render the deterministic system preamble for one ask from the
/// catalog and scene summary: service instructions, scene summary
/// (`nodes`, `meshes`, `journal_revision`), supported operation hint,
/// and the catalog's tool names with risk classes in the catalog's
/// sorted (`BTreeMap`) order. Pure and deterministic for identical
/// inputs.
#[must_use]
pub fn system_preamble(catalog: &ToolCatalog, summary: &SceneSummary) -> String {
    let mut out = String::new();
    out.push_str(
        "You are the Dabi Engine Copilot service. You operate on one in-memory canonical \
         scene through the tool catalog below. Use scene.plan to stage operations, \
         transaction.preview to inspect operations without mutating, transaction.apply \
         to commit a staged plan atomically, and transaction.undo to undo the newest \
         commit by its label.\n",
    );
    let _ = writeln!(
        out,
        "\nScene summary: nodes={} meshes={} journal_revision={}",
        summary.nodes, summary.meshes, summary.journal_revision
    );
    let _ = writeln!(
        out,
        "Supported scene operations: add_node, set_translation, set_scale. \
         transaction.apply commits under label \"{APPLY_LABEL_PREFIX}<plan_id>\". \
         Other catalog tools return a structured tool error."
    );
    let specs = catalog.list();
    let _ = writeln!(out, "\nTool catalog ({} tools):", specs.len());
    for spec in specs {
        let _ = writeln!(out, "- {} [{:?}]", spec.name, spec.risk);
    }
    out
}

/// Render prior turns as a compact deterministic system message.
fn render_history(history: &[CopilotTurn]) -> String {
    let mut out = String::from("Conversation history (most recent last):\n");
    for turn in history {
        let _ = writeln!(
            out,
            "- run={} outcome={} applied_ops={} revision={}->{} prompt={:?}",
            turn.run_id.0,
            turn.outcome,
            turn.applied_ops,
            turn.revision_before,
            turn.revision_after,
            turn.prompt
        );
    }
    out
}

/// Deterministic outcome label stored in [`CopilotTurn::outcome`].
fn outcome_label(outcome: &RunnerOutcome) -> String {
    match outcome {
        RunnerOutcome::Completed { .. } => "Completed".to_owned(),
        RunnerOutcome::BudgetExhausted { reason } => format!("BudgetExhausted({reason})"),
        RunnerOutcome::Cancelled => "Cancelled".to_owned(),
    }
}

/// Headless Copilot service over one in-memory canonical scene, one
/// command journal, and one caller-supplied [`AiProvider`].
///
/// See the crate docs for the approval policy table, executor subset,
/// journal mapping, and honest limits.
pub struct Copilot {
    scene: CanonicalScene,
    journal: CommandJournal,
    provider: Box<dyn AiProvider>,
    catalog: ToolCatalog,
    config: CopilotConfig,
    session: AiSession,
    pending_plans: BTreeMap<String, StoredPlan>,
    next_plan_number: u64,
    applied_labels: Vec<String>,
    history: Vec<CopilotTurn>,
}

impl Copilot {
    /// Create a copilot over `scene` with a fresh unbounded journal
    /// (`CommandJournal::new(0)`), the protocol's
    /// [`default_catalog`], and the supplied provider boxed as a
    /// trait object. The provider is owned mutably because
    /// [`AiProvider::run`] takes `&mut self`.
    #[must_use]
    pub fn new(
        scene: CanonicalScene,
        provider: Box<dyn AiProvider>,
        config: CopilotConfig,
    ) -> Self {
        Self {
            scene,
            journal: CommandJournal::new(0),
            provider,
            catalog: default_catalog(),
            config,
            session: AiSession::new(),
            pending_plans: BTreeMap::new(),
            next_plan_number: 1,
            applied_labels: Vec::new(),
            history: Vec::new(),
        }
    }

    /// Replace the tool catalog used for preamble rendering, offered
    /// tools, and runner validation (defaults to
    /// [`default_catalog`]). Caller is responsible for any custom
    /// skill registry being validated against the same catalog.
    #[must_use]
    pub fn with_catalog(mut self, catalog: ToolCatalog) -> Self {
        self.catalog = catalog;
        self
    }

    /// Ask the model to work on the scene.
    ///
    /// Builds the deterministic system preamble plus optional history
    /// message plus the user prompt, drives [`AiRunner`] through one
    /// multi-turn run with the copilot scene executor and the
    /// configured [`ApprovalPolicy`], appends a [`CopilotTurn`] to
    /// [`Copilot::history`], and returns a [`CopilotReply`].
    ///
    /// Rejected proposals and tool-level errors stay in-band (the
    /// run can still return `Ok` with `applied_ops == 0`). Provider
    /// or runner protocol errors return [`CopilotError::Protocol`]
    /// after recording a failed turn (`outcome: "error: ..."`); any
    /// mutations already committed by earlier calls in that run stand
    /// (the runner's documented partial-progress rule).
    ///
    /// # Errors
    ///
    /// Returns [`CopilotError::Protocol`] when the runner or provider
    /// fails (for example a provider transport error, an unknown
    /// proposed tool rejected by catalog validation, or an unknown
    /// active skill).
    pub fn ask(&mut self, prompt: &str) -> Result<CopilotReply, CopilotError> {
        let run_id = self.session.new_run();
        let summary = self.scene_summary();
        let preamble = system_preamble(&self.catalog, &summary);
        let mut messages = vec![ChatMessage {
            role: ChatRole::System,
            content: preamble,
        }];
        if !self.history.is_empty() {
            messages.push(ChatMessage {
                role: ChatRole::System,
                content: render_history(&self.history),
            });
        }
        messages.push(ChatMessage {
            role: ChatRole::User,
            content: prompt.to_owned(),
        });
        let request = AiRunRequest {
            run_id,
            model: self.model_for_run(),
            messages,
            tools: self.catalog.list().into_iter().cloned().collect(),
        };
        let revision_before = self.journal.revision().0;

        let mut runner = AiRunner::new(self.catalog.clone());
        if let Some(skills) = &self.config.skills {
            runner.set_skills(Some(skills.clone()));
        }
        if let Some(retrieval) = &self.config.retrieval {
            runner.set_retrieval(Some(retrieval.clone()));
        }
        let limits = self.config.limits;
        let mut approver = CopilotApprover::new(self.config.approval);
        let cancel = CancellationToken::new();
        let mut events: Vec<AiEvent> = Vec::new();
        let (result, applied_ops) = {
            let mut executor = CopilotExecutor::new(
                &mut self.scene,
                &mut self.journal,
                &mut self.pending_plans,
                &mut self.next_plan_number,
                &mut self.applied_labels,
            );
            let result = runner.run_with_approver(
                self.provider.as_mut(),
                &mut executor,
                request,
                &mut approver,
                &limits,
                &cancel,
                &mut |event| events.push(event),
            );
            (result, executor.applied_ops())
        };
        let final_revision = self.journal.revision().0;
        match result {
            Ok(outcome) => {
                let turn = CopilotTurn {
                    run_id,
                    prompt: prompt.to_owned(),
                    outcome: outcome_label(&outcome),
                    applied_ops,
                    revision_before,
                    revision_after: final_revision,
                };
                self.history.push(turn.clone());
                Ok(CopilotReply {
                    outcome,
                    applied_ops,
                    final_revision,
                    events,
                    turn,
                })
            }
            Err(error) => {
                let turn = CopilotTurn {
                    run_id,
                    prompt: prompt.to_owned(),
                    outcome: format!("error: {error}"),
                    applied_ops,
                    revision_before,
                    revision_after: final_revision,
                };
                self.history.push(turn);
                Err(CopilotError::Protocol(error))
            }
        }
    }

    /// Model config for one run: configured value, or a deterministic
    /// local default derived from the provider id.
    fn model_for_run(&self) -> ModelConfig {
        self.config.model.clone().unwrap_or_else(|| ModelConfig {
            provider_id: self.provider.id().to_owned(),
            model: "copilot-default".to_owned(),
            endpoint: String::new(),
            local_only: true,
        })
    }

    /// The current canonical scene (after all committed asks).
    #[must_use]
    pub fn scene(&self) -> &CanonicalScene {
        &self.scene
    }

    /// Current scene summary: mesh count, node count, and journal
    /// revision.
    #[must_use]
    pub fn scene_summary(&self) -> SceneSummary {
        SceneSummary {
            meshes: self.scene.mesh_count(),
            nodes: self.scene.node_count(),
            journal_revision: self.journal.revision().0,
        }
    }

    /// The owned command journal (read-only view: revision and
    /// undo/redo depths).
    #[must_use]
    pub fn journal(&self) -> &CommandJournal {
        &self.journal
    }

    /// The tool catalog in force.
    #[must_use]
    pub fn catalog(&self) -> &ToolCatalog {
        &self.catalog
    }

    /// The configuration this copilot was built with.
    #[must_use]
    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    /// Completed/failed turns in call order.
    #[must_use]
    pub fn history(&self) -> &[CopilotTurn] {
        &self.history
    }

    /// Number of staged plans currently awaiting
    /// `transaction.apply`.
    #[must_use]
    pub fn pending_plan_count(&self) -> usize {
        self.pending_plans.len()
    }

    /// Current journal revision as the bare `u64` used in tool
    /// arguments.
    #[must_use]
    pub fn journal_revision(&self) -> u64 {
        self.journal.revision().0
    }
}
