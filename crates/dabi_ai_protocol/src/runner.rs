//! Generic multi-turn host loop ([`AiRunner`], spec §10.5): drives
//! one [`AiProvider`] and one [`ToolExecutor`]
//! back and forth until the model stops proposing tools, a budget
//! gate trips, or the run is cancelled. This module is the reusable
//! host loop with no editor coupling: the host supplies the
//! provider, the executor closure/object that actually runs tools,
//! and the [`RunnerLimits`]; approval comes either from an
//! [`ApprovalPolicy`] ([`AiRunner::run`]) or
//! from a [`ProposalApprover`] callback
//! ([`AiRunner::run_with_approver`]).
//!
//! # Event ownership
//!
//! The provider emits [`AiEvent::ToolProposed`]
//! for each call it returns (provider v1 emits only that variant).
//! The runner collects those calls during `provider.run` **and
//! forwards each `ToolProposed` to the host sink exactly once, at
//! collection time** — it never re-emits `ToolProposed` afterwards.
//! All other provider events are forwarded to the host sink
//! unchanged. The runner emits, as the transitions happen:
//! `ToolStaged`, `ToolApproved`, `ToolRejected`, and `ToolExecuted`
//! (the last also for a failed execution, where `result.ok` is
//! `false`). The runner does **not** emit `RunStarted`/`RunFinished`:
//! run lifecycle and final accounting remain the host's, and on
//! [`RunnerOutcome::Completed`] the host emits `RunFinished` with
//! the outcome's usage. Cancellation emits nothing extra.
//!
//! # Approval
//!
//! Every staged proposal is decided by a [`ProposalApprover`].
//! [`AiRunner::run`] keeps the legacy policy-only entry point: it
//! delegates to [`AiRunner::run_with_approver`] with a
//! [`PolicyApprover`] built from the supplied
//! [`ApprovalPolicy`], whose decisions are
//! exactly the policy flags via
//! [`ToolProposal::auto_approve`]
//! (auto-approved risks approve, everything else rejects) — the
//! pre-approver semantics are preserved exactly.
//! [`AiRunner::run_with_approver`] instead consults the caller's
//! approver for **every** staged proposal, with no policy shortcut:
//! auto-approval behaviour in that entry point is whatever the
//! approver itself implements (e.g. [`PolicyApprover`], or an
//! interactive bridge that auto-approves read-only calls and asks
//! the user about the rest).
//!
//! An [`ApprovalDecision::Approve`] decision approves the proposal
//! through the explicit human path
//! ([`ToolProposal::approve`], which
//! allows any risk from the staged state), emits
//! [`AiEvent::ToolApproved`], and
//! executes it via the executor.
//! An [`ApprovalDecision::Reject`] decision rejects the proposal:
//! the executor is not called,
//! [`AiEvent::ToolRejected`] is
//! emitted, and a tool result
//! `{ok: false, output: {"error": "approval required"}}` is fed
//! back to the model as a tool message so it can adapt. Rejection
//! does not abort the run and does not stop other calls in the
//! round.
//!
//! # Staging bookkeeping
//!
//! Each validated call is run through the
//! [`ToolProposal`] state machine
//! (propose → stage → approve/reject → execute/fail) and the
//! corresponding events. This `stage()` step is pure bookkeeping:
//! the generic loop owns no journal, so proposals are constructed
//! against `WorldRevision(0)` and **no plan/diff computation
//! happens here**. For stage-only tools the executor's `execute`
//! produces the plan (per its output schema); stale-revision
//! checks against a real journal are the executor's job. The
//! proposal objects themselves are internal to the loop and are
//! not returned to the host.
//!
//! # Executor outcomes
//!
//! - `Ok(result)` with `result.call_id` matching the call (checked
//!   by [`ToolProposal::mark_executed`]):
//!   the proposal is marked executed — including when `result.ok`
//!   is `false`, which is an in-band tool failure, not a runner
//!   failure — `ToolExecuted` is emitted, and the result JSON is
//!   fed back as a tool message.
//! - `Ok(result)` with a mismatched `call_id`: the executor broke
//!   its contract; [`ProtocolError::CallIdMismatch`]
//!   propagates and aborts the run.
//! - `Err(ProtocolError::Cancelled)`: the whole run stops with
//!   [`RunnerOutcome::Cancelled`].
//! - Any other `Err`: the proposal is marked failed, a synthetic
//!   `{ok: false, error}` tool result is emitted via
//!   `ToolExecuted` and fed back as a tool message, and the run
//!   continues with the remaining calls. Executor errors are tool
//!   failures, not run failures.
//!
//! # Provider outcomes
//!
//! `Err(ProtocolError::Cancelled)` from the provider maps to
//! [`RunnerOutcome::Cancelled`]; any other provider error
//! propagates as `Err`. A provider round with zero proposed calls
//! completes the run ([`RunnerOutcome::Completed`]).
//! Cancellation is otherwise checked at the top of each iteration:
//! proposals from a round that already returned are still processed
//! (and approved tools executed) before a cancellation requested
//! during that provider call is honoured at the next iteration top.
//!
//! # Budgets
//!
//! [`RunnerLimits`] gates, checked in this order at the top of
//! every iteration (before the next provider call):
//!
//! 1. cancellation → [`RunnerOutcome::Cancelled`],
//! 2. `iterations >= max_iterations` →
//!    [`RunnerOutcome::BudgetExhausted`] with reason `"iterations"`
//!    (`max_iterations: 0` exhausts before any provider call),
//! 3. accumulated prompt+completion tokens exceeding a non-zero
//!    `max_total_tokens` → `BudgetExhausted` with reason
//!    `"max_total_tokens"`.
//!
//! The token gate only refuses the *next* provider call: a round
//! that exceeds the token budget still has its proposed tools
//! processed, and a final round with zero proposals still completes
//! even if it pushed usage over the limit. The per-round call gate
//! (`max_tool_calls`) is checked before processing each proposed
//! call in order: the first call that would exceed it stops the
//! run with `BudgetExhausted` reason `"tool_calls"` — results of
//! calls already executed in that round stand (partial progress is
//! documented behaviour, not rolled back). The counter includes
//! rejected and failed calls (they were processed). A run whose
//! provider proposes no calls completes regardless of a zero
//! `max_tool_calls`.
//!
//! Usage is accumulated across rounds: prompt tokens, completion
//! tokens, and tool calls are summed (saturating); the estimated
//! cost is `Some(sum)` when at least one round reported a cost and
//! `None` only when no round did (pricing is never invented for
//! rounds that omitted it).
//! [`RunnerOutcome::BudgetExhausted`] and
//! [`RunnerOutcome::Cancelled`] carry no usage in v1 (their shape
//! is fixed); only `Completed` reports the accumulated totals.
//!
//! # Request refresh and the assistant-echo limitation
//!
//! Before every provider round the runner replaces
//! `req.tools` with the runner catalog's specs (cloned, sorted by
//! name), so a stale caller-supplied tool list cannot leak into a
//! later round; when skills are active the offered list is
//! further intersected with their allowed-tool union (see the
//! "Skills" section below). After processing calls, the runner appends, per
//! call, a synthesised assistant message
//! `called <tool>(<arguments JSON>)` followed by a tool message
//! carrying the result JSON.
//!
//! **v1 limitation:** the provider trait returns only a
//! [`UsageReport`]; proposed calls arrive as
//! events and the provider's raw assistant message (including any
//! real `tool_calls` structure OpenAI-style APIs expect echoed
//! before tool results) is discarded by the adapter. The
//! synthesised assistant echo above is therefore an approximation:
//! tolerant OpenAI-compatible servers accept the fed-back tool
//! messages, strict ones may error. Faithful assistant-echo
//! fidelity is provider-adapter work (a future provider API
//! extension to surface the raw assistant turn); the loop itself
//! is provider-agnostic and is proven against the stub providers
//! in `tests/runner_loop.rs` plus the feature-gated loopback
//! end-to-end test there.
//!
//! # Retrieved context (opt-in, off by default)
//!
//! An [`AiRunner`] built without retrieval (the default for
//! [`AiRunner::new`]) behaves exactly as before: requests are
//! byte-identical to a run with no retrieval configured. When a
//! [`RetrievalConfig`] is set (see [`AiRunner::with_retrieval`] /
//! [`AiRunner::set_retrieval`]), the runner injects local keyword
//! retrieval context **once per run**, before the first provider
//! round: the latest user message in `req.messages` becomes the
//! query, [`Retriever::context_for`]
//! is called with the configured `top_k`, and — only when the
//! context is non-empty — its system message
//! ([`RetrievalContext::to_chat_message`])
//! is inserted at position 0 of `req.messages`. The message then
//! stays in the (mutated, host-consumed) request for later rounds
//! like any other message; it is never re-inserted, so a
//! continuation round carries exactly one copy, never a duplicate.
//! An empty index, a query with no hits, or a request with no user
//! message injects nothing (never an empty system message).
//!
//! Limits: retrieval is keyword-only exact-token matching (no
//! embeddings, no stemming — see the `retrieval` module docs); the
//! query is the *latest* user message only; injection happens at
//! most once per run. Retrieval is infallible per the current
//! `Retriever` API (a missing root is a [`Retriever::build`]
//! error, before any run exists), so it never fails a run and no
//! event is emitted for it. The injected message is an ordinary
//! message in round 1's request: it does not bypass any budget —
//! the provider accounts its tokens in the reported usage that
//! the `max_total_tokens` gate checks, exactly as for any other
//! prompt text.
//!
//! # Skills (opt-in, off by default)
//!
//! An [`AiRunner`] built without skills (the default for
//! [`AiRunner::new`]) behaves exactly as before: requests are
//! byte-identical to a skill-less run. When a [`SkillConfig`] is
//! set (see [`AiRunner::with_skills`] / [`AiRunner::set_skills`]),
//! the runner activates skills **once per run, at run start**
//! (skill resolution is run-start validation and precedes the
//! budget/cancellation gates below, so a misconfigured active
//! list fails loudly even on a run a gate would have stopped):
//!
//! - Active names resolve against the config's
//!   [`SkillRegistry`] in activation order
//!   (duplicates activate once, first occurrence wins). The first
//!   unknown name fails the run with
//!   [`ProtocolError::UnknownSkill`] **before any provider
//!   call**.
//! - Each resolved skill's system prompt is prepended as a
//!   system message, in activation order, ahead of the host's
//!   own messages. Like retrieved context, the messages persist
//!   in the request for later rounds and are never re-inserted
//!   (exactly one copy per skill per run). The total front order
//!   is `[skill prompts…, retrieved context?, host messages…]`:
//!   retrieval insertion shifts to the index just after the
//!   skill messages, and stays at position 0 — bit-identical to
//!   the pre-skills behaviour — when no skill messages were
//!   injected. Skill prompts are ordinary prompt text for budget
//!   purposes (the provider accounts their tokens in the usage
//!   the `max_total_tokens` gate checks).
//! - Tool filtering: every round's offered tools are the
//!   intersection of the runner catalog with the union of the
//!   active skills' allowed tools (any active skill with an
//!   empty `tools` list — "empty means unrestricted" — lifts
//!   the restriction entirely). The filter is also enforced at
//!   the validation layer, because catalog validation checks
//!   the full catalog rather than the offered list: a proposed
//!   call to an in-catalog tool outside the union aborts the run
//!   with [`ProtocolError::ToolNotAllowedBySkills`] before
//!   staging, approval, or execution — the executor and the
//!   approver never see it, and earlier results in the round
//!   stand (the same partial-progress rule as the other abort
//!   paths). The catalog check runs first, so a tool unknown to
//!   the catalog at all still fails as
//!   [`ProtocolError::UnknownTool`].
//!
//! With no [`SkillConfig`], an empty registry, or an empty
//! active list, activation is a no-op. [`AiRunner::set_skills`]
//! between runs changes activation for the *next* run only; the
//! resolved skill set is a snapshot taken at run start.
//! Registry/manifest semantics and non-goals (no marketplace,
//! install, host process, or MCP in this slice) are in the
//! `skills` module docs.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::skills::{SkillConfig, allowed_tool_names};
use super::{
    AiEvent, AiProvider, AiRunRequest, ApprovalPolicy, CallLimits, CancellationToken, ChatMessage,
    ChatRole, ProtocolError, Retriever, ToolCall, ToolCatalog, ToolProposal, ToolResult, ToolSpec,
    UsageReport, WorldRevision,
};

/// Budgets for one [`AiRunner::run`] invocation. `max_iterations: 0`
/// exhausts before the first provider call; `max_total_tokens: 0`
/// means unlimited (the default), because some hosts/providers do
/// not account tokens and a zero budget must never silently block
/// every run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerLimits {
    /// Maximum provider rounds per run (default 8).
    pub max_iterations: usize,
    /// Maximum proposed calls processed per run, including
    /// rejected/failed ones (default 32).
    pub max_tool_calls: usize,
    /// Maximum accumulated prompt+completion tokens; checked at
    /// the top of each iteration after the first round (see the
    /// module docs for the exact gate). `0` = unlimited (default).
    pub max_total_tokens: u64,
}

impl Default for RunnerLimits {
    fn default() -> Self {
        Self {
            max_iterations: 8,
            max_tool_calls: 32,
            max_total_tokens: 0,
        }
    }
}

/// Opt-in retrieved-context configuration for an [`AiRunner`]:
/// the shared [`Retriever`] index and how many hits the
/// once-per-run injection may include. Shared via
/// [`Arc`] so cloning the runner (or holding one
/// index for several runners) stays cheap — the same sharing
/// pattern as [`CancellationToken`] —
/// and `Retriever` is plain `Send + Sync` data, so an
/// `AiRunner` carrying one keeps its `Send`/`Sync` bounds.
///
/// Injection semantics and limits are documented in the module
/// docs ("Retrieved context").
#[derive(Clone, Debug)]
pub struct RetrievalConfig {
    /// The shared retrieval index to query.
    pub retriever: Arc<Retriever>,
    /// Maximum number of ranked hits to include in the injected
    /// system message (`0` retrieves nothing and therefore
    /// injects nothing).
    pub top_k: usize,
}

impl RetrievalConfig {
    /// A retrieval configuration over `retriever` returning at
    /// most `top_k` hits per injection.
    #[must_use]
    pub fn new(retriever: Arc<Retriever>, top_k: usize) -> Self {
        Self { retriever, top_k }
    }
}

/// How an [`AiRunner::run`] invocation ended without a propagating
/// error. `Err(ProtocolError)` from `run` is reserved for
/// validation failures (unknown tool, oversize/invalid arguments),
/// provider failures other than cancellation, executor contract
/// violations (call-id mismatch), and proposal state-machine
/// failures — see the module docs.
#[derive(Clone, Debug, PartialEq)]
pub enum RunnerOutcome {
    /// The provider proposed no tools in its final round. `usage`
    /// is the sum across all rounds (see the module docs for the
    /// cost rule). The host emits `RunFinished` with this usage;
    /// the runner emits nothing extra.
    Completed {
        /// Accumulated usage across every provider round.
        usage: UsageReport,
    },
    /// A [`RunnerLimits`] gate tripped. `reason` is exactly one of
    /// `"iterations"`, `"tool_calls"`, or `"max_total_tokens"`.
    /// Work already executed stands (partial progress).
    BudgetExhausted {
        /// Which gate tripped (see the variant docs).
        reason: String,
    },
    /// Cancellation was requested via the
    /// [`CancellationToken`] (checked at
    /// each iteration top) or reported by the provider/executor as
    /// [`ProtocolError::Cancelled`]. Nothing extra is emitted.
    Cancelled,
}

/// Host operation that actually runs one approved tool call. The
/// executor maps the tool name to a host operation and owns every
/// real-world concern of execution (staging plans, journal
/// revisions, real diffs); the runner only controls *whether* a
/// call reaches the executor and feeds the outcome back.
///
/// The returned [`ToolResult`] must carry
/// `call_id == call.id` (a mismatch aborts the run with
/// [`ProtocolError::CallIdMismatch`]). See the module docs for how
/// `Ok`/`Err` outcomes are treated.
pub trait ToolExecutor {
    /// Execute one approved `call` (whose registered [`ToolSpec`]
    /// is `spec`).
    fn execute(&mut self, call: &ToolCall, spec: &ToolSpec) -> Result<ToolResult, ProtocolError>;
}

/// One approval decision for a staged proposal, returned by a
/// [`ProposalApprover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ApprovalDecision {
    /// Approve the proposal and execute it. Approval goes through
    /// the explicit path
    /// ([`ToolProposal::approve`]),
    /// which allows any risk from the staged state.
    Approve,
    /// Reject the proposal: the executor is never called and a
    /// synthetic `approval required` result is fed back instead.
    Reject,
}

/// Decides, per staged [`ToolProposal`], whether the runner may
/// execute it. [`AiRunner::run_with_approver`] consults the
/// approver for **every** staged proposal — there is no policy
/// shortcut in that entry point — so an approver that wants
/// automatic approval for some risks (see [`PolicyApprover`])
/// implements that logic itself in [`ProposalApprover::decide`].
///
/// Implementations may block (an interactive bridge waiting for a
/// user click blocks its worker thread); the runner makes no
/// progress on the current call until `decide` returns.
pub trait ProposalApprover {
    /// Decide whether the staged `proposal` may execute.
    fn decide(&mut self, proposal: &ToolProposal) -> ApprovalDecision;
}

/// [`ProposalApprover`] backed by an [`ApprovalPolicy`]: proposals
/// the policy auto-approves
/// ([`ToolProposal::auto_approve`])
/// are approved, everything else is rejected. This is the approver
/// [`AiRunner::run`] delegates to, preserving the legacy
/// policy-only semantics exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyApprover {
    /// The policy whose auto-approval flags decide each proposal.
    pub policy: ApprovalPolicy,
}

impl PolicyApprover {
    /// An approver deciding from `policy`.
    #[must_use]
    pub const fn new(policy: ApprovalPolicy) -> Self {
        Self { policy }
    }
}

impl ProposalApprover for PolicyApprover {
    fn decide(&mut self, proposal: &ToolProposal) -> ApprovalDecision {
        if proposal.auto_approve(&self.policy) {
            ApprovalDecision::Approve
        } else {
            ApprovalDecision::Reject
        }
    }
}

/// Generic multi-turn host loop over an owned [`ToolCatalog`]:
/// provider ⇄ executor with approver and budget gates. One
/// `AiRunner` owns one catalog and may be reused across runs; the
/// catalog is re-offered to the provider on every round (see the
/// module docs).
///
/// Retrieved-context injection is **off by default**
/// ([`AiRunner::new`] sets no [`RetrievalConfig`], and requests
/// are then identical to a retrieval-less run); enable it with
/// [`AiRunner::with_retrieval`] or [`AiRunner::set_retrieval`].
///
/// Skill activation is likewise **off by default**
/// ([`AiRunner::new`] sets no [`SkillConfig`]); enable it with
/// [`AiRunner::with_skills`] or [`AiRunner::set_skills`] (see the
/// module docs, "Skills").
#[derive(Clone, Debug)]
pub struct AiRunner {
    catalog: ToolCatalog,
    retrieval: Option<RetrievalConfig>,
    skills: Option<SkillConfig>,
}

impl AiRunner {
    /// A runner over `catalog`, with retrieved-context injection
    /// disabled. The runner owns the catalog and refreshes
    /// `req.tools` from it before every provider round.
    #[must_use]
    pub fn new(catalog: ToolCatalog) -> Self {
        Self {
            catalog,
            retrieval: None,
            skills: None,
        }
    }

    /// A runner over `catalog` with retrieved-context injection
    /// enabled from `retrieval` (see the module docs for the
    /// inject-once semantics).
    #[must_use]
    pub fn with_retrieval(catalog: ToolCatalog, retrieval: RetrievalConfig) -> Self {
        Self {
            catalog,
            retrieval: Some(retrieval),
            skills: None,
        }
    }

    /// A runner over `catalog` with skill activation enabled
    /// from `skills` (see the module docs, "Skills", for the
    /// once-per-run injection and tool-filtering semantics).
    /// Retrieved-context injection stays disabled; combine the
    /// two opt-ins with [`AiRunner::set_retrieval`] /
    /// [`AiRunner::set_skills`] after construction.
    #[must_use]
    pub fn with_skills(catalog: ToolCatalog, skills: SkillConfig) -> Self {
        Self {
            catalog,
            retrieval: None,
            skills: Some(skills),
        }
    }

    /// Enable (`Some(config)`) or disable (`None`) retrieved-
    /// context injection for subsequent runs of this runner.
    /// Disabling restores the exact retrieval-less behaviour.
    pub fn set_retrieval(&mut self, retrieval: Option<RetrievalConfig>) {
        self.retrieval = retrieval;
    }

    /// The retrieval configuration in force, if injection is
    /// enabled (`None` by default).
    #[must_use]
    pub fn retrieval(&self) -> Option<&RetrievalConfig> {
        self.retrieval.as_ref()
    }

    /// Enable (`Some(config)`) or disable (`None`) skill
    /// activation for subsequent runs of this runner.
    /// Disabling restores the exact skill-less behaviour
    /// (unfiltered offers, nothing injected) from the next run.
    pub fn set_skills(&mut self, skills: Option<SkillConfig>) {
        self.skills = skills;
    }

    /// The skill configuration in force, if activation is
    /// enabled (`None` by default).
    #[must_use]
    pub fn skills(&self) -> Option<&SkillConfig> {
        self.skills.as_ref()
    }

    /// Drive `provider` ⇄ `executor` until completion, budget
    /// exhaustion, or cancellation (module docs give the exact
    /// semantics, event ownership, and budget gates).
    ///
    /// `req` is consumed and mutated (tools refreshed, assistant
    /// echoes and tool results appended) but not returned.
    ///
    /// Approval is policy-only here: this delegates to
    /// [`AiRunner::run_with_approver`] with a [`PolicyApprover`]
    /// over `policy`, preserving the exact pre-approver semantics
    /// (auto-approved risks execute, everything else is rejected).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        provider: &mut dyn AiProvider,
        executor: &mut dyn ToolExecutor,
        req: AiRunRequest,
        policy: &ApprovalPolicy,
        limits: &RunnerLimits,
        cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<RunnerOutcome, ProtocolError> {
        let mut approver = PolicyApprover::new(*policy);
        self.run_with_approver(
            provider,
            executor,
            req,
            &mut approver,
            limits,
            cancel,
            events,
        )
    }

    /// Like [`AiRunner::run`], but every staged proposal is decided
    /// by `approver` (see [`ProposalApprover`]): there is no
    /// policy shortcut, so even read-only proposals are consulted
    /// unless the approver itself auto-approves them.
    ///
    /// `req` is consumed and mutated (tools refreshed, assistant
    /// echoes and tool results appended) but not returned.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_approver(
        &mut self,
        provider: &mut dyn AiProvider,
        executor: &mut dyn ToolExecutor,
        mut req: AiRunRequest,
        approver: &mut dyn ProposalApprover,
        limits: &RunnerLimits,
        cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<RunnerOutcome, ProtocolError> {
        // Skill activation is run-start validation, once per
        // run and before any gate/provider call: resolve the
        // active set (unknown name aborts here), inject the
        // system prompts in activation order, and fix the
        // allowed-tool union for the whole run.
        let (skill_message_count, skill_allowed_tools) = self.apply_skills_once(&mut req)?;
        let call_limits = CallLimits::default();
        let mut iterations: usize = 0;
        let mut tool_calls_made: usize = 0;
        let mut accumulated = UsageReport::default();
        // At-most-once guard for retrieved-context injection.
        let mut retrieval_attempted = false;

        loop {
            // Budget/cancellation gates, in documented order.
            if cancel.is_cancelled() {
                return Ok(RunnerOutcome::Cancelled);
            }
            if iterations >= limits.max_iterations {
                return Ok(RunnerOutcome::BudgetExhausted {
                    reason: "iterations".to_owned(),
                });
            }
            if limits.max_total_tokens > 0
                && accumulated
                    .prompt_tokens
                    .saturating_add(accumulated.completion_tokens)
                    > limits.max_total_tokens
            {
                return Ok(RunnerOutcome::BudgetExhausted {
                    reason: "max_total_tokens".to_owned(),
                });
            }

            req.tools = self
                .catalog
                .list()
                .into_iter()
                .filter(|tool_spec| {
                    skill_allowed_tools
                        .as_ref()
                        .is_none_or(|allowed| allowed.contains(&tool_spec.name))
                })
                .cloned()
                .collect();
            if !retrieval_attempted {
                retrieval_attempted = true;
                self.inject_retrieval_once(&mut req, skill_message_count);
            }
            iterations += 1;

            let mut proposed: Vec<ToolCall> = Vec::new();
            let usage_result = {
                let mut collect = |event: AiEvent| match event {
                    AiEvent::ToolProposed { call } => {
                        events(AiEvent::ToolProposed { call: call.clone() });
                        proposed.push(call);
                    }
                    other => events(other),
                };
                provider.run(&req, cancel, &mut collect)
            };
            let usage = match usage_result {
                Ok(usage) => usage,
                Err(ProtocolError::Cancelled) => return Ok(RunnerOutcome::Cancelled),
                Err(error) => return Err(error),
            };
            accumulate_usage(&mut accumulated, usage);

            if proposed.is_empty() {
                return Ok(RunnerOutcome::Completed { usage: accumulated });
            }

            for call in proposed {
                if tool_calls_made >= limits.max_tool_calls {
                    return Ok(RunnerOutcome::BudgetExhausted {
                        reason: "tool_calls".to_owned(),
                    });
                }
                // Catalog validation (unknown tool / non-object or
                // oversize arguments) runs BEFORE approval and
                // execution; failures abort the whole run.
                self.catalog.validate_call(&call, &call_limits)?;
                // Skill enforcement layer: catalog validation is
                // against the full catalog, not the offered list,
                // so the active skills' allowed union is gated
                // here too — a filtered-out (but in-catalog) tool
                // aborts the run before staging/approval/execution.
                if let Some(allowed) = &skill_allowed_tools
                    && !allowed.contains(&call.tool)
                {
                    return Err(ProtocolError::ToolNotAllowedBySkills(call.tool.clone()));
                }
                tool_calls_made += 1;

                if let CallProcessed::Cancelled =
                    self.process_call(&call, &mut req, executor, approver, events)?
                {
                    return Ok(RunnerOutcome::Cancelled);
                }
            }
        }
    }

    /// Activate the configured skills once (module docs,
    /// "Skills"): resolve the active names in order (the first
    /// unknown name is [`ProtocolError::UnknownSkill`], raised
    /// before any provider call), prepend their system prompts
    /// to `req.messages`, and return how many messages were
    /// injected (the retrieved-context insertion offset) plus
    /// the allowed-tool union (`None` = unrestricted: no config,
    /// no resolved skills, or a skill with an empty `tools`
    /// list). With no [`SkillConfig`] this is a no-op returning
    /// `(0, None)`, leaving `req` unchanged.
    fn apply_skills_once(
        &self,
        req: &mut AiRunRequest,
    ) -> Result<(usize, Option<BTreeSet<String>>), ProtocolError> {
        let Some(config) = &self.skills else {
            return Ok((0, None));
        };
        let resolved = config.registry.resolve_active(&config.active)?;
        let allowed = allowed_tool_names(&resolved);
        let messages: Vec<ChatMessage> = resolved
            .iter()
            .map(|manifest| manifest.to_chat_message())
            .collect();
        let count = messages.len();
        req.messages.splice(0..0, messages);
        Ok((count, allowed))
    }

    /// Inject retrieved context at `insert_at` in `req.messages`
    /// (module docs, "Retrieved context"): query = latest user
    /// message, at most `top_k` hits, nothing injected when
    /// retrieval is disabled, the request has no user message, or
    /// the context is empty. `insert_at` is the skill-message
    /// count, so retrieved context lands after any injected
    /// skill prompts and at position 0 exactly as before when no
    /// skills are active. `retrieve`/`context_for` are
    /// infallible in the current `Retriever` API and there is no
    /// runner event variant for retrieval, so retrieval can never
    /// fail or annotate a run here — failure to find anything is
    /// simply no injection. The caller guarantees this runs at
    /// most once per run (first provider round only); the inserted
    /// message then persists in `req.messages` like any other.
    fn inject_retrieval_once(&self, req: &mut AiRunRequest, insert_at: usize) {
        let Some(config) = &self.retrieval else {
            return;
        };
        let Some(query) = req
            .messages
            .iter()
            .rev()
            .find(|message| message.role == ChatRole::User)
            .map(|message| message.content.clone())
        else {
            return;
        };
        let context = config.retriever.context_for(&query, config.top_k);
        if context.is_empty() {
            return;
        }
        req.messages.insert(insert_at, context.to_chat_message());
    }

    /// Stage → approve-or-reject → execute-or-fail for one
    /// already-validated call, emitting the transition events and
    /// appending the feedback messages to `req` (see the module
    /// docs). Returns [`CallProcessed::Cancelled`] only when the
    /// executor itself reported cancellation.
    fn process_call(
        &self,
        call: &ToolCall,
        req: &mut AiRunRequest,
        executor: &mut dyn ToolExecutor,
        approver: &mut dyn ProposalApprover,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<CallProcessed, ProtocolError> {
        let Some(spec) = self.catalog.get(&call.tool) else {
            return Err(ProtocolError::UnknownTool(call.tool.clone()));
        };
        let mut proposal = ToolProposal::new(call.clone(), spec, WorldRevision(0), req.run_id);
        proposal.stage()?;
        events(AiEvent::ToolStaged {
            call_id: call.id.clone(),
        });

        match approver.decide(&proposal) {
            ApprovalDecision::Approve => {
                // Explicit approval path: approve() allows any risk
                // from Staged and ignores the policy argument (see
                // ToolProposal::approve docs), so the default policy
                // is passed.
                proposal.approve(&ApprovalPolicy::default())?;
                events(AiEvent::ToolApproved {
                    call_id: call.id.clone(),
                });
            }
            ApprovalDecision::Reject => {
                proposal.reject()?;
                events(AiEvent::ToolRejected {
                    call_id: call.id.clone(),
                });
                let result = ToolResult {
                    call_id: call.id.clone(),
                    ok: false,
                    output: serde_json::json!({"error": "approval required"}),
                    error: Some("approval required".to_owned()),
                };
                push_feedback(req, call, &result);
                return Ok(CallProcessed::Done);
            }
        }

        match executor.execute(call, spec) {
            Ok(result) => {
                proposal.mark_executed(&result)?;
                events(AiEvent::ToolExecuted {
                    result: result.clone(),
                });
                push_feedback(req, call, &result);
                Ok(CallProcessed::Done)
            }
            Err(ProtocolError::Cancelled) => Ok(CallProcessed::Cancelled),
            Err(error) => {
                let message = error.to_string();
                proposal.mark_failed(&message)?;
                let result = ToolResult {
                    call_id: call.id.clone(),
                    ok: false,
                    output: serde_json::json!({"error": message.clone()}),
                    error: Some(message),
                };
                events(AiEvent::ToolExecuted {
                    result: result.clone(),
                });
                push_feedback(req, call, &result);
                Ok(CallProcessed::Done)
            }
        }
    }
}

/// Disposition of one processed call (see
/// [`AiRunner::process_call`]).
enum CallProcessed {
    /// Feedback was appended; the run continues with the next call.
    Done,
    /// The executor reported cancellation; the run stops.
    Cancelled,
}

/// Fold one provider round's `usage` into `accumulated`: token and
/// call counts saturate-add; cost sums only reported costs and
/// stays `None` when no round reported one.
fn accumulate_usage(accumulated: &mut UsageReport, usage: UsageReport) {
    accumulated.prompt_tokens = accumulated
        .prompt_tokens
        .saturating_add(usage.prompt_tokens);
    accumulated.completion_tokens = accumulated
        .completion_tokens
        .saturating_add(usage.completion_tokens);
    accumulated.tool_calls = accumulated.tool_calls.saturating_add(usage.tool_calls);
    accumulated.estimated_cost_usd =
        match (accumulated.estimated_cost_usd, usage.estimated_cost_usd) {
            (Some(total), Some(round)) => Some(total + round),
            (Some(total), None) => Some(total),
            (None, round) => round,
        };
}

/// Append the synthesised assistant echo and the tool message for
/// one processed call (see the module docs for why the echo is an
/// approximation in v1).
fn push_feedback(req: &mut AiRunRequest, call: &ToolCall, result: &ToolResult) {
    req.messages.push(ChatMessage {
        role: ChatRole::Assistant,
        content: format!("called {}({})", call.tool, call.arguments),
    });
    req.messages.push(ChatMessage {
        role: ChatRole::Tool,
        content: result_json(result),
    });
}

/// Serialize a tool result for the tool message. A serialization
/// failure (not reachable for well-formed `ToolResult` values,
/// whose payloads are JSON values) degrades to a static error
/// object rather than aborting the run.
fn result_json(result: &ToolResult) -> String {
    serde_json::to_string(result)
        .unwrap_or_else(|_| "{\"error\":\"result serialization failed\"}".to_owned())
}
