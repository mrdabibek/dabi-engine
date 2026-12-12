//! Deterministic AI eval suite for the generic multi-turn host
//! loop ([`AiRunner`], spec §10.6 eval harness): eight named golden
//! scenarios (E1–E8) pinning the runner contracts a host relies on —
//! text-only completion, approved/rejected mutation gating, budget
//! gates, retrieval inject-once, malformed tool output, and
//! cancellation. Every expectation is exact where the underlying
//! semantics are exact (call sequences, counts, event order, final
//! usage); tool-result JSON fed back to the provider is parsed and
//! compared by field, so key ordering in the serialised message is
//! not part of the golden.
//!
//! Boundary (intentional): these evals assert **protocol-level
//! runner contracts only**, against the default catalog
//! ([`default_catalog`]). The editor bridge executing an approved
//! `transaction.apply`/`transaction.undo` on the main thread, and
//! any journal commit/diff computation, are host-side concerns not
//! exercised here — [`StubExecutor`] records the call the runner
//! let through and returns a canned result, exactly the seam the
//! real executor sits behind. Two documented v1 limits shape the
//! goldens: the [`AiProvider`] trait returns only a
//! [`UsageReport`], so a text-only round's assistant text is
//! provider-internal (the runner completes with the accumulated
//! usage, which is what E1/E2 pin), and the runner never emits
//! `RunStarted`/`RunFinished` (host-owned lifecycle), so no golden
//! expects them.
//!
//! The `StubProvider`/`StubExecutor`/recording approver below are
//! explicitly-labeled **test doubles** (spec §10.6: deterministic
//! mocks in tests only), mirroring `tests/runner_loop.rs` and
//! `tests/runner_retrieval.rs`. No network, no sleeps; the E6
//! fixture tree lives under `std::env::temp_dir()` and is removed
//! on drop.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, ApprovalDecision, CancellationToken,
    ChatMessage, ChatRole, ModelConfig, PermissionRequirement, ProposalApprover, ProtocolError,
    ProviderCapabilities, RetrievalConfig, Retriever, RunnerLimits, RunnerOutcome, ToolCall,
    ToolExecutor, ToolProposal, ToolResult, ToolRisk, ToolSpec, UsageReport, default_catalog,
};
use serde_json::{Value, json};

/// Distinctive E6 fixture line: `zelkova`/`quonset` occur only here
/// (mirrors `tests/runner_retrieval.rs`).
const MARKER: &str = "zelkova quonset decision markerline alpha";

/// The default catalog's tool names in offered order: the runner
/// refreshes `req.tools` from its `BTreeMap`-backed catalog each
/// round, so the order is name-sorted and deterministic.
const EXPECTED_OFFERED_NAMES: [&str; 21] = [
    "asset.inspect",
    "asset.plan_import",
    "build.export",
    "build.plan",
    "docs.search",
    "logs.query",
    "material.plan",
    "pie.run",
    "profiler.read",
    "project.describe",
    "project.search",
    "scene.inspect",
    "scene.plan",
    "schema.describe",
    "script.diagnose",
    "script.stage_patch",
    "skill.inspect",
    "test.run",
    "transaction.apply",
    "transaction.preview",
    "transaction.undo",
];

fn call(id: &str, tool: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: id.to_owned(),
        tool: tool.to_owned(),
        arguments,
    }
}

fn usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    tool_calls: u32,
    cost: Option<f64>,
) -> UsageReport {
    UsageReport {
        prompt_tokens,
        completion_tokens,
        tool_calls,
        estimated_cost_usd: cost,
    }
}

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: content.to_owned(),
    }
}

/// A request over one user message (tools intentionally empty: the
/// runner refreshes them from its catalog each round).
fn eval_request(user_content: &str) -> AiRunRequest {
    AiRunRequest {
        run_id: AiRunId(1),
        model: ModelConfig {
            provider_id: "stub-eval-provider".to_owned(),
            model: "stub-1".to_owned(),
            endpoint: String::new(),
            local_only: true,
        },
        messages: vec![user_message(user_content)],
        tools: Vec::new(),
    }
}

/// TEST DOUBLE (explicitly labeled, tests only): a scripted
/// provider mirroring `tests/runner_loop.rs`. Each `run` records
/// the request snapshot, emits `ToolProposed` for the next scripted
/// round (an empty round — or an exhausted script — is a text-only
/// round: the v1 trait surfaces no assistant text, only usage),
/// and returns the next scripted usage (zero once exhausted).
struct StubProvider {
    rounds: VecDeque<Vec<ToolCall>>,
    usages: VecDeque<UsageReport>,
    requests: Vec<AiRunRequest>,
}

impl StubProvider {
    fn new(rounds: Vec<Vec<ToolCall>>, usages: Vec<UsageReport>) -> Self {
        Self {
            rounds: rounds.into(),
            usages: usages.into(),
            requests: Vec::new(),
        }
    }

    fn call_count(&self) -> usize {
        self.requests.len()
    }
}

impl AiProvider for StubProvider {
    fn id(&self) -> &'static str {
        "stub-eval-provider"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: false,
            tool_calling: true,
            structured_output: false,
            vision: false,
            max_context_tokens: 8192,
        }
    }

    fn run(
        &mut self,
        req: &AiRunRequest,
        _cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<UsageReport, ProtocolError> {
        self.requests.push(req.clone());
        let round = self.rounds.pop_front().unwrap_or_default();
        for proposed in round {
            events(AiEvent::ToolProposed { call: proposed });
        }
        Ok(self.usages.pop_front().unwrap_or_default())
    }
}

/// TEST DOUBLE (explicitly labeled, tests only): records every
/// executed call (and the spec name it was handed) and answers
/// `ok` with a per-tool canned output, defaulting to an echo of
/// the tool name.
struct StubExecutor {
    calls: Vec<ToolCall>,
    spec_names: Vec<String>,
    outputs: BTreeMap<String, Value>,
}

impl StubExecutor {
    fn new() -> Self {
        Self {
            calls: Vec::new(),
            spec_names: Vec::new(),
            outputs: BTreeMap::new(),
        }
    }
}

impl ToolExecutor for StubExecutor {
    fn execute(&mut self, call: &ToolCall, spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        self.calls.push(call.clone());
        self.spec_names.push(spec.name.clone());
        let output = self
            .outputs
            .get(&call.tool)
            .cloned()
            .unwrap_or_else(|| json!({"tool": call.tool}));
        Ok(ToolResult {
            call_id: call.id.clone(),
            ok: true,
            output,
            error: None,
        })
    }
}

/// TEST DOUBLE (explicitly labeled, tests only): a recording
/// [`ProposalApprover`] mirroring `tests/runner_loop.rs`. Records
/// the call id + risk of every proposal consulted about and
/// answers from a fixed decision (a single-decision queue repeats
/// its decision, matching the `always` shape there).
struct RecordingApprover {
    decisions: VecDeque<ApprovalDecision>,
    consulted: Vec<(String, ToolRisk)>,
}

impl RecordingApprover {
    fn always(decision: ApprovalDecision) -> Self {
        Self {
            decisions: VecDeque::from([decision]),
            consulted: Vec::new(),
        }
    }
}

impl ProposalApprover for RecordingApprover {
    fn decide(&mut self, proposal: &ToolProposal) -> ApprovalDecision {
        self.consulted
            .push((proposal.call.id.clone(), proposal.risk));
        if self.decisions.len() == 1 {
            self.decisions[0]
        } else {
            self.decisions
                .pop_front()
                .unwrap_or(ApprovalDecision::Reject)
        }
    }
}

/// Run one eval case through `run_with_approver`, collecting events.
fn run_eval(
    runner: &mut AiRunner,
    provider: &mut StubProvider,
    executor: &mut StubExecutor,
    approver: &mut RecordingApprover,
    limits: &RunnerLimits,
    cancel: &CancellationToken,
    req: AiRunRequest,
) -> (Result<RunnerOutcome, ProtocolError>, Vec<AiEvent>) {
    let mut events = Vec::new();
    let result = runner.run_with_approver(
        provider,
        executor,
        req,
        approver,
        limits,
        cancel,
        &mut |event| {
            events.push(event);
        },
    );
    (result, events)
}

/// Variant names of `events`, for exact order assertions.
fn event_kinds(events: &[AiEvent]) -> Vec<&'static str> {
    events
        .iter()
        .map(|event| match event {
            AiEvent::RunStarted { .. } => "RunStarted",
            AiEvent::ToolProposed { .. } => "ToolProposed",
            AiEvent::ToolStaged { .. } => "ToolStaged",
            AiEvent::ToolApproved { .. } => "ToolApproved",
            AiEvent::ToolRejected { .. } => "ToolRejected",
            AiEvent::ToolExecuted { .. } => "ToolExecuted",
            AiEvent::RunFinished { .. } => "RunFinished",
        })
        .collect()
}

/// The tool message appended for the first processed call in a
/// recorded request, parsed as JSON.
fn first_tool_message(req: &AiRunRequest) -> Value {
    let content = req
        .messages
        .iter()
        .find(|message| message.role == ChatRole::Tool)
        .map(|message| message.content.clone())
        .expect("round 2 request must carry a tool message");
    serde_json::from_str(&content).expect("tool message must be result JSON")
}

/// Monotonic counter making every E6 fixture directory unique even
/// within one test-binary process run.
static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temporary fixture tree, removed from disk on drop (mirrors
/// `tests/runner_retrieval.rs`).
struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let sequence = FIXTURE_COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let root = std::env::temp_dir().join(format!(
            "dabi-ai-eval-retrieval-{name}-{}-{nanos}-{sequence}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("fixture root must be creatable");
        Self { root }
    }

    /// Write `content` to `relative` under the fixture root,
    /// creating parent directories as needed.
    fn write(&self, relative: &str, content: &str) {
        let path = self.root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("fixture parent must be creatable");
        }
        fs::write(&path, content).expect("fixture file must be writable");
    }

    /// A fixture whose `PROGRESS.md` carries [`MARKER`] on line 3.
    fn with_progress(name: &str) -> Self {
        let fixture = Self::new(name);
        fixture.write(
            "PROGRESS.md",
            "# Progress ledger\n\
             filler before the decision\n\
             zelkova quonset decision markerline alpha\n\
             trailing filler after the decision\n",
        );
        fixture
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The retrieved system messages in `req`: system messages carrying
/// the fixture marker snippet.
fn retrieved_messages(req: &AiRunRequest) -> Vec<&ChatMessage> {
    req.messages
        .iter()
        .filter(|message| message.role == ChatRole::System && message.content.contains(MARKER))
        .collect()
}

/// E1 — ask, text-only: the provider answers with no tool calls.
/// Pin: exactly one provider round, `Completed` with that round's
/// usage, no staged proposals (so the recording approver is never
/// consulted — in either entry point consultation is per staged
/// proposal), executor untouched, no events. The round-1 request
/// also pins the runner's catalog refresh: offered tools are the
/// 21 default-catalog specs in name order, and the conversation is
/// byte-identical to the caller's (no feedback appended).
#[test]
fn eval_e1_ask_readonly_text_only_completes_without_approver_or_executor() {
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(vec![vec![]], vec![usage(12, 4, 0, None)]);
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
        eval_request("What is the status of this project?"),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::Completed {
            usage: usage(12, 4, 0, None),
        })
    );
    assert_eq!(provider.call_count(), 1);
    assert_eq!(
        provider.requests[0].messages,
        [user_message("What is the status of this project?")],
        "text-only round leaves the conversation unchanged"
    );
    let offered: Vec<&str> = provider.requests[0]
        .tools
        .iter()
        .map(|tool_spec| tool_spec.name.as_str())
        .collect();
    assert_eq!(offered, EXPECTED_OFFERED_NAMES);
    assert!(
        approver.consulted.is_empty(),
        "no staged proposals -> approver never consulted"
    );
    assert_eq!(executor.calls.len(), 0);
    assert!(events.is_empty(), "runner emits nothing for a text round");
}

/// E2 — build, approve, execute: the provider proposes
/// `transaction.apply` (default-catalog `LocalMutation` /
/// `MutationConsent`, required args `plan_id` + `base_revision`);
/// the recording approver approves. Pin: executor called exactly
/// once with the proposed call (args asserted field-wise and by
/// full equality), approver consulted once at `LocalMutation`,
/// the canned result fed back in round 2's tool message with the
/// synthesised assistant echo, and `Completed` usage is the exact
/// cross-round sum (a reported cost survives a later cost-less
/// round).
#[test]
fn eval_e2_build_approve_execute_transaction_apply_feeds_result_back() {
    let arguments = json!({"plan_id": "eval-plan-1", "base_revision": 7});
    let proposed = call("eval-call-1", "transaction.apply", arguments.clone());
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(
        vec![vec![proposed.clone()], vec![]],
        vec![usage(20, 9, 1, Some(0.02)), usage(30, 4, 0, None)],
    );
    let mut executor = StubExecutor::new();
    executor
        .outputs
        .insert("transaction.apply".to_owned(), json!({"revision": 8}));
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
        eval_request("apply eval-plan-1"),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::Completed {
            usage: usage(50, 13, 1, Some(0.02)),
        })
    );
    assert_eq!(provider.call_count(), 2);
    // The catalog spec offered for the mutation the provider named.
    let apply_spec = provider.requests[0]
        .tools
        .iter()
        .find(|tool_spec| tool_spec.name == "transaction.apply")
        .expect("round 1 must offer transaction.apply");
    assert_eq!(apply_spec.risk, ToolRisk::LocalMutation);
    assert_eq!(
        apply_spec.required_permission,
        PermissionRequirement::MutationConsent
    );
    assert_eq!(
        apply_spec.input_schema["required"],
        json!(["plan_id", "base_revision"])
    );
    // Executor saw exactly the proposed call, once.
    assert_eq!(executor.calls, [proposed]);
    assert_eq!(executor.spec_names, ["transaction.apply"]);
    assert_eq!(executor.calls[0].arguments["plan_id"], json!("eval-plan-1"));
    assert_eq!(executor.calls[0].arguments["base_revision"], json!(7));
    assert_eq!(
        approver.consulted,
        [("eval-call-1".to_owned(), ToolRisk::LocalMutation)]
    );
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
    match &events[3] {
        AiEvent::ToolExecuted { result } => {
            assert!(result.ok);
            assert_eq!(result.call_id, "eval-call-1");
            assert_eq!(result.output, json!({"revision": 8}));
            assert_eq!(result.error, None);
        }
        other => panic!("expected ToolExecuted, got {other:?}"),
    }
    // Round 2 carries the echo + the executor result fed back.
    let round_two = &provider.requests[1];
    assert_eq!(round_two.messages.len(), 3);
    assert_eq!(round_two.messages[0], user_message("apply eval-plan-1"));
    assert_eq!(round_two.messages[1].role, ChatRole::Assistant);
    assert_eq!(
        round_two.messages[1].content,
        format!(
            "called transaction.apply({})",
            serde_json::to_string(&arguments).expect("arguments must serialise")
        )
    );
    assert_eq!(round_two.messages[2].role, ChatRole::Tool);
    let tool_json = first_tool_message(round_two);
    assert_eq!(tool_json["ok"], json!(true));
    assert_eq!(tool_json["call_id"], json!("eval-call-1"));
    assert_eq!(tool_json["output"], json!({"revision": 8}));
    assert_eq!(tool_json["error"], Value::Null);
}

/// E3 — build, reject, no execute: same `transaction.apply`
/// proposal, recording approver rejects. Pin: executor never
/// called, the run does not abort (round 2 still happens and the
/// run completes within budget), and the rejection is fed back to
/// the provider as the documented synthetic tool result
/// (`ok: false`, `{"error": "approval required"}` output and error
/// string).
#[test]
fn eval_e3_build_reject_no_execute_rejection_fed_back() {
    let proposed = call(
        "eval-call-1",
        "transaction.apply",
        json!({"plan_id": "eval-plan-1", "base_revision": 7}),
    );
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(
        vec![vec![proposed], vec![]],
        vec![usage(6, 3, 1, None), usage(4, 2, 0, None)],
    );
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Reject);

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
        eval_request("apply eval-plan-1"),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::Completed {
            usage: usage(10, 5, 1, None),
        })
    );
    assert_eq!(provider.call_count(), 2, "rejection does not abort the run");
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolRejected"]
    );
    assert_eq!(
        executor.calls.len(),
        0,
        "rejected call must never reach the executor"
    );
    assert_eq!(
        approver.consulted,
        [("eval-call-1".to_owned(), ToolRisk::LocalMutation)]
    );
    let round_two = &provider.requests[1];
    assert_eq!(round_two.messages.len(), 3);
    assert_eq!(round_two.messages[1].role, ChatRole::Assistant);
    assert!(
        round_two.messages[1]
            .content
            .starts_with("called transaction.apply("),
        "assistant echo names the rejected call: {}",
        round_two.messages[1].content
    );
    let tool_json = first_tool_message(round_two);
    assert_eq!(tool_json["ok"], json!(false));
    assert_eq!(tool_json["call_id"], json!("eval-call-1"));
    assert_eq!(tool_json["output"], json!({"error": "approval required"}));
    assert_eq!(tool_json["error"], json!("approval required"));
}

/// E4 — budget, iterations: the provider proposes a read-only call
/// every round and `max_iterations` is 2. Pin: the run stops at
/// the iteration-top gate with `Ok(BudgetExhausted { reason:
/// "iterations" })` (not an `Err`), after exactly 2 provider
/// rounds and 2 executions; scripted rounds 3–4 are never consumed.
#[test]
fn eval_e4_budget_iterations_stops_after_two_rounds() {
    let search = |id: &str| call(id, "project.search", json!({"query": "eval"}));
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(
        vec![
            vec![search("eval-call-1")],
            vec![search("eval-call-2")],
            vec![search("eval-call-3")],
            vec![search("eval-call-4")],
        ],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);
    let limits = RunnerLimits {
        max_iterations: 2,
        ..RunnerLimits::default()
    };

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &limits,
        &CancellationToken::new(),
        eval_request("keep searching"),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::BudgetExhausted {
            reason: "iterations".to_owned(),
        })
    );
    assert_eq!(provider.call_count(), 2);
    assert_eq!(
        executor.calls,
        [search("eval-call-1"), search("eval-call-2")]
    );
    assert_eq!(
        approver.consulted,
        [
            ("eval-call-1".to_owned(), ToolRisk::ReadOnly),
            ("eval-call-2".to_owned(), ToolRisk::ReadOnly),
        ]
    );
    assert_eq!(
        event_kinds(&events),
        [
            "ToolProposed",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted",
            "ToolProposed",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted",
        ]
    );
}

/// E5 — budget, tool calls: `max_tool_calls: 1` and the provider
/// proposes two calls in one turn. Pin the mid-round semantics:
/// the first call is validated, approved and executed; the gate
/// trips before the second call is processed (the turn is not
/// rejected wholesale and partial progress stands), ending the
/// run with `Ok(BudgetExhausted { reason: "tool_calls" })`. Both
/// proposals were forwarded at collection time, so the event
/// golden starts with two `ToolProposed` entries but only one
/// staged/approved/executed triple.
#[test]
fn eval_e5_budget_toolcalls_executes_only_first_of_two_proposals() {
    let first = call("eval-call-1", "project.search", json!({"query": "alpha"}));
    let second = call("eval-call-2", "project.search", json!({"query": "beta"}));
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(vec![vec![first.clone(), second]], Vec::new());
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);
    let limits = RunnerLimits {
        max_tool_calls: 1,
        ..RunnerLimits::default()
    };

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &limits,
        &CancellationToken::new(),
        eval_request("search alpha then beta"),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::BudgetExhausted {
            reason: "tool_calls".to_owned(),
        })
    );
    assert_eq!(provider.call_count(), 1);
    assert_eq!(executor.calls, [first], "only the first proposal executes");
    assert_eq!(
        approver.consulted,
        [("eval-call-1".to_owned(), ToolRisk::ReadOnly)],
        "second proposal is never staged or consulted about"
    );
    assert_eq!(
        event_kinds(&events),
        [
            "ToolProposed",
            "ToolProposed",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted",
        ]
    );
}

/// E6 — retrieval injected once: with a [`RetrievalConfig`] over a
/// temp-dir fixture (mirroring `tests/runner_retrieval.rs`), a
/// two-round read-only flow pins the suite-level integration
/// contract: the retrieved system message sits at position 0 of
/// round 1, names its source file, and round 2 carries that same
/// single copy byte-identical (never a second injection), above
/// user/assistant/tool messages in that order.
#[test]
fn eval_e6_retrieval_injected_once_at_position_zero_across_rounds() {
    let fixture = Fixture::with_progress("eval-injected-once");
    let retriever = Arc::new(Retriever::build(&fixture.root).expect("fixture must build"));
    let mut runner =
        AiRunner::with_retrieval(default_catalog(), RetrievalConfig::new(retriever, 3));
    assert_eq!(runner.retrieval().map(|config| config.top_k), Some(3));
    let search_call = call("eval-call-1", "project.search", json!({"query": "zelkova"}));
    let mut provider = StubProvider::new(
        vec![vec![search_call.clone()], vec![]],
        vec![usage(10, 5, 1, None)],
    );
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);

    let (result, _events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
        eval_request("summarise the zelkova quonset decision"),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::Completed {
            usage: usage(10, 5, 1, None),
        })
    );
    assert_eq!(provider.call_count(), 2);
    assert_eq!(executor.calls, [search_call]);
    // `run_with_approver` consults the approver for every staged
    // proposal, read-only included (documented runner semantics;
    // auto-approval there is the approver's own logic).
    assert_eq!(
        approver.consulted,
        [("eval-call-1".to_owned(), ToolRisk::ReadOnly)]
    );

    let round_one = &provider.requests[0];
    assert_eq!(
        round_one.messages.len(),
        2,
        "injected system + original user"
    );
    assert_eq!(round_one.messages[0].role, ChatRole::System);
    assert!(
        round_one.messages[0].content.contains(MARKER),
        "system message must carry the retrieved snippet:\n{}",
        round_one.messages[0].content
    );
    assert!(
        round_one.messages[0].content.contains("PROGRESS.md"),
        "system message must name the source file:\n{}",
        round_one.messages[0].content
    );
    assert_eq!(retrieved_messages(round_one).len(), 1);

    let round_two = &provider.requests[1];
    assert_eq!(round_two.messages.len(), 4, "system + user + echo + tool");
    let roles: Vec<ChatRole> = round_two
        .messages
        .iter()
        .map(|message| message.role)
        .collect();
    assert_eq!(
        roles,
        [
            ChatRole::System,
            ChatRole::User,
            ChatRole::Assistant,
            ChatRole::Tool
        ]
    );
    assert_eq!(
        retrieved_messages(round_two).len(),
        1,
        "round 2 must not duplicate the retrieved system message"
    );
    assert_eq!(
        retrieved_messages(round_two)[0].content,
        retrieved_messages(round_one)[0].content,
        "round 2 carries the round-1 injected message unchanged"
    );
}

/// E7 — malformed provider output: the stub emits a raw proposed
/// call whose `arguments` are a JSON string (`"{not json"`), not
/// an object. Pin the runner-side catalog validation layer:
/// `ToolCatalog::validate_call` rejects it before staging, so the
/// run errors deterministically with
/// `InvalidArguments("tool arguments must be a JSON object")`, the
/// approver is never consulted, the executor is untouched, and the
/// only event is the forwarded proposal — no panic. (The real
/// provider adapter rejects non-JSON/non-object wire arguments
/// earlier, in its own parse layer, before emitting any proposal;
/// this eval pins the defence-in-depth layer for tool-call
/// producers that bypass that parsing.)
#[test]
fn eval_e7_malformed_provider_output_errors_before_approval_or_execution() {
    let proposed = call("eval-call-1", "transaction.apply", json!("{not json"));
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(vec![vec![proposed.clone()]], Vec::new());
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
        eval_request("apply eval-plan-1"),
    );

    assert_eq!(
        result,
        Err(ProtocolError::InvalidArguments(
            "tool arguments must be a JSON object".to_owned(),
        ))
    );
    assert_eq!(provider.call_count(), 1);
    assert_eq!(event_kinds(&events), ["ToolProposed"]);
    match &events[0] {
        AiEvent::ToolProposed { call } => assert_eq!(*call, proposed),
        other => panic!("expected forwarded ToolProposed, got {other:?}"),
    }
    assert!(
        approver.consulted.is_empty(),
        "validation precedes staging/approval"
    );
    assert_eq!(executor.calls.len(), 0);
}

/// E8 — cancel: the token is cancelled before the run starts.
/// Pin the loop-top gate order (cancellation first): the run
/// returns `Ok(RunnerOutcome::Cancelled)` having made zero
/// provider calls (the scripted round is never consumed), with
/// the approver unconsulted, the executor untouched, and no
/// events emitted.
#[test]
fn eval_e8_cancel_preset_token_aborts_before_any_provider_call() {
    let mut runner = AiRunner::new(default_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call(
            "eval-call-1",
            "project.search",
            json!({"query": "x"}),
        )]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver = RecordingApprover::always(ApprovalDecision::Approve);
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(cancel.is_cancelled());

    let (result, events) = run_eval(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &cancel,
        eval_request("search first"),
    );

    assert_eq!(result, Ok(RunnerOutcome::Cancelled));
    assert_eq!(provider.call_count(), 0, "loop-top check precedes provider");
    assert!(
        approver.consulted.is_empty(),
        "cancellation at loop top must not reach approval"
    );
    assert_eq!(executor.calls.len(), 0);
    assert!(events.is_empty(), "cancellation emits nothing extra");
}
