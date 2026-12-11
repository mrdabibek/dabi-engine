//! Integration tests for the generic multi-turn host loop
//! ([`AiRunner`]): happy path, approval rejection/staging policy,
//! executor failure feeding, cancellation, budget gates, catalog
//! validation failures, event forwarding, and (behind
//! `provider-ureq`) a loopback end-to-end run through the real
//! [`OpenAiCompatibleProvider`](dabi_ai_protocol::OpenAiCompatibleProvider).
//!
//! The `StubProvider`/`StubExecutor` below are explicitly-labeled
//! **test doubles** (spec §10.6: deterministic mocks in tests only).
//! The loopback server is test-only infrastructure on 127.0.0.1; no
//! external network is touched.

use std::collections::{BTreeMap, VecDeque};

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, ApprovalDecision, ApprovalPolicy,
    CancellationToken, ChatRole, ModelConfig, PermissionRequirement, PolicyApprover,
    ProposalApprover, ProtocolError, ProviderCapabilities, RunnerLimits, RunnerOutcome, ToolCall,
    ToolCatalog, ToolExecutor, ToolProposal, ToolResult, ToolRisk, ToolSpec, UsageReport,
};
use serde_json::{Value, json};

/// Build a minimal valid spec for runner tests.
fn spec_named(name: &str, risk: ToolRisk) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: format!("test spec for {name}"),
        input_schema: json!({"type": "object", "properties": {}, "required": []}),
        output_schema: json!({"type": "object", "properties": {}, "required": []}),
        risk,
        required_permission: PermissionRequirement::required_for(risk),
    }
}

/// Catalog with one tool per relevant risk class.
fn test_catalog() -> ToolCatalog {
    let mut catalog = ToolCatalog::new();
    for tool_spec in [
        spec_named("project.search", ToolRisk::ReadOnly),
        spec_named("scene.plan", ToolRisk::StageOnly),
        spec_named("transaction.apply", ToolRisk::LocalMutation),
    ] {
        catalog.register(tool_spec).expect("test spec registers");
    }
    catalog
}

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

/// A request whose (intentionally empty) `tools` the runner must
/// refresh from its catalog each round.
fn request() -> AiRunRequest {
    AiRunRequest {
        run_id: AiRunId(1),
        model: ModelConfig {
            provider_id: "stub-runner-provider".to_owned(),
            model: "stub-1".to_owned(),
            endpoint: String::new(),
            local_only: true,
        },
        messages: vec![dabi_ai_protocol::ChatMessage {
            role: ChatRole::User,
            content: "do it".to_owned(),
        }],
        tools: Vec::new(),
    }
}

/// TEST DOUBLE (explicitly labeled, tests only): a scripted
/// provider. Each `run` records the request snapshot, optionally
/// emits `RunStarted`, optionally cancels the token / errors, then
/// emits `ToolProposed` for the next scripted round (empty once
/// the script is exhausted, mirroring the real provider's
/// text-only round) and returns the next scripted usage (zero once
/// exhausted).
struct StubProvider {
    rounds: VecDeque<Vec<ToolCall>>,
    usages: VecDeque<UsageReport>,
    requests: Vec<AiRunRequest>,
    emit_run_started: bool,
    cancel_on_call: Option<usize>,
    cancelled_error_on_call: Option<usize>,
    error_on_call: Option<(usize, String)>,
}

impl StubProvider {
    fn new(rounds: Vec<Vec<ToolCall>>, usages: Vec<UsageReport>) -> Self {
        Self {
            rounds: rounds.into(),
            usages: usages.into(),
            requests: Vec::new(),
            emit_run_started: false,
            cancel_on_call: None,
            cancelled_error_on_call: None,
            error_on_call: None,
        }
    }

    fn call_count(&self) -> usize {
        self.requests.len()
    }
}

impl AiProvider for StubProvider {
    fn id(&self) -> &'static str {
        "stub-runner-provider"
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
        cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<UsageReport, ProtocolError> {
        self.requests.push(req.clone());
        let this_call = self.requests.len();
        if self.emit_run_started {
            events(AiEvent::RunStarted { run: req.run_id });
        }
        if self.cancelled_error_on_call == Some(this_call) {
            return Err(ProtocolError::Cancelled);
        }
        if let Some((call_number, message)) = &self.error_on_call
            && *call_number == this_call
        {
            return Err(ProtocolError::ProviderTransport(message.clone()));
        }
        if self.cancel_on_call == Some(this_call) {
            cancel.cancel();
        }
        let round = self.rounds.pop_front().unwrap_or_default();
        for proposed in round {
            events(AiEvent::ToolProposed { call: proposed });
        }
        Ok(self.usages.pop_front().unwrap_or_default())
    }
}

/// TEST DOUBLE behaviour for one tool name in [`StubExecutor`].
enum StubBehaviour {
    Ok(Value),
    Err(String),
    OkWrongCallId,
    Cancelled,
}

/// TEST DOUBLE (explicitly labeled, tests only): records every
/// executed call (and the spec risk it was handed) and answers
/// from a per-tool script, defaulting to an `ok` result echoing
/// the tool name.
struct StubExecutor {
    calls: Vec<ToolCall>,
    spec_names: Vec<String>,
    behaviours: BTreeMap<String, StubBehaviour>,
}

impl StubExecutor {
    fn new() -> Self {
        Self {
            calls: Vec::new(),
            spec_names: Vec::new(),
            behaviours: BTreeMap::new(),
        }
    }
}

impl ToolExecutor for StubExecutor {
    fn execute(&mut self, call: &ToolCall, spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        self.calls.push(call.clone());
        self.spec_names.push(spec.name.clone());
        match self.behaviours.get(&call.tool) {
            Some(StubBehaviour::Err(message)) => {
                Err(ProtocolError::ProviderTransport(message.clone()))
            }
            Some(StubBehaviour::Cancelled) => Err(ProtocolError::Cancelled),
            Some(StubBehaviour::OkWrongCallId) => Ok(ToolResult {
                call_id: "someone-else".to_owned(),
                ok: true,
                output: json!({}),
                error: None,
            }),
            Some(StubBehaviour::Ok(output)) => Ok(ToolResult {
                call_id: call.id.clone(),
                ok: true,
                output: output.clone(),
                error: None,
            }),
            None => Ok(ToolResult {
                call_id: call.id.clone(),
                ok: true,
                output: json!({"tool": call.tool}),
                error: None,
            }),
        }
    }
}

/// Run the runner with the shared test request, collecting events.
fn run_runner(
    runner: &mut AiRunner,
    provider: &mut StubProvider,
    executor: &mut StubExecutor,
    policy: ApprovalPolicy,
    limits: &RunnerLimits,
    cancel: &CancellationToken,
) -> (Result<RunnerOutcome, ProtocolError>, Vec<AiEvent>) {
    let mut events = Vec::new();
    let result = runner.run(
        provider,
        executor,
        request(),
        &policy,
        limits,
        cancel,
        &mut |event| {
            events.push(event);
        },
    );
    (result, events)
}

/// TEST DOUBLE (explicitly labeled, tests only): a scripted
/// [`ProposalApprover`]. Records the call id + risk of every
/// proposal it is consulted about and answers from a fixed
/// decision (or `Reject` once a decision queue runs out).
struct ScriptedApprover {
    decisions: VecDeque<ApprovalDecision>,
    consulted: Vec<(String, ToolRisk)>,
}

impl ScriptedApprover {
    fn always(decision: ApprovalDecision) -> Self {
        Self {
            decisions: VecDeque::from([decision]),
            consulted: Vec::new(),
        }
    }

    fn scripted<const N: usize>(decisions: [ApprovalDecision; N]) -> Self {
        Self {
            decisions: decisions.into(),
            consulted: Vec::new(),
        }
    }
}

impl ProposalApprover for ScriptedApprover {
    fn decide(&mut self, proposal: &ToolProposal) -> ApprovalDecision {
        self.consulted
            .push((proposal.call.id.clone(), proposal.risk));
        // A single-decision `always` approver repeats its decision;
        // a multi-decision queue pops in order, then defaults to
        // Reject. (Queue length distinguishes the two shapes.)
        if self.decisions.len() == 1 {
            self.decisions[0]
        } else {
            self.decisions
                .pop_front()
                .unwrap_or(ApprovalDecision::Reject)
        }
    }
}

/// Run the runner via `run_with_approver`, collecting events.
fn run_runner_with_approver(
    runner: &mut AiRunner,
    provider: &mut StubProvider,
    executor: &mut StubExecutor,
    approver: &mut dyn ProposalApprover,
    limits: &RunnerLimits,
    cancel: &CancellationToken,
) -> (Result<RunnerOutcome, ProtocolError>, Vec<AiEvent>) {
    let mut events = Vec::new();
    let result = runner.run_with_approver(
        provider,
        executor,
        request(),
        approver,
        limits,
        cancel,
        &mut |event| {
            events.push(event);
        },
    );
    (result, events)
}

fn read_only_call(id: &str) -> ToolCall {
    call(id, "project.search", json!({"query": "x"}))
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

#[test]
fn runner_limits_defaults_are_8_iterations_32_calls_unlimited_tokens() {
    let limits = RunnerLimits::default();
    assert_eq!(limits.max_iterations, 8);
    assert_eq!(limits.max_tool_calls, 32);
    assert_eq!(limits.max_total_tokens, 0);
}

#[test]
fn two_round_happy_path_executes_and_completes() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![read_only_call("call-1")]],
        vec![usage(10, 5, 1, Some(0.01)), usage(20, 3, 0, None)],
    );
    let mut executor = StubExecutor::new();
    executor.behaviours.insert(
        "project.search".to_owned(),
        StubBehaviour::Ok(json!({"matches": 2})),
    );

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::Completed {
            usage: usage(30, 8, 1, Some(0.01)),
        })
    );
    // Provider emits ToolProposed (forwarded once at collection);
    // the runner emits the remaining transitions in order.
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
    match &events[3] {
        AiEvent::ToolExecuted { result } => {
            assert!(result.ok);
            assert_eq!(result.call_id, "call-1");
            assert_eq!(result.output, json!({"matches": 2}));
        }
        other => panic!("expected ToolExecuted, got {other:?}"),
    }
    assert_eq!(executor.calls, vec![read_only_call("call-1")]);
    assert_eq!(executor.spec_names, ["project.search"]);

    assert_eq!(provider.call_count(), 2);
    // Round 1: runner refreshed tools from the catalog.
    let offered: Vec<&str> = provider.requests[0]
        .tools
        .iter()
        .map(|tool_spec| tool_spec.name.as_str())
        .collect();
    assert_eq!(
        offered,
        ["project.search", "scene.plan", "transaction.apply"]
    );
    // Round 2: synthesised assistant echo + tool result message.
    let round2 = &provider.requests[1];
    assert_eq!(round2.messages.len(), 3);
    assert_eq!(round2.messages[0].role, ChatRole::User);
    assert_eq!(round2.messages[1].role, ChatRole::Assistant);
    assert_eq!(
        round2.messages[1].content,
        "called project.search({\"query\":\"x\"})"
    );
    let tool_json = first_tool_message(round2);
    assert_eq!(tool_json["ok"], json!(true));
    assert_eq!(tool_json["call_id"], json!("call-1"));
    assert_eq!(tool_json["output"], json!({"matches": 2}));
}

#[test]
fn mutation_without_auto_approve_is_rejected_and_fed_back() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call(
            "call-1",
            "transaction.apply",
            json!({"plan_id": "p1", "base_revision": 7}),
        )]],
        vec![usage(4, 2, 1, None)],
    );
    let mut executor = StubExecutor::new();

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::Completed {
            usage: usage(4, 2, 1, None),
        })
    );
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolRejected"]
    );
    assert_eq!(
        executor.calls.len(),
        0,
        "rejected call must never reach the executor"
    );
    let tool_json = first_tool_message(&provider.requests[1]);
    assert_eq!(tool_json["ok"], json!(false));
    assert_eq!(
        tool_json["output"],
        json!({"error": "approval required"}),
        "rejection fed back as approval-required tool result"
    );
    assert_eq!(tool_json["error"], json!("approval required"));
}

#[test]
fn stage_tool_executes_when_policy_allows_stage() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call(
            "call-1",
            "scene.plan",
            json!({"operations": []}),
        )]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let policy = ApprovalPolicy {
        auto_approve_read_only: true,
        auto_approve_stage: true,
    };

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        policy,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
    assert_eq!(executor.calls.len(), 1);
    assert_eq!(executor.spec_names, ["scene.plan"]);
}

#[test]
fn approver_approve_stage_executes_executor() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call(
            "call-1",
            "scene.plan",
            json!({"operations": []}),
        )]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver = ScriptedApprover::always(ApprovalDecision::Approve);

    let (result, events) = run_runner_with_approver(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
    assert_eq!(executor.calls.len(), 1);
    assert_eq!(executor.spec_names, ["scene.plan"]);
    assert_eq!(
        approver.consulted,
        [("call-1".to_owned(), ToolRisk::StageOnly)]
    );
}

#[test]
fn approver_reject_stage_skips_executor_and_continues() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call(
            "call-1",
            "scene.plan",
            json!({"operations": []}),
        )]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver = ScriptedApprover::always(ApprovalDecision::Reject);

    let (result, events) = run_runner_with_approver(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 2, "run continues to a second round");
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
        [("call-1".to_owned(), ToolRisk::StageOnly)]
    );
    let tool_json = first_tool_message(&provider.requests[1]);
    assert_eq!(tool_json["ok"], json!(false));
    assert_eq!(tool_json["output"], json!({"error": "approval required"}));
    assert_eq!(tool_json["error"], json!("approval required"));
}

#[test]
fn approver_is_consulted_even_for_read_only_when_it_rejects_all() {
    // Pins run_with_approver semantics: EVERY staged proposal goes
    // through the approver (no policy shortcut inside this entry
    // point), so a reject-all approver blocks even ReadOnly tools.
    // Auto behaviour is obtained by using PolicyApprover instead.
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();
    let mut approver = ScriptedApprover::always(ApprovalDecision::Reject);

    let (result, events) = run_runner_with_approver(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolRejected"]
    );
    assert_eq!(executor.calls.len(), 0, "executor must never be called");
    assert_eq!(
        approver.consulted,
        [("call-1".to_owned(), ToolRisk::ReadOnly)]
    );
}

#[test]
fn approver_approve_mutation_executes_executor() {
    // Explicit approval allows any risk: approving a LocalMutation
    // proposal (never auto-approved by any policy) executes it.
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call(
            "call-1",
            "transaction.apply",
            json!({"plan_id": "p1", "base_revision": 7}),
        )]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver = ScriptedApprover::always(ApprovalDecision::Approve);

    let (result, events) = run_runner_with_approver(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
    assert_eq!(executor.calls.len(), 1);
    assert_eq!(executor.spec_names, ["transaction.apply"]);
    assert_eq!(
        approver.consulted,
        [("call-1".to_owned(), ToolRisk::LocalMutation)]
    );
}

#[test]
fn approver_scripted_decisions_apply_per_proposal_in_order() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![
            read_only_call("call-1"),
            call("call-2", "scene.plan", json!({"operations": []})),
        ]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver =
        ScriptedApprover::scripted([ApprovalDecision::Reject, ApprovalDecision::Approve]);

    let (result, events) = run_runner_with_approver(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        [
            "ToolProposed",
            "ToolProposed",
            "ToolStaged",
            "ToolRejected",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted"
        ]
    );
    assert_eq!(executor.calls.len(), 1, "only the approved call executes");
    assert_eq!(executor.calls[0].id, "call-2");
    assert_eq!(
        approver.consulted,
        [
            ("call-1".to_owned(), ToolRisk::ReadOnly),
            ("call-2".to_owned(), ToolRisk::StageOnly),
        ]
    );
}

#[test]
fn policy_approver_through_run_with_approver_matches_legacy_policy() {
    // PolicyApprover is how auto behaviour is obtained through
    // run_with_approver: under the default policy the read-only
    // call executes and the stage call is rejected, exactly as
    // run() with the same policy behaves (existing run() tests).
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![
            read_only_call("call-1"),
            call("call-2", "scene.plan", json!({"operations": []})),
        ]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let mut approver = PolicyApprover::new(ApprovalPolicy::default());

    let (result, events) = run_runner_with_approver(
        &mut runner,
        &mut provider,
        &mut executor,
        &mut approver,
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        [
            "ToolProposed",
            "ToolProposed",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted",
            "ToolStaged",
            "ToolRejected"
        ]
    );
    assert_eq!(executor.calls.len(), 1);
    assert_eq!(executor.calls[0].id, "call-1");
}

#[test]
fn executor_error_is_fed_back_as_failed_result_and_run_continues() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();
    executor.behaviours.insert(
        "project.search".to_owned(),
        StubBehaviour::Err("stub executor exploded".to_owned()),
    );

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
    match &events[3] {
        AiEvent::ToolExecuted { result } => {
            assert!(!result.ok);
            assert_eq!(
                result.error.as_deref(),
                Some("provider transport error: stub executor exploded")
            );
        }
        other => panic!("expected ToolExecuted, got {other:?}"),
    }
    assert_eq!(provider.call_count(), 2, "run continued to a second round");
    assert_eq!(executor.calls.len(), 1);
    let tool_json = first_tool_message(&provider.requests[1]);
    assert_eq!(tool_json["ok"], json!(false));
    assert!(
        tool_json["error"]
            .as_str()
            .expect("error string")
            .contains("stub executor exploded")
    );
}

#[test]
fn provider_cancelled_error_maps_to_outcome_cancelled() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    provider.cancelled_error_on_call = Some(1);
    let mut executor = StubExecutor::new();

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(result, Ok(RunnerOutcome::Cancelled));
    assert_eq!(provider.call_count(), 1);
    assert_eq!(executor.calls.len(), 0);
    assert_eq!(events.len(), 0, "cancellation emits nothing extra");
}

#[test]
fn preset_cancel_never_calls_provider() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();
    let cancel = CancellationToken::new();
    cancel.cancel();

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &cancel,
    );

    assert_eq!(result, Ok(RunnerOutcome::Cancelled));
    assert_eq!(provider.call_count(), 0, "loop-top check precedes provider");
    assert_eq!(executor.calls.len(), 0);
    assert_eq!(events.len(), 0);
}

#[test]
fn cancel_during_round_one_prevents_round_two() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![
            vec![read_only_call("call-1")],
            vec![read_only_call("call-2")],
        ],
        Vec::new(),
    );
    provider.cancel_on_call = Some(1);
    let mut executor = StubExecutor::new();

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(result, Ok(RunnerOutcome::Cancelled));
    assert_eq!(
        provider.call_count(),
        1,
        "round 2 provider call must not happen"
    );
    assert_eq!(
        executor.calls.len(),
        1,
        "round-1 approved call was processed"
    );
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
    );
}

#[test]
fn max_iterations_budget_exhausts_after_one_iteration() {
    let mut runner = AiRunner::new(test_catalog());
    let rounds: Vec<Vec<ToolCall>> = (1..=4)
        .map(|index| vec![read_only_call(&format!("call-{index}"))])
        .collect();
    let mut provider = StubProvider::new(rounds, Vec::new());
    let mut executor = StubExecutor::new();
    let limits = RunnerLimits {
        max_iterations: 1,
        ..RunnerLimits::default()
    };

    let (result, _events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &limits,
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::BudgetExhausted {
            reason: "iterations".to_owned(),
        })
    );
    assert_eq!(provider.call_count(), 1);
    assert_eq!(executor.calls.len(), 1);
}

#[test]
fn max_tool_calls_budget_stops_mid_round_with_partial_progress() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![read_only_call("call-1"), read_only_call("call-2")]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();
    let limits = RunnerLimits {
        max_tool_calls: 1,
        ..RunnerLimits::default()
    };

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &limits,
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::BudgetExhausted {
            reason: "tool_calls".to_owned(),
        })
    );
    assert_eq!(provider.call_count(), 1);
    assert_eq!(executor.calls.len(), 1, "second proposal must not execute");
    assert_eq!(executor.calls[0].id, "call-1");
    // The provider emitted both proposals during its round; only
    // the first was staged/approved/executed.
    assert_eq!(
        event_kinds(&events),
        [
            "ToolProposed",
            "ToolProposed",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted"
        ]
    );
}

#[test]
fn max_total_tokens_budget_exhausts_at_next_iteration_top() {
    let mut runner = AiRunner::new(test_catalog());
    // Round 1 usage totals 13 tokens > the 10-token budget, but its
    // proposed call is still processed; the gate trips only before
    // round 2.
    let mut provider = StubProvider::new(
        vec![vec![read_only_call("call-1")]],
        vec![usage(8, 5, 1, None)],
    );
    let mut executor = StubExecutor::new();
    let limits = RunnerLimits {
        max_total_tokens: 10,
        ..RunnerLimits::default()
    };

    let (result, _events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &limits,
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Ok(RunnerOutcome::BudgetExhausted {
            reason: "max_total_tokens".to_owned(),
        })
    );
    assert_eq!(provider.call_count(), 1, "no provider call after the gate");
    assert_eq!(executor.calls.len(), 1, "round-1 call still executed");
}

#[test]
fn unknown_tool_from_provider_errors_before_execution() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(
        vec![vec![call("call-1", "nope.nope", json!({}))]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Err(ProtocolError::UnknownTool("nope.nope".to_owned()))
    );
    assert_eq!(executor.calls.len(), 0);
    assert_eq!(event_kinds(&events), ["ToolProposed"]);
}

#[test]
fn oversize_arguments_error_before_execution() {
    let mut runner = AiRunner::new(test_catalog());
    let big = "x".repeat(70_000);
    let mut provider = StubProvider::new(
        vec![vec![call("call-1", "project.search", json!({"blob": big}))]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();

    let (result, _events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    match result {
        Err(ProtocolError::ToolCallTooLarge { bytes, limit }) => {
            assert!(bytes > limit, "bytes {bytes} must exceed limit {limit}");
            assert_eq!(limit, 64 * 1024);
        }
        other => panic!("expected ToolCallTooLarge, got {other:?}"),
    }
    assert_eq!(executor.calls.len(), 0);
}

#[test]
fn non_tool_proposed_provider_events_are_forwarded_unchanged() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    provider.emit_run_started = true;
    let mut executor = StubExecutor::new();

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        event_kinds(&events),
        [
            "RunStarted",
            "ToolProposed",
            "ToolStaged",
            "ToolApproved",
            "ToolExecuted",
            "RunStarted",
        ]
    );
    match &events[0] {
        AiEvent::RunStarted { run } => assert_eq!(*run, AiRunId(1)),
        other => panic!("expected forwarded RunStarted, got {other:?}"),
    }
}

#[test]
fn executor_cancelled_maps_to_outcome_cancelled() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();
    executor
        .behaviours
        .insert("project.search".to_owned(), StubBehaviour::Cancelled);

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(result, Ok(RunnerOutcome::Cancelled));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved"]
    );
}

#[test]
fn executor_result_call_id_mismatch_propagates() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();
    executor
        .behaviours
        .insert("project.search".to_owned(), StubBehaviour::OkWrongCallId);

    let (result, events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(result, Err(ProtocolError::CallIdMismatch));
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed", "ToolStaged", "ToolApproved"]
    );
}

#[test]
fn provider_transport_error_propagates() {
    let mut runner = AiRunner::new(test_catalog());
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    provider.error_on_call = Some((1, "stub down".to_owned()));
    let mut executor = StubExecutor::new();

    let (result, _events) = run_runner(
        &mut runner,
        &mut provider,
        &mut executor,
        ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
    );

    assert_eq!(
        result,
        Err(ProtocolError::ProviderTransport("stub down".to_owned()))
    );
    assert_eq!(executor.calls.len(), 0);
}

/// End-to-end proof through the real ureq provider against a
/// loopback stub server that answers round 1 with a tool call and
/// round 2 with text: the runner executes the call via the stub
/// executor, feeds the result back, and completes.
#[cfg(feature = "provider-ureq")]
mod loopback_end_to_end {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use dabi_ai_protocol::OpenAiCompatibleProvider;

    use super::{StubBehaviour, StubExecutor, event_kinds, request, test_catalog};
    use dabi_ai_protocol::{
        AiEvent, AiRunner, ApprovalPolicy, CancellationToken, RunnerLimits, RunnerOutcome,
    };

    #[derive(Clone, Debug)]
    struct CapturedRequest {
        request_line: String,
        body: String,
    }

    impl CapturedRequest {
        fn json_body(&self) -> serde_json::Value {
            serde_json::from_str(&self.body).expect("request body must be JSON")
        }
    }

    /// Sequential loopback server: answers the i-th accepted
    /// request with `responses[i]` (repeating the last), capturing
    /// every request. Test-only infrastructure.
    struct SequentialServer {
        addr: SocketAddr,
        captured: Arc<Mutex<Vec<CapturedRequest>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl SequentialServer {
        fn start(responses: Vec<String>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("stub must bind loopback");
            listener
                .set_nonblocking(true)
                .expect("stub listener must be non-blocking");
            let addr = listener.local_addr().expect("stub must have a local addr");
            let captured: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let shutdown = Arc::new(AtomicBool::new(false));
            let served = Arc::new(AtomicUsize::new(0));
            let thread_captured = captured.clone();
            let thread_shutdown = shutdown.clone();
            let thread_served = served.clone();
            let handle = thread::spawn(move || {
                loop {
                    if thread_shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            if let Some(request) = read_request(&mut stream) {
                                thread_captured.lock().expect("capture mutex").push(request);
                            }
                            let index = thread_served.fetch_add(1, Ordering::SeqCst);
                            let body = &responses[index.min(responses.len() - 1)];
                            let response = format!(
                                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = stream.write_all(response.as_bytes());
                            let _ = stream.flush();
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                addr,
                captured,
                shutdown,
                handle: Some(handle),
            }
        }

        fn endpoint(&self) -> String {
            format!("http://{}/v1", self.addr)
        }

        fn captured_requests(&self) -> Vec<CapturedRequest> {
            self.captured.lock().expect("capture mutex").clone()
        }

        fn finish(mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn read_request(stream: &mut TcpStream) -> Option<CapturedRequest> {
        let mut buffer: Vec<u8> = Vec::new();
        let mut chunk = [0_u8; 4096];
        let header_end;
        loop {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return None,
                Ok(count) => buffer.extend_from_slice(&chunk[..count]),
            }
            if let Some(position) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = position;
                break;
            }
            if buffer.len() > 1024 * 1024 {
                return None;
            }
        }
        let head = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
        let mut lines = head.lines();
        let request_line = lines.next()?.to_owned();
        let mut content_length = 0_usize;
        for line in lines {
            if let Some((name, value)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("content-length")
            {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
        let body_start = header_end + 4;
        while buffer.len() - body_start < content_length {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(count) => buffer.extend_from_slice(&chunk[..count]),
                Err(_) => return None,
            }
        }
        let body_end = (body_start + content_length).min(buffer.len());
        let body = String::from_utf8_lossy(&buffer[body_start..body_end]).into_owned();
        Some(CapturedRequest { request_line, body })
    }

    const ROUND_ONE_BODY: &str = r#"{"id":"chatcmpl-test","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"project.search","arguments":"{\"query\":\"x\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}"#;
    const ROUND_TWO_BODY: &str = r#"{"id":"chatcmpl-test","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;

    #[test]
    fn runner_with_real_provider_over_loopback_completes() {
        let server =
            SequentialServer::start(vec![ROUND_ONE_BODY.to_owned(), ROUND_TWO_BODY.to_owned()]);
        let mut runner = AiRunner::new(test_catalog());
        let mut provider = OpenAiCompatibleProvider::new(None);
        let mut executor = StubExecutor::new();
        executor.behaviours.insert(
            "project.search".to_owned(),
            StubBehaviour::Ok(serde_json::json!({"matches": 1})),
        );
        let mut req = request();
        req.model.endpoint = server.endpoint();

        let mut events: Vec<AiEvent> = Vec::new();
        let result = runner.run(
            &mut provider,
            &mut executor,
            req,
            &ApprovalPolicy::default(),
            &RunnerLimits::default(),
            &CancellationToken::new(),
            &mut |event| events.push(event),
        );
        let captured = server.captured_requests();
        server.finish();

        assert_eq!(
            result,
            Ok(RunnerOutcome::Completed {
                usage: dabi_ai_protocol::UsageReport {
                    prompt_tokens: 14,
                    completion_tokens: 9,
                    tool_calls: 1,
                    estimated_cost_usd: None,
                },
            })
        );
        assert_eq!(
            event_kinds(&events),
            ["ToolProposed", "ToolStaged", "ToolApproved", "ToolExecuted"]
        );
        assert_eq!(executor.calls.len(), 1);
        assert_eq!(executor.calls[0].tool, "project.search");
        assert_eq!(
            executor.calls[0].arguments,
            serde_json::json!({"query": "x"})
        );

        assert_eq!(captured.len(), 2, "one HTTP round per runner iteration");
        for captured_request in &captured {
            assert_eq!(
                captured_request.request_line,
                "POST /v1/chat/completions HTTP/1.1"
            );
        }
        // Round 2 fed the assistant echo + tool result back.
        let round_two = captured[1].json_body();
        let messages = round_two["messages"].as_array().expect("messages array");
        let echo = messages
            .iter()
            .find(|message| message["role"] == "assistant")
            .expect("assistant echo message");
        assert!(
            echo["content"]
                .as_str()
                .expect("echo content")
                .contains("called project.search"),
            "round-2 request must carry the synthesised assistant echo"
        );
        let tool_message = messages
            .iter()
            .find(|message| message["role"] == "tool")
            .expect("tool result message");
        assert_eq!(tool_message["role"], serde_json::json!("tool"));
        let fed_back: serde_json::Value =
            serde_json::from_str(tool_message["content"].as_str().expect("tool content"))
                .expect("fed-back tool content must be result JSON");
        assert_eq!(fed_back["ok"], serde_json::json!(true));
        assert_eq!(fed_back["call_id"], serde_json::json!("call_1"));
        assert_eq!(fed_back["output"], serde_json::json!({"matches": 1}));
    }
}
