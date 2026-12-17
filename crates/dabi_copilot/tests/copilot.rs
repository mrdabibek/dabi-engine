//! Integration tests for the headless `dabi_copilot` service.
//!
//! The provider below (`StubProvider`) is an explicitly labeled
//! **test double** (mirroring `crates/dabi_ai_protocol/tests/runner_loop.rs`):
//! it replays a fixed queue of tool-call rounds, records every request
//! it receives through a shared handle, and reports fixed usage. No
//! network or LLM is involved.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunRequest, ApprovalDecision, CancellationToken, ChatRole,
    ProtocolError, ProviderCapabilities, RunnerOutcome, SkillConfig, SkillRegistry, ToolCall,
    ToolCatalog, ToolRisk, UsageReport,
};
use dabi_asset_types::{CanonicalScene, MaterialData, MeshData, NodeData};
use dabi_copilot::{
    ApprovalPolicy, Copilot, CopilotConfig, CopilotError, SceneSummary, approval_decision,
    system_preamble,
};
use serde_json::{Value, json};

/// Shared recording handle for requests observed by the test-double
/// provider.
#[derive(Clone)]
struct Recording(Arc<Mutex<Vec<AiRunRequest>>>);

impl Recording {
    fn requests(&self) -> Vec<AiRunRequest> {
        self.0.lock().expect("recording lock").clone()
    }
}

/// TEST DOUBLE (explicitly labeled, tests only): scripted provider.
struct StubProvider {
    rounds: VecDeque<Vec<ToolCall>>,
    recorded: Arc<Mutex<Vec<AiRunRequest>>>,
    error_on_call: Option<(usize, String)>,
    calls: usize,
}

impl StubProvider {
    fn new(rounds: Vec<Vec<ToolCall>>) -> (Self, Recording) {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                rounds: rounds.into(),
                recorded: Arc::clone(&recorded),
                error_on_call: None,
                calls: 0,
            },
            Recording(recorded),
        )
    }

    fn failing(message: &str) -> Self {
        Self {
            rounds: VecDeque::new(),
            recorded: Arc::new(Mutex::new(Vec::new())),
            error_on_call: Some((0, message.to_owned())),
            calls: 0,
        }
    }
}

impl AiProvider for StubProvider {
    fn id(&self) -> &'static str {
        "copilot-test-stub"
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
        self.recorded
            .lock()
            .expect("recording lock")
            .push(req.clone());
        let call_index = self.calls;
        self.calls += 1;
        if let Some((target, message)) = &self.error_on_call
            && call_index == *target
        {
            return Err(ProtocolError::ProviderTransport(message.clone()));
        }
        let round = self.rounds.pop_front().unwrap_or_default();
        let tool_calls = u32::try_from(round.len()).unwrap_or(u32::MAX);
        for call in round {
            events(AiEvent::ToolProposed { call });
        }
        Ok(UsageReport {
            prompt_tokens: 12,
            completion_tokens: 7,
            tool_calls,
            estimated_cost_usd: None,
        })
    }
}

fn call(id: &str, tool: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: id.to_owned(),
        tool: tool.to_owned(),
        arguments,
    }
}

fn round(call_item: ToolCall) -> Vec<ToolCall> {
    vec![call_item]
}

/// Minimal starter scene: one `StarterCube` mesh plus its node at the
/// origin (mirrors the `ai_game_builder` sample shape).
fn starter_scene() -> CanonicalScene {
    let mesh = MeshData {
        name: "StarterCube".to_owned(),
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        indices: vec![0, 1, 2],
        bounds_min: [0.0, 0.0, 0.0],
        bounds_max: [1.0, 1.0, 0.0],
        ..MeshData::default()
    };
    let node = NodeData {
        name: "StarterCube".to_owned(),
        mesh: Some(0),
        ..NodeData::default()
    };
    CanonicalScene {
        name: "main".to_owned(),
        nodes: vec![node],
        meshes: vec![mesh],
        materials: Vec::<MaterialData>::new(),
        ..CanonicalScene::default()
    }
}

fn crate_ops() -> Value {
    json!([
        {
            "op": "add_node",
            "name": "crate",
            "translation": [1.0, 2.0, 3.0],
            "scale": [2.0, 2.0, 2.0]
        },
        {
            "op": "set_translation",
            "node": "StarterCube",
            "translation": [4.0, 5.0, 6.0]
        }
    ])
}

fn config_with(policy: ApprovalPolicy) -> CopilotConfig {
    CopilotConfig {
        approval: policy,
        ..CopilotConfig::default()
    }
}

fn tool_result<'a>(events: &'a [AiEvent], call_id: &str) -> &'a dabi_ai_protocol::ToolResult {
    for event in events {
        if let AiEvent::ToolExecuted { result } = event
            && result.call_id == call_id
        {
            return result;
        }
    }
    panic!("missing ToolExecuted event for {call_id}");
}

fn happy_rounds() -> Vec<Vec<ToolCall>> {
    let operations = crate_ops();
    vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": operations, "description": "add crate"}),
        )),
        round(call(
            "call-2",
            "transaction.preview",
            json!({"operations": operations}),
        )),
        round(call(
            "call-3",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 0}),
        )),
        Vec::new(),
    ]
}

#[test]
fn approval_policy_mapping_table() {
    let risks = [
        ToolRisk::ReadOnly,
        ToolRisk::StageOnly,
        ToolRisk::LocalMutation,
        ToolRisk::LocalExecution,
        ToolRisk::RemoteOrPaid,
        ToolRisk::Irreversible,
    ];
    let cases: [(ApprovalPolicy, [bool; 6]); 4] = [
        (ApprovalPolicy::DenyAll, [false; 6]),
        (
            ApprovalPolicy::ReadOnlyOnly,
            [true, false, false, false, false, false],
        ),
        (
            ApprovalPolicy::AllowMutations,
            [true, true, true, false, false, false],
        ),
        (ApprovalPolicy::AllowAll, [true; 6]),
    ];
    for (policy, expected) in cases {
        for (risk, should_approve) in risks.iter().zip(expected) {
            let expected_decision = if should_approve {
                ApprovalDecision::Approve
            } else {
                ApprovalDecision::Reject
            };
            assert_eq!(
                approval_decision(policy, *risk),
                expected_decision,
                "policy {policy:?} risk {risk:?}"
            );
        }
    }
    assert_eq!(ApprovalPolicy::default(), ApprovalPolicy::ReadOnlyOnly);
    assert_eq!(
        CopilotConfig::default().approval,
        ApprovalPolicy::ReadOnlyOnly
    );
}

#[test]
fn system_preamble_is_deterministic_and_lists_catalog_and_summary() {
    let catalog = dabi_ai_protocol::default_catalog();
    let summary = SceneSummary {
        meshes: 2,
        nodes: 3,
        journal_revision: 7,
    };
    let first = system_preamble(&catalog, &summary);
    let second = system_preamble(&catalog, &summary);
    assert_eq!(first, second);
    assert!(first.contains("Scene summary: nodes=3 meshes=2 journal_revision=7"));
    assert!(first.contains("Tool catalog (21 tools):"));
    for spec in catalog.list() {
        assert!(
            first.contains(&format!("- {} [{:?}]", spec.name, spec.risk)),
            "preamble missing {}",
            spec.name
        );
    }
    assert!(first.contains("add_node, set_translation, set_scale"));
    assert!(first.contains("copilot apply <plan_id>"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn happy_flow_plans_previews_applies_and_preserves_state_across_asks() {
    let (provider, recording) = StubProvider::new(happy_rounds());
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply = copilot.ask("build a crate").expect("first ask succeeds");
    assert!(matches!(reply.outcome, RunnerOutcome::Completed { .. }));
    assert_eq!(reply.applied_ops, 2);
    assert_eq!(reply.final_revision, 1);
    assert_eq!(reply.turn.applied_ops, 2);
    assert_eq!(reply.turn.outcome, "Completed");
    assert_eq!(copilot.journal_revision(), 1);
    assert_eq!(copilot.journal().undo_depth(), 1);
    assert_eq!(copilot.journal().redo_depth(), 0);
    assert_eq!(copilot.history().len(), 1);
    assert_eq!(copilot.pending_plan_count(), 0);

    let scene = copilot.scene();
    assert_eq!(scene.node_count(), 2);
    assert_eq!(scene.mesh_count(), 1);
    let crate_node = scene
        .nodes
        .iter()
        .find(|node| node.name == "crate")
        .expect("crate node exists");
    assert_eq!(crate_node.translation, [1.0, 2.0, 3.0]);
    assert_eq!(crate_node.scale, [2.0, 2.0, 2.0]);
    assert_eq!(crate_node.mesh, Some(0));
    assert_eq!(crate_node.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    let starter = scene
        .nodes
        .iter()
        .find(|node| node.name == "StarterCube")
        .expect("starter node exists");
    assert_eq!(starter.translation, [4.0, 5.0, 6.0]);

    let requests = recording.requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].model.provider_id, "copilot-test-stub");
    assert_eq!(requests[0].model.model, "copilot-default");
    assert!(requests[0].model.local_only);
    assert_eq!(
        requests[0].messages[0].content,
        system_preamble(
            &dabi_ai_protocol::default_catalog(),
            &SceneSummary {
                meshes: 1,
                nodes: 1,
                journal_revision: 0
            }
        )
    );
    let user_message = requests[0].messages.last().expect("user message present");
    assert_eq!(user_message.role, ChatRole::User);
    assert_eq!(user_message.content, "build a crate");
    for request in &requests {
        assert_eq!(request.tools.len(), 21);
    }
    assert!(
        requests[1].messages.iter().any(|message| {
            message.role == ChatRole::Tool && message.content.contains("\"plan_id\":\"plan-1\"")
        }),
        "round 2 request must carry the plan tool result"
    );
    assert!(
        requests[2].messages.iter().any(|message| {
            message.role == ChatRole::Tool && message.content.contains("\"node_count_after\":2")
        }),
        "round 3 request must carry the preview tool result"
    );
    assert!(
        requests[3].messages.iter().any(|message| {
            message.role == ChatRole::Tool && message.content.contains("\"revision\":1")
        }),
        "round 4 request must carry the apply tool result"
    );

    let reply2 = copilot
        .ask("what is the scene state?")
        .expect("second ask succeeds");
    assert_eq!(reply2.applied_ops, 0);
    assert_eq!(reply2.final_revision, 1);
    let requests = recording.requests();
    assert_eq!(requests.len(), 5);
    let second_request = requests.last().expect("second ask request");
    assert!(
        second_request.messages[0]
            .content
            .contains("Scene summary: nodes=2 meshes=1 journal_revision=1")
    );
    let history_message = second_request
        .messages
        .iter()
        .find(|message| {
            message.role == ChatRole::System && message.content.contains("Conversation history")
        })
        .expect("history message present");
    assert!(history_message.content.contains("build a crate"));
    assert!(history_message.content.contains("applied_ops=2"));
    assert!(history_message.content.contains("revision=0->1"));
    assert_eq!(copilot.history().len(), 2);
    assert_eq!(copilot.history()[0].run_id.0, 1);
    assert_eq!(copilot.history()[1].run_id.0, 2);
    assert_eq!(copilot.history()[1].prompt, "what is the scene state?");
}

#[test]
fn deny_all_policy_rejects_every_proposal_without_mutation() {
    let operations = crate_ops();
    let (provider, recording) = StubProvider::new(vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": operations}),
        )),
        round(call(
            "call-2",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 0}),
        )),
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::DenyAll),
    );
    let reply = copilot.ask("mutate the scene").expect("ask returns Ok");
    assert!(matches!(reply.outcome, RunnerOutcome::Completed { .. }));
    assert_eq!(reply.applied_ops, 0);
    assert_eq!(reply.final_revision, 0);
    assert_eq!(copilot.scene(), &starter_scene());
    assert_eq!(copilot.scene().node_count(), 1);
    assert_eq!(copilot.journal().revision().0, 0);
    assert_eq!(copilot.journal().undo_depth(), 0);
    assert_eq!(copilot.pending_plan_count(), 0);
    let rejected: Vec<&str> = reply
        .events
        .iter()
        .filter_map(|event| match event {
            AiEvent::ToolRejected { call_id } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(rejected, vec!["call-1", "call-2"]);
    assert!(
        !reply
            .events
            .iter()
            .any(|event| matches!(event, AiEvent::ToolExecuted { .. })),
        "rejected proposals must never reach the executor"
    );
    assert_eq!(recording.requests().len(), 3);
    assert!(recording.requests()[2].messages.iter().any(|message| {
        message.role == ChatRole::Tool && message.content.contains("approval required")
    }));
}

#[test]
fn atomicity_missing_node_rolls_back_prefix_and_keeps_revision() {
    let (provider, _recording) = StubProvider::new(vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": [
                {"op": "set_translation", "node": "StarterCube", "translation": [9.0, 9.0, 9.0]},
                {"op": "set_translation", "node": "MissingNode", "translation": [1.0, 1.0, 1.0]}
            ]}),
        )),
        round(call(
            "call-2",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 0}),
        )),
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply = copilot.ask("move and break").expect("ask returns Ok");
    assert_eq!(reply.applied_ops, 0);
    assert_eq!(reply.final_revision, 0);
    assert_eq!(copilot.scene(), &starter_scene());
    assert_eq!(copilot.scene().nodes[0].translation, [0.0, 0.0, 0.0]);
    assert_eq!(copilot.journal().revision().0, 0);
    assert_eq!(copilot.journal().undo_depth(), 0);
    assert!(!copilot.journal().is_broken());
    assert_eq!(copilot.pending_plan_count(), 1);
    let failed = tool_result(&reply.events, "call-2");
    assert!(!failed.ok);
    let error = failed.error.as_deref().expect("error text present");
    assert!(error.contains("journal apply failed"));
    assert!(error.contains("no node named \"MissingNode\""));
    assert_eq!(
        failed
            .output
            .get("error")
            .and_then(Value::as_str)
            .expect("structured output error"),
        error
    );
}

#[test]
fn atomicity_duplicate_add_node_rolls_back_prefix() {
    let (provider, _recording) = StubProvider::new(vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": [
                {"op": "add_node", "name": "dup", "translation": [1.0, 0.0, 0.0]},
                {"op": "add_node", "name": "dup", "translation": [2.0, 0.0, 0.0]}
            ]}),
        )),
        round(call(
            "call-2",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 0}),
        )),
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply = copilot.ask("duplicate crash").expect("ask returns Ok");
    assert_eq!(reply.applied_ops, 0);
    assert_eq!(reply.final_revision, 0);
    assert_eq!(copilot.scene(), &starter_scene());
    assert_eq!(copilot.scene().node_count(), 1);
    assert_eq!(copilot.journal().undo_depth(), 0);
    assert!(!copilot.journal().is_broken());
    let failed = tool_result(&reply.events, "call-2");
    assert!(!failed.ok);
    assert!(
        failed
            .error
            .as_deref()
            .unwrap_or("")
            .contains("duplicate node name \"dup\"")
    );
}

#[test]
fn stale_base_revision_is_rejected_without_mutation() {
    let (provider, _recording) = StubProvider::new(vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": [
                {"op": "add_node", "name": "A", "translation": [1.0, 0.0, 0.0]}
            ]}),
        )),
        round(call(
            "call-2",
            "scene.plan",
            json!({"operations": [
                {"op": "add_node", "name": "B", "translation": [2.0, 0.0, 0.0]}
            ]}),
        )),
        round(call(
            "call-3",
            "transaction.apply",
            json!({"plan_id": "plan-2", "base_revision": 0}),
        )),
        round(call(
            "call-4",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 0}),
        )),
        round(call(
            "call-5",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 1}),
        )),
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply = copilot.ask("stage two").expect("ask returns Ok");
    assert_eq!(reply.applied_ops, 1);
    assert_eq!(reply.final_revision, 1);
    let names: Vec<&str> = copilot
        .scene()
        .nodes
        .iter()
        .map(|node| node.name.as_str())
        .collect();
    assert_eq!(names, vec!["StarterCube", "B"]);
    assert_eq!(copilot.pending_plan_count(), 1);
    let stale_journal = tool_result(&reply.events, "call-4");
    assert!(!stale_journal.ok);
    assert!(
        stale_journal
            .error
            .as_deref()
            .unwrap_or("")
            .contains("stale plan \"plan-1\": base_revision 0 != journal revision 1")
    );
    let wrong_base = tool_result(&reply.events, "call-5");
    assert!(!wrong_base.ok);
    assert!(
        wrong_base
            .error
            .as_deref()
            .unwrap_or("")
            .contains("stale base_revision 1: plan \"plan-1\" was staged against revision 0")
    );
}

#[test]
fn transaction_undo_restores_scene_and_bumps_revision() {
    let operations = json!([
        {"op": "add_node", "name": "crate", "translation": [1.0, 2.0, 3.0]},
        {"op": "set_translation", "node": "StarterCube", "translation": [4.0, 5.0, 6.0]},
        {"op": "set_scale", "node": "StarterCube", "scale": [2.0, 3.0, 4.0]}
    ]);
    let (provider, _recording) = StubProvider::new(vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": operations}),
        )),
        round(call(
            "call-2",
            "transaction.apply",
            json!({"plan_id": "plan-1", "base_revision": 0}),
        )),
        Vec::new(),
        round(call(
            "call-3",
            "transaction.undo",
            json!({"label": "copilot apply plan-1"}),
        )),
        Vec::new(),
    ]);
    let initial = starter_scene();
    let mut copilot = Copilot::new(
        initial.clone(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let first = copilot.ask("build then wait").expect("first ask");
    assert_eq!(first.applied_ops, 3);
    assert_eq!(first.final_revision, 1);
    assert_eq!(copilot.scene().node_count(), 2);
    assert_eq!(copilot.scene().nodes[0].translation, [4.0, 5.0, 6.0]);
    assert_eq!(copilot.scene().nodes[0].scale, [2.0, 3.0, 4.0]);
    assert_eq!(copilot.journal().undo_depth(), 1);
    assert_eq!(copilot.journal().redo_depth(), 0);

    let second = copilot.ask("undo it").expect("second ask");
    assert_eq!(second.applied_ops, 0);
    assert_eq!(second.final_revision, 2);
    assert_eq!(second.turn.revision_before, 1);
    assert_eq!(second.turn.revision_after, 2);
    assert_eq!(copilot.scene(), &initial);
    assert_eq!(copilot.scene().node_count(), 1);
    assert_eq!(copilot.scene().nodes[0].translation, [0.0, 0.0, 0.0]);
    assert_eq!(copilot.scene().nodes[0].scale, [1.0, 1.0, 1.0]);
    assert_eq!(copilot.journal().revision().0, 2);
    assert_eq!(copilot.journal().undo_depth(), 0);
    assert_eq!(copilot.journal().redo_depth(), 1);
    let undo_result = tool_result(&second.events, "call-3");
    assert!(undo_result.ok);
    assert_eq!(undo_result.output, json!({"revision": 2}));
}

#[test]
fn unsupported_tool_returns_structured_error_without_mutation() {
    let (provider, _recording) = StubProvider::new(vec![
        round(call("call-1", "project.search", json!({"query": "crate"}))),
        round(call("call-2", "scene.inspect", json!({}))),
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply = copilot.ask("search the project").expect("ask returns Ok");
    assert_eq!(reply.applied_ops, 0);
    assert_eq!(reply.final_revision, 0);
    assert_eq!(copilot.scene(), &starter_scene());
    assert_eq!(copilot.journal().revision().0, 0);
    assert_eq!(copilot.journal().undo_depth(), 0);
    let search = tool_result(&reply.events, "call-1");
    assert!(!search.ok);
    assert_eq!(
        search.error.as_deref(),
        Some("tool not available in copilot service: project.search")
    );
    assert_eq!(
        search.output,
        json!({"error": "tool not available in copilot service: project.search"})
    );
    let inspect = tool_result(&reply.events, "call-2");
    assert!(!inspect.ok);
    assert!(
        inspect
            .error
            .as_deref()
            .unwrap_or("")
            .contains("tool not available in copilot service: scene.inspect")
    );
}

#[test]
fn malformed_arguments_and_unknown_plan_are_structured_errors() {
    let (provider, _recording) = StubProvider::new(vec![
        vec![
            call("call-1", "scene.plan", json!({})),
            call("call-2", "scene.plan", json!({"operations": "nope"})),
            call(
                "call-3",
                "scene.plan",
                json!({"operations": [{"op": "add_node", "name": "x", "translation": [1.0, 2.0]}]}),
            ),
            call(
                "call-4",
                "scene.plan",
                json!({"operations": [{"op": "remove_node", "node": "StarterCube"}]}),
            ),
            call(
                "call-5",
                "transaction.apply",
                json!({"plan_id": "plan-99", "base_revision": 0}),
            ),
            call(
                "call-6",
                "transaction.apply",
                json!({"plan_id": 5, "base_revision": 0}),
            ),
            call(
                "call-7",
                "transaction.apply",
                json!({"plan_id": "plan-1", "base_revision": -1}),
            ),
            call("call-8", "transaction.preview", json!({})),
            call("call-9", "transaction.undo", json!({"label": "nope"})),
            call(
                "call-10",
                "transaction.apply",
                json!({"plan_id": "plan-1", "base_revision": 0, "extra": true}),
            ),
        ],
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply = copilot.ask("break me").expect("ask returns Ok");
    assert_eq!(reply.applied_ops, 0);
    assert_eq!(reply.final_revision, 0);
    assert_eq!(copilot.scene(), &starter_scene());
    assert_eq!(copilot.journal().revision().0, 0);
    assert_eq!(copilot.journal().undo_depth(), 0);
    assert_eq!(copilot.pending_plan_count(), 0);
    let expected_errors = [
        ("call-1", "scene.plan needs an \"operations\" array"),
        ("call-2", "operations must be an array"),
        (
            "call-3",
            "operation 0: add_node needs a finite \"translation\" [x, y, z]",
        ),
        (
            "call-4",
            "operation 0: unsupported op \"remove_node\" (supported ops: add_node, set_translation, set_scale)",
        ),
        (
            "call-5",
            "unknown plan_id \"plan-99\": no staged plan with that id",
        ),
        ("call-6", "transaction.apply needs a string \"plan_id\""),
        (
            "call-7",
            "transaction.apply needs a non-negative integer \"base_revision\"",
        ),
        (
            "call-8",
            "transaction.preview needs an \"operations\" array",
        ),
        (
            "call-9",
            "nothing to undo: no committed copilot transaction",
        ),
        ("call-10", "transaction.apply: unknown field \"extra\""),
    ];
    for (call_id, expected) in expected_errors {
        let result = tool_result(&reply.events, call_id);
        assert!(!result.ok, "{call_id} must fail");
        let error = result.error.as_deref().unwrap_or("");
        assert!(
            error.contains(expected),
            "{call_id}: expected {expected:?} in {error:?}"
        );
        assert_eq!(
            result.output.get("error").and_then(Value::as_str),
            Some(error)
        );
    }
}

#[test]
fn two_fresh_copilots_with_same_script_are_deterministic() {
    let (provider_a, recording_a) = StubProvider::new(happy_rounds());
    let mut copilot_a = Copilot::new(
        starter_scene(),
        Box::new(provider_a),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply_a = copilot_a.ask("build crate").expect("copilot a ask");
    let (provider_b, recording_b) = StubProvider::new(happy_rounds());
    let mut copilot_b = Copilot::new(
        starter_scene(),
        Box::new(provider_b),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let reply_b = copilot_b.ask("build crate").expect("copilot b ask");
    let scene_a = serde_json::to_string(copilot_a.scene()).expect("scene json a");
    let scene_b = serde_json::to_string(copilot_b.scene()).expect("scene json b");
    assert_eq!(scene_a, scene_b);
    assert_eq!(copilot_a.journal_revision(), copilot_b.journal_revision());
    assert_eq!(reply_a.applied_ops, reply_b.applied_ops);
    assert_eq!(reply_a.final_revision, reply_b.final_revision);
    assert_eq!(reply_a.turn.outcome, reply_b.turn.outcome);
    assert_eq!(reply_a.events, reply_b.events);
    assert_eq!(reply_a, reply_b);
    assert_eq!(recording_a.requests(), recording_b.requests());
}

#[test]
fn provider_error_surfaces_as_protocol_error_and_records_failed_turn() {
    let provider = StubProvider::failing("network down");
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    );
    let error = copilot
        .ask("hello")
        .expect_err("provider failure must surface");
    assert_eq!(
        error,
        CopilotError::Protocol(ProtocolError::ProviderTransport("network down".to_owned()))
    );
    assert_eq!(copilot.scene(), &starter_scene());
    assert_eq!(copilot.journal_revision(), 0);
    assert_eq!(copilot.history().len(), 1);
    assert!(
        copilot.history()[0].outcome.contains("network down"),
        "failed turn records the error outcome: {:?}",
        copilot.history()[0]
    );
    assert_eq!(copilot.history()[0].applied_ops, 0);
}

#[test]
fn unknown_active_skill_fails_before_provider_call() {
    let registry = Arc::new(SkillRegistry::new());
    let config = CopilotConfig {
        skills: Some(SkillConfig::new(registry, vec!["missing".to_owned()])),
        approval: ApprovalPolicy::AllowMutations,
        ..CopilotConfig::default()
    };
    let (provider, recording) = StubProvider::new(happy_rounds());
    let mut copilot = Copilot::new(starter_scene(), Box::new(provider), config);
    let error = copilot.ask("hello").expect_err("unknown skill must fail");
    assert_eq!(
        error,
        CopilotError::Protocol(ProtocolError::UnknownSkill("missing".to_owned()))
    );
    assert_eq!(recording.requests(), Vec::<AiRunRequest>::new());
    assert_eq!(copilot.history().len(), 1);
    assert!(
        copilot.history()[0]
            .outcome
            .contains("unknown skill: missing")
    );
}

#[test]
fn with_catalog_replaces_offered_tools_and_preamble_catalog() {
    let default_catalog = dabi_ai_protocol::default_catalog();
    let mut custom = ToolCatalog::new();
    custom
        .register(
            default_catalog
                .get("scene.plan")
                .expect("scene.plan in default catalog")
                .clone(),
        )
        .expect("custom catalog registers");
    let (provider, recording) = StubProvider::new(vec![
        round(call(
            "call-1",
            "scene.plan",
            json!({"operations": [
                {"op": "add_node", "name": "planned", "translation": [0.0, 1.0, 0.0]}
            ]}),
        )),
        Vec::new(),
    ]);
    let mut copilot = Copilot::new(
        starter_scene(),
        Box::new(provider),
        config_with(ApprovalPolicy::AllowMutations),
    )
    .with_catalog(custom);
    let reply = copilot.ask("plan only").expect("ask succeeds");
    assert_eq!(reply.applied_ops, 0);
    assert_eq!(reply.final_revision, 0);
    assert_eq!(copilot.pending_plan_count(), 1);
    assert_eq!(copilot.catalog().len(), 1);
    let requests = recording.requests();
    assert_eq!(requests[0].tools.len(), 1);
    assert_eq!(requests[0].tools[0].name, "scene.plan");
    assert!(
        requests[0].messages[0]
            .content
            .contains("Tool catalog (1 tools):")
    );
    assert!(
        requests[0].messages[0]
            .content
            .contains("- scene.plan [StageOnly]"),
        "preamble lists the custom catalog"
    );
    assert!(
        !requests[0].messages[0]
            .content
            .contains("- transaction.apply ["),
        "preamble catalog lines exclude tools outside the custom catalog"
    );
}
