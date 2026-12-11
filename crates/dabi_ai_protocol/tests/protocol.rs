//! Integration tests for `dabi_ai_protocol`: catalog, call
//! validation, proposal state machine, session/cancellation, serde
//! roundtrips, and the provider trait object-safety contract.
//!
//! The `StubProvider` below is an explicitly-labeled **test double**
//! (the only provider implementation in this slice, per
//! spec §10.6 "Deterministic mock provider is allowed in tests
//! only"). No real provider networking is exercised.

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiSession, ApprovalPolicy, CallLimits,
    CancellationToken, ChatMessage, ChatRole, DEFAULT_MAX_ARGS_BYTES, ModelConfig, Permission,
    PermissionRequirement, ProposalState, ProtocolError, ProviderCapabilities, ToolCall,
    ToolCatalog, ToolProposal, ToolResult, ToolRisk, ToolSpec, UsageReport, WorldRevision,
    default_catalog, is_valid_tool_name,
};
use serde_json::json;

/// Build a minimal valid spec for catalog/state-machine tests.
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

fn call_for(tool: &str) -> ToolCall {
    ToolCall {
        id: "call-1".to_owned(),
        tool: tool.to_owned(),
        arguments: json!({"query": "player"}),
    }
}

fn proposal_with_risk(risk: ToolRisk) -> ToolProposal {
    let tool_spec = spec_named("test.tool", risk);
    ToolProposal::new(
        ToolCall {
            id: "call-1".to_owned(),
            tool: "test.tool".to_owned(),
            arguments: json!({}),
        },
        &tool_spec,
        WorldRevision(7),
        AiRunId(3),
    )
}

fn ok_result() -> ToolResult {
    ToolResult {
        call_id: "call-1".to_owned(),
        ok: true,
        output: json!({"done": true}),
        error: None,
    }
}

/// The exact spec §10.4 catalog, sorted by name (`BTreeMap` order):
/// 10 read-only + 5 stage-only + 6 policy-controlled = 21.
const EXPECTED_DEFAULT_NAMES: [&str; 21] = [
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

#[test]
fn default_catalog_has_exactly_the_spec_names_sorted() {
    let catalog = default_catalog();
    assert_eq!(catalog.len(), 21);
    assert!(!catalog.is_empty());
    let names: Vec<&str> = catalog
        .list()
        .iter()
        .map(|tool_spec| tool_spec.name.as_str())
        .collect();
    assert_eq!(names, EXPECTED_DEFAULT_NAMES);
    for name in EXPECTED_DEFAULT_NAMES {
        assert!(catalog.get(name).is_some(), "{name} must be registered");
    }
    assert!(catalog.get("nope.nope").is_none());
}

const EXPECTED_RISK_TABLE: [(&str, ToolRisk, PermissionRequirement); 21] = [
    (
        "project.describe",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "project.search",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "scene.inspect",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "asset.inspect",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "schema.describe",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "script.diagnose",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "logs.query",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "profiler.read",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "docs.search",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "skill.inspect",
        ToolRisk::ReadOnly,
        PermissionRequirement::ReadOnlyScope,
    ),
    (
        "scene.plan",
        ToolRisk::StageOnly,
        PermissionRequirement::StageConsent,
    ),
    (
        "material.plan",
        ToolRisk::StageOnly,
        PermissionRequirement::StageConsent,
    ),
    (
        "script.stage_patch",
        ToolRisk::StageOnly,
        PermissionRequirement::StageConsent,
    ),
    (
        "asset.plan_import",
        ToolRisk::StageOnly,
        PermissionRequirement::StageConsent,
    ),
    (
        "build.plan",
        ToolRisk::StageOnly,
        PermissionRequirement::StageConsent,
    ),
    // preview computes a prospective diff without mutating:
    // StageOnly per the documented crate-level decision.
    (
        "transaction.preview",
        ToolRisk::StageOnly,
        PermissionRequirement::StageConsent,
    ),
    (
        "transaction.apply",
        ToolRisk::LocalMutation,
        PermissionRequirement::MutationConsent,
    ),
    (
        "transaction.undo",
        ToolRisk::LocalMutation,
        PermissionRequirement::MutationConsent,
    ),
    (
        "test.run",
        ToolRisk::LocalExecution,
        PermissionRequirement::ExplicitApproval,
    ),
    (
        "pie.run",
        ToolRisk::LocalExecution,
        PermissionRequirement::ExplicitApproval,
    ),
    // export runs the build locally => LocalExecution.
    (
        "build.export",
        ToolRisk::LocalExecution,
        PermissionRequirement::ExplicitApproval,
    ),
];

#[test]
fn default_catalog_risk_and_permission_table() {
    let catalog = default_catalog();
    for (name, risk, permission) in EXPECTED_RISK_TABLE {
        let tool_spec = catalog.get(name).expect("catalog entry must exist");
        assert_eq!(tool_spec.risk, risk, "{name} risk");
        assert_eq!(
            tool_spec.required_permission, permission,
            "{name} permission"
        );
        assert!(!tool_spec.description.is_empty(), "{name} description");
    }
}

#[test]
fn default_catalog_schemas_are_object_schemas_with_properties_and_required() {
    let catalog = default_catalog();
    for tool_spec in catalog.list() {
        for (label, schema) in [
            ("input", &tool_spec.input_schema),
            ("output", &tool_spec.output_schema),
        ] {
            assert_eq!(
                schema["type"],
                json!("object"),
                "{} {} schema type",
                tool_spec.name,
                label
            );
            assert!(
                schema["properties"].is_object(),
                "{} {} properties",
                tool_spec.name,
                label
            );
            assert!(
                schema["required"].is_array(),
                "{} {} required",
                tool_spec.name,
                label
            );
        }
    }
}

#[test]
fn empty_catalog_is_empty() {
    let catalog = ToolCatalog::new();
    assert_eq!(catalog.len(), 0);
    assert!(catalog.is_empty());
    assert_eq!(catalog.list(), Vec::<&ToolSpec>::new());
    assert_eq!(catalog, ToolCatalog::default());
}

#[test]
fn register_rejects_invalid_and_duplicate_names() {
    let mut catalog = ToolCatalog::new();

    let invalid = catalog.register(spec_named("Scene", ToolRisk::ReadOnly));
    assert_eq!(
        invalid,
        Err(ProtocolError::InvalidToolName("Scene".to_owned()))
    );

    let empty = catalog.register(spec_named("", ToolRisk::ReadOnly));
    assert_eq!(empty, Err(ProtocolError::InvalidToolName(String::new())));

    assert_eq!(
        catalog.register(spec_named("scene.inspect", ToolRisk::ReadOnly)),
        Ok(())
    );
    let duplicate = catalog.register(spec_named("scene.inspect", ToolRisk::StageOnly));
    assert_eq!(
        duplicate,
        Err(ProtocolError::DuplicateTool("scene.inspect".to_owned()))
    );
    // Only the first registration stuck, with its original risk.
    assert_eq!(catalog.len(), 1);
    assert_eq!(
        catalog.get("scene.inspect").expect("registered").risk,
        ToolRisk::ReadOnly
    );
}

#[test]
fn register_then_list_is_sorted_regardless_of_registration_order() {
    let mut catalog = ToolCatalog::new();
    catalog
        .register(spec_named("zeta.last", ToolRisk::ReadOnly))
        .expect("register");
    catalog
        .register(spec_named("alpha.first", ToolRisk::ReadOnly))
        .expect("register");
    catalog
        .register(spec_named("mid.tool", ToolRisk::ReadOnly))
        .expect("register");
    let names: Vec<&str> = catalog
        .list()
        .iter()
        .map(|tool_spec| tool_spec.name.as_str())
        .collect();
    assert_eq!(names, ["alpha.first", "mid.tool", "zeta.last"]);
}

#[test]
fn tool_name_validation_matches_the_dotted_rule() {
    assert!(is_valid_tool_name("scene.inspect"));
    assert!(!is_valid_tool_name("Scene"));
    assert!(!is_valid_tool_name("a..b"));
    assert!(!is_valid_tool_name(""));
    assert!(!is_valid_tool_name("scene"));
    assert!(!is_valid_tool_name("scene.Inspect"));
}

#[test]
fn validate_call_accepts_a_registered_object_call() {
    let catalog = default_catalog();
    let limits = CallLimits::default();
    assert_eq!(
        catalog.validate_call(&call_for("project.search"), &limits),
        Ok(())
    );
    assert_eq!(
        catalog.validate_call(
            &ToolCall {
                id: "c2".to_owned(),
                tool: "scene.inspect".to_owned(),
                arguments: json!({}),
            },
            &limits,
        ),
        Ok(())
    );
}

#[test]
fn validate_call_rejects_unknown_tool() {
    let catalog = default_catalog();
    let err = catalog
        .validate_call(&call_for("nope.nope"), &CallLimits::default())
        .expect_err("unknown tool must fail");
    assert_eq!(err, ProtocolError::UnknownTool("nope.nope".to_owned()));
}

#[test]
fn validate_call_rejects_non_object_arguments() {
    let catalog = default_catalog();
    for arguments in [json!([1, 2]), json!("text"), json!(42), json!(null)] {
        let call = ToolCall {
            id: "c".to_owned(),
            tool: "project.search".to_owned(),
            arguments,
        };
        let err = catalog
            .validate_call(&call, &CallLimits::default())
            .expect_err("non-object arguments must fail");
        assert!(
            matches!(err, ProtocolError::InvalidArguments(_)),
            "expected InvalidArguments, got {err:?}"
        );
    }
}

#[test]
fn validate_call_enforces_size_limit_and_default_is_64kib() {
    assert_eq!(DEFAULT_MAX_ARGS_BYTES, 64 * 1024);
    assert_eq!(CallLimits::default().max_args_bytes, DEFAULT_MAX_ARGS_BYTES);

    let catalog = default_catalog();
    let limits = CallLimits { max_args_bytes: 4 };
    let call = ToolCall {
        id: "c".to_owned(),
        tool: "project.search".to_owned(),
        arguments: json!({"query": "a much longer value than four bytes"}),
    };
    let err = catalog
        .validate_call(&call, &limits)
        .expect_err("oversize must fail");
    match err {
        ProtocolError::ToolCallTooLarge { bytes, limit } => {
            assert!(bytes > limit, "bytes {bytes} must exceed limit {limit}");
            assert_eq!(limit, 4);
            assert_eq!(
                bytes,
                serde_json::to_vec(&call.arguments)
                    .expect("value serializes")
                    .len()
            );
        }
        other => panic!("expected ToolCallTooLarge, got {other:?}"),
    }
    // The same call fits comfortably under the default limit.
    assert_eq!(catalog.validate_call(&call, &CallLimits::default()), Ok(()));
}

#[test]
fn proposal_happy_lifecycle_proposed_staged_approved_executed() {
    let tool_spec = spec_named("transaction.apply", ToolRisk::LocalMutation);
    let mut proposal = ToolProposal::new(
        ToolCall {
            id: "call-1".to_owned(),
            tool: "transaction.apply".to_owned(),
            arguments: json!({"plan_id": "p1", "base_revision": 7}),
        },
        &tool_spec,
        WorldRevision(7),
        AiRunId(1),
    );
    assert_eq!(proposal.state, ProposalState::Proposed);
    assert_eq!(proposal.risk, ToolRisk::LocalMutation);
    assert_eq!(proposal.base_revision, WorldRevision(7));
    assert_eq!(proposal.created_run, AiRunId(1));
    assert_eq!(proposal.failure, None);

    proposal.stage().expect("Proposed -> Staged");
    assert_eq!(proposal.state, ProposalState::Staged);

    proposal
        .approve(&ApprovalPolicy::default())
        .expect("Staged -> Approved");
    assert_eq!(proposal.state, ProposalState::Approved);

    proposal
        .mark_executed(&ok_result())
        .expect("Approved -> Executed");
    assert_eq!(proposal.state, ProposalState::Executed);
    assert!(proposal.state.is_terminal());
    assert_eq!(proposal.failure, None);
}

#[test]
fn proposal_approve_directly_from_proposed_is_allowed() {
    let mut proposal = proposal_with_risk(ToolRisk::Irreversible);
    proposal
        .approve(&ApprovalPolicy::default())
        .expect("explicit approval allowed from Proposed for any risk");
    assert_eq!(proposal.state, ProposalState::Approved);
}

#[test]
fn proposal_reject_and_mark_failed_paths() {
    let policy = ApprovalPolicy::default();

    let mut rejected = proposal_with_risk(ToolRisk::StageOnly);
    rejected.stage().expect("stage");
    rejected.reject().expect("Staged -> Rejected");
    assert_eq!(rejected.state, ProposalState::Rejected);
    assert!(rejected.state.is_terminal());

    let mut failed = proposal_with_risk(ToolRisk::LocalMutation);
    failed.approve(&policy).expect("approve");
    failed
        .mark_failed("journal revision moved")
        .expect("Approved -> Failed");
    assert_eq!(failed.state, ProposalState::Failed);
    assert_eq!(failed.failure, Some("journal revision moved".to_owned()));
}

#[test]
fn proposal_illegal_transitions_error_without_state_change() {
    let policy = ApprovalPolicy::default();

    // stage is Proposed-only.
    let mut proposal = proposal_with_risk(ToolRisk::ReadOnly);
    proposal.stage().expect("stage once");
    let err = proposal.stage().expect_err("second stage must fail");
    assert_eq!(
        err,
        ProtocolError::InvalidTransition {
            from: "Staged",
            to: "Staged"
        }
    );
    assert_eq!(proposal.state, ProposalState::Staged);

    // mark_executed requires Approved.
    let mut early = proposal_with_risk(ToolRisk::ReadOnly);
    let err = early
        .mark_executed(&ok_result())
        .expect_err("execute before approve");
    assert_eq!(
        err,
        ProtocolError::InvalidTransition {
            from: "Proposed",
            to: "Executed"
        }
    );
    assert_eq!(early.state, ProposalState::Proposed);

    // Terminal Executed: approve and reject both refuse.
    let mut done = proposal_with_risk(ToolRisk::ReadOnly);
    done.approve(&policy).expect("approve");
    done.mark_executed(&ok_result()).expect("execute");
    assert_eq!(
        done.approve(&policy),
        Err(ProtocolError::InvalidTransition {
            from: "Executed",
            to: "Approved"
        })
    );
    assert_eq!(
        done.reject(),
        Err(ProtocolError::InvalidTransition {
            from: "Executed",
            to: "Rejected"
        })
    );
    assert_eq!(
        done.mark_failed("too late"),
        Err(ProtocolError::InvalidTransition {
            from: "Executed",
            to: "Failed"
        })
    );
    assert_eq!(done.state, ProposalState::Executed);
    assert_eq!(done.failure, None);

    // Terminal Rejected: no way back.
    let mut rejected = proposal_with_risk(ToolRisk::ReadOnly);
    rejected.reject().expect("reject");
    assert_eq!(
        rejected.stage(),
        Err(ProtocolError::InvalidTransition {
            from: "Rejected",
            to: "Staged"
        })
    );
    assert_eq!(rejected.state, ProposalState::Rejected);
}

#[test]
fn proposal_mark_executed_with_wrong_call_id_errors_and_keeps_state() {
    let mut proposal = proposal_with_risk(ToolRisk::LocalMutation);
    proposal
        .approve(&ApprovalPolicy::default())
        .expect("approve");
    let wrong = ToolResult {
        call_id: "someone-else".to_owned(),
        ok: true,
        output: json!({}),
        error: None,
    };
    assert_eq!(
        proposal.mark_executed(&wrong),
        Err(ProtocolError::CallIdMismatch)
    );
    assert_eq!(proposal.state, ProposalState::Approved);
}

#[test]
fn auto_approve_table_by_risk_and_policy_flags() {
    let default_policy = ApprovalPolicy::default();
    assert!(default_policy.auto_approve_read_only);
    assert!(!default_policy.auto_approve_stage);

    let all_off = ApprovalPolicy {
        auto_approve_read_only: false,
        auto_approve_stage: false,
    };
    let all_on = ApprovalPolicy {
        auto_approve_read_only: true,
        auto_approve_stage: true,
    };

    // (risk, default policy, all-on policy, all-off policy)
    let table: [(ToolRisk, bool, bool, bool); 6] = [
        (ToolRisk::ReadOnly, true, true, false),
        (ToolRisk::StageOnly, false, true, false),
        (ToolRisk::LocalMutation, false, false, false),
        (ToolRisk::LocalExecution, false, false, false),
        (ToolRisk::RemoteOrPaid, false, false, false),
        (ToolRisk::Irreversible, false, false, false),
    ];
    for (risk, with_default, with_all_on, with_all_off) in table {
        let proposal = proposal_with_risk(risk);
        assert_eq!(
            proposal.auto_approve(&default_policy),
            with_default,
            "{risk:?} default"
        );
        assert_eq!(
            proposal.auto_approve(&all_on),
            with_all_on,
            "{risk:?} all-on"
        );
        assert_eq!(
            proposal.auto_approve(&all_off),
            with_all_off,
            "{risk:?} all-off"
        );
        // auto_approve is a pure predicate: it must not transition.
        assert_eq!(proposal.state, ProposalState::Proposed);
    }

    // auto_approve is also a pure check on approved proposals.
    let mut proposal = proposal_with_risk(ToolRisk::ReadOnly);
    proposal.approve(&default_policy).expect("approve");
    assert!(proposal.auto_approve(&default_policy));
    assert_eq!(proposal.state, ProposalState::Approved);
}

#[test]
fn session_run_ids_are_sequential_from_one() {
    let mut session = AiSession::new();
    assert_eq!(session.new_run(), AiRunId(1));
    assert_eq!(session.new_run(), AiRunId(2));
    assert_eq!(session.new_run(), AiRunId(3));
    let mut fresh = AiSession::default();
    assert_eq!(fresh.new_run(), AiRunId(1));
}

#[test]
fn cancellation_is_visible_across_clones_and_threads() {
    let token = CancellationToken::new();
    assert!(!token.is_cancelled());
    let clone = token.clone();
    assert!(!clone.is_cancelled());
    clone.cancel();
    assert!(token.is_cancelled(), "cancel via clone must be visible");
    assert!(clone.is_cancelled());
    clone.cancel(); // idempotent
    assert!(token.is_cancelled());

    // Fresh tokens are independent.
    assert!(!CancellationToken::new().is_cancelled());

    // CancellationToken is Send: hand a clone to another thread.
    let token = CancellationToken::new();
    let main_clone = token.clone();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            main_clone.cancel();
        });
    });
    assert!(
        token.is_cancelled(),
        "cancel from spawned thread must be visible after join"
    );
}

#[test]
fn serde_roundtrip_tool_spec() {
    let original = default_catalog()
        .get("transaction.apply")
        .expect("catalog entry")
        .clone();
    let text = serde_json::to_string(&original).expect("serialize");
    let parsed: ToolSpec = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(parsed, original);
    assert_eq!(
        parsed.required_permission,
        PermissionRequirement::MutationConsent
    );
}

#[test]
fn serde_roundtrip_ai_events() {
    let events = vec![
        AiEvent::RunStarted { run: AiRunId(9) },
        AiEvent::ToolProposed {
            call: ToolCall {
                id: "call-1".to_owned(),
                tool: "scene.inspect".to_owned(),
                arguments: json!({"entity_id": "e1"}),
            },
        },
        AiEvent::ToolStaged {
            call_id: "call-1".to_owned(),
        },
        AiEvent::ToolApproved {
            call_id: "call-1".to_owned(),
        },
        AiEvent::ToolRejected {
            call_id: "call-2".to_owned(),
        },
        AiEvent::ToolExecuted {
            result: ok_result(),
        },
        AiEvent::RunFinished {
            run: AiRunId(9),
            usage: UsageReport {
                prompt_tokens: 120,
                completion_tokens: 45,
                tool_calls: 1,
                estimated_cost_usd: Some(0.25),
            },
        },
    ];
    for event in &events {
        let text = serde_json::to_string(event).expect("serialize event");
        // Internally tagged on "type" (the variant name).
        let value: serde_json::Value = serde_json::from_str(&text).expect("parse event");
        assert!(
            value.get("type").is_some(),
            "event JSON must carry a type tag: {text}"
        );
        let parsed: AiEvent = serde_json::from_str(&text).expect("deserialize event");
        assert_eq!(&parsed, event);
    }
    let started = serde_json::to_string(&events[0]).expect("serialize");
    assert!(started.contains("\"type\":\"RunStarted\""), "{started}");
}

#[test]
fn serde_roundtrip_tool_proposal_with_numeric_base_revision() {
    let mut proposal = proposal_with_risk(ToolRisk::LocalMutation);
    proposal.stage().expect("stage");
    let text = serde_json::to_string(&proposal).expect("serialize proposal");
    let value: serde_json::Value = serde_json::from_str(&text).expect("parse proposal");
    // WorldRevision has no serde derive upstream; it must serialize
    // as the bare u64 it wraps (7 from the test helper), not an object.
    assert_eq!(value["base_revision"], json!(7));
    assert_eq!(value["state"], json!("Staged"));
    let parsed: ToolProposal = serde_json::from_str(&text).expect("deserialize proposal");
    assert_eq!(parsed, proposal);
}

/// TEST DOUBLE (explicitly labeled, tests only — spec §10.6):
/// a deterministic canned provider. Emits `RunStarted`, then (unless
/// cancelled) one `ToolProposed` for the first offered tool, and
/// returns a fixed usage report. Holds no state between runs.
struct StubProvider {
    usage: UsageReport,
}

impl AiProvider for StubProvider {
    fn id(&self) -> &'static str {
        "stub-test-double"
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
        events(AiEvent::RunStarted { run: req.run_id });
        if cancel.is_cancelled() {
            return Ok(UsageReport::default());
        }
        if let Some(tool_spec) = req.tools.first() {
            events(AiEvent::ToolProposed {
                call: ToolCall {
                    id: "call-1".to_owned(),
                    tool: tool_spec.name.clone(),
                    arguments: json!({}),
                },
            });
        }
        Ok(self.usage)
    }
}

fn stub_request() -> AiRunRequest {
    AiRunRequest {
        run_id: AiRunId(42),
        model: ModelConfig {
            provider_id: "stub-test-double".to_owned(),
            model: "stub-1".to_owned(),
            endpoint: String::new(),
            local_only: true,
        },
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: "describe the project".to_owned(),
        }],
        tools: vec![
            default_catalog()
                .get("project.describe")
                .expect("catalog entry")
                .clone(),
        ],
    }
}

#[test]
fn provider_trait_is_object_safe_and_events_arrive_in_order() {
    let usage = UsageReport {
        prompt_tokens: 10,
        completion_tokens: 5,
        tool_calls: 1,
        estimated_cost_usd: None,
    };
    // Box<dyn AiProvider> proves object safety at compile time.
    let mut provider: Box<dyn AiProvider> = Box::new(StubProvider { usage });
    assert_eq!(provider.id(), "stub-test-double");
    assert_eq!(provider.capabilities().max_context_tokens, 8192);
    assert!(provider.capabilities().tool_calling);
    assert!(!provider.capabilities().streaming);

    let mut seen: Vec<AiEvent> = Vec::new();
    let report = provider
        .run(&stub_request(), &CancellationToken::new(), &mut |event| {
            seen.push(event);
        })
        .expect("stub run succeeds");
    assert_eq!(report, usage);
    assert_eq!(
        seen,
        vec![
            AiEvent::RunStarted { run: AiRunId(42) },
            AiEvent::ToolProposed {
                call: ToolCall {
                    id: "call-1".to_owned(),
                    tool: "project.describe".to_owned(),
                    arguments: json!({}),
                },
            },
        ]
    );
}

#[test]
fn stub_provider_honors_cancellation() {
    let mut provider = StubProvider {
        usage: UsageReport::default(),
    };
    let cancel = CancellationToken::new();
    cancel.cancel();
    let mut seen: Vec<AiEvent> = Vec::new();
    let report = provider
        .run(&stub_request(), &cancel, &mut |event| {
            seen.push(event);
        })
        .expect("cancelled stub run still returns a report");
    assert_eq!(report, UsageReport::default());
    assert_eq!(seen, vec![AiEvent::RunStarted { run: AiRunId(42) }]);
}

#[test]
fn permission_requirement_bridges_to_journal_permission() {
    assert_eq!(
        PermissionRequirement::required_for(ToolRisk::LocalMutation).journal_permission(),
        Permission::Write
    );
    assert_eq!(
        PermissionRequirement::required_for(ToolRisk::LocalExecution).journal_permission(),
        Permission::Write
    );
    assert_eq!(
        PermissionRequirement::required_for(ToolRisk::ReadOnly).journal_permission(),
        Permission::ReadOnly
    );
    assert_eq!(
        PermissionRequirement::required_for(ToolRisk::StageOnly).journal_permission(),
        Permission::ReadOnly
    );
}
