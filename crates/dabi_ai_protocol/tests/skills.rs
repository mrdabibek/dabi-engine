//! Integration tests for the skill registry and runner-side
//! activation ([`SkillRegistry`], [`SkillConfig`], spec §10.3
//! in-crate core): registration validation against a catalog,
//! deterministic listing, once-per-run system-prompt injection
//! in activation order (including ordering against retrieved
//! context), tool filtering at the offered-list *and* validation
//! layers, fail-fast resolution of unknown active skills, the
//! no-skills byte-identical baseline, and deactivation between
//! runs.
//!
//! The `StubProvider`/`StubExecutor` below mirror the explicitly
//! labeled test doubles in `tests/runner_loop.rs` (deterministic
//! mocks in tests only): the provider records every
//! [`AiRunRequest`] snapshot it is handed, exactly as the real
//! provider would serialize it. The combined retrieval test
//! builds its fixture tree under `std::env::temp_dir()` like
//! `tests/runner_retrieval.rs`. No network is touched.

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, ApprovalPolicy, CancellationToken,
    ChatMessage, ChatRole, ModelConfig, PermissionRequirement, ProtocolError, ProviderCapabilities,
    RetrievalConfig, Retriever, RunnerOutcome, SkillConfig, SkillError, SkillManifest,
    SkillRegistry, ToolCall, ToolCatalog, ToolExecutor, ToolResult, ToolRisk, ToolSpec,
    UsageReport,
};
use serde_json::{Value, json};

/// Distinctive fixture line for the combined retrieval test:
/// `zelkova`/`quonset` occur only here.
const MARKER: &str = "zelkova quonset decision markerline alpha";

/// Monotonic counter making every fixture directory unique even
/// within one test-binary process run.
static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temporary fixture tree, removed from disk on drop.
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
            "dabi-ai-skills-{name}-{}-{nanos}-{sequence}",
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

/// Build a minimal valid spec for skill tests.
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

/// Catalog with one tool per relevant risk class (mirrors
/// `runner_loop.rs`): a read-only, a stage-only, and a mutation
/// tool, so filtering assertions can distinguish all three.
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

fn read_only_call(id: &str) -> ToolCall {
    call(id, "project.search", json!({"query": "x"}))
}

fn scene_plan_call(id: &str) -> ToolCall {
    call(id, "scene.plan", json!({"operations": []}))
}

/// A test manifest: `tools` empty means unrestricted.
fn manifest(name: &str, system_prompt: &str, tools: &[&str]) -> SkillManifest {
    SkillManifest {
        name: name.to_owned(),
        description: format!("test skill {name}"),
        system_prompt: system_prompt.to_owned(),
        tools: tools.iter().map(|tool| (*tool).to_owned()).collect(),
        version: "1.0.0".to_owned(),
    }
}

/// A registry over the test catalog with `manifests` registered
/// in the given order.
fn registry_with(manifests: Vec<SkillManifest>) -> SkillRegistry {
    let catalog = test_catalog();
    let mut registry = SkillRegistry::new();
    for skill in manifests {
        registry
            .register(skill, &catalog)
            .expect("test manifest must register");
    }
    registry
}

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: content.to_owned(),
    }
}

fn system_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: ChatRole::System,
        content: content.to_owned(),
    }
}

/// A request over `messages` (tools intentionally empty: the
/// runner refreshes them from its catalog each round).
fn request_with(messages: Vec<ChatMessage>) -> AiRunRequest {
    AiRunRequest {
        run_id: AiRunId(1),
        model: ModelConfig {
            provider_id: "stub-runner-provider".to_owned(),
            model: "stub-1".to_owned(),
            endpoint: String::new(),
            local_only: true,
        },
        messages,
        tools: Vec::new(),
    }
}

fn request() -> AiRunRequest {
    request_with(vec![user_message("do it")])
}

/// TEST DOUBLE (explicitly labeled, tests only): a scripted
/// provider mirroring `tests/runner_retrieval.rs`. Each `run`
/// records the request snapshot, emits `ToolProposed` for the
/// next scripted round (empty once exhausted), and returns the
/// next scripted usage (zero once exhausted).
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
/// executed call and answers `ok`, echoing the tool name.
struct StubExecutor {
    calls: Vec<ToolCall>,
}

impl StubExecutor {
    fn new() -> Self {
        Self { calls: Vec::new() }
    }
}

impl ToolExecutor for StubExecutor {
    fn execute(&mut self, call: &ToolCall, _spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        self.calls.push(call.clone());
        Ok(ToolResult {
            call_id: call.id.clone(),
            ok: true,
            output: json!({"tool": call.tool}),
            error: None,
        })
    }
}

/// Run `runner` once over `req` under `policy`, collecting events.
fn run(
    runner: &mut AiRunner,
    provider: &mut StubProvider,
    executor: &mut StubExecutor,
    req: AiRunRequest,
    policy: ApprovalPolicy,
) -> (Result<RunnerOutcome, ProtocolError>, Vec<AiEvent>) {
    let mut events = Vec::new();
    let result = runner.run(
        provider,
        executor,
        req,
        &policy,
        &dabi_ai_protocol::RunnerLimits::default(),
        &CancellationToken::new(),
        &mut |event| events.push(event),
    );
    (result, events)
}

fn run_default_policy(
    runner: &mut AiRunner,
    provider: &mut StubProvider,
    executor: &mut StubExecutor,
    req: AiRunRequest,
) -> (Result<RunnerOutcome, ProtocolError>, Vec<AiEvent>) {
    run(runner, provider, executor, req, ApprovalPolicy::default())
}

/// Tool names offered in `req`, in offer order.
fn offered_names(req: &AiRunRequest) -> Vec<String> {
    req.tools
        .iter()
        .map(|tool_spec| tool_spec.name.clone())
        .collect()
}

/// Contents of every system message in `req`, in order.
fn system_contents(req: &AiRunRequest) -> Vec<String> {
    req.messages
        .iter()
        .filter(|message| message.role == ChatRole::System)
        .map(|message| message.content.clone())
        .collect()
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

#[test]
fn registry_list_is_sorted_regardless_of_registration_order() {
    let mut registry = SkillRegistry::new();
    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);
    assert_eq!(registry.list(), Vec::<&SkillManifest>::new());
    assert!(registry.get("alpha").is_none());

    let catalog = test_catalog();
    for skill in [
        manifest("zeta", "PROMPT-ZETA", &[]),
        manifest("alpha", "PROMPT-ALPHA", &[]),
        manifest("mid", "PROMPT-MID", &[]),
    ] {
        registry
            .register(skill, &catalog)
            .expect("manifest registers");
    }

    assert_eq!(registry.len(), 3);
    assert!(!registry.is_empty());
    let names: Vec<&str> = registry
        .list()
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    assert_eq!(names, ["alpha", "mid", "zeta"]);
    assert_eq!(
        registry
            .get("alpha")
            .expect("alpha registered")
            .system_prompt,
        "PROMPT-ALPHA"
    );
    assert_eq!(
        registry
            .get("zeta")
            .expect("zeta registered")
            .to_chat_message(),
        system_message("PROMPT-ZETA")
    );
}

#[test]
fn register_rejects_empty_name() {
    let catalog = test_catalog();
    for name in ["", "   "] {
        let mut registry = SkillRegistry::new();
        let result = registry.register(manifest(name, "PROMPT", &[]), &catalog);
        assert_eq!(result, Err(SkillError::EmptyName), "name {name:?}");
        assert!(registry.is_empty(), "a failed registration stores nothing");
    }
}

#[test]
fn register_rejects_empty_system_prompt() {
    let catalog = test_catalog();
    for prompt in ["", "  \t "] {
        let mut registry = SkillRegistry::new();
        let result = registry.register(manifest("skill-a", prompt, &[]), &catalog);
        assert_eq!(
            result,
            Err(SkillError::EmptySystemPrompt("skill-a".to_owned())),
            "prompt {prompt:?}"
        );
        assert!(registry.is_empty());
    }
}

#[test]
fn register_rejects_duplicate_name_and_keeps_first() {
    let catalog = test_catalog();
    let mut registry = SkillRegistry::new();
    registry
        .register(manifest("skill-a", "FIRST", &[]), &catalog)
        .expect("first registration succeeds");

    let result = registry.register(manifest("skill-a", "SECOND", &[]), &catalog);
    assert_eq!(
        result,
        Err(SkillError::DuplicateSkill("skill-a".to_owned()))
    );
    assert_eq!(registry.len(), 1);
    assert_eq!(
        registry
            .get("skill-a")
            .expect("skill-a present")
            .system_prompt,
        "FIRST",
        "a duplicate registration must not overwrite the first manifest"
    );
}

#[test]
fn register_rejects_unknown_tool_naming_first_unknown() {
    let catalog = test_catalog();
    let mut registry = SkillRegistry::new();
    let result = registry.register(
        manifest(
            "skill-a",
            "PROMPT",
            &["project.search", "bogus.tool", "also.bad"],
        ),
        &catalog,
    );
    assert_eq!(
        result,
        Err(SkillError::UnknownTool {
            skill: "skill-a".to_owned(),
            tool: "bogus.tool".to_owned(),
        }),
        "the first unknown tool in manifest order is reported"
    );
    assert!(registry.is_empty());
    assert!(registry.get("skill-a").is_none());
}

#[test]
fn unregister_removes_and_reports_presence() {
    let mut registry = registry_with(vec![
        manifest("skill-a", "PROMPT-A", &[]),
        manifest("skill-b", "PROMPT-B", &[]),
    ]);
    assert!(registry.unregister("skill-a"));
    assert_eq!(registry.len(), 1);
    assert!(registry.get("skill-a").is_none());
    assert!(
        !registry.unregister("skill-a"),
        "second removal finds nothing"
    );
    assert!(!registry.unregister("never-registered"));
    assert_eq!(
        registry
            .get("skill-b")
            .expect("skill-b remains")
            .system_prompt,
        "PROMPT-B"
    );
}

#[test]
fn resolve_active_preserves_activation_order_and_dedupes() {
    let registry = registry_with(vec![
        manifest("alpha", "PROMPT-ALPHA", &[]),
        manifest("zeta", "PROMPT-ZETA", &[]),
    ]);

    let resolved = registry
        .resolve_active(&["zeta".to_owned(), "alpha".to_owned(), "zeta".to_owned()])
        .expect("all names resolve");
    let names: Vec<&str> = resolved.iter().map(|skill| skill.name.as_str()).collect();
    assert_eq!(
        names,
        ["zeta", "alpha"],
        "activation order (not sorted order), duplicates applied once"
    );

    assert_eq!(
        registry.resolve_active(&[]).expect("empty active resolves"),
        Vec::<&SkillManifest>::new()
    );
    assert_eq!(
        registry.resolve_active(&["alpha".to_owned(), "missing.skill".to_owned()]),
        Err(ProtocolError::UnknownSkill("missing.skill".to_owned()))
    );
}

#[test]
fn activation_injects_system_prompts_in_activation_order_before_user() {
    let registry = registry_with(vec![
        manifest("alpha", "PROMPT-ALPHA", &[]),
        manifest("zeta", "PROMPT-ZETA", &[]),
    ]);
    let config = SkillConfig::new(
        Arc::new(registry),
        vec!["zeta".to_owned(), "alpha".to_owned()],
    );
    let mut runner = AiRunner::with_skills(test_catalog(), config);
    assert_eq!(
        runner.skills().map(|config| config.active.clone()),
        Some(vec!["zeta".to_owned(), "alpha".to_owned()]),
        "with_skills must store the config in activation order"
    );
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 1);
    assert_eq!(
        provider.requests[0].messages,
        vec![
            system_message("PROMPT-ZETA"),
            system_message("PROMPT-ALPHA"),
            user_message("do it"),
        ],
        "skill prompts precede the host messages in activation order"
    );
    assert_eq!(executor.calls.len(), 0);
}

#[test]
fn activation_applies_once_and_filters_offers_across_rounds() {
    let registry = registry_with(vec![manifest(
        "searcher",
        "PROMPT-SEARCHER",
        &["project.search"],
    )]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(registry), vec!["searcher".to_owned()]),
    );
    // Round 1 proposes the one allowed read-only call; the
    // exhausted script makes round 2 a text-only final round.
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 2);
    assert_eq!(
        executor.calls,
        vec![read_only_call("call-1")],
        "the allowed tool still executes under the filter"
    );
    for recorded in &provider.requests {
        assert_eq!(
            offered_names(recorded),
            ["project.search"],
            "every round offers only the skill's allowed subset"
        );
        assert_eq!(
            system_contents(recorded),
            ["PROMPT-SEARCHER"],
            "the skill prompt appears exactly once in every round"
        );
    }
    let round_two = &provider.requests[1];
    assert_eq!(
        round_two
            .messages
            .iter()
            .map(|message| message.role)
            .collect::<Vec<ChatRole>>(),
        [
            ChatRole::System,
            ChatRole::User,
            ChatRole::Assistant,
            ChatRole::Tool
        ]
    );
}

#[test]
fn tool_filtering_offers_union_of_active_skills() {
    let registry = registry_with(vec![
        manifest("searcher", "PROMPT-A", &["project.search"]),
        manifest("planner", "PROMPT-B", &["scene.plan"]),
    ]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(
            Arc::new(registry),
            vec!["searcher".to_owned(), "planner".to_owned()],
        ),
    );
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        offered_names(&provider.requests[0]),
        ["project.search", "scene.plan"],
        "offered tools are the catalog-ordered union of the active skills, mutation excluded"
    );
}

#[test]
fn empty_tools_skill_is_unrestricted() {
    let registry = registry_with(vec![
        manifest("searcher", "PROMPT-A", &["project.search"]),
        manifest("open", "PROMPT-B", &[]),
    ]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(
            Arc::new(registry),
            vec!["searcher".to_owned(), "open".to_owned()],
        ),
    );
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        offered_names(&provider.requests[0]),
        ["project.search", "scene.plan", "transaction.apply"],
        "one unrestricted (empty-tools) skill lifts the restriction for the whole run"
    );
}

#[test]
fn disallowed_proposal_aborts_before_staging_approval_and_execution() {
    let registry = registry_with(vec![manifest(
        "searcher",
        "PROMPT-SEARCHER",
        &["project.search"],
    )]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(registry), vec!["searcher".to_owned()]),
    );
    // scene.plan is in the catalog but outside the skill's
    // allowed subset: the offered-list filter alone would not
    // stop it (catalog validation is catalog-global), so the
    // runner's validation layer must abort the run here.
    let mut provider = StubProvider::new(vec![vec![scene_plan_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, events) = run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert_eq!(
        result,
        Err(ProtocolError::ToolNotAllowedBySkills(
            "scene.plan".to_owned()
        ))
    );
    assert_eq!(provider.call_count(), 1);
    assert_eq!(offered_names(&provider.requests[0]), ["project.search"]);
    assert_eq!(
        executor.calls.len(),
        0,
        "a disallowed proposal must never reach the executor"
    );
    assert_eq!(
        event_kinds(&events),
        ["ToolProposed"],
        "the proposal was forwarded at collection, then aborted before staging/approval"
    );
}

#[test]
fn unknown_catalog_tool_still_fails_as_unknown_tool_under_skills() {
    let registry = registry_with(vec![manifest(
        "searcher",
        "PROMPT-SEARCHER",
        &["project.search"],
    )]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(registry), vec!["searcher".to_owned()]),
    );
    let mut provider = StubProvider::new(
        vec![vec![call("call-1", "nope.nope", json!({}))]],
        Vec::new(),
    );
    let mut executor = StubExecutor::new();

    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert_eq!(
        result,
        Err(ProtocolError::UnknownTool("nope.nope".to_owned())),
        "the catalog check precedes the skill gate: unknown-to-catalog stays UnknownTool"
    );
    assert_eq!(executor.calls.len(), 0);
}

#[test]
fn unknown_active_skill_errors_before_any_provider_call() {
    // A typo'd second active name fails the whole activation.
    let registry = registry_with(vec![manifest("skill-a", "PROMPT-A", &[])]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(
            Arc::new(registry),
            vec!["skill-a".to_owned(), "missing.skill".to_owned()],
        ),
    );
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, events) = run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert_eq!(
        result,
        Err(ProtocolError::UnknownSkill("missing.skill".to_owned()))
    );
    assert_eq!(
        provider.call_count(),
        0,
        "resolution precedes any provider call"
    );
    assert_eq!(executor.calls.len(), 0);
    assert_eq!(events, Vec::<AiEvent>::new());

    // Same fail-fast over an entirely empty registry.
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(SkillRegistry::new()), vec!["ghost".to_owned()]),
    );
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();

    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());

    assert_eq!(result, Err(ProtocolError::UnknownSkill("ghost".to_owned())));
    assert_eq!(provider.call_count(), 0);
}

#[test]
fn skills_precede_retrieved_context_in_round_one() {
    let fixture = Fixture::with_progress("skills-and-retrieval");
    let retriever = Arc::new(Retriever::build(&fixture.root).expect("fixture must build"));
    let registry = registry_with(vec![
        manifest("one", "SKILL-PROMPT-ONE", &[]),
        manifest("two", "SKILL-PROMPT-TWO", &[]),
    ]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(registry), vec!["one".to_owned(), "two".to_owned()]),
    );
    runner.set_retrieval(Some(RetrievalConfig::new(retriever, 3)));
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();
    let query = "summarise the zelkova quonset decision";

    let (result, _events) = run_default_policy(
        &mut runner,
        &mut provider,
        &mut executor,
        request_with(vec![user_message(query)]),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 1);
    let recorded = &provider.requests[0];
    assert_eq!(
        recorded.messages.len(),
        4,
        "two skill prompts + retrieved context + the user message"
    );
    assert_eq!(recorded.messages[0], system_message("SKILL-PROMPT-ONE"));
    assert_eq!(recorded.messages[1], system_message("SKILL-PROMPT-TWO"));
    assert_eq!(recorded.messages[2].role, ChatRole::System);
    assert!(
        recorded.messages[2].content.contains(MARKER),
        "retrieved context lands after the skill prompts:\n{}",
        recorded.messages[2].content
    );
    assert_eq!(recorded.messages[3], user_message(query));
}

#[test]
fn no_skills_config_is_byte_identical_to_baseline() {
    // Baseline: default runner, no SkillConfig.
    let mut baseline_runner = AiRunner::new(test_catalog());
    assert!(
        baseline_runner.skills().is_none(),
        "skills are off by default"
    );
    let mut baseline_provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut baseline_executor = StubExecutor::new();
    let (baseline_result, _events) = run_default_policy(
        &mut baseline_runner,
        &mut baseline_provider,
        &mut baseline_executor,
        request(),
    );

    // Skills configured but with an empty registry and no active
    // names: activation must be a pure no-op.
    let mut skill_runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(SkillRegistry::new()), Vec::new()),
    );
    let mut skill_provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut skill_executor = StubExecutor::new();
    let (skill_result, _events) = run_default_policy(
        &mut skill_runner,
        &mut skill_provider,
        &mut skill_executor,
        request(),
    );

    assert_eq!(baseline_result, skill_result);
    assert!(matches!(skill_result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(baseline_provider.call_count(), 2);
    assert_eq!(
        skill_provider.requests, baseline_provider.requests,
        "every recorded request (messages + offered tools) must be identical with empty skills"
    );
    assert_eq!(skill_executor.calls, baseline_executor.calls);
}

#[test]
fn deactivation_between_runs_restores_unfiltered_offers() {
    let registry = registry_with(vec![manifest(
        "searcher",
        "PROMPT-SEARCHER",
        &["project.search"],
    )]);
    let mut runner = AiRunner::with_skills(
        test_catalog(),
        SkillConfig::new(Arc::new(registry), vec!["searcher".to_owned()]),
    );

    // Run 1 (skills active): offers are filtered, nothing runs.
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();
    let (result, _events) =
        run_default_policy(&mut runner, &mut provider, &mut executor, request());
    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(offered_names(&provider.requests[0]), ["project.search"]);
    assert_eq!(system_contents(&provider.requests[0]), ["PROMPT-SEARCHER"]);

    // Deactivate between runs; run 2 must be unfiltered again.
    runner.set_skills(None);
    assert!(runner.skills().is_none());
    let mut provider = StubProvider::new(vec![vec![scene_plan_call("call-2")]], Vec::new());
    let mut executor = StubExecutor::new();
    let policy = ApprovalPolicy {
        auto_approve_read_only: true,
        auto_approve_stage: true,
    };
    let (result, _events) = run(&mut runner, &mut provider, &mut executor, request(), policy);

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(
        offered_names(&provider.requests[0]),
        ["project.search", "scene.plan", "transaction.apply"],
        "the run after deactivation offers the full catalog again"
    );
    assert_eq!(
        system_contents(&provider.requests[0]),
        Vec::<String>::new(),
        "no skill prompt is injected after deactivation"
    );
    assert_eq!(
        executor.calls,
        vec![scene_plan_call("call-2")],
        "the formerly filtered-out tool now executes"
    );
}

#[test]
fn runner_skill_config_and_registry_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AiRunner>();
    assert_send_sync::<SkillConfig>();
    assert_send_sync::<SkillRegistry>();
    assert_send_sync::<SkillManifest>();
}
