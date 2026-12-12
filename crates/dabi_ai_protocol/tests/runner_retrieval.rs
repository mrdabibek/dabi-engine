//! Integration tests for opt-in retrieved-context injection in
//! the generic multi-turn host loop ([`AiRunner`]): the runner
//! inserts [`RetrievalContext::to_chat_message`] output at the
//! start of the first provider round's request, at most once per
//! run, and injects nothing when retrieval is disabled, the
//! index is empty, or the query has no hits.
//!
//! The `StubProvider`/`StubExecutor` below mirror the explicitly
//! labeled test doubles in `tests/runner_loop.rs` (deterministic
//! mocks in tests only): the provider records every
//! [`AiRunRequest`] snapshot it is handed, exactly as the real
//! provider would serialize it. Fixture trees are built under
//! `std::env::temp_dir()` (unique subdir per test, removed on
//! drop) like `tests/retrieval.rs`. No network is touched.

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, ApprovalPolicy, CancellationToken,
    ChatMessage, ChatRole, ModelConfig, PermissionRequirement, ProtocolError, ProviderCapabilities,
    RetrievalConfig, Retriever, RunnerLimits, RunnerOutcome, ToolCall, ToolCatalog, ToolExecutor,
    ToolResult, ToolRisk, ToolSpec, UsageReport,
};
use serde_json::{Value, json};

/// Distinctive fixture line: `zelkova`/`quonset` occur only here.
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
            "dabi-ai-runner-retrieval-{name}-{}-{nanos}-{sequence}",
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

/// Catalog with one read-only tool (mirrors `runner_loop.rs`).
fn test_catalog() -> ToolCatalog {
    let mut catalog = ToolCatalog::new();
    catalog
        .register(spec_named("project.search", ToolRisk::ReadOnly))
        .expect("test spec registers");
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

fn usage(prompt_tokens: u64, completion_tokens: u64, tool_calls: u32) -> UsageReport {
    UsageReport {
        prompt_tokens,
        completion_tokens,
        tool_calls,
        estimated_cost_usd: None,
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

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: content.to_owned(),
    }
}

fn request_for(query: &str) -> AiRunRequest {
    request_with(vec![user_message(query)])
}

/// TEST DOUBLE (explicitly labeled, tests only): a scripted
/// provider mirroring `tests/runner_loop.rs`. Each `run` records
/// the request snapshot, emits `ToolProposed` for the next
/// scripted round (empty once exhausted), and returns the next
/// scripted usage (zero once exhausted).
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

/// Run `runner` once over `req` with the default policy/limits,
/// collecting (and discarding the contents of) events.
fn run(
    runner: &mut AiRunner,
    provider: &mut StubProvider,
    executor: &mut StubExecutor,
    req: AiRunRequest,
) -> Result<RunnerOutcome, ProtocolError> {
    runner.run(
        provider,
        executor,
        req,
        &ApprovalPolicy::default(),
        &RunnerLimits::default(),
        &CancellationToken::new(),
        &mut |_event| {},
    )
}

/// The retrieved system messages in `req`: system messages
/// carrying the fixture marker snippet.
fn retrieved_messages(req: &AiRunRequest) -> Vec<&ChatMessage> {
    req.messages
        .iter()
        .filter(|message| message.role == ChatRole::System && message.content.contains(MARKER))
        .collect()
}

#[test]
fn enabled_injects_retrieved_system_message_at_start_of_round_one() {
    let fixture = Fixture::with_progress("enabled");
    let retriever = Arc::new(Retriever::build(&fixture.root).expect("fixture must build"));
    let mut runner = AiRunner::with_retrieval(test_catalog(), RetrievalConfig::new(retriever, 3));
    assert_eq!(
        runner.retrieval().map(|config| config.top_k),
        Some(3),
        "with_retrieval must store the config"
    );
    let mut provider = StubProvider::new(vec![vec![]], vec![usage(10, 2, 0)]);
    let mut executor = StubExecutor::new();

    let result = run(
        &mut runner,
        &mut provider,
        &mut executor,
        request_for("summarise the zelkova quonset decision"),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 1);
    let req = &provider.requests[0];
    assert_eq!(req.messages.len(), 2, "injected system + original user");
    assert_eq!(req.messages[0].role, ChatRole::System);
    assert!(
        req.messages[0].content.contains(MARKER),
        "system message must carry the retrieved snippet:\n{}",
        req.messages[0].content
    );
    assert!(
        req.messages[0].content.contains("PROGRESS.md"),
        "system message must name the source file:\n{}",
        req.messages[0].content
    );
    assert_eq!(
        req.messages[1],
        user_message("summarise the zelkova quonset decision")
    );
    assert_eq!(retrieved_messages(req).len(), 1);
}

#[test]
fn injection_happens_once_and_is_not_duplicated_on_continuation() {
    let fixture = Fixture::with_progress("inject-once");
    let retriever = Arc::new(Retriever::build(&fixture.root).expect("fixture must build"));
    let mut runner = AiRunner::with_retrieval(test_catalog(), RetrievalConfig::new(retriever, 3));
    // Round 1 proposes a read-only call; the exhausted script
    // makes round 2 a text-only final round.
    let mut provider =
        StubProvider::new(vec![vec![read_only_call("call-1")]], vec![usage(10, 5, 1)]);
    let mut executor = StubExecutor::new();

    let result = run(
        &mut runner,
        &mut provider,
        &mut executor,
        request_for("summarise the zelkova quonset decision"),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 2);
    assert_eq!(executor.calls, vec![read_only_call("call-1")]);

    let round_one = &provider.requests[0];
    assert_eq!(retrieved_messages(round_one).len(), 1);
    assert_eq!(round_one.messages[0].role, ChatRole::System);

    // Inject-once: the runner inserts exactly once (first round),
    // so the continuation round carries that same single copy in
    // the mutated request — never a second, duplicated injection.
    let round_two = &provider.requests[1];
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
    assert_eq!(round_two.messages.len(), 4, "system + user + echo + tool");
    assert_eq!(round_two.messages[0].role, ChatRole::System);
    assert_eq!(round_two.messages[1].role, ChatRole::User);
    assert_eq!(round_two.messages[2].role, ChatRole::Assistant);
    assert_eq!(round_two.messages[3].role, ChatRole::Tool);
}

#[test]
fn latest_user_message_is_the_retrieval_query() {
    let fixture = Fixture::with_progress("latest-user");
    let retriever = Arc::new(Retriever::build(&fixture.root).expect("fixture must build"));
    let mut runner = AiRunner::with_retrieval(test_catalog(), RetrievalConfig::new(retriever, 3));
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();
    let original_system = ChatMessage {
        role: ChatRole::System,
        content: "original system prompt".to_owned(),
    };
    let messages = vec![
        original_system.clone(),
        user_message("zzzznopeabsent first question"),
        ChatMessage {
            role: ChatRole::Assistant,
            content: "prior answer".to_owned(),
        },
        user_message("summarise the zelkova quonset decision"),
    ];

    let result = run(
        &mut runner,
        &mut provider,
        &mut executor,
        request_with(messages),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    let req = &provider.requests[0];
    assert_eq!(req.messages.len(), 5, "injected system + 4 original");
    assert_eq!(req.messages[0].role, ChatRole::System);
    assert!(
        req.messages[0].content.contains(MARKER),
        "query must come from the LATEST user message:\n{}",
        req.messages[0].content
    );
    assert_eq!(req.messages[1], original_system);
    assert_eq!(retrieved_messages(req).len(), 1);
}

#[test]
fn no_hit_query_injects_nothing() {
    let fixture = Fixture::with_progress("no-hit");
    let retriever = Arc::new(Retriever::build(&fixture.root).expect("fixture must build"));
    let mut runner = AiRunner::with_retrieval(test_catalog(), RetrievalConfig::new(retriever, 3));
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();
    let original = vec![user_message("explain zzzznopeabsent wobble")];

    let result = run(
        &mut runner,
        &mut provider,
        &mut executor,
        request_with(original.clone()),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 1);
    assert_eq!(
        provider.requests[0].messages, original,
        "no-hit query must leave the request unchanged (no empty system message)"
    );
}

#[test]
fn empty_index_injects_nothing() {
    let fixture = Fixture::new("empty-index");
    let retriever = Retriever::build(&fixture.root).expect("empty root builds an empty index");
    assert_eq!(retriever.document_count(), 0);
    let mut runner =
        AiRunner::with_retrieval(test_catalog(), RetrievalConfig::new(Arc::new(retriever), 3));
    let mut provider = StubProvider::new(vec![vec![]], Vec::new());
    let mut executor = StubExecutor::new();
    let original = vec![user_message("summarise the zelkova quonset decision")];

    let result = run(
        &mut runner,
        &mut provider,
        &mut executor,
        request_with(original.clone()),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.requests[0].messages, original);
}

#[test]
fn disabled_by_default_injects_nothing() {
    let fixture = Fixture::with_progress("disabled");
    // The fixture would hit for this query if retrieval were
    // configured; a default runner must not inject anything.
    let retriever = Retriever::build(&fixture.root).expect("fixture must build");
    assert!(
        !retriever.retrieve("zelkova quonset", 3).is_empty(),
        "fixture must be hittable, so the disabled assert below is meaningful"
    );
    let mut runner = AiRunner::new(test_catalog());
    assert!(runner.retrieval().is_none(), "retrieval is off by default");
    runner.set_retrieval(None);
    let mut provider = StubProvider::new(vec![vec![read_only_call("call-1")]], Vec::new());
    let mut executor = StubExecutor::new();
    let original = vec![user_message("summarise the zelkova quonset decision")];

    let result = run(
        &mut runner,
        &mut provider,
        &mut executor,
        request_with(original.clone()),
    );

    assert!(matches!(result, Ok(RunnerOutcome::Completed { .. })));
    assert_eq!(provider.call_count(), 2);
    assert_eq!(
        provider.requests[0].messages, original,
        "disabled (None) round 1 must be identical to a retrieval-less run"
    );
    assert!(
        provider.requests[1]
            .messages
            .iter()
            .all(|message| !(message.role == ChatRole::System && message.content.contains(MARKER))),
        "disabled runs never carry a retrieved system message"
    );
}
