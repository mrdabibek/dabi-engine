//! Integration tests for the feature-gated OpenAI-compatible
//! provider (`provider-ureq`): real `ureq` HTTP against a loopback
//! stub server (test-only infrastructure: a `TcpListener` thread
//! that accepts connections, captures one request, and replies with
//! a canned response). No external network is touched.
//!
//! The whole file is compiled out unless `provider-ureq` is enabled,
//! so the default-feature build stays offline-safe.

#![cfg(feature = "provider-ureq")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use dabi_ai_protocol::provider::{MAX_CONTEXT_TOKENS, PROVIDER_ID};
use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, CancellationToken, ChatMessage, ChatRole,
    ModelConfig, OpenAiCompatibleProvider, PermissionRequirement, ProtocolError,
    ProviderCapabilities, ToolRisk, ToolSpec, UsageReport,
};
use serde_json::{Value, json};

/// One HTTP request exactly as the stub server received it.
#[derive(Clone, Debug)]
struct CapturedRequest {
    request_line: String,
    /// `(lowercased header name, value)` pairs in arrival order.
    headers: Vec<(String, String)>,
    body: String,
}

impl CapturedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn json_body(&self) -> Value {
        serde_json::from_str(&self.body).expect("request body must be JSON")
    }
}

/// Loopback stub HTTP server: accepts connections on a background
/// thread until [`StubServer::finish`] flips the shutdown flag.
/// The listener is non-blocking (polled with short sleeps) so the
/// thread always exits promptly on shutdown, including the
/// cancelled-before-connect test where no connection ever arrives.
struct StubServer {
    addr: SocketAddr,
    accepts: Arc<AtomicUsize>,
    captured: Arc<Mutex<Option<CapturedRequest>>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl StubServer {
    /// Start a stub that answers every accepted request with the
    /// given status line and body (`connection: close`).
    fn start(status: u16, reason: &str, response_body: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("stub must bind loopback");
        listener
            .set_nonblocking(true)
            .expect("stub listener must be non-blocking");
        let addr = listener.local_addr().expect("stub must have a local addr");
        let accepts = Arc::new(AtomicUsize::new(0));
        let captured: Arc<Mutex<Option<CapturedRequest>>> = Arc::new(Mutex::new(None));
        let shutdown = Arc::new(AtomicBool::new(false));
        let response = format!(
            "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{response_body}",
            response_body.len()
        );
        let thread_accepts = accepts.clone();
        let thread_captured = captured.clone();
        let thread_shutdown = shutdown.clone();
        let handle = thread::spawn(move || {
            loop {
                if thread_shutdown.load(Ordering::SeqCst) {
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        thread_accepts.fetch_add(1, Ordering::SeqCst);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        if let Some(request) = read_request(&mut stream) {
                            *thread_captured.lock().expect("capture mutex") = Some(request);
                        }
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
            accepts,
            captured,
            shutdown,
            handle: Some(handle),
        }
    }

    /// `http://127.0.0.1:<port><suffix>` endpoint for a run request.
    fn endpoint(&self, suffix: &str) -> String {
        format!("http://{}{suffix}", self.addr)
    }

    fn accepts(&self) -> usize {
        self.accepts.load(Ordering::SeqCst)
    }

    fn captured(&self) -> CapturedRequest {
        self.captured
            .lock()
            .expect("capture mutex")
            .clone()
            .expect("stub must have captured a request")
    }

    /// Stop the accept loop and join the server thread.
    fn finish(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Minimal HTTP/1.1 request reader for the stub: reads until the
/// header block is complete, parses `content-length`, then reads
/// exactly that many body bytes.
fn read_request(stream: &mut TcpStream) -> Option<CapturedRequest> {
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 4096];
    let header_end;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return None,
            Ok(count) => buffer.extend_from_slice(&chunk[..count]),
        }
        if let Some(position) = find_subslice(&buffer, b"\r\n\r\n") {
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
    let mut headers = Vec::new();
    let mut content_length = 0_usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim().to_owned();
            if name == "content-length" {
                content_length = value.parse().unwrap_or(0);
            }
            headers.push((name, value));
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
    Some(CapturedRequest {
        request_line,
        headers,
        body,
    })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn tool_spec() -> ToolSpec {
    ToolSpec {
        name: "project.search".to_owned(),
        description: "Search project files.".to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": { "query": { "type": "string" } },
            "required": ["query"],
        }),
        output_schema: json!({ "type": "object", "properties": {} }),
        risk: ToolRisk::ReadOnly,
        required_permission: PermissionRequirement::required_for(ToolRisk::ReadOnly),
    }
}

fn run_request(endpoint: String) -> AiRunRequest {
    AiRunRequest {
        run_id: AiRunId(1),
        model: ModelConfig {
            provider_id: PROVIDER_ID.to_owned(),
            model: "test-model".to_owned(),
            endpoint,
            local_only: true,
        },
        messages: vec![
            ChatMessage {
                role: ChatRole::System,
                content: "You are helpful.".to_owned(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "find x".to_owned(),
            },
        ],
        tools: vec![tool_spec()],
    }
}

/// Run the provider, collecting every emitted event.
fn run(
    provider: &mut OpenAiCompatibleProvider,
    req: &AiRunRequest,
    token: &CancellationToken,
) -> (Result<UsageReport, ProtocolError>, Vec<AiEvent>) {
    let mut events = Vec::new();
    let result = provider.run(req, token, &mut |event| events.push(event));
    (result, events)
}

const HAPPY_BODY: &str = r#"{"id":"chatcmpl-test","object":"chat.completion","created":0,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"project.search","arguments":"{\"query\":\"x\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}"#;

const BAD_ARGUMENTS_BODY: &str = r#"{"id":"chatcmpl-test","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"project.search","arguments":"{not json"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#;

const TEXT_ONLY_BODY: &str = r#"{"id":"chatcmpl-test","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;

#[test]
fn happy_tool_call_sends_openai_shape_and_emits_tool_proposed() {
    let server = StubServer::start(200, "OK", HAPPY_BODY);
    let mut provider = OpenAiCompatibleProvider::new(Some("testkey".to_owned()));
    let req = run_request(server.endpoint("/v1"));

    let (result, events) = run(&mut provider, &req, &CancellationToken::new());
    let captured = server.captured();
    server.finish();

    let usage = result.expect("happy path must succeed");
    assert_eq!(usage.prompt_tokens, 11);
    assert_eq!(usage.completion_tokens, 7);
    assert_eq!(usage.tool_calls, 1);
    assert_eq!(usage.estimated_cost_usd, None);

    assert_eq!(events.len(), 1, "exactly one ToolProposed event");
    match &events[0] {
        AiEvent::ToolProposed { call } => {
            assert_eq!(call.id, "call_1");
            assert_eq!(call.tool, "project.search");
            assert_eq!(call.arguments, json!({"query": "x"}));
        }
        other => panic!("expected ToolProposed, got {other:?}"),
    }

    assert_eq!(captured.request_line, "POST /v1/chat/completions HTTP/1.1");
    assert_eq!(
        captured.header("authorization"),
        Some("Bearer testkey"),
        "bearer header must carry the explicit api_key"
    );
    let body = captured.json_body();
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["tool_choice"], "auto");
    assert_eq!(body["tools"][0]["type"], "function");
    assert_eq!(body["tools"][0]["function"]["name"], "project.search");
    assert_eq!(
        body["tools"][0]["function"]["description"],
        "Search project files."
    );
    assert_eq!(
        body["tools"][0]["function"]["parameters"],
        tool_spec().input_schema,
        "ToolSpec.input_schema must become the function parameters"
    );
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][0]["content"], "You are helpful.");
    assert_eq!(body["messages"][1]["role"], "user");
    assert_eq!(body["messages"][1]["content"], "find x");
}

#[test]
fn no_api_key_sends_no_authorization_header() {
    let server = StubServer::start(200, "OK", HAPPY_BODY);
    let mut provider = OpenAiCompatibleProvider::new(None);
    let req = run_request(server.endpoint("/v1"));

    let (result, _events) = run(&mut provider, &req, &CancellationToken::new());
    let captured = server.captured();
    server.finish();

    result.expect("happy path must succeed without a key");
    assert_eq!(
        captured.header("authorization"),
        None,
        "local endpoints need no Authorization header"
    );
}

#[test]
fn http_500_returns_provider_http_with_body() {
    let server = StubServer::start(
        500,
        "Internal Server Error",
        r#"{"error":{"message":"stub boom"}}"#,
    );
    let mut provider = OpenAiCompatibleProvider::new(Some("testkey".to_owned()));
    let req = run_request(server.endpoint("/v1"));

    let (result, events) = run(&mut provider, &req, &CancellationToken::new());
    server.finish();

    match result {
        Err(ProtocolError::ProviderHttp { status, body }) => {
            assert_eq!(status, 500);
            assert!(
                body.contains("stub boom"),
                "error body must carry the stub text, got {body:?}"
            );
        }
        other => panic!("expected ProviderHttp, got {other:?}"),
    }
    assert!(events.is_empty(), "no events on HTTP error");
}

#[test]
fn cancelled_token_aborts_before_http() {
    let server = StubServer::start(200, "OK", HAPPY_BODY);
    let mut provider = OpenAiCompatibleProvider::new(Some("testkey".to_owned()));
    let req = run_request(server.endpoint("/v1"));
    let token = CancellationToken::new();
    token.cancel();

    let (result, events) = run(&mut provider, &req, &token);
    let accepts = server.accepts();
    server.finish();

    assert_eq!(result, Err(ProtocolError::Cancelled));
    assert!(events.is_empty(), "no events for a cancelled run");
    assert_eq!(accepts, 0, "cancelled run must not hit the network");
}

#[test]
fn malformed_tool_arguments_error_and_emit_nothing() {
    let server = StubServer::start(200, "OK", BAD_ARGUMENTS_BODY);
    let mut provider = OpenAiCompatibleProvider::new(None);
    let req = run_request(server.endpoint("/v1"));

    let (result, events) = run(&mut provider, &req, &CancellationToken::new());
    server.finish();

    assert!(
        matches!(result, Err(ProtocolError::InvalidArguments(_))),
        "invalid JSON arguments must fail the run, got {result:?}"
    );
    assert!(
        events.is_empty(),
        "no ToolProposed may be emitted before all calls validate"
    );
}

#[test]
fn endpoint_trailing_slash_is_normalized() {
    let server = StubServer::start(200, "OK", HAPPY_BODY);
    let mut provider = OpenAiCompatibleProvider::new(None);
    let req = run_request(server.endpoint("/v1/"));

    let (result, _events) = run(&mut provider, &req, &CancellationToken::new());
    let captured = server.captured();
    server.finish();

    result.expect("trailing-slash endpoint must succeed");
    assert_eq!(captured.request_line, "POST /v1/chat/completions HTTP/1.1");
}

#[test]
fn endpoint_already_ending_in_chat_completions_is_not_doubled() {
    let server = StubServer::start(200, "OK", HAPPY_BODY);
    let mut provider = OpenAiCompatibleProvider::new(None);
    let req = run_request(server.endpoint("/v1/chat/completions"));

    let (result, _events) = run(&mut provider, &req, &CancellationToken::new());
    let captured = server.captured();
    server.finish();

    result.expect("fully-qualified endpoint must succeed");
    assert_eq!(captured.request_line, "POST /v1/chat/completions HTTP/1.1");
}

#[test]
fn id_and_capabilities_are_the_documented_consts() {
    let provider = OpenAiCompatibleProvider::with_agent(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(5)))
            .http_status_as_error(false)
            .build()
            .new_agent(),
        None,
    );

    assert_eq!(provider.id(), PROVIDER_ID);
    assert_eq!(PROVIDER_ID, "openai-compatible");
    assert_eq!(
        provider.capabilities(),
        ProviderCapabilities {
            streaming: false,
            tool_calling: true,
            structured_output: false,
            vision: false,
            max_context_tokens: MAX_CONTEXT_TOKENS,
        }
    );
    assert_eq!(MAX_CONTEXT_TOKENS, 128_000);
}

#[test]
fn malformed_response_json_is_a_transport_error() {
    let server = StubServer::start(200, "OK", "not json");
    let mut provider = OpenAiCompatibleProvider::new(None);
    let req = run_request(server.endpoint("/v1"));

    let (result, events) = run(&mut provider, &req, &CancellationToken::new());
    server.finish();

    match result {
        Err(ProtocolError::ProviderTransport(message)) => {
            assert!(message.starts_with("malformed response"), "got {message:?}");
        }
        other => panic!("expected ProviderTransport, got {other:?}"),
    }
    assert!(events.is_empty(), "no events on a malformed response");
}

#[test]
fn text_only_response_returns_usage_without_events() {
    let server = StubServer::start(200, "OK", TEXT_ONLY_BODY);
    let mut provider = OpenAiCompatibleProvider::new(None);
    let req = run_request(server.endpoint("/v1"));

    let (result, events) = run(&mut provider, &req, &CancellationToken::new());
    server.finish();

    let usage = result.expect("text-only response must succeed");
    assert_eq!(usage.prompt_tokens, 3);
    assert_eq!(usage.completion_tokens, 2);
    assert_eq!(usage.tool_calls, 0);
    assert_eq!(usage.estimated_cost_usd, None);
    assert!(
        events.is_empty(),
        "v1 surfaces no assistant-text event, got {events:?}"
    );
}
