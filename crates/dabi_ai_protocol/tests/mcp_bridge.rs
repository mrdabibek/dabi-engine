//! Integration tests for the MCP stdio bridge
//! (`dabi_ai_protocol::mcp`, spec §10.3/§3.3).
//!
//! In-memory tests drive [`run_mcp_bridge`] over `Cursor` readers
//! and `Vec` writers with the explicitly-labeled **test-double**
//! executors below (they record calls and return canned results;
//! the only *real* executor in this test file is the example
//! binary's `project.search`, exercised end-to-end by the
//! subprocess smoke test at the bottom).
//!
//! Protocol facts (fetched 2026-12-12) are pinned here:
//! `2025-11-25` negotiation + `tools/list`/`tools/call` shapes from
//! <https://modelcontextprotocol.io/specification/2025-11-25/server/tools>
//! and …/basic/lifecycle; `-32700`/`-32601`/`-32602`/`-32600`
//! error codes from <https://www.jsonrpc.org/specification>.

use std::fs;
use std::io::{Cursor, Write as _};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_ai_protocol::{
    LATEST_PROTOCOL_VERSION, ProtocolError, ToolCall, ToolCatalog, ToolExecutor, ToolResult,
    ToolSpec, default_catalog, run_mcp_bridge,
};
use serde_json::{Value, json};

/// How a test-double executor answers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// `Ok` + `ok:true`, echoing the call (tool + arguments).
    EchoOk,
    /// `Ok` + `ok:false` with an error message (in-band failure).
    OkFailure,
    /// `Err(ProtocolError)` (runner-style executor failure).
    ErrTransport,
    /// `Ok` but with a wrong `call_id` (contract violation).
    WrongCallId,
}

/// Explicitly-labeled test double: records every call it receives
/// and answers per its [`Mode`]. Never used outside these tests.
struct RecordingExecutor {
    mode: Mode,
    calls: Vec<ToolCall>,
}

impl RecordingExecutor {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            calls: Vec::new(),
        }
    }
}

impl ToolExecutor for RecordingExecutor {
    fn execute(&mut self, call: &ToolCall, _spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        self.calls.push(call.clone());
        match self.mode {
            Mode::EchoOk => Ok(ToolResult {
                call_id: call.id.clone(),
                ok: true,
                output: json!({ "tool": call.tool, "args": call.arguments }),
                error: None,
            }),
            Mode::OkFailure => Ok(ToolResult {
                call_id: call.id.clone(),
                ok: false,
                output: json!({ "error": "boom failure" }),
                error: Some("boom failure".to_owned()),
            }),
            Mode::ErrTransport => Err(ProtocolError::ProviderTransport(
                "transport boom".to_owned(),
            )),
            Mode::WrongCallId => Ok(ToolResult {
                call_id: "someone-else".to_owned(),
                ok: true,
                output: json!({ "tool": call.tool }),
                error: None,
            }),
        }
    }
}

/// One JSON-RPC request object as a JSON value. By-value parts
/// are intentional test ergonomics (call sites pass `json!`
/// temporaries they do not reuse).
#[allow(clippy::needless_pass_by_value)]
fn request(id: Value, method: &str, params: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
}

/// Render messages as newline-delimited input lines.
fn input(lines: &[Value]) -> String {
    let mut text = String::new();
    for line in lines {
        text.push_str(&line.to_string());
        text.push('\n');
    }
    text
}

/// Run the bridge over `text` in memory; returns the response
/// count it reports plus every response line parsed as JSON.
fn run_bridge(
    text: &str,
    catalog: &ToolCatalog,
    executor: &mut RecordingExecutor,
) -> (usize, Vec<Value>) {
    let mut output: Vec<u8> = Vec::new();
    let count = run_mcp_bridge(Cursor::new(text.as_bytes()), &mut output, catalog, executor)
        .expect("bridge loop must not fail on in-memory IO");
    let text_out = String::from_utf8(output).expect("bridge output must be UTF-8");
    let responses: Vec<Value> = text_out
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("each response line must parse as JSON"))
        .collect();
    assert_eq!(
        count,
        responses.len(),
        "reported count must match lines written"
    );
    (count, responses)
}

fn initialize_params(version: &str) -> Value {
    json!({
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": { "name": "test-client", "version": "0.0.1" },
    })
}

#[test]
fn initialize_echoes_supported_version_and_advertises_tools() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[request(
            json!(1),
            "initialize",
            initialize_params("2025-11-25"),
        )]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses.len(), 1);
    let response = &responses[0];
    assert_eq!(response["jsonrpc"], "2.0");
    assert_eq!(response["id"], json!(1));
    let result = &response["result"];
    assert_eq!(result["protocolVersion"], "2025-11-25");
    // tools capability present, and empty: listChanged must NOT be
    // claimed by a bridge that never emits it.
    assert_eq!(result["capabilities"], json!({ "tools": {} }));
    assert_eq!(result["serverInfo"]["name"], "dabi");
    assert_eq!(
        result["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION"),
        "serverInfo.version is this crate's version"
    );
}

#[test]
fn initialize_negotiates_supported_older_and_falls_back_to_latest() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[
            request(json!(1), "initialize", initialize_params("2025-03-26")),
            request(json!(2), "initialize", initialize_params("1900-01-01")),
        ]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses.len(), 2);
    assert_eq!(
        responses[0]["result"]["protocolVersion"], "2025-03-26",
        "a supported client version is echoed back"
    );
    assert_eq!(
        responses[1]["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION,
        "an unsupported version gets our latest, per spec negotiation"
    );
    assert_eq!(LATEST_PROTOCOL_VERSION, "2025-11-25");
}

#[test]
fn initialize_without_protocol_version_is_invalid_params() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let mut params = initialize_params("2025-11-25");
    params
        .as_object_mut()
        .expect("params is an object")
        .remove("protocolVersion");
    let (_, responses) = run_bridge(
        &input(&[request(json!(7), "initialize", params)]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses[0]["error"]["code"], -32602);
    assert_eq!(responses[0]["id"], json!(7));
}

#[test]
fn tools_list_matches_default_catalog_names_and_schemas() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[request(json!(1), "tools/list", json!({}))]),
        &catalog,
        &mut executor,
    );
    let tools = responses[0]["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 21);
    let expected: Vec<Value> = catalog
        .list()
        .iter()
        .map(|spec| {
            json!({
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.input_schema,
                "outputSchema": spec.output_schema,
            })
        })
        .collect();
    assert_eq!(
        *tools, expected,
        "tools/list must mirror the catalog verbatim, sorted"
    );
    // Spot-pin the two fields the task calls out on a known tool.
    let search = tools
        .iter()
        .find(|tool| tool["name"] == "project.search")
        .expect("project.search listed");
    assert_eq!(
        search["description"],
        "Search project files/text for a query string."
    );
    assert_eq!(
        search["inputSchema"]["required"],
        json!(["query"]),
        "catalog input schema is carried verbatim"
    );
}

#[test]
fn tools_call_success_shape_and_executor_receives_the_call() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[request(
            json!("abc"),
            "tools/call",
            json!({ "name": "project.search", "arguments": { "query": "needle" } }),
        )]),
        &catalog,
        &mut executor,
    );
    assert_eq!(executor.calls.len(), 1);
    assert_eq!(executor.calls[0].tool, "project.search");
    assert_eq!(executor.calls[0].arguments, json!({ "query": "needle" }));
    assert_eq!(
        executor.calls[0].id, "mcp-call-1",
        "bridge-generated call id starts at mcp-call-1"
    );
    let result = &responses[0]["result"];
    assert_eq!(responses[0]["id"], json!("abc"), "string ids echo verbatim");
    assert_eq!(result["isError"], false);
    let expected_output = json!({ "tool": "project.search", "args": { "query": "needle" } });
    assert_eq!(result["structuredContent"], expected_output);
    let content = result["content"].as_array().expect("content array");
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    assert_eq!(
        content[0]["text"],
        expected_output.to_string(),
        "text content carries the serialized output"
    );
}

#[test]
fn tools_call_ok_false_maps_to_is_error_result_not_rpc_error() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::OkFailure);
    let (_, responses) = run_bridge(
        &input(&[request(
            json!(1),
            "tools/call",
            json!({ "name": "scene.inspect", "arguments": {} }),
        )]),
        &catalog,
        &mut executor,
    );
    let result = &responses[0]["result"];
    assert_eq!(result["isError"], true);
    assert_eq!(result["content"][0]["text"], "boom failure");
    assert!(
        responses[0].get("error").is_none(),
        "execution failure is not a protocol error"
    );
}

#[test]
fn tools_call_executor_err_maps_to_is_error_result() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::ErrTransport);
    let (_, responses) = run_bridge(
        &input(&[request(
            json!(1),
            "tools/call",
            json!({ "name": "scene.inspect", "arguments": {} }),
        )]),
        &catalog,
        &mut executor,
    );
    let result = &responses[0]["result"];
    assert_eq!(result["isError"], true);
    let text = result["content"][0]["text"].as_str().expect("text content");
    assert!(
        text.contains("transport boom"),
        "error detail reaches the model: {text}"
    );
    assert!(responses[0].get("error").is_none());
}

#[test]
fn tools_call_wrong_call_id_maps_to_is_error_result() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::WrongCallId);
    let (_, responses) = run_bridge(
        &input(&[request(
            json!(1),
            "tools/call",
            json!({ "name": "scene.inspect", "arguments": {} }),
        )]),
        &catalog,
        &mut executor,
    );
    let result = &responses[0]["result"];
    assert_eq!(
        result["isError"], true,
        "contract violation must not fake success"
    );
    let text = result["content"][0]["text"].as_str().expect("text content");
    assert!(text.contains("mismatched call_id"), "{text}");
}

#[test]
fn unknown_tool_is_protocol_error_32602_and_executor_not_called() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[request(
            json!(3),
            "tools/call",
            json!({ "name": "nope.nope", "arguments": {} }),
        )]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses[0]["id"], json!(3));
    assert_eq!(responses[0]["error"]["code"], -32602);
    assert_eq!(responses[0]["error"]["message"], "Unknown tool: nope.nope");
    assert!(responses[0].get("result").is_none());
    assert_eq!(
        executor.calls.len(),
        0,
        "unknown tools never reach the executor"
    );
}

#[test]
fn tools_call_invalid_params_are_32602() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[
            // Missing name.
            request(json!(1), "tools/call", json!({ "arguments": {} })),
            // Non-object arguments (fails the CallToolRequest schema).
            request(
                json!(2),
                "tools/call",
                json!({ "name": "scene.inspect", "arguments": [1, 2] }),
            ),
            // Oversize arguments (catalog CallLimits default applies).
            request(
                json!(3),
                "tools/call",
                json!({ "name": "project.search", "arguments": { "query": "x".repeat(70_000) } }),
            ),
        ]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses.len(), 3);
    for (index, response) in responses.iter().enumerate() {
        assert_eq!(
            response["error"]["code"],
            -32602,
            "case {} must be -32602",
            index + 1
        );
    }
    assert_eq!(
        executor.calls.len(),
        0,
        "invalid calls never reach the executor"
    );
}

#[test]
fn unknown_method_is_32601() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[request(json!(9), "resources/list", json!({}))]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses[0]["error"]["code"], -32601);
    assert_eq!(
        responses[0]["error"]["message"],
        "Method not found: resources/list"
    );
    assert_eq!(responses[0]["id"], json!(9));
}

#[test]
fn malformed_json_line_is_parse_error_and_loop_continues() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let text = format!(
        "this is not json\n{}\n",
        request(json!(5), "ping", json!({}))
    );
    let (count, responses) = run_bridge(&text, &catalog, &mut executor);
    assert_eq!(
        count, 2,
        "parse error line still answers, then ping answers"
    );
    assert_eq!(responses[0]["id"], Value::Null);
    assert_eq!(responses[0]["error"]["code"], -32700);
    assert_eq!(
        responses[1]["id"],
        json!(5),
        "next request still answered after a bad line"
    );
    assert_eq!(responses[1]["result"], json!({}));
}

#[test]
fn notifications_receive_no_response_and_never_execute() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let text = input(&[
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "method": "notifications/cancelled", "params": { "requestId": 1 } }),
        // A tools/call WITHOUT an id is a notification: no reply,
        // and it must not execute either.
        json!({ "jsonrpc": "2.0", "method": "tools/call", "params": { "name": "scene.inspect", "arguments": {} } }),
        json!({ "jsonrpc": "2.0", "method": "notifications/unknown_thing" }),
    ]);
    let (count, responses) = run_bridge(&text, &catalog, &mut executor);
    assert_eq!(count, 0);
    assert_eq!(
        responses.len(),
        0,
        "notifications produce zero output lines"
    );
    assert_eq!(executor.calls.len(), 0);
}

#[test]
fn ping_returns_empty_result() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[json!({ "jsonrpc": "2.0", "id": "123", "method": "ping" })]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses[0]["id"], "123");
    assert_eq!(responses[0]["result"], json!({}));
}

#[test]
fn invalid_message_shapes_are_32600_and_empty_lines_skipped() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    // Top-level array (batch-shaped line) and a request object
    // without a method, separated by a blank line that must be
    // skipped silently.
    let text = format!(
        "[1, 2]\n\n{}\n",
        json!({ "jsonrpc": "2.0", "id": 4, "params": {} })
    );
    let (count, responses) = run_bridge(&text, &catalog, &mut executor);
    assert_eq!(count, 2, "blank line writes nothing");
    assert_eq!(responses[0]["id"], Value::Null);
    assert_eq!(responses[0]["error"]["code"], -32600);
    assert_eq!(responses[1]["id"], json!(4));
    assert_eq!(responses[1]["error"]["code"], -32600);
}

#[test]
fn eof_ends_the_loop_cleanly_with_exact_response_count() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let text = input(&[
        request(json!(1), "initialize", initialize_params("2025-11-25")),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        request(json!(2), "tools/list", json!({})),
        request(json!(3), "ping", json!({})),
    ]);
    let (count, responses) = run_bridge(&text, &catalog, &mut executor);
    // 4 input lines, 1 notification → exactly 3 responses, and
    // run_bridge returning at all (EOF, no trailing newline games)
    // is the clean-exit assertion.
    assert_eq!(count, 3);
    assert_eq!(responses.len(), 3);
}

/// Path to the example binary: `CARGO_BIN_EXE_mcp_bridge` when
/// Cargo provides it (probed 2026-12-12: this toolchain does NOT
/// set it for examples, only for `[[bin]]` targets), else derived
/// from this test binary's path by walking ancestors up to the
/// profile directory (`target/debug`), under which Cargo places
/// examples in `target/debug/examples/mcp_bridge`.
fn example_binary() -> PathBuf {
    if let Ok(path) = std::env::var("CARGO_BIN_EXE_mcp_bridge") {
        return PathBuf::from(path);
    }
    let exe = std::env::current_exe().expect("test binary path");
    let profile_dir = exe
        .ancestors()
        .find(|ancestor| ancestor.file_name().is_some_and(|name| name == "debug"))
        .expect("test binary lives under a debug profile dir");
    profile_dir.join("examples").join("mcp_bridge")
}

/// Unique scratch directory for the subprocess smoke test.
fn scratch_root() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock is after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "dabi-mcp-bridge-test-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(root.join("sub")).expect("create scratch root");
    fs::write(
        root.join("alpha.txt"),
        "hello world\nthe needle is here\nbye\n",
    )
    .expect("write alpha.txt");
    fs::write(root.join("sub").join("beta.txt"), "nothing\nNEEDLE upper\n")
        .expect("write beta.txt");
    root
}

/// Subprocess smoke test of the `mcp_bridge` example binary: real
/// stdio handshake + list, a REAL `project.search` hit over a
/// scratch tree, and an honest `isError` refusal for a
/// mutation-tier tool (nothing executed). No network, no GUI —
/// piped stdio only, stdin closed to end the loop.
#[test]
fn subprocess_smoke_example_binary_search_is_real_and_mutations_refused() {
    let root = scratch_root();
    let binary = example_binary();
    assert!(
        binary.is_file(),
        "example binary must be built at {} (CARGO_BIN_EXE_mcp_bridge unset and fallback missing)",
        binary.display()
    );
    let mut child = Command::new(&binary)
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mcp_bridge example");
    let text = input(&[
        request(json!(1), "initialize", initialize_params("2025-11-25")),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        request(json!(2), "tools/list", json!({})),
        request(
            json!(3),
            "tools/call",
            json!({ "name": "project.search", "arguments": { "query": "needle" } }),
        ),
        request(
            json!(4),
            "tools/call",
            json!({ "name": "transaction.apply", "arguments": { "plan_id": "p1", "base_revision": 0 } }),
        ),
    ]);
    {
        let mut stdin = child.stdin.take().expect("child stdin");
        stdin.write_all(text.as_bytes()).expect("write requests");
        // Dropping stdin here is the MCP stdio shutdown signal.
    }
    let output = child.wait_with_output().expect("wait for mcp_bridge");
    let _ = fs::remove_dir_all(&root);
    assert!(
        output.status.success(),
        "binary must exit 0 on EOF: {:?}",
        output.status
    );
    let stdout = String::from_utf8(output.stdout).expect("stdout is UTF-8 protocol lines");
    let responses: Vec<Value> = stdout
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("each stdout line is one JSON-RPC message"))
        .collect();
    assert_eq!(
        responses.len(),
        4,
        "notification gets no response: {stdout}"
    );
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "dabi");
    let tools = responses[1]["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(
        tools.len(),
        21,
        "example advertises the full default catalog"
    );
    // Real search: exact case-sensitive substring, one hit, path
    // relative to the search root, 1-based line.
    let search = &responses[2]["result"];
    assert_eq!(search["isError"], false);
    assert_eq!(
        search["structuredContent"],
        json!({ "matches": [{ "path": "alpha.txt", "line": 2, "snippet": "the needle is here" }] }),
        "project.search really scanned the scratch tree"
    );
    // Mutation-tier tool: honest refusal, no fake success.
    let refused = &responses[3]["result"];
    assert_eq!(refused["isError"], true);
    let text = refused["content"][0]["text"]
        .as_str()
        .expect("text content");
    assert!(text.contains("not available"), "{text}");
    assert!(text.contains("no execution performed"), "{text}");
}
