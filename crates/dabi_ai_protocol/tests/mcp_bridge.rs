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
//!
//! The additive prompts/resources tests below pin facts fetched
//! 2026-12-13: `prompts/list`/`prompts/get` shapes, `user`/
//! `assistant`-only prompt-message roles, and invalid-prompt-name
//! `-32602` from …/2025-11-25/server/prompts; `resources/list`/
//! `resources/read` shapes and resource-not-found `-32002` (with
//! `error.data:{uri}`) from …/2025-11-25/server/resources.

use std::fs;
use std::io::{Cursor, Write as _};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use dabi_ai_protocol::mcp::run_mcp_bridge_full;
use dabi_ai_protocol::{
    LATEST_PROTOCOL_VERSION, ProtocolError, SkillManifest, SkillRegistry, ToolCall, ToolCatalog,
    ToolExecutor, ToolResult, ToolSpec, default_catalog, run_mcp_bridge,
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

/// Like [`run_bridge`], but through the additive
/// [`run_mcp_bridge_full`] entry point with an optional skills
/// registry.
fn run_bridge_full(
    text: &str,
    catalog: &ToolCatalog,
    executor: &mut RecordingExecutor,
    skills: Option<&SkillRegistry>,
) -> (usize, Vec<Value>) {
    let mut output: Vec<u8> = Vec::new();
    let count = run_mcp_bridge_full(
        Cursor::new(text.as_bytes()),
        &mut output,
        catalog,
        executor,
        skills,
    )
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

/// Exact system-prompt text of the `alpha-skill` test skill.
const ALPHA_PROMPT: &str = "Alpha instructions: use project.search.";

fn skill_manifest(name: &str, description: &str, prompt: &str, tools: &[&str]) -> SkillManifest {
    SkillManifest {
        name: name.to_owned(),
        description: description.to_owned(),
        system_prompt: prompt.to_owned(),
        tools: tools.iter().map(|tool| (*tool).to_owned()).collect(),
        version: "1".to_owned(),
    }
}

/// Two-skill registry registered in reverse alphabetical order
/// (`zeta-skill` before `alpha-skill`), so sorted-output
/// assertions prove ordering rather than registration order.
fn demo_skills(catalog: &ToolCatalog) -> SkillRegistry {
    let mut registry = SkillRegistry::new();
    registry
        .register(
            skill_manifest(
                "zeta-skill",
                "Zeta description.",
                "Zeta prompt text.",
                &["scene.inspect"],
            ),
            catalog,
        )
        .expect("zeta-skill registers against the default catalog");
    registry
        .register(
            skill_manifest(
                "alpha-skill",
                "Alpha description.",
                ALPHA_PROMPT,
                &["project.search"],
            ),
            catalog,
        )
        .expect("alpha-skill registers against the default catalog");
    registry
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

#[test]
fn legacy_bridge_advertises_no_prompts_or_resources_and_answers_32601() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge(
        &input(&[
            request(json!(1), "initialize", initialize_params("2025-11-25")),
            request(json!(2), "prompts/list", json!({})),
            request(json!(3), "prompts/get", json!({ "name": "alpha-skill" })),
            request(json!(4), "resources/list", json!({})),
            request(
                json!(5),
                "resources/read",
                json!({ "uri": "dabi://catalog" }),
            ),
        ]),
        &catalog,
        &mut executor,
    );
    assert_eq!(responses.len(), 5);
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {} }),
        "legacy initialize advertises tools only: no prompts, no resources"
    );
    for (index, method) in [
        "prompts/list",
        "prompts/get",
        "resources/list",
        "resources/read",
    ]
    .into_iter()
    .enumerate()
    {
        let response = &responses[index + 1];
        assert_eq!(response["id"], json!(index + 2));
        assert_eq!(response["error"]["code"], -32601, "{method} must be -32601");
        assert_eq!(
            response["error"]["message"],
            format!("Method not found: {method}")
        );
        assert!(response.get("result").is_none(), "{method} has no result");
    }
}

#[test]
fn full_bridge_without_skills_advertises_resources_but_not_prompts() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[
            request(json!(1), "initialize", initialize_params("2025-11-25")),
            request(json!(2), "prompts/list", json!({})),
            request(json!(3), "resources/list", json!({})),
        ]),
        &catalog,
        &mut executor,
        None,
    );
    assert_eq!(responses.len(), 3);
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {}, "resources": {} }),
        "full variant without skills: resources declared, prompts absent"
    );
    assert_eq!(responses[1]["error"]["code"], -32601);
    assert_eq!(
        responses[1]["error"]["message"], "Method not found: prompts/list",
        "prompts stay unserved (and undeclared) without a registry"
    );
    let resources = responses[2]["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(resources.len(), 1, "the catalog resource needs no skills");
}

#[test]
fn full_bridge_with_empty_registry_lists_no_prompts_but_advertises_capability() {
    let catalog = default_catalog();
    let registry = SkillRegistry::new();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[
            request(json!(1), "initialize", initialize_params("2025-11-25")),
            request(json!(2), "prompts/list", json!({})),
        ]),
        &catalog,
        &mut executor,
        Some(&registry),
    );
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {}, "prompts": {}, "resources": {} }),
        "supplying even an empty registry declares the prompts capability"
    );
    assert_eq!(responses[1]["result"], json!({ "prompts": [] }));
}

#[test]
fn prompts_list_with_skills_is_sorted_with_exact_shapes() {
    let catalog = default_catalog();
    let registry = demo_skills(&catalog);
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[
            request(json!(1), "initialize", initialize_params("2025-11-25")),
            request(json!(2), "prompts/list", json!({})),
        ]),
        &catalog,
        &mut executor,
        Some(&registry),
    );
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {}, "prompts": {}, "resources": {} })
    );
    assert_eq!(
        responses[1]["result"]["prompts"],
        json!([
            {
                "name": "alpha-skill",
                "title": "alpha-skill",
                "description": "Alpha description.",
                "arguments": [],
            },
            {
                "name": "zeta-skill",
                "title": "zeta-skill",
                "description": "Zeta description.",
                "arguments": [],
            },
        ]),
        "sorted by name (registration was reversed), title mirrors name, \
         v1 manifests declare no arguments"
    );
}

#[test]
fn prompts_get_returns_system_prompt_verbatim_as_user_message() {
    let catalog = default_catalog();
    let registry = demo_skills(&catalog);
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[
            request(
                json!(1),
                "prompts/get",
                json!({ "name": "alpha-skill", "arguments": {} }),
            ),
            request(json!(2), "prompts/get", json!({ "name": "zeta-skill" })),
        ]),
        &catalog,
        &mut executor,
        Some(&registry),
    );
    // MCP prompt messages have no system role (roles are user/
    // assistant only), so the skill system_prompt arrives verbatim
    // as a user message — pinned here so the mapping is explicit.
    assert_eq!(
        responses[0]["result"],
        json!({
            "description": "Alpha description.",
            "messages": [{
                "role": "user",
                "content": { "type": "text", "text": ALPHA_PROMPT },
            }],
        })
    );
    assert_eq!(
        responses[1]["result"]["messages"][0]["content"]["text"],
        "Zeta prompt text."
    );
    assert_eq!(responses[1]["result"]["messages"][0]["role"], "user");
}

#[test]
fn prompts_get_unknown_missing_and_malformed_params_are_32602() {
    let catalog = default_catalog();
    let registry = demo_skills(&catalog);
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[
            request(json!(1), "prompts/get", json!({ "name": "nope" })),
            request(json!(2), "prompts/get", json!({})),
            request(
                json!(3),
                "prompts/get",
                json!({ "name": "alpha-skill", "arguments": [1, 2] }),
            ),
            request(json!(4), "prompts/list", json!([1, 2])),
        ]),
        &catalog,
        &mut executor,
        Some(&registry),
    );
    assert_eq!(responses.len(), 4);
    for (index, response) in responses.iter().enumerate() {
        assert_eq!(
            response["error"]["code"],
            -32602,
            "case {} must be -32602",
            index + 1
        );
        assert!(response.get("result").is_none());
    }
    assert_eq!(responses[0]["error"]["message"], "Unknown prompt: nope");
}

#[test]
fn resources_list_is_the_single_catalog_entry() {
    let catalog = default_catalog();
    let registry = demo_skills(&catalog);
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[request(json!(1), "resources/list", json!({}))]),
        &catalog,
        &mut executor,
        Some(&registry),
    );
    assert_eq!(
        responses[0]["result"],
        json!({
            "resources": [{
                "uri": "dabi://catalog",
                "name": "Tool catalog",
                "description": "Dabi tool catalog: name, description, and \
                                input/output schemas for every registered tool.",
                "mimeType": "application/json",
            }],
        })
    );
}

#[test]
fn resources_read_catalog_json_contains_every_tool() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[request(
            json!(7),
            "resources/read",
            json!({ "uri": "dabi://catalog" }),
        )]),
        &catalog,
        &mut executor,
        None,
    );
    let contents = responses[0]["result"]["contents"]
        .as_array()
        .expect("contents array");
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["uri"], "dabi://catalog");
    assert_eq!(contents[0]["mimeType"], "application/json");
    let text = contents[0]["text"].as_str().expect("text content");
    let parsed: Value = serde_json::from_str(text).expect("catalog text parses as JSON");
    let tools = parsed["tools"]
        .as_array()
        .expect("tools array in catalog text");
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
        "catalog resource text carries the same per-tool objects as tools/list"
    );
    let names: Vec<&str> = tools
        .iter()
        .map(|tool| tool["name"].as_str().expect("tool name"))
        .collect();
    for spec in catalog.list() {
        assert!(
            names.contains(&spec.name.as_str()),
            "catalog resource must contain {}",
            spec.name
        );
    }
}

#[test]
fn resources_read_unknown_uri_is_32002_and_missing_uri_is_32602() {
    let catalog = default_catalog();
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_full(
        &input(&[
            request(json!(1), "resources/read", json!({ "uri": "dabi://nope" })),
            request(json!(2), "resources/read", json!({})),
            request(json!(3), "resources/read", json!({ "uri": 42 })),
        ]),
        &catalog,
        &mut executor,
        None,
    );
    assert_eq!(responses.len(), 3);
    // -32002 (not -32602) is the resources spec's not-found code,
    // and its example carries error.data {uri}.
    assert_eq!(responses[0]["error"]["code"], -32002);
    assert_eq!(
        responses[0]["error"]["data"],
        json!({ "uri": "dabi://nope" })
    );
    assert_eq!(responses[1]["error"]["code"], -32602);
    assert_eq!(responses[2]["error"]["code"], -32602);
    for response in &responses {
        assert!(response.get("result").is_none());
    }
}

#[test]
fn tools_list_is_unchanged_when_skills_are_present() {
    let catalog = default_catalog();
    let registry = demo_skills(&catalog);
    let mut full_executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, full) = run_bridge_full(
        &input(&[request(json!(1), "tools/list", json!({}))]),
        &catalog,
        &mut full_executor,
        Some(&registry),
    );
    let mut legacy_executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, legacy) = run_bridge(
        &input(&[request(json!(1), "tools/list", json!({}))]),
        &catalog,
        &mut legacy_executor,
    );
    assert_eq!(
        full[0]["result"], legacy[0]["result"],
        "skills presence must not alter tools/list in any field"
    );
    let tools = full[0]["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 21);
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

/// Subprocess smoke test of the example binary's full variant:
/// it advertises prompts+resources, serves its one real
/// `dabi-search` prompt (system-prompt text verbatim as a user
/// message), and serves the `dabi://catalog` resource containing
/// all 21 tools. Reuses the scratch-root/example-binary harness
/// of the tools smoke test above; piped stdio only.
#[test]
fn subprocess_smoke_example_binary_prompts_and_catalog_resource() {
    let root = scratch_root();
    let binary = example_binary();
    assert!(
        binary.is_file(),
        "example binary must be built at {}",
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
        request(json!(2), "prompts/list", json!({})),
        request(json!(3), "prompts/get", json!({ "name": "dabi-search" })),
        request(json!(4), "resources/list", json!({})),
        request(
            json!(5),
            "resources/read",
            json!({ "uri": "dabi://catalog" }),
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
        5,
        "notification gets no response: {stdout}"
    );
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {}, "prompts": {}, "resources": {} }),
        "example advertises tools + prompts + resources"
    );
    let prompts = responses[1]["result"]["prompts"]
        .as_array()
        .expect("prompts array");
    assert_eq!(prompts.len(), 1);
    assert_eq!(prompts[0]["name"], "dabi-search");
    assert_eq!(prompts[0]["title"], "dabi-search");
    assert_eq!(prompts[0]["arguments"], json!([]));
    let message = &responses[2]["result"]["messages"][0];
    assert_eq!(message["role"], "user");
    let prompt_text = message["content"]["text"].as_str().expect("prompt text");
    assert!(
        prompt_text.contains("project.search"),
        "demo prompt instructs via the real tool: {prompt_text}"
    );
    let resources = responses[3]["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0]["uri"], "dabi://catalog");
    let catalog_text = responses[4]["result"]["contents"][0]["text"]
        .as_str()
        .expect("catalog text");
    let catalog_json: Value =
        serde_json::from_str(catalog_text).expect("catalog resource text parses as JSON");
    let tools = catalog_json["tools"]
        .as_array()
        .expect("catalog tools array");
    assert_eq!(
        tools.len(),
        21,
        "example catalog resource lists the full catalog"
    );
}

// ---------------------------------------------------------------------
// Additive file-resources tests (`run_mcp_bridge_cfg` with a files
// root; spec facts re-verified 2026-12-13 from
// https://modelcontextprotocol.io/specification/2025-11-25/server/resources).
// Everything above this line is the pre-existing suite, untouched.
// ---------------------------------------------------------------------

/// Exact content of the fixture `main.dabiscene`.
const FIXTURE_SCENE: &str = "{\"scene\": 1, \"name\": \"fixture\"}\n";
/// Exact content of the fixture `game.dabiproject`.
const FIXTURE_PROJECT: &str = "{\"project\": \"fixture\"}\n";
/// Exact content of the fixture `notes.md`.
const FIXTURE_MD: &str = "# Fixture notes\n";
/// Exact content of the fixture `data.json`.
const FIXTURE_JSON: &str = "{\"fixture\": true}\n";
/// Exact content of the fixture `sub/inner.md`.
const FIXTURE_INNER: &str = "inner\n";
/// Exact content of the fixture `file with spaces.md`.
const FIXTURE_SPACES: &str = "spaces file\n";

/// Unique empty scratch directory for file-resource tests.
fn empty_files_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock is after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "dabi-mcp-files-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("create files fixture root");
    root
}

/// Fixture tree: six listable files, plus a `target/` file, a
/// `.git/` file, and an unsupported-extension file that must
/// never be listed.
fn files_fixture_root() -> PathBuf {
    let root = empty_files_root("fixture");
    fs::write(root.join("main.dabiscene"), FIXTURE_SCENE).expect("write dabiscene");
    fs::write(root.join("game.dabiproject"), FIXTURE_PROJECT).expect("write dabiproject");
    fs::write(root.join("notes.md"), FIXTURE_MD).expect("write notes.md");
    fs::write(root.join("data.json"), FIXTURE_JSON).expect("write data.json");
    fs::write(root.join("file with spaces.md"), FIXTURE_SPACES).expect("write spaces file");
    fs::create_dir_all(root.join("sub")).expect("create sub dir");
    fs::write(root.join("sub").join("inner.md"), FIXTURE_INNER).expect("write inner.md");
    fs::create_dir_all(root.join("target")).expect("create target dir");
    fs::write(root.join("target").join("skip.md"), "skip target\n").expect("write target file");
    fs::create_dir_all(root.join(".git")).expect("create .git dir");
    fs::write(root.join(".git").join("skip.md"), "skip git\n").expect("write .git file");
    fs::write(root.join("image.png"), "not really a png").expect("write png-named file");
    root
}

/// `file://` + canonical path of `root`, the prefix every
/// fixture uri starts with (no percent-encoding needed for it).
fn root_uri_prefix(root: &PathBuf) -> String {
    let canonical = fs::canonicalize(root).expect("fixture root canonicalizes");
    format!("file://{}", canonical.display())
}

/// Build the config entry point's configuration (fully
/// qualified so this additive section needs no new top-level
/// imports).
fn bridge_cfg<'a>(
    catalog: &'a ToolCatalog,
    skills: Option<&'a SkillRegistry>,
    files_root: Option<PathBuf>,
) -> dabi_ai_protocol::mcp::McpBridgeConfig<'a> {
    dabi_ai_protocol::mcp::McpBridgeConfig {
        catalog,
        skills,
        files_root,
    }
}

/// Run the bridge through [`dabi_ai_protocol::mcp::run_mcp_bridge_cfg`].
fn run_bridge_cfg(
    text: &str,
    config: &dabi_ai_protocol::mcp::McpBridgeConfig<'_>,
    executor: &mut RecordingExecutor,
) -> (usize, Vec<Value>) {
    let mut output: Vec<u8> = Vec::new();
    let count = dabi_ai_protocol::mcp::run_mcp_bridge_cfg(
        Cursor::new(text.as_bytes()),
        &mut output,
        config,
        executor,
    )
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

#[test]
fn cfg_without_files_root_keeps_catalog_only_resources() {
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, None);
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let file_uri = "file:///somewhere/main.dabiscene";
    let (_, responses) = run_bridge_cfg(
        &input(&[
            request(json!(1), "initialize", initialize_params("2025-11-25")),
            request(json!(2), "resources/list", json!({})),
            request(
                json!(3),
                "resources/read",
                json!({ "uri": "dabi://catalog" }),
            ),
            request(json!(4), "resources/read", json!({ "uri": file_uri })),
        ]),
        &config,
        &mut executor,
    );
    assert_eq!(responses.len(), 4);
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {}, "resources": {} }),
        "config entry point without skills/files matches the full variant"
    );
    // Byte-identical catalog-only list, as pinned pre-existing.
    assert_eq!(
        responses[1]["result"],
        json!({
            "resources": [{
                "uri": "dabi://catalog",
                "name": "Tool catalog",
                "description": "Dabi tool catalog: name, description, and \
                                input/output schemas for every registered tool.",
                "mimeType": "application/json",
            }],
        })
    );
    let catalog_text = responses[2]["result"]["contents"][0]["text"]
        .as_str()
        .expect("catalog text");
    let parsed: Value = serde_json::from_str(catalog_text).expect("catalog text parses");
    assert_eq!(parsed["tools"].as_array().expect("tools array").len(), 21);
    // With no file root, even a well-formed file uri is unknown.
    assert_eq!(responses[3]["error"]["code"], -32002);
    assert_eq!(responses[3]["error"]["data"], json!({ "uri": file_uri }));
    assert!(responses[3].get("result").is_none());
}

#[test]
fn file_resources_list_enumerates_fixture_sorted_excluding_skipped() {
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_cfg(
        &input(&[request(json!(1), "resources/list", json!({}))]),
        &config,
        &mut executor,
    );
    let _ = fs::remove_dir_all(&root);
    let resources = responses[0]["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(
        resources.len(),
        7,
        "catalog + six listable fixture files: {resources:?}"
    );
    let uris: Vec<String> = resources
        .iter()
        .map(|resource| resource["uri"].as_str().expect("resource uri").to_owned())
        .collect();
    let mut sorted = uris.clone();
    sorted.sort();
    assert_eq!(uris, sorted, "resources/list is sorted by uri");
    assert_eq!(uris[0], "dabi://catalog");
    for uri in &uris {
        assert!(!uri.contains("/target/"), "target/ excluded: {uri}");
        assert!(!uri.contains("/.git/"), ".git/ excluded: {uri}");
        assert!(
            !std::path::Path::new(uri)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
            "unsupported extension excluded: {uri}"
        );
    }
    let expected_files = [
        format!("{prefix}/main.dabiscene"),
        format!("{prefix}/game.dabiproject"),
        format!("{prefix}/notes.md"),
        format!("{prefix}/data.json"),
        format!("{prefix}/sub/inner.md"),
        // Space percent-encoded as %20 in the uri.
        format!("{prefix}/file%20with%20spaces.md"),
    ];
    for expected in &expected_files {
        assert!(uris.contains(expected), "missing {expected} in {uris:?}");
    }
    let scene = resources
        .iter()
        .find(|resource| resource["name"] == "main.dabiscene")
        .expect("scene entry");
    assert_eq!(scene["mimeType"], "application/json");
    assert_eq!(scene["size"], json!(FIXTURE_SCENE.len()));
    let notes = resources
        .iter()
        .find(|resource| resource["name"] == "notes.md")
        .expect("notes entry");
    assert_eq!(notes["mimeType"], "text/markdown");
    let spaces = resources
        .iter()
        .find(|resource| resource["name"] == "file with spaces.md")
        .expect("spaces entry keeps the literal file name");
    assert_eq!(spaces["mimeType"], "text/markdown");
}

#[test]
fn file_resources_read_text_files_and_catalog_alongside_files() {
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let scene_uri = format!("{prefix}/main.dabiscene");
    let md_uri = format!("{prefix}/notes.md");
    let spaces_uri = format!("{prefix}/file%20with%20spaces.md");
    let (_, responses) = run_bridge_cfg(
        &input(&[
            request(json!(1), "resources/read", json!({ "uri": scene_uri })),
            request(json!(2), "resources/read", json!({ "uri": md_uri })),
            request(json!(3), "resources/read", json!({ "uri": spaces_uri })),
            request(
                json!(4),
                "resources/read",
                json!({ "uri": "dabi://catalog" }),
            ),
        ]),
        &config,
        &mut executor,
    );
    let _ = fs::remove_dir_all(&root);
    assert_eq!(responses.len(), 4);
    let scene = &responses[0]["result"]["contents"][0];
    assert_eq!(scene["uri"], scene_uri.as_str());
    assert_eq!(scene["mimeType"], "application/json");
    assert_eq!(scene["text"], FIXTURE_SCENE, "exact file text, verbatim");
    assert!(scene.get("blob").is_none());
    let md = &responses[1]["result"]["contents"][0];
    assert_eq!(md["uri"], md_uri.as_str());
    assert_eq!(md["mimeType"], "text/markdown");
    assert_eq!(md["text"], FIXTURE_MD);
    let spaces = &responses[2]["result"]["contents"][0];
    assert_eq!(
        spaces["uri"],
        format!("{prefix}/file%20with%20spaces.md").as_str(),
        "percent-encoded uri echoes and resolves"
    );
    assert_eq!(spaces["text"], FIXTURE_SPACES);
    // The catalog resource still works alongside files.
    let catalog_entry = &responses[3]["result"]["contents"][0];
    assert_eq!(catalog_entry["uri"], "dabi://catalog");
    assert_eq!(catalog_entry["mimeType"], "application/json");
    let parsed: Value = serde_json::from_str(catalog_entry["text"].as_str().expect("catalog text"))
        .expect("catalog text parses");
    assert_eq!(parsed["tools"].as_array().expect("tools array").len(), 21);
}

#[test]
fn file_resources_read_traversal_missing_and_directory_are_32002() {
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let uris: Vec<String> = vec![
        // Absolute path outside the root.
        "file:///etc/passwd".to_owned(),
        // Literal parent traversal out of the root.
        format!("{prefix}/../outside.md"),
        // Percent-encoded parent traversal (%2e%2e%2f == ../).
        format!("{prefix}/%2e%2e%2foutside.md"),
        format!("{prefix}/%2e%2e/%2e%2e/etc/passwd"),
        // Missing file inside the root.
        format!("{prefix}/nope.md"),
        // A directory inside the root.
        format!("{prefix}/sub"),
        // Invalid percent escape.
        format!("{prefix}/%zz.md"),
        // Unknown custom uri and non-file scheme.
        "dabi://nope".to_owned(),
        "https://example.com/notes.md".to_owned(),
    ];
    let requests: Vec<Value> = uris
        .iter()
        .enumerate()
        .map(|(index, uri)| request(json!(index + 1), "resources/read", json!({ "uri": uri })))
        .collect();
    let (_, responses) = run_bridge_cfg(&input(&requests), &config, &mut executor);
    let _ = fs::remove_dir_all(&root);
    assert_eq!(responses.len(), uris.len());
    for (response, uri) in responses.iter().zip(&uris) {
        assert_eq!(
            response["error"]["code"], -32002,
            "{uri} must be indistinguishable resource-not-found"
        );
        assert_eq!(response["error"]["data"], json!({ "uri": uri }));
        assert!(response.get("result").is_none(), "{uri} has no result");
    }
}

#[cfg(unix)]
#[test]
fn file_resources_read_symlink_escape_is_32002_and_not_listed() {
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    let outside_root = empty_files_root("outside");
    let outside_file = outside_root.join("secret.md");
    fs::write(&outside_file, "SECRET OUTSIDE\n").expect("write outside file");
    let link = root.join("leak.md");
    if let Err(error) = std::os::unix::fs::symlink(&outside_file, &link) {
        // Honest skip: symlink creation unavailable in this
        // environment; nothing claimed about escape handling.
        eprintln!("symlink unavailable, skipping escape check: {error}");
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside_root);
        return;
    }
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let leak_uri = format!("{prefix}/leak.md");
    let (_, responses) = run_bridge_cfg(
        &input(&[
            request(json!(1), "resources/list", json!({})),
            request(json!(2), "resources/read", json!({ "uri": leak_uri })),
        ]),
        &config,
        &mut executor,
    );
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&outside_root);
    let resources = responses[0]["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert!(
        !resources.iter().any(|resource| resource["uri"]
            .as_str()
            .is_some_and(|uri| uri.contains("leak"))),
        "symlink is never enumerated: {resources:?}"
    );
    assert_eq!(responses[1]["error"]["code"], -32002);
    assert_eq!(
        responses[1]["error"]["data"],
        json!({ "uri": format!("{prefix}/leak.md") })
    );
    assert!(responses[1].get("result").is_none());
}

#[test]
fn file_resources_read_oversized_file_is_32603() {
    assert_eq!(
        dabi_ai_protocol::mcp::MAX_FILE_RESOURCE_BYTES,
        1_048_576,
        "documented 1 MiB cap"
    );
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    fs::write(root.join("big.md"), vec![b'a'; 1_048_577]).expect("write oversized file");
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let big_uri = format!("{prefix}/big.md");
    let (_, responses) = run_bridge_cfg(
        &input(&[request(
            json!(1),
            "resources/read",
            json!({ "uri": big_uri }),
        )]),
        &config,
        &mut executor,
    );
    let _ = fs::remove_dir_all(&root);
    assert_eq!(responses[0]["error"]["code"], -32603);
    let message = responses[0]["error"]["message"]
        .as_str()
        .expect("error message");
    assert!(message.contains("too large"), "{message}");
    assert!(responses[0].get("result").is_none());
}

#[test]
fn file_resources_read_invalid_utf8_txt_is_blob_base64() {
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    // Invalid UTF-8 (\xff\xfe) in a .txt file: text reading
    // must not lossy-decode; the blob is standard base64.
    // Expected value computed independently of the bridge
    // (python3 base64.b64encode of exactly these bytes).
    let mut bytes = vec![0xff, 0xfe, 0x00, 0x01];
    bytes.extend_from_slice(b"hello");
    fs::write(root.join("bin.txt"), &bytes).expect("write binary txt");
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let bin_uri = format!("{prefix}/bin.txt");
    let (_, responses) = run_bridge_cfg(
        &input(&[request(
            json!(1),
            "resources/read",
            json!({ "uri": bin_uri }),
        )]),
        &config,
        &mut executor,
    );
    let _ = fs::remove_dir_all(&root);
    let contents = &responses[0]["result"]["contents"][0];
    assert_eq!(contents["uri"], format!("{prefix}/bin.txt").as_str());
    assert_eq!(contents["mimeType"], "text/plain");
    assert_eq!(contents["blob"], "//4AAWhlbGxv");
    assert!(contents.get("text").is_none());
}

#[test]
fn file_resources_list_caps_at_documented_max_sorted() {
    assert_eq!(
        dabi_ai_protocol::mcp::MAX_FILE_RESOURCES,
        256,
        "documented list cap"
    );
    let root = empty_files_root("cap");
    for index in 0..260 {
        fs::write(root.join(format!("f{index:03}.md")), "x\n").expect("write cap fixture file");
    }
    let catalog = default_catalog();
    let config = bridge_cfg(&catalog, None, Some(root.clone()));
    let mut executor = RecordingExecutor::new(Mode::EchoOk);
    let (_, responses) = run_bridge_cfg(
        &input(&[request(json!(1), "resources/list", json!({}))]),
        &config,
        &mut executor,
    );
    let _ = fs::remove_dir_all(&root);
    let resources = responses[0]["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(
        resources.len(),
        257,
        "catalog + exactly the 256-entry file cap"
    );
    let uris: Vec<String> = resources
        .iter()
        .map(|resource| resource["uri"].as_str().expect("uri").to_owned())
        .collect();
    let mut sorted = uris.clone();
    sorted.sort();
    assert_eq!(uris, sorted, "capped list stays sorted by uri");
    assert_eq!(uris[0], "dabi://catalog");
    assert!(
        uris[1].ends_with("/f000.md"),
        "smallest uri kept first: {}",
        uris[1]
    );
    assert!(
        uris[256].ends_with("/f255.md"),
        "truncation after sorting keeps f000..=f255: {}",
        uris[256]
    );
}

/// Subprocess smoke test of the example binary's `--root`
/// flag: with `--root <dir>` (and no positional), it serves
/// the fixture files as resources over the same tree it
/// searches, while the catalog resource keeps working.
/// Piped stdio only, via the existing harness.
#[test]
fn subprocess_smoke_example_binary_root_flag_enables_file_resources() {
    let root = files_fixture_root();
    let prefix = root_uri_prefix(&root);
    let binary = example_binary();
    assert!(
        binary.is_file(),
        "example binary must be built at {}",
        binary.display()
    );
    let mut child = Command::new(&binary)
        .arg("--root")
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mcp_bridge example");
    let scene_uri = format!("{prefix}/main.dabiscene");
    let text = input(&[
        request(json!(1), "initialize", initialize_params("2025-11-25")),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        request(json!(2), "resources/list", json!({})),
        request(json!(3), "resources/read", json!({ "uri": scene_uri })),
        request(
            json!(4),
            "resources/read",
            json!({ "uri": "dabi://catalog" }),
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
    assert_eq!(
        responses[0]["result"]["capabilities"],
        json!({ "tools": {}, "prompts": {}, "resources": {} })
    );
    let resources = responses[1]["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(
        resources.len(),
        7,
        "--root lists catalog + six fixture files: {resources:?}"
    );
    for resource in resources {
        let uri = resource["uri"].as_str().expect("resource uri");
        assert!(!uri.contains("/target/"), "{uri}");
        assert!(!uri.contains("/.git/"), "{uri}");
        assert!(
            !std::path::Path::new(uri)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
            "{uri}"
        );
    }
    let scene = &responses[2]["result"]["contents"][0];
    assert_eq!(scene["mimeType"], "application/json");
    assert_eq!(scene["text"], FIXTURE_SCENE);
    let catalog_text = responses[3]["result"]["contents"][0]["text"]
        .as_str()
        .expect("catalog text");
    let catalog_json: Value =
        serde_json::from_str(catalog_text).expect("catalog resource text parses as JSON");
    assert_eq!(
        catalog_json["tools"].as_array().expect("tools array").len(),
        21
    );
}
