//! Minimal Model Context Protocol (MCP) stdio bridge over
//! [`ToolCatalog`] + [`ToolExecutor`] (spec §10.3/§3.3, coverage row
//! "MCP" — a transport adapter only: it executes nothing itself and
//! owns no approval policy).
//!
//! # Protocol facts (fetched this session, 2026-12-12)
//!
//! - Lifecycle / version negotiation:
//!   <https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle>
//!   (latest published revision `2025-11-25` at fetch time). The
//!   client sends `initialize` with `params.protocolVersion`,
//!   `params.capabilities`, and `params.clientInfo`; the server
//!   MUST reply with the client's version when it supports it,
//!   otherwise with another version it supports (its latest).
//!   After the response the client sends the
//!   `notifications/initialized` notification.
//! - Tools:
//!   <https://modelcontextprotocol.io/specification/2025-11-25/server/tools>
//!   (`tools/list` returns `tools[]` with `name`, `description`,
//!   `inputSchema`; `tools/call` takes `params.name` +
//!   optional `params.arguments` object and returns
//!   `content[{type:"text",text}]` plus optional `isError`.
//!   Unknown tools and malformed call requests are **protocol
//!   errors** (the spec's example is `-32602` "Unknown tool: …");
//!   tool *execution* failures are results with `isError: true`.)
//! - Ping:
//!   <https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/ping>
//!   (`ping` MUST be answered promptly with an empty result `{}`.)
//! - stdio transport:
//!   <https://modelcontextprotocol.io/specification/2025-11-25/basic/transports>
//!   (messages are newline-delimited, MUST NOT contain embedded
//!   newlines; `stdout` carries MCP messages only, while `stderr`
//!   MAY carry logging).
//! - JSON-RPC 2.0 error codes:
//!   <https://www.jsonrpc.org/specification> (`-32700` parse error,
//!   `-32600` invalid request, `-32601` method not found, `-32602`
//!   invalid params, `-32603` internal error; a notification MUST
//!   NOT be replied to, and an error detecting the `id` uses
//!   `id: null`).
//!
//! # What this bridge does (v1, honest scope)
//!
//! [`run_mcp_bridge`] reads newline-delimited JSON-RPC messages
//! until EOF and writes one compact JSON object per line per
//! response, flushing after every response. Supported methods:
//!
//! - `initialize` → `{protocolVersion, capabilities:{tools:{}},
//!   serverInfo:{name:"dabi", version}}` with negotiation as
//!   above ([`SUPPORTED_PROTOCOL_VERSIONS`]; anything else gets
//!   [`LATEST_PROTOCOL_VERSION`]). `tools:{}` deliberately omits
//!   `listChanged`: this bridge never emits list-changed
//!   notifications, so it must not claim it will.
//! - `ping` → `{}`.
//! - `tools/list` → every catalog tool, in catalog (sorted) order:
//!   `name`, `description`, `inputSchema`, and `outputSchema`
//!   copied verbatim from the [`ToolSpec`]. No pagination: an
//!   incoming `cursor` is ignored and the full list is returned
//!   with no `nextCursor`.
//! - `tools/call` → the supplied [`ToolExecutor`] runs the call
//!   (see "Executor contract"). Success is a result with one text
//!   content block holding the serialized tool output,
//!   `isError:false`, and — when the output is a JSON object, as
//!   every catalog output schema requires — the same object in
//!   `structuredContent`. Executor failure (`Ok` with
//!   `ok:false`, any `Err`, or a mismatched `call_id`) is a
//!   result with `isError:true`, never a JSON-RPC error.
//! - Any other notification (including
//!   `notifications/initialized` and unknown notifications) gets
//!   no response, per JSON-RPC. Client *responses* (objects with
//!   `result`/`error` but no `method`) are likewise ignored:
//!   this bridge never sends server-initiated requests.
//!
//! Error mapping, pinned by `tests/mcp_bridge.rs`: malformed JSON
//! line → `-32700` with `id:null` and the loop **continues**;
//! non-object message or missing/non-string `method` → `-32600`;
//! unknown method → `-32601`; unknown tool, missing/non-string
//! `tools/call` name, non-object `arguments`, oversize arguments,
//! and malformed `initialize`/`tools/list` params → `-32602`.
//! Empty lines are skipped. Batches (a top-level JSON array on a
//! line): stdio carries individual messages, so an array is one
//! invalid-request response (`-32600`, `id:null`), not a batch
//! dispatch.
//!
//! # Executor contract (the enforcement point)
//!
//! The bridge adapts each `tools/call` to a [`ToolCall`] with a
//! bridge-generated id (`mcp-call-<n>`, counting from 1), validates
//! it against the catalog ([`ToolCatalog::validate_call`]: known
//! tool, object arguments, size limit — property-level schema
//! validation stays the executor's job, as in the crate docs), and
//! calls [`ToolExecutor::execute`] with the cloned [`ToolSpec`].
//! The executor MUST return a [`ToolResult`] whose `call_id`
//! matches that generated id and whose `output` conforms to the
//! tool's `output_schema`.
//!
//! **Approvals are not applied here.** Unlike [`AiRunner`], which
//! stages and approves proposals under an [`ApprovalPolicy`], this
//! bridge calls the executor directly: the host-supplied executor
//! is the sole enforcement point and MUST itself refuse any tool
//! whose risk/permission it is not authorized to run (the MCP
//! spec's own security considerations put a human/confirmation
//! gate on sensitive tools). A bridge wired to a permissive
//! executor will happily execute mutation-tier tools — that is
//! the host's wiring decision, never a silent default: the
//! `examples/mcp_bridge.rs` binary refuses everything except one
//! read-only search.
//!
//! # Limits / non-goals (follow-ups, not silently faked)
//!
//! - No lifecycle gating: the loop is stateless and answers
//!   `tools/list`/`tools/call`/`ping` whether or not `initialize`
//!   happened first (the spec says initialization MUST be first;
//!   real clients do it, and gating is future work).
//! - No `resources/*`, `prompts/*`, `logging/*`, `completions/*`,
//!   sampling, tasks, or elicitation — those methods get `-32601`
//!   because the corresponding capabilities are not declared.
//! - stdio transport only; no Streamable HTTP transport.
//! - Input lines must be UTF-8: invalid UTF-8 surfaces as an
//!   [`std::io::Error`] from the read and ends the loop (malformed
//!   JSON *text* is the recoverable `-32700` path above).
//! - Synchronous and single-threaded: one message at a time, in
//!   order; a blocking executor blocks the loop.

use std::io::{self, BufRead, Write};

use serde_json::{Value, json};

use super::{CallLimits, ToolCall, ToolCatalog, ToolExecutor, ToolResult, ToolSpec};

/// Latest MCP protocol version this bridge speaks (fetched
/// 2026-12-12; see the module docs for the source URL).
pub const LATEST_PROTOCOL_VERSION: &str = "2025-11-25";

/// MCP protocol versions echoed back during negotiation when the
/// client requests one of them; any other requested version gets
/// [`LATEST_PROTOCOL_VERSION`] (the spec's negotiation rule).
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// JSON-RPC 2.0 parse error (invalid JSON text).
const CODE_PARSE_ERROR: i64 = -32700;
/// JSON-RPC 2.0 invalid request (not a valid request object).
const CODE_INVALID_REQUEST: i64 = -32600;
/// JSON-RPC 2.0 method not found.
const CODE_METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC 2.0 invalid params — also MCP's unknown-tool code.
const CODE_INVALID_PARAMS: i64 = -32602;

/// One JSON-RPC protocol error awaiting framing by the bridge.
struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(CODE_INVALID_PARAMS, message)
    }
}

/// Serve MCP messages read newline-by-newline from `input` until
/// EOF, writing one JSON-RPC response object per line to `output`
/// (flushed per response), executing `tools/call` through
/// `executor` against `catalog`. See the module docs for the
/// method/error contract and the executor's obligations.
///
/// Returns the number of responses written (notifications and
/// ignored client responses write none). IO failures — including
/// invalid UTF-8 on the input (lines are read as text) — are
/// returned as [`std::io::Error`]; malformed JSON lines do not fail
/// the loop (they become `-32700` responses).
pub fn run_mcp_bridge<R, W>(
    mut input: R,
    mut output: W,
    catalog: &ToolCatalog,
    executor: &mut dyn ToolExecutor,
) -> io::Result<usize>
where
    R: BufRead,
    W: Write,
{
    let mut bridge = McpBridge {
        catalog,
        executor,
        next_call: 1,
    };
    let mut responses: usize = 0;
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = bridge.handle_line(&line) {
            writeln!(output, "{response}")?;
            output.flush()?;
            responses += 1;
        }
    }
    Ok(responses)
}

/// Stateful (executor + synthetic call-id counter) bridge core.
struct McpBridge<'a> {
    catalog: &'a ToolCatalog,
    executor: &'a mut dyn ToolExecutor,
    next_call: u64,
}

impl McpBridge<'_> {
    /// Handle one input line: `Some(response)` to write, `None`
    /// for notifications and client responses.
    fn handle_line(&mut self, line: &str) -> Option<Value> {
        let value: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(_) => {
                return Some(error_response(
                    &Value::Null,
                    CODE_PARSE_ERROR,
                    "Parse error",
                ));
            }
        };
        let Some(request) = value.as_object() else {
            return Some(error_response(
                &Value::Null,
                CODE_INVALID_REQUEST,
                "Invalid Request",
            ));
        };
        // This bridge never sends server-initiated requests, so a
        // client *response* (result/error, no method) needs no reply.
        let Some(method) = request.get("method").and_then(Value::as_str) else {
            if request.contains_key("result") || request.contains_key("error") {
                return None;
            }
            let id = request.get("id").cloned().unwrap_or(Value::Null);
            return Some(error_response(&id, CODE_INVALID_REQUEST, "Invalid Request"));
        };
        // No `id` member ⇒ notification: NEVER reply (JSON-RPC),
        // whatever the method — including notifications/initialized.
        let id = request.get("id")?.clone();
        match self.dispatch(method, request.get("params")) {
            Ok(result) => Some(success_response(&id, &result)),
            Err(error) => Some(error_response(&id, error.code, &error.message)),
        }
    }

    /// Dispatch one request (a message carrying an `id`) by method.
    fn dispatch(&mut self, method: &str, params: Option<&Value>) -> Result<Value, RpcError> {
        match method {
            "initialize" => Self::initialize(params),
            "ping" => Ok(json!({})),
            "tools/list" => self.tools_list(params),
            "tools/call" => self.tools_call(params),
            other => Err(RpcError::new(
                CODE_METHOD_NOT_FOUND,
                format!("Method not found: {other}"),
            )),
        }
    }

    /// `initialize` handshake: negotiate the protocol version and
    /// advertise the tools capability plus server info.
    fn initialize(params: Option<&Value>) -> Result<Value, RpcError> {
        let requested = params
            .and_then(Value::as_object)
            .and_then(|object| object.get("protocolVersion"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                RpcError::invalid_params("initialize requires string params.protocolVersion")
            })?;
        let negotiated = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
            requested
        } else {
            LATEST_PROTOCOL_VERSION
        };
        Ok(json!({
            "protocolVersion": negotiated,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "dabi",
                "version": env!("CARGO_PKG_VERSION"),
            },
        }))
    }

    /// `tools/list`: the whole catalog, verbatim, no pagination.
    fn tools_list(&self, params: Option<&Value>) -> Result<Value, RpcError> {
        if let Some(params) = params
            && !params.is_object()
            && !params.is_null()
        {
            return Err(RpcError::invalid_params(
                "tools/list params must be an object when present",
            ));
        }
        let tools: Vec<Value> = self
            .catalog
            .list()
            .into_iter()
            .map(|spec: &ToolSpec| {
                json!({
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.input_schema,
                    "outputSchema": spec.output_schema,
                })
            })
            .collect();
        Ok(json!({ "tools": tools }))
    }

    /// `tools/call`: validate against the catalog, run the
    /// executor, and map the outcome to an MCP tool result
    /// (execution failures are `isError` results, not RPC errors).
    fn tools_call(&mut self, params: Option<&Value>) -> Result<Value, RpcError> {
        let params = params
            .and_then(Value::as_object)
            .ok_or_else(|| RpcError::invalid_params("tools/call requires params object"))?;
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| RpcError::invalid_params("tools/call requires string params.name"))?
            .to_owned();
        let arguments = match params.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(arguments) => arguments.clone(),
        };
        if !arguments.is_object() {
            return Err(RpcError::invalid_params(
                "tools/call params.arguments must be an object",
            ));
        }
        let Some(spec) = self.catalog.get(&name).cloned() else {
            return Err(RpcError::invalid_params(format!("Unknown tool: {name}")));
        };
        let call = ToolCall {
            id: format!("mcp-call-{}", self.next_call),
            tool: name,
            arguments,
        };
        self.next_call = self.next_call.saturating_add(1);
        self.catalog
            .validate_call(&call, &CallLimits::default())
            .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        match self.executor.execute(&call, &spec) {
            Ok(result) => Ok(tool_result(&call, result)),
            Err(error) => Ok(tool_error_result(&error.to_string())),
        }
    }
}

/// Map an executor [`ToolResult`] to an MCP tool-call result. A
/// `call_id` mismatch is an executor contract violation: it is
/// reported as an execution error (never a fake success), keeping
/// the loop alive for the next message.
fn tool_result(call: &ToolCall, result: ToolResult) -> Value {
    if result.call_id != call.id {
        return tool_error_result(&format!(
            "executor returned mismatched call_id {:?} for call {}",
            result.call_id, call.id
        ));
    }
    if result.ok {
        tool_success_result(&result.output)
    } else {
        let text = result.error.unwrap_or_else(|| {
            serde_json::to_string(&result.output).unwrap_or_else(|_| "\"\"".to_owned())
        });
        tool_error_result(&text)
    }
}

/// Successful JSON-RPC response envelope.
fn success_response(id: &Value, result: &Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

/// JSON-RPC error envelope (`error` carries `code` + `message`).
fn error_response(id: &Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    })
}

/// MCP tool result for a successful execution: the serialized
/// output as text content, plus `structuredContent` when the
/// output is a JSON object (the MCP field's required shape).
fn tool_success_result(output: &Value) -> Value {
    let mut result = json!({
        "content": [{ "type": "text", "text": output.to_string() }],
        "isError": false,
    });
    if output.is_object()
        && let Some(object) = result.as_object_mut()
    {
        object.insert("structuredContent".to_owned(), output.clone());
    }
    result
}

/// MCP tool result for a failed execution (`isError:true`).
fn tool_error_result(text: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true,
    })
}
