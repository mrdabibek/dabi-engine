//! Minimal Model Context Protocol (MCP) stdio bridge over
//! [`ToolCatalog`] + [`ToolExecutor`], plus — in the
//! [`crate::mcp::run_mcp_bridge_full`] variant only — an optional
//! [`SkillRegistry`] exposed as MCP prompts and a single catalog
//! resource (spec §10.3/§3.3, coverage row "MCP" — a transport
//! adapter only: it executes nothing itself and owns no approval
//! policy).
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
//! - Prompts (fetched this session, 2026-12-13):
//!   <https://modelcontextprotocol.io/specification/2025-11-25/server/prompts>
//!   (`prompts/list` returns `prompts[]` with `name`, optional
//!   `title`/`description`, and optional `arguments[]` of
//!   `{name, description?, required?}`; `prompts/get` takes
//!   `params.name` + optional `params.arguments` object and returns
//!   optional `description` plus `messages[]` whose `role` is
//!   `"user"` or `"assistant"` **only** — there is no system role in
//!   MCP prompt messages — with text content
//!   `{type:"text", text}`. Invalid prompt name and missing
//!   required arguments are `-32602`; internal errors `-32603`.
//!   Servers supporting prompts MUST declare the `prompts`
//!   capability; its `listChanged` flag is optional.)
//! - Resources (fetched this session, 2026-12-13):
//!   <https://modelcontextprotocol.io/specification/2025-11-25/server/resources>
//!   (`resources/list` returns `resources[]` with `uri` and `name`
//!   plus optional `title`/`description`/`mimeType`/`size`;
//!   `resources/read` takes `params.uri` and returns
//!   `contents[]` of `{uri, mimeType?, text}` or `{uri, blob}`.
//!   Resource not found is `-32002` (the spec's example carries
//!   `error.data: {uri}`); internal errors `-32603`. Servers
//!   supporting resources MUST declare the `resources` capability;
//!   both its `subscribe` and `listChanged` flags are optional —
//!   `{}` means neither is supported.)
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
//! [`run_mcp_bridge`] (the original tools-only entry point) and
//! [`crate::mcp::run_mcp_bridge_full`] (the additive variant) read
//! newline-delimited JSON-RPC messages until EOF and write one
//! compact JSON object per line per response, flushing after every
//! response. `run_mcp_bridge` delegates to the same core with
//! resources disabled and no skills, so its wire behaviour is
//! unchanged. Capability advertisement matches exactly what each
//! entry point serves:
//!
//! - `initialize` → `{protocolVersion, capabilities, serverInfo:
//!   {name:"dabi", version}}` with negotiation as above
//!   ([`SUPPORTED_PROTOCOL_VERSIONS`]; anything else gets
//!   [`LATEST_PROTOCOL_VERSION`]). `capabilities` is
//!   `{tools:{}}` on the legacy entry point; the full entry point
//!   adds `resources:{}` unconditionally and `prompts:{}` only
//!   when a skills registry was supplied. All three capability
//!   objects deliberately omit `listChanged` (and `subscribe` for
//!   resources): this bridge never emits list-changed or
//!   subscription notifications, so it must not claim it will.
//!   Conditional advertisement is spec-legal — clients only call
//!   methods whose capability was declared — and the undeclared
//!   methods answer `-32601` (see the matrix below).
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
//! - `prompts/list` (full entry point, skills supplied only) →
//!   every registry skill, sorted by name: `name`, `title` (the
//!   name again — a manifest has no separate title), `description`
//!   (the manifest description), and `arguments: []`. Skill
//!   manifests v1 declare no prompt arguments, hence the empty
//!   list; no pagination `nextCursor` is returned and an incoming
//!   `cursor` is ignored, exactly as in `tools/list`.
//! - `prompts/get` (same gating) → `{description, messages:[
//!   {role:"user", content:{type:"text", text}}]}` where `text` is
//!   the skill's `system_prompt` **verbatim**.
//!
//!   **Role-mapping decision (prominent, because it loses
//!   information):** a skill's prompt is a *system* prompt in this
//!   crate, but MCP prompt messages allow only `user`/`assistant`
//!   roles (see the fetched facts above), so it is delivered as a
//!   single `user` message. An `assistant` prefill was rejected:
//!   it would fabricate model output the model never produced.
//!   Clients/hosts must therefore treat a retrieved skill prompt
//!   as user-supplied instructions, not as a system message with
//!   system-level precedence. `params.arguments` is accepted when
//!   absent/null/an object and then **ignored** (v1 manifests are
//!   template-free: there is no substitution to apply, so the text
//!   is returned verbatim regardless); a non-object `arguments`
//!   is `-32602`.
//! - `resources/list` (full entry point only) → exactly one
//!   resource: `{uri:"dabi://catalog", name:"Tool catalog",
//!   description, mimeType:"application/json"}` ([
//!   `crate::mcp::CATALOG_RESOURCE_URI`]). Same no-pagination rule as
//!   `tools/list`.
//! - `resources/read` (full entry point only) with
//!   `uri=="dabi://catalog"` → `contents:[{uri, mimeType:
//!   "application/json", text}]` where `text` is the compact JSON
//!   serialization of `{"tools":[…]}` with the same per-tool
//!   objects `tools/list` sends (`name`, `description`,
//!   `inputSchema`, `outputSchema` — the same omission of
//!   risk/permission as `tools/list`). Any other uri is the
//!   spec's resource-not-found error `-32002` with
//!   `error.data:{uri}`.
//!
//! Capability matrix (advertised ⇒ served; otherwise `-32601`):
//!
//! | method | legacy | full, skills `None` | full, skills `Some` |
//! |---|---|---|---|
//! | `tools/*`, `ping`, `initialize` | yes | yes | yes |
//! | `prompts/list`, `prompts/get` | no (`-32601`) | no (`-32601`) | yes |
//! | `resources/list`, `resources/read` | no (`-32601`) | yes | yes |
//! | everything else | no (`-32601`) | no (`-32601`) | no (`-32601`) |
//!
//! - Any other notification (including
//!   `notifications/initialized` and unknown notifications) gets
//!   no response, per JSON-RPC. Client *responses* (objects with
//!   `result`/`error` but no `method`) are likewise ignored:
//!   this bridge never sends server-initiated requests.
//!
//! Error mapping, pinned by `tests/mcp_bridge.rs`: malformed JSON
//! line → `-32700` with `id:null` and the loop **continues**;
//! non-object message or missing/non-string `method` → `-32600`;
//! unknown method (including a gated prompts/resources method on
//! an entry point that does not serve it) → `-32601`; unknown
//! tool, missing/non-string `tools/call` name, non-object
//! `arguments`, oversize arguments, malformed
//! `initialize`/`tools/list`/`prompts/*`/`resources/*` params,
//! unknown prompt name, and missing/non-string prompt name or
//! resource uri → `-32602`; unknown resource uri → `-32002`
//! (with `error.data:{uri}`, per the resources spec example).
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
//! - No `logging/*`, `completions/*`, sampling, tasks, elicitation,
//!   `resources/subscribe`, or `resources/templates/list` — those
//!   methods get `-32601` because the corresponding capabilities
//!   are not declared. `prompts/*`/`resources/*` exist only in the
//!   limited forms above and only where the capability matrix
//!   advertises them.
//! - No server-initiated notifications at all: no
//!   `notifications/prompts/list_changed`,
//!   `notifications/resources/list_changed`, or
//!   `notifications/resources/updated` (the stdio bridge holds no
//!   push channel and the registry/catalog are immutable for the
//!   loop's lifetime), matching the omitted `listChanged` flags.
//! - stdio transport only; no Streamable HTTP transport.
//! - Input lines must be UTF-8: invalid UTF-8 surfaces as an
//!   [`std::io::Error`] from the read and ends the loop (malformed
//!   JSON *text* is the recoverable `-32700` path above).
//! - Synchronous and single-threaded: one message at a time, in
//!   order; a blocking executor blocks the loop.

use std::io::{self, BufRead, Write};

use serde_json::{Value, json};

use super::{CallLimits, SkillRegistry, ToolCall, ToolCatalog, ToolExecutor, ToolResult, ToolSpec};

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
/// JSON-RPC 2.0 internal error.
const CODE_INTERNAL_ERROR: i64 = -32603;
/// MCP resource-not-found error (resources spec error handling;
/// the spec's example carries `error.data: {uri}`).
const CODE_RESOURCE_NOT_FOUND: i64 = -32002;

/// URI of the single catalog resource served by
/// [`run_mcp_bridge_full`]'s `resources/list`/`resources/read`.
pub const CATALOG_RESOURCE_URI: &str = "dabi://catalog";

/// `mimeType` of the catalog resource (its `text` content is the
/// JSON serialization documented on the module).
pub const CATALOG_RESOURCE_MIME_TYPE: &str = "application/json";

/// One JSON-RPC protocol error awaiting framing by the bridge.
struct RpcError {
    code: i64,
    message: String,
    /// Optional JSON-RPC `error.data` payload (only the
    /// resource-not-found error carries one, per the MCP
    /// resources spec example).
    data: Option<Value>,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(CODE_INVALID_PARAMS, message)
    }

    fn method_not_found(method: &str) -> Self {
        Self::new(CODE_METHOD_NOT_FOUND, format!("Method not found: {method}"))
    }

    fn resource_not_found(uri: &str) -> Self {
        Self {
            code: CODE_RESOURCE_NOT_FOUND,
            message: format!("Resource not found: {uri}"),
            data: Some(json!({ "uri": uri })),
        }
    }
}

/// Serve MCP messages read newline-by-newline from `input` until
/// EOF, writing one JSON-RPC response object per line to `output`
/// (flushed per response), executing `tools/call` through
/// `executor` against `catalog`. See the module docs for the
/// method/error contract and the executor's obligations.
///
/// This is the original tools-only entry point: it advertises
/// only the `tools` capability and serves only `tools/*` (plus
/// `initialize`/`ping`), so `prompts/*` and `resources/*` answer
/// `-32601`. It delegates to the same core as
/// [`run_mcp_bridge_full`] with resources disabled and no skills;
/// prefer the full variant when prompts/resources are wanted.
///
/// Returns the number of responses written (notifications and
/// ignored client responses write none). IO failures — including
/// invalid UTF-8 on the input (lines are read as text) — are
/// returned as [`std::io::Error`]; malformed JSON lines do not fail
/// the loop (they become `-32700` responses).
pub fn run_mcp_bridge<R, W>(
    input: R,
    output: W,
    catalog: &ToolCatalog,
    executor: &mut dyn ToolExecutor,
) -> io::Result<usize>
where
    R: BufRead,
    W: Write,
{
    run_mcp_bridge_inner(input, output, catalog, executor, None, false)
}

/// Like [`run_mcp_bridge`], plus the additive prompts/resources
/// surface (see the module docs' capability matrix for the exact
/// gating):
///
/// - `resources/list`/`resources/read` for the single catalog
///   resource ([`CATALOG_RESOURCE_URI`]) are always served by this
///   variant — the capability is declared unconditionally.
/// - `prompts/list`/`prompts/get` over `skills` are served, and
///   the `prompts` capability declared, only when `skills` is
///   `Some`; with `None` they answer `-32601` and no `prompts`
///   capability is advertised (resources still work).
///
/// The extra `Option<&SkillRegistry>` parameter (rather than a
/// config struct) mirrors this crate's existing borrowed-catalog
/// ergonomics: `run_mcp_bridge`'s signature stays untouched, the
/// registry is only borrowed for the loop's lifetime, and no
/// `Arc` ownership is forced on the caller. Tools behaviour is
/// identical to [`run_mcp_bridge`].
///
/// Returns and IO-failure semantics are as on [`run_mcp_bridge`].
pub fn run_mcp_bridge_full<R, W>(
    input: R,
    output: W,
    catalog: &ToolCatalog,
    executor: &mut dyn ToolExecutor,
    skills: Option<&SkillRegistry>,
) -> io::Result<usize>
where
    R: BufRead,
    W: Write,
{
    run_mcp_bridge_inner(input, output, catalog, executor, skills, true)
}

/// Shared stdio loop behind both entry points. `resources_enabled`
/// is the legacy/full distinguisher for the resources surface;
/// prompts additionally require `skills` to be `Some`.
fn run_mcp_bridge_inner<R, W>(
    mut input: R,
    mut output: W,
    catalog: &ToolCatalog,
    executor: &mut dyn ToolExecutor,
    skills: Option<&SkillRegistry>,
    resources_enabled: bool,
) -> io::Result<usize>
where
    R: BufRead,
    W: Write,
{
    let mut bridge = McpBridge {
        catalog,
        executor,
        skills,
        resources_enabled,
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
    /// Skill registry served as MCP prompts; `None` on the legacy
    /// entry point and when the full caller supplies none.
    skills: Option<&'a SkillRegistry>,
    /// Whether the single catalog resource is served (full entry
    /// point only; the legacy entry point answers `-32601`).
    resources_enabled: bool,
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
            Err(error) => Some(error_response_with_data(
                &id,
                error.code,
                &error.message,
                error.data.as_ref(),
            )),
        }
    }

    /// Dispatch one request (a message carrying an `id`) by method.
    /// Prompts/resources arms are guarded by the same conditions
    /// that gate their capability advertisement, so a method this
    /// entry point does not serve falls through to the existing
    /// `-32601` arm with its existing message shape.
    fn dispatch(&mut self, method: &str, params: Option<&Value>) -> Result<Value, RpcError> {
        match method {
            "initialize" => self.initialize(params),
            "ping" => Ok(json!({})),
            "tools/list" => self.tools_list(params),
            "tools/call" => self.tools_call(params),
            "prompts/list" if self.skills.is_some() => self.prompts_list(params),
            "prompts/get" if self.skills.is_some() => self.prompts_get(params),
            "resources/list" if self.resources_enabled => Self::resources_list(params),
            "resources/read" if self.resources_enabled => self.resources_read(params),
            other => Err(RpcError::method_not_found(other)),
        }
    }

    /// `initialize` handshake: negotiate the protocol version and
    /// advertise exactly the capabilities this entry point serves
    /// (see the module capability matrix), plus server info.
    fn initialize(&self, params: Option<&Value>) -> Result<Value, RpcError> {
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
        let mut capabilities = json!({ "tools": {} });
        if self.skills.is_some()
            && let Some(object) = capabilities.as_object_mut()
        {
            object.insert("prompts".to_owned(), json!({}));
        }
        if self.resources_enabled
            && let Some(object) = capabilities.as_object_mut()
        {
            object.insert("resources".to_owned(), json!({}));
        }
        Ok(json!({
            "protocolVersion": negotiated,
            "capabilities": capabilities,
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
            .map(tool_list_entry)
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

    /// `prompts/list` (dispatch guarantees `skills` is `Some`):
    /// every skill sorted by name, `arguments: []` because v1
    /// manifests declare no prompt arguments. No pagination.
    fn prompts_list(&self, params: Option<&Value>) -> Result<Value, RpcError> {
        if let Some(params) = params
            && !params.is_object()
            && !params.is_null()
        {
            return Err(RpcError::invalid_params(
                "prompts/list params must be an object when present",
            ));
        }
        let Some(skills) = self.skills else {
            return Err(RpcError::method_not_found("prompts/list"));
        };
        let prompts: Vec<Value> = skills
            .list()
            .into_iter()
            .map(|manifest| {
                json!({
                    "name": manifest.name,
                    "title": manifest.name,
                    "description": manifest.description,
                    "arguments": [],
                })
            })
            .collect();
        Ok(json!({ "prompts": prompts }))
    }

    /// `prompts/get` (dispatch guarantees `skills` is `Some`): the
    /// skill's `system_prompt` verbatim as a single `user`-role
    /// text message — the role-mapping decision documented in the
    /// module docs (MCP prompt messages have no system role).
    fn prompts_get(&self, params: Option<&Value>) -> Result<Value, RpcError> {
        let Some(skills) = self.skills else {
            return Err(RpcError::method_not_found("prompts/get"));
        };
        let params = params
            .and_then(Value::as_object)
            .ok_or_else(|| RpcError::invalid_params("prompts/get requires params object"))?;
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| RpcError::invalid_params("prompts/get requires string params.name"))?
            .to_owned();
        // Accepted-and-ignored when absent/null/object (no v1
        // template substitution exists); non-object is malformed.
        match params.get("arguments") {
            None | Some(Value::Null) => {}
            Some(value) if value.is_object() => {}
            Some(_) => {
                return Err(RpcError::invalid_params(
                    "prompts/get params.arguments must be an object",
                ));
            }
        }
        let Some(manifest) = skills.get(&name) else {
            return Err(RpcError::invalid_params(format!("Unknown prompt: {name}")));
        };
        Ok(json!({
            "description": manifest.description,
            "messages": [{
                "role": "user",
                "content": { "type": "text", "text": manifest.system_prompt },
            }],
        }))
    }

    /// `resources/list` (dispatch guarantees resources are
    /// enabled): the single catalog resource, no pagination.
    fn resources_list(params: Option<&Value>) -> Result<Value, RpcError> {
        if let Some(params) = params
            && !params.is_object()
            && !params.is_null()
        {
            return Err(RpcError::invalid_params(
                "resources/list params must be an object when present",
            ));
        }
        Ok(json!({
            "resources": [{
                "uri": CATALOG_RESOURCE_URI,
                "name": "Tool catalog",
                "description": "Dabi tool catalog: name, description, and \
                                input/output schemas for every registered tool.",
                "mimeType": CATALOG_RESOURCE_MIME_TYPE,
            }],
        }))
    }

    /// `resources/read` (dispatch guarantees resources are
    /// enabled): [`CATALOG_RESOURCE_URI`]'s contents are the
    /// catalog as `{"tools":[…]}` JSON text, using the same
    /// per-tool objects as `tools/list`. Unknown uris are the
    /// spec's `-32002` resource-not-found error.
    fn resources_read(&self, params: Option<&Value>) -> Result<Value, RpcError> {
        let params = params
            .and_then(Value::as_object)
            .ok_or_else(|| RpcError::invalid_params("resources/read requires params object"))?;
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .filter(|uri| !uri.is_empty())
            .ok_or_else(|| RpcError::invalid_params("resources/read requires string params.uri"))?
            .to_owned();
        if uri != CATALOG_RESOURCE_URI {
            return Err(RpcError::resource_not_found(&uri));
        }
        let catalog = json!({
            "tools": self.catalog.list().into_iter().map(tool_list_entry).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string(&catalog)
            .map_err(|_| RpcError::new(CODE_INTERNAL_ERROR, "failed to serialize tool catalog"))?;
        Ok(json!({
            "contents": [{
                "uri": CATALOG_RESOURCE_URI,
                "mimeType": CATALOG_RESOURCE_MIME_TYPE,
                "text": text,
            }],
        }))
    }
}

/// One `tools/list`-shaped catalog entry, shared by `tools/list`
/// and the catalog resource so both surfaces stay identical.
fn tool_list_entry(spec: &ToolSpec) -> Value {
    json!({
        "name": spec.name,
        "description": spec.description,
        "inputSchema": spec.input_schema,
        "outputSchema": spec.output_schema,
    })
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
    error_response_with_data(id, code, message, None)
}

/// Error envelope variant carrying `error.data` when present (the
/// MCP resource-not-found error, whose spec example includes the
/// requested `uri`); every other error keeps the byte-identical
/// `code` + `message`-only shape.
fn error_response_with_data(id: &Value, code: i64, message: &str, data: Option<&Value>) -> Value {
    let mut error = json!({ "code": code, "message": message });
    if let Some(data) = data
        && let Some(object) = error.as_object_mut()
    {
        object.insert("data".to_owned(), data.clone());
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": error,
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
