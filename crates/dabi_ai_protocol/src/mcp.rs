//! Minimal Model Context Protocol (MCP) stdio bridge over
//! [`ToolCatalog`] + [`ToolExecutor`], plus — in the
//! [`crate::mcp::run_mcp_bridge_full`] variant — an optional
//! [`SkillRegistry`] exposed as MCP prompts and a single catalog
//! resource, and — in the additive
//! [`crate::mcp::run_mcp_bridge_cfg`] variant — optionally the
//! regular files under a caller-supplied root directory as MCP
//! resources (spec §10.3/§3.3, coverage row "MCP" — a transport
//! adapter only: it executes nothing itself and owns no approval
//! policy; file resources are read-only and bounded, see below).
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
//! - Resources (re-fetched and re-verified this session,
//!   2026-12-13):
//!   <https://modelcontextprotocol.io/specification/2025-11-25/server/resources>
//!   (`resources/list` returns `resources[]` whose entries carry
//!   `uri` and `name` plus optional `title`/`description`/
//!   `mimeType`/`size` — its example uses a `file:///` URI for a
//!   project file; `resources/read` takes `params.uri` and
//!   returns `contents[]` of `{uri, mimeType?, text}` for text or
//!   `{uri, mimeType?, blob}` with base64-encoded binary data.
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
//! [`run_mcp_bridge`] (the original tools-only entry point),
//! [`crate::mcp::run_mcp_bridge_full`] (the additive prompts +
//! catalog-resource variant), and
//! [`crate::mcp::run_mcp_bridge_cfg`] (the additive
//! [`crate::mcp::McpBridgeConfig`] variant, which additionally may serve
//! files under a root directory) read newline-delimited JSON-RPC
//! messages until EOF and write one compact JSON object per line
//! per response, flushing after every response. Design choice:
//! the config-struct entry point was added *additively* and the
//! existing two signatures preserved (`run_mcp_bridge` delegates
//! to the shared core with resources disabled and no skills;
//! `run_mcp_bridge_full` delegates to the config entry point with
//! `files_root: None`), so existing callers and tests compile and
//! behave byte-identically while new callers opt into file
//! resources explicitly. Capability advertisement matches
//! exactly what each entry point serves:
//!
//! - `initialize` → `{protocolVersion, capabilities, serverInfo:
//!   {name:"dabi", version}}` with negotiation as above
//!   ([`SUPPORTED_PROTOCOL_VERSIONS`]; anything else gets
//!   [`LATEST_PROTOCOL_VERSION`]). `capabilities` is
//!   `{tools:{}}` on the legacy entry point; the full and config
//!   entry points add `resources:{}` unconditionally and
//!   `prompts:{}` only when a skills registry was supplied (a
//!   file root changes *which* resources are served, never the
//!   capability object — still `resources:{}` with no
//!   `subscribe`/`listChanged`). All three capability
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
//! - `resources/list` (full/config entry points) → the catalog
//!   resource `{uri:"dabi://catalog", name:"Tool catalog",
//!   description, mimeType:"application/json"}` ([
//!   `crate::mcp::CATALOG_RESOURCE_URI`]) and, only when the
//!   config entry point was given a valid `files_root`, one
//!   entry per matching regular file under that root (see "File
//!   resources" below). With no file root the list is exactly
//!   the single catalog entry, as before. Same no-pagination
//!   rule as `tools/list`.
//! - `resources/read` (full/config entry points) with
//!   `uri=="dabi://catalog"` → `contents:[{uri, mimeType:
//!   "application/json", text}]` where `text` is the compact JSON
//!   serialization of `{"tools":[…]}` with the same per-tool
//!   objects `tools/list` sends (`name`, `description`,
//!   `inputSchema`, `outputSchema` — the same omission of
//!   risk/permission as `tools/list`). A `file://` uri under a
//!   configured file root reads that file (see below). Any other
//!   uri — unknown, outside the root, a directory, or otherwise
//!   unreadable as a resource — is the spec's
//!   resource-not-found error `-32002` with `error.data:{uri}`
//!   (existence outside the root is deliberately not leaked).
//!
//! ## File resources (`run_mcp_bridge_cfg` with `files_root`)
//!
//! Opt-in only: `files_root: None` (and
//! [`crate::mcp::run_mcp_bridge_full`], which delegates with `None`) keeps
//! the catalog-only behaviour above byte-identical. A
//! `files_root` that cannot be canonicalized or is not a
//! directory collapses to `None` for the loop's lifetime
//! (catalog-only), never a startup failure.
//!
//! - **Enumeration (`resources/list`):** files under the
//!   canonical root, recursively, whose extension
//!   (case-insensitive) is one of `dabiscene`, `dabiproject`,
//!   `md`, `json`, `toml`, `txt`. Directories named `.git` or
//!   `target` are skipped at any depth and symlinks (to files
//!   or directories) are never followed — the same skip rules
//!   as the `project.search` walker in
//!   `examples/mcp_bridge.rs`, duplicated there by design so
//!   this module needs no example-only dependency. Unreadable
//!   entries are skipped. At most
//!   [`crate::mcp::MAX_FILE_RESOURCES`] (256) file entries are returned —
//!   the catalog entry is additional — collected, sorted by
//!   `uri`, and truncated, so the truncation keeps the
//!   lexicographically smallest uris; the whole list (catalog
//!   included) is sorted by `uri`. Each file entry is
//!   `{uri, name, mimeType, size}` with `name` the file name,
//!   `size` its byte length, and `mimeType` from the extension
//!   map below. URIs are `file://` followed by the absolute
//!   (canonical-root-based) path, percent-encoding every byte
//!   except unreserved characters (`A–Z a–z 0–9 - . _ ~`) and
//!   the `/` separator (so a space is `%20` and non-ASCII UTF-8
//!   bytes are `%XX` each). Files whose paths are not valid
//!   UTF-8 are skipped.
//! - **Reading (`resources/read`):** the catalogue uri above
//!   is handled first. Otherwise the uri must be a `file://`
//!   uri (empty host or `localhost`; `file:<absolute-path>` is
//!   also accepted) whose path percent-decodes to an absolute
//!   path. The candidate is canonicalized — resolving any
//!   `..`, `.` and symlinks, including percent-encoded forms
//!   such as `%2e%2e%2f` — and MUST still start with the
//!   canonical root; a missing file, a directory or other
//!   non-regular file, an invalid percent escape, a non-`file`
//!   scheme, or any path that escapes the root (including via
//!   a symlink inside the root pointing outside) all return
//!   `-32002` with `error.data:{uri}`, indistinguishably, so
//!   the bridge never confirms what exists outside the root.
//!   Containment is decided *after* canonicalization; a
//!   symlink whose target stays inside the root therefore
//!   reads through, even though symlinks are not enumerated.
//!   Any regular file inside the root may be read (listing
//!   stays extension-filtered). Files larger than
//!   [`crate::mcp::MAX_FILE_RESOURCE_BYTES`] (1 MiB) are refused before
//!   reading, and the read itself is bounded at the same cap
//!   (a file growing mid-read is refused too): JSON-RPC error
//!   `-32603` with a "file too large" message — the one
//!   deliberate exception to the indistinguishable `-32002`,
//!   since by then the caller has named a contained file.
//!   Content dispatch is by UTF-8 validity, not extension:
//!   valid UTF-8 returns `contents:[{uri, mimeType, text}]`
//!   verbatim (never lossy); invalid UTF-8 returns
//!   `contents:[{uri, mimeType, blob}]` with hand-rolled
//!   standard base64 (no new dependency). `mimeType` comes
//!   from the extension: `dabiscene`/`dabiproject`/`json` →
//!   `application/json` (both Dabi formats are JSON),
//!   `md` → `text/markdown`, `toml` → `application/toml`,
//!   `txt` → `text/plain`, anything else →
//!   `application/octet-stream`. The echoed `uri` is the
//!   caller's uri verbatim, per the spec's examples.
//!
//! Capability matrix (advertised ⇒ served; otherwise `-32601`).
//! The config entry point follows the "full" columns for
//! `skills`, and serves file resources only in the last column
//! (`files_root: None` or an invalid root collapses to the
//! matching full column exactly):
//!
//! | method | legacy | full, skills `None` | full, skills `Some` | cfg, `files_root: Some(dir)` |
//! |---|---|---|---|---|
//! | `tools/*`, `ping`, `initialize` | yes | yes | yes | yes |
//! | `prompts/list`, `prompts/get` | no (`-32601`) | no (`-32601`) | yes | yes iff skills `Some` |
//! | `resources/*` (catalog) | no (`-32601`) | yes | yes | yes |
//! | `resources/read` (`file://` under root) | no (`-32601`) | `-32002` | `-32002` | yes (bounded, contained) |
//! | everything else | no (`-32601`) | no (`-32601`) | no (`-32601`) | no (`-32601`) |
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
//! (with `error.data:{uri}`, per the resources spec example) —
//! including every non-contained, missing, directory, or
//! non-regular `file://` read under a configured root; an
//! over-cap contained file → `-32603` ("file too large").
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
//!   advertises them (file resources additionally require the
//!   config entry point with a valid `files_root`; there is no
//!   `resources/templates/list`, so clients cannot discover the
//!   root by template — they use the enumerated uris).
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

use std::fs;
use std::io::{self, BufRead, Read as _, Write};
use std::path::{Path, PathBuf};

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

/// Maximum number of *file* entries in one `resources/list`
/// response from [`run_mcp_bridge_cfg`] with a `files_root` (the
/// catalog entry is additional). Entries are sorted by `uri`
/// before truncation, so the cap keeps the lexicographically
/// smallest uris; see the module docs.
pub const MAX_FILE_RESOURCES: usize = 256;

/// Maximum size, in bytes, of a file readable through
/// `resources/read` from a configured `files_root` (1 MiB).
/// Larger contained files return `-32603`; see the module docs.
pub const MAX_FILE_RESOURCE_BYTES: u64 = 1_048_576;

/// Extensions (lowercase, no dot) enumerated by `resources/list`
/// under a `files_root`; reads are not restricted to this set.
const FILE_RESOURCE_EXTENSIONS: &[&str] =
    &["dabiscene", "dabiproject", "md", "json", "toml", "txt"];

/// Configuration for [`run_mcp_bridge_cfg`]: the borrowed
/// catalog and optional skills registry of
/// [`run_mcp_bridge_full`], plus an optional directory whose
/// files are served as read-only MCP resources.
///
/// This additive shape (rather than more parameters on
/// `run_mcp_bridge_full`) keeps both existing entry-point
/// signatures — and therefore every existing caller and test —
/// compiling and behaving identically: `run_mcp_bridge_full`
/// delegates here with `files_root: None`, and `files_root:
/// None` is exactly today's catalog-only resources behaviour.
/// `Some` roots are canonicalized once when the loop starts;
/// a root that fails to canonicalize or is not a directory
/// collapses to `None` (catalog-only) for that loop. See the
/// module docs ("File resources") for the enumeration,
/// containment, cap, and content rules.
pub struct McpBridgeConfig<'a> {
    /// Tool catalog served by `tools/list`/`tools/call` and the
    /// `dabi://catalog` resource.
    pub catalog: &'a ToolCatalog,
    /// Skill registry served as prompts; `None` serves no
    /// prompts and declares no `prompts` capability.
    pub skills: Option<&'a SkillRegistry>,
    /// Optional root directory for `file://` resources; `None`
    /// (the default for existing callers) serves the catalog
    /// resource only.
    pub files_root: Option<PathBuf>,
}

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
    run_mcp_bridge_inner(input, output, catalog, executor, None, false, None)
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
    // Delegate to the config entry point with no file root:
    // catalog-only resources, exactly as this variant behaved
    // before file resources existed.
    let config = McpBridgeConfig {
        catalog,
        skills,
        files_root: None,
    };
    run_mcp_bridge_cfg(input, output, &config, executor)
}

/// Like [`run_mcp_bridge_full`], plus optional read-only file
/// resources under `cfg.files_root` (see [`McpBridgeConfig`]
/// and the module docs' "File resources" section for the
/// enumeration, containment, size-cap, and `text`/`blob`
/// rules).
///
/// This is the additive constructor chosen over extending
/// `run_mcp_bridge_full`'s parameter list: existing signatures
/// are preserved, so `run_mcp_bridge`/
/// `run_mcp_bridge_full` callers and tests are untouched, and
/// file exposure is opt-in per call site (`files_root: None`
/// is byte-identical to the full variant). Resources are
/// always enabled on this entry point (catalog, plus files
/// when a valid root is configured); prompts follow
/// `cfg.skills` exactly as in the full variant.
///
/// Returns and IO-failure semantics are as on [`run_mcp_bridge`].
pub fn run_mcp_bridge_cfg<R, W>(
    input: R,
    output: W,
    cfg: &McpBridgeConfig<'_>,
    executor: &mut dyn ToolExecutor,
) -> io::Result<usize>
where
    R: BufRead,
    W: Write,
{
    // Canonicalize once, up front: containment checks during
    // the loop then compare canonical-against-canonical. A
    // root that cannot be canonicalized (or is not a
    // directory) collapses to catalog-only rather than
    // failing the loop.
    let files_root = cfg
        .files_root
        .as_deref()
        .and_then(|root| fs::canonicalize(root).ok())
        .filter(|root| root.is_dir());
    run_mcp_bridge_inner(
        input,
        output,
        cfg.catalog,
        executor,
        cfg.skills,
        true,
        files_root,
    )
}

/// Shared stdio loop behind every entry point.
/// `resources_enabled` is the legacy/full distinguisher for the
/// resources surface; prompts additionally require `skills` to
/// be `Some`; `files_root` is the already-canonicalized file
/// root (only ever `Some` via [`run_mcp_bridge_cfg`]).
fn run_mcp_bridge_inner<R, W>(
    mut input: R,
    mut output: W,
    catalog: &ToolCatalog,
    executor: &mut dyn ToolExecutor,
    skills: Option<&SkillRegistry>,
    resources_enabled: bool,
    files_root: Option<PathBuf>,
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
        files_root,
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
    /// Canonical file-resource root, or `None` for catalog-only
    /// resources (every entry point except
    /// [`run_mcp_bridge_cfg`] with a valid `files_root`).
    files_root: Option<PathBuf>,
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
            "resources/list" if self.resources_enabled => self.resources_list(params),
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
    /// enabled): the catalog resource, plus — only with a
    /// configured `files_root` — the sorted, capped file
    /// entries from [`collect_file_resources`]. No pagination.
    fn resources_list(&self, params: Option<&Value>) -> Result<Value, RpcError> {
        if let Some(params) = params
            && !params.is_object()
            && !params.is_null()
        {
            return Err(RpcError::invalid_params(
                "resources/list params must be an object when present",
            ));
        }
        let mut resources = vec![catalog_resource_entry()];
        if let Some(root) = self.files_root.as_deref() {
            let mut files = collect_file_resources(root);
            files.sort_by(|a, b| a["uri"].as_str().cmp(&b["uri"].as_str()));
            files.truncate(MAX_FILE_RESOURCES);
            resources.extend(files);
            resources.sort_by(|a, b| a["uri"].as_str().cmp(&b["uri"].as_str()));
        }
        Ok(json!({ "resources": resources }))
    }

    /// `resources/read` (dispatch guarantees resources are
    /// enabled): [`CATALOG_RESOURCE_URI`]'s contents are the
    /// catalog as `{"tools":[…]}` JSON text, using the same
    /// per-tool objects as `tools/list`. With a configured
    /// `files_root`, a contained `file://` uri reads that file
    /// (see the module docs). Unknown, non-contained,
    /// non-regular, and otherwise unreadable uris are the
    /// spec's `-32002` resource-not-found error; over-cap
    /// contained files are `-32603`.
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
        if uri == CATALOG_RESOURCE_URI {
            let catalog = json!({
                "tools": self.catalog.list().into_iter().map(tool_list_entry).collect::<Vec<_>>(),
            });
            let text = serde_json::to_string(&catalog).map_err(|_| {
                RpcError::new(CODE_INTERNAL_ERROR, "failed to serialize tool catalog")
            })?;
            return Ok(json!({
                "contents": [{
                    "uri": CATALOG_RESOURCE_URI,
                    "mimeType": CATALOG_RESOURCE_MIME_TYPE,
                    "text": text,
                }],
            }));
        }
        self.read_file_resource(&uri)
    }

    /// Read one `file://` resource under the configured root.
    /// Every failure except over-cap size maps to the same
    /// indistinguishable `-32002` (module docs): no file root,
    /// non-`file` scheme, bad percent escape, relative or
    /// missing path, non-regular file, or a canonical path
    /// outside the canonical root. Over-cap and other IO
    /// failures after containment are `-32603`.
    fn read_file_resource(&self, uri: &str) -> Result<Value, RpcError> {
        let not_found = || RpcError::resource_not_found(uri);
        let Some(root) = self.files_root.as_deref() else {
            return Err(not_found());
        };
        let Some(raw_path) = file_uri_to_path(uri) else {
            return Err(not_found());
        };
        let candidate = PathBuf::from(raw_path);
        if !candidate.is_absolute() {
            return Err(not_found());
        }
        let Ok(canonical) = fs::canonicalize(&candidate) else {
            return Err(not_found());
        };
        if !canonical.starts_with(root) {
            return Err(not_found());
        }
        let Ok(metadata) = fs::metadata(&canonical) else {
            return Err(not_found());
        };
        if !metadata.is_file() {
            return Err(not_found());
        }
        if metadata.len() > MAX_FILE_RESOURCE_BYTES {
            return Err(RpcError::new(
                CODE_INTERNAL_ERROR,
                format!("file too large: {uri}"),
            ));
        }
        let bytes = read_file_bounded(&canonical).map_err(|error| match error {
            FileReadError::TooLarge => {
                RpcError::new(CODE_INTERNAL_ERROR, format!("file too large: {uri}"))
            }
            FileReadError::Io => RpcError::new(
                CODE_INTERNAL_ERROR,
                format!("failed to read resource: {uri}"),
            ),
        })?;
        let mime_type = mime_type_for_extension(&extension_lower(&canonical));
        // UTF-8 validity decides text vs blob (never lossy);
        // the mime type describes the extension regardless.
        let contents = match String::from_utf8(bytes) {
            Ok(text) => json!({
                "uri": uri,
                "mimeType": mime_type,
                "text": text,
            }),
            Err(error) => json!({
                "uri": uri,
                "mimeType": mime_type,
                "blob": base64_encode(&error.into_bytes()),
            }),
        };
        Ok(json!({ "contents": [contents] }))
    }
}

/// The single catalog entry in `resources/list` (exact shape
/// pinned by the pre-existing tests and the subprocess smoke
/// test; file roots never alter it).
fn catalog_resource_entry() -> Value {
    json!({
        "uri": CATALOG_RESOURCE_URI,
        "name": "Tool catalog",
        "description": "Dabi tool catalog: name, description, and \
                        input/output schemas for every registered tool.",
        "mimeType": CATALOG_RESOURCE_MIME_TYPE,
    })
}

/// Lowercase extension of `path` without the dot, or `""`.
fn extension_lower(path: &Path) -> String {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map_or_else(String::new, str::to_ascii_lowercase)
}

/// `mimeType` for a lowercase extension (`""` and unknown
/// extensions are `application/octet-stream`).
fn mime_type_for_extension(extension: &str) -> &'static str {
    match extension {
        "dabiscene" | "dabiproject" | "json" => "application/json",
        "md" => "text/markdown",
        "toml" => "application/toml",
        "txt" => "text/plain",
        _ => "application/octet-stream",
    }
}

/// Enumerate listable files under the canonical `root`:
/// recursive, `.git`/`target` directories skipped at any depth,
/// symlinks never followed, unreadable entries skipped. The
/// skip predicate intentionally duplicates the five-line rule
/// of the `project.search` walker in `examples/mcp_bridge.rs`
/// (where the example owns no dependency on this module's
/// internals); keep the two in sync manually. Returned entries
/// are unsorted here — the caller sorts by `uri` and truncates
/// to [`MAX_FILE_RESOURCES`].
fn collect_file_resources(root: &Path) -> Vec<Value> {
    let mut entries = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = read_dir.flatten().map(|entry| entry.path()).collect();
        paths.sort();
        // Traversal order is irrelevant: the caller sorts by uri.
        for path in paths {
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            let file_type = metadata.file_type();
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                let name = path.file_name();
                if matches!(name, Some(name) if name == ".git" || name == "target") {
                    continue;
                }
                pending.push(path);
            } else if file_type.is_file() {
                let extension = extension_lower(&path);
                if !FILE_RESOURCE_EXTENSIONS.contains(&extension.as_str()) {
                    continue;
                }
                let (Some(path_str), Some(name)) = (
                    path.to_str(),
                    path.file_name().and_then(|name| name.to_str()),
                ) else {
                    continue;
                };
                entries.push(json!({
                    "uri": file_uri_for_path(path_str),
                    "name": name,
                    "mimeType": mime_type_for_extension(&extension),
                    "size": metadata.len(),
                }));
            }
        }
    }
    entries
}

/// `file://` URI for an absolute path string: `file://` plus
/// the percent-encoded path (its leading `/` yields the
/// canonical three-slash form).
fn file_uri_for_path(path: &str) -> String {
    format!("file://{}", percent_encode_path(path))
}

/// Percent-encode every byte except unreserved characters
/// (`A–Z a–z 0–9 - . _ ~`) and the `/` separator.
fn percent_encode_path(path: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(path.len());
    for byte in path.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                encoded.push(*byte as char);
            }
            byte => {
                encoded.push('%');
                encoded.push(HEX[(byte >> 4) as usize] as char);
                encoded.push(HEX[(byte & 0x0f) as usize] as char);
            }
        }
    }
    encoded
}

/// Extract and percent-decode the path from a `file://` uri
/// (empty host or `localhost`), or a `file:<absolute-path>`
/// uri. Any other host/scheme, a bad percent escape, a NUL
/// byte, or non-UTF-8 decoded bytes yield `None`.
fn file_uri_to_path(uri: &str) -> Option<String> {
    let raw_path = if let Some(rest) = uri.strip_prefix("file://") {
        if rest.starts_with('/') {
            rest.to_owned()
        } else {
            let path = rest.strip_prefix("localhost/")?;
            format!("/{path}")
        }
    } else {
        let rest = uri.strip_prefix("file:")?;
        if !rest.starts_with('/') {
            return None;
        }
        rest.to_owned()
    };
    percent_decode(&raw_path)
}

/// Strict percent-decoding to a UTF-8 string: `%XX` hex only
/// (upper- or lowercase), everything else literal bytes.
fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = *bytes.get(index + 1)?;
            let low = *bytes.get(index + 2)?;
            decoded.push((hex_value(high)? << 4) | hex_value(low)?);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    if decoded.contains(&0) {
        return None;
    }
    String::from_utf8(decoded).ok()
}

/// Value of one hex digit byte.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Standard base64 (RFC 4648 alphabet, `=` padding, no line
/// breaks), hand-rolled so binary resource contents need no
/// new dependency.
fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = u32::from(chunk[0]);
        let second = u32::from(*chunk.get(1).unwrap_or(&0));
        let third = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (first << 16) | (second << 8) | third;
        encoded.push(TABLE[(triple >> 18) as usize & 0x3f] as char);
        encoded.push(TABLE[(triple >> 12) as usize & 0x3f] as char);
        encoded.push(if chunk.len() > 1 {
            TABLE[(triple >> 6) as usize & 0x3f] as char
        } else {
            '='
        });
        encoded.push(if chunk.len() > 2 {
            TABLE[triple as usize & 0x3f] as char
        } else {
            '='
        });
    }
    encoded
}

/// Bounded-read failure: the file exceeded
/// [`MAX_FILE_RESOURCE_BYTES`] while reading (it grew after
/// the metadata check), or an IO error stopped the read.
enum FileReadError {
    TooLarge,
    Io,
}

/// Read `path` fully, refusing more than
/// [`MAX_FILE_RESOURCE_BYTES`] bytes (reads at most cap + 1).
fn read_file_bounded(path: &Path) -> Result<Vec<u8>, FileReadError> {
    let mut file = fs::File::open(path).map_err(|_| FileReadError::Io)?;
    let mut bytes = Vec::new();
    std::io::Read::by_ref(&mut file)
        .take(MAX_FILE_RESOURCE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|_| FileReadError::Io)?;
    let too_large = u64::try_from(bytes.len()).map_or(true, |len| len > MAX_FILE_RESOURCE_BYTES);
    if too_large {
        return Err(FileReadError::TooLarge);
    }
    Ok(bytes)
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
