//! MCP stdio bridge example binary (`dabi_ai_protocol::mcp`).
//!
//! Runs the full 21-tool [`default_catalog`] over MCP stdio for
//! inspection with any MCP client, but wires exactly ONE real
//! executor path:
//!
//! - `project.search` — a genuine read-only text search over the
//!   search root (see "Search semantics" below).
//! - **Every other tool returns an `isError` tool result**
//!   ("not available in the `mcp_bridge` example"; nothing is
//!   executed, staged, or mutated). This is deliberate, loudly
//!   documented honesty, not a fake success: there is no editor,
//!   scene, journal, or build backend in this example's context,
//!   and inventing semantics for those tools would be fabrication.
//!   A host that wants real mutation tools wires its own
//!   [`ToolExecutor`] to `run_mcp_bridge_full` (the library —
//!   including its approval/enforcement obligations — is
//!   documented in the `mcp` module).
//!
//! This example serves the bridge's full variant, so it also
//! exposes, over the same stdio channel:
//!
//! - one prompt, `dabi-search` (`prompts/list`/`prompts/get`): a
//!   real skill whose system-prompt text instructs the reader to
//!   use `project.search` (prompt text is data this binary ships;
//!   it is delivered as a `user`-role MCP prompt message because
//!   MCP prompt messages have no system role — see the `mcp`
//!   module docs);
//! - one resource, `dabi://catalog`
//!   (`resources/list`/`resources/read`): the full tool catalog
//!   as JSON text (`tools/list` keeps the identical shape).
//!
//! # Protocol channel discipline
//!
//! Once serving, **`stdout` is the MCP protocol channel**: every
//! line on it is one JSON-RPC message and nothing else may be
//! written there. All diagnostics — including `--help` output and
//! the startup/shutdown lines — go to **`stderr`** only.
//!
//! # Usage
//!
//! ```text
//! mcp_bridge [search-root]     (default: .)
//! mcp_bridge --help
//! ```
//!
//! Build/run: `cargo run -p dabi_ai_protocol --example mcp_bridge
//! -- [search-root]`.
//!
//! # Search semantics (`project.search`)
//!
//! Arguments per the catalog schema: `query` (required, non-empty
//! string), `scope` (optional relative subdirectory/file inside
//! the search root; absolute paths and `..` escapes are rejected),
//! `max_results` (optional non-negative integer, default 100; `0`
//! returns no matches). Matching is exact, case-sensitive
//! substring per line over UTF-8 text files, walked in sorted
//! path order; `.git` and `target` directories are skipped at any
//! depth, symlinks are not followed, and unreadable or non-UTF-8
//! files are skipped. Each hit is one line containing the query,
//! reported as `{path, line, snippet}` with `path` relative to the
//! search root and `line` 1-based — exactly the catalog output
//! schema's `matches` shape.

#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use dabi_ai_protocol::mcp::run_mcp_bridge_full;
use dabi_ai_protocol::{
    ProtocolError, SkillError, SkillManifest, SkillRegistry, ToolCall, ToolCatalog, ToolExecutor,
    ToolResult, ToolSpec, default_catalog,
};
use serde_json::json;

const USAGE: &str = "usage: mcp_bridge [--help] [search-root]  (default search root: .)";

/// Default cap on `project.search` hits when the caller does not
/// pass `max_results` (documented in the module docs above).
const DEFAULT_MAX_RESULTS: usize = 100;

/// Build a failed [`ToolResult`] for `call` with `message` as both
/// the structured `error` field and the human-readable `error`
/// detail (the bridge renders the latter as the `isError` text).
fn failure(call: &ToolCall, message: impl Into<String>) -> ToolResult {
    let message = message.into();
    ToolResult {
        call_id: call.id.clone(),
        ok: false,
        output: json!({ "error": message }),
        error: Some(message),
    }
}

/// The example executor: real `project.search` over `root`,
/// honest `isError` refusal for everything else.
struct ExampleExecutor {
    root: PathBuf,
}

impl ToolExecutor for ExampleExecutor {
    fn execute(&mut self, call: &ToolCall, _spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        if call.tool != "project.search" {
            return Ok(failure(
                call,
                format!(
                    "tool {} is not available in the mcp_bridge example \
                     (only project.search is implemented); no execution performed",
                    call.tool
                ),
            ));
        }
        Ok(self.search(call))
    }
}

impl ExampleExecutor {
    /// Execute the one real path: substring line search (see the
    /// module docs for the exact semantics and argument checks).
    fn search(&self, call: &ToolCall) -> ToolResult {
        let Some(query) = call
            .arguments
            .get("query")
            .and_then(serde_json::Value::as_str)
            .filter(|query| !query.is_empty())
        else {
            return failure(
                call,
                "project.search requires a non-empty string 'query' argument",
            );
        };
        let scope = match call.arguments.get("scope") {
            None => self.root.clone(),
            Some(value) => {
                let Some(scope) = value.as_str() else {
                    return failure(call, "project.search 'scope' must be a string");
                };
                let scope_path = Path::new(scope);
                let escapes = scope_path.is_absolute()
                    || scope_path.components().any(|component| {
                        matches!(
                            component,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    });
                if escapes {
                    return failure(
                        call,
                        "project.search 'scope' must be a relative path inside the search root",
                    );
                }
                self.root.join(scope_path)
            }
        };
        let max_results = match call.arguments.get("max_results") {
            None => DEFAULT_MAX_RESULTS,
            Some(value) => match value.as_u64().and_then(|n| usize::try_from(n).ok()) {
                Some(n) => n,
                None => {
                    return failure(
                        call,
                        "project.search 'max_results' must be a non-negative integer",
                    );
                }
            },
        };
        if !scope.exists() {
            return failure(
                call,
                format!("search scope does not exist: {}", scope.display()),
            );
        }
        let mut matches = Vec::new();
        collect_matches(&scope, &self.root, query, max_results, &mut matches);
        ToolResult {
            call_id: call.id.clone(),
            ok: true,
            output: json!({ "matches": matches }),
            error: None,
        }
    }
}

/// Recursively collect substring hits under `path` (a file or a
/// directory, symlinks not followed), stopping at `limit` hits.
/// Directories named `.git` or `target` are skipped at any depth;
/// unreadable/non-UTF-8 entries are skipped, not fatal.
fn collect_matches(
    path: &Path,
    root: &Path,
    query: &str,
    limit: usize,
    matches: &mut Vec<serde_json::Value>,
) {
    if matches.len() >= limit {
        return;
    }
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return;
    };
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        return;
    }
    if file_type.is_file() {
        if let Ok(text) = fs::read_to_string(path) {
            let shown = path.strip_prefix(root).unwrap_or(path);
            for (index, line) in text.lines().enumerate() {
                if matches.len() >= limit {
                    return;
                }
                if line.contains(query) {
                    matches.push(json!({
                        "path": shown.display().to_string(),
                        "line": index + 1,
                        "snippet": line,
                    }));
                }
            }
        }
        return;
    }
    if file_type.is_dir() {
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        paths.sort();
        for entry_path in paths {
            if matches.len() >= limit {
                return;
            }
            let name = entry_path.file_name();
            if matches!(name, Some(name) if name == ".git" || name == "target")
                && entry_path.is_dir()
            {
                continue;
            }
            collect_matches(&entry_path, root, query, limit, matches);
        }
    }
}

/// The one demo skill this example serves as an MCP prompt: real
/// instruction text (data, not executed code) directing the
/// reader at the one real tool path above, `project.search`.
/// Registration is validated against the catalog like any host
/// registry; a failure here is a programming error in this
/// example and is surfaced by `run` as a startup failure.
fn demo_registry(catalog: &ToolCatalog) -> Result<SkillRegistry, SkillError> {
    let mut registry = SkillRegistry::new();
    registry.register(
        SkillManifest {
            name: "dabi-search".to_owned(),
            description: "Search project files with project.search and report exact hits."
                .to_owned(),
            system_prompt: "You are helping with a Dabi project. To find text in project \
                            files, use the project.search tool: pass a non-empty query, an \
                            optional relative scope inside the search root, and an optional \
                            max_results. Report each hit's path, 1-based line number, and \
                            snippet exactly as returned; never claim a match exists unless \
                            project.search returned it."
                .to_owned(),
            tools: vec!["project.search".to_owned()],
            version: "1".to_owned(),
        },
        catalog,
    )?;
    Ok(registry)
}

fn run(root: &Path) -> ExitCode {
    match fs::metadata(root) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => {
            eprintln!(
                "mcp_bridge: search root is not a directory: {}",
                root.display()
            );
            return ExitCode::FAILURE;
        }
        Err(error) => {
            eprintln!(
                "mcp_bridge: cannot stat search root {}: {error}",
                root.display()
            );
            return ExitCode::FAILURE;
        }
    }
    eprintln!(
        "mcp_bridge: serving MCP on stdio (search root: {}); \
         stdout is the protocol channel, logs go to stderr",
        root.display()
    );
    let catalog = default_catalog();
    let skills = match demo_registry(&catalog) {
        Ok(registry) => registry,
        Err(error) => {
            eprintln!("mcp_bridge: demo skill registration failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut executor = ExampleExecutor {
        root: root.to_path_buf(),
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    match run_mcp_bridge_full(
        stdin.lock(),
        stdout.lock(),
        &catalog,
        &mut executor,
        Some(&skills),
    ) {
        Ok(responses) => {
            eprintln!("mcp_bridge: input closed, served {responses} response(s)");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("mcp_bridge: bridge loop failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => run(Path::new(".")),
        [arg] if arg == "--help" || arg == "-h" => {
            // stderr even here: this binary's stdout is reserved
            // for MCP messages once run as a server.
            eprintln!("{USAGE}");
            ExitCode::SUCCESS
        }
        [root] => run(Path::new(root)),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
