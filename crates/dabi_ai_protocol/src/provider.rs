//! OpenAI-compatible provider client (spec §10.1, feature
//! `provider-ureq`): one non-streaming `POST /chat/completions`
//! round against a user-configured endpoint, via `ureq` 3.6.
//!
//! # Wire shape (official OpenAI Chat Completions API)
//!
//! Source: <https://platform.openai.com/docs/api-reference/chat/create>,
//! fetched 2026-12-11. Request (JSON body):
//!
//! - `model`: string from [`ModelConfig::model`].
//! - `messages`: `[{role, content}]` with lowercase roles
//!   (`system`/`user`/`assistant`/`tool`).
//! - `tools`: `[{type: "function", function: {name, description,
//!   parameters}}]` built from [`AiRunRequest::tools`] (`parameters`
//!   is the tool's `input_schema` JSON Schema), plus
//!   `tool_choice: "auto"`. Both fields are omitted entirely when the
//!   run offers no tools.
//!
//! Response (JSON): `choices[0].message.tool_calls[]`, each
//! `{id, type: "function", function: {name, arguments}}` where
//! `arguments` is a *string* containing JSON, plus
//! `usage: {prompt_tokens, completion_tokens, ...}`.
//!
//! Ollama serves the same shape at its OpenAI-compatible
//! `/v1/chat/completions` (spec §10.1), so a local endpoint such as
//! `http://127.0.0.1:11434/v1` works unchanged with no API key.
//!
//! # Endpoint rule
//!
//! The request URL is the configured endpoint with any trailing
//! slashes removed, plus `/chat/completions` — unless the trimmed
//! endpoint already ends with `/chat/completions`, in which case it
//! is used as-is (never doubled). The provider contacts exactly
//! [`ModelConfig::endpoint`]: it never substitutes a cloud endpoint
//! or falls back, which is what honoring
//! [`ModelConfig::local_only`] needs at this layer; validating that
//! a `local_only` endpoint is loopback remains the host's job.
//!
//! # API key handling
//!
//! The key is an explicit constructor parameter only — this module
//! never reads the environment (that is the caller's job) and never
//! logs or `Debug`-prints the key. When present it is sent as
//! `Authorization: Bearer <key>`. Warning: the key is sent as-is to
//! whatever endpoint the host configured, so with a key set the host
//! must only configure `https://` endpoints (or loopback `http://`);
//! the provider allows the combination because endpoint choice is
//! the caller's responsibility.
//!
//! # v1 limits (documented, spec §10.1 future work)
//!
//! - **Single round**: tool results are not fed back; the host starts
//!   a new run (with a `tool` chat message) to continue. No
//!   multi-turn tool loop.
//! - **No streaming**: `stream` is never sent; capabilities report
//!   `streaming: false`.
//! - **No retries/backoff** and no `response_format` (so
//!   `structured_output: false`, honestly) and no vision input.
//! - **Events**: only [`AiEvent::ToolProposed`] is emitted, after the
//!   whole response parsed successfully. The host owns
//!   `RunStarted`/`RunFinished` and usage aggregation. Assistant
//!   text content has no event variant in v1 and is not surfaced: a
//!   text-only response returns usage with zero events.
//! - **Cost**: `estimated_cost_usd` is always `None` — provider
//!   pricing is unknown here and is never invented.
//! - **Timeout**: [`OpenAiCompatibleProvider::new`] configures a
//!   30 s global ureq timeout for the whole exchange.

use std::fmt;
use std::time::Duration;

use serde_json::{Map, Value, json};

use super::{
    AiEvent, AiProvider, AiRunRequest, CancellationToken, ChatRole, ProtocolError,
    ProviderCapabilities, ToolCall, UsageReport,
};

/// Stable provider identifier returned by
/// [`OpenAiCompatibleProvider::id`]; matches
/// [`super::ModelConfig::provider_id`] for this provider's runs.
pub const PROVIDER_ID: &str = "openai-compatible";

/// Context window advertised in [`ProviderCapabilities`] (provider
/// side limit of the OpenAI-compatible endpoints this v1 targets).
pub const MAX_CONTEXT_TOKENS: u32 = 128_000;

/// Global ureq timeout (whole exchange, including reading the body)
/// used by [`OpenAiCompatibleProvider::new`].
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Stored provider error-body cap, in bytes (see
/// [`ProtocolError::ProviderHttp`]).
const MAX_ERROR_BODY_BYTES: usize = 8192;

/// One-shot OpenAI-compatible chat-completions provider.
///
/// The API key (if any) comes only from the explicit constructor
/// parameter — never from the environment — and is never logged.
pub struct OpenAiCompatibleProvider {
    agent: ureq::Agent,
    api_key: Option<String>,
}

impl fmt::Debug for OpenAiCompatibleProvider {
    /// Redacts the API key: only its presence is shown.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatibleProvider")
            .field("agent", &"<ureq::Agent>")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl OpenAiCompatibleProvider {
    /// A provider with ureq's default agent configured for this
    /// client: a 30 s global timeout and `http_status_as_error`
    /// disabled, so non-2xx responses arrive as responses (with a
    /// readable body) instead of ureq errors.
    ///
    /// `api_key` is used verbatim as the bearer token; pass `None`
    /// for local endpoints that need no key. Reading the key from
    /// the environment (or anywhere else) is the caller's job.
    #[must_use]
    pub fn new(api_key: Option<String>) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(DEFAULT_TIMEOUT))
            .http_status_as_error(false)
            .build()
            .new_agent();
        Self { agent, api_key }
    }

    /// A provider over a caller-supplied ureq agent (the injection
    /// point for tests and custom transports).
    ///
    /// For provider error bodies to be captured into
    /// [`ProtocolError::ProviderHttp`], configure the agent with
    /// `http_status_as_error(false)` (as [`Self::new`] does);
    /// otherwise a non-2xx status surfaces as a ureq status error
    /// and is mapped to the same variant with an empty body.
    #[must_use]
    pub fn with_agent(agent: ureq::Agent, api_key: Option<String>) -> Self {
        Self { agent, api_key }
    }
}

impl AiProvider for OpenAiCompatibleProvider {
    fn id(&self) -> &str {
        PROVIDER_ID
    }

    /// Claims exactly what this v1 implements: tool calling yes;
    /// streaming, structured output (`response_format` is never
    /// sent) and vision no. `max_context_tokens` is the documented
    /// provider-side constant [`MAX_CONTEXT_TOKENS`].
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: false,
            tool_calling: true,
            structured_output: false,
            vision: false,
            max_context_tokens: MAX_CONTEXT_TOKENS,
        }
    }

    /// One `POST {endpoint}/chat/completions` round-trip (see the
    /// module docs for the full contract): cancellation is checked
    /// before the request and again after the response arrives
    /// (before any event is emitted); every tool call in the
    /// response is parsed and validated before the first
    /// [`AiEvent::ToolProposed`] is emitted, so a single malformed
    /// call fails the whole run with no partial events.
    fn run(
        &mut self,
        req: &AiRunRequest,
        cancel: &CancellationToken,
        events: &mut dyn FnMut(AiEvent),
    ) -> Result<UsageReport, ProtocolError> {
        if cancel.is_cancelled() {
            return Err(ProtocolError::Cancelled);
        }
        let url = completions_url(&req.model.endpoint);
        let body = request_body(req);
        let mut request = self.agent.post(&url);
        if let Some(api_key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {api_key}"));
        }
        let mut response = match request.send_json(body) {
            Ok(response) => response,
            // Only reachable when the injected agent keeps ureq's
            // default http_status_as_error(true): the status is known
            // but the response body is not available.
            Err(ureq::Error::StatusCode(status)) => {
                return Err(ProtocolError::ProviderHttp {
                    status,
                    body: String::new(),
                });
            }
            Err(error) => return Err(ProtocolError::ProviderTransport(error.to_string())),
        };

        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            let text = response.body_mut().read_to_string().unwrap_or_default();
            return Err(ProtocolError::ProviderHttp {
                status,
                body: truncate_bytes(text, MAX_ERROR_BODY_BYTES),
            });
        }

        if cancel.is_cancelled() {
            return Err(ProtocolError::Cancelled);
        }

        let value: Value = response.body_mut().read_json().map_err(|error| {
            ProtocolError::ProviderTransport(format!("malformed response: {error}"))
        })?;
        let (calls, usage) = parse_response(&value)?;
        for call in calls {
            events(AiEvent::ToolProposed { call });
        }
        Ok(usage)
    }
}

/// The chat-completions URL for an endpoint: trailing slashes are
/// trimmed, then `/chat/completions` is appended unless already
/// present (see the module docs for the rule).
fn completions_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

/// Lowercase wire role for a chat message.
const fn role_str(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

/// Request body for one run (see the module docs): `model` and
/// `messages` always; `tools` and `tool_choice: "auto"` only when
/// the run offers at least one tool.
fn request_body(req: &AiRunRequest) -> Value {
    let messages: Vec<Value> = req
        .messages
        .iter()
        .map(|message| {
            json!({
                "role": role_str(message.role),
                "content": message.content,
            })
        })
        .collect();
    let mut fields = Map::new();
    fields.insert("model".to_owned(), Value::String(req.model.model.clone()));
    fields.insert("messages".to_owned(), Value::Array(messages));
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                })
            })
            .collect();
        fields.insert("tools".to_owned(), Value::Array(tools));
        fields.insert("tool_choice".to_owned(), json!("auto"));
    }
    Value::Object(fields)
}

/// Parse a 2xx chat-completion response into the tool calls to
/// propose and the usage report. All tool calls are parsed before
/// the caller emits any event: the first malformed call (missing
/// fields, non-JSON or non-object `arguments`) fails the whole
/// response. A missing `usage` object accounts as zero tokens
/// (some compatible endpoints omit it).
fn parse_response(value: &Value) -> Result<(Vec<ToolCall>, UsageReport), ProtocolError> {
    let malformed = |what: &str| {
        ProtocolError::ProviderTransport(format!("malformed response: missing {what}"))
    };
    let choices = value
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("choices"))?;
    let choice = choices.first().ok_or_else(|| malformed("choices[0]"))?;
    let message = choice
        .get("message")
        .ok_or_else(|| malformed("choices[0].message"))?;

    let mut calls = Vec::new();
    if let Some(tool_calls) = message.get("tool_calls") {
        let tool_calls = tool_calls
            .as_array()
            .ok_or_else(|| malformed("choices[0].message.tool_calls"))?;
        for tool_call in tool_calls {
            let id = tool_call
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| malformed("tool_call.id"))?;
            let function = tool_call
                .get("function")
                .ok_or_else(|| malformed("tool_call.function"))?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| malformed("tool_call.function.name"))?;
            let arguments_raw = function
                .get("arguments")
                .ok_or_else(|| malformed("tool_call.function.arguments"))?;
            let arguments = parse_arguments(name, arguments_raw)?;
            calls.push(ToolCall {
                id: id.to_owned(),
                tool: name.to_owned(),
                arguments,
            });
        }
    }

    let (prompt_tokens, completion_tokens) = match value.get("usage") {
        Some(usage) => (
            usage
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        ),
        None => (0, 0),
    };
    let usage = UsageReport {
        prompt_tokens,
        completion_tokens,
        tool_calls: u32::try_from(calls.len()).unwrap_or(u32::MAX),
        estimated_cost_usd: None,
    };
    Ok((calls, usage))
}

/// Tool-call `arguments` from the wire: a JSON string (the documented
/// shape; an empty/whitespace string means no arguments) or, as a
/// tolerance for compatible endpoints, an inline JSON object. The
/// parsed value must be a JSON object, matching the
/// [`ToolCall::arguments`] contract; anything else is
/// [`ProtocolError::InvalidArguments`].
fn parse_arguments(tool: &str, raw: &Value) -> Result<Value, ProtocolError> {
    let parsed = match raw {
        Value::String(text) if text.trim().is_empty() => json!({}),
        Value::String(text) => serde_json::from_str(text).map_err(|error| {
            ProtocolError::InvalidArguments(format!(
                "tool {tool:?} arguments are not valid JSON: {error}"
            ))
        })?,
        Value::Object(_) => raw.clone(),
        _ => {
            return Err(ProtocolError::InvalidArguments(format!(
                "tool {tool:?} arguments must be a JSON string or object"
            )));
        }
    };
    if parsed.is_object() {
        Ok(parsed)
    } else {
        Err(ProtocolError::InvalidArguments(format!(
            "tool {tool:?} arguments must be a JSON object"
        )))
    }
}

/// Truncate `text` to at most `max_bytes` bytes, backing off to a
/// char boundary so the result stays valid UTF-8.
fn truncate_bytes(mut text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text
}
