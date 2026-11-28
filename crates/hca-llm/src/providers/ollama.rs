//! Ollama's native chat API.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use serde_json::{json, Value};

use super::{http_client, join_url};
use crate::http::{null_as_default, parse_arguments, post_json_unless};
use crate::{
    BoxFuture, ChatRequest, ChatResponse, LlmError, LlmProvider, Message, RetryConfig, StopReason, ToolCall,
    Usage,
};

/// A client for a local or remote Ollama server.
#[derive(Debug)]
pub struct OllamaProvider {
    base_url: String,
    num_ctx: Option<u32>,
    think: Option<bool>,
    retry: RetryConfig,
    client: reqwest::Client,
    next_call_id: AtomicU64,
}

impl OllamaProvider {
    /// A client for `base_url`, e.g. `http://localhost:11434`.
    ///
    /// `num_ctx` sets the context window (Ollama's own default is small).
    /// `think` turns reasoning on or off for models that support it; `None`
    /// leaves the model's default.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::Config`] if the HTTP client can't be built.
    pub fn new(
        base_url: impl Into<String>,
        num_ctx: Option<u32>,
        think: Option<bool>,
        retry: RetryConfig,
        timeout_secs: u64,
    ) -> Result<Self, LlmError> {
        Ok(Self {
            base_url: base_url.into(),
            num_ctx,
            think,
            retry,
            client: http_client(timeout_secs)?,
            next_call_id: AtomicU64::new(1),
        })
    }

    fn body(&self, request: &ChatRequest) -> Value {
        let mut messages = Vec::with_capacity(request.messages.len() + 1);
        if let Some(system) = &request.system {
            messages.push(json!({ "role": "system", "content": system }));
        }
        for message in &request.messages {
            messages.push(match message {
                Message::User { content } => json!({ "role": "user", "content": content }),
                Message::Assistant { content, tool_calls } => {
                    let mut turn = json!({ "role": "assistant", "content": content });
                    if !tool_calls.is_empty() {
                        turn["tool_calls"] = tool_calls
                            .iter()
                            .map(|call| json!({ "function": { "name": call.name, "arguments": call.arguments } }))
                            .collect();
                    }
                    turn
                }
                Message::ToolResult { name, content, is_error, .. } => json!({
                    "role": "tool",
                    "tool_name": name,
                    "content": if *is_error { format!("ERROR: {content}") } else { content.clone() },
                }),
            });
        }

        let mut options = json!({ "num_predict": request.max_tokens });
        if let Some(temperature) = request.temperature {
            options["temperature"] = json!(temperature);
        }
        if let Some(num_ctx) = self.num_ctx {
            options["num_ctx"] = json!(num_ctx);
        }
        let mut body =
            json!({ "model": request.model, "messages": messages, "stream": false, "options": options });
        if let Some(think) = self.think {
            body["think"] = json!(think);
        }
        if !request.tools.is_empty() {
            body["tools"] = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "function": { "name": tool.name, "description": tool.description, "parameters": tool.parameters },
                    })
                })
                .collect();
        }
        body
    }

    async fn send(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let url = join_url(&self.base_url, "api/chat");
        let body = self.body(request);
        let response: WireResponse = match post_json_unless(
            "ollama",
            &self.retry,
            || self.client.post(&url),
            &body,
            |error| model_mistake(error).is_some(),
        )
        .await
        {
            Ok(response) => response,
            // The model's mistake, not an outage: answer the way Ollama
            // answers its other mistakes, so the agent tells the model and
            // the run goes on, instead of the job failing.
            Err(error) => {
                // Ollama ran the model before it found the mistake but
                // doesn't say how many tokens that took; charge the most it
                // could have, so repeated mistakes still use up the budget.
                let usage = Usage {
                    input_tokens: crate::estimate_request_tokens(request),
                    output_tokens: u64::from(request.max_tokens),
                };
                return match model_mistake(&error) {
                    // An empty reply, as Ollama gives for other dropped calls.
                    Some(Mistake::UnparsableCall) => Ok(ChatResponse {
                        content: String::new(),
                        tool_calls: Vec::new(),
                        stop: StopReason::EndTurn,
                        usage,
                    }),
                    // The call itself, so the toolbox answers "no tool named".
                    Some(Mistake::UnknownTool(name)) => Ok(ChatResponse {
                        content: String::new(),
                        tool_calls: vec![ToolCall {
                            id: format!("ollama-{}", self.next_call_id.fetch_add(1, Ordering::Relaxed)),
                            name,
                            arguments: json!({}),
                        }],
                        stop: StopReason::ToolUse,
                        usage,
                    }),
                    None => Err(error),
                };
            }
        };

        let content = response.message.content;
        let mut calls: Vec<(String, Value)> = response
            .message
            .tool_calls
            .into_iter()
            .map(|call| (call.function.name, normalize_arguments(call.function.arguments)))
            .collect();
        if calls.is_empty() {
            // The reply text stays as it is: it may hold reasoning the
            // model needs on its next turn.
            calls = tool_calls_in_text(&content, &request.tools);
        }
        // Ollama doesn't give tool calls ids; make unique ones so results
        // can still be matched to calls.
        let tool_calls: Vec<ToolCall> = calls
            .into_iter()
            .map(|(name, arguments)| ToolCall {
                id: format!("ollama-{}", self.next_call_id.fetch_add(1, Ordering::Relaxed)),
                name,
                arguments,
            })
            .collect();
        let stop = match response.done_reason.as_deref() {
            _ if !tool_calls.is_empty() => StopReason::ToolUse,
            Some("stop") | None => StopReason::EndTurn,
            Some("length") => StopReason::MaxTokens,
            Some(other) => StopReason::Other(other.to_owned()),
        };
        Ok(ChatResponse {
            content,
            tool_calls,
            stop,
            usage: Usage { input_tokens: response.prompt_eval_count, output_tokens: response.eval_count },
        })
    }
}

impl LlmProvider for OllamaProvider {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn chat<'a>(&'a self, request: &'a ChatRequest) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(self.send(request))
    }
    /// `num_ctx`, which Ollama honours by cutting the start of longer
    /// prompts. Unknown when unset: Ollama then picks its own size.
    fn context_window(&self) -> Option<u64> {
        self.num_ctx.map(u64::from)
    }
}

#[derive(Deserialize)]
struct WireResponse {
    message: WireMessage,
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    eval_count: u64,
}

#[derive(Deserialize)]
struct WireMessage {
    #[serde(default, deserialize_with = "null_as_default")]
    content: String,
    #[serde(default, deserialize_with = "null_as_default")]
    tool_calls: Vec<WireToolCall>,
}

#[derive(Deserialize)]
struct WireToolCall {
    function: WireFunction,
}

#[derive(Deserialize)]
struct WireFunction {
    name: String,
    #[serde(default, deserialize_with = "null_as_default")]
    arguments: Value,
}

fn normalize_arguments(value: Value) -> Value {
    match value {
        Value::String(raw) => parse_arguments(&raw),
        Value::Null => serde_json::json!({}),
        other => other,
    }
}

/// A model mistake Ollama reports as an error status (HTTP 500) rather than
/// in its reply. Resending won't fix either: the model has to be told.
#[derive(Debug, PartialEq)]
enum Mistake {
    /// "error parsing tool call": the call wasn't valid JSON (or XML, for
    /// Qwen's templates), e.g. from gpt-oss or qwen3.6. Other models get an
    /// empty reply for the same mistake.
    UnparsableCall,
    /// "tool 'x' not found": the model called a tool it wasn't offered.
    UnknownTool(String),
}

fn model_mistake(error: &LlmError) -> Option<Mistake> {
    let LlmError::Status { status: 500, body, .. } = error else { return None };
    if body.contains("error parsing tool call") {
        return Some(Mistake::UnparsableCall);
    }
    let (_, rest) = body.split_once("tool '")?;
    let (name, _) = rest.split_once("' not found")?;
    Some(Mistake::UnknownTool(name.to_owned()))
}

/// Tool calls a model wrote as text instead of in Ollama's `tool_calls`
/// field. Some models do this, `qwen2.5-coder` among them, and `qwen3`
/// now and then: Ollama only recognises the format its chat template
/// expects, so anything else arrives as plain content. Two forms are
/// recovered, possibly inside a code fence or `<tool_call>` tags:
///
/// - `{"name": "write_file", "arguments": {...}}`
/// - `write_file {...}`: a tool's name right before its arguments, also
///   with a colon, in backticks or in parentheses (`write_file({...})`).
///
/// Calls a model only mentions in prose don't run: all of them count only
/// when the reply holds nothing else (but fences, backticks and
/// `<tool_call>` tags); otherwise only a call that ends the reply right
/// after a full sentence counts, as when a model says what it decided and
/// then writes the call ("I approve the work. `submit_work {...}`").
///
/// Only an exact name of one of the request's tools, with an object of
/// arguments, counts. Anything else is left as text, so ordinary JSON in a
/// reply is never mistaken for a call.
fn tool_calls_in_text(content: &str, tools: &[crate::ToolSpec]) -> Vec<(String, Value)> {
    // Each call with where its text starts and ends.
    let mut found_calls = Vec::new();
    let mut offset = 0;
    while let Some(found) = content[offset..].find('{') {
        let start = offset + found;
        let mut stream = serde_json::Deserializer::from_str(&content[start..]).into_iter::<Value>();
        match stream.next() {
            Some(Ok(value)) => {
                let end = start + stream.byte_offset();
                let before = &content[..start];
                let found = match named_object_call(&value, tools) {
                    Some(call) => Some((start, call)),
                    None => prefixed_call(before, value, tools)
                        .map(|call| (call_head(before).len() - call.0.len(), call)),
                };
                found_calls.extend(found.map(|(from, call)| (from, end, call)));
                offset = end;
            }
            _ => offset = start + 1,
        }
    }
    let mut rest = String::new();
    let mut last_end = 0;
    for (from, end, _) in &found_calls {
        rest.push_str(&content[last_end..*from]);
        last_end = *end;
    }
    rest.push_str(&content[last_end..]);
    if is_markup(&rest) {
        return found_calls.into_iter().map(|(_, _, call)| call).collect();
    }
    match found_calls.pop() {
        Some((from, end, call)) if is_markup(&content[end..]) && ends_sentence(&content[..from]) => {
            vec![call]
        }
        _ => Vec::new(),
    }
}

fn is_tool(name: &str, tools: &[crate::ToolSpec]) -> bool {
    tools.iter().any(|tool| tool.name == name)
}

/// `{"name": "...", "arguments": {...}}` (or `"parameters"`).
fn named_object_call(value: &Value, tools: &[crate::ToolSpec]) -> Option<(String, Value)> {
    let name = value.get("name")?.as_str()?;
    if !is_tool(name, tools) {
        return None;
    }
    let arguments = value.get("arguments").or_else(|| value.get("parameters"))?;
    let arguments = normalize_arguments(arguments.clone());
    arguments.is_object().then(|| (name.to_owned(), arguments))
}

/// `name {...}`: the arguments object right after a tool's name.
fn prefixed_call(before: &str, arguments: Value, tools: &[crate::ToolSpec]) -> Option<(String, Value)> {
    if !arguments.is_object() {
        return None;
    }
    let name = call_head(before).rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next()?;
    is_tool(name, tools).then(|| (name.to_owned(), arguments))
}

/// `before` without what may sit between a tool's name and its arguments.
fn call_head(before: &str) -> &str {
    before.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '(' | ':' | '`'))
}

/// Whether `text` holds nothing but what may wrap calls: whitespace,
/// backticks, fences, parentheses, colons and `<tool_call>` tags.
fn is_markup(text: &str) -> bool {
    text.replace("```json", "")
        .replace("<tool_call>", "")
        .replace("</tool_call>", "")
        .chars()
        .all(|c| c.is_whitespace() || matches!(c, '`' | '(' | ')' | ':'))
}

/// Whether `text` ends a sentence, ignoring trailing whitespace and
/// backticks. Before a fence a colon counts too ("Here it is:" and a
/// fenced call), since models introduce a call that way.
fn ends_sentence(text: &str) -> bool {
    let text = text.trim_end();
    let (text, fenced) = match text.strip_suffix("```json").or_else(|| text.strip_suffix("```")) {
        Some(head) => (head, true),
        None => (text.trim_end_matches('`'), false),
    };
    let text = text.trim_end();
    text.ends_with(['.', '!', '?']) || (fenced && text.ends_with(':'))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::ToolSpec;

    fn tools() -> Vec<ToolSpec> {
        ["write_file", "submit_work"]
            .map(|name| ToolSpec { name: name.into(), description: String::new(), parameters: json!({}) })
            .into()
    }

    #[test]
    fn calls_written_as_text_are_recovered() {
        let text = concat!(
            "{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"x = {}\"}}\n",
            "<tool_call>\n{\"name\": \"submit_work\", \"arguments\": {\"summary\": \"done\"}}\n</tool_call>",
        );
        assert_eq!(
            tool_calls_in_text(text, &tools()),
            vec![
                ("write_file".to_owned(), json!({"path": "a.py", "content": "x = {}"})),
                ("submit_work".to_owned(), json!({"summary": "done"})),
            ]
        );
    }

    #[test]
    fn fenced_calls_and_string_arguments_are_recovered() {
        let text = "Here it is:\n```json\n{\"name\": \"submit_work\", \"arguments\": \"{\\\"summary\\\": \\\"ok\\\"}\"}\n```";
        assert_eq!(
            tool_calls_in_text(text, &tools()),
            vec![("submit_work".to_owned(), json!({"summary": "ok"}))]
        );
    }

    #[test]
    fn a_name_before_its_arguments_is_a_call() {
        let text = concat!(
            "write_file({\"path\": \"b.py\", \"content\": \"\"})\n",
            "`submit_work`: {\"summary\": \"again\"}",
        );
        assert_eq!(
            tool_calls_in_text(text, &tools()),
            vec![
                ("write_file".to_owned(), json!({"path": "b.py", "content": ""})),
                ("submit_work".to_owned(), json!({"summary": "again"})),
            ]
        );
    }

    #[test]
    fn a_call_after_the_verdict_ends_the_reply() {
        // What qwen3:8b wrote as a critic.
        let text = "The tests are real and passing. I approve the work. submit_work {\"summary\": \"ok\"}";
        assert_eq!(
            tool_calls_in_text(text, &tools()),
            vec![("submit_work".to_owned(), json!({"summary": "ok"}))]
        );
    }

    #[test]
    fn calls_mentioned_in_prose_are_left_alone() {
        for text in [
            "The example call is `submit_work {\"summary\": \"x\"}`, but first I'll run the tests.",
            "Use {\"name\": \"write_file\", \"arguments\": {\"path\": \"a\"}} later; now I read the file.",
            "Calling write_file({\"path\": \"a\", \"content\": \"\"}) would overwrite it, so I won't.",
            "The example call is `submit_work {\"summary\": \"x\"}`.",
            "The example call is `submit_work {\"summary\": \"x\"}`",
            "Next I would use {\"name\": \"submit_work\", \"arguments\": {\"summary\": \"x\"}}",
            "For example: submit_work {\"summary\": \"x\"}",
            "```\nsubmit_work {\"summary\": \"x\"}\n```\nThat is only an example.",
            "submit_work {\"summary\": \"x\"}\nwould finish, but the tests fail first.",
        ] {
            assert_eq!(tool_calls_in_text(text, &tools()), vec![], "{text}");
        }
    }

    #[test]
    fn other_json_is_left_alone() {
        for text in [
            "The config is {\"name\": \"app\", \"arguments\": {}}.",
            "{\"name\": \"write_file\"}",
            "{\"name\": \"write_file\", \"arguments\": [1, 2]}",
            "{\"tool\": \"write_file\", \"arguments\": {}}",
            "No JSON here { at all",
            "my_submit_work {\"summary\": \"ok\"}",
            "submit_work is next. The settings are {\"summary\": \"ok\"}",
            "submit_work [1, 2]",
        ] {
            assert_eq!(tool_calls_in_text(text, &tools()), vec![], "{text}");
        }
    }
}
