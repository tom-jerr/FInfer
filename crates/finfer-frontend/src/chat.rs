use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn content_text(&self) -> String {
        match &self.content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => {
                let mut out = String::new();
                for part in parts {
                    if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                        out.push_str(txt);
                    }
                }
                out
            }
            Value::Null => String::new(),
            other => other.to_string(),
        }
    }
}

/// Serializes JSON with Python `json.dumps` default separators (`", "`, `": "`),
/// matching Jinja's `tojson` used by the Qwen3 chat template.
fn push_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                push_py_json(val, out);
            }
            out.push('}');
        }
    }
}

pub fn py_json(v: &Value) -> String {
    let mut out = String::new();
    push_py_json(v, &mut out);
    out
}

/// Re-formats a raw JSON value with Python `json.dumps` default separators while
/// preserving its key order and string contents.
fn py_json_raw(raw: &str) -> String {
    let mut out = String::new();
    let mut in_string = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else {
            match ch {
                '"' => {
                    in_string = true;
                    out.push(ch);
                }
                ',' => out.push_str(", "),
                ':' => out.push_str(": "),
                c if c.is_whitespace() => {}
                c => out.push(c),
            }
        }
    }
    out
}

fn render_tool_call_args(args: &Value) -> String {
    match args {
        Value::String(s) => s.clone(),
        other => py_json(other),
    }
}

/// Renders OpenAI chat messages using the checkpoint's Qwen3 ChatML template
/// (`chat_template.jinja`), including tools, tool_calls, tool responses and the
/// optional non-thinking prefix.
pub fn render_qwen3_chat(
    messages: &[ChatMessage],
    enable_thinking: Option<bool>,
    tools: Option<&[Box<RawValue>]>,
) -> String {
    render_qwen3_chat_with_template(messages, enable_thinking, tools, false)
}

/// Renders with the Thinking checkpoint's chat template when `thinking_template`
/// is true (prefilled `<think>` generation prompt and preserved reasoning after
/// the last user query).
pub fn render_qwen3_chat_with_template(
    messages: &[ChatMessage],
    enable_thinking: Option<bool>,
    tools: Option<&[Box<RawValue>]>,
    thinking_template: bool,
) -> String {
    let mut out = String::new();
    let tool_list = tools.filter(|items| !items.is_empty());
    let first_is_system = messages.first().is_some_and(|m| m.role == "system");

    if let Some(tool_list) = tool_list {
        out.push_str("<|im_start|>system\n");
        if first_is_system {
            out.push_str(&messages[0].content_text());
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for tool in tool_list {
            out.push('\n');
            out.push_str(&py_json_raw(tool.get()));
        }
        out.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    } else if first_is_system {
        out.push_str("<|im_start|>system\n");
        out.push_str(&messages[0].content_text());
        out.push_str("<|im_end|>\n");
    }

    let last_query_index = if thinking_template {
        let mut last = messages.len().saturating_sub(1);
        for (idx, msg) in messages.iter().enumerate().rev() {
            if msg.role == "user" {
                let is_tool_response = msg
                    .content
                    .as_str()
                    .is_some_and(|s| s.starts_with("<tool_response>") && s.ends_with("</tool_response>"));
                if msg.content.is_string() && !is_tool_response {
                    last = idx;
                    break;
                }
            }
        }
        last
    } else {
        0
    };

    for (idx, msg) in messages.iter().enumerate() {
        let mut content = msg.content_text();
        if msg.role == "user" || (msg.role == "system" && idx != 0) {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            out.push('\n');
            out.push_str(&content);
            out.push_str("<|im_end|>\n");
        } else if msg.role == "assistant" {
            let mut reasoning = msg.reasoning_content.clone().unwrap_or_default();
            if thinking_template && msg.reasoning_content.is_none() && content.contains("</think>") {
                let before = content.split("</think>").next().unwrap_or("");
                reasoning = before
                    .trim_end_matches('\n')
                    .split("<think>")
                    .last()
                    .unwrap_or("")
                    .trim_start_matches('\n')
                    .to_string();
                content = content
                    .split("</think>")
                    .last()
                    .unwrap_or("")
                    .trim_start_matches('\n')
                    .to_string();
            }
            let preserve_reasoning = thinking_template
                && idx > last_query_index
                && (idx + 1 == messages.len() || !reasoning.is_empty());
            if preserve_reasoning {
                out.push_str("<|im_start|>assistant\n<think>\n");
                out.push_str(reasoning.trim_matches('\n'));
                out.push_str("\n</think>\n\n");
                out.push_str(content.trim_start_matches('\n'));
            } else {
                out.push_str("<|im_start|>assistant\n");
                out.push_str(&content);
            }
            if let Some(calls) = msg.tool_calls.as_ref().and_then(Value::as_array) {
                for (ti, call) in calls.iter().enumerate() {
                    if (ti == 0 && !content.is_empty()) || ti > 0 {
                        out.push('\n');
                    }
                    let func = call.get("function").unwrap_or(call);
                    let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = func.get("arguments").cloned().unwrap_or(Value::Null);
                    out.push_str("<tool_call>\n{\"name\": \"");
                    out.push_str(name);
                    out.push_str("\", \"arguments\": ");
                    out.push_str(&render_tool_call_args(&args));
                    out.push_str("}\n</tool_call>");
                }
            }
            out.push_str("<|im_end|>\n");
        } else if msg.role == "tool" {
            let prev_is_tool = idx > 0 && messages[idx - 1].role == "tool";
            let next_is_tool = idx + 1 < messages.len() && messages[idx + 1].role == "tool";
            if !prev_is_tool {
                out.push_str("<|im_start|>user");
            }
            out.push_str("\n<tool_response>\n");
            out.push_str(&content);
            out.push_str("\n</tool_response>");
            if !next_is_tool {
                out.push_str("<|im_end|>\n");
            }
        }
    }
    if thinking_template {
        out.push_str("<|im_start|>assistant\n");
        if enable_thinking == Some(false) {
            out.push_str("<think>\n\n</think>\n\n");
        } else {
            out.push_str("<think>\n");
        }
    } else {
        // The Instruct checkpoint's chat_template.jinja has no enable_thinking
        // branch; injecting an empty <think> block breaks its tool-call format.
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msg(role: &str, content: Value) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content,
            tool_calls: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn renders_tools_and_tool_history_like_qwen3_template() {
        let tools = vec![RawValue::from_string(
            r#"{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#.to_string(),
        ).unwrap()];
        let mut assistant = msg("assistant", Value::Null);
        assistant.tool_calls = Some(json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
        }]));
        let messages = vec![
            msg("system", json!("You are helpful.")),
            msg("user", json!("Weather in Paris?")),
            assistant,
            msg("tool", json!("sunny 20C")),
        ];
        let rendered = render_qwen3_chat(&messages, Some(true), Some(&tools));
        assert!(rendered.starts_with("<|im_start|>system\nYou are helpful.\n\n# Tools\n\nYou may call one or more functions"));
        assert!(rendered.contains(
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}"
        ));
        assert!(rendered.contains(
            "<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny 20C\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        ));
    }

    #[test]
    fn renders_thinking_template_prompt_and_reasoning_history() {
        let mut assistant = msg("assistant", Value::Null);
        assistant.reasoning_content = Some("need tool".to_string());
        assistant.tool_calls = Some(json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "calc", "arguments": "{\"x\":1}"}
        }]));
        let messages = vec![
            msg("user", json!("compute")),
            assistant,
            msg("tool", json!("2")),
        ];
        let rendered = render_qwen3_chat_with_template(&messages, Some(true), None, true);
        assert!(rendered.contains(
            "<|im_start|>assistant\n<think>\nneed tool\n</think>\n\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"x\":1}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n2\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
        ));
        let off = render_qwen3_chat_with_template(&messages[..1], Some(false), None, true);
        assert!(off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn renders_thinking_disabled_prefix() {
        let messages = vec![msg("user", json!("hi"))];
        let off = render_qwen3_chat(&messages, Some(false), None);
        assert!(off.ends_with("<|im_start|>assistant\n"));
        let on = render_qwen3_chat(&messages, Some(true), None);
        assert!(on.ends_with("<|im_start|>assistant\n"));
    }
}
