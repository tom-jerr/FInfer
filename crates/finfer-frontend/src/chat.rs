use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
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

/// Renders OpenAI chat messages using Qwen3 ChatML format matching `tokenizer_config.json`.
pub fn render_qwen3_chat(messages: &[ChatMessage], enable_thinking: Option<bool>) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content_text());
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if enable_thinking == Some(false) {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}
