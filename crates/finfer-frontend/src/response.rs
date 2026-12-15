use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallOut {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ToolCallOut },
}

enum Mode {
    Text,
    Think,
    ToolCall,
    FunctionCall,
}

/// Streaming splitter for Qwen3 assistant output: `...` becomes
/// reasoning_content, plain text becomes content, and `<tool_call>` XML blocks
/// become OpenAI tool_calls. Also drops the Thinking checkpoint's
/// `<function-call>No function calls needed</function-call>` artifact.
/// Handles tags split across token deltas.
pub struct QwenResponseParser {
    buf: String,
    mode: Mode,
    tool_buf: String,
    req_id: u64,
    next_call: usize,
}

impl QwenResponseParser {
    pub fn new(req_id: u64) -> Self {
        Self::with_initial_think(req_id, false)
    }

    /// `initial_think` is used when the prompt already ends with `<think>\n`
    /// (Qwen3 Thinking template), so the stream starts inside the thinking block.
    pub fn with_initial_think(req_id: u64, initial_think: bool) -> Self {
        Self {
            buf: String::new(),
            mode: if initial_think { Mode::Think } else { Mode::Text },
            tool_buf: String::new(),
            req_id,
            next_call: 0,
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<Piece> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        self.process(false, &mut out);
        out
    }

    pub fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        self.process(true, &mut out);
        out
    }

    fn process(&mut self, final_flush: bool, out: &mut Vec<Piece>) {
        loop {
            match self.mode {
                Mode::Text => {
                    if let Some((idx, tag)) = find_earliest(
                        &self.buf,
                        &[
                            "<think>",
                            "<tool_call>",
                            "<function-call>",
                            "</think>",
                            "</function-call>",
                        ],
                    ) {
                        emit_content(&self.buf[..idx], out);
                        self.buf.drain(..idx + tag.len());
                        match tag {
                            "<think>" => self.mode = Mode::Think,
                            "<tool_call>" => {
                                self.tool_buf.clear();
                                self.mode = Mode::ToolCall;
                            }
                            "<function-call>" => {
                                self.tool_buf.clear();
                                self.mode = Mode::FunctionCall;
                            }
                            _ => {}
                        }
                    } else if final_flush {
                        let all = std::mem::take(&mut self.buf);
                        emit_content(&all, out);
                        break;
                    } else {
                        let keep = longest_tag_prefix_suffix(
                            &self.buf,
                            &[
                                "<think>",
                                "<tool_call>",
                                "<function-call>",
                                "</think>",
                                "</function-call>",
                            ],
                        );
                        let n = self.buf.len() - keep;
                        if n > 0 {
                            let text: String = self.buf[..n].to_string();
                            self.buf.drain(..n);
                            emit_content(&text, out);
                        }
                        break;
                    }
                }
                Mode::Think => {
                    if let Some((idx, tag)) = find_earliest(&self.buf, &["</think>", "<tool_call>"]) {
                        emit_reasoning(&self.buf[..idx], out);
                        self.buf.drain(..idx + tag.len());
                        if tag == "<tool_call>" {
                            self.tool_buf.clear();
                            self.mode = Mode::ToolCall;
                        } else {
                            self.mode = Mode::Text;
                        }
                    } else if final_flush {
                        let all = std::mem::take(&mut self.buf);
                        emit_reasoning(&all, out);
                        break;
                    } else {
                        let keep = longest_tag_prefix_suffix(&self.buf, &["</think>", "<tool_call>"]);
                        let n = self.buf.len() - keep;
                        if n > 0 {
                            let text: String = self.buf[..n].to_string();
                            self.buf.drain(..n);
                            emit_reasoning(&text, out);
                        }
                        break;
                    }
                }
                Mode::ToolCall => {
                    if let Some(idx) = self.buf.find("</tool_call>") {
                        self.tool_buf.push_str(&self.buf[..idx]);
                        self.buf.drain(..idx + "</tool_call>".len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some(piece) = self.make_tool_call(&raw) {
                            out.push(piece);
                        } else if !raw.trim().is_empty() {
                            emit_content(&format!("<tool_call>{}", raw), out);
                        }
                        self.mode = Mode::Text;
                    } else if final_flush {
                        let rest = std::mem::take(&mut self.buf);
                        self.tool_buf.push_str(&rest);
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some(piece) = self.make_tool_call(&raw) {
                            out.push(piece);
                        } else if !raw.trim().is_empty() {
                            emit_content(&format!("<tool_call>{}", raw), out);
                        }
                        self.mode = Mode::Text;
                        break;
                    } else {
                        let keep = longest_tag_prefix_suffix(&self.buf, &["</tool_call>"]);
                        let n = self.buf.len() - keep;
                        if n > 0 {
                            self.tool_buf.push_str(&self.buf[..n]);
                            self.buf.drain(..n);
                        }
                        break;
                    }
                }
                Mode::FunctionCall => {
                    const CLOSE: &str = "</function-call>";
                    if let Some(idx) = self.buf.find(CLOSE) {
                        self.tool_buf.push_str(&self.buf[..idx]);
                        self.buf.drain(..idx + CLOSE.len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        self.emit_function_call_block(&raw, out);
                        self.mode = Mode::Text;
                    } else if final_flush {
                        let rest = std::mem::take(&mut self.buf);
                        self.tool_buf.push_str(&rest);
                        let raw = std::mem::take(&mut self.tool_buf);
                        self.emit_function_call_block(&raw, out);
                        self.mode = Mode::Text;
                        break;
                    } else {
                        let keep = longest_tag_prefix_suffix(&self.buf, &[CLOSE]);
                        let n = self.buf.len() - keep;
                        if n > 0 {
                            self.tool_buf.push_str(&self.buf[..n]);
                            self.buf.drain(..n);
                        }
                        break;
                    }
                }
            }
        }
    }

    fn emit_function_call_block(&mut self, raw: &str, out: &mut Vec<Piece>) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let lowered = trimmed.to_ascii_lowercase();
        // Model artifact: the Thinking checkpoint sometimes emits
        // `<function-call>\nNo function calls needed\n</function-call>`.
        if lowered.contains("no function calls needed")
            || lowered.contains("no function call needed")
            || lowered.contains("no tool calls needed")
        {
            return;
        }
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            let items: Vec<&Value> = match &value {
                Value::Array(items) => items.iter().collect(),
                Value::Object(_) => vec![&value],
                _ => Vec::new(),
            };
            let before = self.next_call;
            for item in items {
                if let Some(piece) = self.make_tool_call_value(item) {
                    out.push(piece);
                }
            }
            if self.next_call > before {
                return;
            }
        }
        emit_content(trimmed, out);
    }

    fn make_tool_call_value(&mut self, value: &Value) -> Option<Piece> {
        let name = value.get("name").and_then(Value::as_str)?.to_string();
        if name.is_empty() {
            return None;
        }
        let arguments = match value.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other).ok()?,
            None => "{}".to_string(),
        };
        let index = self.next_call;
        self.next_call += 1;
        Some(Piece::ToolCall {
            index,
            call: ToolCallOut {
                id: format!("call_{}_{}", self.req_id, index),
                name,
                arguments,
            },
        })
    }

    fn make_tool_call(&mut self, raw: &str) -> Option<Piece> {
        let stripped = raw.trim().trim_start_matches("```json").trim_end_matches("```").trim();
        let value: Value = serde_json::from_str(stripped).ok()?;
        self.make_tool_call_value(&value)
    }
}

fn emit_content(text: &str, out: &mut Vec<Piece>) {
    if !text.is_empty() {
        out.push(Piece::Content(text.to_string()));
    }
}

fn emit_reasoning(text: &str, out: &mut Vec<Piece>) {
    if !text.is_empty() {
        out.push(Piece::Reasoning(text.to_string()));
    }
}

fn find_earliest<'a>(buf: &str, tags: &'a [&'a str]) -> Option<(usize, &'a str)> {
    tags.iter()
        .filter_map(|tag| buf.find(tag).map(|idx| (idx, *tag)))
        .min_by_key(|(idx, tag)| (*idx, std::cmp::Reverse(tag.len())))
}

fn longest_tag_prefix_suffix(buf: &str, tags: &[&str]) -> usize {
    let bytes = buf.as_bytes();
    let mut best = 0;
    for tag in tags {
        let tb = tag.as_bytes();
        let max = tb.len().saturating_sub(1).min(bytes.len());
        for k in (1..=max).rev() {
            if bytes.ends_with(&tb[..k]) {
                best = best.max(k);
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(parser: &mut QwenResponseParser, chunks: &[&str]) -> Vec<Piece> {
        let mut out = Vec::new();
        for chunk in chunks {
            out.extend(parser.push(chunk));
        }
        out.extend(parser.finish());
        out
    }

    #[test]
    fn splits_reasoning_content_and_tool_call_across_chunks() {
        let mut p = QwenResponseParser::new(7);
        let pieces = collect(
            &mut p,
            &[
                "<thi",
                "nk>\nneed weather\n</thi",
                "nk>\n\nLet me check ",
                "<tool_c",
                "all>\n{\"name\":\"get_weather\",",
                "\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
            ],
        );
        let reasoning: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "\nneed weather\n");
        assert_eq!(content.trim(), "Let me check");
        let calls: Vec<_> = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::ToolCall { index, call } => Some((*index, call.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1.name, "get_weather");
        assert_eq!(calls[0].1.arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn initial_think_parses_reasoning_before_close_tag() {
        let mut p = QwenResponseParser::with_initial_think(3, true);
        let pieces = collect(&mut p, &["step one\n", "step two\n</think>\n\nanswer"]);
        let reasoning: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "step one\nstep two\n");
        assert_eq!(content.trim(), "answer");
    }

    #[test]
    fn drops_no_function_calls_artifact_across_chunks() {
        let mut p = QwenResponseParser::new(9);
        let pieces = collect(
            &mut p,
            &[
                "\n\nAnswer text\n\n<function-",
                "call>\nNo function calls needed\n</function-",
                "call>",
            ],
        );
        let content: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "\n\nAnswer text\n\n");
        assert!(!pieces.iter().any(|p| matches!(p, Piece::ToolCall { .. })));
    }

    #[test]
    fn parses_function_call_json_as_tool_call() {
        let mut p = QwenResponseParser::new(10);
        let pieces = collect(
            &mut p,
            &["<function-call>{\"name\":\"calc\",\"arguments\":{\"x\":1}}</function-call>"],
        );
        let calls: Vec<_> = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::ToolCall { call, .. } => Some(call.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "calc");
        assert_eq!(calls[0].arguments, "{\"x\":1}");
    }

    #[test]
    fn plain_text_is_content() {
        let mut p = QwenResponseParser::new(1);
        let pieces = collect(&mut p, &["hello ", "<world"]);
        let text: String = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "hello <world");
    }
}
