use std::convert::Infallible;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::middleware::{self, Next};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

use finfer_log::{log_debug, log_error, log_info, log_warn};
use finfer_tokenizer::{StreamConfig, StreamDetokenizer, VocabTable};

use crate::chat::{render_qwen3_chat_with_template, ChatMessage};
use crate::ipc::{EngineIpcClient, PromptUsage, TokenOutput, TokenizerClient};
use crate::response::{Piece, QwenResponseParser, ToolCallOut};

const CHAT_UI: &str = include_str!("../assets/chat_ui.html");

pub struct AppState {
    pub model_name: String,
    pub vocab: VocabTable,
    pub eos_token_id: i32,
    pub tokenizer: Arc<TokenizerClient>,
    pub engine: Arc<EngineIpcClient>,
    pub id_seq: AtomicU64,
    pub context_length: usize,
    pub thinking_template: bool,
    pub tools_python: String,
    pub tools_script: String,
    pub api_key: String,
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_name: String,
        eos_token_id: Option<i32>,
        tokenizer: Arc<TokenizerClient>,
        engine: Arc<EngineIpcClient>,
        context_length: usize,
        thinking_template: bool,
        tools_python: String,
        tools_script: String,
        api_key: String,
    ) -> Arc<Self> {
        let vocab = tokenizer.vocab().clone();
        let eos = eos_token_id.unwrap_or(vocab.eos_token_id);
        Arc::new(Self {
            model_name,
            vocab,
            eos_token_id: eos,
            tokenizer,
            engine,
            id_seq: AtomicU64::new(1),
            context_length,
            thinking_template,
            tools_python,
            tools_script,
            api_key,
        })
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/tools/web_search", post(tool_web_search))
        .route("/v1/tools/arxiv_search", post(tool_arxiv_search))
        .route("/v1/tools/fetch_url", post(tool_fetch_url))
        .layer(middleware::from_fn_with_state(state.clone(), require_api_key));
    Router::new()
        .route("/", get(chat_ui))
        .route("/chat", get(chat_ui))
        .route("/health", get(health))
        .merge(protected)
        .with_state(state)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn require_api_key(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if state.api_key.is_empty() {
        return next.run(req).await;
    }
    let bearer = req
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")));
    let provided = bearer.or_else(|| {
        req.headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
    });
    let authorized = provided
        .map(|key| constant_time_eq(key.as_bytes(), state.api_key.as_bytes()))
        .unwrap_or(false);
    if authorized {
        return next.run(req).await;
    }
    log_warn!("rejected request: missing/invalid API key path={}", req.uri().path());
    err_response(
        StatusCode::UNAUTHORIZED,
        "missing or invalid API key (use Authorization: Bearer <key> or X-API-Key)",
    )
}

async fn chat_ui() -> Html<&'static str> {
    Html(CHAT_UI)
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "context_length": state.context_length,
            "max_model_len": state.context_length,
            "thinking_template": state.thinking_template
        }]
    }))
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, prompt_usage: Option<PromptUsage>) -> Value {
    let mut usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    });
    if let Some(details) = prompt_usage {
        usage["prompt_tokens_details"] = json!({ "cached_tokens": details.cached_tokens });
    }
    usage
}

#[derive(Debug, Deserialize)]
struct StopSpec {
    #[serde(default)]
    stop: Value,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<i32>,
    #[serde(default)]
    max_completion_tokens: Option<i32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(flatten)]
    stop_spec: StopSpec,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    tools: Option<Vec<Box<RawValue>>>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    prompt: Value,
    #[serde(default)]
    prompt_ids: Option<Vec<i32>>,
    #[serde(default)]
    max_tokens: Option<i32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(flatten)]
    stop_spec: StopSpec,
}

fn parse_stops(v: &Value) -> Vec<String> {
    match v {
        Value::String(s) if !s.is_empty() => vec![s.clone()],
        Value::Array(arr) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err_response(code: StatusCode, msg: &str) -> Response {
    (
        code,
        Json(json!({ "error": { "message": msg, "type": "invalid_request_error" } })),
    )
        .into_response()
}

struct AbortGuard {
    req_id: u64,
    active: bool,
    engine: Arc<EngineIpcClient>,
}

impl Drop for AbortGuard {
    fn drop(&mut self) {
        if self.active {
            self.engine.abort(self.req_id);
        }
    }
}

fn make_stream_cfg(eos_id: i32, ignore_eos: bool, stop_strings: Vec<String>) -> StreamConfig {
    let mut stop_token_ids = Vec::new();
    if !ignore_eos && eos_id >= 0 {
        stop_token_ids.push(eos_id);
    }
    StreamConfig {
        stop_token_ids,
        stop_strings,
        skip_special_tokens: true,
        include_stop_str: false,
    }
}

async fn collect_non_stream(
    req_id: u64,
    mut rx: mpsc::UnboundedReceiver<TokenOutput>,
    mut detok: StreamDetokenizer,
    engine: Arc<EngineIpcClient>,
    abort_on_stop_str: bool,
) -> (String, usize, &'static str, Option<PromptUsage>) {
    let mut guard = AbortGuard {
        req_id,
        active: true,
        engine: Arc::clone(&engine),
    };
    let collect_started = Instant::now();
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason: &'static str = "length";
    finfer_log::set_activity(
        file!(),
        line!(),
        format!("request {req_id}: waiting for first token (non-stream)"),
        true,
    );

    while let Some(tok) = rx.recv().await {
        finfer_log::set_activity(
            file!(),
            line!(),
            format!(
                "request {req_id}: non-stream streaming tokens={completion_tokens} finish={}",
                tok.finished
            ),
            true,
        );
        if tok.token_id >= 0 {
            completion_tokens += 1;
            let step = detok.step(req_id, tok.token_id);
            text.push_str(&step.delta);
            if step.stopped {
                finish_reason = "stop";
                if abort_on_stop_str && !tok.finished {
                    engine.abort(req_id);
                }
                break;
            }
        }
        if tok.finished {
            let tail = detok.finish(req_id);
            text.push_str(&tail.delta);
            finish_reason = if tok.reason == "length" {
                "length"
            } else {
                "stop"
            };
            break;
        }
    }
    let prompt_usage = engine.take_prompt_usage(req_id);
    guard.active = false;
    engine.finish_local(req_id);
    let elapsed_s = collect_started.elapsed().as_secs_f64();
    log_debug!(
        "non-stream finish: req_id={req_id} completion_tokens={completion_tokens} finish_reason={finish_reason} elapsed_ms={:.1} tps={:.1} chars={}",
        elapsed_s * 1000.0,
        if elapsed_s > 0.0 { completion_tokens as f64 / elapsed_s } else { 0.0 },
        text.chars().count()
    );
    finfer_log::clear_activity();
    (text, completion_tokens, finish_reason, prompt_usage)
}

struct SseStreamArgs {
    cmpl_id: String,
    created: u64,
    model_name: String,
    is_chat: bool,
    prompt_tokens: usize,
    include_usage: bool,
    req_id: u64,
    start_in_think: bool,
    request_started: Instant,
}

fn sse_stream_response(
    args: SseStreamArgs,
    mut rx: mpsc::UnboundedReceiver<TokenOutput>,
    mut detok: StreamDetokenizer,
    engine: Arc<EngineIpcClient>,
) -> Response {
    let SseStreamArgs {
        cmpl_id,
        created,
        model_name,
        is_chat,
        prompt_tokens,
        include_usage,
        req_id,
        start_in_think,
        request_started,
    } = args;
    let stream = async_stream_channel(move |tx| async move {
        let mut guard = AbortGuard {
            req_id,
            active: true,
            engine: Arc::clone(&engine),
        };
        let mut completion_tokens = 0usize;
        let mut finish_reason: &'static str = "length";
        let mut parser = QwenResponseParser::with_initial_think(req_id, start_in_think);
        let mut had_tool_calls = false;
        let mut first_token_logged = false;
        let mut first_token_ms: Option<f64> = None;
        log_debug!(
            "stream start: req_id={req_id} prompt_tokens={prompt_tokens} include_usage={include_usage} chat={is_chat}"
        );
        finfer_log::set_activity(
            file!(),
            line!(),
            format!("request {req_id}: waiting for first token"),
            true,
        );
        let object = if is_chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };

        while let Some(tok) = rx.recv().await {
            let mut text_delta = String::new();
            let mut pieces: Vec<Piece> = Vec::new();
            let mut finished_now = false;

            if tok.token_id >= 0 {
                completion_tokens += 1;
                let step = detok.step(req_id, tok.token_id);
                if is_chat {
                    pieces.extend(parser.push(&step.delta));
                } else {
                    text_delta.push_str(&step.delta);
                }
                if step.stopped {
                    finish_reason = "stop";
                    finished_now = true;
                    if !tok.finished {
                        engine.abort(req_id);
                    }
                }
            }
            if !finished_now && tok.finished {
                let tail = detok.finish(req_id);
                if is_chat {
                    pieces.extend(parser.push(&tail.delta));
                    pieces.extend(parser.finish());
                } else {
                    text_delta.push_str(&tail.delta);
                }
                finish_reason = if tok.reason == "length" {
                    "length"
                } else {
                    "stop"
                };
                finished_now = true;
            } else if finished_now && is_chat {
                pieces.extend(parser.finish());
            }

            if tok.token_id >= 0 && !first_token_logged {
                first_token_logged = true;
                first_token_ms = Some(request_started.elapsed().as_secs_f64() * 1000.0);
                log_debug!(
                    "first token: req_id={req_id} ttft_ms={:.1}",
                    first_token_ms.unwrap_or(0.0)
                );
            }
            finfer_log::set_activity(
                file!(),
                line!(),
                format!(
                    "request {req_id}: streaming tokens={completion_tokens} finish={finished_now}"
                ),
                true,
            );

            if is_chat {
                for piece in pieces {
                    let delta = match piece {
                        Piece::Reasoning(text) => json!({ "reasoning_content": text }),
                        Piece::Content(text) => json!({ "content": text }),
                        Piece::ToolCall { index, call } => {
                            had_tool_calls = true;
                            json!({
                                "tool_calls": [{
                                    "index": index,
                                    "id": call.id,
                                    "type": "function",
                                    "function": {
                                        "name": call.name,
                                        "arguments": call.arguments
                                    }
                                }]
                            })
                        }
                    };
                    let chunk = json!({
                        "id": cmpl_id,
                        "object": object,
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": Value::Null
                        }]
                    });
                    if tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                        log_warn!("stream client disconnected: req_id={req_id}");
                        finfer_log::clear_activity();
                        return;
                    }
                }
            } else if !text_delta.is_empty() {
                let chunk = json!({
                    "id": cmpl_id,
                    "object": object,
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "text": text_delta,
                        "finish_reason": Value::Null
                    }]
                });
                if tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                    log_warn!("stream client disconnected: req_id={req_id}");
                    finfer_log::clear_activity();
                    return;
                }
            }

            if finished_now {
                if is_chat && had_tool_calls {
                    finish_reason = "tool_calls";
                }
                break;
            }
        }

        let prompt_usage = engine.take_prompt_usage(req_id);
        let cached_tokens = prompt_usage
            .as_ref()
            .map(|u| u.cached_tokens)
            .unwrap_or(0);
        guard.active = false;
        engine.finish_local(req_id);
        let elapsed_s = request_started.elapsed().as_secs_f64();
        let kind = if is_chat { "chat" } else { "completion" };
        let ttft = first_token_ms
            .map(|v| format!("{v:.0}ms"))
            .unwrap_or_else(|| "n/a".to_string());
        log_info!(
            "{kind} done: req={req_id} prompt={prompt_tokens} gen={completion_tokens} finish={finish_reason} ttft={ttft} tps={:.1} cached={cached_tokens}/{prompt_tokens} wall={:.2}s",
            if elapsed_s > 0.0 { completion_tokens as f64 / elapsed_s } else { 0.0 },
            elapsed_s
        );
        finfer_log::clear_activity();

        let final_chunk = if is_chat {
            json!({
                "id": cmpl_id,
                "object": object,
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason
                }]
            })
        } else {
            json!({
                "id": cmpl_id,
                "object": object,
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": "",
                    "finish_reason": finish_reason
                }]
            })
        };
        if tx
            .send(Ok(Event::default().data(final_chunk.to_string())))
            .await
            .is_err()
        {
            log_warn!("stream client disconnected before final chunk: req_id={req_id}");
            return;
        }

        if include_usage {
            let usage_chunk = json!({
                "id": cmpl_id,
                "object": object,
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": usage_json(prompt_tokens, completion_tokens, prompt_usage)
            });
            if tx
                .send(Ok(Event::default().data(usage_chunk.to_string())))
                .await
                .is_err()
            {
                log_warn!("stream client disconnected before usage chunk: req_id={req_id}");
                return;
            }
        }

        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn collect_chat_non_stream(
    req_id: u64,
    mut rx: mpsc::UnboundedReceiver<TokenOutput>,
    mut detok: StreamDetokenizer,
    engine: Arc<EngineIpcClient>,
    abort_on_stop_str: bool,
) -> (String, String, Vec<ToolCallOut>, usize, &'static str, Option<PromptUsage>) {
    let mut guard = AbortGuard {
        req_id,
        active: true,
        engine: Arc::clone(&engine),
    };
    let mut parser = QwenResponseParser::new(req_id);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ToolCallOut> = Vec::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason: &'static str = "length";
    let collect_started = Instant::now();
    finfer_log::set_activity(
        file!(),
        line!(),
        format!("request {req_id}: waiting for first token (chat non-stream)"),
        true,
    );

    let apply = |pieces: Vec<Piece>, content: &mut String, reasoning: &mut String, tool_calls: &mut Vec<ToolCallOut>| {
        for piece in pieces {
            match piece {
                Piece::Reasoning(text) => reasoning.push_str(&text),
                Piece::Content(text) => content.push_str(&text),
                Piece::ToolCall { call, .. } => tool_calls.push(call),
            }
        }
    };

    while let Some(tok) = rx.recv().await {
        finfer_log::set_activity(
            file!(),
            line!(),
            format!(
                "request {req_id}: chat non-stream tokens={completion_tokens} finish={}",
                tok.finished
            ),
            true,
        );
        let mut pieces = Vec::new();
        let mut finished_now = false;
        if tok.token_id >= 0 {
            completion_tokens += 1;
            let step = detok.step(req_id, tok.token_id);
            pieces.extend(parser.push(&step.delta));
            if step.stopped {
                finish_reason = "stop";
                finished_now = true;
                if abort_on_stop_str && !tok.finished {
                    engine.abort(req_id);
                }
            }
        }
        if !finished_now && tok.finished {
            let tail = detok.finish(req_id);
            pieces.extend(parser.push(&tail.delta));
            pieces.extend(parser.finish());
            finish_reason = if tok.reason == "length" {
                "length"
            } else {
                "stop"
            };
            finished_now = true;
        } else if finished_now {
            pieces.extend(parser.finish());
        }
        apply(pieces, &mut content, &mut reasoning, &mut tool_calls);
        if finished_now {
            break;
        }
    }
    let prompt_usage = engine.take_prompt_usage(req_id);
    guard.active = false;
    engine.finish_local(req_id);
    if !tool_calls.is_empty() {
        finish_reason = "tool_calls";
    }
    let elapsed_s = collect_started.elapsed().as_secs_f64();
    log_debug!(
        "chat non-stream finish: req_id={req_id} completion_tokens={completion_tokens} finish_reason={finish_reason} elapsed_ms={:.1} tps={:.1} content_chars={} reasoning_chars={} tool_calls={}",
        elapsed_s * 1000.0,
        if elapsed_s > 0.0 { completion_tokens as f64 / elapsed_s } else { 0.0 },
        content.chars().count(),
        reasoning.chars().count(),
        tool_calls.len()
    );
    finfer_log::clear_activity();
    (content, reasoning, tool_calls, completion_tokens, finish_reason, prompt_usage)
}

fn async_stream_channel<F, Fut>(
    f: F,
) -> tokio_stream::wrappers::ReceiverStream<Result<Event, Infallible>>
where
    F: FnOnce(mpsc::Sender<Result<Event, Infallible>>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(f(tx));
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

async fn run_tool_helper(state: Arc<AppState>, action: &str, body: Value) -> Response {
    if state.tools_python.is_empty() || state.tools_script.is_empty() {
        return err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "web tools are not configured (missing --tools-python/--tools-script)",
        );
    }
    let tool_started = Instant::now();
    let body_chars = body.to_string().chars().count();
    log_debug!("tool start: action={action} request_chars={body_chars}");
    finfer_log::set_activity(
        file!(),
        line!(),
        format!("tool {action} running"),
        true,
    );
    let mut cmd = tokio::process::Command::new(&state.tools_python);
    cmd.arg(&state.tools_script)
        .arg(action)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            log_error!("tool helper spawn failed action={action}: {err}");
            finfer_log::clear_activity();
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to start tool helper: {err}"),
            );
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(err) = stdin.write_all(body.to_string().as_bytes()).await {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to write tool request: {err}"),
            );
        }
    }
    let output = match tokio::time::timeout(
        std::time::Duration::from_secs(45),
        child.wait_with_output(),
    )
    .await
    {
        Ok(Ok(output)) => output,
        Ok(Err(err)) => {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("tool helper failed: {err}"),
            );
        }
        Err(_) => {
            log_warn!(
                "tool timeout action={action} elapsed_ms={:.1}",
                tool_started.elapsed().as_secs_f64() * 1000.0
            );
            finfer_log::clear_activity();
            return err_response(StatusCode::GATEWAY_TIMEOUT, "tool helper timed out");
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    match serde_json::from_str::<Value>(stdout.trim()) {
        Ok(value) => {
            if let Some(err) = value.get("error").and_then(Value::as_str) {
                return err_response(StatusCode::BAD_REQUEST, err);
            }
            if !output.status.success() {
                log_error!("tool helper exited with error action={action}");
                finfer_log::clear_activity();
                return err_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "tool helper exited with an error",
                );
            }
            log_debug!(
                "tool done: action={action} elapsed_ms={:.1}",
                tool_started.elapsed().as_secs_f64() * 1000.0
            );
            finfer_log::clear_activity();
            Json(value).into_response()
        }
        Err(_) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("invalid tool helper output: {stderr}"),
            )
        }
    }
}

async fn tool_web_search(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    run_tool_helper(state, "web_search", body).await
}

async fn tool_arxiv_search(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    run_tool_helper(state, "arxiv_search", body).await
}

async fn tool_fetch_url(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    run_tool_helper(state, "fetch_url", body).await
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "messages must not be empty");
    }
    let request_started = Instant::now();
    log_debug!(
        "chat request received: messages={} tools={} stream={:?} max_tokens={:?} temperature={:?}",
        req.messages.len(),
        req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
        req.stream,
        req.max_tokens.or(req.max_completion_tokens),
        req.temperature
    );
    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .or(req.enable_thinking)
        .or_else(|| {
            req.reasoning_effort
                .as_deref()
                .map(|r| !matches!(r, "off" | "none" | ""))
        });
    let thinking_template = state.thinking_template;
    let rendered = render_qwen3_chat_with_template(
        &req.messages,
        enable_thinking,
        req.tools.as_deref(),
        thinking_template,
    );
    let start_in_think = thinking_template && enable_thinking != Some(false);
    let tokenize_started = Instant::now();
    let prompt_ids = match state.tokenizer.tokenize(&rendered).await {
        Ok(ids) => ids,
        Err(e) => {
            log_error!("chat tokenize failed: {e}");
            return err_response(StatusCode::INTERNAL_SERVER_ERROR, &e);
        }
    };
    log_debug!(
        "chat tokenized: prompt_chars={} prompt_tokens={} elapsed_ms={:.1} thinking_template={} start_in_think={}",
        rendered.chars().count(),
        prompt_ids.len(),
        tokenize_started.elapsed().as_secs_f64() * 1000.0,
        thinking_template,
        start_in_think
    );

    let max_tokens = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(256)
        .max(1);
    let temperature = req.temperature.unwrap_or(0.0).max(0.0);
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let stops = parse_stops(&req.stop_spec.stop);
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (req_id, rx) = match state.engine.submit(
        0,
        max_tokens,
        temperature,
        ignore_eos,
        &prompt_ids,
        &rendered,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            log_error!("chat submit failed: {e}");
            return err_response(StatusCode::SERVICE_UNAVAILABLE, &e);
        }
    };
    log_debug!(
        "chat submitted: req_id={req_id} prompt_tokens={} max_tokens={max_tokens} temperature={temperature} ignore_eos={ignore_eos} stream={stream}",
        prompt_ids.len()
    );

    let mut detok = StreamDetokenizer::new(state.vocab.clone());
    detok.add_request(
        req_id,
        make_stream_cfg(state.eos_token_id, ignore_eos, stops),
    );

    let cmpl_num = state.id_seq.fetch_add(1, Ordering::Relaxed);
    let cmpl_id = format!("chatcmpl-{cmpl_num}");
    let created = unix_ts();
    let prompt_tokens = prompt_ids.len();

    if stream {
        return sse_stream_response(
            SseStreamArgs {
                cmpl_id,
                created,
                model_name: state.model_name.clone(),
                is_chat: true,
                prompt_tokens,
                include_usage,
                req_id,
                start_in_think,
                request_started,
            },
            rx,
            detok,
            Arc::clone(&state.engine),
        );
    }

    let collect_started = Instant::now();
    let (content, reasoning, tool_calls, completion_tokens, finish_reason, prompt_usage) =
        collect_chat_non_stream(req_id, rx, detok, Arc::clone(&state.engine), true).await;
    let elapsed_s = request_started.elapsed().as_secs_f64();
    let cached = prompt_usage.as_ref().map(|u| u.cached_tokens).unwrap_or(0);
    log_info!(
        "chat done: req={req_id} prompt={} gen={completion_tokens} finish={finish_reason} tps={:.1} cached={cached}/{} wall={:.2}s",
        prompt_ids.len(),
        if elapsed_s > 0.0 { completion_tokens as f64 / elapsed_s } else { 0.0 },
        prompt_ids.len(),
        elapsed_s
    );
    let _ = collect_started;
    let mut message = json!({ "role": "assistant", "content": content });
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(
            tool_calls
                .iter()
                .map(|call| {
                    json!({
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments
                        }
                    })
                })
                .collect(),
        );
    }
    Json(json!({
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": state.model_name,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": usage_json(prompt_tokens, completion_tokens, prompt_usage)
    }))
    .into_response()
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let request_started = Instant::now();
    log_debug!(
        "completion request received: prompt_ids={} prompt_type={} stream={:?} max_tokens={:?}",
        req.prompt_ids.as_ref().map(|v| v.len()).unwrap_or(0),
        if req.prompt_ids.is_some() { "ids" } else { "prompt" },
        req.stream,
        req.max_tokens
    );
    let (prompt_ids, rendered): (Vec<i32>, String) = if let Some(ids) = req.prompt_ids {
        (ids, String::new())
    } else {
        match &req.prompt {
            Value::String(s) => match state.tokenizer.tokenize(s).await {
                Ok(ids) => (ids, s.clone()),
                Err(e) => {
                    log_error!("completion tokenize failed: {e}");
                    return err_response(StatusCode::INTERNAL_SERVER_ERROR, &e);
                }
            },
            Value::Array(arr) => {
                let mut ids = Vec::with_capacity(arr.len());
                for item in arr {
                    match item.as_i64() {
                        Some(v) => ids.push(v as i32),
                        None => {
                            return err_response(
                                StatusCode::BAD_REQUEST,
                                "prompt integer array contains non-integer",
                            )
                        }
                    }
                }
                (ids, String::new())
            }
            _ => {
                return err_response(
                    StatusCode::BAD_REQUEST,
                    "prompt must be string or token integer array",
                )
            }
        }
    };

    if prompt_ids.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "prompt must not be empty");
    }

    let max_tokens = req.max_tokens.unwrap_or(256).max(1);
    let temperature = req.temperature.unwrap_or(0.0).max(0.0);
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let stops = parse_stops(&req.stop_spec.stop);
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (req_id, rx) = match state.engine.submit(
        0,
        max_tokens,
        temperature,
        ignore_eos,
        &prompt_ids,
        &rendered,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            log_error!("completion submit failed: {e}");
            return err_response(StatusCode::SERVICE_UNAVAILABLE, &e);
        }
    };
    log_debug!(
        "completion submitted: req_id={req_id} prompt_tokens={} max_tokens={max_tokens} temperature={temperature} stream={stream}",
        prompt_ids.len()
    );

    let mut detok = StreamDetokenizer::new(state.vocab.clone());
    detok.add_request(
        req_id,
        make_stream_cfg(state.eos_token_id, ignore_eos, stops),
    );

    let cmpl_num = state.id_seq.fetch_add(1, Ordering::Relaxed);
    let cmpl_id = format!("cmpl-{cmpl_num}");
    let created = unix_ts();
    let prompt_tokens = prompt_ids.len();

    if stream {
        return sse_stream_response(
            SseStreamArgs {
                cmpl_id,
                created,
                model_name: state.model_name.clone(),
                is_chat: false,
                prompt_tokens,
                include_usage,
                req_id,
                start_in_think: false,
                request_started,
            },
            rx,
            detok,
            Arc::clone(&state.engine),
        );
    }

    let (text, completion_tokens, finish_reason, prompt_usage) =
        collect_non_stream(req_id, rx, detok, Arc::clone(&state.engine), true).await;
    let elapsed_s = request_started.elapsed().as_secs_f64();
    let cached = prompt_usage.as_ref().map(|u| u.cached_tokens).unwrap_or(0);
    log_info!(
        "completion done: req={req_id} prompt={} gen={completion_tokens} finish={finish_reason} tps={:.1} cached={cached}/{} wall={:.2}s",
        prompt_ids.len(),
        if elapsed_s > 0.0 { completion_tokens as f64 / elapsed_s } else { 0.0 },
        prompt_ids.len(),
        elapsed_s
    );
    Json(json!({
        "id": cmpl_id,
        "object": "text_completion",
        "created": created,
        "model": state.model_name,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": finish_reason
        }],
        "usage": usage_json(prompt_tokens, completion_tokens, prompt_usage)
    }))
    .into_response()
}
