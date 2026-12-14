use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use finfer_tokenizer::{StreamConfig, StreamDetokenizer, VocabTable};

use crate::chat::{render_qwen3_chat, ChatMessage};
use crate::ipc::{EngineIpcClient, TokenOutput, TokenizerClient};

pub struct AppState {
    pub model_name: String,
    pub vocab: VocabTable,
    pub eos_token_id: i32,
    pub tokenizer: Arc<TokenizerClient>,
    pub engine: Arc<EngineIpcClient>,
    pub id_seq: AtomicU64,
}

impl AppState {
    pub fn new(
        model_name: String,
        eos_token_id: Option<i32>,
        tokenizer: Arc<TokenizerClient>,
        engine: Arc<EngineIpcClient>,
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
        })
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .with_state(state)
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{ "id": state.model_name, "object": "model" }]
    }))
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
) -> (String, usize, &'static str) {
    let mut guard = AbortGuard {
        req_id,
        active: true,
        engine: Arc::clone(&engine),
    };
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason: &'static str = "length";

    while let Some(tok) = rx.recv().await {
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
    guard.active = false;
    engine.finish_local(req_id);
    (text, completion_tokens, finish_reason)
}

struct SseStreamArgs {
    cmpl_id: String,
    created: u64,
    model_name: String,
    is_chat: bool,
    prompt_tokens: usize,
    include_usage: bool,
    req_id: u64,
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
    } = args;
    let stream = async_stream_channel(move |tx| async move {
        let mut guard = AbortGuard {
            req_id,
            active: true,
            engine: Arc::clone(&engine),
        };
        let mut completion_tokens = 0usize;
        let mut finish_reason: &'static str = "length";
        let object = if is_chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };

        while let Some(tok) = rx.recv().await {
            let mut emit_delta = String::new();
            let mut finished_now = false;

            if tok.token_id >= 0 {
                completion_tokens += 1;
                let step = detok.step(req_id, tok.token_id);
                emit_delta.push_str(&step.delta);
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
                emit_delta.push_str(&tail.delta);
                finish_reason = if tok.reason == "length" {
                    "length"
                } else {
                    "stop"
                };
                finished_now = true;
            }

            if !emit_delta.is_empty() {
                let chunk = if is_chat {
                    json!({
                        "id": cmpl_id,
                        "object": object,
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": emit_delta },
                            "finish_reason": Value::Null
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
                            "text": emit_delta,
                            "finish_reason": Value::Null
                        }]
                    })
                };
                if tx
                    .send(Ok(Event::default().data(chunk.to_string())))
                    .await
                    .is_err()
                {
                    return;
                }
            }

            if finished_now {
                break;
            }
        }

        guard.active = false;
        engine.finish_local(req_id);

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
            return;
        }

        if include_usage {
            let usage_chunk = json!({
                "id": cmpl_id,
                "object": object,
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            });
            if tx
                .send(Ok(Event::default().data(usage_chunk.to_string())))
                .await
                .is_err()
            {
                return;
            }
        }

        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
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

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "messages must not be empty");
    }
    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking);
    let rendered = render_qwen3_chat(&req.messages, enable_thinking);
    let prompt_ids = match state.tokenizer.tokenize(&rendered).await {
        Ok(ids) => ids,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, &e),
    };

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
        Err(e) => return err_response(StatusCode::SERVICE_UNAVAILABLE, &e),
    };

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
            },
            rx,
            detok,
            Arc::clone(&state.engine),
        );
    }

    let (content, completion_tokens, finish_reason) =
        collect_non_stream(req_id, rx, detok, Arc::clone(&state.engine), true).await;
    Json(json!({
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": state.model_name,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    }))
    .into_response()
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let (prompt_ids, rendered): (Vec<i32>, String) = if let Some(ids) = req.prompt_ids {
        (ids, String::new())
    } else {
        match &req.prompt {
            Value::String(s) => match state.tokenizer.tokenize(s).await {
                Ok(ids) => (ids, s.clone()),
                Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, &e),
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
        Err(e) => return err_response(StatusCode::SERVICE_UNAVAILABLE, &e),
    };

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
            },
            rx,
            detok,
            Arc::clone(&state.engine),
        );
    }

    let (text, completion_tokens, finish_reason) =
        collect_non_stream(req_id, rx, detok, Arc::clone(&state.engine), true).await;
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
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    }))
    .into_response()
}
