use std::collections::HashMap;
use std::io::{self, ErrorKind};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, BufWriter};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::{mpsc, oneshot};

use finfer_tokenizer::wire::{
    decode_error, decode_tokens, decode_vocab, encode_tokenize, read_frame, write_frame, Endpoint,
    MsgType, MAX_FRAME_BYTES,
};
use finfer_tokenizer::VocabTable;

type BoxReader = Pin<Box<dyn AsyncRead + Send + Unpin>>;
type BoxWriter = Pin<Box<dyn AsyncWrite + Send + Unpin>>;

async fn connect_raw(ep: &Endpoint) -> io::Result<(BoxReader, BoxWriter)> {
    match ep {
        Endpoint::Unix(path) => {
            let stream = UnixStream::connect(path).await?;
            let (r, w) = stream.into_split();
            Ok((Box::pin(r), Box::pin(w)))
        }
        Endpoint::Tcp(addr) => {
            let stream = TcpStream::connect(addr).await?;
            let _ = stream.set_nodelay(true);
            let (r, w) = stream.into_split();
            Ok((Box::pin(r), Box::pin(w)))
        }
    }
}

pub async fn connect_with_retry(
    ep: &Endpoint,
    timeout: Duration,
) -> io::Result<(BoxReader, BoxWriter)> {
    let deadline = Instant::now() + timeout;
    loop {
        match connect_raw(ep).await {
            Ok(pair) => return Ok(pair),
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(e);
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

// ============================================================================
// Tokenizer IPC Client (speaks finfer-tokenizer binary wire protocol)
// ============================================================================

type PendingTokenize = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Vec<i32>, String>>>>>;

pub struct TokenizerClient {
    vocab: VocabTable,
    next_req_id: AtomicU64,
    pending: PendingTokenize,
    tx: mpsc::UnboundedSender<Vec<u8>>,
}

impl TokenizerClient {
    pub async fn connect(ep: &Endpoint, timeout: Duration) -> Result<Self, String> {
        let (r, w) = connect_with_retry(ep, timeout)
            .await
            .map_err(|e| format!("failed to connect tokenizer at {ep:?}: {e}"))?;
        let mut reader = BufReader::new(r);
        let mut writer = BufWriter::new(w);

        write_frame(&mut writer, MsgType::GetVocab, &[])
            .await
            .map_err(|e| format!("GetVocab write failed: {e}"))?;
        let vocab = match read_frame(&mut reader).await {
            Ok(Some((MsgType::Vocab, payload))) => {
                decode_vocab(&payload).map_err(|e| format!("Vocab decode failed: {e}"))?
            }
            Ok(Some((MsgType::Error, payload))) => {
                let (_, msg) = decode_error(&payload).unwrap_or((0, "unknown error".into()));
                return Err(format!("tokenizer GetVocab error: {msg}"));
            }
            Ok(other) => return Err(format!("unexpected GetVocab response: {other:?}")),
            Err(e) => return Err(format!("GetVocab read failed: {e}")),
        };

        let pending: PendingTokenize = Arc::new(Mutex::new(HashMap::new()));
        let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();

        tokio::spawn(async move {
            while let Some(frame) = rx.recv().await {
                if writer.write_all(&frame).await.is_err() || writer.flush().await.is_err() {
                    break;
                }
            }
        });

        let pending_reader = Arc::clone(&pending);
        tokio::spawn(async move {
            loop {
                match read_frame(&mut reader).await {
                    Ok(Some((MsgType::Tokens, payload))) => {
                        if let Ok((req_id, ids)) = decode_tokens(&payload) {
                            if let Some(waiter) = pending_reader.lock().unwrap().remove(&req_id) {
                                let _ = waiter.send(Ok(ids));
                            }
                        }
                    }
                    Ok(Some((MsgType::Error, payload))) => {
                        if let Ok((req_id, msg)) = decode_error(&payload) {
                            if let Some(waiter) = pending_reader.lock().unwrap().remove(&req_id) {
                                let _ = waiter.send(Err(msg));
                            }
                        }
                    }
                    _ => break,
                }
            }
            let mut map = pending_reader.lock().unwrap();
            for (_, waiter) in map.drain() {
                let _ = waiter.send(Err("tokenizer connection closed".to_string()));
            }
        });

        Ok(Self {
            vocab,
            next_req_id: AtomicU64::new(1),
            pending,
            tx,
        })
    }

    pub fn vocab(&self) -> &VocabTable {
        &self.vocab
    }

    pub async fn tokenize(&self, text: &str) -> Result<Vec<i32>, String> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let payload = encode_tokenize(req_id, text);
        let total_len = u32::try_from(payload.len() + 1)
            .map_err(|_| "tokenize payload too large".to_string())?;
        let mut frame = Vec::with_capacity(5 + payload.len());
        frame.extend_from_slice(&total_len.to_le_bytes());
        frame.push(MsgType::Tokenize as u8);
        frame.extend_from_slice(&payload);

        let (resp_tx, resp_rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(req_id, resp_tx);
        if self.tx.send(frame).is_err() {
            self.pending.lock().unwrap().remove(&req_id);
            return Err("tokenizer writer closed".to_string());
        }
        resp_rx
            .await
            .map_err(|_| "tokenizer waiter dropped".to_string())?
    }
}

// ============================================================================
// Engine IPC Client (speaks miniinfer_ipc_worker.py AF_UNIX / TCP protocol)
// ============================================================================

const ENGINE_MSG_GENERATE: u8 = 1;
const ENGINE_MSG_ABORT: u8 = 2;
const ENGINE_MSG_TOKEN_OUTPUT: u8 = 3;
const ENGINE_MSG_REQUEST_USAGE: u8 = 4;

#[derive(Debug, Clone, Copy, Default)]
pub struct PromptUsage {
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct TokenOutput {
    pub req_id: u64,
    pub token_id: i32,
    pub finished: bool,
    pub reason: String,
}

type ActiveEngineRequests = Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<TokenOutput>>>>;
type PromptUsageMap = Arc<Mutex<HashMap<u64, PromptUsage>>>;

pub struct EngineIpcClient {
    next_req_id: AtomicU64,
    active: ActiveEngineRequests,
    usage: PromptUsageMap,
    tx: mpsc::UnboundedSender<Vec<u8>>,
}

impl EngineIpcClient {
    pub async fn connect(ep: &Endpoint, timeout: Duration) -> Result<Self, String> {
        let (r, w) = connect_with_retry(ep, timeout)
            .await
            .map_err(|e| format!("failed to connect engine IPC at {ep:?}: {e}"))?;
        let mut reader = BufReader::new(r);
        let mut writer = BufWriter::new(w);

        let active: ActiveEngineRequests = Arc::new(Mutex::new(HashMap::new()));
        let usage: PromptUsageMap = Arc::new(Mutex::new(HashMap::new()));
        let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();

        tokio::spawn(async move {
            while let Some(frame) = rx.recv().await {
                if writer.write_all(&frame).await.is_err() || writer.flush().await.is_err() {
                    break;
                }
            }
        });

        let active_reader = Arc::clone(&active);
        let usage_reader = Arc::clone(&usage);
        tokio::spawn(async move {
            while let Ok(Some((msg_type, payload))) = read_engine_frame(&mut reader).await {
                if msg_type == ENGINE_MSG_TOKEN_OUTPUT {
                    if let Some(out) = decode_engine_token_output(&payload) {
                        let req_id = out.req_id;
                        let finished = out.finished;
                        let mut map = active_reader.lock().unwrap();
                        if let Some(sender) = map.get(&req_id) {
                            let _ = sender.send(out);
                        }
                        if finished {
                            map.remove(&req_id);
                        }
                    }
                } else if msg_type == ENGINE_MSG_REQUEST_USAGE {
                    if let Some((req_id, prompt_usage)) = decode_prompt_usage(&payload) {
                        usage_reader.lock().unwrap().insert(req_id, prompt_usage);
                    }
                }
            }
            active_reader.lock().unwrap().clear();
        });

        Ok(Self {
            next_req_id: AtomicU64::new(1),
            active,
            usage,
            tx,
        })
    }

    pub fn submit(
        &self,
        namespace_id: u64,
        max_tokens: i32,
        temperature: f32,
        ignore_eos: bool,
        prompt_token_ids: &[i32],
        rendered_prompt: &str,
    ) -> Result<(u64, mpsc::UnboundedReceiver<TokenOutput>), String> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let frame = encode_engine_generate(
            req_id,
            namespace_id,
            max_tokens,
            temperature,
            ignore_eos,
            prompt_token_ids,
            rendered_prompt,
        );
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        self.active.lock().unwrap().insert(req_id, out_tx);
        if self.tx.send(frame).is_err() {
            self.active.lock().unwrap().remove(&req_id);
            return Err("engine IPC writer closed".to_string());
        }
        Ok((req_id, out_rx))
    }

    pub fn abort(&self, req_id: u64) {
        self.active.lock().unwrap().remove(&req_id);
        let mut frame = Vec::with_capacity(13);
        frame.extend_from_slice(&9u32.to_le_bytes()); // 1 + 8 bytes
        frame.push(ENGINE_MSG_ABORT);
        frame.extend_from_slice(&req_id.to_le_bytes());
        let _ = self.tx.send(frame);
    }

    pub fn finish_local(&self, req_id: u64) {
        self.active.lock().unwrap().remove(&req_id);
        self.usage.lock().unwrap().remove(&req_id);
    }

    pub fn take_prompt_usage(&self, req_id: u64) -> Option<PromptUsage> {
        self.usage.lock().unwrap().remove(&req_id)
    }
}

fn encode_engine_generate(
    req_id: u64,
    namespace_id: u64,
    max_tokens: i32,
    temperature: f32,
    ignore_eos: bool,
    prompt_token_ids: &[i32],
    rendered_prompt: &str,
) -> Vec<u8> {
    let prompt_bytes = rendered_prompt.as_bytes();
    let body_len = 1 + 8 + 8 + 4 + 4 + 1 + 4 + prompt_token_ids.len() * 4 + 4 + prompt_bytes.len();
    let mut out = Vec::with_capacity(4 + body_len);
    out.extend_from_slice(&(body_len as u32).to_le_bytes());
    out.push(ENGINE_MSG_GENERATE);
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&namespace_id.to_le_bytes());
    out.extend_from_slice(&max_tokens.to_le_bytes());
    out.extend_from_slice(&temperature.to_le_bytes());
    out.push(if ignore_eos { 1 } else { 0 });
    out.extend_from_slice(&(prompt_token_ids.len() as u32).to_le_bytes());
    for &id in prompt_token_ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out.extend_from_slice(&(prompt_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(prompt_bytes);
    out
}

async fn read_engine_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let total_len = u32::from_le_bytes(len_buf);
    if total_len == 0 || total_len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("invalid engine IPC frame length: {total_len}"),
        ));
    }
    let mut msg_type = [0u8; 1];
    reader.read_exact(&mut msg_type).await?;
    let mut payload = vec![0u8; (total_len - 1) as usize];
    if !payload.is_empty() {
        reader.read_exact(&mut payload).await?;
    }
    Ok(Some((msg_type[0], payload)))
}

fn decode_prompt_usage(payload: &[u8]) -> Option<(u64, PromptUsage)> {
    if payload.len() < 16 {
        return None;
    }
    let req_id = u64::from_le_bytes(payload[0..8].try_into().ok()?);
    let prompt_tokens = u32::from_le_bytes(payload[8..12].try_into().ok()?);
    let cached_tokens = u32::from_le_bytes(payload[12..16].try_into().ok()?);
    Some((
        req_id,
        PromptUsage {
            prompt_tokens,
            cached_tokens,
        },
    ))
}

fn decode_engine_token_output(payload: &[u8]) -> Option<TokenOutput> {
    if payload.len() < 17 {
        return None;
    }
    let req_id = u64::from_le_bytes(payload[0..8].try_into().ok()?);
    let token_id = i32::from_le_bytes(payload[8..12].try_into().ok()?);
    let finished = payload[12] != 0;
    let reason_len = u32::from_le_bytes(payload[13..17].try_into().ok()?) as usize;
    if payload.len() < 17 + reason_len {
        return None;
    }
    let reason = String::from_utf8_lossy(&payload[17..17 + reason_len]).into_owned();
    Some(TokenOutput {
        req_id,
        token_id,
        finished,
        reason,
    })
}
