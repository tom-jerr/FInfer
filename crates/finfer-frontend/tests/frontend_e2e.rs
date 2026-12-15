use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::mpsc;

use finfer_frontend::ipc::{EngineIpcClient, TokenizerClient};
use finfer_frontend::server::{build_router, AppState};
use finfer_tokenizer::wire::{
    decode_tokenize, encode_tokens, encode_vocab, read_frame, write_frame, Endpoint, MsgType,
};

async fn spawn_mock_tokenizer_tcp() -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = format!("tcp://{}", listener.local_addr().unwrap());

    let zhong = "中".as_bytes().to_vec();
    // 0: "hi", 1: "!", 2: first 2 bytes of "中", 3: last 1 byte of "中", 4: "<|im_end|>" (EOS), 5: "END"
    // 6: "<thi", 7: "nk>plan", 8: "</think>answer ", 9: tool_call block
    let vocab_payload = encode_vocab(
        &[
            b"hi".to_vec(),
            b"!".to_vec(),
            zhong[..2].to_vec(),
            zhong[2..].to_vec(),
            b"<|im_end|>".to_vec(),
            b"END".to_vec(),
            b"<thi".to_vec(),
            b"nk>plan".to_vec(),
            b"</think>answer ".to_vec(),
            b"<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>".to_vec(),
        ],
        &[4],
        4,
    );

    let handle = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (r, w) = stream.into_split();
        let mut reader = BufReader::new(r);
        let mut writer = BufWriter::new(w);
        while let Ok(Some((msg_type, payload))) = read_frame(&mut reader).await {
            match msg_type {
                MsgType::GetVocab => {
                    write_frame(&mut writer, MsgType::Vocab, &vocab_payload)
                        .await
                        .unwrap();
                }
                MsgType::Tokenize => {
                    let (req_id, _text) = decode_tokenize(&payload).unwrap();
                    write_frame(
                        &mut writer,
                        MsgType::Tokens,
                        &encode_tokens(req_id, &[10, 11, 12]),
                    )
                    .await
                    .unwrap();
                }
                _ => {}
            }
        }
    });
    (addr, handle)
}

fn encode_engine_output(req_id: u64, token_id: i32, finished: bool, reason: &str) -> Vec<u8> {
    let rb = reason.as_bytes();
    let total_len = (1 + 8 + 4 + 1 + 4 + rb.len()) as u32;
    let mut out = Vec::with_capacity(4 + total_len as usize);
    out.extend_from_slice(&total_len.to_le_bytes());
    out.push(3); // MSG_TOKEN_OUTPUT
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&token_id.to_le_bytes());
    out.push(if finished { 1 } else { 0 });
    out.extend_from_slice(&(rb.len() as u32).to_le_bytes());
    out.extend_from_slice(rb);
    out
}

async fn read_raw_engine_frame(
    r: &mut BufReader<tokio::net::unix::OwnedReadHalf>,
) -> Option<(u8, Vec<u8>)> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).await.ok()?;
    let total_len = u32::from_le_bytes(len_buf) as usize;
    let mut tp = [0u8; 1];
    r.read_exact(&mut tp).await.ok()?;
    let mut payload = vec![0u8; total_len - 1];
    if !payload.is_empty() {
        r.read_exact(&mut payload).await.ok()?;
    }
    Some((tp[0], payload))
}

async fn spawn_mock_engine_unix(sock_path: &std::path::Path) -> mpsc::UnboundedReceiver<u64> {
    let _ = std::fs::remove_file(sock_path);
    let listener = UnixListener::bind(sock_path).unwrap();
    let (abort_tx, abort_rx) = mpsc::unbounded_channel();

    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r);
        while let Some((tp, payload)) = read_raw_engine_frame(&mut reader).await {
            if tp == 1 {
                // MSG_GENERATE
                let req_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let max_tokens = i32::from_le_bytes(payload[16..20].try_into().unwrap());
                let n_toks = u32::from_le_bytes(payload[25..29].try_into().unwrap()) as usize;
                let prompt_first = if n_toks > 0 {
                    i32::from_le_bytes(payload[29..33].try_into().unwrap())
                } else {
                    0
                };
                if max_tokens == 99 {
                    // Simulate slow stream so client disconnect triggers abort.
                    let _ = w
                        .write_all(&encode_engine_output(req_id, 0, false, ""))
                        .await;
                    let _ = w.flush().await;
                    continue;
                }
                let seq: Vec<i32> = if max_tokens == 55 {
                    // Reasoning + content + tool call, with tags split across tokens.
                    vec![6, 7, 8, 9, 4]
                } else if prompt_first == 777 {
                    // Split UTF-8 "中" + "END" stop string
                    vec![0, 2, 3, 5]
                } else {
                    // "hi" + split "中" + EOS
                    vec![0, 2, 3, 4]
                };
                for (i, &tok) in seq.iter().enumerate() {
                    let is_last = i + 1 == seq.len();
                    let frame = encode_engine_output(
                        req_id,
                        tok,
                        is_last,
                        if is_last { "stop" } else { "" },
                    );
                    let _ = w.write_all(&frame).await;
                    let _ = w.flush().await;
                }
            } else if tp == 2 {
                // MSG_ABORT
                let req_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let _ = abort_tx.send(req_id);
            }
        }
    });
    abort_rx
}

async fn http_post(port: u16, path: &str, body: &str) -> String {
    let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await.unwrap();
    String::from_utf8(buf).unwrap()
}

async fn http_get(port: u16, path: &str) -> String {
    let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await.unwrap();
    String::from_utf8(buf).unwrap()
}

#[tokio::test]
async fn frontend_handles_tcp_tokenizer_and_uds_engine_e2e() {
    let (tok_addr, _tok_task) = spawn_mock_tokenizer_tcp().await;
    let tmp_sock = std::env::temp_dir().join(format!(
        "finfer-fe-test-{}-{}.sock",
        std::process::id(),
        901
    ));
    let mut abort_rx = spawn_mock_engine_unix(&tmp_sock).await;

    let tok_client = TokenizerClient::connect(&Endpoint::parse(&tok_addr), Duration::from_secs(5))
        .await
        .unwrap();
    let eng_client =
        EngineIpcClient::connect(&Endpoint::Unix(tmp_sock.clone()), Duration::from_secs(5))
            .await
            .unwrap();

    let state = AppState::new(
        "test-qwen3".to_string(),
        None,
        Arc::new(tok_client),
        Arc::new(eng_client),
        8192,
        false,
        String::new(),
        String::new(),
        String::new(),
    );
    let app = build_router(state);
    let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = http_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(http_listener, app).await;
    });

    // 1. /health and /v1/models
    let h = http_get(port, "/health").await;
    assert!(h.contains("\"status\":\"ok\""), "bad health: {h}");
    let m = http_get(port, "/v1/models").await;
    assert!(m.contains("\"id\":\"test-qwen3\""), "bad models: {m}");
    assert!(m.contains("\"context_length\":8192"), "bad models: {m}");
    let ui = http_get(port, "/").await;
    assert!(ui.contains("FInfer Chat"), "bad ui: {ui}");
    let ui2 = http_get(port, "/chat").await;
    assert!(ui2.contains("FInfer Chat"), "bad ui: {ui2}");

    // 2. Non-streaming chat completion with split UTF-8 Chinese token
    let chat_resp = http_post(
        port,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
    )
    .await;
    assert!(
        chat_resp.contains("\"content\":\"hi中\""),
        "resp={chat_resp}"
    );
    assert!(
        chat_resp.contains("\"prompt_tokens\":3"),
        "resp={chat_resp}"
    );
    assert!(
        chat_resp.contains("\"completion_tokens\":4"),
        "resp={chat_resp}"
    );

    // 3. Streaming /v1/completions with integer prompt [777, 1], stop string "END", and usage
    let sse_resp = http_post(
        port,
        "/v1/completions",
        r#"{"prompt":[777,1],"max_tokens":16,"stop":"END","stream":true,"stream_options":{"include_usage":true}}"#,
    )
    .await;
    assert!(sse_resp.contains("data: "), "sse={sse_resp}");
    assert!(sse_resp.contains("\"text\":\"hi\""), "sse={sse_resp}");
    assert!(sse_resp.contains("\"text\":\"中\""), "sse={sse_resp}");
    assert!(
        !sse_resp.contains("\"text\":\"END\""),
        "stop string leaked: {sse_resp}"
    );
    assert!(
        sse_resp.contains("\"completion_tokens\":4"),
        "sse={sse_resp}"
    );
    assert!(sse_resp.contains("data: [DONE]"), "sse={sse_resp}");

    // 4. Mid-stream client disconnect sends MSG_ABORT to engine
    {
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let body = r#"{"prompt":"abort me","max_tokens":99,"stream":true}"#;
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).await.unwrap();
        let mut chunk = [0u8; 256];
        let _ = tokio::time::timeout(Duration::from_secs(2), s.read(&mut chunk)).await;
    }
    let aborted_id = tokio::time::timeout(Duration::from_secs(3), abort_rx.recv())
        .await
        .expect("timed out waiting for MSG_ABORT")
        .expect("abort channel closed");
    assert!(aborted_id >= 3);

    let _ = std::fs::remove_file(&tmp_sock);
}

#[tokio::test]
async fn frontend_streams_reasoning_and_tool_calls() {
    let (tok_addr, _tok_task) = spawn_mock_tokenizer_tcp().await;
    let tmp_sock = std::env::temp_dir().join(format!(
        "finfer-fe-test-{}-{}.sock",
        std::process::id(),
        902
    ));
    let _abort_rx = spawn_mock_engine_unix(&tmp_sock).await;

    let tok_client = TokenizerClient::connect(&Endpoint::parse(&tok_addr), Duration::from_secs(5))
        .await
        .unwrap();
    let eng_client =
        EngineIpcClient::connect(&Endpoint::Unix(tmp_sock.clone()), Duration::from_secs(5))
            .await
            .unwrap();
    let state = AppState::new(
        "test-qwen3".to_string(),
        None,
        Arc::new(tok_client),
        Arc::new(eng_client),
        8192,
        false,
        String::new(),
        String::new(),
        String::new(),
    );
    let app = build_router(state);
    let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = http_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(http_listener, app).await;
    });

    let sse = http_post(
        port,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"max_tokens":55,"stream":true,"stream_options":{"include_usage":true}}"#,
    )
    .await;
    assert!(
        sse.contains(r#""reasoning_content":"plan""#),
        "sse={sse}"
    );
    assert!(sse.contains(r#""content":"answer ""#), "sse={sse}");
    assert!(sse.contains(r#""tool_calls""#), "sse={sse}");
    assert!(sse.contains(r#""name":"get_weather""#), "sse={sse}");
    assert!(sse.contains("Paris"), "sse={sse}");
    assert!(
        sse.contains(r#""finish_reason":"tool_calls""#),
        "sse={sse}"
    );
    assert!(sse.contains(r#""completion_tokens":5"#), "sse={sse}");
    assert!(sse.contains("data: [DONE]"), "sse={sse}");

    let non_stream = http_post(
        port,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"weather?"}],"max_tokens":55,"stream":false}"#,
    )
    .await;
    assert!(
        non_stream.contains(r#""reasoning_content":"plan""#),
        "resp={non_stream}"
    );
    assert!(
        non_stream.contains(r#""content":"answer ""#),
        "resp={non_stream}"
    );
    assert!(non_stream.contains(r#""tool_calls""#), "resp={non_stream}");
    assert!(
        non_stream.contains(r#""finish_reason":"tool_calls""#),
        "resp={non_stream}"
    );
}
