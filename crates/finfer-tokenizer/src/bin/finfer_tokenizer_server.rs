use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use finfer_log::{log_debug, log_error, log_info, log_warn};
use tokio::io::{AsyncRead, AsyncWrite, BufReader, BufWriter};
use tokio::net::TcpListener;
use tokio::net::UnixListener;

use finfer_tokenizer::wire::{
    decode_tokenize, encode_error, encode_tokens, read_frame, write_frame, Endpoint, MsgType,
};
use finfer_tokenizer::TokenizerService;

#[derive(Parser, Debug)]
#[command(name = "finfer-tokenizer-server")]
#[command(about = "FInfer standalone Rust tokenizer server over AF_UNIX or TCP")]
struct Args {
    /// Listen endpoint: UDS path (`/tmp/tok.sock` or `unix:///tmp/tok.sock`) or TCP (`tcp://127.0.0.1:9000`)
    #[arg(long, visible_alias = "socket")]
    listen: String,

    /// Model directory containing tokenizer.json + tokenizer_config.json + generation_config.json
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Explicit path to tokenizer.json (alternative to --model-dir)
    #[arg(long)]
    tokenizer_json: Option<PathBuf>,

    /// Explicit EOS token ID when using --tokenizer-json
    #[arg(long, default_value_t = -1)]
    eos_token_id: i32,

    /// Comma-separated special token IDs when using --tokenizer-json
    #[arg(long, default_value = "")]
    special_token_ids: String,
}

async fn handle_client<R, W>(
    mut reader: R,
    mut writer: W,
    svc: Arc<TokenizerService>,
    vocab_payload: Arc<Vec<u8>>,
) where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    loop {
        match read_frame(&mut reader).await {
            Ok(None) => break,
            Ok(Some((MsgType::GetVocab, _))) => {
                if write_frame(&mut writer, MsgType::Vocab, &vocab_payload)
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Ok(Some((MsgType::Tokenize, payload))) => {
                let res = match decode_tokenize(&payload) {
                    Ok((req_id, text)) => match svc.tokenize(&text) {
                        Ok(ids) => {
                            write_frame(&mut writer, MsgType::Tokens, &encode_tokens(req_id, &ids))
                                .await
                        }
                        Err(err) => {
                            log_warn!("tokenize failed req={req_id}: {err}");
                            write_frame(&mut writer, MsgType::Error, &encode_error(req_id, &err))
                                .await
                        }
                    },
                    Err(e) => {
                        write_frame(
                            &mut writer,
                            MsgType::Error,
                            &encode_error(0, &e.to_string()),
                        )
                        .await
                    }
                };
                if res.is_err() {
                    break;
                }
            }
            Ok(Some((other, _))) => {
                let err = format!("unexpected message type {other:?}");
                if write_frame(&mut writer, MsgType::Error, &encode_error(0, &err))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    finfer_log::init("finfer-tokenizer");
    let args = Args::parse();
    log_debug!("tokenizer args: listen={} model_dir={:?} tokenizer_json={:?} eos_override={}", args.listen, args.model_dir, args.tokenizer_json, args.eos_token_id);
    let load_started = Instant::now();
    finfer_log::set_activity(file!(), line!(), "loading tokenizer model", true);
    let svc = if let Some(dir) = &args.model_dir {
        TokenizerService::from_model_dir(dir)?
    } else if let Some(tok_path) = &args.tokenizer_json {
        let special_ids: Vec<i32> = args
            .special_token_ids
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect();
        TokenizerService::from_files(tok_path, special_ids, args.eos_token_id)?
    } else {
        return Err("provide --model-dir or --tokenizer-json".into());
    };

    finfer_log::clear_activity();
    log_info!(
        "tokenizer loaded in {:.1}ms: vocab={} eos={}",
        load_started.elapsed().as_secs_f64() * 1000.0,
        svc.vocab_pieces_raw().len(),
        svc.eos_id()
    );
    let vocab_payload = Arc::new(svc.encode_vocab_payload());
    let svc = Arc::new(svc);
    let endpoint = Endpoint::parse(&args.listen);

    match endpoint {
        Endpoint::Unix(path) => {
            if path.exists() {
                let _ = std::fs::remove_file(&path);
            }
            let listener = UnixListener::bind(&path)?;
            log_info!(
                "tokenizer listening on unix://{} (vocab={}, eos={})",
                path.display(),
                svc.vocab_pieces_raw().len(),
                svc.eos_id()
            );
            loop {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => break,
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((stream, _)) => {
                                let svc = Arc::clone(&svc);
                                let vp = Arc::clone(&vocab_payload);
                                tokio::spawn(async move {
                                    let (r, w) = stream.into_split();
                                    handle_client(BufReader::new(r), BufWriter::new(w), svc, vp).await;
                                });
                            }
                            Err(e) => {
                                log_error!("tokenizer accept error: {e}");
                                break;
                            }
                        }
                    }
                }
            }
            let _ = std::fs::remove_file(&path);
        }
        Endpoint::Tcp(addr) => {
            let listener = TcpListener::bind(&addr).await?;
            let bound = listener.local_addr()?;
            log_info!(
                "tokenizer listening on tcp://{bound} (vocab={}, eos={})",
                svc.vocab_pieces_raw().len(),
                svc.eos_id()
            );
            loop {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => break,
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((stream, _)) => {
                                let _ = stream.set_nodelay(true);
                                let svc = Arc::clone(&svc);
                                let vp = Arc::clone(&vocab_payload);
                                tokio::spawn(async move {
                                    let (r, w) = stream.into_split();
                                    handle_client(BufReader::new(r), BufWriter::new(w), svc, vp).await;
                                });
                            }
                            Err(e) => {
                                log_error!("tokenizer accept error: {e}");
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
