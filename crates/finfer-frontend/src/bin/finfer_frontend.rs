use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use tokio::net::TcpListener;

use finfer_frontend::ipc::{EngineIpcClient, TokenizerClient};
use finfer_frontend::server::{build_router, AppState};
use finfer_tokenizer::Endpoint;

#[derive(Parser, Debug)]
#[command(name = "finfer-frontend")]
#[command(about = "FInfer Rust OpenAI HTTP/SSE frontend + streaming detokenizer")]
struct Args {
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    #[arg(long, default_value_t = 8000)]
    port: u16,

    #[arg(long, default_value = "finfer")]
    served_model_name: String,

    /// Tokenizer server endpoint (`/path`, `unix:///path`, or `tcp://host:port`)
    #[arg(long, visible_alias = "tokenizer-socket")]
    tokenizer_addr: String,

    /// Python GPU engine IPC endpoint (`/path`, `unix:///path`, or `tcp://host:port`)
    #[arg(long, visible_alias = "engine-socket")]
    engine_addr: String,

    /// Optional explicit EOS token ID override
    #[arg(long)]
    eos_token_id: Option<i32>,

    /// Connection timeout in seconds waiting for tokenizer & engine IPC readiness
    #[arg(long, default_value_t = 300)]
    connect_timeout_secs: u64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let timeout = Duration::from_secs(args.connect_timeout_secs);

    let tok_ep = Endpoint::parse(&args.tokenizer_addr);
    let eng_ep = Endpoint::parse(&args.engine_addr);

    let (tokenizer, engine) = tokio::try_join!(
        TokenizerClient::connect(&tok_ep, timeout),
        EngineIpcClient::connect(&eng_ep, timeout),
    )?;

    let state = AppState::new(
        args.served_model_name.clone(),
        args.eos_token_id,
        Arc::new(tokenizer),
        Arc::new(engine),
    );
    let app = build_router(state);

    let bind_addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&bind_addr).await?;
    let local = listener.local_addr()?;
    println!(
        "[finfer-frontend] ready on http://{}:{} model={}",
        args.host,
        local.port(),
        args.served_model_name
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}
