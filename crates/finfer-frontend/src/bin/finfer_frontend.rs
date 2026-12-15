use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use finfer_log::{log_debug, log_error, log_info};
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

    /// Model context length advertised through /v1/models
    #[arg(long, default_value_t = 8192)]
    context_length: usize,

    /// Use the Qwen3 Thinking chat template (prefilled <think> generation prompt)
    #[arg(long)]
    thinking_template: bool,

    /// Python interpreter used for the optional web/document tools helper
    #[arg(long, default_value = "")]
    tools_python: String,

    /// Path to scripts/finfer_tools.py for the optional web/document tools helper
    #[arg(long, default_value = "")]
    tools_script: String,

    /// Optional API key: when set, all /v1/* routes require Authorization: Bearer <key>
    #[arg(long, default_value = "")]
    api_key: String,

    /// Connection timeout in seconds waiting for tokenizer & engine IPC readiness
    #[arg(long, default_value_t = 300)]
    connect_timeout_secs: u64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    finfer_log::init("finfer-frontend");
    let args = Args::parse();
    log_debug!(
        "frontend args: host={} port={} model={} context_length={} thinking_template={} tokenizer={} engine={} tools_script={}",
        args.host, args.port, args.served_model_name, args.context_length, args.thinking_template,
        args.tokenizer_addr, args.engine_addr, args.tools_script
    );
    let timeout = Duration::from_secs(args.connect_timeout_secs);

    let tok_ep = Endpoint::parse(&args.tokenizer_addr);
    let eng_ep = Endpoint::parse(&args.engine_addr);

    let connect_started = Instant::now();
    finfer_log::set_activity(file!(), line!(), "connecting tokenizer + engine IPC", true);
    let (tokenizer, engine) = tokio::try_join!(
        TokenizerClient::connect(&tok_ep, timeout),
        EngineIpcClient::connect(&eng_ep, timeout),
    )?;
    finfer_log::clear_activity();
    log_debug!(
        "IPC connected in {:.1}ms (tokenizer={} engine={})",
        connect_started.elapsed().as_secs_f64() * 1000.0,
        args.tokenizer_addr,
        args.engine_addr
    );

    let state = AppState::new(
        args.served_model_name.clone(),
        args.eos_token_id,
        Arc::new(tokenizer),
        Arc::new(engine),
        args.context_length,
        args.thinking_template,
        args.tools_python,
        args.tools_script,
        args.api_key,
    );
    let app = build_router(state);

    let bind_addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&bind_addr).await?;
    let local = listener.local_addr()?;
    log_info!(
        "frontend ready on http://{}:{} model={}",
        args.host,
        local.port(),
        args.served_model_name
    );

    let serve_res = axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await;
    if let Err(err) = serve_res {
        log_error!("frontend server error: {err}");
        return Err(err.into());
    }
    log_info!("frontend shutdown complete");
    Ok(())
}
