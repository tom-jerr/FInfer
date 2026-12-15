//! Pure-Rust OpenAI-compatible HTTP/SSE frontend server and streaming detokenizer
//! communicating with `finfer-tokenizer-server` and the Python GPU engine over UDS/TCP.

pub mod chat;
pub mod response;
pub mod ipc;
pub mod server;
