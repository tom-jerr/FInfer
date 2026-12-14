//! Pure-Rust tokenizer service, binary UDS/TCP protocol, and streaming UTF-8 detokenizer
//! ported cleanly from MiniInfer into the FInfer V2 workspace.

pub mod detokenizer;
pub mod service;
pub mod wire;

pub use detokenizer::{
    split_utf8_boundary, StepResult, StreamConfig, StreamDetokenizer, VocabTable, REPLACEMENT_CHAR,
};
pub use service::{gpt2_unicode_to_byte, raw_piece, TokenizerService};
pub use wire::{Endpoint, MsgType};
