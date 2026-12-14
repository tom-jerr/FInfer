use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use tokenizers::Tokenizer;

use crate::detokenizer::VocabTable;
use crate::wire;

/// GPT-2 `bytes_to_unicode` inverse table (`codepoint -> byte`, `-1` if unmapped).
pub fn gpt2_unicode_to_byte() -> [i16; 512] {
    let mut table = [-1i16; 512];
    let mut printable = [false; 256];
    for b in b'!'..=b'~' {
        printable[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        printable[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        printable[b as usize] = true;
    }
    let mut escaped = 0usize;
    for (b, &is_print) in printable.iter().enumerate() {
        let cp = if is_print {
            b
        } else {
            let c = 256 + escaped;
            escaped += 1;
            c
        };
        table[cp] = b as i16;
    }
    table
}

/// Converts a non-special HuggingFace BPE token piece back into raw bytes.
///
/// Byte-level BPE tokens use GPT-2 unicode escapes (e.g. `\u{0120}the` -> ` the`),
/// while SentencePiece metaspace `'▁'` (`U+2581`) decodes to ASCII `' '`.
pub fn raw_piece(piece: &str, u2b: &[i16; 512]) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    let mut tmp = [0u8; 4];
    for ch in piece.chars() {
        let cp = ch as u32;
        if (cp as usize) < u2b.len() && u2b[cp as usize] >= 0 {
            out.push(u2b[cp as usize] as u8);
        } else if cp == 0x2581 {
            out.push(b' ');
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

/// Encoder & vocab service backed by HuggingFace `tokenizers` (pure Rust).
pub struct TokenizerService {
    tokenizer: Tokenizer,
    special_ids: Vec<i32>,
    eos_id: i32,
}

impl TokenizerService {
    pub fn from_files(
        tokenizer_json_path: &Path,
        special_ids: Vec<i32>,
        eos_id: i32,
    ) -> Result<Self, String> {
        let bytes = fs::read(tokenizer_json_path)
            .map_err(|e| format!("cannot read {}: {e}", tokenizer_json_path.display()))?;
        Self::from_json_bytes(&bytes, special_ids, eos_id)
    }

    pub fn from_model_dir(model_dir: &Path) -> Result<Self, String> {
        let tok_json_path = model_dir.join("tokenizer.json");
        let raw_tok = fs::read_to_string(&tok_json_path)
            .map_err(|e| format!("cannot read {}: {e}", tok_json_path.display()))?;
        let mut tok_val: serde_json::Value = serde_json::from_str(&raw_tok)
            .map_err(|e| format!("invalid JSON in {}: {e}", tok_json_path.display()))?;

        let tok_cfg: Option<serde_json::Value> =
            fs::read_to_string(model_dir.join("tokenizer_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        let gen_cfg: Option<serde_json::Value> =
            fs::read_to_string(model_dir.join("generation_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());

        // Merge added_tokens_decoder from tokenizer_config.json (matching HuggingFace & serve_v2.py).
        let mut by_id: BTreeMap<i32, serde_json::Value> = BTreeMap::new();
        if let Some(arr) = tok_val.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|v| v.as_i64()) {
                    by_id.insert(id as i32, item.clone());
                }
            }
        }
        if let Some(dec) = tok_cfg
            .as_ref()
            .and_then(|c| c.get("added_tokens_decoder"))
            .and_then(|v| v.as_object())
        {
            for (k, val) in dec {
                if let (Ok(id), Some(obj)) = (k.parse::<i32>(), val.as_object()) {
                    by_id.entry(id).or_insert_with(|| {
                        let mut merged = obj.clone();
                        merged.insert("id".to_string(), serde_json::Value::from(id));
                        serde_json::Value::Object(merged)
                    });
                }
            }
        }

        let mut special_ids = Vec::new();
        let mut content_to_id = HashMap::new();
        let mut merged_list = Vec::with_capacity(by_id.len());
        for (id, val) in &by_id {
            if val
                .get("special")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                special_ids.push(*id);
            }
            if let Some(content) = val.get("content").and_then(|v| v.as_str()) {
                content_to_id.insert(content.to_string(), *id);
            }
            merged_list.push(val.clone());
        }
        if let Some(obj) = tok_val.as_object_mut() {
            obj.insert(
                "added_tokens".to_string(),
                serde_json::Value::Array(merged_list),
            );
        }

        let mut eos_id: Option<i32> = None;
        for cfg in [tok_cfg.as_ref(), gen_cfg.as_ref()].into_iter().flatten() {
            if let Some(eos_val) = cfg.get("eos_token_id") {
                if let Some(id) = eos_val.as_i64() {
                    eos_id = Some(id as i32);
                    break;
                }
                if let Some(arr) = eos_val.as_array() {
                    if let Some(id) = arr.first().and_then(|v| v.as_i64()) {
                        eos_id = Some(id as i32);
                        break;
                    }
                }
            }
            if let Some(tok_str) = cfg.get("eos_token").and_then(|v| v.as_str()) {
                if let Some(&id) = content_to_id.get(tok_str) {
                    eos_id = Some(id);
                    break;
                }
            }
        }

        let merged_bytes = serde_json::to_vec(&tok_val)
            .map_err(|e| format!("failed to serialize merged tokenizer.json: {e}"))?;
        Self::from_json_bytes(&merged_bytes, special_ids, eos_id.unwrap_or(-1))
    }

    pub fn from_json_bytes(
        json_bytes: &[u8],
        special_ids: Vec<i32>,
        eos_id: i32,
    ) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_bytes(json_bytes)
            .map_err(|e| format!("failed to parse tokenizer.json: {e}"))?;
        Ok(Self {
            tokenizer,
            special_ids,
            eos_id,
        })
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>, String> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| format!("tokenize failed: {e}"))?;
        Ok(encoding.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn special_ids(&self) -> &[i32] {
        &self.special_ids
    }

    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }

    pub fn vocab_pieces_raw(&self) -> Vec<Vec<u8>> {
        let vocab_size = self.tokenizer.get_vocab_size(true);
        let u2b = gpt2_unicode_to_byte();
        let mut is_special = vec![false; vocab_size];
        for &sid in &self.special_ids {
            if sid >= 0 {
                if let Some(slot) = is_special.get_mut(sid as usize) {
                    *slot = true;
                }
            }
        }
        let mut pieces = Vec::with_capacity(vocab_size);
        for (id, &special) in is_special.iter().enumerate() {
            let piece_str = self.tokenizer.id_to_token(id as u32).unwrap_or_default();
            if special {
                pieces.push(piece_str.into_bytes());
            } else {
                pieces.push(raw_piece(&piece_str, &u2b));
            }
        }
        pieces
    }

    pub fn build_vocab_table(&self) -> VocabTable {
        VocabTable::new(self.vocab_pieces_raw(), &self.special_ids, self.eos_id)
    }

    pub fn encode_vocab_payload(&self) -> Vec<u8> {
        let pieces = self.vocab_pieces_raw();
        wire::encode_vocab(&pieces, &self.special_ids, self.eos_id)
    }
}
