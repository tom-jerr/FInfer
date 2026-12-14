use std::collections::{HashMap, HashSet};

/// UTF-8 replacement character U+FFFD (`"\xEF\xBF\xBD"`).
pub const REPLACEMENT_CHAR: &str = "\u{FFFD}";

/// Splits a raw byte buffer at the last valid UTF-8 character boundary.
///
/// Returns `(valid_utf8_prefix, trailing_incomplete_bytes)`:
/// - `valid_utf8_prefix` is guaranteed valid UTF-8 (with invalid/overlong/surrogate bytes
///   replaced by `\u{FFFD}`).
/// - `trailing_incomplete_bytes` holds any partial multi-byte UTF-8 sequence at the tail
///   so the caller can wait for the next token before emitting it.
pub fn split_utf8_boundary(data: &[u8]) -> (String, Vec<u8>) {
    let mut out = String::with_capacity(data.len());
    let mut i = 0usize;
    let n = data.len();

    while i < n {
        let b0 = data[i];
        if b0 < 0x80 {
            out.push(b0 as char);
            i += 1;
            continue;
        }

        let (expected, min_cp) = if (b0 & 0xE0) == 0xC0 {
            (2usize, 0x80u32)
        } else if (b0 & 0xF0) == 0xE0 {
            (3usize, 0x800u32)
        } else if (b0 & 0xF8) == 0xF0 && b0 <= 0xF4 {
            (4usize, 0x10000u32)
        } else {
            // Stray continuation byte or invalid lead byte (>= 0xF5).
            out.push_str(REPLACEMENT_CHAR);
            i += 1;
            continue;
        };

        let avail = expected.min(n - i);
        let mut cont_ok = true;
        for &b in &data[i + 1..i + avail] {
            if (b & 0xC0) != 0x80 {
                cont_ok = false;
                break;
            }
        }
        if !cont_ok {
            out.push_str(REPLACEMENT_CHAR);
            i += 1;
            continue;
        }

        if avail < expected {
            return (out, data[i..].to_vec());
        }

        let cp = match expected {
            2 => (((b0 & 0x1F) as u32) << 6) | ((data[i + 1] & 0x3F) as u32),
            3 => {
                (((b0 & 0x0F) as u32) << 12)
                    | (((data[i + 1] & 0x3F) as u32) << 6)
                    | ((data[i + 2] & 0x3F) as u32)
            }
            _ => {
                (((b0 & 0x07) as u32) << 18)
                    | (((data[i + 1] & 0x3F) as u32) << 12)
                    | (((data[i + 2] & 0x3F) as u32) << 6)
                    | ((data[i + 3] & 0x3F) as u32)
            }
        };

        if cp < min_cp || cp > 0x10FFFF || (0xD800..=0xDFFF).contains(&cp) {
            out.push_str(REPLACEMENT_CHAR);
            i += 1;
            continue;
        }

        let valid_slice = std::str::from_utf8(&data[i..i + expected])
            .expect("validated UTF-8 codepoint sequence");
        out.push_str(valid_slice);
        i += expected;
    }

    (out, Vec::new())
}

/// Flat vocabulary lookup table mapping `token_id -> raw UTF-8/byte piece` for O(1) detokenization.
#[derive(Debug, Clone, Default)]
pub struct VocabTable {
    pub pieces: Vec<Vec<u8>>,
    pub is_special: Vec<bool>,
    pub eos_token_id: i32,
}

impl VocabTable {
    pub fn new(pieces: Vec<Vec<u8>>, special_ids: &[i32], eos_token_id: i32) -> Self {
        let mut is_special = vec![false; pieces.len()];
        for &sid in special_ids {
            if sid >= 0 {
                if let Some(slot) = is_special.get_mut(sid as usize) {
                    *slot = true;
                }
            }
        }
        Self {
            pieces,
            is_special,
            eos_token_id,
        }
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn piece(&self, token_id: i32) -> &[u8] {
        if token_id < 0 {
            return &[];
        }
        self.pieces
            .get(token_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn is_special_id(&self, token_id: i32) -> bool {
        if token_id < 0 {
            return false;
        }
        self.is_special
            .get(token_id as usize)
            .copied()
            .unwrap_or(false)
    }
}

/// Per-request streaming detokenization configuration.
#[derive(Debug, Clone)]
pub struct StreamConfig {
    pub stop_token_ids: Vec<i32>,
    pub stop_strings: Vec<String>,
    pub skip_special_tokens: bool,
    pub include_stop_str: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            skip_special_tokens: true,
            include_stop_str: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepResult {
    pub req_id: u64,
    pub delta: String,
    pub stopped: bool,
    pub matched_stop: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct RequestState {
    stop_token_ids: HashSet<i32>,
    stop_strings: Vec<String>,
    max_stop_len: usize,
    skip_special_tokens: bool,
    include_stop_str: bool,
    stopped: bool,
    utf8_pending: Vec<u8>,
    stop_pending: String,
}

/// Incremental multi-request detokenizer with UTF-8 boundary buffering and stop-string holdback.
#[derive(Debug, Clone)]
pub struct StreamDetokenizer {
    vocab: VocabTable,
    states: HashMap<u64, RequestState>,
}

impl StreamDetokenizer {
    pub fn new(vocab: VocabTable) -> Self {
        Self {
            vocab,
            states: HashMap::new(),
        }
    }

    pub fn vocab(&self) -> &VocabTable {
        &self.vocab
    }

    pub fn add_request(&mut self, req_id: u64, cfg: StreamConfig) {
        let mut max_stop_len = 0usize;
        let mut stop_strings = Vec::new();
        for s in cfg.stop_strings {
            if !s.is_empty() {
                max_stop_len = max_stop_len.max(s.len());
                stop_strings.push(s);
            }
        }
        let st = RequestState {
            stop_token_ids: cfg.stop_token_ids.into_iter().collect(),
            stop_strings,
            max_stop_len,
            skip_special_tokens: cfg.skip_special_tokens,
            include_stop_str: cfg.include_stop_str,
            stopped: false,
            utf8_pending: Vec::new(),
            stop_pending: String::new(),
        };
        self.states.insert(req_id, st);
    }

    pub fn remove_request(&mut self, req_id: u64) {
        self.states.remove(&req_id);
    }

    pub fn has_request(&self, req_id: u64) -> bool {
        self.states.contains_key(&req_id)
    }

    pub fn active_requests(&self) -> usize {
        self.states.len()
    }

    pub fn step(&mut self, req_id: u64, token_id: i32) -> StepResult {
        if !self.states.contains_key(&req_id) {
            self.add_request(req_id, StreamConfig::default());
        }
        let st = self
            .states
            .get_mut(&req_id)
            .expect("request state inserted above");

        if st.stopped {
            return StepResult {
                req_id,
                delta: String::new(),
                stopped: true,
                matched_stop: None,
            };
        }

        // 1. Check stop token ID first.
        if st.stop_token_ids.contains(&token_id) {
            st.stopped = true;
            let delta = flush_buffers(st);
            return StepResult {
                req_id,
                delta,
                stopped: true,
                matched_stop: None,
            };
        }

        // 2. Append raw piece bytes unless skipped as a special token.
        if !(st.skip_special_tokens && self.vocab.is_special_id(token_id)) {
            st.utf8_pending
                .extend_from_slice(self.vocab.piece(token_id));
        }

        // 3. Emit complete valid UTF-8 prefix, keeping incomplete tail bytes.
        let (valid_text, remainder) = split_utf8_boundary(&st.utf8_pending);
        st.utf8_pending = remainder;

        if valid_text.is_empty() {
            return StepResult {
                req_id,
                delta: String::new(),
                stopped: false,
                matched_stop: None,
            };
        }

        // 4. Fast path when no stop strings are configured.
        if st.stop_strings.is_empty() {
            return StepResult {
                req_id,
                delta: valid_text,
                stopped: false,
                matched_stop: None,
            };
        }

        // 5. Stop-string matching with holdback tail so partial stop prefixes never leak.
        st.stop_pending.push_str(&valid_text);
        let mut best: Option<(usize, usize)> = None;
        for s in &st.stop_strings {
            if let Some(pos) = st.stop_pending.find(s.as_str()) {
                let replace = match best {
                    None => true,
                    Some((bpos, blen)) => pos < bpos || (pos == bpos && s.len() > blen),
                };
                if replace {
                    best = Some((pos, s.len()));
                }
            }
        }

        if let Some((best_pos, best_len)) = best {
            let matched = st.stop_pending[best_pos..best_pos + best_len].to_string();
            let emit_end = if st.include_stop_str {
                best_pos + best_len
            } else {
                best_pos
            };
            let delta = st.stop_pending[..emit_end].to_string();
            st.stop_pending.clear();
            st.utf8_pending.clear();
            st.stopped = true;
            return StepResult {
                req_id,
                delta,
                stopped: true,
                matched_stop: Some(matched),
            };
        }

        let holdback = compute_holdback(
            st.stop_pending.as_bytes(),
            &st.stop_strings,
            st.max_stop_len,
        );
        let safe_end = st.stop_pending.len().saturating_sub(holdback);
        // Ensure `safe_end` aligns to a UTF-8 char boundary before draining.
        let mut emit_len = safe_end;
        while emit_len > 0 && !st.stop_pending.is_char_boundary(emit_len) {
            emit_len -= 1;
        }
        let delta = if emit_len > 0 {
            let d = st.stop_pending[..emit_len].to_string();
            st.stop_pending.drain(..emit_len);
            d
        } else {
            String::new()
        };

        StepResult {
            req_id,
            delta,
            stopped: false,
            matched_stop: None,
        }
    }

    pub fn step_batch(&mut self, req_ids: &[u64], token_ids: &[i32]) -> Vec<StepResult> {
        let n = req_ids.len().min(token_ids.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.step(req_ids[i], token_ids[i]));
        }
        out
    }

    pub fn finish(&mut self, req_id: u64) -> StepResult {
        if let Some(mut st) = self.states.remove(&req_id) {
            let delta = flush_buffers(&mut st);
            StepResult {
                req_id,
                delta,
                stopped: true,
                matched_stop: None,
            }
        } else {
            StepResult {
                req_id,
                delta: String::new(),
                stopped: true,
                matched_stop: None,
            }
        }
    }
}

fn compute_holdback(buf: &[u8], stops: &[String], max_stop_len: usize) -> usize {
    if buf.is_empty() || max_stop_len <= 1 {
        return 0;
    }
    let max_check = buf.len().min(max_stop_len - 1);
    for len in (1..=max_check).rev() {
        let suffix = &buf[buf.len() - len..];
        for s in stops {
            let sb = s.as_bytes();
            if sb.len() > len && &sb[..len] == suffix {
                return len;
            }
        }
    }
    0
}

fn flush_buffers(st: &mut RequestState) -> String {
    let mut out = std::mem::take(&mut st.stop_pending);
    if !st.utf8_pending.is_empty() {
        out.push_str(REPLACEMENT_CHAR);
        st.utf8_pending.clear();
    }
    out
}
