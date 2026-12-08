#include "finfer/runtime/bpe_tokenizer.hpp"

#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace finfer::runtime {
namespace {

std::string cp_to_utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return s;
}

uint32_t parse_hex4(const char* p) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v <<= 4;
    char c = p[i];
    if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
    else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
    else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
  }
  return v;
}

// Fast linear JSON string parser (handles \uXXXX including surrogate pairs) for 248k-entry vocab.json.
bool parse_json_string(const std::string& src, size_t& i, std::string& out) {
  out.clear();
  if (i >= src.size() || src[i] != '"') return false;
  ++i;
  while (i < src.size()) {
    char c = src[i++];
    if (c == '"') return true;
    if (c == '\\' && i < src.size()) {
      char e = src[i++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u':
          if (i + 4 <= src.size()) {
            uint32_t cp = parse_hex4(src.data() + i);
            i += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= src.size() && src[i] == '\\' && src[i + 1] == 'u') {
              uint32_t low = parse_hex4(src.data() + i + 2);
              i += 6;
              cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
            }
            out += cp_to_utf8(cp);
          }
          break;
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

}  // namespace

Result<BpeTokenizer> BpeTokenizer::load(const std::string& model_dir) {
  BpeTokenizer tok;

  // 1. Standard GPT-2 / Qwen byte-to-unicode mapping
  bool printable[256] = {};
  for (int b = 33; b <= 126; ++b) printable[b] = true;
  for (int b = 161; b <= 172; ++b) printable[b] = true;
  for (int b = 174; b <= 255; ++b) printable[b] = true;
  uint32_t extra = 0;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = printable[b] ? static_cast<uint32_t>(b) : (256u + extra++);
    tok.byte_to_sym_[b] = cp_to_utf8(cp);
    tok.sym_to_byte_[tok.byte_to_sym_[b]] = static_cast<uint8_t>(b);
  }

  // 2. Load vocab.json (flat {"token": id} map)
  std::ifstream vfs(model_dir + "/vocab.json", std::ios::binary);
  if (!vfs) return Status::Error(ErrorCode::IoError, "failed to open vocab.json in " + model_dir);
  std::ostringstream vss;
  vss << vfs.rdbuf();
  std::string raw = vss.str();

  tok.token_to_id_.reserve(260000);
  tok.id_to_bytes_.resize(248320);

  auto decode_bpe_syms = [&](const std::string& sym_str) {
    std::string bytes;
    bytes.reserve(sym_str.size());
    size_t p = 0;
    while (p < sym_str.size()) {
      unsigned char c = static_cast<unsigned char>(sym_str[p]);
      size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
      if (p + len > sym_str.size()) len = sym_str.size() - p;
      auto it = tok.sym_to_byte_.find(sym_str.substr(p, len));
      if (it != tok.sym_to_byte_.end()) {
        bytes.push_back(static_cast<char>(it->second));
      } else {
        bytes.append(sym_str, p, len);
      }
      p += len;
    }
    return bytes;
  };

  size_t i = 0;
  while (i < raw.size() && raw[i] != '{') ++i;
  if (i < raw.size()) ++i;
  std::string key;
  while (i < raw.size()) {
    while (i < raw.size() && (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',')) ++i;
    if (i >= raw.size() || raw[i] == '}') break;
    if (!parse_json_string(raw, i, key)) break;
    while (i < raw.size() && raw[i] != ':') ++i;
    if (i < raw.size()) ++i;
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    int32_t id = 0;
    while (i < raw.size() && raw[i] >= '0' && raw[i] <= '9') {
      id = id * 10 + (raw[i++] - '0');
    }
    tok.token_to_id_[key] = id;
    if (id >= 0 && static_cast<size_t>(id) < tok.id_to_bytes_.size()) {
      tok.id_to_bytes_[static_cast<size_t>(id)] = decode_bpe_syms(key);
    }
  }

  // Register special tokens (auto-detect Qwen3 vs Qwen3.5 from tokenizer_config.json)
  std::ifstream tcfs(model_dir + "/tokenizer_config.json", std::ios::binary);
  if (tcfs) {
    std::ostringstream tcss;
    tcss << tcfs.rdbuf();
    std::string tcfg = tcss.str();
    auto find_added_id = [&](const std::string& content_tok) -> int32_t {
      std::string needle = "\"content\": \"" + content_tok + "\"";
      size_t pos = tcfg.find(needle);
      if (pos == std::string::npos) {
        needle = "\"content\":\"" + content_tok + "\"";
        pos = tcfg.find(needle);
      }
      if (pos == std::string::npos) return -1;
      // Search backward for the nearest numeric key `"151645": {`
      size_t brace = tcfg.rfind('{', pos);
      if (brace == std::string::npos) return -1;
      size_t colon = tcfg.rfind(':', brace);
      if (colon == std::string::npos) return -1;
      size_t q2 = tcfg.rfind('"', colon);
      if (q2 == std::string::npos || q2 == 0) return -1;
      size_t q1 = tcfg.rfind('"', q2 - 1);
      if (q1 == std::string::npos) return -1;
      std::string id_str = tcfg.substr(q1 + 1, q2 - q1 - 1);
      if (id_str.empty()) return -1;
      for (char ch : id_str) {
        if (ch < '0' || ch > '9') return -1;
      }
      return std::stoi(id_str);
    };
    int32_t id = 0;
    if ((id = find_added_id("<|endoftext|>")) >= 0) tok.eos_id_ = id;
    if ((id = find_added_id("<|im_start|>")) >= 0) tok.im_start_id_ = id;
    if ((id = find_added_id("<|im_end|>")) >= 0) tok.im_end_id_ = id;
    if ((id = find_added_id("<think>")) >= 0) tok.think_start_id_ = id;
    if ((id = find_added_id("</think>")) >= 0) tok.think_end_id_ = id;
  }
  auto ensure_special = [&](int32_t sid, const std::string& label) {
    if (sid >= 0) {
      if (static_cast<size_t>(sid) >= tok.id_to_bytes_.size()) {
        tok.id_to_bytes_.resize(static_cast<size_t>(sid) + 1);
      }
      tok.id_to_bytes_[static_cast<size_t>(sid)] = label;
    }
  };
  ensure_special(tok.eos_id_, "<|endoftext|>");
  ensure_special(tok.im_start_id_, "<|im_start|>");
  ensure_special(tok.im_end_id_, "<|im_end|>");
  ensure_special(tok.think_start_id_, "<think>");
  ensure_special(tok.think_end_id_, "</think>");

  // 3. Load merges.txt
  std::ifstream mfs(model_dir + "/merges.txt");
  if (!mfs) return Status::Error(ErrorCode::IoError, "failed to open merges.txt in " + model_dir);
  tok.merge_ranks_.reserve(260000);
  std::string line;
  int32_t rank = 0;
  while (std::getline(mfs, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    tok.merge_ranks_[line] = rank++;
  }

  return Result<BpeTokenizer>(std::move(tok));
}

void BpeTokenizer::encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
  if (piece.empty()) return;
  std::vector<std::string> word;
  word.reserve(piece.size());
  for (unsigned char b : piece) word.push_back(byte_to_sym_[b]);

  std::string pair_key;
  while (word.size() > 1) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    size_t best_idx = word.size();
    for (size_t i = 0; i + 1 < word.size(); ++i) {
      pair_key.clear();
      pair_key.append(word[i]);
      pair_key.push_back(' ');
      pair_key.append(word[i + 1]);
      auto it = merge_ranks_.find(pair_key);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx >= word.size()) break;
    word[best_idx] += word[best_idx + 1];
    word.erase(word.begin() + static_cast<ptrdiff_t>(best_idx + 1));
  }

  for (const auto& w : word) {
    auto it = token_to_id_.find(w);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
    } else {
      // Fallback: encode byte-by-byte
      for (unsigned char b : w) {
        auto bit = token_to_id_.find(byte_to_sym_[b]);
        if (bit != token_to_id_.end()) out.push_back(bit->second);
      }
    }
  }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text) const {
  // ponytail: lightweight pre-tokenizer (splits on spaces/newlines/ASCII punct/digits/UTF-8 runs)
  // rather than full PCRE2 regex; exact match on standard English/Chinese chat prompts.
  std::vector<int32_t> out;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    size_t start = i;
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (c == '\n' || c == '\r') {
      while (i < n && (text[i] == '\n' || text[i] == '\r')) ++i;
    } else if (c == ' ' || c == '\t') {
      ++i;
      // Attach following ASCII word to leading single space (matches GPT-2/Qwen "Ġword" convention!)
      if (i < n && std::isalpha(static_cast<unsigned char>(text[i]))) {
        while (i < n && std::isalpha(static_cast<unsigned char>(text[i]))) ++i;
      } else {
        while (i < n && (text[i] == ' ' || text[i] == '\t')) ++i;
      }
    } else if (std::isalpha(c)) {
      while (i < n && std::isalpha(static_cast<unsigned char>(text[i]))) ++i;
    } else if (std::isdigit(c)) {
      // Qwen splits digits in single digits (1-digit chunks)
      ++i;
    } else if (c >= 0x80) {
      // Group up to 16 UTF-8 chars (e.g. CJK clause) for BPE merges
      int chars = 0;
      while (i < n && static_cast<unsigned char>(text[i]) >= 0x80 && chars < 16) {
        unsigned char uc = static_cast<unsigned char>(text[i]);
        size_t len = ((uc & 0xE0) == 0xC0) ? 2 : ((uc & 0xF0) == 0xE0) ? 3 : 4;
        i = std::min(n, i + len);
        ++chars;
      }
    } else {
      ++i;
    }
    encode_piece(text.substr(start, i - start), out);
  }
  return out;
}

std::vector<int32_t> BpeTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                               bool enable_thinking) const {
  std::vector<int32_t> ids;
  auto append_enc = [&](const std::string& s) {
    auto v = encode(s);
    ids.insert(ids.end(), v.begin(), v.end());
  };
  for (const auto& m : messages) {
    ids.push_back(im_start_id_);
    append_enc(m.role + "\n" + m.content);
    ids.push_back(im_end_id_);
    append_enc("\n");
  }
  ids.push_back(im_start_id_);
  append_enc("assistant\n");
  ids.push_back(think_start_id_);
  if (enable_thinking) {
    append_enc("\n");
  } else {
    append_enc("\n\n");
    ids.push_back(think_end_id_);
    append_enc("\n\n");
  }
  return ids;
}

std::string BpeTokenizer::decode_token(int32_t token_id) const {
  if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_bytes_.size()) return "";
  return id_to_bytes_[static_cast<size_t>(token_id)];
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& token_ids) const {
  std::string out;
  for (int32_t id : token_ids) out += decode_token(id);
  return out;
}

}  // namespace finfer::runtime
