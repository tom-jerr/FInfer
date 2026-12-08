#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer::runtime {

struct ChatMessage {
  std::string role;
  std::string content;
};

// Zero-dependency C++20 byte-level BPE tokenizer for Qwen3.5 (vocab.json + merges.txt).
class BpeTokenizer {
 public:
  static constexpr int32_t kEosId = 248044;       // <|endoftext|>
  static constexpr int32_t kImStartId = 248045;   // <|im_start|>
  static constexpr int32_t kImEndId = 248046;     // <|im_end|>
  static constexpr int32_t kThinkStartId = 248068;  // <think>
  static constexpr int32_t kThinkEndId = 248069;    // </think>

  static Result<BpeTokenizer> load(const std::string& model_dir);

  std::vector<int32_t> encode(const std::string& text) const;
  std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                   bool enable_thinking = false) const;
  std::string decode_token(int32_t token_id) const;
  std::string decode(const std::vector<int32_t>& token_ids) const;
  bool is_stop_token(int32_t token_id) const {
    return token_id == eos_id_ || token_id == im_end_id_;
  }
  int32_t eos_id() const { return eos_id_; }
  int32_t im_start_id() const { return im_start_id_; }
  int32_t im_end_id() const { return im_end_id_; }
  int32_t think_start_id() const { return think_start_id_; }
  int32_t think_end_id() const { return think_end_id_; }
  size_t vocab_size() const { return id_to_bytes_.size(); }

 private:
  void encode_piece(const std::string& piece, std::vector<int32_t>& out) const;

  int32_t eos_id_ = kEosId;
  int32_t im_start_id_ = kImStartId;
  int32_t im_end_id_ = kImEndId;
  int32_t think_start_id_ = kThinkStartId;
  int32_t think_end_id_ = kThinkEndId;
  std::string byte_to_sym_[256];
  std::unordered_map<std::string, uint8_t> sym_to_byte_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::vector<std::string> id_to_bytes_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
};

// Buffers incomplete trailing UTF-8 bytes across streaming decode tokens so SSE never emits broken UTF-8.
struct Utf8StreamBuffer {
  std::string pending;

  std::string push(const std::string& bytes) {
    pending += bytes;
    size_t n = pending.size();
    size_t valid_end = n;
    // Inspect up to last 3 bytes for an incomplete multi-byte UTF-8 sequence.
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
      unsigned char c = static_cast<unsigned char>(pending[n - back]);
      if ((c & 0x80) == 0) break;  // ASCII ends cleanly
      if ((c & 0xC0) == 0xC0) {
        size_t need = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
        if (back < need) valid_end = n - back;
        break;
      }
    }
    std::string out = pending.substr(0, valid_end);
    pending.erase(0, valid_end);
    return out;
  }

  std::string flush() {
    std::string out = std::move(pending);
    pending.clear();
    return out;
  }
};

}  // namespace finfer::runtime
