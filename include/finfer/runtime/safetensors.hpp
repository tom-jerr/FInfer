#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

struct TensorInfo {
  std::string name;
  DType dtype = DType::BF16;
  std::vector<uint64_t> shape;
  uint64_t data_offset = 0;  // relative to start of binary payload
  uint64_t byte_size = 0;

  uint64_t numel() const {
    uint64_t n = 1;
    for (uint64_t s : shape) n *= s;
    return n;
  }
};

// Zero-dependency mmap reader for Hugging Face .safetensors files.
class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

  static Result<SafetensorsFile> open(const std::string& path);

  bool contains(const std::string& name) const { return tensors_.count(name) > 0; }
  const TensorInfo* info(const std::string& name) const;
  const uint8_t* data_ptr(const std::string& name) const;
  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

 private:
  void close_mapping();

  void* mapped_ = nullptr;
  size_t mapped_size_ = 0;
  uint64_t payload_offset_ = 0;
  std::map<std::string, TensorInfo> tensors_;
};

// Multi-shard Hugging Face safetensors loader (reads model.safetensors.index.json or single file).
class ShardedSafetensors {
 public:
  ShardedSafetensors() = default;
  static Result<ShardedSafetensors> open(const std::string& path_or_dir);

  bool contains(const std::string& name) const;
  const TensorInfo* info(const std::string& name) const;
  const uint8_t* data_ptr(const std::string& name) const;
  size_t num_shards() const { return shards_.size(); }

 private:
  std::vector<SafetensorsFile> shards_;
  std::map<std::string, size_t> key_to_shard_;
};

}  // namespace finfer
