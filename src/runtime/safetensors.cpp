#include "finfer/runtime/safetensors.hpp"

#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

#include "finfer/core/json.hpp"

namespace finfer {
namespace {

Result<DType> parse_st_dtype(const std::string& s) {
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::FP16;
  if (s == "F32") return DType::FP32;
  if (s == "F8_E4M3") return DType::FP8E4M3;
  if (s == "F8_E5M2") return DType::FP8E5M2;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  if (s == "U8") return DType::U8;
  if (s == "I8") return DType::I8;
  return Status::Error(ErrorCode::NotSupported, "unsupported safetensors dtype: " + s);
}

}  // namespace

SafetensorsFile::~SafetensorsFile() { close_mapping(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : mapped_(other.mapped_),
      mapped_size_(other.mapped_size_),
      payload_offset_(other.payload_offset_),
      tensors_(std::move(other.tensors_)) {
  other.mapped_ = nullptr;
  other.mapped_size_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    close_mapping();
    mapped_ = other.mapped_;
    mapped_size_ = other.mapped_size_;
    payload_offset_ = other.payload_offset_;
    tensors_ = std::move(other.tensors_);
    other.mapped_ = nullptr;
    other.mapped_size_ = 0;
  }
  return *this;
}

void SafetensorsFile::close_mapping() {
  if (mapped_ && mapped_ != MAP_FAILED) {
    munmap(mapped_, mapped_size_);
  }
  mapped_ = nullptr;
  mapped_size_ = 0;
}

Result<SafetensorsFile> SafetensorsFile::open(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return Status::Error(ErrorCode::IoError, "failed to open safetensors: " + path);
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    return Status::Error(ErrorCode::IoError, "invalid safetensors file size: " + path);
  }
  const size_t fsize = static_cast<size_t>(st.st_size);
  void* ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (ptr == MAP_FAILED) {
    return Status::Error(ErrorCode::IoError, "mmap failed for: " + path);
  }

  SafetensorsFile sf;
  sf.mapped_ = ptr;
  sf.mapped_size_ = fsize;

  uint64_t hlen = 0;
  std::memcpy(&hlen, ptr, sizeof(uint64_t));
  if (8 + hlen > fsize) {
    return Status::Error(ErrorCode::InvalidArg, "corrupted safetensors header length");
  }
  sf.payload_offset_ = 8 + hlen;

  std::string_view hdr_sv(static_cast<const char*>(ptr) + 8, hlen);
  auto parsed = parse_json(hdr_sv);
  if (!parsed.ok()) return parsed.status();
  if (!parsed.value().is_object()) {
    return Status::Error(ErrorCode::InvalidArg, "safetensors header must be JSON object");
  }

  for (const auto& [name, val] : parsed.value().as_object()) {
    if (name == "__metadata__" || !val.is_object()) continue;
    auto dt = parse_st_dtype(val["dtype"].as_string());
    if (!dt.ok()) continue;  // skip exotic metadata dtypes if unused
    TensorInfo ti;
    ti.name = name;
    ti.dtype = dt.value();
    for (const auto& d : val["shape"].as_array()) ti.shape.push_back(d.as_u64());
    const auto& offs = val["data_offsets"].as_array();
    if (offs.size() != 2) continue;
    uint64_t start = offs[0].as_u64();
    uint64_t end = offs[1].as_u64();
    if (end < start || sf.payload_offset_ + end > fsize) {
      return Status::Error(ErrorCode::InvalidArg, "safetensors tensor offset out of bounds: " + name);
    }
    ti.data_offset = start;
    ti.byte_size = end - start;
    sf.tensors_.emplace(name, std::move(ti));
  }
  return sf;
}

const TensorInfo* SafetensorsFile::info(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const uint8_t* SafetensorsFile::data_ptr(const std::string& name) const {
  const auto* ti = info(name);
  if (!ti || !mapped_) return nullptr;
  return static_cast<const uint8_t*>(mapped_) + payload_offset_ + ti->data_offset;
}

Result<ShardedSafetensors> ShardedSafetensors::open(const std::string& path_or_dir) {
  struct stat st{};
  if (stat(path_or_dir.c_str(), &st) != 0) {
    return Status::Error(ErrorCode::IoError, "path does not exist: " + path_or_dir);
  }
  ShardedSafetensors out;
  if (!S_ISDIR(st.st_mode)) {
    auto sf = SafetensorsFile::open(path_or_dir);
    if (!sf.ok()) return sf.status();
    for (const auto& [k, _] : sf.value().tensors()) out.key_to_shard_[k] = 0;
    out.shards_.push_back(std::move(sf.value()));
    return out;
  }

  std::string index_path = path_or_dir + "/model.safetensors.index.json";
  std::ifstream ifs(index_path);
  if (!ifs) {
    std::string single_path = path_or_dir + "/model.safetensors";
    return ShardedSafetensors::open(single_path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  auto parsed = parse_json(oss.str());
  if (!parsed.ok()) return parsed.status();
  if (!parsed.value().is_object() || !parsed.value().contains("weight_map")) {
    return Status::Error(ErrorCode::InvalidArg, "invalid safetensors index: " + index_path);
  }

  std::unordered_map<std::string, size_t> shard_idx;
  for (const auto& [tkey, sval] : parsed.value()["weight_map"].as_object()) {
    const std::string rel = sval.as_string();
    auto it = shard_idx.find(rel);
    size_t idx = 0;
    if (it == shard_idx.end()) {
      auto sf = SafetensorsFile::open(path_or_dir + "/" + rel);
      if (!sf.ok()) return sf.status();
      idx = out.shards_.size();
      shard_idx[rel] = idx;
      out.shards_.push_back(std::move(sf.value()));
    } else {
      idx = it->second;
    }
    out.key_to_shard_[tkey] = idx;
  }
  return out;
}

bool ShardedSafetensors::contains(const std::string& name) const {
  return key_to_shard_.count(name) > 0;
}

const TensorInfo* ShardedSafetensors::info(const std::string& name) const {
  auto it = key_to_shard_.find(name);
  if (it == key_to_shard_.end()) return nullptr;
  return shards_[it->second].info(name);
}

const uint8_t* ShardedSafetensors::data_ptr(const std::string& name) const {
  auto it = key_to_shard_.find(name);
  if (it == key_to_shard_.end()) return nullptr;
  return shards_[it->second].data_ptr(name);
}

}  // namespace finfer
