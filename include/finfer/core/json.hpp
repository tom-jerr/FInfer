#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

class JsonValue {
 public:
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue>;

  JsonValue() : data_(std::monostate{}) {}
  JsonValue(std::nullptr_t) : data_(std::monostate{}) {}
  JsonValue(bool b) : data_(b) {}
  JsonValue(int v) : data_(static_cast<double>(v)) {}
  JsonValue(int64_t v) : data_(static_cast<double>(v)) {}
  JsonValue(uint64_t v) : data_(static_cast<double>(v)) {}
  JsonValue(double v) : data_(v) {}
  JsonValue(const char* s) : data_(std::string(s)) {}
  JsonValue(std::string s) : data_(std::move(s)) {}
  JsonValue(Array a) : data_(std::move(a)) {}
  JsonValue(Object o) : data_(std::move(o)) {}

  bool is_null() const { return std::holds_alternative<std::monostate>(data_); }
  bool is_bool() const { return std::holds_alternative<bool>(data_); }
  bool is_number() const { return std::holds_alternative<double>(data_); }
  bool is_string() const { return std::holds_alternative<std::string>(data_); }
  bool is_array() const { return std::holds_alternative<Array>(data_); }
  bool is_object() const { return std::holds_alternative<Object>(data_); }

  bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(data_) : def; }
  double as_double(double def = 0.0) const { return is_number() ? std::get<double>(data_) : def; }
  int64_t as_int(int64_t def = 0) const { return is_number() ? static_cast<int64_t>(std::get<double>(data_)) : def; }
  uint64_t as_u64(uint64_t def = 0) const {
    return (is_number() && std::get<double>(data_) >= 0.0) ? static_cast<uint64_t>(std::get<double>(data_)) : def;
  }
  const std::string& as_string() const {
    static const std::string empty;
    return is_string() ? std::get<std::string>(data_) : empty;
  }
  const Array& as_array() const {
    static const Array empty;
    return is_array() ? std::get<Array>(data_) : empty;
  }
  const Object& as_object() const {
    static const Object empty;
    return is_object() ? std::get<Object>(data_) : empty;
  }

  bool contains(const std::string& k) const {
    return is_object() && std::get<Object>(data_).count(k) > 0;
  }

  const JsonValue& operator[](const std::string& k) const {
    static const JsonValue null_val;
    if (!is_object()) return null_val;
    const auto& obj = std::get<Object>(data_);
    auto it = obj.find(k);
    return it == obj.end() ? null_val : it->second;
  }

 private:
  std::variant<std::monostate, bool, double, std::string, Array, Object> data_;
};

Result<JsonValue> parse_json(std::string_view input);
std::string dump_json(const JsonValue& value, int indent = -1);

}  // namespace finfer
