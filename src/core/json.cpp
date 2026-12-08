#include "finfer/core/json.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace finfer {
namespace {

class Parser {
 public:
  explicit Parser(std::string_view s) : s_(s) {}

  Result<JsonValue> parse() {
    skip_ws();
    auto v = parse_value();
    if (!v.ok()) return v;
    skip_ws();
    if (pos_ != s_.size()) return Status::Error(ErrorCode::InvalidArg, "trailing characters in JSON");
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  bool consume(char c) {
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }

  Result<JsonValue> parse_value() {
    skip_ws();
    if (pos_ >= s_.size()) return Status::Error(ErrorCode::InvalidArg, "unexpected EOF in JSON");
    char c = s_[pos_];
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      auto str = parse_string();
      if (!str.ok()) return str.status();
      return JsonValue(std::move(str.value()));
    }
    if (c == 't' && s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return JsonValue(true);
    }
    if (c == 'f' && s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return JsonValue(false);
    }
    if (c == 'n' && s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return JsonValue(nullptr);
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
    return Status::Error(ErrorCode::InvalidArg, "unexpected token in JSON");
  }

  Result<std::string> parse_string() {
    if (pos_ >= s_.size() || s_[pos_] != '"') return Status::Error(ErrorCode::InvalidArg, "expected string");
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) return Status::Error(ErrorCode::InvalidArg, "unterminated escape");
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: return Status::Error(ErrorCode::InvalidArg, "unsupported JSON escape");
        }
      } else {
        out.push_back(c);
      }
    }
    return Status::Error(ErrorCode::InvalidArg, "unterminated string");
  }

  Result<JsonValue> parse_number() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      return Status::Error(ErrorCode::InvalidArg, "invalid JSON number");
    }
    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        return Status::Error(ErrorCode::InvalidArg, "invalid fractional JSON number");
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        return Status::Error(ErrorCode::InvalidArg, "invalid exponent in JSON number");
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    std::string token(s_.substr(start, pos_ - start));
    char* end = nullptr;
    double val = std::strtod(token.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
      return Status::Error(ErrorCode::InvalidArg, "non-finite JSON number");
    }
    return JsonValue(val);
  }

  Result<JsonValue> parse_array() {
    ++pos_;
    JsonValue::Array arr;
    if (consume(']')) return JsonValue(std::move(arr));
    while (true) {
      auto v = parse_value();
      if (!v.ok()) return v;
      arr.push_back(std::move(v.value()));
      if (consume(']')) return JsonValue(std::move(arr));
      if (!consume(',')) return Status::Error(ErrorCode::InvalidArg, "expected ',' or ']' in array");
    }
  }

  Result<JsonValue> parse_object() {
    ++pos_;
    JsonValue::Object obj;
    if (consume('}')) return JsonValue(std::move(obj));
    while (true) {
      skip_ws();
      auto key = parse_string();
      if (!key.ok()) return key.status();
      if (!consume(':')) return Status::Error(ErrorCode::InvalidArg, "expected ':' in object");
      auto val = parse_value();
      if (!val.ok()) return val;
      obj[std::move(key.value())] = std::move(val.value());
      if (consume('}')) return JsonValue(std::move(obj));
      if (!consume(',')) return Status::Error(ErrorCode::InvalidArg, "expected ',' or '}' in object");
    }
  }

  std::string_view s_;
  size_t pos_ = 0;
};

void write_escaped(std::ostringstream& os, const std::string& s) {
  os << '"';
  for (char c : s) {
    switch (c) {
      case '"': os << "\\\""; break;
      case '\\': os << "\\\\"; break;
      case '\n': os << "\\n"; break;
      case '\r': os << "\\r"; break;
      case '\t': os << "\\t"; break;
      default: os << c; break;
    }
  }
  os << '"';
}

void dump_impl(std::ostringstream& os, const JsonValue& v, int indent, int depth) {
  auto nl = [&](int d) {
    if (indent >= 0) os << '\n' << std::string(static_cast<size_t>(indent * d), ' ');
  };
  if (v.is_null()) {
    os << "null";
  } else if (v.is_bool()) {
    os << (v.as_bool() ? "true" : "false");
  } else if (v.is_number()) {
    double d = v.as_double();
    if (std::floor(d) == d && std::fabs(d) < 9e15) {
      os << static_cast<int64_t>(d);
    } else {
      os << std::setprecision(12) << d;
    }
  } else if (v.is_string()) {
    write_escaped(os, v.as_string());
  } else if (v.is_array()) {
    const auto& arr = v.as_array();
    os << '[';
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) os << ',';
      if (indent >= 0) nl(depth + 1);
      dump_impl(os, arr[i], indent, depth + 1);
    }
    if (!arr.empty() && indent >= 0) nl(depth);
    os << ']';
  } else if (v.is_object()) {
    const auto& obj = v.as_object();
    os << '{';
    size_t i = 0;
    for (const auto& [k, val] : obj) {
      if (i++ > 0) os << ',';
      if (indent >= 0) nl(depth + 1);
      write_escaped(os, k);
      os << (indent >= 0 ? ": " : ":");
      dump_impl(os, val, indent, depth + 1);
    }
    if (!obj.empty() && indent >= 0) nl(depth);
    os << '}';
  }
}

}  // namespace

const std::string& JsonValue::as_string() const {
  static const std::string empty;
  return is_string() ? std::get<std::string>(data_) : empty;
}

const JsonValue::Array& JsonValue::as_array() const {
  static const Array empty;
  return is_array() ? std::get<Array>(data_) : empty;
}

const JsonValue::Object& JsonValue::as_object() const {
  static const Object empty;
  return is_object() ? std::get<Object>(data_) : empty;
}

const JsonValue& JsonValue::operator[](const std::string& k) const {
  static const JsonValue null_val;
  if (!is_object()) return null_val;
  const auto& obj = std::get<Object>(data_);
  auto it = obj.find(k);
  return it == obj.end() ? null_val : it->second;
}

Result<JsonValue> parse_json(std::string_view input) { return Parser(input).parse(); }

std::string dump_json(const JsonValue& value, int indent) {
  std::ostringstream os;
  dump_impl(os, value, indent, 0);
  return os.str();
}

}  // namespace finfer
