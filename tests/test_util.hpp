#pragma once

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace finfer::test {

struct Case {
  const char* name;
  std::function<void()> fn;
};

inline std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    registry().push_back({name, std::move(fn)});
  }
};

struct Failure : std::exception {
  std::string msg;
  explicit Failure(std::string m) : msg(std::move(m)) {}
  const char* what() const noexcept override { return msg.c_str(); }
};

inline void fail(const char* file, int line, const std::string& msg) {
  std::ostringstream oss;
  oss << file << ":" << line << ": " << msg;
  throw Failure(oss.str());
}

}  // namespace finfer::test

#define FINFER_TEST(name)                                                       \
  static void finfer_test_fn_##name();                                          \
  static ::finfer::test::Registrar finfer_test_reg_##name(#name,                \
                                                          finfer_test_fn_##name); \
  static void finfer_test_fn_##name()

#define FINFER_CHECK(cond)                                              \
  do {                                                                  \
    if (!(cond)) ::finfer::test::fail(__FILE__, __LINE__, #cond);       \
  } while (false)

#define FINFER_CHECK_EQ(a, b)                                                   \
  do {                                                                          \
    const auto& finfer_a_ = (a);                                                \
    const auto& finfer_b_ = (b);                                                \
    if (!(finfer_a_ == finfer_b_)) {                                            \
      std::ostringstream oss_;                                                  \
      oss_ << #a " == " #b " (got " << finfer_a_ << " vs " << finfer_b_ << ")"; \
      ::finfer::test::fail(__FILE__, __LINE__, oss_.str());                     \
    }                                                                           \
  } while (false)

#define FINFER_CHECK_NEAR(a, b, eps)                                               \
  do {                                                                             \
    const double finfer_a_ = static_cast<double>(a);                               \
    const double finfer_b_ = static_cast<double>(b);                               \
    if (std::fabs(finfer_a_ - finfer_b_) > static_cast<double>(eps)) {             \
      std::ostringstream oss_;                                                     \
      oss_ << #a " ~= " #b " (got " << finfer_a_ << " vs " << finfer_b_ << ")";    \
      ::finfer::test::fail(__FILE__, __LINE__, oss_.str());                        \
    }                                                                              \
  } while (false)

int main() {
  int failed = 0;
  for (const auto& c : finfer::test::registry()) {
    try {
      c.fn();
      std::cout << "[PASS] " << c.name << "\n";
    } catch (const std::exception& e) {
      std::cerr << "[FAIL] " << c.name << ": " << e.what() << "\n";
      ++failed;
    }
  }
  std::cout << (finfer::test::registry().size() - static_cast<size_t>(failed)) << "/"
            << finfer::test::registry().size() << " tests passed\n";
  return failed == 0 ? 0 : 1;
}
