#include "server/qwen3_06b_bf16/traits.hpp"

int main(int argc, char** argv) {
  return finfer::server::run_serve_main<finfer::server::Qwen3_06B_BF16_Traits>(argc, argv);
}
