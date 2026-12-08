#include "server/qwen35_08b_bf16/traits.hpp"

int main(int argc, char** argv) {
  return finfer::server::run_serve_main<finfer::server::Qwen35_08B_BF16_Traits>(argc, argv);
}
