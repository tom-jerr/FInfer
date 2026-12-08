#include "server/qwen3_06b_w8a8/traits.hpp"

int main(int argc, char** argv) {
  return finfer::server::run_serve_main<finfer::server::Qwen3_06B_W8A8_Traits>(argc, argv);
}
