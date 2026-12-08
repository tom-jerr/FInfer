#include <string>

#include "server/qwen35_08b_bf16/traits.hpp"
#include "server/qwen3_06b_bf16/traits.hpp"
#include "server/qwen3_06b_w8a8/traits.hpp"

namespace {

std::string detect_model_type(const std::string& model_dir) {
  std::string cfg_txt = finfer::server::detail::read_text_file(model_dir + "/config.json");
  if (cfg_txt.empty()) return "qwen35-0.8b-bf16";
  auto parsed = finfer::parse_json(cfg_txt);
  if (!parsed.ok() || !parsed.value().is_object()) return "qwen35-0.8b-bf16";
  const auto& obj = parsed.value();
  if (obj.contains("model_type") && obj["model_type"].is_string() &&
      obj["model_type"].as_string() == "qwen3") {
    if (obj.contains("quantization_config") && obj["quantization_config"].is_object()) {
      return "qwen3-0.6b-w8a8";
    }
    return "qwen3-0.6b-bf16";
  }
  return "qwen35-0.8b-bf16";
}

}  // namespace

// Auto-dispatching compatibility wrapper. Dedicated per-(model, quant) binaries under server/:
//   - build/finfer-serve-qwen3-06b-w8a8   (server/qwen3_06b_w8a8/)
//   - build/finfer-serve-qwen3-06b-bf16   (server/qwen3_06b_bf16/)
//   - build/finfer-serve-qwen35-08b-bf16  (server/qwen35_08b_bf16/)
int main(int argc, char** argv) {
  std::string model_dir = "/home/lzy/models/qwen3.5-0.8B";
  std::string model_type = "auto";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--model-type" && i + 1 < argc) model_type = argv[++i];
  }
  if (model_type == "auto") model_type = detect_model_type(model_dir);
  if (model_type == "qwen3-0.6b-w8a8" || model_type == "qwen3-w8a8") {
    return finfer::server::run_serve_main<finfer::server::Qwen3_06B_W8A8_Traits>(argc, argv);
  }
  if (model_type == "qwen3-0.6b-bf16" || model_type == "qwen3-bf16") {
    return finfer::server::run_serve_main<finfer::server::Qwen3_06B_BF16_Traits>(argc, argv);
  }
  return finfer::server::run_serve_main<finfer::server::Qwen35_08B_BF16_Traits>(argc, argv);
}
