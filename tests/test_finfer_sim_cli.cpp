#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "test_util.hpp"
#include "finfer/core/json.hpp"

namespace {

std::string run_capture(const std::string& cmd, int& exit_code) {
  FILE* pipe = popen(cmd.c_str(), "r");
  FINFER_CHECK(pipe != nullptr);
  std::string out;
  char buf[512];
  while (fgets(buf, sizeof(buf), pipe) != nullptr) out += buf;
  int st = pclose(pipe);
  exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  return out;
}

}  // namespace

FINFER_TEST(finfer_sim_cli_plan_and_trace_e2e) {
  const std::string bin = FINFER_BINARY_DIR "/finfer-sim";
  const std::string prof = FINFER_SOURCE_DIR "/profiles/rtx4090_sm89_analytical.json";
  const std::string trace = FINFER_SOURCE_DIR "/tests/fixtures/sample_agent_trace.jsonl";
  const std::string wl_out = FINFER_BINARY_DIR "/test_cli_workload.toml";

  // 1. --plan mode
  int rc = -1;
  std::string plan_out = run_capture(bin + " --model qwen35-35b-a3b --profile " + prof + " --plan --max-cards 4 --json", rc);
  FINFER_CHECK_EQ(rc, 0);
  auto plan_json = finfer::parse_json(plan_out);
  FINFER_CHECK(plan_json.ok());
  FINFER_CHECK(!plan_json.value()["recommendations"].as_array().empty());
  FINFER_CHECK_EQ(plan_json.value()["recommendations"].as_array()[0]["feasible"].as_bool(), true);

  // 2. --trace mode + workload.toml export
  std::string trace_out = run_capture(
      bin + " --model qwen35-35b-a3b --profile " + prof + " --trace " + trace + " --cards 1 --out-workload " + wl_out + " --json", rc);
  FINFER_CHECK_EQ(rc, 0);
  auto tr_json = finfer::parse_json(trace_out);
  FINFER_CHECK(tr_json.ok());
  FINFER_CHECK_EQ(tr_json.value()["completed_requests"].as_u64(), 6u);
  FINFER_CHECK(tr_json.value()["prefix_hit_rate"].as_double() > 0.2);
  FINFER_CHECK(tr_json.value()["ttft_p50_ms"].as_double() > 0.0);

  std::ifstream ifs(wl_out);
  FINFER_CHECK(static_cast<bool>(ifs));
  std::ostringstream oss;
  oss << ifs.rdbuf();
  FINFER_CHECK(oss.str().find("[[sweep]]") != std::string::npos);
}
