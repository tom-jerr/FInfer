#include "test_util.hpp"
#include "finfer/core/json.hpp"
#include "finfer/core/types.hpp"

FINFER_TEST(json_roundtrip_and_malformed_rejection) {
  auto parsed = finfer::parse_json(R"({"gpu":"RTX4090","vram_gb":24,"dims":[1,2,4],"ok":true})");
  FINFER_CHECK(parsed.ok());
  FINFER_CHECK_EQ(parsed.value()["gpu"].as_string(), "RTX4090");
  FINFER_CHECK_EQ(parsed.value()["vram_gb"].as_int(), 24);
  FINFER_CHECK_EQ(parsed.value()["dims"].as_array().size(), 3u);
  FINFER_CHECK_EQ(parsed.value()["ok"].as_bool(), true);

  auto dumped = finfer::dump_json(parsed.value());
  auto reparsed = finfer::parse_json(dumped);
  FINFER_CHECK(reparsed.ok());
  FINFER_CHECK_EQ(reparsed.value()["gpu"].as_string(), "RTX4090");

  FINFER_CHECK(!finfer::parse_json(R"({"unterminated": [1, 2)").ok());
  FINFER_CHECK(!finfer::parse_json("").ok());
  FINFER_CHECK(!finfer::parse_json("123 trailing").ok());
}

FINFER_TEST(dtype_and_state_desc_validation) {
  FINFER_CHECK_EQ(finfer::tensor_bytes(finfer::DType::BF16, 1024), 2048u);
  FINFER_CHECK_EQ(finfer::tensor_bytes(finfer::DType::FP8E4M3, 1024), 1024u);
  // MXFP4: 0.5 byte/elem data + 1 byte E8M0 scale per 32 elements -> 17 bytes for 32 elems
  FINFER_CHECK_EQ(finfer::tensor_bytes(finfer::DType::MXFP4, 32), 17u);
  FINFER_CHECK(!finfer::StateDesc::paged("kv", 0, 16).validate().ok());
  FINFER_CHECK(!finfer::StateDesc::paged("kv", 1024, 0).validate().ok());
  FINFER_CHECK(finfer::StateDesc::paged("kv", 1024, 16).validate().ok());
  FINFER_CHECK(finfer::StateDesc::per_seq_slot("gdn", 65536).validate().ok());
}
