#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"
#include "finfer/runtime/shm_ipc.hpp"

namespace {

volatile sig_atomic_t g_stop = 0;
void handle_sig(int) { g_stop = 1; }

int run_worker_process(const std::string& sock_path, const std::string& weights_path,
                       int gpu_id, finfer::cuda::Qwen35KernelConfig kcfg) {
  auto eng_res = finfer::cuda::Qwen35CudaEngine::load(weights_path, gpu_id, /*max_seqs=*/16, /*max_ctx=*/2048, kcfg);
  if (!eng_res.ok()) {
    std::cerr << "[worker] failed to load model: " << eng_res.status().message << "\n";
    return 1;
  }
  auto& eng = *eng_res.value();

  auto cfd = finfer::runtime::uds_connect(sock_path);
  if (!cfd.ok()) {
    std::cerr << "[worker] UDS connect failed: " << cfd.status().message << "\n";
    return 2;
  }
  auto shm_name = finfer::runtime::uds_recv_str(cfd.value());
  if (!shm_name.ok()) return 3;
  auto ch_res = finfer::runtime::ShmIpcChannel::attach_worker(shm_name.value());
  if (!ch_res.ok()) return 4;
  finfer::runtime::uds_send_str(cfd.value(), "READY");
  ::close(cfd.value());

  auto& ch = ch_res.value();
  while (true) {
    auto ord_res = ch.worker_wait_order();
    if (!ord_res.ok()) {
      std::cerr << "[worker] exiting: " << ord_res.status().message << "\n";
      return 0;
    }
    const auto& ord = ord_res.value();
    finfer::runtime::ShmAnswer ans{};
    ans.step_id = ord.step_id;
    auto t0 = std::chrono::steady_clock::now();
    if (ord.op == finfer::runtime::ShmOpCode::Shutdown) {
      (void)ch.worker_post_answer(ans);
      return 0;
    } else if (ord.op == finfer::runtime::ShmOpCode::ResetSlot) {
      auto st = eng.reset_slot(ord.slot_id);
      ans.status_code = st.ok() ? 0 : 1;
    } else if (ord.op == finfer::runtime::ShmOpCode::Prefill) {
      std::vector<int32_t> toks(ord.token_ids, ord.token_ids + ord.num_tokens);
      auto st = eng.prefill(ord.slot_id, toks, ord.start_pos, true);
      if (st.ok()) {
        auto ids = eng.read_argmax_batch(1);
        if (ids.ok()) {
          ans.count = 1;
          ans.out_tokens[0] = ids.value()[0];
        }
      } else {
        ans.status_code = 1;
      }
    } else if (ord.op == finfer::runtime::ShmOpCode::DecodeBatch) {
      std::vector<int> slots(ord.slots, ord.slots + ord.batch_size);
      std::vector<int32_t> toks(ord.token_ids, ord.token_ids + ord.batch_size);
      std::vector<int> pos(ord.positions, ord.positions + ord.batch_size);
      auto st = eng.decode_batch(slots, toks, pos);
      if (st.ok()) {
        auto ids = eng.read_argmax_batch(ord.batch_size);
        if (ids.ok()) {
          ans.count = ord.batch_size;
          for (int i = 0; i < ord.batch_size; ++i) ans.out_tokens[i] = ids.value()[i];
        }
      } else {
        ans.status_code = 1;
      }
    }
    ans.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (auto ps = ch.worker_post_answer(ans); !ps.ok()) {
      std::cerr << "[worker] post answer failed: " << ps.message << "\n";
      return 1;
    }
  }
}

void send_http(int fd, int code, const std::string& body) {
  const char* reason = (code == 200) ? " OK"
                     : (code == 503) ? " Service Unavailable"
                     : (code == 500) ? " Internal Server Error"
                                     : " Bad Request";
  std::ostringstream os;
  os << "HTTP/1.1 " << code << reason << "\r\n"
     << "Content-Type: application/json\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << "Connection: close\r\n\r\n"
     << body;
  std::string s = os.str();
  (void)::send(fd, s.data(), s.size(), 0);
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights = "/home/lzy/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors";
  int port = 18080;
  int gpu = 0;
  int ipc_timeout_ms = 30000;
  bool optimized = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
    else if (a == "--ipc-timeout-ms" && i + 1 < argc) ipc_timeout_ms = std::stoi(argv[++i]);
    else if (a == "--baseline") optimized = false;
    else if (a == "--optimized") optimized = true;
  }

  const auto kcfg = optimized ? finfer::cuda::Qwen35KernelConfig::optimized()
                              : finfer::cuda::Qwen35KernelConfig::baseline();
  const std::string sock = "/tmp/finfer_serve_" + std::to_string(getpid()) + ".sock";
  const std::string shm = "/finfer_serve_" + std::to_string(getpid()) + "_r0";

  auto lfd = finfer::runtime::uds_listen(sock);
  if (!lfd.ok()) {
    std::cerr << lfd.status().message << "\n";
    return 1;
  }
  auto ch_res = finfer::runtime::ShmIpcChannel::create_head(shm);
  if (!ch_res.ok()) {
    std::cerr << ch_res.status().message << "\n";
    return 1;
  }
  auto& ch = ch_res.value();

  // One-process-per-card: fork GPU worker process!
  pid_t worker_pid = fork();
  if (worker_pid < 0) {
    std::cerr << "fork() failed\n";
    return 1;
  }
  if (worker_pid == 0) {
    ::close(lfd.value());
    return run_worker_process(sock, weights, gpu, kcfg);
  }
  ch.set_peer_pid(worker_pid);

  auto wfd = finfer::runtime::uds_accept_one(lfd.value(), ipc_timeout_ms);
  if (!wfd.ok()) {
    std::cerr << "worker handshake accept failed: " << wfd.status().message << "\n";
    ::close(lfd.value());
    ::unlink(sock.c_str());
    return 1;
  }
  finfer::runtime::uds_send_str(wfd.value(), shm);
  auto ack = finfer::runtime::uds_recv_str(wfd.value(), ipc_timeout_ms);
  ::close(wfd.value());
  ::close(lfd.value());
  ::unlink(sock.c_str());
  if (!ack.ok() || ack.value() != "READY") {
    std::cerr << "worker READY failed: " << (ack.ok() ? ack.value() : ack.status().message) << "\n";
    return 1;
  }

  auto ipc_call = [&](const finfer::runtime::ShmOrder& ord) -> finfer::Result<finfer::runtime::ShmAnswer> {
    if (auto s = ch.head_submit(ord, ipc_timeout_ms); !s.ok()) return s;
    return ch.head_wait_answer(ipc_timeout_ms);
  };

  // Bind pure-C++ POSIX HTTP server (zero Python GIL)
  std::signal(SIGINT, handle_sig);
  std::signal(SIGTERM, handle_sig);
  int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(sfd, 32) != 0) {
    std::cerr << "HTTP bind/listen failed on port " << port << "\n";
    return 1;
  }

  std::cout << "finfer-serve ready on http://127.0.0.1:" << port
            << " (model=qwen35-0.8b, worker_pid=" << worker_pid
            << ", kernels=" << (optimized ? "optimized" : "baseline") << ")\n"
            << std::flush;

  uint64_t step_id = 1;
  uint64_t total_reqs = 0;

  // ponytail: single-connection accept loop; upgrade to epoll + finfer-agentx continuous batching for multi-client HTTP.
  while (!g_stop) {
    int cfd = ::accept(sfd, nullptr, nullptr);
    if (cfd < 0) continue;
    char buf[16384];
    ssize_t n = ::recv(cfd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) {
      ::close(cfd);
      continue;
    }
    buf[n] = '\0';
    std::string req_str(buf, static_cast<size_t>(n));

    if (req_str.rfind("GET /health", 0) == 0) {
      if (ch.peer_dead()) {
        send_http(cfd, 503, R"({"status":"unhealthy","error":"worker_dead"})");
      } else {
        send_http(cfd, 200, R"({"status":"ok","engine":"finfer-serve","model":"qwen35-0.8b"})");
      }
    } else if (req_str.rfind("GET /v1/models", 0) == 0) {
      send_http(cfd, 200, R"({"object":"list","data":[{"id":"qwen35-0.8b","object":"model"}]})");
    } else if (req_str.rfind("POST /v1/completions", 0) == 0) {
      auto body_pos = req_str.find("\r\n\r\n");
      std::string body = (body_pos != std::string::npos) ? req_str.substr(body_pos + 4) : "";
      auto parsed = finfer::parse_json(body);
      if (!parsed.ok() || !parsed.value().is_object()) {
        send_http(cfd, 400, R"({"error":"invalid json"})");
      } else {
        const auto& obj = parsed.value();
        std::vector<int32_t> prompt_ids;
        if (obj.contains("prompt_ids") && obj["prompt_ids"].is_array()) {
          for (const auto& v : obj["prompt_ids"].as_array()) prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
        } else {
          prompt_ids = {760, 6511, 314, 9338, 369};  // default: "The capital of France is"
        }
        int max_tokens = obj.contains("max_tokens") ? static_cast<int>(obj["max_tokens"].as_int(12)) : 12;

        auto fail_ipc = [&](const finfer::Status& st) {
          finfer::JsonValue::Object err;
          err["error"] = st.message;
          send_http(cfd, 503, finfer::dump_json(finfer::JsonValue(std::move(err))));
          if (ch.peer_dead()) g_stop = 1;
        };

        // 1. Reset slot 0
        finfer::runtime::ShmOrder reset_ord{};
        reset_ord.step_id = step_id++;
        reset_ord.op = finfer::runtime::ShmOpCode::ResetSlot;
        reset_ord.slot_id = 0;
        auto reset_res = ipc_call(reset_ord);
        if (!reset_res.ok()) {
          fail_ipc(reset_res.status());
          ::close(cfd);
          continue;
        }

        // 2. Prefill prompt
        finfer::runtime::ShmOrder pref_ord{};
        pref_ord.step_id = step_id++;
        pref_ord.op = finfer::runtime::ShmOpCode::Prefill;
        pref_ord.slot_id = 0;
        pref_ord.start_pos = 0;
        pref_ord.num_tokens = static_cast<int32_t>(std::min<size_t>(prompt_ids.size(), finfer::runtime::kIpcMaxTokens));
        for (int i = 0; i < pref_ord.num_tokens; ++i) pref_ord.token_ids[i] = prompt_ids[i];
        auto pref_res = ipc_call(pref_ord);
        if (!pref_res.ok()) {
          fail_ipc(pref_res.status());
          ::close(cfd);
          continue;
        }
        const auto& pref_ans = pref_res.value();
        double ttft_ms = pref_ans.elapsed_us / 1000.0;

        std::vector<int32_t> out_ids;
        if (pref_ans.count > 0) out_ids.push_back(pref_ans.out_tokens[0]);

        // 3. Decode loop (CUDA-Graphed via SHM IPC!)
        double decode_us_sum = 0.0;
        int pos = pref_ord.num_tokens;
        bool decode_ok = true;
        for (int s = 1; s < max_tokens && !out_ids.empty(); ++s) {
          finfer::runtime::ShmOrder dec_ord{};
          dec_ord.step_id = step_id++;
          dec_ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
          dec_ord.batch_size = 1;
          dec_ord.slots[0] = 0;
          dec_ord.token_ids[0] = out_ids.back();
          dec_ord.positions[0] = pos++;
          auto dec_res = ipc_call(dec_ord);
          if (!dec_res.ok()) {
            fail_ipc(dec_res.status());
            decode_ok = false;
            break;
          }
          const auto& dec_ans = dec_res.value();
          decode_us_sum += dec_ans.elapsed_us;
          if (dec_ans.count > 0) out_ids.push_back(dec_ans.out_tokens[0]);
        }
        if (!decode_ok) {
          ::close(cfd);
          continue;
        }
        double tpot_ms = (max_tokens > 1) ? (decode_us_sum / 1000.0 / (max_tokens - 1)) : 0.0;
        ++total_reqs;

        finfer::JsonValue::Array arr;
        for (int32_t id : out_ids) arr.emplace_back(static_cast<int64_t>(id));
        finfer::JsonValue::Object resp;
        resp["id"] = "cmpl-" + std::to_string(total_reqs);
        resp["model"] = "qwen35-0.8b";
        resp["token_ids"] = std::move(arr);
        resp["ttft_ms"] = ttft_ms;
        resp["tpot_ms"] = tpot_ms;
        send_http(cfd, 200, finfer::dump_json(finfer::JsonValue(std::move(resp))));
      }
    } else {
      send_http(cfd, 400, R"({"error":"unknown endpoint"})");
    }
    ::close(cfd);
  }

  ::close(sfd);
  if (!ch.peer_dead()) {
    finfer::runtime::ShmOrder bye{};
    bye.op = finfer::runtime::ShmOpCode::Shutdown;
    if (ch.head_submit(bye, 2000).ok()) {
      (void)ch.head_wait_answer(2000);
    }
  }
  ch.close();
  int st = 0;
  waitpid(worker_pid, &st, 0);
  return 0;
}
