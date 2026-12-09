// Immutable symmetric correctness, regression, and A/B benchmark harness for gdn_int8_q8kv8.
// Do NOT edit after tuning begins.

#include "gdn_abi.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using bf16 = __nv_bfloat16;

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t err = (expr);                                                          \
    if (err != cudaSuccess) {                                                          \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__,   \
              __LINE__);                                                               \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)

struct ErrMetrics {
  double cos_sim = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  bool has_nan_inf = false;
};

// Independent FP32 recurrent ground-truth oracle (runs on CPU for complete isolation).
void gdn_cpu_oracle(const std::vector<bf16>& qkv, const std::vector<bf16>& ab,
                    const std::vector<float>& A_log, const std::vector<bf16>& dt_bias,
                    const std::vector<float>& S_in, std::vector<float>& S_out,
                    std::vector<float>& O_ref, int T, int H, int D) {
  S_out = S_in;
  O_ref.assign(static_cast<size_t>(T) * H * D, 0.0f);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

  std::vector<float> q(D), k(D), v(D), m(D), delta(D);
  for (int h = 0; h < H; ++h) {
    float* S = S_out.data() + static_cast<size_t>(h) * D * D;
    const float neg_exp_a = -std::exp(A_log[h]);
    const float dtb = __bfloat162float(dt_bias[h]);
    for (int t = 0; t < T; ++t) {
      const bf16* row = qkv.data() + static_cast<size_t>(t) * (3 * H * D);
      float q2 = 0.0f, k2 = 0.0f;
      for (int d = 0; d < D; ++d) {
        q[d] = __bfloat162float(row[h * D + d]);
        k[d] = __bfloat162float(row[H * D + h * D + d]);
        v[d] = __bfloat162float(row[2 * H * D + h * D + d]);
        q2 += q[d] * q[d];
        k2 += k[d] * k[d];
      }
      float qs = 1.0f / std::sqrt(q2 + 1e-6f) * inv_sqrt_d;
      float ks = 1.0f / std::sqrt(k2 + 1e-6f);
      for (int d = 0; d < D; ++d) {
        q[d] *= qs;
        k[d] *= ks;
      }
      const bf16* ab_row = ab.data() + static_cast<size_t>(t) * (2 * H);
      float a = __bfloat162float(ab_row[h]);
      float bv = __bfloat162float(ab_row[H + h]);
      float x = a + dtb;
      float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
      float dec = std::exp(neg_exp_a * sp);
      float bet = 1.0f / (1.0f + std::exp(-bv));

      for (int j = 0; j < D; ++j) {
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += S[i * D + j] * k[i];
        m[j] = acc * dec;
        delta[j] = (v[j] - m[j]) * bet;
      }
      float* o_dst = O_ref.data() + (static_cast<size_t>(t) * H + h) * D;
      for (int j = 0; j < D; ++j) {
        float o_acc = 0.0f;
        for (int i = 0; i < D; ++i) {
          float s_new = S[i * D + j] * dec + k[i] * delta[j];
          S[i * D + j] = s_new;
          o_acc += s_new * q[i];
        }
        o_dst[j] = o_acc;
      }
    }
  }
}

ErrMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
  ErrMetrics m;
  double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    float g = got[i];
    float r = ref[i];
    if (!std::isfinite(g)) {
      m.has_nan_inf = true;
      return m;
    }
    double d = static_cast<double>(g) - static_cast<double>(r);
    dot += static_cast<double>(g) * static_cast<double>(r);
    ng += static_cast<double>(g) * static_cast<double>(g);
    nr += static_cast<double>(r) * static_cast<double>(r);
    diff2 += d * d;
    m.max_abs = std::max(m.max_abs, std::abs(d));
  }
  double denom = std::sqrt(ng) * std::sqrt(nr);
  m.cos_sim = (denom > 1e-12) ? (dot / denom) : 1.0;
  m.rel_l2 = (nr > 1e-12) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
  return m;
}

struct TestCase {
  std::string name;
  int T;
  int H;
  bool nonzero_init_s;
  bool inject_zero_row;
  uint32_t seed;
};

void fill_case(const TestCase& tc, int D, std::vector<bf16>& qkv, std::vector<bf16>& ab,
               std::vector<float>& A_log, std::vector<bf16>& dt_bias, std::vector<float>& S_in) {
  std::mt19937 rng(tc.seed);
  std::normal_distribution<float> norm(0.0f, 0.5f);
  std::uniform_real_distribution<float> u_alog(-3.5f, -1.0f);
  std::uniform_real_distribution<float> u_ab(-1.5f, 1.0f);

  qkv.resize(static_cast<size_t>(tc.T) * 3 * tc.H * D);
  for (auto& x : qkv) x = __float2bfloat16(norm(rng));
  if (tc.inject_zero_row && tc.T > 0) {
    int zt = tc.T / 2;
    for (int i = 0; i < 3 * tc.H * D; ++i) {
      qkv[static_cast<size_t>(zt) * 3 * tc.H * D + i] = __float2bfloat16(0.0f);
    }
  }
  ab.resize(static_cast<size_t>(tc.T) * 2 * tc.H);
  for (auto& x : ab) x = __float2bfloat16(u_ab(rng));
  A_log.resize(tc.H);
  dt_bias.resize(tc.H);
  for (int h = 0; h < tc.H; ++h) {
    A_log[h] = u_alog(rng);
    dt_bias[h] = __float2bfloat16(u_ab(rng) * 0.5f);
  }
  S_in.assign(static_cast<size_t>(tc.H) * D * D, 0.0f);
  if (tc.nonzero_init_s) {
    for (auto& x : S_in) x = norm(rng) * 0.1f;
  }
}

bool run_correctness_case(const TestCase& tc, bool check_solution, cublasHandle_t cublas,
                          cudaStream_t stream) {
  const int D = finfer_kda::kGdnHeadDim;
  std::vector<bf16> h_qkv, h_ab, h_dt;
  std::vector<float> h_alog, h_Sin, h_Sref, h_Oref;
  fill_case(tc, D, h_qkv, h_ab, h_alog, h_dt, h_Sin);
  gdn_cpu_oracle(h_qkv, h_ab, h_alog, h_dt, h_Sin, h_Sref, h_Oref, tc.T, tc.H, D);

  bf16 *d_qkv, *d_ab, *d_dt, *d_O;
  float *d_alog, *d_S;
  CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(bf16)));
  CUDA_CHECK(cudaMalloc(&d_ab, h_ab.size() * sizeof(bf16)));
  CUDA_CHECK(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(bf16)));
  CUDA_CHECK(cudaMalloc(&d_S, h_Sin.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_O, static_cast<size_t>(tc.T) * tc.H * D * sizeof(bf16)));

  CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ab, h_ab.data(), h_ab.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_S, h_Sin.data(), h_Sin.size() * sizeof(float), cudaMemcpyHostToDevice));

  size_t ws_bytes = check_solution
                        ? finfer_kda::gdn_solution_workspace_bytes(tc.T, tc.H, D)
                        : finfer_kda::gdn_baseline_workspace_bytes(tc.T, tc.H, D);
  void* d_ws = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ws, std::max<size_t>(ws_bytes, 256)));

  if (check_solution) {
    finfer_kda::gdn_solution_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, tc.T, tc.H, D, d_ws, ws_bytes,
                                 cublas, stream);
  } else {
    finfer_kda::gdn_baseline_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, tc.T, tc.H, D, d_ws, ws_bytes,
                                 cublas, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<bf16> h_O_bf16(static_cast<size_t>(tc.T) * tc.H * D);
  std::vector<float> h_S_got(h_Sin.size());
  CUDA_CHECK(cudaMemcpy(h_O_bf16.data(), d_O, h_O_bf16.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_S_got.data(), d_S, h_S_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

  std::vector<float> h_O_got(h_O_bf16.size());
  for (size_t i = 0; i < h_O_bf16.size(); ++i) h_O_got[i] = __bfloat162float(h_O_bf16[i]);

  ErrMetrics mo = compare_f32(h_O_got, h_Oref);
  ErrMetrics ms = compare_f32(h_S_got, h_Sref);

  bool ok = !mo.has_nan_inf && !ms.has_nan_inf && mo.cos_sim >= 0.995 && mo.rel_l2 <= 0.08 &&
            ms.cos_sim >= 0.995 && ms.rel_l2 <= 0.08;
  printf("  [%s] %-20s (T=%4d, H=%2d) | O: cos=%.5f relL2=%.4f | S: cos=%.5f relL2=%.4f\n",
         ok ? "PASS" : "FAIL", tc.name.c_str(), tc.T, tc.H, mo.cos_sim, mo.rel_l2, ms.cos_sim,
         ms.rel_l2);

  CUDA_CHECK(cudaFree(d_ws));
  CUDA_CHECK(cudaFree(d_O));
  CUDA_CHECK(cudaFree(d_S));
  CUDA_CHECK(cudaFree(d_dt));
  CUDA_CHECK(cudaFree(d_alog));
  CUDA_CHECK(cudaFree(d_ab));
  CUDA_CHECK(cudaFree(d_qkv));
  return ok;
}

void run_profile_single(bool solution, int T, int H, cublasHandle_t cublas, cudaStream_t stream) {
  const int D = finfer_kda::kGdnHeadDim;
  TestCase tc{"profile", T, H, true, false, 1234};
  std::vector<bf16> h_qkv, h_ab, h_dt;
  std::vector<float> h_alog, h_Sin;
  fill_case(tc, D, h_qkv, h_ab, h_alog, h_dt, h_Sin);

  bf16 *d_qkv, *d_ab, *d_dt, *d_O;
  float *d_alog, *d_S;
  CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(bf16)));
  CUDA_CHECK(cudaMalloc(&d_ab, h_ab.size() * sizeof(bf16)));
  CUDA_CHECK(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(bf16)));
  CUDA_CHECK(cudaMalloc(&d_S, h_Sin.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_O, static_cast<size_t>(T) * H * D * sizeof(bf16)));
  CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ab, h_ab.data(), h_ab.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(bf16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_S, h_Sin.data(), h_Sin.size() * sizeof(float), cudaMemcpyHostToDevice));

  size_t ws_bytes = solution ? finfer_kda::gdn_solution_workspace_bytes(T, H, D)
                             : finfer_kda::gdn_baseline_workspace_bytes(T, H, D);
  void* d_ws = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ws, std::max<size_t>(ws_bytes, 256)));

  // 1 warmup + 1 profiled launch
  for (int it = 0; it < 2; ++it) {
    CUDA_CHECK(cudaMemcpyAsync(d_S, h_Sin.data(), h_Sin.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    if (solution) {
      finfer_kda::gdn_solution_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, T, H, D, d_ws, ws_bytes,
                                   cublas, stream);
    } else {
      finfer_kda::gdn_baseline_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, T, H, D, d_ws, ws_bytes,
                                   cublas, stream);
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaFree(d_ws));
  CUDA_CHECK(cudaFree(d_O));
  CUDA_CHECK(cudaFree(d_S));
  CUDA_CHECK(cudaFree(d_dt));
  CUDA_CHECK(cudaFree(d_alog));
  CUDA_CHECK(cudaFree(d_ab));
  CUDA_CHECK(cudaFree(d_qkv));
}

void run_ab_benchmark(cublasHandle_t cublas, cudaStream_t stream) {
  const int D = finfer_kda::kGdnHeadDim;
  const int H = 16;
  const std::vector<int> prod_T = {64, 128, 256, 512, 1024, 2048};
  const int warmup = 6;
  const int iters = 30;

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  printf("\n=== Interleaved A/B CUDA-Event Benchmark (H=16, D=128, %d iters) ===\n", iters);
  printf("%-10s | %12s | %12s | %10s\n", "Shape (T)", "Baseline(ms)", "Solution(ms)", "Speedup");
  printf("-------------------------------------------------------\n");

  double log_sum = 0.0;
  for (int T : prod_T) {
    TestCase tc{"bench", T, H, true, false, static_cast<uint32_t>(100 + T)};
    std::vector<bf16> h_qkv, h_ab, h_dt;
    std::vector<float> h_alog, h_Sin;
    fill_case(tc, D, h_qkv, h_ab, h_alog, h_dt, h_Sin);

    bf16 *d_qkv, *d_ab, *d_dt, *d_O;
    float *d_alog, *d_S;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_ab, h_ab.size() * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_S, h_Sin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, static_cast<size_t>(T) * H * D * sizeof(bf16)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ab, h_ab.data(), h_ab.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_Sin.data(), h_Sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    size_t ws_b = finfer_kda::gdn_baseline_workspace_bytes(T, H, D);
    size_t ws_s = finfer_kda::gdn_solution_workspace_bytes(T, H, D);
    void *d_ws_b = nullptr, *d_ws_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws_b, std::max<size_t>(ws_b, 256)));
    CUDA_CHECK(cudaMalloc(&d_ws_s, std::max<size_t>(ws_s, 256)));

    for (int w = 0; w < warmup; ++w) {
      finfer_kda::gdn_baseline_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, T, H, D, d_ws_b, ws_b,
                                   cublas, stream);
      finfer_kda::gdn_solution_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, T, H, D, d_ws_s, ws_s,
                                   cublas, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> t_base(iters), t_sol(iters);
    for (int it = 0; it < iters; ++it) {
      CUDA_CHECK(cudaMemsetAsync(d_S, 0, h_Sin.size() * sizeof(float), stream));
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      finfer_kda::gdn_baseline_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, T, H, D, d_ws_b, ws_b,
                                   cublas, stream);
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      CUDA_CHECK(cudaEventElapsedTime(&t_base[it], ev0, ev1));

      CUDA_CHECK(cudaMemsetAsync(d_S, 0, h_Sin.size() * sizeof(float), stream));
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      finfer_kda::gdn_solution_run(d_qkv, d_ab, d_alog, d_dt, d_S, d_O, T, H, D, d_ws_s, ws_s,
                                   cublas, stream);
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      CUDA_CHECK(cudaEventElapsedTime(&t_sol[it], ev0, ev1));
    }

    std::sort(t_base.begin(), t_base.end());
    std::sort(t_sol.begin(), t_sol.end());
    float med_b = t_base[iters / 2];
    float med_s = t_sol[iters / 2];
    double sp = static_cast<double>(med_b) / static_cast<double>(med_s);
    log_sum += std::log(sp);
    printf("T=%-8d | %12.4f | %12.4f | %9.2fx\n", T, med_b, med_s, sp);

    CUDA_CHECK(cudaFree(d_ws_s));
    CUDA_CHECK(cudaFree(d_ws_b));
    CUDA_CHECK(cudaFree(d_O));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_alog));
    CUDA_CHECK(cudaFree(d_ab));
    CUDA_CHECK(cudaFree(d_qkv));
  }
  double geomean = std::exp(log_sum / static_cast<double>(prod_T.size()));
  printf("-------------------------------------------------------\n");
  printf("Geomean Speedup (6 production shapes): %.3fx\n", geomean);

  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaEventDestroy(ev0));
}

}  // namespace

int main(int argc, char** argv) {
  cublasHandle_t cublas;
  cublasCreate(&cublas);
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  if (argc >= 2 && std::string(argv[1]) == "--profile-baseline") {
    int T = (argc >= 3) ? std::atoi(argv[2]) : 512;
    run_profile_single(false, T, 16, cublas, stream);
    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "--profile-solution") {
    int T = (argc >= 3) ? std::atoi(argv[2]) : 512;
    run_profile_single(true, T, 16, cublas, stream);
    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    return 0;
  }

  std::vector<TestCase> cases = {
      // Production shapes
      {"prod_T64", 64, 16, false, false, 11},
      {"prod_T128", 128, 16, false, false, 12},
      {"prod_T256", 256, 16, true, false, 13},
      {"prod_T512", 512, 16, true, false, 14},
      {"prod_T1024", 1024, 16, false, false, 15},
      {"prod_T2048", 2048, 16, false, false, 16},
      // Canonical regression grid
      {"reg_T1_decode", 1, 16, true, false, 21},
      {"reg_T7_odd", 7, 3, true, false, 22},
      {"reg_T17_odd", 17, 5, true, false, 28},
      {"reg_T63_subchunk", 63, 7, false, false, 23},
      {"reg_T65_unaligned", 65, 16, true, false, 24},
      {"reg_T131_prime", 131, 7, true, false, 25},
      {"reg_T300_zero_row", 300, 16, true, true, 26},
      {"reg_H1_T128", 128, 1, true, false, 27},
  };

  printf("=== Baseline Correctness Check ===\n");
  bool all_ok = true;
  for (const auto& tc : cases) {
    all_ok &= run_correctness_case(tc, false, cublas, stream);
  }
  printf("\n=== Solution Correctness Check ===\n");
  for (const auto& tc : cases) {
    all_ok &= run_correctness_case(tc, true, cublas, stream);
  }

  if (!all_ok) {
    fprintf(stderr, "\nCORRECTNESS GATE FAILED! Benchmark skipped.\n");
    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    return 1;
  }

  run_ab_benchmark(cublas, stream);

  cudaStreamDestroy(stream);
  cublasDestroy(cublas);
  return 0;
}
