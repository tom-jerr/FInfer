//! Hardware performance model bridge compatible with NVIDIA AISim (`aisim_core::perfmodel`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Step-level latency predictor consumed by [`crate::replay_harness::run_replay`].
pub trait StepPerfModel {
    /// Predicts prefill latency in microseconds for `num_tokens` active tokens with `cached_tokens` prior KV context.
    fn predict_prefill_us(&self, num_tokens: u32, cached_tokens: u32) -> u64;

    /// Predicts batched decode latency in microseconds for `batch_size` requests holding `total_kv_tokens` context.
    fn predict_decode_us(&self, batch_size: u32, total_kv_tokens: u32) -> u64;
}

/// Optional adapter trait binding upstream `aisim_core::perfmodel` when `upstream-aisim` is enabled.
#[cfg(feature = "upstream-aisim")]
pub trait UpstreamAisimPerfBridge: StepPerfModel {
    fn upstream_profile_name(&self) -> &str;
}

/// Single `(x, us)` calibration point from hardware/AIConfigurator latency tables.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationPoint {
    pub x: u32,
    pub us: f64,
}

/// Hardware profile JSON schema matching `profiles/*.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub name: String,
    pub vram_gb: f64,
    #[serde(default)]
    pub comm_reserve_gb: f64,
    pub peak_bf16_tflops: f64,
    #[serde(default)]
    pub peak_fp8_tflops: f64,
    pub hbm_bw_gbps: f64,
    #[serde(default)]
    pub eager_launch_us: f64,
    #[serde(default)]
    pub graph_launch_us: f64,
    #[serde(default = "default_eff")]
    pub compute_eff: f64,
    #[serde(default = "default_eff")]
    pub bw_eff: f64,
    #[serde(default)]
    pub calibrated_tables: BTreeMap<String, Vec<CalibrationPoint>>,
}

const fn default_eff() -> f64 {
    0.75
}

/// Table-driven latency model consuming hardware/AIConfigurator profiles.
#[derive(Debug, Clone, PartialEq)]
pub struct LookupPerfModel {
    profile_name: String,
    prefill_table: Vec<(u32, u64)>,
    decode_table: Vec<(u32, u64)>,
    cached_kv_ns_per_token: u64,
    decode_kv_ns_per_token: u64,
}

impl LookupPerfModel {
    /// Builds a lookup model directly from `(x, us)` prefill/decode tables and per-KV-token overheads.
    #[must_use]
    pub fn from_tables(
        mut prefill_table: Vec<(u32, u64)>,
        mut decode_table: Vec<(u32, u64)>,
        cached_kv_ns_per_token: u64,
        decode_kv_ns_per_token: u64,
    ) -> Self {
        prefill_table.sort_by_key(|&(x, _)| x);
        decode_table.sort_by_key(|&(x, _)| x);
        Self {
            profile_name: "custom-table".to_string(),
            prefill_table,
            decode_table,
            cached_kv_ns_per_token,
            decode_kv_ns_per_token,
        }
    }

    /// Parses a hardware profile JSON document (`profiles/*.json`) into a [`LookupPerfModel`].
    pub fn from_profile_json(json: &str) -> Result<Self, serde_json::Error> {
        let profile: HardwareProfile = serde_json::from_str(json)?;
        Ok(Self::from_hardware_profile(&profile))
    }

    /// Builds a [`LookupPerfModel`] from a parsed [`HardwareProfile`].
    #[must_use]
    pub fn from_hardware_profile(profile: &HardwareProfile) -> Self {
        let eff_bw_gbps = (profile.hbm_bw_gbps * profile.bw_eff).max(1.0);
        let eff_tflops = (profile.peak_bf16_tflops * profile.compute_eff).max(0.1);

        let prefill_xs = [1u32, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
        let decode_xs = [1u32, 4, 8, 16, 32, 64];

        if profile.calibrated_tables.is_empty() {
            let launch_prefill = profile.eager_launch_us.max(5.0);
            let launch_decode = profile.graph_launch_us.max(10.0);
            let us_per_prefill_tok = (2.0 / eff_tflops).max(0.2);
            let us_per_decode_req = (12.0 / eff_bw_gbps).max(0.5);

            let prefill_table = prefill_xs
                .iter()
                .map(|&x| {
                    let us = (launch_prefill + f64::from(x) * us_per_prefill_tok).round() as u64;
                    (x, us.max(1))
                })
                .collect();
            let decode_table = decode_xs
                .iter()
                .map(|&x| {
                    let us = (launch_decode + f64::from(x) * us_per_decode_req).round() as u64;
                    (x, us.max(1))
                })
                .collect();

            let kv_ns = ((512.0 / eff_bw_gbps) * 1000.0).round() as u64;
            return Self {
                profile_name: profile.name.clone(),
                prefill_table,
                decode_table,
                cached_kv_ns_per_token: kv_ns.max(1),
                decode_kv_ns_per_token: kv_ns.max(1),
            };
        }

        let mut prefill_table = Vec::with_capacity(prefill_xs.len());
        for &x in &prefill_xs {
            let mut sum_us = profile.eager_launch_us;
            for (op_name, pts) in &profile.calibrated_tables {
                if op_name.contains("decode") {
                    continue;
                }
                sum_us += interpolate_points(pts, x);
            }
            prefill_table.push((x, (sum_us.round() as u64).max(1)));
        }

        let mut decode_table = Vec::with_capacity(decode_xs.len());
        for &x in &decode_xs {
            let mut sum_us = profile.graph_launch_us;
            for (op_name, pts) in &profile.calibrated_tables {
                if op_name.contains("prefill") {
                    continue;
                }
                sum_us += interpolate_points(pts, x);
            }
            decode_table.push((x, (sum_us.round() as u64).max(1)));
        }

        let kv_ns = ((4096.0 / eff_bw_gbps) * 1000.0).round() as u64;
        Self {
            profile_name: profile.name.clone(),
            prefill_table,
            decode_table,
            cached_kv_ns_per_token: kv_ns.max(1),
            decode_kv_ns_per_token: kv_ns.max(1),
        }
    }

    /// Returns the human-readable profile name associated with this performance model.
    #[must_use]
    pub fn profile_name(&self) -> &str {
        &self.profile_name
    }
}

impl StepPerfModel for LookupPerfModel {
    fn predict_prefill_us(&self, num_tokens: u32, cached_tokens: u32) -> u64 {
        if num_tokens == 0 {
            return 0;
        }
        let compute_us = interpolate_u64_table(&self.prefill_table, num_tokens);
        let cached_read_us = (u64::from(cached_tokens) * self.cached_kv_ns_per_token) / 1000;
        compute_us.saturating_add(cached_read_us).max(1)
    }

    fn predict_decode_us(&self, batch_size: u32, total_kv_tokens: u32) -> u64 {
        if batch_size == 0 {
            return 0;
        }
        let step_us = interpolate_u64_table(&self.decode_table, batch_size);
        let kv_read_us = (u64::from(total_kv_tokens) * self.decode_kv_ns_per_token) / 1000;
        step_us.saturating_add(kv_read_us).max(1)
    }
}

#[cfg(feature = "upstream-aisim")]
impl UpstreamAisimPerfBridge for LookupPerfModel {
    fn upstream_profile_name(&self) -> &str {
        &self.profile_name
    }
}

/// Analytical L1/L2 roofline latency model for dense GQA transformers (e.g. Qwen3-0.6B).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseGqaRooflineModel {
    pub name: String,
    pub active_weight_bytes: f64,
    pub kv_bytes_per_token: f64,
    pub linear_flops_per_token: f64,
    pub lm_head_flops_per_req: f64,
    pub attn_flops_per_kv_pair: f64,
    pub eff_tflops: f64,
    pub eff_bw_gbps: f64,
    pub prefill_launch_us: f64,
    pub decode_launch_us: f64,
    pub activation_bytes_per_token: f64,
}

impl DenseGqaRooflineModel {
    /// Builds an L1-peak or L2-realistic roofline model for Qwen3-0.6B (BF16) on `profile`.
    #[must_use]
    pub fn qwen3_0_6b_bf16(profile: &HardwareProfile, realistic_l2: bool) -> Self {
        let num_layers = 28.0_f64;
        let hidden = 1024.0_f64;
        let intermediate = 3072.0_f64;
        let n_q = 16.0_f64;
        let n_kv = 8.0_f64;
        let head_dim = 128.0_f64;
        let vocab = 151_936.0_f64;
        let dtype_bytes = 2.0_f64;

        let q_out = n_q * head_dim;
        let kv_out = n_kv * head_dim;
        let layer_linear_elems =
            (q_out + 2.0 * kv_out) * hidden + q_out * hidden + 3.0 * intermediate * hidden;
        let layer_norm_elems = 2.0 * hidden + 2.0 * head_dim;
        let lm_head_elems = vocab * hidden + hidden;
        let active_weight_bytes =
            (num_layers * (layer_linear_elems + layer_norm_elems) + lm_head_elems) * dtype_bytes;

        let kv_bytes_per_token = 2.0 * num_layers * n_kv * head_dim * dtype_bytes;
        let linear_flops_per_token = 2.0 * num_layers * layer_linear_elems;
        let lm_head_flops_per_req = 2.0 * vocab * hidden;
        let attn_flops_per_kv_pair = 4.0 * num_layers * n_q * head_dim;
        let activation_bytes_per_token = if realistic_l2 {
            num_layers * 8.0 * hidden * dtype_bytes
        } else {
            0.0
        };

        let (eff_tflops, eff_bw_gbps, prefill_launch_us, decode_launch_us, tag) = if realistic_l2 {
            (
                (profile.peak_bf16_tflops * profile.compute_eff).max(0.1),
                (profile.hbm_bw_gbps * profile.bw_eff).max(1.0),
                // Approximate eager per-step launch overhead (~28 layers * ~10 kernels * 6.36 us/launch).
                profile.eager_launch_us * 120.0,
                // CUDA-graphed decode: graph_launch_us + ~2.0 us/op across 28 layers.
                profile.graph_launch_us.max(15.0) + 28.0 * 7.0 * 2.0,
                "L2-realistic",
            )
        } else {
            (
                profile.peak_bf16_tflops.max(0.1),
                profile.hbm_bw_gbps.max(1.0),
                0.0,
                0.0,
                "L1-physical-peak",
            )
        };

        Self {
            name: format!("Qwen3-0.6B BF16 {tag} ({})", profile.name),
            active_weight_bytes,
            kv_bytes_per_token,
            linear_flops_per_token,
            lm_head_flops_per_req,
            attn_flops_per_kv_pair,
            eff_tflops,
            eff_bw_gbps,
            prefill_launch_us,
            decode_launch_us,
            activation_bytes_per_token,
        }
    }
}

impl StepPerfModel for DenseGqaRooflineModel {
    fn predict_prefill_us(&self, num_tokens: u32, cached_tokens: u32) -> u64 {
        if num_tokens == 0 {
            return 0;
        }
        let t = f64::from(num_tokens);
        let c = f64::from(cached_tokens);
        let flops = t * self.linear_flops_per_token
            + self.lm_head_flops_per_req
            + self.attn_flops_per_kv_pair * t * (c + 0.5 * t);
        let bytes = self.active_weight_bytes
            + (t + c) * self.kv_bytes_per_token
            + t * self.activation_bytes_per_token;

        let compute_us = flops / (self.eff_tflops * 1e6);
        let mem_us = bytes / (self.eff_bw_gbps * 1e3);
        (compute_us.max(mem_us) + self.prefill_launch_us)
            .round()
            .max(1.0) as u64
    }

    fn predict_decode_us(&self, batch_size: u32, total_kv_tokens: u32) -> u64 {
        if batch_size == 0 {
            return 0;
        }
        let b = f64::from(batch_size);
        let kv = f64::from(total_kv_tokens);
        let flops = b * (self.linear_flops_per_token + self.lm_head_flops_per_req)
            + self.attn_flops_per_kv_pair * kv;
        let bytes = self.active_weight_bytes
            + kv * self.kv_bytes_per_token
            + b * self.activation_bytes_per_token;

        let compute_us = flops / (self.eff_tflops * 1e6);
        let mem_us = bytes / (self.eff_bw_gbps * 1e3);
        (compute_us.max(mem_us) + self.decode_launch_us)
            .round()
            .max(1.0) as u64
    }
}

fn interpolate_points(points: &[CalibrationPoint], x: u32) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if x <= points[0].x {
        return points[0].us;
    }
    for win in points.windows(2) {
        let (p0, p1) = (win[0], win[1]);
        if x <= p1.x {
            let span = (p1.x - p0.x).max(1) as f64;
            let frac = f64::from(x - p0.x) / span;
            return p0.us + frac * (p1.us - p0.us);
        }
    }
    let last = points[points.len() - 1];
    if last.x == 0 {
        last.us
    } else {
        last.us * (f64::from(x) / f64::from(last.x))
    }
}

fn interpolate_u64_table(table: &[(u32, u64)], x: u32) -> u64 {
    if table.is_empty() {
        return u64::from(x).max(1);
    }
    if x <= table[0].0 {
        return table[0].1.max(1);
    }
    for win in table.windows(2) {
        let (x0, y0) = win[0];
        let (x1, y1) = win[1];
        if x <= x1 {
            let span = u64::from((x1 - x0).max(1));
            let offset = u64::from(x - x0);
            let y0_i = y0 as i128;
            let y1_i = y1 as i128;
            let interp = y0_i + ((y1_i - y0_i) * i128::from(offset)) / i128::from(span);
            return (interp.max(1)) as u64;
        }
    }
    let (last_x, last_y) = table[table.len() - 1];
    if last_x == 0 {
        last_y.max(1)
    } else {
        ((u128::from(last_y) * u128::from(x)) / u128::from(last_x))
            .max(1)
            .min(u128::from(u64::MAX)) as u64
    }
}
