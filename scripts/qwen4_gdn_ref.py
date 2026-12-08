#!/usr/bin/env python3
"""PyTorch reference for Qwen4 GDN layer 0 (QwenGatedDeltaNetAttention).

Loads only layer-0 weights from the 33-shard checkpoint, runs T=1 and T=512 with
zero initial state, and dumps raw BF16/FP32 tensors for the CUDA parity test.

Usage: python3 scripts/qwen4_gdn_ref.py [--model-dir ...] [--out /tmp/qwen4_gdn_ref]
"""
import argparse
import json
import os
import struct
from glob import glob

import torch
import torch.nn.functional as F

H = 2048
QKV = 8192
Z_DIM = 4096
HK = 16
HV = 32
D = 128
CONV_W = 4


class Shards:
    def __init__(self, model_dir):
        self.loc = {}
        for sf in sorted(glob(os.path.join(model_dir, "*.safetensors"))):
            with open(sf, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                self.loc[name] = (sf, hlen, info["data_offsets"][0], info["dtype"], info["shape"])

    def get(self, name, device):
        sf, hlen, off, dt, shape = self.loc[name]
        torch_dt = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F8_E4M3": torch.float8_e4m3fn,
            "I64": torch.int64,
        }[dt]
        n = 1
        for s in shape:
            n *= s
        itemsize = torch.tensor([], dtype=torch_dt).element_size()
        with open(sf, "rb") as f:
            f.seek(8 + hlen + off)
            buf = f.read(n * itemsize)
        t = torch.frombuffer(bytearray(buf), dtype=torch_dt).reshape(shape)
        return t.to(device)


def save(t, path, dtype):
    t.detach().to("cpu", dtype=dtype).contiguous().view(torch.uint8).numpy().tofile(path)


def run_layer(sh, T, seed, out_dir, device):
    p = "model.language_model.layers.0.linear_attn."
    W_qkv = sh.get(p + "in_proj_qkv.weight", device)
    W_z = sh.get(p + "in_proj_z.weight", device)
    W_a = sh.get(p + "in_proj_a.weight", device)
    W_b = sh.get(p + "in_proj_b.weight", device)
    W_out = sh.get(p + "out_proj.weight", device)
    conv_w = sh.get(p + "conv1d.weight", device)
    A_log = sh.get(p + "A_log", device).float()
    dt_bias = sh.get(p + "dt_bias", device).float()
    norm_w = sh.get(p + "norm.weight", device).float()

    torch.manual_seed(seed)
    x = torch.randn(T, H, device=device, dtype=torch.float32).to(torch.bfloat16)

    # Projections in BF16 (FP32 accumulate) as the CUDA engine will do.
    qkv = x @ W_qkv.T
    z = x @ W_z.T
    a = x @ W_a.T
    b = x @ W_b.T

    # Causal conv (width 4, zero initial state) + SiLU.
    conv = F.conv1d(F.pad(qkv.float().t().unsqueeze(0), (CONV_W - 1, 0)), conv_w.float(), groups=QKV)
    conv = F.silu(conv).squeeze(0).t().to(torch.bfloat16)

    q = conv[:, :2048].view(T, HK, D).float()
    k = conv[:, 2048:4096].view(T, HK, D).float()
    v = conv[:, 4096:].view(T, HV, D).float()

    # L2 norm q/k, q additionally scaled by 1/sqrt(D).
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * (D ** -0.5)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)

    # Gating: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b).
    g = -torch.exp(A_log) * F.softplus(a.float() + dt_bias, beta=1.0, threshold=20.0)
    beta = torch.sigmoid(b.float())

    v_head_to_k_head = torch.arange(HV, device=device) // (HV // HK)
    S = torch.zeros(HV, D, D, device=device, dtype=torch.float32)
    o = torch.empty(T, HV, D, device=device, dtype=torch.float32)
    for t in range(T):
        kk = k[t].index_select(0, v_head_to_k_head)  # [HV, D]
        qq = q[t].index_select(0, v_head_to_k_head)
        dec = torch.exp(g[t])
        S = S * dec[:, None, None]
        kv = torch.einsum("hkv,hk->hv", S, kk)
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + torch.einsum("hk,hv->hkv", kk, delta)
        o[t] = torch.einsum("hkv,hk->hv", S, qq)

    # RMSNormGated with sigmoid output gate.
    zz = z.view(T, HV, D).float()
    rms = torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-6)
    o = o * rms * norm_w
    o = o * torch.sigmoid(zz)
    y = (o.view(T, Z_DIM).to(torch.bfloat16) @ W_out.T).to(torch.bfloat16)

    os.makedirs(out_dir, exist_ok=True)
    save(x, os.path.join(out_dir, "x.bin"), torch.bfloat16)
    save(y, os.path.join(out_dir, "y.bin"), torch.bfloat16)
    save(qkv, os.path.join(out_dir, "qkv_proj.bin"), torch.bfloat16)
    save(conv, os.path.join(out_dir, "conv.bin"), torch.bfloat16)
    save(z, os.path.join(out_dir, "z.bin"), torch.bfloat16)
    save(o, os.path.join(out_dir, "o_gated.bin"), torch.bfloat16)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"T": T, "seed": seed, "H": H, "qkv": QKV, "z_dim": Z_DIM,
                   "hk": HK, "hv": HV, "d": D, "conv_w": CONV_W}, f)
    print(f"T={T}: y[{y.shape}] absmax={y.float().abs().max().item():.4f} "
          f"-> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/public-storage/model/Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--out", default="/tmp/qwen4_gdn_ref")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sh = Shards(args.model_dir)
    run_layer(sh, 1, 1234, os.path.join(args.out, "t1"), dev)
    run_layer(sh, 512, 1234, os.path.join(args.out, "t512"), dev)


if __name__ == "__main__":
    main()
