#!/usr/bin/env python3
"""Dump one rank-local slice of a Qwen4 checkpoint tensor as raw bytes (test-only).

The slice matches Qwen4Placement for the tested projections: column-parallel
projections (q/k/v, in_proj_*) split output rows, row-parallel projections
(o_proj, down_proj) split the last dimension. Packed GDN qkv/conv tensors are
not handled here; pass the full tensor or extend the script.

Writes <out>/<name>/slice.bin and meta.json.

Usage: python3 scripts/qwen4_dump_slice.py \
         --name model.language_model.layers.3.self_attn.q_proj.weight --rank 1 --tp 2
"""
import argparse
import json
import os
import struct
from glob import glob

ELEM = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4}


def find(model_dir, name):
    for sf in sorted(glob(os.path.join(model_dir, "*.safetensors"))):
        with open(sf, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        if name in hdr:
            return sf, hlen, hdr[name]
    raise SystemExit(f"tensor not found: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/public-storage/model/Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--axis", choices=("rows", "cols", "full"), default=None)
    ap.add_argument("--out", default="/tmp/qwen4_weights_slice")
    args = ap.parse_args()

    sf, hlen, info = find(args.model_dir, args.name)
    offset, dtype, shape = info["data_offsets"][0], info["dtype"], info["shape"]
    if len(shape) < 2:
        raise SystemExit("slice dump expects a 2-D tensor")
    esize = ELEM[dtype]
    if args.axis is None:
        if ".mlp.experts." in args.name:
            axis = "full"  # expert tensors are per-expert, not TP-sharded
        elif args.name.endswith(("o_proj.weight", "down_proj.weight")):
            axis = "cols"
        else:
            axis = "rows"
    else:
        axis = args.axis
    if axis == "full":
        begin, end = 0, 0
    else:
        dim = shape[0] if axis == "rows" else shape[-1]
        if dim % args.tp != 0:
            raise SystemExit(f"{dim} not divisible by tp={args.tp}")
        begin, end = dim // args.tp * args.rank, dim // args.tp * (args.rank + 1)

    rows, row_bytes = shape[0], shape[-1] * esize
    base = 8 + hlen + offset
    with open(sf, "rb") as f:
        if axis == "full":
            f.seek(base)
            payload = f.read(shape[0] * row_bytes)
            local_shape = list(shape)
        elif axis == "rows":
            f.seek(base + begin * row_bytes)
            payload = f.read((end - begin) * row_bytes)
            local_shape = [end - begin] + list(shape[1:])
        else:
            width = (end - begin) * esize
            chunks = []
            for r in range(rows):
                f.seek(base + r * row_bytes + begin * esize)
                chunks.append(f.read(width))
            payload = b"".join(chunks)
            local_shape = list(shape[:-1]) + [end - begin]

    out_dir = os.path.join(args.out, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "slice.bin"), "wb") as f:
        f.write(payload)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"name": args.name, "dtype": dtype, "shape": shape, "axis": axis,
                   "rank": args.rank, "tp": args.tp, "slice": [begin, end],
                   "local_shape": local_shape, "bytes": len(payload)}, f)
    span = "full" if axis == "full" else f"{axis}[{begin}:{end}]"
    print(f"{args.name} {span} {dtype} -> {out_dir} ({len(payload)} bytes)")


if __name__ == "__main__":
    main()
