#!/usr/bin/env python3
"""Reproducible batched multi-slot GPU decode benchmark (`1 / 4 / 8 / 16 / 32` slots).

Usage (1x RTX 3090):
  OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 python3 bench/bench_multislot.py

Usage (2x RTX 3090 simultaneous — 64 total slots):
  OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 python3 bench/bench_multislot.py --slots 32 &
  OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=1 python3 bench/bench_multislot.py --slots 32 &
  wait
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import time

from huggingface_hub import snapshot_download
from hg4.backend import find_library


def main() -> None:
    ap = argparse.ArgumentParser(description="HG4 Engine batched multi-slot decode benchmark")
    ap.add_argument("--model", default="Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP")
    ap.add_argument("--slots", default="1,4,8,16,32", help="Comma-separated slot counts to sweep")
    ap.add_argument("--steps", type=int, default=32, help="Timed decode steps per slot")
    ap.add_argument("--max-seq", type=int, default=16384)
    args = ap.parse_args()

    model_dir = Path(args.model)
    if not model_dir.is_dir():
        model_dir = Path(snapshot_download(args.model))

    cuda_lib = find_library("libhg_cuda_accel.so")
    if cuda_lib:
        os.environ.setdefault("HG_CUDA_LIB", str(cuda_lib))

    lib_path = find_library("libqwen4_35b_hg4_engine.so")
    if not lib_path:
        raise SystemExit("libqwen4_35b_hg4_engine.so not found. Run `make cuda` first.")

    lib = ctypes.CDLL(str(lib_path))
    lib.qwen4_hg4_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen4_hg4_init.restype = ctypes.c_int
    lib.qwen4_hg4_is_gpu_resident.restype = ctypes.c_int
    lib.qwen4_hg4_multi_slot_step.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
    ]
    lib.qwen4_hg4_multi_slot_step.restype = ctypes.c_int

    rc = lib.qwen4_hg4_init(str(model_dir).encode("utf-8"), args.max_seq)
    if rc != 0:
        raise SystemExit(f"qwen4_hg4_init failed: rc={rc}")
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    print(f"GPU={gpu_id} | gpu_resident={lib.qwen4_hg4_is_gpu_resident()} | max_seq={args.max_seq}", flush=True)

    for b in (int(x.strip()) for x in args.slots.split(",") if x.strip()):
        stride = args.max_seq // b
        ids = (ctypes.c_int * b)(*([9707] * b))
        slots = (ctypes.c_int * b)(*range(b))
        out_rows = (ctypes.c_int * b)(*range(b))
        out = (ctypes.c_int * b)()
        for st in range(2):
            pos = (ctypes.c_int * b)(*([st] * b))
            lib.qwen4_hg4_multi_slot_step(ids, slots, pos, b, stride, out_rows, b, out, None)
            for j in range(b):
                ids[j] = out[j]
        t0 = time.perf_counter()
        for st in range(2, 2 + args.steps):
            pos = (ctypes.c_int * b)(*([st] * b))
            rc2 = lib.qwen4_hg4_multi_slot_step(ids, slots, pos, b, stride, out_rows, b, out, None)
            for j in range(b):
                ids[j] = out[j]
        dt = time.perf_counter() - t0
        agg = (b * args.steps) / dt
        per_slot = args.steps / dt
        print(
            f"GPU={gpu_id} | slots={b:2d} | stride={stride:5d} | steps={args.steps} | "
            f"elapsed={dt:.3f}s | aggregate_tok_s={agg:7.2f} | per_slot_tok_s={per_slot:6.2f} | rc={rc2}",
            flush=True,
        )


if __name__ == "__main__":
    main()
