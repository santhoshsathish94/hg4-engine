#!/usr/bin/env python3
"""Universal HG4-16R directory -> single self-describing HG4F v1 (.hg4) packer.

Zero PyTorch dependency (pure NumPy + stdlib). Supports Llama, Mistral3
(explicit head_dim + optional language_model. prefix), and Qwen3 (per-head QK-Norm).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from typing import Dict

import numpy as np

from hg4.hg4f_writer import DType, HG4FWriter, KVType, Place


def load_safetensors_f32(path: str) -> Dict[str, np.ndarray]:
    """Read F32/F16/BF16 tensors from a safetensors file as float32 NumPy arrays."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        out: Dict[str, np.ndarray] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            s0, s1 = meta["data_offsets"]
            f.seek(base + s0)
            raw = f.read(s1 - s0)
            dt = meta["dtype"]
            if dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            elif dt == "BF16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                continue
            out[k] = arr.reshape(meta["shape"])
        return out


def detect_prefix(weights_dir: str) -> str:
    """Auto-detect optional 'language_model.' prefix used by multimodal checkpoints (e.g. Mistral3)."""
    if os.path.exists(os.path.join(weights_dir, "language_model.model.embed_tokens.weight.hg4")):
        return "language_model."
    return ""


def pack_hg4_dir(src: str, dst: str, ctx_len: int = 8192, prefix: str | None = None) -> None:
    t0 = time.time()
    cfg = json.load(open(os.path.join(src, "config.json"), "r", encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    pt = load_safetensors_f32(os.path.join(src, "passthrough.safetensors"))
    wdir = os.path.join(src, "weights")
    if prefix is None:
        prefix = detect_prefix(wdir)

    n_layer = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc.get("head_dim", n_embd // n_head))
    n_ff = int(tc["intermediate_size"])
    vocab = int(tc["vocab_size"])
    rope_theta = float(tc.get("rope_theta", 1000000.0))
    norm_eps = float(tc.get("rms_norm_eps", 1e-5))

    w = HG4FWriter()
    w.add_kv("general.architecture", "llama")
    w.add_kv("general.name", os.path.basename(os.path.abspath(src)))
    w.add_kv("hg4.group_size", 128, KVType.U32)
    w.add_kv("hg4.hadamard", "wht128")
    w.add_kv("hg4.layer_types", [0] * n_layer, KVType.ARR, KVType.U8)
    w.add_kv("llama.block_count", n_layer, KVType.U32)
    w.add_kv("llama.embedding_length", n_embd, KVType.U32)
    w.add_kv("llama.attention.head_count", n_head, KVType.U32)
    w.add_kv("llama.attention.head_count_kv", n_head_kv, KVType.U32)
    w.add_kv("llama.attention.key_length", head_dim, KVType.U32)
    w.add_kv("llama.feed_forward_length", n_ff, KVType.U32)
    w.add_kv("llama.context_length", int(ctx_len), KVType.U32)
    w.add_kv("llama.rope.freq_base", rope_theta, KVType.F32)
    w.add_kv("llama.attention.layer_norm_rms_epsilon", norm_eps, KVType.F32)

    def add_hg4(hf_name: str, v2_name: str, shape: tuple[int, ...]) -> None:
        with open(os.path.join(wdir, prefix + hf_name + ".hg4"), "rb") as f:
            raw = f.read()
        w.add_tensor(v2_name, raw, shape, DType.HG4R, Place.GPU)

    def add_norm(hf_name: str, v2_name: str, optional: bool = False) -> None:
        key = prefix + hf_name
        if key not in pt:
            if optional:
                return
            raise KeyError(f"Missing norm tensor {key} in passthrough.safetensors")
        arr = np.ascontiguousarray(pt[key], dtype=np.float32)
        w.add_tensor(v2_name, arr.tobytes(), tuple(arr.shape), DType.RAW0_F32, Place.GPU)

    add_hg4("model.embed_tokens.weight", "token_embd.weight", (vocab, n_embd))
    add_norm("model.norm.weight", "output_norm.weight")
    lm_head_path = os.path.join(wdir, prefix + "lm_head.weight.hg4")
    if os.path.exists(lm_head_path):
        add_hg4("lm_head.weight", "output.weight", (vocab, n_embd))

    q_dim = n_head * head_dim
    kv_dim = n_head_kv * head_dim
    for il in range(n_layer):
        p = f"model.layers.{il}"
        add_norm(f"{p}.input_layernorm.weight", f"blk.{il}.attn_norm.weight")
        add_hg4(f"{p}.self_attn.q_proj.weight", f"blk.{il}.attn_q.weight", (q_dim, n_embd))
        add_hg4(f"{p}.self_attn.k_proj.weight", f"blk.{il}.attn_k.weight", (kv_dim, n_embd))
        add_hg4(f"{p}.self_attn.v_proj.weight", f"blk.{il}.attn_v.weight", (kv_dim, n_embd))
        add_hg4(f"{p}.self_attn.o_proj.weight", f"blk.{il}.attn_output.weight", (n_embd, q_dim))
        add_norm(f"{p}.self_attn.q_norm.weight", f"blk.{il}.attn_q_norm.weight", optional=True)
        add_norm(f"{p}.self_attn.k_norm.weight", f"blk.{il}.attn_k_norm.weight", optional=True)
        add_norm(f"{p}.post_attention_layernorm.weight", f"blk.{il}.ffn_norm.weight")
        add_hg4(f"{p}.mlp.gate_proj.weight", f"blk.{il}.ffn_gate.weight", (n_ff, n_embd))
        add_hg4(f"{p}.mlp.up_proj.weight", f"blk.{il}.ffn_up.weight", (n_ff, n_embd))
        add_hg4(f"{p}.mlp.down_proj.weight", f"blk.{il}.ffn_down.weight", (n_embd, n_ff))

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    w.write(dst)
    print(f"PACKED {dst}: {os.path.getsize(dst) / 1e9:.2f} GB in {time.time() - t0:.2f}s ({n_layer} layers)")


def write_tiny_e2e(dst: str) -> None:
    """Write deterministic 2-layer synthetic HG4F v1 fixture for tests/v2/test_v2_e2e.c."""
    rng = np.random.default_rng(42)
    w = HG4FWriter()
    w.add_kv("general.architecture", "llama")
    w.add_kv("general.name", "full-tiny-llama")
    w.add_kv("hg4.group_size", 16, KVType.U32)
    w.add_kv("hg4.hadamard", "wht")
    w.add_kv("hg4.layer_types", [0, 0], KVType.ARR, KVType.U8)
    w.add_kv("llama.block_count", 2, KVType.U32)
    w.add_kv("llama.embedding_length", 64, KVType.U32)
    w.add_kv("llama.attention.head_count", 4, KVType.U32)
    w.add_kv("llama.attention.head_count_kv", 2, KVType.U32)
    w.add_kv("llama.feed_forward_length", 128, KVType.U32)
    w.add_kv("llama.context_length", 128, KVType.U32)
    w.add_kv("llama.rope.freq_base", 10000.0, KVType.F32)
    w.add_kv("llama.attention.layer_norm_rms_epsilon", 1e-5, KVType.F32)

    def f32(shape: tuple[int, ...], scale: float = 0.05) -> bytes:
        return (rng.standard_normal(shape) * scale).astype(np.float32).tobytes()

    w.add_tensor("token_embd.weight", f32((32, 64)), (32, 64), DType.RAW0_F32, Place.HOST)
    w.add_tensor("output_norm.weight", np.ones(64, dtype=np.float32).tobytes(), (64,), DType.RAW0_F32, Place.GPU)
    for il in range(2):
        w.add_tensor(f"blk.{il}.attn_norm.weight", np.ones(64, dtype=np.float32).tobytes(), (64,), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.attn_q.weight", f32((64, 64)), (64, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.attn_k.weight", f32((32, 64)), (32, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.attn_v.weight", f32((32, 64)), (32, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.attn_output.weight", f32((64, 64)), (64, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_norm.weight", np.ones(64, dtype=np.float32).tobytes(), (64,), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_gate.weight", f32((128, 64)), (128, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_up.weight", f32((128, 64)), (128, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_down.weight", f32((64, 128)), (64, 128), DType.RAW0_F32, Place.GPU)

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    w.write(dst)
    print(f"WROTE {dst} ({os.path.getsize(dst)} bytes)")


def write_tiny_qwen4(dst: str) -> None:
    """Write deterministic 2-layer Hybrid GDN (layer 0) + Attention (layer 1) + 4-expert top-2 MoE fixture."""
    rng = np.random.default_rng(7)
    w = HG4FWriter()
    w.add_kv("general.architecture", "qwen4")
    w.add_kv("general.name", "tiny-qwen4-hybrid-moe")
    w.add_kv("hg4.group_size", 16, KVType.U32)
    w.add_kv("hg4.hadamard", "wht")
    w.add_kv("qwen4.layer_types", [3, 0], KVType.ARR, KVType.U8)  # 3=HG4_LYR_GDN, 0=HG4_LYR_ATTN
    w.add_kv("qwen4.block_count", 2, KVType.U32)
    w.add_kv("qwen4.embedding_length", 64, KVType.U32)
    w.add_kv("qwen4.attention.head_count", 4, KVType.U32)
    w.add_kv("qwen4.attention.head_count_kv", 2, KVType.U32)
    w.add_kv("qwen4.feed_forward_length", 32, KVType.U32)
    w.add_kv("qwen4.expert_count", 4, KVType.U32)
    w.add_kv("qwen4.expert_used_count", 2, KVType.U32)
    w.add_kv("qwen4.context_length", 128, KVType.U32)
    w.add_kv("qwen4.rope.freq_base", 10000.0, KVType.F32)
    w.add_kv("qwen4.attention.layer_norm_rms_epsilon", 1e-6, KVType.F32)

    def f32(shape: tuple[int, ...], scale: float = 0.05) -> bytes:
        return (rng.standard_normal(shape) * scale).astype(np.float32).tobytes()

    w.add_tensor("token_embd.weight", f32((32, 64)), (32, 64), DType.RAW0_F32, Place.HOST)
    w.add_tensor("output_norm.weight", np.ones(64, dtype=np.float32).tobytes(), (64,), DType.RAW0_F32, Place.GPU)

    for il in range(2):
        w.add_tensor(f"blk.{il}.attn_norm.weight", np.ones(64, dtype=np.float32).tobytes(), (64,), DType.RAW0_F32, Place.GPU)
        if il == 0:
            w.add_tensor(f"blk.{il}.ssm_conv1d.weight", f32((64, 4), 0.2), (64, 4), DType.RAW0_F32, Place.GPU)
            w.add_tensor(f"blk.{il}.ssm_a.weight", f32((64,), 0.5), (64,), DType.RAW0_F32, Place.GPU)
        else:
            w.add_tensor(f"blk.{il}.attn_q.weight", f32((64, 64)), (64, 64), DType.RAW0_F32, Place.GPU)
            w.add_tensor(f"blk.{il}.attn_k.weight", f32((32, 64)), (32, 64), DType.RAW0_F32, Place.GPU)
            w.add_tensor(f"blk.{il}.attn_v.weight", f32((32, 64)), (32, 64), DType.RAW0_F32, Place.GPU)
            w.add_tensor(f"blk.{il}.attn_output.weight", f32((64, 64)), (64, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_norm.weight", np.ones(64, dtype=np.float32).tobytes(), (64,), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_gate_inp.weight", f32((4, 64), 0.2), (4, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_up_exps.weight", f32((4, 64, 64)), (4, 64, 64), DType.RAW0_F32, Place.GPU)
        w.add_tensor(f"blk.{il}.ffn_down_exps.weight", f32((4, 64, 32)), (4, 64, 32), DType.RAW0_F32, Place.GPU)

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    w.write(dst)
    print(f"WROTE {dst} ({os.path.getsize(dst)} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack an HG4-16R model directory into a single HG4F v1 file.")
    ap.add_argument("--src", help="Input HG4-16R model directory (with config.json, passthrough.safetensors, weights/)")
    ap.add_argument("--dst", required=True, help="Output .hg4 (HG4F v1) file path")
    ap.add_argument("--ctx-len", type=int, default=8192, help="Context length metadata to record")
    ap.add_argument("--prefix", default=None, help="Optional HF weight prefix (auto-detected if omitted)")
    ap.add_argument("--tiny-e2e", action="store_true", help="Generate deterministic 2-layer Llama test fixture")
    ap.add_argument("--tiny-qwen4", action="store_true", help="Generate deterministic 2-layer Qwen4 Hybrid GDN+MoE fixture")
    args = ap.parse_args()

    if args.tiny_e2e:
        write_tiny_e2e(args.dst)
    elif args.tiny_qwen4:
        write_tiny_qwen4(args.dst)
    else:
        if not args.src:
            ap.error("--src is required unless --tiny-e2e or --tiny-qwen4 is set")
        pack_hg4_dir(args.src, args.dst, ctx_len=args.ctx_len, prefix=args.prefix)


if __name__ == "__main__":
    main()
