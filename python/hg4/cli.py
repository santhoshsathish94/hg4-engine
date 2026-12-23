"""Unified CLI entrypoint (`hg4`) for serving, converting, inspecting, and benchmarking."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import __version__
from .backend import detect_hardware
from .convert import convert_checkpoint
from .server import HG4ServerConfig, serve


def _cmd_info(as_json: bool = False) -> int:
    info = detect_hardware()
    info["version"] = __version__
    if as_json:
        print(json.dumps(info, indent=2))
        return 0

    cpu = info["cpu"]
    cuda = info["cuda"]
    print(f"hg4-engine {__version__}")
    print(f"CPU : {cpu['arch']} ({cpu['cores']} cores) | ISA: {cpu['isa']}")
    if cuda["available"]:
        gpu_desc = ", ".join(
            f"[{g['index']}] {g['name']} ({g['memory_total']}, sm_{g['compute_cap'].replace('.', '')})"
            for g in cuda["gpus"]
        )
        print(f"CUDA: available | nvcc: {cuda['nvcc'] or 'not found'} | {gpu_desc}")
    else:
        print(f"CUDA: unavailable | nvcc: {cuda['nvcc'] or 'not found'}")
    print("Libraries:")
    for name, path in info["libraries"].items():
        print(f"  - {name}: {path or 'not built'}")
    print(f"Supported Architectures ({len(info['supported_architectures'])}):")
    print("  " + ", ".join(info["supported_architectures"]))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    raw_cfg: dict[str, object] = {}
    if args.config:
        raw_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    # CLI flags override JSON config when explicitly provided
    overrides: dict[str, object] = {
        "model": args.model,
        "host": args.host,
        "port": args.port,
        "slots": args.slots,
        "backend": args.backend,
        "gpus": args.gpus,
        "cors_origin": args.cors,
        "memory_db": args.memory_db,
        "memory_dsn": args.memory_dsn,
        "workers": args.workers,
        "kv_cap": args.kv_cap,
        "default_max_tokens": args.default_max_tokens,
        "queue_size": args.queue_size,
        "tokenizer": args.tokenizer,
    }
    for k, v in overrides.items():
        if v is not None:
            raw_cfg[k] = v
    if args.v2:
        raw_cfg["v2"] = True
    if args.multi_slot:
        raw_cfg["multi_slot"] = True
    if args.prefix_cache is not None:
        raw_cfg["prefix_cache"] = bool(args.prefix_cache)
    if args.mtp is not None:
        raw_cfg["mtp"] = bool(args.mtp)

    cfg = HG4ServerConfig.from_dict(raw_cfg)
    mtp_val = "1" if cfg.mtp else "0"
    os.environ["HG4_MTP"] = mtp_val
    os.environ["CLOVER_QWEN4_MTP"] = mtp_val
    serve(cfg)
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    rep = convert_checkpoint(
        model_spec=args.hf_model,
        out_dir=Path(args.out),
        bits=args.bits,
        deterministic=args.deterministic,
        yes=args.yes,
        verify=args.verify,
        hf_token=args.hf_token,
    )
    print(
        f"[hg4] Converted in {rep['wall_seconds']:.2f}s -> {Path(args.out).resolve()}\n"
        f"  Architecture      : {rep['architecture']}\n"
        f"  Quantized tensors : {rep['quantized_tensors']} | Passthrough: {rep['passthrough_tensors']}\n"
        f"  Output size       : {rep['hg_total_bytes'] / (1024**2):.2f} MiB"
        + (f"\n  Verified cosine   : {rep['mean_cosine']:.6f}" if rep.get("mean_cosine") is not None else "")
    )
    return 0


def _find_bench_script() -> Path:
    candidates = [
        Path.cwd() / "bench" / "bench.sh",
        Path(__file__).resolve().parents[2] / "bench" / "bench.sh",
        Path("/app/bench/bench.sh"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate `bench/bench.sh`.")


def _cmd_bench(args: argparse.Namespace) -> int:
    script = _find_bench_script()
    env = os.environ.copy()
    if args.model:
        env["HG4_MODEL"] = args.model
    if args.port:
        env["HG4_PORT"] = str(args.port)
    if args.host:
        env["HG4_HOST"] = args.host
    if args.concurrency:
        env["HG4_CONCURRENCY"] = args.concurrency
    if args.max_tokens:
        env["HG4_MAX_TOKENS"] = str(args.max_tokens)
    if args.skip_server:
        env["HG4_SKIP_SERVER"] = "1"
    return subprocess.call(["bash", str(script)], env=env)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hg4",
        description="HG4 Engine: native C11 + CUDA Hadamard-Grouped inference, conversion, and OpenAI-compatible SSE server.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the OpenAI-compatible HTTP/SSE server")
    p_serve.add_argument("model", nargs="?", default=None, help="Local HG4 model path/dir or HF repo ID (or set in --config)")
    p_serve.add_argument("--host", default=None, help="Bind address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="HTTP port (default: 8080)")
    p_serve.add_argument("--slots", type=int, default=None, help="Continuous batching KV slots per worker (default: 32)")
    p_serve.add_argument(
        "--prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable static prefix KV cache (default: enabled)",
    )
    p_serve.add_argument(
        "--mtp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Multi-Token Prediction speculative decode (default: enabled)",
    )
    p_serve.add_argument("--cors", default=None, help="Optional Access-Control-Allow-Origin header value (default: disabled)")
    p_serve.add_argument("--backend", default=None, help="Hardware backend ('auto', 'cpu', 'cuda', 'hip', 'metal', 'vulkan')")
    p_serve.add_argument("--gpus", default=None, help="GPU selection ('auto', '0,1', or 'none')")
    p_serve.add_argument("--tokenizer", default=None, help="Optional explicit tokenizer.json path")
    p_serve.add_argument("--memory-db", default=None, help="Optional SQLite FTS5 path for persistent >1M-token memory recall")
    p_serve.add_argument("--memory-dsn", default=None, help="Optional PostgreSQL DSN for multi-worker persistent memory recall")
    p_serve.add_argument("--v2", action="store_true", help="Use opt-in HG4 v2 Universal Runtime for .hg4 (HG4F v1) files")
    p_serve.add_argument("--multi-slot", action="store_true", help="Enable continuous-batching multi-slot GPU scheduler for Qwen4-35B (greedy)")
    p_serve.add_argument("--workers", type=int, default=None, help="Number of independent queue workers (default: auto = 1 per GPU)")
    p_serve.add_argument("--kv-cap", type=int, default=None, help="Total KV pool cells per worker (default: 8192)")
    p_serve.add_argument("--default-max-tokens", type=int, default=None, help="Fallback max_tokens when omitted in request (default: 0 = natural EOS)")
    p_serve.add_argument("--queue-size", type=int, default=None, help="HTTP socket accept queue size (default: 256)")
    p_serve.add_argument("--config", default=None, help="Optional JSON config file supplying model, hardware, runtime, and server settings")

    p_conv = sub.add_parser("convert", help="Convert a Hugging Face safetensors model to deterministic .hg4 format")
    p_conv.add_argument("hf_model", help="Local safetensors directory or Hugging Face repo ID")
    p_conv.add_argument("--out", required=True, help="Output directory for .hg4 weights and manifest")
    p_conv.add_argument("--bits", type=int, choices=(4,), default=4, help="Quantization bits (Phase 1: 4-bit HG4)")
    p_conv.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic name-seeded Hadamard rotation (default: enabled)",
    )
    p_conv.add_argument("--yes", action="store_true", help="Skip disk-space confirmation prompt")
    p_conv.add_argument("--verify", action="store_true", help="Verify round-trip cosine similarity >= 0.98")
    p_conv.add_argument("--hf-token", default=None, help="Optional Hugging Face token")

    p_info = sub.add_parser("info", help="Show CPU/CUDA hardware, compiled libraries, and supported architectures")
    p_info.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    p_bench = sub.add_parser("bench", help="Run reproducible benchmark suite (bench/bench.sh)")
    p_bench.add_argument("--model", default=None, help="Model ID or path (HG4_MODEL)")
    p_bench.add_argument("--host", default=None, help="Server host (HG4_HOST)")
    p_bench.add_argument("--port", type=int, default=None, help="Server port (HG4_PORT)")
    p_bench.add_argument("--concurrency", default=None, help="Comma-separated concurrency levels (HG4_CONCURRENCY)")
    p_bench.add_argument("--max-tokens", type=int, default=None, help="Max tokens per request (HG4_MAX_TOKENS)")
    p_bench.add_argument("--skip-server", action="store_true", help="Benchmark an already-running server")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "info":
        return _cmd_info(as_json=args.json)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "convert":
        return _cmd_convert(args)
    if args.command == "bench":
        return _cmd_bench(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
