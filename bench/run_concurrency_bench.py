#!/usr/bin/env python3
"""Concurrency, single-stream, and prefix-cache benchmark client for HG4 Engine.

Targets any OpenAI-compatible `/v1/chat/completions` endpoint with SSE streaming
using only the Python standard library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import statistics
import sys
import time
import urllib.parse
from typing import Any


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def make_system_prompt(target_chars: int) -> str:
    unit = (
        "You are an expert systems engineer evaluating deterministic low-bit inference "
        "kernels, continuous batching schedulers, and KV cache isolation policies. "
    )
    repeats = max(1, (target_chars // len(unit)) + 1)
    return (unit * repeats)[:target_chars]


def stream_chat_completion(
    parsed_url: urllib.parse.ParseResult,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")

    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    path = parsed_url.path or "/v1/chat/completions"

    conn_cls = (
        http.client.HTTPSConnection
        if parsed_url.scheme == "https"
        else http.client.HTTPConnection
    )

    t_start = time.perf_counter()
    first_token_t: float | None = None
    prev_token_t: float | None = None
    itl_ms_list: list[float] = []
    token_chunks = 0
    completion_tokens: int | None = None

    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status < 200 or resp.status >= 300:
            body_err = resp.read().decode("utf-8", errors="replace")[:512]
            return {
                "ok": False,
                "error": f"HTTP {resp.status}: {body_err}",
                "elapsed_s": time.perf_counter() - t_start,
            }

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                completion_tokens = usage["completion_tokens"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or delta.get("reasoning_content") or ""
            if text:
                now = time.perf_counter()
                if first_token_t is None:
                    first_token_t = now
                elif prev_token_t is not None:
                    itl_ms_list.append((now - prev_token_t) * 1000.0)
                prev_token_t = now
                token_chunks += 1
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": str(exc),
            "elapsed_s": time.perf_counter() - t_start,
        }
    finally:
        conn.close()

    t_end = time.perf_counter()
    elapsed_s = max(t_end - t_start, 1e-6)
    tokens_out = completion_tokens if completion_tokens is not None else token_chunks
    ttft_ms = ((first_token_t - t_start) * 1000.0) if first_token_t is not None else None

    return {
        "ok": True,
        "tokens": tokens_out,
        "elapsed_s": elapsed_s,
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms_list,
        "stream_tok_s": tokens_out / elapsed_s,
    }


def run_concurrency_wave(
    parsed_url: urllib.parse.ParseResult,
    model: str,
    concurrency: int,
    max_tokens: int,
    prompt_chars: int,
    timeout_s: float,
) -> dict[str, Any]:
    prompts = [
        [
            {
                "role": "user",
                "content": (
                    f"Request #{i}: Summarize how 4-bit Hadamard quantization reduces "
                    f"memory bandwidth pressure during LLM decode. "
                    + ("Context padding. " * max(0, prompt_chars // 17))
                ),
            }
        ]
        for i in range(concurrency)
    ]

    t_wave_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                stream_chat_completion,
                parsed_url,
                model,
                msgs,
                max_tokens,
                timeout_s,
            )
            for msgs in prompts
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wave_elapsed_s = max(time.perf_counter() - t_wave_start, 1e-6)

    ok_runs = [r for r in results if r["ok"]]
    failed_runs = [r for r in results if not r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_runs if r["ttft_ms"] is not None]
    all_itls = [v for r in ok_runs for v in r["itl_ms"]]
    total_tokens = sum(r["tokens"] for r in ok_runs)
    stream_rates = [r["stream_tok_s"] for r in ok_runs]

    return {
        "concurrency": concurrency,
        "requests_completed": len(ok_runs),
        "requests_failed": len(failed_runs),
        "errors": [r["error"] for r in failed_runs[:5]],
        "total_tokens": total_tokens,
        "wave_elapsed_s": round(wave_elapsed_s, 3),
        "aggregate_tok_s": round(total_tokens / wave_elapsed_s, 2),
        "per_stream_tok_s_mean": round(statistics.mean(stream_rates), 2) if stream_rates else 0.0,
        "ttft_ms": {
            "p50": percentile(ttfts, 50),
            "p99": percentile(ttfts, 99),
            "min": round(min(ttfts), 3) if ttfts else None,
            "max": round(max(ttfts), 3) if ttfts else None,
        },
        "itl_ms": {
            "p50": percentile(all_itls, 50),
            "p99": percentile(all_itls, 99),
            "mean": round(statistics.mean(all_itls), 3) if all_itls else None,
        },
    }


def run_prefix_cache_bench(
    parsed_url: urllib.parse.ParseResult,
    model: str,
    system_chars: int,
    warm_runs: int,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    system_prompt = make_system_prompt(system_chars)

    cold_res = stream_chat_completion(
        parsed_url,
        model,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Reply with one word: READY."},
        ],
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )

    warm_ttfts: list[float] = []
    warm_errors: list[str] = []
    for idx in range(warm_runs):
        res = stream_chat_completion(
            parsed_url,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Turn {idx + 1}: reply with OK."},
            ],
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        if res["ok"] and res["ttft_ms"] is not None:
            warm_ttfts.append(res["ttft_ms"])
        elif not res["ok"]:
            warm_errors.append(res["error"])

    cold_ttft = cold_res.get("ttft_ms")
    warm_p50 = percentile(warm_ttfts, 50)
    speedup = (
        round(cold_ttft / warm_p50, 2)
        if cold_ttft and warm_p50 and warm_p50 > 0
        else None
    )

    return {
        "system_prompt_chars": system_chars,
        "approx_system_tokens": system_chars // 4,
        "cold_ok": cold_res["ok"],
        "cold_ttft_ms": round(cold_ttft, 3) if cold_ttft is not None else None,
        "cold_error": cold_res.get("error"),
        "warm_runs_completed": len(warm_ttfts),
        "warm_ttft_ms": {
            "p50": warm_p50,
            "p99": percentile(warm_ttfts, 99),
            "samples": [round(x, 3) for x in warm_ttfts],
        },
        "warm_errors": warm_errors[:5],
        "speedup_x": speedup,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HG4 Engine Concurrency & Prefix-Cache Benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="Qwen4-35B-A3B-HG4-16R-OP")
    parser.add_argument(
        "--mode",
        choices=["concurrency", "prefix-cache", "single-stream"],
        default="concurrency",
    )
    parser.add_argument("--concurrency", default="1,8,32", help="Comma-separated concurrency levels")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt-chars", type=int, default=256)
    parser.add_argument(
        "--system-chars",
        type=int,
        default=32768,
        help="System prompt length in characters (~8k tokens at 4 chars/tok)",
    )
    parser.add_argument("--warm-runs", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", default="", help="Optional path to write JSON results")
    args = parser.parse_args()

    parsed_url = urllib.parse.urlparse(args.url)
    output_data: dict[str, Any] = {
        "url": args.url,
        "model": args.model,
        "mode": args.mode,
    }

    if args.mode == "single-stream":
        output_data["single_stream"] = run_concurrency_wave(
            parsed_url, args.model, 1, args.max_tokens, args.prompt_chars, args.timeout
        )
    elif args.mode == "concurrency":
        levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
        output_data["concurrency_sweeps"] = [
            run_concurrency_wave(
                parsed_url, args.model, c, args.max_tokens, args.prompt_chars, args.timeout
            )
            for c in levels
        ]
    elif args.mode == "prefix-cache":
        output_data["prefix_cache"] = run_prefix_cache_bench(
            parsed_url,
            args.model,
            args.system_chars,
            args.warm_runs,
            min(args.max_tokens, 32),
            args.timeout,
        )

    encoded = json.dumps(output_data, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(encoded + "\n")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
