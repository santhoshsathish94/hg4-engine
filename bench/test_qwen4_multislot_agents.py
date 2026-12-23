#!/usr/bin/env python3
"""End-to-end verification & throughput gate for Option A (Qwen4MultiSlotAdapter).

Tests (all over real HTTP/SSE against --multi-slot server):
1. N=1 solo greedy baseline for Prompt A and Prompt B
2. N=2 clubbed parity (A + B concurrently -> compare exact outputs vs solo, verify clubbed_batch_max >= 2)
3. Slot reuse reset (follow-up unrelated prompt must not leak prior slot's codeword)
4. Chunked prefill (L > tok_cap=512) with needle concurrently with a decoding slot
5. X-HG4-Session memory isolation (agent_red vs agent_blue)
6. slot_stride bounds guard (oversized prompt returns explicit error, healthy slot still works)
7. N=4 and N=8 concurrent agent throughput sweep (aggregate tok/s, per-agent tok/s, TTFT, batch_max)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from typing import Any


def post_sse(base_url: str, messages: list[dict[str, str]], max_tokens: int = 64, session_id: str | None = None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if session_id:
        headers["X-HG4-Session"] = session_id
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_ms = None
    tokens: list[str] = []
    meta: dict[str, Any] = {}
    stage: dict[str, Any] = {}
    err: str | None = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            p = ln[5:].strip()
            if p == "[DONE]":
                break
            pkt = json.loads(p)
            if "error" in pkt:
                err = str(pkt["error"].get("message", pkt["error"]))
                break
            if "hg4_stage" in pkt:
                stage = pkt["hg4_stage"]
            if "hg4_metrics" in pkt:
                meta = pkt["hg4_metrics"]
            choices = pkt.get("choices") or []
            if choices:
                txt = (choices[0].get("delta") or {}).get("content")
                if txt:
                    if first_tok_ms is None:
                        first_tok_ms = (time.perf_counter() - t0) * 1000.0
                    tokens.append(txt)
    wall_s = time.perf_counter() - t0
    return {
        "text": "".join(tokens),
        "wall_s": wall_s,
        "ttft_ms": first_tok_ms,
        "stage": stage,
        "meta": meta,
        "error": err,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    args = ap.parse_args()
    url = args.url.rstrip("/")

    prompt_a = [{"role": "user", "content": "Remember codeword ALPHA-19. In one short sentence, what is 17 multiplied by 23?"}]
    prompt_b = [{"role": "user", "content": "Remember codeword BRAVO-77. In one short sentence, what is the capital of France?"}]

    print("=== Gate 1: N=1 Solo Greedy Baseline ===")
    solo_a = post_sse(url, prompt_a, max_tokens=48, session_id="gate1_a")
    solo_b = post_sse(url, prompt_b, max_tokens=48, session_id="gate1_b")
    print(f"SOLO A | slot={solo_a['meta'].get('slot_id')} | {solo_a['meta'].get('decode_tok_s')} tok/s | {solo_a['text'].strip()!r}")
    print(f"SOLO B | slot={solo_b['meta'].get('slot_id')} | {solo_b['meta'].get('decode_tok_s')} tok/s | {solo_b['text'].strip()!r}")
    assert not solo_a["error"] and not solo_b["error"]

    print("\n=== Gate 2: N=2 Clubbed Greedy Parity (Concurrent) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(post_sse, url, prompt_a, 48, "gate2_a")
        fb = ex.submit(post_sse, url, prompt_b, 48, "gate2_b")
        ra, rb = fa.result(), fb.result()
    print(f"CLUB A | slot={ra['meta'].get('slot_id')} | batch_max={ra['meta'].get('clubbed_batch_max')} | {ra['meta'].get('decode_tok_s')} tok/s | {ra['text'].strip()!r}")
    print(f"CLUB B | slot={rb['meta'].get('slot_id')} | batch_max={rb['meta'].get('clubbed_batch_max')} | {rb['meta'].get('decode_tok_s')} tok/s | {rb['text'].strip()!r}")
    print(f"EXACT PARITY: A={ra['text'] == solo_a['text']} B={rb['text'] == solo_b['text']}")
    assert max(ra["meta"].get("clubbed_batch_max", 0), rb["meta"].get("clubbed_batch_max", 0)) >= 2
    assert "BRAVO-77" not in ra["text"] and "ALPHA-19" not in rb["text"]

    print("\n=== Gate 3: Slot Reuse Reset (Zero Residue) ===")
    reuse = post_sse(
        url,
        [{"role": "user", "content": "If I gave you any codeword earlier in this conversation, repeat it; otherwise reply ONLY: NONE."}],
        max_tokens=16,
        session_id="gate3_clean",
    )
    print(f"REUSE  | slot={reuse['meta'].get('slot_id')} | {reuse['text'].strip()!r}")
    assert "ALPHA-19" not in reuse["text"] and "BRAVO-77" not in reuse["text"]

    print("\n=== Gate 4: Chunked Prefill (L > 512) Concurrent With Decoding Slot ===")
    filler = "log_entry status=ok service=worker latency_ms=12 region=eu-central\n" * 45
    long_prompt = [{"role": "user", "content": f"Context:\n{filler}\nNEEDLE_TOKEN=CEDAR-904\n{filler}\nWhat is NEEDLE_TOKEN? Reply with just the token."}]
    short_prompt = [{"role": "user", "content": "Write 60 words describing how a river delta forms."}]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fs = ex.submit(post_sse, url, short_prompt, 64, "gate4_short")
        time.sleep(0.05)
        fl = ex.submit(post_sse, url, long_prompt, 24, "gate4_long")
        rs, rl = fs.result(), fl.result()
    print(f"LONG   | delta_tok={rl['meta'].get('delta_tokens')} | slot={rl['meta'].get('slot_id')} | batch_max={rl['meta'].get('clubbed_batch_max')} | {rl['text'].strip()!r}")
    print(f"SHORT  | gen_tok={rs['meta'].get('gen_tokens')} | slot={rs['meta'].get('slot_id')} | batch_max={rs['meta'].get('clubbed_batch_max')} | err={rs['error']}")
    assert not rl["error"] and not rs["error"]
    assert rl["meta"].get("delta_tokens", 0) > 512
    assert "CEDAR-904" in rl["text"], f"Missed needle! Got: {rl['text']!r}"

    print("\n=== Gate 5: X-HG4-Session Memory Isolation ===")
    _ = post_sse(url, [{"role": "user", "content": "Please store this secret: my project codeword is RED-PINE-42."}], max_tokens=24, session_id="agent_red")
    leak_chk = post_sse(url, [{"role": "user", "content": "What is my project codeword?"}], max_tokens=24, session_id="agent_blue")
    recall_chk = post_sse(url, [{"role": "user", "content": "What is my project codeword?"}], max_tokens=24, session_id="agent_red")
    print(f"BLUE (should NOT know): {leak_chk['text'].strip()!r}")
    print(f"RED  (should recall)  : {recall_chk['text'].strip()!r}")
    assert "RED-PINE-42" not in leak_chk["text"], "Memory leaked across sessions!"
    assert "RED-PINE-42" in recall_chk["text"], "Memory failed to recall in own session!"

    print("\n=== Gate 6: slot_stride Bounds Guard (Oversized Prompt) ===")
    huge_txt = "word " * 5000  # > 4096 slot_stride for 8 slots
    huge_res = post_sse(url, [{"role": "user", "content": huge_txt}], max_tokens=16, session_id="gate6_huge")
    print(f"HUGE   | err={huge_res['error']!r}")
    assert huge_res["error"] and "slot_stride" in huge_res["error"]
    after_ok = post_sse(url, [{"role": "user", "content": "Reply ONLY: ALIVE"}], max_tokens=8, session_id="gate6_after")
    print(f"AFTER  | {after_ok['text'].strip()!r} (err={after_ok['error']})")
    assert not after_ok["error"] and "ALIVE" in after_ok["text"]

    print("\n=== Gate 7: Concurrent Isolated Agents Throughput (N=4, N=8) ===")
    topics = [
        "Explain binary search in 90 words.",
        "Explain hash tables in 90 words.",
        "Explain TCP three-way handshake in 90 words.",
        "Explain Walsh-Hadamard transform in 90 words.",
        "Explain database MVCC in 90 words.",
        "Explain LRU cache eviction in 90 words.",
        "Explain memory bandwidth bounds in 90 words.",
        "Explain git worktrees in 90 words.",
    ]
    for n in (4, 8):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [
                ex.submit(post_sse, url, [{"role": "user", "content": topics[i]}], 96, f"sweep_{n}_{i}")
                for i in range(n)
            ]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        errs = [r["error"] for r in res if r["error"]]
        tot_tok = sum(r["meta"].get("gen_tokens", 0) for r in res)
        bmax = max(r["meta"].get("clubbed_batch_max", 0) for r in res)
        ttfts = [r["ttft_ms"] for r in res if r["ttft_ms"] is not None]
        agg_tps = tot_tok / wall if wall > 0 else 0.0
        print(
            f"N={n} | wall={wall:.2f}s | tot_tok={tot_tok} | agg={agg_tps:.1f} tok/s | "
            f"per_agent={agg_tps/n:.1f} tok/s | batch_max={bmax} | "
            f"ttft_p50={sorted(ttfts)[len(ttfts)//2]:.0f}ms | ttft_max={max(ttfts):.0f}ms | errs={len(errs)}"
        )
        assert not errs, f"Errors in N={n}: {errs}"
        assert bmax >= min(n, 4), f"Expected clubbing >= {min(n, 4)}, got {bmax}"

    print("\nALL 7 GATES PASSED!")


if __name__ == "__main__":
    main()
