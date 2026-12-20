"""Tests for hg4.memory: >1M-token persistent recall, belief-collapse, redaction, and server wiring."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from hg4 import server
from hg4.memory import PersistentMemoryStore, redact_secrets


class _RecordingEngine:
    def __init__(self) -> None:
        self.model_id = "test-hg4-mem"
        self.gpu_resident = False
        self.slots = 32
        self.prefix_cache = True
        self.seen_messages: list[list[dict]] = []

    def complete_iter(self, messages, max_tokens=128, temperature=0.0, tools=None, tool_choice=None):
        self.seen_messages.append([dict(m) for m in messages])
        yield {"event": "stage", "prefix_hit": True, "delta_tokens": len(messages), "prefill_ms": 0.5}
        reply = "Acknowledged, stored in memory."
        yield {"event": "token", "text": reply, "t_ms": 1.0}
        yield {"event": "done", "text": reply, "meta": {"gen_tokens": 5}}


def test_secret_redaction_strips_all_key_prefixes(tmp_path: Path) -> None:
    raw = (
        "Tokens: openai=sk-proj-abc1234567890XYZ github=ghp_1234567890abcdef1234 "
        "hf=hf_AbCdEfGhIjKlMnOpQr google=AIzaSyDaGmWKa4JsXZ-9aBcDeF aws=AKIAIOSFODNN7EXAMPLE"
    )
    redacted = redact_secrets(raw)
    for secret in (
        "sk-proj-abc1234567890XYZ",
        "ghp_1234567890abcdef1234",
        "hf_AbCdEfGhIjKlMnOpQr",
        "AIzaSyDaGmWKa4JsXZ-9aBcDeF",
        "AKIAIOSFODNN7EXAMPLE",
    ):
        assert secret not in redacted
    assert redacted.count("[REDACTED]") == 5

    db_path = tmp_path / "secrets.db"
    with PersistentMemoryStore(db_path=db_path) as mem:
        mem.ingest("sec-sess", "user", raw)
        recalled = mem.recall("Tokens openai github hf google aws", session_id="sec-sess")
        assert "hf_AbCdEfGhIjKlMnOpQr" not in recalled
        assert "sk-proj-abc1234567890XYZ" not in recalled
        assert "[REDACTED]" in recalled

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT content FROM memories").fetchall()
        joined = "\n".join(r[0] for r in rows)
        assert "hf_AbCdEfGhIjKlMnOpQr" not in joined
        assert "sk-proj-abc1234567890XYZ" not in joined
    finally:
        conn.close()


def test_belief_collapse_supersedes_id_returns_only_corrected_fact(tmp_path: Path) -> None:
    db_path = tmp_path / "belief.db"
    with PersistentMemoryStore(db_path=db_path, chunk_chars=120, overlap_chars=20) as mem:
        old_id = mem.ingest(
            "s-belief",
            "user",
            "Cluster deployment target for Atlas gateway is eu-west-1 with primary port 7443. "
            "All Atlas gateway health checks currently route through eu-west-1.",
        )
        mem.ingest(
            "s-belief",
            "user",
            "Correction: Cluster deployment target for Atlas gateway is ap-south-1 with primary port 8443.",
            supersedes_id=old_id,
        )
        recalled = mem.recall("Atlas gateway cluster deployment target port", session_id="s-belief")
        assert "ap-south-1" in recalled
        assert "8443" in recalled
        assert "eu-west-1" not in recalled
        assert "7443" not in recalled
        assert mem.count(active_only=True, session_id="s-belief") == 1
        assert mem.count(active_only=False, session_id="s-belief") >= 2


def test_over_one_million_tokens_ingest_and_sub5ms_recall_latency(tmp_path: Path) -> None:
    db_path = tmp_path / "million_tokens.db"
    topics = [
        "kubernetes scheduler pod affinity topology spread constraints",
        "hadamard grouped quantization warp shuffle cuda kernel bandwidth",
        "postgresql mvcc vacuum wal checkpoint replication slot latency",
        "fastapi uvicorn asyncio event loop connection pool backpressure",
        "nvme pcie gen4 dma ring buffer io_uring submission queue",
        "dnssec ed25519 signature verification certificate transparency log",
    ]
    # 20 distinct domain batches so each topic spans ~5% of the >4.2 MB (>1M token) corpus.
    batch_texts = []
    for t_idx in range(20):
        topic = topics[t_idx] if t_idx < len(topics) else f"subsystem_{t_idx} telemetry pipeline metric_{t_idx}"
        para = " ".join(
            f"Telemetry record alpha_{(t_idx * 13 + i) % 97} beta_{(t_idx * 7 + i) % 53} observes {topic} "
            f"with throughput_mbps={(i * 17) % 9000} and shard_id=shard_{(i * 7) % 256}."
            for i in range(12)
        )
        batch_texts.append("\n".join([para] * 25))  # ~43 KB per ingest call

    total_chars = 0
    with PersistentMemoryStore(db_path=db_path) as mem:
        for batch_idx in range(100):
            chunk_payload = f"[Batch {batch_idx}] " + batch_texts[batch_idx % len(batch_texts)]
            total_chars += len(chunk_payload)
            mem.ingest("million-sess", "assistant", chunk_payload)
            if batch_idx == 15:
                needle_1 = "Project Zephyr failover quorum endpoint is zephyr-quorum-09.internal:9443."
                total_chars += len(needle_1)
                mem.ingest("million-sess", "user", needle_1)
            elif batch_idx == 85:
                needle_2 = "Crimson Falcon calibration offset is 0.004172 radians on gimbal axis Z."
                total_chars += len(needle_2)
                mem.ingest("million-sess", "user", needle_2)

        assert total_chars > 4_000_000, f"Expected >4MB (~1M+ tokens), got {total_chars}"
        assert mem.count(active_only=True, session_id="million-sess") > 5000

    # Reopen from disk to prove persistence across restarts and measure cold/warm recall latency.
    with PersistentMemoryStore(db_path=db_path) as mem_reopened:
        queries = [
            "Project Zephyr failover quorum endpoint",
            "Crimson Falcon calibration offset gimbal axis",
            "hadamard grouped quantization cuda kernel bandwidth",
            "postgresql mvcc vacuum wal checkpoint",
            "nvme pcie dma ring buffer io_uring",
        ]
        latencies_ms: list[float] = []
        for idx in range(30):
            q = queries[idx % len(queries)]
            t0 = time.perf_counter_ns()
            block = mem_reopened.recall(q, session_id="million-sess", top_k=6, max_chars=2400)
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            latencies_ms.append(dt_ms)
            assert block.startswith("[Persistent Context Recall]")
            assert len(block) <= 2400

        assert "zephyr-quorum-09.internal:9443" in mem_reopened.recall(
            "Project Zephyr failover quorum endpoint", session_id="million-sess"
        )
        assert "0.004172 radians" in mem_reopened.recall(
            "Crimson Falcon calibration offset gimbal", session_id="million-sess"
        )

    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2]
    p99 = latencies_ms[int(len(latencies_ms) * 0.99)]
    print(f"\n[hg4.memory 1M+ tok benchmark] chars={total_chars} p50={p50:.3f}ms p99={p99:.3f}ms")
    assert p50 < 5.0, f"Expected p50 < 5.0 ms, got {p50:.3f} ms"
    assert p99 < 15.0, f"Expected p99 < 15.0 ms, got {p99:.3f} ms"


def test_cli_and_server_memory_wiring_preserves_prefix_cache(tmp_path: Path) -> None:
    serve_help = subprocess.run(
        [sys.executable, "-m", "hg4.cli", "serve", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--memory-db" in serve_help.stdout
    assert "--memory-dsn" in serve_help.stdout

    db_path = tmp_path / "srv_mem.db"
    engine = _RecordingEngine()
    with PersistentMemoryStore(db_path=db_path) as mem:
        wrapped = server.MemoryEngineWrapper(engine, mem, session_id="http-s1")
        httpd = server.create_http_server("127.0.0.1", 0, wrapped)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            req1 = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "test-hg4-mem",
                        "messages": [
                            {"role": "system", "content": "You are Clover."},
                            {"role": "user", "content": "Remember that Meridian codename is SOLARIS-42."},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req1, timeout=5) as resp:
                assert resp.status == 200

            req2 = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "test-hg4-mem",
                        "messages": [
                            {"role": "system", "content": "You are Clover."},
                            {"role": "user", "content": "What is the Meridian codename?"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=5) as resp:
                assert resp.status == 200

            assert len(engine.seen_messages) == 2
            turn2_msgs = engine.seen_messages[1]
            # Static messages[0] must remain untouched for 33x prefix KV cache hit.
            assert turn2_msgs[0] == {"role": "system", "content": "You are Clover."}
            assert turn2_msgs[1]["role"] == "system"
            assert "[Persistent Context Recall]" in turn2_msgs[1]["content"]
            assert "SOLARIS-42" in turn2_msgs[1]["content"]
            assert turn2_msgs[2]["role"] == "user"
        finally:
            httpd.shutdown()
            httpd.server_close()
