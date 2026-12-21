"""End-to-end Python ctypes tests for the HG4 v2 Universal Runtime."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hg4 import backend
from hg4.pack_hg4f import write_tiny_e2e


def _has_v2_lib() -> bool:
    libs = backend.discover_libraries()
    return (libs.get("libhg4_v2.so") is not None) or (libs.get("libhg4_v2_cpu.so") is not None)


@pytest.mark.skipif(not _has_v2_lib(), reason="libhg4_v2(_cpu).so not built on this platform")
def test_v2_python_session_two_models_interleaved(tmp_path: Path) -> None:
    hg4_path = tmp_path / "tiny_e2e.hg4"
    write_tiny_e2e(str(hg4_path))

    with (
        backend.HG4V2Session(hg4_path, backend="cpu", kv_cap=64, n_slots=8) as s1,
        backend.HG4V2Session(hg4_path, backend="cpu", kv_cap=64, n_slots=4) as s2,
    ):
        assert s1.vocab_size == 32
        assert s1.n_layers == 2
        assert s2.vocab_size == 32

        log1 = s1.forward(tokens=[1, 2], positions=[0, 1])
        log2 = s2.forward(tokens=[1, 2], positions=[0, 1])
        log1_again = s1.forward(tokens=[1, 2], positions=[0, 1])

        assert len(log1) == 32
        assert all(math.isfinite(x) for x in log1)
        assert max(abs(a - b) for a, b in zip(log1, log2)) < 1e-5
        assert max(abs(a - b) for a, b in zip(log1, log1_again)) < 1e-5

        # Zero-copy prefix share & cleanup
        s1.seq_cp(0, 1, 0, 2)
        s1.seq_rm(1, 0, 2)


@pytest.mark.skipif(not _has_v2_lib(), reason="libhg4_v2(_cpu).so not built on this platform")
def test_v2_openai_http_and_sse_server(tmp_path: Path) -> None:
    import json
    import threading
    import urllib.request

    from hg4.server import HG4ServerConfig, create_http_server, load_engine

    hg4_path = tmp_path / "tiny_e2e.hg4"
    write_tiny_e2e(str(hg4_path))

    cfg = HG4ServerConfig(model=str(hg4_path), gpus="none", slots=4, v2=True)
    engine = load_engine(cfg)
    httpd = create_http_server("127.0.0.1", 0, engine)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            assert r.status == 200

        req_body = json.dumps({
            "model": str(hg4_path),
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["choices"][0]["message"]["role"] == "assistant"
            assert data["hg4_metrics"]["completion_tokens"] >= 1
            assert data["hg4_metrics"]["backend"] == "hg4_v2"

        req_sse_body = json.dumps({
            "model": str(hg4_path),
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "stream": True,
        }).encode("utf-8")
        req_sse = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_sse_body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_sse) as r:
            assert r.status == 200
            raw_sse = r.read().decode("utf-8")
            assert "data: [DONE]" in raw_sse

        # Verify 4 concurrent requests with shared system prompt hit seq_cp prefix cache & club together
        from concurrent.futures import ThreadPoolExecutor

        def _send(idx: int) -> dict:
            body = json.dumps({
                "model": str(hg4_path),
                "messages": [
                    {"role": "system", "content": "shared-prefix"},
                    {"role": "user", "content": f"q{idx}"},
                ],
                "max_tokens": 6,
                "stream": False,
            }).encode("utf-8")
            rq = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(rq) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_send, range(4)))
        assert len(results) == 4
        assert any(r["hg4_metrics"]["prefix_hit"] for r in results)
        assert all(r["hg4_metrics"]["completion_tokens"] == 6 for r in results)
    finally:
        httpd.shutdown()
        httpd.server_close()
        engine.close()

    # Verify decoupled queue with 2 independent workers pulling batches without waiting on each other
    from hg4.server import HG4V2EngineAdapter

    multi_engine = HG4V2EngineAdapter(hg4_path, model_id="tiny-2w", slots=4, backend="cpu", workers=2)
    try:
        def _run_item(i: int) -> dict:
            done_ev = {}
            for ev in multi_engine.complete_iter(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": f"job-{i}"}],
                max_tokens=4,
            ):
                if ev.get("event") == "done":
                    done_ev = ev
            return done_ev

        with ThreadPoolExecutor(max_workers=6) as ex:
            outs = list(ex.map(_run_item, range(6)))
        assert len(outs) == 6
        assert all(o["meta"]["completion_tokens"] == 4 for o in outs)
        assert all(o["meta"]["worker_id"] in (0, 1) for o in outs)
    finally:
        multi_engine.close()

    # Verify full config-driven deployment (model + hardware + runtime + server from JSON)
    cfg_file = tmp_path / "deploy.json"
    cfg_file.write_text(
        json.dumps(
            {
                "model_config": {"model": str(hg4_path), "v2": True, "eos_token_ids": []},
                "hardware": {"backend": "cpu", "gpus": "none", "workers": 2},
                "runtime": {"slots": 4, "kv_cap": 128, "prefix_cache": True, "default_max_tokens": 3},
                "server": {"host": "127.0.0.1", "port": 0, "queue_size": 64},
            }
        ),
        encoding="utf-8",
    )
    loaded_cfg = HG4ServerConfig.from_json(cfg_file)
    assert loaded_cfg.backend == "cpu"
    assert loaded_cfg.workers == 2
    assert loaded_cfg.kv_cap == 128
    assert loaded_cfg.default_max_tokens == 3
    cfg_engine = load_engine(loaded_cfg)
    try:
        done = {}
        for ev in cfg_engine.complete_iter([{"role": "user", "content": "cfg"}], max_tokens=loaded_cfg.default_max_tokens):
            if ev.get("event") == "done":
                done = ev
        assert done["meta"]["completion_tokens"] == 3
    finally:
        cfg_engine.close()
