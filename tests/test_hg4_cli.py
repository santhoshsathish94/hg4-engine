"""Unit tests for hg4 CLI, ctypes backend, deterministic converter, and OpenAI HTTP/SSE server."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from hg4 import backend, cli, convert, server


class _FakeEngine:
    def __init__(self, model_id: str = "test-hg4-model", slots: int = 32, prefix_cache: bool = True) -> None:
        self.model_id = model_id
        self.gpu_resident = False
        self.slots = slots
        self.prefix_cache = prefix_cache
        self.last_tools = None
        self.last_tool_choice = None

    def complete_iter(self, messages, max_tokens=128, temperature=0.0, tools=None, tool_choice=None):
        self.last_tools = tools
        self.last_tool_choice = tool_choice
        yield {"event": "stage", "prefix_hit": False, "delta_tokens": len(messages), "prefill_ms": 1.2}
        if tools:
            text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Chennai"}}</tool_call>'
        else:
            text = "hello from hg4"
        for tok in text.split(" "):
            yield {"event": "token", "text": tok + " ", "t_ms": 2.0}
        yield {"event": "done", "text": text, "meta": {"gen_tokens": 3, "slots": self.slots}}


def test_cli_help_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    res = subprocess.run([sys.executable, "-m", "hg4.cli", "--help"], capture_output=True, text=True, check=True)
    assert "HG4 Engine" in res.stdout
    for sub in ("serve", "convert", "info", "bench"):
        assert sub in res.stdout

    serve_help = subprocess.run(
        [sys.executable, "-m", "hg4.cli", "serve", "--help"], capture_output=True, text=True, check=True
    )
    assert "--mtp" in serve_help.stdout
    assert "--no-mtp" in serve_help.stdout
    assert "--cors" in serve_help.stdout

    rc = cli.main(["info", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert "cpu" in payload
    assert "cuda" in payload
    assert "libraries" in payload
    assert len(payload["supported_architectures"]) >= 5


def test_backend_loads_real_compiled_libraries() -> None:
    libs = backend.discover_libraries()
    assert libs["libhg4_fast_packer.so"] is not None
    assert libs["libqwen4_35b_hg4_engine.so"] is not None
    assert libs["libuniversal_hg4_engine.so"] is not None

    q4 = backend.load_qwen4_engine()
    isa_q4 = q4.qwen4_hg4_isa_name().decode("utf-8")
    assert len(isa_q4) > 0

    uhg = backend.load_universal_engine()
    isa_uhg = uhg.uhg_isa_name().decode("utf-8")
    assert len(isa_uhg) > 0

    packer = backend.load_fast_packer()
    assert hasattr(packer, "hg4_pack_16r_f32")
    assert len(packer.hg4_pack_16r_f32.argtypes) == 8


def test_deterministic_hg4_packing_verify_and_bf16(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((16, 128), dtype=np.float32)
    blob1, meta1 = convert.pack_tensor_hg4(
        w, name="model.layers.0.mlp.up_proj.weight", bits=4, deterministic=True, verify=True
    )
    blob2, meta2 = convert.pack_tensor_hg4(
        w, name="model.layers.0.mlp.up_proj.weight", bits=4, deterministic=True, verify=True
    )

    assert blob1[:4] == b"HG4R"
    assert blob1 == blob2
    assert meta1["used_c_packer"] is True
    assert meta1["cosine"] >= 0.98
    assert meta2["padded_shape"] == [16, 128]

    with pytest.raises(ValueError, match="Phase 1 supports 4-bit HG4 only"):
        convert.pack_tensor_hg4(w, name="w", bits=2)

    assert convert.validate_architecture({"architectures": ["Qwen3ForCausalLM"]}) == "Qwen3ForCausalLM"
    with pytest.raises(ValueError, match="Unsupported model architectures"):
        convert.validate_architecture({"architectures": ["UnknownFakeArch"]})

    convert.check_disk_space(tmp_path, 1024, assume_yes=False)

    # Verify BF16 safetensors loading without PyTorch
    f32_vals = np.array([[1.5, -2.25], [0.5, 3.0]], dtype=np.float32)
    bf16_u16 = (f32_vals.view(np.uint32) >> 16).astype(np.uint16)
    raw_bytes = bf16_u16.tobytes()
    header = json.dumps({"w_bf16": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, len(raw_bytes)]}}).encode(
        "utf-8"
    )
    sf_path = tmp_path / "bf16_test.safetensors"
    sf_path.write_bytes(struct.pack("<Q", len(header)) + header + raw_bytes)
    loaded = dict(convert._load_safetensors_tensors(sf_path))
    assert np.allclose(loaded["w_bf16"], f32_vals)


def test_server_health_models_chat_sse_cors_and_errors() -> None:
    engine = _FakeEngine()
    httpd = server.create_http_server("127.0.0.1", 0, engine, cors_origin=None)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") is None
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["slots"] == 32
            assert health["prefix_cache"] is True

        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as resp:
            assert resp.status == 200
            models = json.loads(resp.read().decode("utf-8"))
            assert models["object"] == "list"
            assert models["data"][0]["id"] == "test-hg4-model"

        req_body = json.dumps({
            "model": "test-hg4-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "tool_choice": "auto",
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=req_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            chat = json.loads(resp.read().decode("utf-8"))
            assert chat["choices"][0]["finish_reason"] == "tool_calls"
            assert chat["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
            assert engine.last_tool_choice == "auto"

        sse_body = json.dumps({
            "model": "test-hg4-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }).encode("utf-8")
        sse_req = urllib.request.Request(f"{base}/v1/chat/completions", data=sse_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(sse_req, timeout=5) as resp:
            assert resp.status == 200
            raw_sse = resp.read().decode("utf-8")
            assert "data: [DONE]" in raw_sse
            assert "chat.completion.chunk" in raw_sse
            assert '"created":' in raw_sse

        bad_req = urllib.request.Request(
            f"{base}/v1/chat/completions", data=b"{not-json", headers={"Content-Type": "application/json"}
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400

        big_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": str(server.MAX_BODY_BYTES + 1)},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_413:
            urllib.request.urlopen(big_req, timeout=5)
        assert exc_413.value.code == 413
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Explicit --cors sets Access-Control-Allow-Origin
    httpd_cors = server.create_http_server("127.0.0.1", 0, engine, cors_origin="https://example.com")
    port_cors = httpd_cors.server_address[1]
    t_cors = threading.Thread(target=httpd_cors.serve_forever, daemon=True)
    t_cors.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port_cors}/health", timeout=5) as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") == "https://example.com"
    finally:
        httpd_cors.shutdown()
        httpd_cors.server_close()
