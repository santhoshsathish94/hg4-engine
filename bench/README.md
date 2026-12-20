# HG4 Engine Benchmarks

Reproducible benchmark suite for measuring single-stream decode, multi-client concurrency (`1`, `8`, `32` slots), static prefix KV cache speedup (`8k` system prompt), and peak VRAM on a single 24 GB GPU (e.g., RTX 3090 or RTX 4090) in under 5 minutes.

## Quick Run

```bash
./bench/bench.sh
```

By default, `bench/bench.sh` launches `hg4 serve Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP --port 8080` and runs all four suites, writing structured results to `bench/results_<timestamp>.json`.

### Benchmarking an Already-Running Server (or `vLLM` / `llama.cpp` Baseline)

Set `HG4_SKIP_SERVER=1` and point `HG4_URL` / `HG4_MODEL` at any OpenAI-compatible `/v1/chat/completions` endpoint:

```bash
HG4_SKIP_SERVER=1 \
HG4_URL="http://127.0.0.1:8000/v1/chat/completions" \
HG4_MODEL="Qwen/Qwen3-30B-A3B" \
./bench/bench.sh
```

## What `bench/bench.sh` Measures

1. **Single-Stream Decode (`--mtp` and `--no-mtp`):** Prompt processing and token generation speed for `concurrency = 1`.
2. **Headline Concurrency (`1`, `8`, `32` clients):** Aggregate throughput (`tok/s`), `p50`/`p99` Time-to-First-Token (TTFT), and `p50`/`p99` Inter-Token Latency (ITL) against `/v1/chat/completions` with SSE streaming.
3. **Cold vs. Warm Static Prefix KV Cache (`8k` system prompt):** Measures cold prefill TTFT vs. warm repeated-prefix TTFT across 5 consecutive turns.
4. **Peak VRAM & Hardware Metadata:** Polls `nvidia-smi` throughout the run and records GPU name, NVIDIA driver version, CUDA version, peak VRAM (`MB`), and the git commit hash.

## Standalone Python Client (`run_concurrency_bench.py`)

`bench/run_concurrency_bench.py` uses only the Python standard library and can be invoked directly:

```bash
python3 bench/run_concurrency_bench.py \
  --url http://127.0.0.1:8080/v1/chat/completions \
  --model Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP \
  --mode concurrency \
  --concurrency 1,8,32 \
  --max-tokens 128
```

## Configuration Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HG4_MODEL` | `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP` | Model ID or local `.hg4` path |
| `HG4_HOST` | `127.0.0.1` | Server bind/target host |
| `HG4_PORT` | `8080` | Server port |
| `HG4_URL` | `http://127.0.0.1:8080/v1/chat/completions` | Full chat completions endpoint URL |
| `HG4_CONCURRENCY` | `1,8,32` | Comma-separated concurrency levels |
| `HG4_MAX_TOKENS` | `128` | Max tokens generated per request |
| `HG4_SKIP_SERVER` | `0` | Set to `1` to target an already-running server |
| `HG4_WAIT_SECS` | `600` | Max seconds to wait for server readiness (allows ~20 GB HF download) |
