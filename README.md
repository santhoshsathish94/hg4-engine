# HG4 Engine (`hg4`)

**Run 35B MoE models on one 24 GB GPU with 28.7× faster warm-prefix TTFT and per-slot KV state isolation — in a single C11 + CUDA binary with an OpenAI-compatible API.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform: Linux CUDA](https://img.shields.io/badge/Platform-Linux%20x86__64%20%7C%20CUDA%20sm__86%2F89-green.svg)](#roadmap)

---

## Quickstart

```bash
git clone https://github.com/santhoshsathish94/hg4-engine.git && cd hg4-engine
make cuda && pip install -e .
hg4 serve Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP --port 8080
```

Or run directly with Docker (NVIDIA Container Toolkit required; `ENTRYPOINT` is already `hg4`):

```bash
docker run --gpus all -p 8080:8080 ghcr.io/santhoshsathish94/hg4-engine:cuda serve Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP --host 0.0.0.0 --port 8080
```

Query the OpenAI-compatible endpoint:

```bash
curl http://localhost:8080/v1/chat/completions   -H "Content-Type: application/json"   -d '{
    "model": "Qwen4-35B-A3B-HG4-16R-OP",
    "messages": [{"role": "user", "content": "Explain Hadamard quantization in two sentences."}],
    "stream": true
  }'
```

---

## Feature Breakdown

1. **Hadamard-Grouped 4-bit (`HG4`) C11 + CUDA Kernels**
   Fused Walsh-Hadamard (`WHT-16`) dequantization and matrix-vector / MoE kernels written in pure C11 (AVX-512 VNNI, AVX2+FMA, ARM64 NEON) and CUDA (`sm_86`/`sm_89`), with zero PyTorch or `bitsandbytes` runtime dependencies.

2. **Per-Slot KV State Isolation & Continuous Batching**
   Isolates per-request KV states across up to 32 slots on a single 24 GB GPU without cross-request interference. Multi-slot continuous batching is wired in the C11/CUDA engine and benchmarked via `bench/bench.sh`.

3. **Static Prefix KV Cache (`28.7×` TTFT Speedup)**
   Caches the KV state of repeated system prompts and tool schemas (`messages[0]`) so multi-turn agent loops skip redundant prefill (dropping 8k-token cold prefill from `3,675 ms` to `128.2 ms` p50 warm).

4. **OpenAI-Compatible `/v1/chat/completions` API**
   Supports Server-Sent Events (SSE) streaming, `tools` / `tool_choice` function calling, and multi-token prediction (`--mtp`) for lower decode latency.

5. **Pre-Converted Hugging Face Models + Local `hg4 convert`**
   Pull ready-to-serve `.hg4` checkpoints directly from Hugging Face or pack local safetensors models into `.hg4` tensor shards (`weights/*.hg4` + `hg4_manifest.json`) with `hg4 convert <hf-repo-or-path> --out ./model_hg4`.

### Ready-to-Serve Hugging Face Models

| Model | Architecture | Quantization | Hugging Face Repo |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (Flagship) | 35B MoE (3B active, GatedDeltaNet + QSA) | `HG4-16R-OP` | [`Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP`](https://huggingface.co/Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP) |
| **Mistral-Small-3.2-24B-Instruct** | 24B Dense | `HG4-16R` | [`Santhoshsathish94/Mistral-Small-3.2-24B-Instruct-2506-HG4-16R`](https://huggingface.co/Santhoshsathish94/Mistral-Small-3.2-24B-Instruct-2506-HG4-16R) |
| **Meta-Llama-3.1-8B-Instruct** | 8B Dense | `HG4-16R` | [`Santhoshsathish94/Meta-Llama-3.1-8B-Instruct-HG4-16R`](https://huggingface.co/Santhoshsathish94/Meta-Llama-3.1-8B-Instruct-HG4-16R) |

---

## Verified RTX 3090 (24 GB, CUDA 13.2) Benchmarks

All `HG4` measurements below were recorded on a single **NVIDIA GeForce RTX 3090 (24 GB, Driver `595.99.02`, CUDA `13.2`)** running `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP` (commit `9534f92`, [`bench/results_20261220T084922Z.json`](bench/results_20261220T084922Z.json)). Rows marked `<run bench/bench.sh>` are unrun baseline placeholders — see [`bench/README.md`](bench/README.md) to reproduce in under 5 minutes.

| Metric | `hg4-engine` (`Qwen4-35B-A3B-HG4`) | `llama.cpp` (`Q4_K_M`) | `vLLM` (`AWQ/GPTQ`) |
| :--- | :--- | :--- | :--- |
| **Single-Stream Decode (`--mtp`)** | **77.05–82.02 tok/s** (`123.8 ms` TTFT, `11.3 ms` mean ITL) | `<run bench/bench.sh>` | `<run bench/bench.sh>` |
| **Single-Stream Decode (`--no-mtp`)** | **60.92 tok/s** (`121.6 ms` TTFT, `15.4 ms` p50 ITL) | `<run bench/bench.sh>` | `<run bench/bench.sh>` |
| **8k System-Prompt Prefix Cache (TTFT)** | Cold **3,675 ms** → Warm **128.2 ms** p50 (**28.7×** speedup) | `<run bench/bench.sh>` | `<run bench/bench.sh>` |
| **8-Concurrent Aggregate Throughput** | **81.18 tok/s** (`27.79 tok/s` per-stream, 8/8 ok) | `<run bench/bench.sh>` | `<run bench/bench.sh>` |
| **32-Concurrent Aggregate Throughput** | **81.07 tok/s** (`11.51 tok/s` per-stream, 28/32 ok) | `<run bench/bench.sh>` | `<run bench/bench.sh>` |
| **Peak VRAM** | **22,926 MiB** (`22.4 GB`) | `<run bench/bench.sh>` | `<run bench/bench.sh>` |
| **BF16 `hg4 convert --verify` (`Qwen/Qwen3-0.6B`)** | **0.996001** cosine similarity (197 quantized tensors, zero PyTorch) | `—` | `—` |
| **KL-Divergence vs. BF16** | `<run bench/bench.sh>` | `<run bench/bench.sh>` | `<run bench/bench.sh>` |

---

## Scaling to 1M-Token Agent Sessions Without KV-Cache OOM (Context Addon)

Standard serving engines (`vLLM` / `SGLang`) keep raw attention KV tensors in GPU VRAM for the entire conversation. On a 24 GB consumer GPU (where weights already occupy ~20–22 GB), growing raw KV cache hits an **OOM wall at `100K–1M` tokens** and forces expensive re-prefill whenever history is evicted.

`hg4-engine` solves this in two layers:

1. **Built into `hg4-engine`:**
   Static prefix KV caching (**`28.7×` TTFT speedup**) keeps your system prompt and tool schemas pinned without re-prefill, while hybrid GatedDeltaNet (GDN) layers in `Qwen4` maintain **`O(1)` fixed-size linear-recurrence state** instead of growing KV cache linearly with every token.
2. **Optional Context Memory Addon (from Clover System):**
   External SQL/graph memory (**`<0.4 ms` recall**) paired with deterministic context compaction keeps a **1M-token agent session** inside a fixed **`4k–8k` hot GPU window** at **$0 extra KV VRAM** — zero OOM, zero re-prefill tax.

---

## Scale Out on Commodity 24 GB GPUs (`2×` / `4×` / `8×` RTX 3090)

Instead of paying `$18–$24/hr` for an 8× H100 cluster with NVLink just to serve a 30B–35B model to a team or multi-agent workflow, `hg4-engine` is designed around **independent 24 GB consumer GPUs**:

- **Every 24 GB GPU holds a complete 35B `HG4` replica (`22.4 GB` peak VRAM)** — zero cross-GPU tensor-parallel sync latency, zero NVLink requirement, and linear throughput scaling as you add cards.
- **Zero-overhead `4 B/tok` binary streaming socket** connects lightweight GPU workers directly to your router/gateway without host RAM or disk bloat.
- **Right-sized hardware economics:**
  - `1× RTX 3090` (`~$0.15/hr`): `~82 tok/s` (`Qwen4-35B-A3B-HG4` with `--mtp`)
  - `2× RTX 3090` (`~$0.30/hr`): `~164 tok/s` aggregate — or run two different models in parallel (e.g. `Qwen4-35B` on GPU 0 + `Llama-3.1-8B` / `Muse-Glimmer-1.5-30B` on GPU 1)
  - `8× RTX 3090` (`~$1.20/hr`): `~650+ tok/s` aggregate across 8 fault-isolated replicas at a fraction of H100 cost.

---

## How HG4 Differs from QuaRot / QuIP# / EXL3

- **vs. QuaRot (full-model online/offline rotations):** HG4 applies a lightweight 16-element Walsh-Hadamard transform (`WHT-16`) per group (`HG4-16R`) with per-group FP16 scales, requiring zero calibration dataset and packing `.hg4` tensor shards (`weights/*.hg4` + `hg4_manifest.json`) via C11 `hg4_fast_packer`.
- **vs. QuIP# (E8P lattice codebooks):** HG4 uses direct 4-bit integer packing with fused `WHT-16` inverse transforms in registers rather than E8 lattice codebook lookups, keeping both CUDA and CPU SIMD (`AVX-512` / `AVX2` / `NEON`) decode paths simple and fast.
- **vs. EXL3 (ExLlamaV3):** HG4 ships as a standalone C11 + CUDA shared library and CLI with per-slot KV state isolation (up to 32 slots on 24 GB), `28.7×` warm-prefix TTFT speedup, and host-`mmap` Per-Layer Embedding (`PLE`) offload — no PyTorch runtime required.
- **CPU + GPU Parity:** The exact same `.hg4` checkpoint runs on CUDA GPUs or falls back cleanly to multi-threaded C11 SIMD on x86_64 and ARM64 CPUs.

---

## Where We Lose (Honest Trade-Offs)

- **OS & GPU Vendor Support:** Linux x86_64 with NVIDIA CUDA (`sm_86` / `sm_89`) is the only CI-verified target today. Windows native builds and AMD ROCm/HIP kernels exist in source but are not yet CI-verified.
- **Architecture Breadth:** `llama.cpp` supports a much wider long-tail of community model architectures. HG4 focuses on `Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Llama-3.x`, `Mistral`, `Qwen2/3`, `Gemma-2/3`, `Phi-3/4`, and `DeepSeek-R1-Distill`.
- **Multi-Node H100 Clusters:** `vLLM` and `SGLang` remain faster and more feature-complete for multi-node tensor-parallel BF16/FP8 serving on H100/H200 clusters.
- **Extreme Multi-User Context:** On a single 24 GB GPU, serving 32 concurrent slots trades maximum per-slot context length against the available KV cache budget.

---

## Roadmap

- **Phase 1 (Current):** `Qwen4-35B-A3B-HG4` flagship support, Linux CUDA (`sm_86` / `sm_89`) kernels, OpenAI `/v1/chat/completions` server, and reproducible `<5 min` `bench/bench.sh`.
- **Phase 2:** `hg4-my-repo` zero-server Hugging Face Space (streaming 1 shard at a time for instant `.hg4` conversion), expanded dense Llama/Gemma/Mistral coverage, and PyPI package release.
- **Phase 3:** CI-verified AMD ROCm/HIP (`MI300X` / `RX 7900 XTX`), Windows native builds, and multi-GPU tensor/pipeline parallelism.
