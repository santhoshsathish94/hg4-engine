<p align="center">
  <img src="assets/hg4-banner.svg" alt="HG4 Engine — Universal C11 + CUDA Hadamard-Grouped 4-bit Inference Engine" width="840">
</p>

<p align="center">
  <strong>Universal C11 + CUDA Hadamard-Grouped 4-bit (<code>HG4</code>) inference engine — run any dense, MoE, or multimodal model from 2B edge to 1T frontier across commodity 24 GB GPUs and CPUs, with 32-slot batching, 28.7× prefix caching, and unlimited persistent SQL context.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="#verified-targets--current-scope"><img src="https://img.shields.io/badge/Platform-Linux%20x86__64%20%7C%20CUDA%20%7C%20CPU%20SIMD-green.svg" alt="Platform"></a>
  <a href="https://huggingface.co/spaces/Santhoshsathish94/hg4-my-repo"><img src="https://img.shields.io/badge/HF%20Space-hg4--my--repo-yellow.svg" alt="HF Space"></a>
</p>

---

## Quickstart

```bash
git clone https://github.com/santhoshsathish94/hg4-engine.git && cd hg4-engine
make cuda && pip install -e .
hg4 serve <any-hg4-model-repo> --port 8080
```

Or run directly with Docker (NVIDIA Container Toolkit required; `ENTRYPOINT` is already `hg4`):

```bash
docker run --gpus all -p 8080:8080 ghcr.io/santhoshsathish94/hg4-engine:cuda serve <any-hg4-model-repo> --host 0.0.0.0 --port 8080
```

Convert any supported BF16 Hugging Face model locally (`--verify` checks round-trip cosine similarity):

```bash
hg4 convert <hf-repo-or-local-path> --out ./model_hg4 --verify --yes
```

Query the OpenAI-compatible `/v1/chat/completions` endpoint (with optional `--memory-db` / `--memory-dsn` for unlimited persistent context):

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hg4",
    "messages": [{"role": "user", "content": "Explain Hadamard quantization in two sentences."}],
    "stream": true
  }'
```

---

## Why HG4 Engine? (At a Glance)

Most engines force a trade-off: `llama.cpp` fits on consumer GPUs but lacks persistent cross-session memory, while `vLLM` / `SGLang` OOM on 24 GB GPUs at long context and require expensive datacenter nodes. **`hg4-engine`** is a **single universal C11 + CUDA engine** built to run **large models on affordable hardware**:

| Advantage | Typical Engine (`vLLM` / `llama.cpp`) on 1× 24 GB GPU | **`hg4-engine` + Context System** on 1× 24 GB GPU |
| :--- | :--- | :--- |
| **Universal 4-Bit Footprint** | BF16 (`70 GB`) OOMs; `vLLM` leaves `<0.4 GiB` KV on 24 GB | **Deterministic `HG4-16R` (`0.996+` cosine, zero calibration, zero PyTorch)** — runs 2B–35B on 1× 24 GB GPU and 120B–1T across commodity 24 GB GPUs |
| **Single-Prompt Speed** | `90.9–104.3 tok/s` (`llama.cpp` on 35B MoE) | **`113.2–119.9 tok/s` raw C (`--mtp`, Split-K)** · **`87.9 tok/s` HTTP SSE** on 1× RTX 3090 |
| **Batched Multi-Slot Throughput** | Each user/agent pays full weight-read memory bandwidth separately | **`483.3 tok/s` on 1× RTX 3090 (32 slots, +14.7% vs `llama.cpp`)** · **`967.3 tok/s` on 2× RTX 3090 (64 slots, 100% linear!)** — e.g. **10 × 100K-token requests batched into 1M effective tokens** ([`bench/bench_multislot.py`](bench/bench_multislot.py)) |
| **Repeated 8k System Prompts** | Re-prefills tool schemas & system prompts every turn (`3.7 s` cold) | **Static Prefix KV Cache:** `3,675 ms` → **`128.2 ms` p50 (`28.7×` faster TTFT)** |
| **Unlimited (>1M-Token) Persistent Memory** | Raw KV cache OOMs 24 GB VRAM (`~22 GiB` KV alone) | **Verified on 7.3M real CPython tokens + PostgreSQL (`--memory-dsn` / `--memory-db`):** **`1.34 ms`** local FTS5 / **`188.5 ms`** recursive PG supersession-chain recall, **`11.4×` faster TTFT** (`11,279 ms → 986 ms`), flat **`22.3 GB` VRAM** ([`bench/bench_1m_postgres_usecase.py`](bench/bench_1m_postgres_usecase.py)) |
| **Multi-GPU Scale-Out** | `$18–$24/hr` 8× H100 cluster + NVLink | **Independent 24 GB GPUs (`2× / 4× / 8× RTX 3090`)** over a `4 B/tok` binary socket (**`967 tok/s` measured on 2× 3090** → `~3,866 tok/s` projected on 8× 3090 at `~$1.20/hr`!) |

---

## Converted Hugging Face `HG4` Model Catalog (30+ Public Models)

`hg4-engine` is model-independent — all models below have been converted to `HG4` and published publicly on Hugging Face (or convert any new model via `hg4 convert` / [`Santhoshsathish94/hg4-my-repo`](https://huggingface.co/spaces/Santhoshsathish94/hg4-my-repo)):

### Single-GPU Coding, Reasoning & General LLMs (`8B – 35B`, fits `1× 24 GB` GPU)
| Model | Parameters / Family | Quantization | Hugging Face Repo |
| :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | 30B Dense (Apache 2.0, `18.7 GiB`, `0.9960` cos) | `HG4-16R` | [`Santhoshsathish94/Muse-Glimmer-1.5-30B-HG4`](https://huggingface.co/Santhoshsathish94/Muse-Glimmer-1.5-30B-HG4) |
| **Qwen4-35B-A3B** | 35B MoE (3B active, GDN + QSA + MTP, `22.4 GB` VRAM) | `HG4-16R-OP` | [`Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP`](https://huggingface.co/Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP) |
| **Qwen3.6-35B-A3B** | 35B MoE + Harness LoRA Adapter | `HG4-16R-OP` | [`Santhoshsathish94/Qwen3.6-35B-A3B-HG4-16R-OP`](https://huggingface.co/Santhoshsathish94/Qwen3.6-35B-A3B-HG4-16R-OP) |
| **Goedel-Prover-V2-32B** | 32B Dense (Lean 4 Theorem Proving) | `HG4-16R` | [`Santhoshsathish94/Goedel-Prover-V2-32B-HG4-16R`](https://huggingface.co/Santhoshsathish94/Goedel-Prover-V2-32B-HG4-16R) |
| **Mistral-Small-3.2-24B-Instruct** | 24B Dense (`13.2 GB` VRAM verified live) | `HG4-16R` | [`Santhoshsathish94/Mistral-Small-3.2-24B-Instruct-2506-HG4-16R`](https://huggingface.co/Santhoshsathish94/Mistral-Small-3.2-24B-Instruct-2506-HG4-16R) |
| **Falcon3-10B-Instruct** | 10B Dense | `HG4-16R` | [`Santhoshsathish94/Falcon3-10B-Instruct-HG4-16R`](https://huggingface.co/Santhoshsathish94/Falcon3-10B-Instruct-HG4-16R) |
| **Meta-Llama-3.1-8B-Instruct** | 8B Dense (`5.0 GB` VRAM verified live) | `HG4-16R` | [`Santhoshsathish94/Meta-Llama-3.1-8B-Instruct-HG4-16R`](https://huggingface.co/Santhoshsathish94/Meta-Llama-3.1-8B-Instruct-HG4-16R) |
| **DeepSeek-R1-0528-Qwen3-8B** | 8B Reasoning Dense | `HG4-16R` | [`Santhoshsathish94/DeepSeek-R1-0528-Qwen3-8B-HG4-16R`](https://huggingface.co/Santhoshsathish94/DeepSeek-R1-0528-Qwen3-8B-HG4-16R) |
| **Nemotron-Nano-8B** | 8B Dense | `HG4-16R` | [`Santhoshsathish94/nemotron-nano-8b-hg4`](https://huggingface.co/Santhoshsathish94/nemotron-nano-8b-hg4) |

### Frontier Multi-GPU LLMs (`120B – 1T`)
| Model | Parameters / Family | Quantization | Hugging Face Repo |
| :--- | :--- | :--- | :--- |
| **Kimi-K3.1-Pro (1T)** | 1T MoE (Hot `HG4` + Cold `HG2` K31H tiering) | `HG4-OP` + `HG2` | [`Santhoshsathish94/Kimi-K3.1-Pro-K31H-Hot-HG4-OP`](https://huggingface.co/Santhoshsathish94/Kimi-K3.1-Pro-K31H-Hot-HG4-OP) |
| **Nemotron-3.5-Super-VL-120B** | 120B Mamba2 + MoE + MTP (`65 GB` total) | `HG4-16R-OP` | [`Santhoshsathish94/Nemotron-3.5-Super-VL-120B-HG4-16R-OP`](https://huggingface.co/Santhoshsathish94/Nemotron-3.5-Super-VL-120B-HG4-16R-OP) |

### Edge, Omni, Vision, Video & Forecasting Models
| Model | Modality | Quantization | Hugging Face Repo |
| :--- | :--- | :--- | :--- |
| **LFM3-Omni-2B** | 2B Audio + Text Edge Omni (CPU AVX2 / Phone) | `HG4-16R` | [`Santhoshsathish94/LFM3-Omni-2B-HG4-16R`](https://huggingface.co/Santhoshsathish94/LFM3-Omni-2B-HG4-16R) |
| **Wan2.2-TI2V-5B** | Text/Image-to-Video DiT | `HG4 / HG8` | [`Santhoshsathish94/Wan2.2-TI2V-5B-HG`](https://huggingface.co/Santhoshsathish94/Wan2.2-TI2V-5B-HG) |
| **Qwen-Image-Edit-2511-Lightning** | Image-to-Image DiT | `HG4-16R` | [`Santhoshsathish94/Qwen-Image-Edit-2511-Lightning-HG4-16R`](https://huggingface.co/Santhoshsathish94/Qwen-Image-Edit-2511-Lightning-HG4-16R) |
| **VJEPA2-ViTg** | Video / Vision World Encoder | `HG4-16R` | [`Santhoshsathish94/VJEPA2-ViTg-HG4-16R`](https://huggingface.co/Santhoshsathish94/VJEPA2-ViTg-HG4-16R) |
| **Chronos-Bolt-Base** | Time-Series Forecasting | `HG4-16R` | [`Santhoshsathish94/Chronos-Bolt-Base-HG4-16R`](https://huggingface.co/Santhoshsathish94/Chronos-Bolt-Base-HG4-16R) |
| **Clover-Meeting-Ear** | Local Speech / Audio | `HG4` | [`Santhoshsathish94/Clover-Meeting-Ear-HG4`](https://huggingface.co/Santhoshsathish94/Clover-Meeting-Ear-HG4) |

---

## Verified RTX 3090 (24 GB, CUDA 13.2) Head-to-Head Benchmarks

All three engines were measured on identical **1× NVIDIA GeForce RTX 3090 (24 GB, Driver `595.99.02`, CUDA `13.2`)** GPUs running **`Qwen4-35B-A3B`** at `16,384` context (`--enable-prefix-caching` / `-fa on --kv-unified` / `--prefix-cache`):

- **`hg4-engine`:** `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP` (commit `9534f92`, [`bench/bench_multislot.py`](bench/bench_multislot.py))
- **`llama.cpp`:** `ggml-org/llama.cpp` commit **`80d05b1`** (`ggml-org/Qwen4-35B-A3B-GGUF` `Q4_K_M`, `-ngl 99 -fa on --kv-unified --ctx-size 16384 --parallel 32`)
- **`vLLM`:** `vllm` **`0.36.0rc1.dev438+g27f0e3bbc`** (`Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM-DenseW4`, Marlin kernels, `--enable-prefix-caching --gpu-memory-utilization 0.95`)

| Metric (`1× RTX 3090 24 GB`, `Qwen4-35B-A3B`) | **`hg4-engine` (`HG4-16R`)** | **`llama.cpp` (`80d05b1`, `Q4_K_M`)** | **`vLLM` (`0.36.0rc1`, AWQ-INT4)** |
| :--- | :--- | :--- | :--- |
| **32-Slot Batched Decode (1× RTX 3090)** | **483.32 tok/s** (`15.10 tok/s`/slot, **+14.7% vs llama.cpp**) | 421.34 tok/s (`13.22 tok/s`/slot) | **OOM** (only `0.40 GiB` KV free; max `19` Mamba blocks at `4k`) |
| **64-Slot Batched Decode (2× RTX 3090)** | **967.29 tok/s** (`483.32 + 483.97`, **100% linear 2×**) | `—` | `—` |
| **Single-Stream TTFT** | **121.6–123.8 ms** (**1.6×–3.0× lower**) | 199.9–367.0 ms | **OOM** at `16k` & `8k` (`max_len ≈ 5,440`) |
| **8k Prefix Cache (Cold → Warm p50 TTFT)** | `3,675 ms` → **128.2 ms** (**28.7×** speedup) | `1,562 ms` → 131.8 ms (`11.85×` speedup) | **OOM** (`8k` requires `0.45 GiB > 0.40 GiB` free) |
| **Single-Stream Decode (`--mtp` / `--no-mtp`)** | **113.2–119.9 tok/s** raw C MTP (**+15% vs llama.cpp**) · `87.9 tok/s` HTTP SSE · `82.0–83.0 tok/s` no-MTP | `90.9–104.3 tok/s` | **OOM** at `16k` & `8k` |
| **7.3M-Token Real CPython + PostgreSQL** | **`188.5 ms`** recursive SQL recall · **`985.8 ms`** TTFT (**11.4×** faster than raw tail) · **`22.3 GB`** flat VRAM | Raw `16k` tail forgets cross-year facts (`11.3 s` TTFT) | **OOM** |
| **Peak VRAM (32 slots, `16k` ctx)** | **22,926 MiB** (`22.4 GB`) | **22,848 MiB** (`22.3 GB`) | **24,361 MiB** (OOM during profiling) |
| **BF16 `hg4 convert --verify` (`Qwen/Qwen3-0.6B`)** | **0.996001** cosine similarity (zero PyTorch) | `—` | `—` |
| **BF16 `hg4 convert --verify` (`Muse-Glimmer-1.5-30B`)** | **0.996005** cosine (`55.5 GiB` → **`18.7 GiB`**) | `—` | `—` |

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

## Verified Targets & Current Scope

- **Verified Live Today:** Linux `x86_64` with NVIDIA CUDA (`sm_80` / `sm_86` / `sm_89` / `sm_90` fatbin, tested live on 1× and 2× RTX 3090 24 GB + CUDA 13.2) and multi-threaded CPU SIMD (`AVX-512` / `AVX2` / `NEON`).
- **Queued Next (Not Yet Benchmarked):** Multi-node `8× H200` datacenter comparisons, CI-verified AMD ROCm/HIP (`MI300X` / `RX 7900 XTX`), native Windows CUDA wheels, and Apple Metal / Vulkan portability (planned after our `ggml-backend` portability study).

---

## Roadmap

- **Phase 1 (Current):** `Qwen4-35B-A3B-HG4` flagship support, Linux CUDA (`sm_86` / `sm_89`) kernels, OpenAI `/v1/chat/completions` server, and reproducible `<5 min` `bench/bench.sh`.
- **Phase 2:** `hg4-my-repo` zero-server Hugging Face Space (streaming 1 shard at a time for instant `.hg4` conversion), expanded dense Llama/Gemma/Mistral coverage, and PyPI package release.
- **Phase 3:** CI-verified AMD ROCm/HIP (`MI300X` / `RX 7900 XTX`), Windows native builds, and multi-GPU tensor/pipeline parallelism.
