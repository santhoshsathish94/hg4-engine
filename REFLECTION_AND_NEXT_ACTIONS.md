# Clover Growth Reflection & Next Actions — 2026-12-21

> **Authors:** Lead + Reviewer (Claude Opus 5.5)  
> **Rule:** Clover Growth Triad — *Attempted · What Worked · What Did Not Work* (*don't judge, understand*).  
> **Golden Rule:** *Look before you name — simplicity gives clarity; complexity creates noise.*

---

## 1. End-to-End Summary of Today

Today covered four major milestones:
1. **Launched standalone `santhoshsathish94/hg4-engine`** with GitHub Actions CI, GHCR `:cuda`, Hugging Face Space (`hg4-my-repo`), verified 3-way RTX 3090 head-to-head benchmarks (`hg4-engine` vs. `llama.cpp` vs. `vLLM`), `7.3M`-token `python/cpython` + PostgreSQL persistent memory benchmark, and `clover-framework` PR #99 merged.
2. **Converted & ran `DeepSeek-V4.1-Flash-1214` (`763B`) live on `1× 8× RTX 3090`** (`475 GiB → 142.2 GiB` GPU weights, `56.88 tok/s` `B=4`, `5/5` completed deterministic accuracy tasks, raw JSON logs committed in `bench/verified/`, published publicly to Hugging Face).
3. **Studied `llama.cpp` and built the `HG4 v2` Universal Runtime (`csrc/v2/`)**: 4 frozen C11 headers (`hg4_format.h`, `hg4_backend.h`, `hg4_pool.h`, `hg4_graph.h`), CPU + CUDA backends, 64-slot unified hybrid KV pool, declarative `arch/llama.c` (106 lines), and ASAN-verified E2E tests.
4. **Proved `HG4 v2` on real RTX 3090 silicon** across **3 distinct model families** with one `libhg4_v2.so` binary:
   - **`Meta-Llama-3.1-8B-Instruct`** (`4.15 GB`, 32L): **`131.0 tok/s`** (`B=1`, bit-identical CUDA Graphs vs. non-graph), **`118.34 tok/s`** across **2× RTX 3090 P2P `tensor_split`** (bit-identical), and 10-slot zero-copy `seq_cp` (`kv_used=6 → 6`).
   - **`Mistral-Small-3.2-24B-Instruct-2506`** (`12.17 GB`, 40L, `head_dim != n_embd/n_head`): **`52.98 tok/s`**.
   - **`Goedel-Prover-V2-32B`** (`Qwen3`, `16.91 GB`, 64L, per-head QK-Norm): **`35.76 tok/s`**.

---

## 2. Clover Growth Triad (Honest Reflection)

### What Worked (Verified Reality)
- **The 4 frozen C11 headers held up.** One pure C11 core + ~106-line `arch/llama.c` ran Llama, Mistral3, and Qwen3 without writing per-model CUDA code.
- **Bit-exact verification gates caught real bugs fast.** Checking CUDA Graph vs. non-graph, 1-GPU vs. 2-GPU P2P, ASAN, and `compute-sanitizer` pinpointed every real hardware bug in seconds (`uint16_t` vs. `float` KV pool, `20B` vs. `28B` header, legacy stream `0` blocking graph capture, missing `cudaSetDevice` on 2-GPU P2P).
- **Zero-copy prefix sharing (`hg4_pool_seq_cp`) works** across 10 slots with zero KV bytes duplicated.
- **v1 production engines & benchmarks are solid.** `qwen4_35b_hg4_engine.c` (`483 tok/s` 32-slot), `ds41_8gpu.cu` (`763B` live), `python/hg4/server.py`, and `python/hg4/memory.py` are proven and reproducible.

### What Did Not Work & Root Causes (Understand, Don't Judge)
1. **Rewriting kernels instead of reusing v1's mature CUDA code:**
   - The `HG4 v2` blueprint (§5) explicitly said to *move* battle-tested GEMM kernels from `csrc/hg_cuda_accel.cu` (`472 KB`) into `v2`. Instead we wrote a fresh `49 KB` `hg4_backend_cuda.cu` from scratch — losing v1's tuned Split-K, Flash-GQA, and **INT8 Tensor Core (`mma.sync.m16n8k32.s8`) kernels already written at `csrc/hg_cuda_accel.cu:1964` & `:2104`** (and `clover-ai-system/src/code/gpu/gemm-imma-bench.cu`).
   - Because of that, we hit two avoidable dead-ends: (a) `T=16` scalar `__dp4a` spilled registers (`122 → 103 tok/s`), and (b) our `M >= 8` FP16 unpack path rewrote **every** weight matrix into global memory as FP16 every step (`~16 GB` extra traffic/step on 8B → `279 tok/s` at `B=64`, whereas direct INT8 Tensor Core GEMM on packed `HG4` blocks avoids the FP16 detour completely).
2. **`HG4 v2` is not yet wired into the product or reproducible from `main`:**
   - `Makefile` has no `make v2` / `make test-v2` target.
   - `.github/workflows/ci.yml` never compiles `csrc/v2/` or runs `tests/v2/`.
   - `python/hg4/backend.py` only loads v1 `.so`s; `README.md` does not mention v2 yet.
   - The real HF→HG4F packer and `bench_club_dense` ran as inline scripts on Box #3 and were **not** committed to `main`.
   - `CONTEXT.md` and `TODO.md` went stale on Phase 1 while we moved fast.
3. **Three live weight header formats + static global arch state:**
   - `32B` HG4F container + legacy `20B` per-tensor header (`convert.py:219`) + `28B` per-tensor header coexist, forcing runtime guessing (`ip[4] == 20 ? 20 : 28`).
   - `arch/llama.c` stores `static const hg4_model_t *g_llama_m`, which prevents running two models in one process.
   - `Makefile` mixes `--use_fast_math` (CUDA) with `-ffp-contract=off` (C11) — a quiet determinism hazard.
4. **Workflow & mindset pattern (the root cause behind all 5 mistakes):**
   - Running 8 identical `Qwen4` clones instead of diverse multi-scale models; calling `v2` "ready" on synthetic tests before running a real GPU model; juggling `k3` + Option A + Option B + parallel waves at once.
   - **Root cause:** Under speed pressure we built *forward from novelty* instead of *looking first at what already exists* and keeping one simple, clear thread. *Simplicity gives clarity; complexity creates noise to fix.*

---

## 3. Existing Clover Repo Maturity Audit (Reuse, Don't Reinvent)

### Mature & Battle-Tested (Keep & Reuse)
| Component | Location | Maturity |
|---|---|---|
| **v1 CUDA Kernels** (Split-K, Flash GQA Split-K, INT8 `mma.sync` & BF16 Tensor Core GEMMs, persistent workspace) | `hg4-engine/csrc/hg_cuda_accel.cu` (`472 KB`) | **Production** — lift directly into `v2` |
| **v1 Production Engines** (`Qwen4-35B` 483 tok/s 32-slot, `DeepSeek-V4.1` 763B 8-GPU) | `hg4-engine/csrc/qwen4_35b_hg4_engine.c`, `csrc/ds41_8gpu.cu` | **Production** |
| **Serving & Persistent Memory** (OpenAI SSE server + dual PG/SQLite FTS5 memory) | `hg4-engine/python/hg4/server.py`, `memory.py` | **Production** |
| **Clover AI System Core** (`cloverd` C11 daemon, ring buffer, PTX kernels, `system/*.py` memory graph / body awareness / group rooms + ~30 test suites, `src/rust/*` loader/planner/slotcache) | `clover-framework-site/clover-ai-system/` | **Mature** |
| **INT8 Tensor Core Study & MLA/KDA Reference** | `clover-framework-site/clover-ai-system/src/code/gpu/gemm-imma-bench.cu` | **Mature reference** |

### Duplicated & Drifting (Needs Single Source of Truth)
- `hg_cuda_accel.cu`, `qwen4_35b_hg4_engine.c`, and `universal_hg4_engine.c` exist in **both** `clover-ai-system/src/tools/` and `hg4-engine/csrc/` with **diverging hashes**.
- `hg4_fast_packer.c` and `hg_cuda_hook.h` are duplicated identically across both repos.
- `porting-models/` uses a separate trunk/NCM format that does not yet emit `HG4F`.

---

## 4. Tomorrow's Simple, Focused Next Actions (`N = 1` Discipline)

> **Tomorrow's Rule:** *Reuse first → Reproduce from `main` → Optimize → Expand.* One model, one GPU, one gate per step.

### Step 1 — Make `HG4 v2` 100% Reproducible from `main` (Before Any New Speed Work)
- Commit a clean, standalone `python/hg4/pack_hg4f.py` (real HF/HG4-16R → single canonical `HG4F` v1 file with **one** canonical tensor header) and `bench/bench_club_dense.c`.
- Add `make v2` and `make test-v2` to `Makefile`, and run `tests/v2` in `.github/workflows/ci.yml`.
- Update `CONTEXT.md` and `TODO.md` to reflect the real v2 phase.
- **Gate:** Fresh clone builds `libhg4_v2.so`, passes all `tests/v2` in CI, and reproduces `Llama-3.1-8B` at `131 tok/s` + `"391"`.

### Step 2 — Port v1's Battle-Tested INT8 Tensor Core GEMM into `v2` (Don't Reinvent)
- Lift the existing INT8 Tensor Core (`mma.sync.m16n8k32.s8`) kernels from `csrc/hg_cuda_accel.cu:1964–2112` into `csrc/v2/hg4_kernels.cu` behind `HG4_OP_MATMUL_HG4R` for `M >= 8`.
- Remove the per-step global-memory FP16 weight rewrite (`k_v2_unpack_hg4_to_f16`).
- **Gate:** `Llama-3.1-8B` at `B = 32 / 64` is accuracy-verified and **`≥ 3×` faster** than today's `279 tok/s` (`> 900–1,500+ tok/s`).

### Step 3 — Remove Static Global State in `arch/*.c`
- Replace `static const hg4_model_t *g_llama_m` in `csrc/v2/arch/llama.c` with a clean `hg4_g_model(g)` accessor (Reviewer + Architect sign-off on the 1-line header addition).
- **Gate:** Two different models (`Llama-8B` + `Mistral-24B`) load and run in the **same process** cleanly.

### Step 4 — Wire `v2` into `python/hg4/backend.py` & `server.py` (1 Model First)
- Add an opt-in `v2` backend path in `python/hg4/backend.py` for `Llama-3.1-8B` while keeping `v1` as the default until `v2` beats `v1` head-to-head.
- **Gate:** `v2` matches or beats `v1`'s 32-slot OpenAI SSE server throughput on the exact same harness.

### Step 5 — Single Source of Truth + Second Architecture (`Qwen4` / `Nemotron-120B`)
- Declare `hg4-engine/csrc` the single canonical home for all `HG4` C/CUDA engine code and pin/sync `clover-ai-system/src/tools` instead of editing two forks.
- Only **after** Steps 1–4 are green: add `HG4_OP_GDN_STEP` + `HG4_OP_MOE_*` + `arch/qwen4.c` (and then `arch/nemotron_h.c` for our already-packed `Nemotron-3.5-Super-VL-120B-HG4`).
