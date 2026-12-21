# CONTEXT.md — HG4 Engine (Phase 2: HG4 v2 Universal Runtime)

## Goal
Build one clean, native C11 universal runtime (`csrc/v2/`, `libhg4_v2.so`) with pluggable direct-to-metal backends (`CPU`, `CUDA`, future `ROCm`/`Metal`/`Vulkan`), unified 64-slot hybrid KV+recurrent memory pool, automatic CUDA Graph capture/replay, and ~100-line declarative `arch/*.c` builders — **reusing** our battle-tested v1 CUDA kernels from `csrc/hg_cuda_accel.cu` instead of reinventing them.

## Current Verified State
- **Phase 1 (`v1` Standalone Launch) — SHIPPED:**
  - Public repo `santhoshsathish94/hg4-engine`, CI + GHCR `:cuda`, `hg4-my-repo` HF Space, 3-way RTX 3090 head-to-head (`119.9 tok/s` Split-K MTP, `483/967 tok/s` 32/64-slot), `7.3M`-token PostgreSQL memory benchmark, and `DeepSeek-V4.1-Flash-1214` (`763B`) live on `1× 8× RTX 3090` (`56.88 tok/s` B=4, `5/5` accuracy).
- **Phase 2 (`HG4 v2` Universal Runtime) — Gates `N = 1` & `N = 10` PASSED:**
  - 4 frozen C11 headers (`csrc/v2/hg4_{format,backend,pool,graph}.h`) + `arch/llama.c` (106 lines).
  - Proven live on RTX 3090 across **3 distinct model families** with one binary: `Llama-3.1-8B` (`131.0 tok/s`, bit-identical CUDA Graphs + `118.34 tok/s` 2-GPU P2P + 10-slot zero-copy `seq_cp`), `Mistral-Small-3.2-24B` (`52.98 tok/s`), and `Goedel-Prover-V2-32B` (`Qwen3` 64L, `35.76 tok/s`).

## Operating Rule (Lead + Opus 5.5 Reflection — 2026-12-21)
- **Simplicity gives clarity; complexity creates noise.**
- **Reuse first → Reproduce from `main` → Optimize → Expand** (one Turtle Cycle, one gate at a time; see `REFLECTION_AND_NEXT_ACTIONS.md`).

## Growth Triad Log (Attempted / What Worked / What Did Not Work)
- **Cycle 0–1 (Phase 1 Launch):** Shipped standalone repo, CLI, server, CI, Space, and `DeepSeek-V4.1-Flash-1214` (`763B`).
- **Cycle 2 (`HG4 v2` Core + Gates `N = 1` / `N = 10`):**
  - *Attempted:* Build universal C11 runtime + fresh `hg4_backend_cuda.cu` + FP16 per-step unpack for `B >= 8`.
  - *What worked:* 4 frozen headers ran Llama, Mistral3, and Qwen3 cleanly; bit-identical CUDA Graphs & 2-GPU P2P; ASAN & `compute-sanitizer` pinpointed every real hardware bug in seconds.
  - *What did not work:* Rewriting CUDA GEMM instead of lifting v1's existing `hg_cuda_accel.cu:1964–2112` INT8 Tensor Core kernels (`B=64` hit `279 tok/s` due to per-step FP16 rewrite); leaving `v2` out of `Makefile`, CI, and `backend.py`.
- **Cycle 3 (Reproducibility from `main` — Current):**
  - *Attempted:* Wire `make v2`, `make v2-cuda`, `make test-v2`, CI, `pack_hg4f.py`, `gate_n1_runner.c`, and `bench_club_dense.c` directly into `main`.
