# TODO.md — HG4 Engine (Phase 2: HG4 v2 Universal Runtime, Turtle Cycles)

## Phase 1 (Standalone v1 Launch) — Complete
- [x] **1. `v1-launch`** — Standalone `santhoshsathish94/hg4-engine`, CI, GHCR `:cuda`, `hg4-my-repo` Space, 3-way RTX 3090 benchmarks, 7.3M-token PostgreSQL benchmark, and `DeepSeek-V4.1-Flash-1214` (763B) on 8× RTX 3090.

## Phase 2 (`HG4 v2` Universal Runtime — Prerequisite-Gated Turtle Cycles)
- [x] **2. `v2-core-gates`** — Frozen 4 C11 headers (`csrc/v2/`), Gate `N = 1` (`Llama-3.1-8B` 131 tok/s bit-identical CUDA Graphs), Gate `N = 10` (2-GPU P2P + 10-slot `seq_cp`), plus `Mistral-3.2-24B` & `Goedel-Prover-32B (Qwen3)`.
- [x] **3. `v2-reproducible-main`** *(Turtle Cycle 1 — CI #50702536153 green)* — `make v2`, `make v2-cuda`, `make test-v2`, CI running `tests/v2` + ASAN, committed `python/hg4/pack_hg4f.py`, `bench/gate_n1_runner.c`, `bench/bench_club_dense.c`.
- [ ] **4. `v2-port-v1-imma`** *(GPU Cycle)* — Lift v1's battle-tested INT8 Tensor Core `mma.sync` kernels (`csrc/hg_cuda_accel.cu:1964–2112`) into `csrc/v2/`; remove per-step FP16 global-memory unpack (`Gate: B=64 >= 3x faster than 279 tok/s`).
- [x] **5. `v2-remove-global-arch`** *(Turtle Cycle 2)* — Replaced `static g_llama_m` in `csrc/v2/arch/llama.c` with `hg4_g_model(g)` and verified 2-model interleaved execution under ASAN in `tests/v2/test_v2_e2e.c`.
- [ ] **6. `v2-server-llama`** *(Turtle Cycle 4)* — Wire `v2` opt-in path into `python/hg4/backend.py` for `Llama-3.1-8B` and match/beat v1's 32-slot OpenAI SSE server harness.
- [ ] **7. `v2-single-source-and-moe`** *(Turtle Cycle 5)* — Make `hg4-engine/csrc` canonical (stop drifting copies in `clover-ai-system/src/tools`), then add `GDN`/`MoE`/`Mamba-2` ops + `arch/qwen4.c` & `arch/nemotron_h.c`.
