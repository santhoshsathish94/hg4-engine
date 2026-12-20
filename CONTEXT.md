# CONTEXT.md — HG4 Engine (Phase 1 / N = 1 Standalone Launch)

## Goal
Carve out a spotless, standalone, zero-bloat inference engine repository (`santhoshsathish94/hg4-engine`, CLI `hg4`) from `clover-framework` so GPU/ML engineers (`vLLM`, `llama.cpp`, `SGLang` users) can immediately understand, build, benchmark, and run `HG4` without wading through philosophy docs or Studio monoliths.

## Opus Reviewer Decisions Locked (Direction)
1. **Naming (Zero Collisions):**
   - Product: **HG4 Engine** | Repo: `santhoshsathish94/hg4-engine` | CLI & PyPI: `hg4` (avoids Mercurial `hg` and Pokémon `BluRosie/hg-engine`).
   - File extension: `.hg4` / `.hg4.safetensors` (never `.hg` — Mercurial metadata!).
   - Public terminology: standard ML terms only (`continuous batching with per-slot KV isolation`, `prefix KV cache`, `optional binary streaming protocol` — zero internal Clover jargon).
2. **Killer Positioning:**
   - *"Serve a 35B model to 32 concurrent users/agents on one 24 GB GPU: vLLM-class concurrency at llama.cpp's footprint, in one C11 + CUDA binary with an OpenAI-compatible API."*
3. **Phase 1 (`N = 1`) Scope:**
   - Core C11 + CUDA kernels (`hg_cuda_accel.cu`, `hg_cuda_hook.h`, `qwen4_35b_hg4_engine.c`, `universal_hg4_engine.c`, `hg4_fast_packer.c`).
   - Clean `hg4` CLI (`hg4 serve`, `hg4 convert`, `hg4 bench`, `hg4 info`) + OpenAI `/v1/chat/completions` SSE & tool-calling server.
   - `Makefile` (CPU & CUDA targets), multi-stage `Dockerfile`, `pyproject.toml`.
   - Reproducible `<5 min` `bench/bench.sh` (KL-div quality, 1/8/32 concurrency, cold/warm prefix cache, with/without MTP).
   - Clear `README.md` with honest **"How HG4 Differs from QuaRot / QuIP# / EXL3"** and **"Where We Lose"** sections.
4. **Deferred to Phase 2 (`N = 2-10`):**
   - `hg4-my-repo` streaming HF Space (1 shard at a time via visitor HF OAuth), additional dense architectures, PyPI upload.

## Growth Triad Log (Attempted / What Worked / What Did Not Work)
- **Cycle 0 (Planning with Opus):**
  - *Attempted:* Naming repo `hg-engine` with `hg` CLI and leading with `99.9 tok/s` single-stream.
  - *What worked:* Opus Reviewer caught the Mercurial `hg` / Pokémon `hg-engine` collisions and refocused the headline on 32-slot concurrency on 1× 24 GB GPU.
  - *What did not work:* Trying to rush into execution without `CONTEXT.md` + `TODO.md` (caught by Human Architect).- **Cycle 1 (Parallel Hydrogen Engineers — Core, CLI, Server, Bench, README):**
  - *Attempted:* Extract 5 C11/CUDA files into `csrc/`, build `hg4` CLI/server/converter/`Makefile`/`Dockerfile`, and write `bench/bench.sh` + `README.md`.
  - *What worked:* Inspecting `csrc/` symbols and HF API before writing code; 3/3 C11 `.so` libs compiled cleanly; `4/4 pytest` passed in `0.76s`; `bash -n` and `py_compile` passed with zero internal jargon.
  - *What did not work:* Relative `#include "../hg_cuda_hook.h"` broke standalone build (fixed to `"hg_cuda_hook.h"`); double-quoted PowerShell SSH expanded `$(BUILD_DIR)` and added CRLF (fixed by piping single-quoted `@' ... '@` heredocs and stripping `\r`).
