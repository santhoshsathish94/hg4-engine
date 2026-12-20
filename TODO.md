# TODO.md — HG4 Engine (Phase 1 / N = 1, Prerequisite-Gated)

- [x] **1. `ctx-todo`** — Create feature-scoped `CONTEXT.md` & prerequisite-gated `TODO.md` in `/srv/hg4-engine`.
- [x] **2. `extract-core`** — Extract verified C11/CUDA files into `csrc/` and verify 3/3 C11 CPU builds on `k3`.
- [x] **3. `build-cli-server`** — Build `python/hg4/`, `pyproject.toml`, `Makefile`, `Dockerfile`, and `tests/test_hg4_cli.py` (`4/4 pytest` green).
- [x] **4. `write-bench-readme`** — Write reproducible `bench/bench.sh` and clean, jargon-free `README.md` (`bash -n`, `py_compile`, zero jargon).
- [ ] **5. `verify-n1`** — Final `Claude Opus 5.5` Reviewer audit + end-to-end verification before publishing.
- [ ] **6. `publish-repo`** — Push public `santhoshsathish94/hg4-engine` with targeted GitHub topics (no tag spam).
- [ ] **7. `hf-space-converter`** *(parallel)* — Zero-server `hg4-my-repo` Hugging Face Space in `hf-space/`.
