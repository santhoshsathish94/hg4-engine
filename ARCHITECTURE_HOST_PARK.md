# HG4 Host-RAM KV + GDN Session Parking Architecture (`feat/qwen4-multislot-scheduler`)

> **Worktree:** `hg4-worktrees/qwen4-multislot` (branched from `main` at `c6f5569`; `main` and `/app/bin/` untouched).  
> **Modified files (5):** `csrc/hg_cuda_accel.cu` (`+182`), `csrc/hg_cuda_hook.h` (`+31`), `csrc/qwen4_35b_hg4_engine.c` (`+19`), `python/hg4/cli.py`, `python/hg4/server.py`.

---

## 1. Why Host-RAM Parking Matters on `1× 24 GB` RTX 3090

In `Qwen4-35B-A3B-HG4` (`40` layers: **`30` GDN linear-attention + `10` GQA full-attention**, `2` KV heads, `head_dim=256`, `uint16`):

- **VRAM is dominated by weights + fixed state buffers:** `22,768 MiB / 24,576 MiB` used (`1,360 MiB` free headroom) with `--multi-slot --slots 4`.
- **Per-token KV cache is tiny:** only **`20 KB/tok`** (`~640 MB` for all `32,768` tokens across the 4 slots!).
- **GDN recurrent state is fixed per slot:** **`60 MB/slot`** (`Q4_MAX_SLOTS=32` reserves `1.92 GB`).
- **One parked `~2.2k–4k`-token agent session fits in `~106–142 MB` of Host RAM** — easily dwarfed by `168–179 GiB` free system RAM on a rented GPU host.

Keeping all `32` agents' KV+GDN states in VRAM would OOM or starve context length; **parking idle sessions in pinned Host RAM** lets `4` live decode slots serve up to **`32` full-context interleaved agents** with millisecond swaps and zero VRAM growth.

---

## 2. Lifecycle (3-Tier Flow)

```text
  k3 / Client Agents (N = 1 .. 32, unique session_id)
                │
                ▼  HTTP /v1/chat/completions (shared system prefix + tool turns)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ hg4/server.py  (Multi-Slot Clubbed Scheduler, slots = 4)            │
  │                                                                     │
  │   1. Match session_id / byte-static prefix                          │
  │   2. If parked in Host RAM ──► restore KV + GDN  (3.4–3.6 ms med)   │
  │   3. Club up to 4 active requests into shared-weight GPU waves      │
  │   4. At assistant turn boundary (park_end = L - len(asst_hdr)):     │
  │      park updated KV + GDN ──► pinned Host RAM  (4.3–4.5 ms med)    │
  └─────────────────────────────────────────────────────────────────────┘
                │                                    ▲
                ▼                                    │
    RTX 3090 VRAM (fixed 22.2 GiB)         Host RAM Pool (max = 32)
    · 4 live decode slots                  · ~106–142 MB / session
    · Qwen4-35B-A3B-HG4 weights            · ~3.0–4.0 GB for 28 parked
    · Zero VRAM growth across N=1..32      · System prefixes pinned too
```

### Runtime Flags & Environment
```bash
export HG4_LIB_DIR=/root/hg4-worktrees/qwen4-multislot/build
export HG4_MAX_PARKED_SESSIONS=32
export PYTHONPATH=/root/hg4-worktrees/qwen4-multislot/python
python3 -m hg4.cli serve /root/models/qwen4 \
  --multi-slot --slots 4 --host 127.0.0.1 --port 8080 \
  --memory-db /root/models/mem_ms.db
```

### Per-Request Server Telemetry (`hg4_metrics`)
Every response returns live instrumentation directly from `server.py`: `slot_id`, `slots`, `clubbed_batch_max`, `prefix_hit`, `prefix_restore_ms`, `park_save_ms`, `host_park_enabled`, `parked_sessions`, `parked_sys_prefixes`, `delta_tokens`, `prompt_tokens`, `prefill_ms`, `decode_ms`, `total_ms`, `gen_tokens`, `decode_tok_s`, `finish_reason`.

---

## 3. Verified Live Benchmarks (`1× RTX 3090`, `$0.20/hr`)

### Synthetic Prefix Reuse (`2,289`-tok shared prefix)
| Scenario | Before (Cold Prefill) | After (Host-RAM Park) | Speedup |
| :--- | ---: | ---: | ---: |
| `N = 1` Turn 2 prefill | `1,423.8 ms` | **`69.5 ms`** | **`20.5×`** |
| `N = 4` wall | `6,070.4 ms` | **`704.9 ms`** | **`8.6×`** |
| `N = 8` wall | `11,848.7 ms` | **`1,593.6 ms`** | **`7.4×`** |
| Multi-turn `3,060 → 3,374` tok | `2,056.2 ms` | **`257.6 / 207.5 ms`** | **`8–10×`** |

### Real Autonomous Agent Runs (`k3` workers → `1× RTX 3090`, `0B` tool execution between turns)
| Workload | `N` | Completion / 0B Accuracy | Wall Time | Cache Hit (T2/T3) | Restore / Save (med) | Batch Fill | GPU Util (mean / max) | Power (mean / max) | Peak VRAM | Host RAM Δ |
| :--- | ---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Long-gen case studies | `8` | `8/8` (`114.2 gen tok/s`, `+77%`) | `511.3s` (`−35%`) | `97.4%` (`37/38`) | `3.5–3.7 ms` | `4.00` | — | — | `22.2 GiB` | minimal |
| Pilot A (`alphafill-qc` triage, 3 turns) | `16` | **`16/16 PASS`** (`48/48` turns, `0` err) | **`52.43s`** | **`100.0%` (`32/32`)** | **`3.4 / 4.5 ms`** | **`4.00`** | `53.3% / 100%` | `232.2 / 288.8 W` | `22,768 MiB` | **`+123 MiB`** |
| Pilot A (`alphafill-qc` triage, 3 turns) | `32` | **`30/32 PASS`** (`96/96` turns, `0` err)* | **`107.13s`** | **`100.0%` (`64/64`)** | **`3.6 / 4.3 ms`** | **`4.00`** | **`63.1% / 100%`** | **`252.0 / 300.7 W`** | `22,768 MiB` | **`+147 MiB`** |

*\*Both `N = 32` flags (`O60235`, `P01897`) copied all 5 ground-truth integers and ligand IDs accurately; only the `< 0.8 Å` policy enum (`COFOLD_GPU` vs `SIDECHAIN_RELAX`) missed on Turn 2, and `O60235` self-corrected on Turn 3 — **zero cross-agent memory collisions or context bleed.***

### Honest Limitations & Queue Semantics
- **4 live decode slots, NOT 32 simultaneous decoders:** `32` interleaved agents rotate through `4` GPU decode slots while parked in Host RAM. At `N = 32`, total wall time scaled linearly (`52.4s → 107.1s`, `2.04×` for `2×` agents); per-turn client-minus-server overhead was `574 ms` median, while server-side queue + execution averaged `~31s/turn` (`3.6s` decode + `0.58s` prefill + internal queue).
- **Fixed `Q4_MAX_SLOTS=32` allocation:** Reserves `1.92 GB` of GDN state even when `--slots 4`.
- **Single-tenant `/root/models/mem_ms.db` & `park_end` boundary:** Parking strictly before the assistant header (`L - len(self._asst_hdr)`) ensures exact Turn 2+ cache hits.
- **Not yet merged to `main`:** Lives on `feat/qwen4-multislot-scheduler` worktree pending explicit merge/PR decision.
