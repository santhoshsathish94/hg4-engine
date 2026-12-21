"""OpenAI-compatible HTTP/SSE server for HG4 engines."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Protocol

from .backend import HG4V2Session, load_qwen4_engine, load_universal_engine

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
MAX_BODY_BYTES = 16 * 1024 * 1024


class InferenceEngine(Protocol):
    model_id: str
    gpu_resident: bool
    slots: int
    prefix_cache: bool

    def complete_iter(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]: ...


@dataclass
class HG4ServerConfig:
    model: str
    host: str = "127.0.0.1"
    port: int = 8080
    slots: int = 32
    prefix_cache: bool = True
    backend: str = "auto"  # auto | cpu | cuda | hip | metal | vulkan
    gpus: str = "auto"
    cors_origin: str | None = None
    mtp: bool = True
    memory_db: str | None = None
    memory_dsn: str | None = None
    v2: bool = False
    workers: int | None = None
    kv_cap: int = 8192
    default_max_tokens: int = 0  # 0 = generate naturally to EOS (bounded only by kv_cap)
    queue_size: int = 256
    tokenizer: str | None = None
    eos_token_ids: list[int] | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HG4ServerConfig":
        """Load from either flat JSON or grouped {model, hardware, runtime, server, memory} config."""
        flat: dict[str, Any] = {}
        for section in ("model_config", "hardware", "runtime", "server", "memory"):
            sub = raw.get(section)
            if isinstance(sub, dict):
                flat.update(sub)
        for k, v in raw.items():
            if k not in ("model_config", "hardware", "runtime", "server", "memory"):
                flat[k] = v
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in flat.items() if k in valid and v is not None}
        if "model" not in filtered or not filtered["model"]:
            raise ValueError("Server config must specify `model`")
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "HG4ServerConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _inject_tools_into_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
) -> list[dict[str, Any]]:
    if not tools:
        return messages
    tool_block = (
        "\n\n# Available Tools\n"
        + json.dumps(tools, ensure_ascii=False)
        + (f"\n# tool_choice: {json.dumps(tool_choice)}" if tool_choice is not None else "")
        + '\nRespond with <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call> when calling a tool.'
    )
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{out[0].get('content') or ''}{tool_block}"
    else:
        out.insert(0, {"role": "system", "content": tool_block.lstrip()})
    return out


def _extract_tool_calls(text: str) -> list[dict[str, Any]] | None:
    matches = _TOOL_CALL_RE.findall(text)
    if not matches:
        return None
    calls: list[dict[str, Any]] = []
    for idx, raw in enumerate(matches):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = str(obj.get("name") or "")
        args = obj.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append(
            {
                "id": f"call_hg4_{idx}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return calls or None


def _load_qwen4_tiktoken(mdir: Path):
    import tiktoken

    mergeable: dict[bytes, int] = {}
    for line in (mdir / "tiktoken.model").read_bytes().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            mergeable[base64.b64decode(parts[0])] = int(parts[1])
    tcfg = json.loads((mdir / "tokenizer_config.json").read_text(encoding="utf-8"))
    special: dict[str, int] = {}
    for tid_s, info in (tcfg.get("added_tokens_decoder") or {}).items():
        special[info["content"]] = int(tid_s)
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    enc = tiktoken.Encoding(
        name="qwen4_hg4",
        pat_str=pat,
        mergeable_ranks=mergeable,
        special_tokens=special,
    )
    return enc, special


class Qwen4EngineAdapter:
    """Native C11 + CUDA adapter for Qwen4-35B-A3B-HG4 with static prefix KV cache."""

    def __init__(self, model_dir: Path, model_id: str, slots: int = 32, prefix_cache: bool = True) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.model_id = model_id
        self.slots = slots
        self.prefix_cache = prefix_cache
        self.lock = threading.Lock()
        self.enc, self.special = _load_qwen4_tiktoken(self.model_dir)
        self.im_start = self.special["<|im_start|>"]
        self.im_end = self.special["<|im_end|>"]
        self.nl = self.enc.encode("\n")
        self.eos_ids = {self.im_end, 248044, 248046}

        self.lib = load_qwen4_engine()
        rc = self.lib.qwen4_hg4_init(str(self.model_dir).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"qwen4_hg4_init failed: rc={rc}")
        self.gpu_resident = bool(self.lib.qwen4_hg4_is_gpu_resident())
        self.has_mtp = (os.environ.get("HG4_MTP", "1") != "0") and bool(self.lib.qwen4_hg4_has_mtp())
        self._sys_hash: str | None = None
        self._sys_len: int = 0

    def _msg_ids(self, role: str, text: str) -> list[int]:
        return [self.im_start] + self.enc.encode(f"{role}\n{text}", allowed_special="all") + [self.im_end] + self.nl

    def complete_iter(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]:
        msgs = _inject_tools_into_messages(messages, tools, tool_choice)
        with self.lock:
            t0 = time.perf_counter_ns()
            start_i = 0
            prefix_hit = False
            pr_ms = 0.0
            if self.prefix_cache and msgs and msgs[0].get("role") == "system":
                stxt = str(msgs[0].get("content") or "")
                sh = hashlib.sha256(stxt.encode("utf-8")).hexdigest()[:20]
                if self._sys_hash == sh and self._sys_len > 0:
                    tpr0 = time.perf_counter_ns()
                    if self.lib.qwen4_hg4_restore_prefix(self._sys_len) == self._sys_len:
                        pr_ms = (time.perf_counter_ns() - tpr0) / 1e6
                        start_i = 1
                        prefix_hit = True
                if start_i == 0:
                    self.lib.qwen4_hg4_cache_reset()
                    sids = self._msg_ids("system", stxt)
                    dummy = ctypes.c_int(0)
                    self.lib.qwen4_hg4_cache_feed_argmax(
                        (ctypes.c_int * len(sids))(*sids), len(sids), ctypes.byref(dummy)
                    )
                    snap = self.lib.qwen4_hg4_save_prefix()
                    if snap > 0:
                        self._sys_hash = sh
                        self._sys_len = snap
                    start_i = 1
            else:
                self.lib.qwen4_hg4_cache_reset()

            delta: list[int] = []
            for m in msgs[start_i:]:
                delta.extend(self._msg_ids(str(m.get("role") or "user"), str(m.get("content") or "")))
            delta.extend([self.im_start] + self.enc.encode("assistant\n<think>\n\n</think>\n", allowed_special="all"))

            t_pf0 = time.perf_counter_ns()
            best = ctypes.c_int(0)
            rc = self.lib.qwen4_hg4_cache_feed_argmax(
                (ctypes.c_int * len(delta))(*delta), len(delta), ctypes.byref(best)
            )
            if rc < 0:
                raise RuntimeError(f"prefill failed: rc={rc}")
            pf_ms = (time.perf_counter_ns() - t_pf0) / 1e6
            yield {
                "event": "stage",
                "prefix_hit": prefix_hit,
                "prefix_restore_ms": round(pr_ms, 3),
                "delta_tokens": len(delta),
                "prefill_ms": round(pf_ms, 2),
            }

            t_dc0 = time.perf_counter_ns()
            gen: list[int] = []
            cur = int(best.value)
            limit = max(1, min(int(max_tokens), 4096))
            while len(gen) < limit:
                if cur in self.eos_ids:
                    break
                gen.append(cur)
                piece = self.enc.decode([cur]).replace("<|im_end|>", "").replace("<|endoftext|>", "")
                yield {"event": "token", "text": piece, "t_ms": round((time.perf_counter_ns() - t0) / 1e6, 2)}
                if len(gen) >= limit:
                    break
                if self.has_mtp and (limit - len(gen)) >= 2:
                    t0_o = ctypes.c_int(0)
                    t1_o = ctypes.c_int(-1)
                    n_acc = ctypes.c_int(0)
                    rc = self.lib.qwen4_hg4_decode_step_mtp(
                        cur,
                        ctypes.c_float(temperature),
                        ctypes.c_float(1.0),
                        ctypes.c_uint64(0),
                        ctypes.byref(t0_o),
                        ctypes.byref(t1_o),
                        ctypes.byref(n_acc),
                    )
                    if rc < 0:
                        break
                    if n_acc.value == 2:
                        if t0_o.value in self.eos_ids:
                            self.lib.qwen4_hg4_rollback_mtp_bonus()
                            break
                        gen.append(int(t0_o.value))
                        p2 = self.enc.decode([int(t0_o.value)]).replace("<|im_end|>", "").replace("<|endoftext|>", "")
                        yield {"event": "token", "text": p2, "t_ms": round((time.perf_counter_ns() - t0) / 1e6, 2)}
                        if len(gen) >= limit:
                            self.lib.qwen4_hg4_rollback_mtp_bonus()
                            break
                        cur = int(t1_o.value)
                    else:
                        cur = int(t0_o.value)
                else:
                    nxt = ctypes.c_int(0)
                    rc = self.lib.qwen4_hg4_cache_feed_argmax((ctypes.c_int * 1)(cur), 1, ctypes.byref(nxt))
                    if rc < 0:
                        break
                    cur = int(nxt.value)

            dc_ms = (time.perf_counter_ns() - t_dc0) / 1e6
            tot_ms = (time.perf_counter_ns() - t0) / 1e6
            txt = self.enc.decode(gen).replace("<|im_end|>", "").replace("<|endoftext|>", "")
            tok_s = round(max(1, len(gen) - 1) / (dc_ms / 1000.0), 1) if dc_ms > 0.2 else 0.0
            yield {
                "event": "done",
                "text": txt,
                "meta": {
                    "gpu_resident": self.gpu_resident,
                    "mtp": self.has_mtp,
                    "prefix_hit": prefix_hit,
                    "prefix_restore_ms": round(pr_ms, 3),
                    "delta_tokens": len(delta),
                    "prefill_ms": round(pf_ms, 2),
                    "decode_ms": round(dc_ms, 2),
                    "total_ms": round(tot_ms, 2),
                    "gen_tokens": len(gen),
                    "decode_tok_s": tok_s,
                    "slots": self.slots,
                },
            }


class UniversalEngineAdapter:
    """Universal C11 + CUDA adapter (`libuniversal_hg4_engine.so`)."""

    def __init__(self, model_dir: Path, model_id: str, slots: int = 32, prefix_cache: bool = True, max_seq: int = 4096) -> None:
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir).resolve()
        self.model_id = model_id
        self.slots = slots
        self.prefix_cache = prefix_cache
        self.lock = threading.Lock()
        self.tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        if hasattr(self.tok, "compile"):
            self.tok = self.tok.compile()
        vocab = self.tok.get_vocab() if hasattr(self.tok, "get_vocab") else {}
        cfg_path = self.model_dir / "config.json"
        cfg_j = json.loads(cfg_path.read_text("utf-8")) if cfg_path.is_file() else {}
        self.bos_id = cfg_j.get("bos_token_id") if isinstance(cfg_j.get("bos_token_id"), int) else (
            vocab.get("<|begin_of_text|>") if "<|begin_of_text|>" in vocab else vocab.get("<s>")
        )
        eos_set: set[int] = set()
        cfg_eos = cfg_j.get("eos_token_id")
        if isinstance(cfg_eos, int):
            eos_set.add(cfg_eos)
        elif isinstance(cfg_eos, list):
            for x in cfg_eos:
                if isinstance(x, int):
                    eos_set.add(x)
        for tok_str in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<end_of_turn>", "</s>"):
            if tok_str in vocab:
                eos_set.add(int(vocab[tok_str]))
        self.eos_ids = eos_set or {2}
        self.eos_id = next(iter(self.eos_ids))

        if "<|start_header_id|>" in vocab and "<|end_header_id|>" in vocab and "<|eot_id|>" in vocab:
            self.chat_fmt = "llama3"
        elif "<|im_start|>" in vocab and "<|im_end|>" in vocab:
            self.chat_fmt = "chatml"
        elif "<start_of_turn>" in vocab and "<end_of_turn>" in vocab:
            self.chat_fmt = "gemma"
        else:
            self.chat_fmt = "standard"

        self.lib = load_universal_engine()
        rc = self.lib.uhg_init(str(self.model_dir).encode("utf-8"), int(max_seq))
        if rc != 0:
            raise RuntimeError(f"uhg_init failed: rc={rc}")
        self.gpu_resident = bool(self.lib.uhg_is_gpu_resident())

    def _format_prompt(self, msgs: list[dict[str, Any]]) -> str:
        if self.chat_fmt == "llama3":
            parts = []
            for m in msgs:
                role = str(m.get("role") or "user")
                content = str(m.get("content") or "")
                parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)
        if self.chat_fmt == "chatml":
            parts = []
            for m in msgs:
                role = str(m.get("role") or "user")
                content = str(m.get("content") or "")
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")
            return "".join(parts)
        if self.chat_fmt == "gemma":
            parts = []
            for m in msgs:
                role = str(m.get("role") or "user")
                if role == "assistant":
                    role = "model"
                content = str(m.get("content") or "")
                parts.append(f"<start_of_turn>{role}\n{content}<end_of_turn>\n")
            parts.append("<start_of_turn>model\n")
            return "".join(parts)
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs) + "\nassistant:"

    def complete_iter(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]:
        msgs = _inject_tools_into_messages(messages, tools, tool_choice)
        prompt = self._format_prompt(msgs)
        ids = list(self.tok.encode(prompt).ids)
        if self.bos_id is not None and (not ids or ids[0] != self.bos_id):
            ids = [int(self.bos_id)] + ids
        with self.lock:
            t0 = time.perf_counter_ns()
            self.lib.uhg_cache_reset()
            best = ctypes.c_int(0)
            rc = self.lib.uhg_cache_feed_argmax((ctypes.c_int * len(ids))(*ids), len(ids), ctypes.byref(best))
            if rc < 0:
                raise RuntimeError(f"uhg_cache_feed_argmax failed: rc={rc}")
            pf_ms = (time.perf_counter_ns() - t0) / 1e6
            yield {"event": "stage", "prefix_hit": False, "delta_tokens": len(ids), "prefill_ms": round(pf_ms, 2)}

            gen: list[int] = []
            cur = int(best.value)
            limit = max(1, min(int(max_tokens), 4096))
            while len(gen) < limit:
                if cur in self.eos_ids:
                    break
                gen.append(cur)
                piece = self.tok.decode([cur])
                yield {"event": "token", "text": piece, "t_ms": round((time.perf_counter_ns() - t0) / 1e6, 2)}
                if len(gen) >= limit:
                    break
                nxt = ctypes.c_int(0)
                rc = self.lib.uhg_cache_feed_argmax((ctypes.c_int * 1)(cur), 1, ctypes.byref(nxt))
                if rc < 0:
                    break
                cur = int(nxt.value)

            tot_ms = (time.perf_counter_ns() - t0) / 1e6
            txt = self.tok.decode(gen)
            yield {
                "event": "done",
                "text": txt,
                "meta": {
                    "gpu_resident": self.gpu_resident,
                    "prefill_ms": round(pf_ms, 2),
                    "total_ms": round(tot_ms, 2),
                    "gen_tokens": len(gen),
                    "slots": self.slots,
                },
            }


class _V2WorkItem:
    """Decoupled work item placed into the shared queue for any independent worker to pick up."""

    def __init__(self, msgs: list[dict[str, Any]], max_tokens: int) -> None:
        self.msgs = msgs
        self.max_tokens = max(0, int(max_tokens))  # 0 = natural EOS up to kv_cap
        self.t_enqueued = time.perf_counter_ns()
        self.q: "queue.Queue[dict[str, Any] | None]" = queue.Queue()


class _V2SlotReq:
    """In-flight slot owned exclusively by one independent worker."""

    def __init__(
        self,
        slot_id: int,
        item: _V2WorkItem,
        prompt_ids: list[int],
        start_pos: int,
        prefix_hit: bool,
        worker_id: int,
    ) -> None:
        self.slot_id = slot_id
        self.item = item
        self.prompt_ids = prompt_ids
        self.start_pos = start_pos
        self.max_tokens = int(item.max_tokens)  # 0 = natural EOS up to kv_cap
        self.prefix_hit = prefix_hit
        self.worker_id = worker_id
        self.next_tok = 0
        self.pos = start_pos + len(prompt_ids)
        self.gen_ids: list[int] = []
        self.batch_max = 1
        self.pf_ms = 0.0
        self.q = item.q


class _V2IndependentWorker:
    """Autonomous worker owning its own HG4V2Session; pulls batches from the shared queue with zero cross-worker waiting."""

    def __init__(
        self,
        worker_id: int,
        work_q: "queue.Queue[_V2WorkItem | None]",
        hg4_file: Path,
        backend: str,
        dev: int,
        slots: int,
        kv_cap: int,
        prefix_cache: bool,
        tok: Any,
        eos_ids: set[int] | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.work_q = work_q
        self.slots = max(2, min(int(slots), 63))
        self.kv_cap = int(kv_cap)
        self.prefix_cache = prefix_cache
        self._tok = tok
        self._stopped = False
        self._free_slots: list[int] = list(range(1, self.slots))
        self._active: list[_V2SlotReq] = []
        self._sys_hash = ""
        self._sys_len = 0
        self.session = HG4V2Session(
            hg4_file, backend=backend, devs=[dev], kv_cap=kv_cap, n_slots=self.slots
        )
        self._eos_ids = set(eos_ids) if eos_ids is not None else set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _encode(self, text: str) -> list[int]:
        if self._tok is not None:
            ids = list(self._tok.encode(text).ids)
            return ids or [1]
        v = max(2, self.session.vocab_size)
        return [max(1, b % v) for b in text.encode("utf-8")[:64]] or [1]

    def _decode(self, ids: list[int]) -> str:
        if self._tok is not None:
            return str(self._tok.decode(ids))
        return "".join(chr(32 + (t % 95)) for t in ids)

    def _prepare_prefix(self, msgs: list[dict[str, Any]], slot_id: int) -> tuple[list[int], int, bool]:
        if self.prefix_cache and msgs and msgs[0].get("role") == "system":
            sys_txt = f"system: {msgs[0].get('content', '')}\n"
            sh = hashlib.sha256(sys_txt.encode("utf-8")).hexdigest()[:20]
            sys_ids = self._encode(sys_txt)
            if self._sys_hash != sh:
                if self._sys_len > 0:
                    self.session.seq_rm(0, 0, -1)
                self.session.forward(
                    sys_ids,
                    list(range(len(sys_ids))),
                    seq_masks=[1] * len(sys_ids),
                    out_flags=[0] * (len(sys_ids) - 1) + [1],
                )
                self._sys_hash = sh
                self._sys_len = len(sys_ids)
                hit = False
            else:
                hit = True
            self.session.seq_cp(0, slot_id, 0, self._sys_len)
            rest = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs[1:]) + "\nassistant:"
            return self._encode(rest), self._sys_len, hit
        full = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs) + "\nassistant:"
        return self._encode(full), 0, False

    def _finish(self, r: _V2SlotReq) -> None:
        self.session.seq_rm(r.slot_id, 0, -1)
        tot_ms = (time.perf_counter_ns() - r.item.t_enqueued) / 1e6
        r.q.put(
            {
                "event": "done",
                "text": self._decode(r.gen_ids),
                "meta": {
                    "prompt_tokens": r.start_pos + len(r.prompt_ids),
                    "completion_tokens": len(r.gen_ids),
                    "prefill_ms": round(r.pf_ms, 2),
                    "total_ms": round(tot_ms, 2),
                    "prefix_hit": r.prefix_hit,
                    "clubbed_batch_max": r.batch_max,
                    "worker_id": r.worker_id,
                    "backend": "hg4_v2",
                },
            }
        )
        r.q.put(None)
        self._free_slots.append(r.slot_id)

    def _run(self) -> None:
        vocab = self.session.vocab_size
        while True:
            # Drain available work items up to free slot capacity (non-blocking if already decoding)
            pulled: list[_V2WorkItem] = []
            while len(pulled) < len(self._free_slots):
                try:
                    if not self._active and not pulled:
                        item = self.work_q.get(timeout=0.05)
                    else:
                        item = self.work_q.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._stopped = True
                    break
                pulled.append(item)

            if self._stopped and not pulled and not self._active:
                return

            for item in pulled:
                slot_id = self._free_slots.pop(0)
                try:
                    prompt_ids, start_pos, hit = self._prepare_prefix(item.msgs, slot_id)
                    r = _V2SlotReq(slot_id, item, prompt_ids, start_pos, hit, self.worker_id)
                    t0 = time.perf_counter_ns()
                    n = len(r.prompt_ids)
                    logits = self.session.forward(
                        r.prompt_ids,
                        list(range(r.start_pos, r.start_pos + n)),
                        seq_masks=[1 << r.slot_id] * n,
                        out_flags=[0] * (n - 1) + [1],
                    )
                    r.pf_ms = (time.perf_counter_ns() - t0) / 1e6
                    r.next_tok = max(range(len(logits)), key=lambda i: logits[i])
                    if r.next_tok in self._eos_ids:
                        self._finish(r)
                    else:
                        r.gen_ids.append(r.next_tok)
                        r.q.put({"event": "token", "text": self._decode([r.next_tok])})
                        hit_cap = (r.max_tokens > 0 and len(r.gen_ids) >= r.max_tokens) or (r.pos >= self.kv_cap)
                        if hit_cap:
                            self._finish(r)
                        else:
                            self._active.append(r)
                except Exception as exc:
                    item.q.put({"event": "error", "message": str(exc)})
                    item.q.put(None)
                    self.session.seq_rm(slot_id, 0, -1)
                    self._free_slots.append(slot_id)

            if not self._active:
                continue

            batch_reqs = list(self._active)
            B = len(batch_reqs)
            toks = [r.next_tok for r in batch_reqs]
            poss = [r.pos for r in batch_reqs]
            msks = [1 << r.slot_id for r in batch_reqs]
            outs = [1] * B
            try:
                all_logits = self.session.forward(toks, poss, seq_masks=msks, out_flags=outs)
            except Exception as exc:
                for r in batch_reqs:
                    r.q.put({"event": "error", "message": str(exc)})
                    r.q.put(None)
                    self.session.seq_rm(r.slot_id, 0, -1)
                    self._free_slots.append(r.slot_id)
                self._active.clear()
                continue

            still_active: list[_V2SlotReq] = []
            for idx, r in enumerate(batch_reqs):
                if B > r.batch_max:
                    r.batch_max = B
                r.pos += 1
                row = all_logits[idx * vocab : (idx + 1) * vocab]
                r.next_tok = max(range(len(row)), key=lambda i: row[i])
                if r.next_tok in self._eos_ids:
                    self._finish(r)
                    continue
                r.gen_ids.append(r.next_tok)
                r.q.put({"event": "token", "text": self._decode([r.next_tok])})
                hit_cap = (r.max_tokens > 0 and len(r.gen_ids) >= r.max_tokens) or (r.pos >= self.kv_cap)
                if hit_cap:
                    self._finish(r)
                else:
                    still_active.append(r)
            self._active = still_active

    def stop_and_close(self) -> None:
        self._thread.join(timeout=2.0)
        self.session.close()


class HG4V2EngineAdapter:
    """Decoupled shared work queue + N independent HG4 v2 workers (zero cross-worker waiting)."""

    def __init__(
        self,
        hg4_file: Path,
        model_id: str,
        slots: int = 32,
        prefix_cache: bool = True,
        backend: str = "cpu",
        devs: list[int] | None = None,
        kv_cap: int = 2048,
        workers: int | None = None,
        tokenizer_path: str | Path | None = None,
        eos_token_ids: list[int] | None = None,
    ) -> None:
        self.model_id = model_id
        self.slots = max(2, min(int(slots), 63))
        self.prefix_cache = prefix_cache
        self.gpu_resident = backend != "cpu"
        self._work_q: "queue.Queue[_V2WorkItem | None]" = queue.Queue()
        self._tok = None
        tok_json = Path(tokenizer_path) if tokenizer_path else (hg4_file.parent / "tokenizer.json")
        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer

                self._tok = Tokenizer.from_file(str(tok_json))
            except Exception:
                self._tok = None

        resolved_eos: set[int] = set(eos_token_ids) if eos_token_ids else set()
        if not resolved_eos:
            cfg_json = hg4_file.parent / "config.json"
            if cfg_json.is_file():
                try:
                    mc = json.loads(cfg_json.read_text(encoding="utf-8"))
                    raw_eos = mc.get("eos_token_id")
                    if isinstance(raw_eos, int):
                        resolved_eos.add(raw_eos)
                    elif isinstance(raw_eos, list):
                        resolved_eos.update(int(x) for x in raw_eos if isinstance(x, int))
                except Exception:
                    pass

        dev_list = devs if devs else [0]
        n_workers = workers if (workers and workers > 0) else len(dev_list)
        self._workers: list[_V2IndependentWorker] = [
            _V2IndependentWorker(
                worker_id=i,
                work_q=self._work_q,
                hg4_file=hg4_file,
                backend=backend,
                dev=dev_list[i % len(dev_list)],
                slots=self.slots,
                kv_cap=kv_cap,
                prefix_cache=prefix_cache,
                tok=self._tok,
                eos_ids=resolved_eos,
            )
            for i in range(n_workers)
        ]
        self.session = self._workers[0].session

    def close(self) -> None:
        for _ in self._workers:
            self._work_q.put(None)
        for w in self._workers:
            w.stop_and_close()

    def complete_iter(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]:
        del temperature
        msgs = _inject_tools_into_messages(messages, tools, tool_choice)
        item = _V2WorkItem(msgs, max_tokens)
        self._work_q.put(item)
        while True:
            ev = item.q.get()
            if ev is None:
                break
            if ev.get("event") == "error":
                raise RuntimeError(str(ev.get("message", "v2 forward error")))
            yield ev


class MemoryEngineWrapper:
    """Modular wrapper wiring ``PersistentMemoryStore`` into ``complete_iter``."""

    def __init__(
        self,
        engine: InferenceEngine,
        memory: Any,
        session_id: str = "default",
        top_k: int = 6,
        max_chars: int = 2400,
    ) -> None:
        self.engine = engine
        self.memory = memory
        self.session_id = session_id
        self.top_k = top_k
        self.max_chars = max_chars

    @property
    def model_id(self) -> str:
        return self.engine.model_id

    @property
    def gpu_resident(self) -> bool:
        return self.engine.gpu_resident

    @property
    def slots(self) -> int:
        return self.engine.slots

    @property
    def prefix_cache(self) -> bool:
        return self.engine.prefix_cache

    def complete_iter(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> Iterator[dict[str, Any]]:
        augmented = [dict(m) for m in messages]
        last_user_idx = -1
        last_user_text = ""
        for idx in range(len(augmented) - 1, -1, -1):
            if augmented[idx].get("role") == "user":
                last_user_idx = idx
                last_user_text = str(augmented[idx].get("content") or "")
                break

        if last_user_text:
            recall_block = self.memory.recall(
                last_user_text,
                session_id=self.session_id,
                top_k=self.top_k,
                max_chars=self.max_chars,
            )
            if recall_block:
                # Insert before last user turn to keep messages[0] static for prefix KV cache.
                augmented.insert(last_user_idx, {"role": "system", "content": recall_block})

        assistant_text = ""
        for ev in self.engine.complete_iter(
            augmented,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
        ):
            if ev.get("event") == "done":
                assistant_text = str(ev.get("text") or "")
            yield ev

        if last_user_text:
            self.memory.ingest(self.session_id, "user", last_user_text)
        if assistant_text:
            self.memory.ingest(self.session_id, "assistant", assistant_text)


def make_handler(
    engine: InferenceEngine,
    cors_origin: str | None = None,
    default_max_tokens: int = 0,
) -> type[BaseHTTPRequestHandler]:
    class HG4RequestHandler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _cors(self) -> None:
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.end_headers()

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._json(
                    200,
                    {
                        "ok": True,
                        "status": "healthy",
                        "model": engine.model_id,
                        "gpu_resident": engine.gpu_resident,
                        "slots": engine.slots,
                        "prefix_cache": engine.prefix_cache,
                    },
                )
                return
            if self.path.startswith("/v1/models"):
                self._json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "owned_by": "hg4-engine",
                            }
                        ],
                    },
                )
                return
            self._json(404, {"error": {"message": "not_found", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            if not self.path.endswith("/chat/completions"):
                self._json(404, {"error": {"message": "not_found", "type": "invalid_request_error"}})
                return

            try:
                ln = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length", "type": "invalid_request_error"}})
                return
            if ln < 0:
                self._json(400, {"error": {"message": "negative Content-Length", "type": "invalid_request_error"}})
                return
            if ln > MAX_BODY_BYTES:
                self._json(
                    413,
                    {"error": {"message": f"payload exceeds {MAX_BODY_BYTES} bytes", "type": "invalid_request_error"}},
                )
                return

            try:
                raw_body = self.rfile.read(ln).decode("utf-8") if ln > 0 else "{}"
                body = json.loads(raw_body or "{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
                return

            msgs = body.get("messages") or []
            raw_mt = body.get("max_tokens")
            max_tokens = int(raw_mt) if raw_mt is not None else int(default_max_tokens)
            temperature = float(body.get("temperature") or 0.0)
            tools = body.get("tools")
            tool_choice = body.get("tool_choice")
            mdl = body.get("model") or engine.model_id
            created_ts = int(time.time())
            cid = f"chatcmpl-{int(time.time() * 1000)}"

            if body.get("stream"):
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    for ev in engine.complete_iter(
                        msgs,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        tools=tools,
                        tool_choice=tool_choice,
                    ):
                        if ev["event"] == "stage":
                            pkt = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": mdl,
                                "choices": [{"index": 0, "delta": {}}],
                                "hg4_stage": ev,
                            }
                        elif ev["event"] == "token":
                            pkt = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": mdl,
                                "choices": [{"index": 0, "delta": {"content": ev["text"]}}],
                                "t_ms": ev.get("t_ms"),
                            }
                        else:
                            pkt = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": mdl,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                "hg4_metrics": ev.get("meta", {}),
                            }
                        self.wfile.write(f"data: {json.dumps(pkt)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                except Exception as exc:
                    err_pkt = {"error": {"message": str(exc), "type": "internal_error"}}
                    self.wfile.write(f"data: {json.dumps(err_pkt)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            try:
                txt = ""
                meta: dict[str, Any] = {}
                for ev in engine.complete_iter(
                    msgs,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tools=tools,
                    tool_choice=tool_choice,
                ):
                    if ev["event"] == "done":
                        txt = ev.get("text", "")
                        meta = ev.get("meta", {})
            except Exception as exc:
                self._json(500, {"error": {"message": str(exc), "type": "internal_error"}})
                return

            tool_calls = _extract_tool_calls(txt) if tools else None
            msg_obj: dict[str, Any] = {"role": "assistant", "content": None if tool_calls else txt}
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls

            self._json(
                200,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": mdl,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": "tool_calls" if tool_calls else "stop",
                        }
                    ],
                    "hg4_metrics": meta,
                },
            )

    return HG4RequestHandler


def create_http_server(
    host: str,
    port: int,
    engine: InferenceEngine,
    cors_origin: str | None = None,
    default_max_tokens: int = 0,
    queue_size: int = 256,
) -> ThreadingHTTPServer:
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.request_queue_size = int(queue_size)
    return ThreadingHTTPServer(
        (host, port),
        make_handler(engine, cors_origin=cors_origin, default_max_tokens=default_max_tokens),
    )


def load_engine(cfg: HG4ServerConfig) -> InferenceEngine:
    mtp_val = "1" if cfg.mtp else "0"
    os.environ["HG4_MTP"] = mtp_val
    os.environ["CLOVER_QWEN4_MTP"] = mtp_val
    if cfg.gpus and cfg.gpus != "auto":
        os.environ["CLOVER_CUDA_GPUS"] = cfg.gpus

    model_path = Path(cfg.model)
    if cfg.v2 or (model_path.is_file() and model_path.suffix == ".hg4"):
        if cfg.backend and cfg.backend != "auto":
            be_kind = cfg.backend
        else:
            be_kind = "cpu" if cfg.gpus == "none" else "cuda"
        devs = [0]
        if cfg.gpus and cfg.gpus not in ("auto", "none"):
            devs = [int(x.strip()) for x in cfg.gpus.split(",") if x.strip()]
        engine: InferenceEngine = HG4V2EngineAdapter(
            hg4_file=model_path,
            model_id=cfg.model,
            slots=cfg.slots,
            prefix_cache=cfg.prefix_cache,
            backend=be_kind,
            devs=devs,
            kv_cap=cfg.kv_cap,
            workers=cfg.workers,
            tokenizer_path=cfg.tokenizer,
            eos_token_ids=cfg.eos_token_ids,
        )
    else:
        if not model_path.is_dir():
            from huggingface_hub import snapshot_download

            model_path = Path(snapshot_download(repo_id=cfg.model))

        if (model_path / "tiktoken.model").is_file() and (model_path / "meta.bin").is_file():
            engine = Qwen4EngineAdapter(
                model_dir=model_path,
                model_id=cfg.model,
                slots=cfg.slots,
                prefix_cache=cfg.prefix_cache,
            )
        else:
            engine = UniversalEngineAdapter(
                model_dir=model_path,
                model_id=cfg.model,
                slots=cfg.slots,
                prefix_cache=cfg.prefix_cache,
            )

    if cfg.memory_db or cfg.memory_dsn:
        from .memory import PersistentMemoryStore

        memory = PersistentMemoryStore(db_path=cfg.memory_db, dsn=cfg.memory_dsn)
        engine = MemoryEngineWrapper(engine, memory)
    return engine


def serve(cfg: HG4ServerConfig) -> None:
    engine = load_engine(cfg)
    httpd = create_http_server(
        cfg.host,
        cfg.port,
        engine,
        cors_origin=cfg.cors_origin,
        default_max_tokens=cfg.default_max_tokens,
        queue_size=cfg.queue_size,
    )
    print(
        f"[hg4] Serving `{cfg.model}` on http://{cfg.host}:{cfg.port}/v1 "
        f"(slots={cfg.slots}, prefix_cache={cfg.prefix_cache}, gpu_resident={engine.gpu_resident})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        if hasattr(engine, "memory"):
            engine.memory.close()
