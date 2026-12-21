"""ctypes loader and hardware/library discovery for HG4 native C11 and CUDA shared libraries."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

LIBRARY_NAMES: tuple[str, ...] = (
    "libqwen4_35b_hg4_engine.so",
    "libuniversal_hg4_engine.so",
    "libhg4_fast_packer.so",
    "libhg_cuda_accel.so",
    "libhg4_v2.so",
    "libhg4_v2_cpu.so",
)

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "Qwen4ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3MoeForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen2MoeForCausalLM",
    "Qwen2ForCausalLM",
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "Gemma2ForCausalLM",
    "Gemma3ForCausalLM",
    "Gemma3ForConditionalGeneration",
    "Phi3ForCausalLM",
    "Phi4ForCausalLM",
    "DeepseekV2ForCausalLM",
    "OlmoForCausalLM",
    "Starcoder2ForCausalLM",
)


def _search_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("HG4_LIB_DIR", "").strip()
    if env_dir:
        for part in env_dir.split(os.pathsep):
            p = part.strip()
            if p:
                dirs.append(Path(p))
    dirs.append(Path.cwd() / "build")
    pkg_build = Path(__file__).resolve().parents[2] / "build"
    if pkg_build not in dirs:
        dirs.append(pkg_build)
    dirs.append(Path("/app/bin"))
    return dirs


def find_library(name: str) -> Path | None:
    """Locate a compiled shared library in HG4_LIB_DIR, ./build, repo build/, or /app/bin."""
    for d in _search_dirs():
        cand = d / name
        if cand.is_file():
            return cand.resolve()
    return None


def discover_libraries() -> dict[str, Path | None]:
    """Return a map of expected HG4 shared library names to resolved paths (or None)."""
    return {name: find_library(name) for name in LIBRARY_NAMES}


def _sync_cuda_hook_env(lib_path: Path) -> None:
    os.environ.setdefault("CLOVER_NATIVE_LIB_DIR", str(lib_path.parent))


def _load_cdll(name: str) -> ctypes.CDLL:
    path = find_library(name)
    if path is None:
        searched = ", ".join(str(d) for d in _search_dirs())
        raise FileNotFoundError(f"Could not find `{name}`. Searched: {searched}. Run `make cpu` or set HG4_LIB_DIR.")
    _sync_cuda_hook_env(path)
    return ctypes.CDLL(str(path))


def load_fast_packer() -> ctypes.CDLL:
    """Load `libhg4_fast_packer.so` and configure ctypes signatures."""
    lib = _load_cdll("libhg4_fast_packer.so")

    lib.hg4_pack_16r_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hg4_pack_16r_f32.restype = None

    lib.hg4_pack_experts_16r_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.hg4_pack_experts_16r_f32.restype = None

    lib.hg2_pack_experts_16r_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.hg2_pack_experts_16r_f32.restype = None

    if hasattr(lib, "mxfp4_dequant_f32"):
        lib.mxfp4_dequant_f32.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.mxfp4_dequant_f32.restype = None

    return lib


def load_qwen4_engine() -> ctypes.CDLL:
    """Load `libqwen4_35b_hg4_engine.so` and configure ctypes signatures."""
    lib = _load_cdll("libqwen4_35b_hg4_engine.so")

    lib.qwen4_hg4_init.argtypes = [ctypes.c_char_p]
    lib.qwen4_hg4_init.restype = ctypes.c_int

    lib.qwen4_hg4_init_range.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.qwen4_hg4_init_range.restype = ctypes.c_int

    lib.qwen4_hg4_is_gpu_resident.argtypes = []
    lib.qwen4_hg4_is_gpu_resident.restype = ctypes.c_int

    lib.qwen4_hg4_isa_name.argtypes = []
    lib.qwen4_hg4_isa_name.restype = ctypes.c_char_p

    lib.qwen4_hg4_cache_reset.argtypes = []
    lib.qwen4_hg4_cache_reset.restype = None

    lib.qwen4_hg4_save_prefix.argtypes = []
    lib.qwen4_hg4_save_prefix.restype = ctypes.c_int

    lib.qwen4_hg4_restore_prefix.argtypes = [ctypes.c_int]
    lib.qwen4_hg4_restore_prefix.restype = ctypes.c_int

    lib.qwen4_hg4_cache_feed_argmax.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.qwen4_hg4_cache_feed_argmax.restype = ctypes.c_int

    lib.qwen4_hg4_has_mtp.argtypes = []
    lib.qwen4_hg4_has_mtp.restype = ctypes.c_int

    lib.qwen4_hg4_decode_step_mtp.argtypes = [
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.qwen4_hg4_decode_step_mtp.restype = ctypes.c_int

    lib.qwen4_hg4_rollback_mtp_bonus.argtypes = []
    lib.qwen4_hg4_rollback_mtp_bonus.restype = ctypes.c_int

    lib.qwen4_hg4_multi_slot_step.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.qwen4_hg4_multi_slot_step.restype = ctypes.c_int

    return lib


def load_universal_engine() -> ctypes.CDLL:
    """Load `libuniversal_hg4_engine.so` and configure ctypes signatures."""
    lib = _load_cdll("libuniversal_hg4_engine.so")

    lib.uhg_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.uhg_init.restype = ctypes.c_int

    lib.uhg_free.argtypes = []
    lib.uhg_free.restype = None

    lib.uhg_is_gpu_resident.argtypes = []
    lib.uhg_is_gpu_resident.restype = ctypes.c_int

    lib.uhg_isa_name.argtypes = []
    lib.uhg_isa_name.restype = ctypes.c_char_p

    lib.uhg_cache_reset.argtypes = []
    lib.uhg_cache_reset.restype = None

    lib.uhg_cache_truncate.argtypes = [ctypes.c_int]
    lib.uhg_cache_truncate.restype = ctypes.c_int

    lib.uhg_cache_len.argtypes = []
    lib.uhg_cache_len.restype = ctypes.c_int

    lib.uhg_cache_feed.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.uhg_cache_feed.restype = ctypes.c_int

    lib.uhg_cache_feed_argmax.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.uhg_cache_feed_argmax.restype = ctypes.c_int

    lib.uhg_multi_slot_step.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.uhg_multi_slot_step.restype = ctypes.c_int

    return lib


def load_cuda_accel() -> ctypes.CDLL | None:
    """Load `libhg_cuda_accel.so` if available, else return None."""
    path = find_library("libhg_cuda_accel.so")
    if path is None:
        return None
    _sync_cuda_hook_env(path)
    return ctypes.CDLL(str(path))


def load_v2_engine(prefer_cuda: bool = True) -> ctypes.CDLL:
    """Load `libhg4_v2.so` (CUDA+CPU) or `libhg4_v2_cpu.so` (CPU-only) with ctypes signatures."""
    names = ("libhg4_v2.so", "libhg4_v2_cpu.so") if prefer_cuda else ("libhg4_v2_cpu.so", "libhg4_v2.so")
    lib = None
    for name in names:
        p = find_library(name)
        if p is not None:
            lib = ctypes.CDLL(str(p))
            break
    if lib is None:
        searched = ", ".join(str(d) for d in _search_dirs())
        raise FileNotFoundError(f"Could not find libhg4_v2(.so|_cpu.so). Searched: {searched}. Run `make v2` or `make v2-cuda`.")

    lib.hg4_v2_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.hg4_v2_open.restype = ctypes.c_void_p

    lib.hg4_v2_close.argtypes = [ctypes.c_void_p]
    lib.hg4_v2_close.restype = None

    lib.hg4_v2_vocab_size.argtypes = [ctypes.c_void_p]
    lib.hg4_v2_vocab_size.restype = ctypes.c_int

    lib.hg4_v2_n_layers.argtypes = [ctypes.c_void_p]
    lib.hg4_v2_n_layers.restype = ctypes.c_int

    lib.hg4_v2_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hg4_v2_forward.restype = ctypes.c_int

    lib.hg4_v2_forward_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.hg4_v2_forward_argmax.restype = ctypes.c_int

    lib.hg4_v2_seq_cp.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.c_int32]
    lib.hg4_v2_seq_cp.restype = None

    lib.hg4_v2_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32]
    lib.hg4_v2_seq_rm.restype = None
    return lib


class HG4V2Session:
    """Safe Python wrapper over an opaque `hg4_v2_session_t *` handle."""

    def __init__(
        self,
        model_path: str | Path,
        backend: str = "cpu",
        devs: list[int] | None = None,
        kv_cap: int = 2048,
        n_slots: int = 16,
    ) -> None:
        self._lib = load_v2_engine(prefer_cuda=(backend != "cpu"))
        dev_list = devs if devs is not None else [0]
        c_devs = (ctypes.c_int * len(dev_list))(*dev_list)
        handle = self._lib.hg4_v2_open(
            str(model_path).encode("utf-8"),
            backend.encode("utf-8"),
            c_devs,
            len(dev_list),
            int(kv_cap),
            int(n_slots),
        )
        if not handle:
            raise RuntimeError(f"hg4_v2_open failed for {model_path} on backend={backend} devs={dev_list}")
        self._handle: int | None = int(handle)
        self.vocab_size: int = int(self._lib.hg4_v2_vocab_size(self._handle))
        self.n_layers: int = int(self._lib.hg4_v2_n_layers(self._handle))

    def forward(
        self,
        tokens: list[int],
        positions: list[int],
        seq_masks: list[int] | None = None,
        out_flags: list[int] | None = None,
    ) -> list[float]:
        if not self._handle:
            raise RuntimeError("HG4V2Session is closed")
        n = len(tokens)
        if len(positions) != n or n == 0:
            raise ValueError("tokens and positions must be non-empty and equal length")
        masks = seq_masks if seq_masks is not None else [1] * n
        flags = out_flags if out_flags is not None else ([0] * (n - 1) + [1])
        n_out = sum(1 for f in flags if f)

        c_tok = (ctypes.c_int32 * n)(*tokens)
        c_pos = (ctypes.c_int32 * n)(*positions)
        c_msk = (ctypes.c_uint64 * n)(*masks)
        c_out = (ctypes.c_uint8 * n)(*flags)
        c_log = (ctypes.c_float * (max(1, n_out) * self.vocab_size))()

        rc = int(self._lib.hg4_v2_forward(self._handle, c_tok, c_pos, c_msk, c_out, n, c_log))
        if rc != 0:
            raise RuntimeError(f"hg4_v2_forward failed with rc={rc}")
        return list(c_log)

    def forward_argmax(
        self,
        tokens: list[int],
        positions: list[int],
        seq_masks: list[int] | None = None,
        out_flags: list[int] | None = None,
    ) -> list[int]:
        if not self._handle:
            raise RuntimeError("HG4V2Session is closed")
        n = len(tokens)
        if len(positions) != n or n == 0:
            raise ValueError("tokens and positions must be non-empty and equal length")
        masks = seq_masks if seq_masks is not None else [1] * n
        flags = out_flags if out_flags is not None else ([0] * (n - 1) + [1])
        n_out = sum(1 for f in flags if f)

        c_tok = (ctypes.c_int32 * n)(*tokens)
        c_pos = (ctypes.c_int32 * n)(*positions)
        c_msk = (ctypes.c_uint64 * n)(*masks)
        c_out = (ctypes.c_uint8 * n)(*flags)
        c_arg = (ctypes.c_int32 * max(1, n_out))()

        rc = int(self._lib.hg4_v2_forward_argmax(self._handle, c_tok, c_pos, c_msk, c_out, n, c_arg))
        if rc != 0:
            raise RuntimeError(f"hg4_v2_forward_argmax failed with rc={rc}")
        return [int(c_arg[i]) for i in range(n_out)]

    def seq_cp(self, src: int, dst: int, p0: int, p1: int) -> None:
        if self._handle:
            self._lib.hg4_v2_seq_cp(self._handle, int(src), int(dst), int(p0), int(p1))

    def seq_rm(self, seq: int, p0: int, p1: int) -> None:
        if self._handle:
            self._lib.hg4_v2_seq_rm(self._handle, int(seq), int(p0), int(p1))

    def close(self) -> None:
        if self._handle:
            self._lib.hg4_v2_close(self._handle)
            self._handle = None

    def __enter__(self) -> "HG4V2Session":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def detect_hardware() -> dict[str, Any]:
    """Detect CPU ISA, CUDA GPUs, and compiled HG4 shared libraries."""
    libs = {name: (str(p) if p is not None else None) for name, p in discover_libraries().items()}

    cpu_isa = platform.machine()
    try:
        q4 = load_qwen4_engine()
        raw = q4.qwen4_hg4_isa_name()
        if raw:
            cpu_isa = raw.decode("utf-8", errors="replace")
    except Exception:
        try:
            uhg = load_universal_engine()
            raw = uhg.uhg_isa_name()
            if raw:
                cpu_isa = raw.decode("utf-8", errors="replace")
        except Exception:
            pass

    gpus: list[dict[str, str]] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader"],
                text=True,
                timeout=5,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpus.append({
                        "index": parts[0],
                        "name": parts[1],
                        "memory_total": parts[2],
                        "compute_cap": parts[3],
                    })
        except Exception:
            pass

    nvcc_path = shutil.which("nvcc")
    return {
        "cpu": {
            "arch": platform.machine(),
            "cores": os.cpu_count() or 1,
            "isa": cpu_isa,
        },
        "cuda": {
            "available": len(gpus) > 0,
            "nvcc": nvcc_path,
            "gpus": gpus,
        },
        "libraries": libs,
        "supported_architectures": list(SUPPORTED_ARCHITECTURES),
    }
