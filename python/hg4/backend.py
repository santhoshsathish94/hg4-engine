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
