"""HG4 Engine — Native C11 + CUDA Hadamard-Grouped inference & conversion runtime."""

from __future__ import annotations

__version__ = "0.1.0"

from .backend import (
    LIBRARY_NAMES,
    SUPPORTED_ARCHITECTURES,
    detect_hardware,
    discover_libraries,
    find_library,
    load_cuda_accel,
    load_fast_packer,
    load_qwen4_engine,
    load_universal_engine,
)

__all__ = [
    "__version__",
    "LIBRARY_NAMES",
    "SUPPORTED_ARCHITECTURES",
    "detect_hardware",
    "discover_libraries",
    "find_library",
    "load_cuda_accel",
    "load_fast_packer",
    "load_qwen4_engine",
    "load_universal_engine",
]
