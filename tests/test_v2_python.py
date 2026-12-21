"""End-to-end Python ctypes tests for the HG4 v2 Universal Runtime."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hg4 import backend
from hg4.pack_hg4f import write_tiny_e2e


def _has_v2_lib() -> bool:
    libs = backend.discover_libraries()
    return (libs.get("libhg4_v2.so") is not None) or (libs.get("libhg4_v2_cpu.so") is not None)


@pytest.mark.skipif(not _has_v2_lib(), reason="libhg4_v2(_cpu).so not built on this platform")
def test_v2_python_session_two_models_interleaved(tmp_path: Path) -> None:
    hg4_path = tmp_path / "tiny_e2e.hg4"
    write_tiny_e2e(str(hg4_path))

    with (
        backend.HG4V2Session(hg4_path, backend="cpu", kv_cap=64, n_slots=8) as s1,
        backend.HG4V2Session(hg4_path, backend="cpu", kv_cap=64, n_slots=4) as s2,
    ):
        assert s1.vocab_size == 32
        assert s1.n_layers == 2
        assert s2.vocab_size == 32

        log1 = s1.forward(tokens=[1, 2], positions=[0, 1])
        log2 = s2.forward(tokens=[1, 2], positions=[0, 1])
        log1_again = s1.forward(tokens=[1, 2], positions=[0, 1])

        assert len(log1) == 32
        assert all(math.isfinite(x) for x in log1)
        assert max(abs(a - b) for a, b in zip(log1, log2)) < 1e-5
        assert max(abs(a - b) for a, b in zip(log1, log1_again)) < 1e-5

        # Zero-copy prefix share & cleanup
        s1.seq_cp(0, 1, 0, 2)
        s1.seq_rm(1, 0, 2)
