"""Deterministic HG4-16R model converter using `libhg4_fast_packer.so`."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from .backend import SUPPORTED_ARCHITECTURES as _BACKEND_SUPPORTED_ARCHITECTURES, load_fast_packer

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    *_BACKEND_SUPPORTED_ARCHITECTURES,
    "MuseGlimmerForConditionalGeneration",
)

MAGIC_HG4R = b"HG4R"

LUT16_S8 = np.array(
    [-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127],
    dtype=np.int8,
)
LUT16_F32 = LUT16_S8.astype(np.float32)
CODE16_MIDS = 0.5 * (LUT16_F32[:-1] + LUT16_F32[1:])


def _ceil_mult(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def validate_architecture(config: dict[str, Any]) -> str:
    """Verify `config.json` declares an architecture in `SUPPORTED_ARCHITECTURES`."""
    archs = config.get("architectures") or []
    if isinstance(archs, str):
        archs = [archs]
    for arch in archs:
        if arch in SUPPORTED_ARCHITECTURES:
            return str(arch)
    model_type = str(config.get("model_type") or "")
    if not archs and model_type:
        raise ValueError(
            f"Model `model_type={model_type!r}` has no supported architecture in {SUPPORTED_ARCHITECTURES}."
        )
    raise ValueError(
        f"Unsupported model architectures {archs!r}. Supported: {', '.join(SUPPORTED_ARCHITECTURES)}"
    )


def check_disk_space(out_dir: Path, required_bytes: int, assume_yes: bool = False) -> None:
    """Ensure target filesystem has enough free space; require `--yes` if headroom is tight."""
    out_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(out_dir)
    if usage.free < required_bytes:
        raise RuntimeError(
            f"Insufficient disk space in `{out_dir}`: "
            f"need {required_bytes / (1024**3):.2f} GiB, only {usage.free / (1024**3):.2f} GiB free."
        )
    if not assume_yes and required_bytes > (1024**3) and (usage.free - required_bytes) < (0.10 * usage.total):
        raise RuntimeError(
            f"Conversion requires {required_bytes / (1024**3):.2f} GiB and leaves less than 10% free disk space. "
            f"Re-run with `--yes` to confirm."
        )


def deterministic_rademacher(name: str, length: int, deterministic: bool = True) -> np.ndarray:
    """Generate {-1.0, +1.0} Rademacher sign vector seeded deterministically from tensor name."""
    if deterministic:
        seed_bytes = hashlib.sha256(f"hg4-16r:{name}".encode("utf-8")).digest()
        seed = int.from_bytes(seed_bytes[:8], "little")
        rng = np.random.Generator(np.random.PCG64(seed))
    else:
        rng = np.random.default_rng()
    bits = rng.integers(0, 2, size=length, dtype=np.int8)
    return np.where(bits == 0, -1.0, 1.0).astype(np.float32)


def _fwht128_np(x: np.ndarray) -> np.ndarray:
    orig_shape = x.shape
    y = x.astype(np.float32, copy=True).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h <<= 1
    y *= 1.0 / math.sqrt(128.0)
    return y.reshape(orig_shape)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _load_safetensors_tensors(sf_path: Path) -> list[tuple[str, np.ndarray]]:
    """Load all tensors from a `.safetensors` file as float32/numpy without PyTorch (handles BF16)."""
    with sf_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len

        bf16_keys: set[str] = {
            k for k, v in header.items() if k != "__metadata__" and isinstance(v, dict) and v.get("dtype") == "BF16"
        }

        tensors: list[tuple[str, np.ndarray]] = []
        if bf16_keys:
            for key, info in header.items():
                if key == "__metadata__" or not isinstance(info, dict):
                    continue
                dtype = info["dtype"]
                shape = tuple(info["shape"])
                start, end = info["data_offsets"]
                f.seek(data_offset + start)
                raw = f.read(end - start)
                if dtype == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                    arr = (u16.astype(np.uint32) << 16).view(np.float32)
                    tensors.append((key, arr))
                else:
                    np_dtype = {
                        "F32": np.float32,
                        "F16": np.float16,
                        "I32": np.int32,
                        "I64": np.int64,
                        "U8": np.uint8,
                        "I8": np.int8,
                    }.get(dtype)
                    if np_dtype is None:
                        raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")
                    tensors.append((key, np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()))
            return tensors

    from safetensors import safe_open

    out: list[tuple[str, np.ndarray]] = []
    with safe_open(str(sf_path), framework="numpy") as handle:
        for key in handle.keys():
            out.append((key, handle.get_tensor(key)))
    return out


def pack_tensor_hg4(
    weight: np.ndarray,
    name: str,
    bits: int = 4,
    deterministic: bool = True,
    verify: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Pack a 2D weight matrix `[R, K]` into canonical HG4-16R binary format."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D tensor for HG4 packing, got shape {weight.shape}")
    if bits != 4:
        raise ValueError(f"Unsupported bits={bits}; Phase 1 supports 4-bit HG4 only")

    r_orig, k_orig = weight.shape
    r_pad = _ceil_mult(r_orig, 16)
    k_pad = _ceil_mult(k_orig, 128)

    w_pad = np.zeros((r_pad, k_pad), dtype=np.float32)
    w_pad[:r_orig, :k_orig] = weight.astype(np.float32, copy=False)
    pre_diag = deterministic_rademacher(name, k_pad, deterministic=deterministic)

    nb = k_pad // 128
    rg = r_pad // 16
    out_sc = np.empty((rg, nb, 16), dtype=np.uint16)
    out_pk = np.empty((rg, nb, 16, 16, 4), dtype=np.uint8)
    out_deq = np.empty((r_pad, k_pad), dtype=np.float32) if verify else None

    used_c_packer = False
    try:
        lib = load_fast_packer()
        w_c = np.ascontiguousarray(w_pad, dtype=np.float32)
        pd_c = np.ascontiguousarray(pre_diag, dtype=np.float32)
        deq_ptr = out_deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_deq is not None else None
        lib.hg4_pack_16r_f32(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None,
            int(r_pad),
            int(k_pad),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            deq_ptr,
        )
        used_c_packer = True
    except FileNotFoundError:
        used_c_packer = False

    if not used_c_packer:
        w_rot = _fwht128_np(w_pad * pre_diag[None, :]).reshape(r_pad, nb, 128)
        abs_max = np.max(np.abs(w_rot), axis=-1, keepdims=True)
        scales_f32 = np.maximum(abs_max / 127.0, 6.11e-5).astype(np.float32)
        scales_f16 = scales_f32.astype(np.float16)
        norm = w_rot / scales_f16.astype(np.float32)
        idx = np.digitize(norm, CODE16_MIDS).astype(np.uint8)
        out_sc = scales_f16.squeeze(-1).reshape(rg, 16, nb).transpose(0, 2, 1).view(np.uint16).copy()
        idx_16r = idx.reshape(rg, 16, nb, 16, 8).transpose(0, 2, 3, 1, 4)
        lo = idx_16r[:, :, :, :, 0::2]
        hi = idx_16r[:, :, :, :, 1::2]
        out_pk = (lo | (hi << 4)).astype(np.uint8).copy()
        if out_deq is not None:
            q_rot = (LUT16_F32[idx] * scales_f16.astype(np.float32)).reshape(r_pad, k_pad)
            out_deq[:] = _fwht128_np(q_rot) * pre_diag[None, :]

    header = struct.pack("<4sIIII", MAGIC_HG4R, r_orig, k_orig, r_pad, k_pad)
    blob = header + pre_diag.astype(np.float32).tobytes() + out_sc.tobytes() + out_pk.tobytes()

    if len(blob) <= len(header) or blob[:4] != MAGIC_HG4R:
        raise RuntimeError(f"Invalid packed HG4 output for tensor {name!r}")

    meta: dict[str, Any] = {
        "name": name,
        "bits": bits,
        "shape": [r_orig, k_orig],
        "padded_shape": [r_pad, k_pad],
        "used_c_packer": used_c_packer,
        "bytes": len(blob),
    }

    if out_deq is not None:
        cos = _cosine_similarity(w_pad[:r_orig, :k_orig], out_deq[:r_orig, :k_orig])
        meta["cosine"] = round(cos, 6)
        if cos < 0.98:
            raise RuntimeError(f"HG4 verification failed for {name!r}: cosine={cos:.6f} < 0.98")

    return blob, meta


def _resolve_model_dir(model_spec: str, hf_token: str | None = None) -> Path:
    local = Path(model_spec)
    if local.is_dir():
        return local.resolve()
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=model_spec,
        token=hf_token,
        allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*"],
    )
    return Path(downloaded).resolve()


def convert_checkpoint(
    model_spec: str,
    out_dir: Path,
    bits: int = 4,
    deterministic: bool = True,
    yes: bool = False,
    verify: bool = False,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Convert a Hugging Face safetensors directory or repo ID to `.hg4` format."""
    if bits != 4:
        raise ValueError(f"Unsupported bits={bits}; Phase 1 supports 4-bit HG4 only")

    t0 = time.perf_counter()
    src_dir = _resolve_model_dir(model_spec, hf_token=hf_token)
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing `config.json` in `{src_dir}`")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = validate_architecture(cfg)

    safetensors_files = sorted(src_dir.glob("*.safetensors"))
    if not safetensors_files:
        raise FileNotFoundError(f"No `*.safetensors` files found in `{src_dir}`")

    orig_total_bytes = sum(p.stat().st_size for p in safetensors_files)
    est_out_bytes = max(64 * 1024 * 1024, int(orig_total_bytes * (bits / 16.0) * 1.15))
    out_dir = Path(out_dir).resolve()
    check_disk_space(out_dir, est_out_bytes, assume_yes=yes)

    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    manifest_tensors: list[dict[str, Any]] = []
    hg_total_bytes = 0

    for sf_path in safetensors_files:
        for key, arr in _load_safetensors_tensors(sf_path):
            safe_name = key.replace("/", "_")
            if arr.ndim == 2 and arr.shape[0] >= 16 and arr.shape[1] >= 128 and "embed" not in key.lower():
                blob, tmeta = pack_tensor_hg4(
                    arr,
                    name=key,
                    bits=bits,
                    deterministic=deterministic,
                    verify=verify,
                )
                out_file = weights_dir / f"{safe_name}.hg4"
                out_file.write_bytes(blob)
                tmeta["file"] = f"weights/{safe_name}.hg4"
                tmeta["quantized"] = True
                hg_total_bytes += len(blob)
            else:
                out_file = weights_dir / f"{safe_name}.f32.hg4"
                raw = arr.astype(np.float32, copy=False).tobytes()
                out_file.write_bytes(raw)
                tmeta = {
                    "name": key,
                    "shape": list(arr.shape),
                    "file": f"weights/{safe_name}.f32.hg4",
                    "quantized": False,
                    "bytes": len(raw),
                }
                hg_total_bytes += len(raw)
            manifest_tensors.append(tmeta)

    for aux in ("config.json", "tokenizer.json", "tokenizer_config.json", "tiktoken.model", "generation_config.json"):
        src_aux = src_dir / aux
        if src_aux.is_file():
            shutil.copy2(src_aux, out_dir / aux)

    cosines = [float(t["cosine"]) for t in manifest_tensors if "cosine" in t]
    report = {
        "format": "hg4-16r",
        "architecture": arch,
        "bits": bits,
        "deterministic": deterministic,
        "quantized_tensors": sum(1 for t in manifest_tensors if t.get("quantized")),
        "passthrough_tensors": sum(1 for t in manifest_tensors if not t.get("quantized")),
        "orig_total_bytes": orig_total_bytes,
        "hg_total_bytes": hg_total_bytes,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "verified": bool(verify),
        "mean_cosine": round(sum(cosines) / len(cosines), 6) if cosines else None,
        "tensors": manifest_tensors,
    }
    (out_dir / "hg4_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
