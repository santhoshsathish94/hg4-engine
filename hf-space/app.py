"""HG4 My Repo — 1-click zero-server Hugging Face Space for HG4-16R conversion."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, Generator

import gradio as gr
import numpy as np
from huggingface_hub import CommitOperationAdd, HfApi, get_safetensors_metadata, hf_hub_download
from safetensors import safe_open

MAGIC_HG4R = b"HG4R"
HG4_SEED = 0x48473431
MAX_TOTAL_BYTES = 80 * 1024**3  # 80 GiB pre-flight cap
MAX_PARAM_COUNT = 40_000_000_000  # 40B parameters pre-flight cap

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "Qwen4MoeForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen2ForCausalLM",
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "FalconForCausalLM",
    "NemotronForCausalLM",
)

DTYPE_SIZES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

AUX_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tiktoken.model",
)

_PACKER_LIB: ctypes.CDLL | None = None


def load_hg4_packer() -> ctypes.CDLL:
    """Load `libhg4_fast_packer.so` and bind the verified 8-arg `hg4_pack_16r_f32` signature."""
    global _PACKER_LIB
    if _PACKER_LIB is not None:
        return _PACKER_LIB

    candidates = [
        Path(os.environ.get("HG4_PACKER_LIB", "/app/libhg4_fast_packer.so")),
        Path("/app/libhg4_fast_packer.so"),
        Path(__file__).resolve().parents[1] / "build" / "libhg4_fast_packer.so",
    ]
    lib_path = next((p for p in candidates if p.is_file()), None)
    if lib_path is None:
        raise FileNotFoundError(
            "libhg4_fast_packer.so not found. Build it from csrc/hg4_fast_packer.c."
        )

    lib = ctypes.CDLL(str(lib_path))
    lib.hg4_pack_16r_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # W [R, K]
        ctypes.POINTER(ctypes.c_float),   # pre_diag [K]
        ctypes.POINTER(ctypes.c_float),   # F_ldlq [K/128, 128, 128] or NULL
        ctypes.c_int,                     # R
        ctypes.c_int,                     # K
        ctypes.POINTER(ctypes.c_uint16),  # out_sc_16r [R/16, K/128, 16]
        ctypes.POINTER(ctypes.c_uint8),   # out_pk_16r [R/16, K/128, 16, 16, 4]
        ctypes.POINTER(ctypes.c_float),   # out_dequant [R, K] or NULL
    ]
    lib.hg4_pack_16r_f32.restype = None
    _PACKER_LIB = lib
    return lib


def _ceil_mult(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def deterministic_rademacher(name: str, length: int) -> np.ndarray:
    """Generate deterministic {-1.0, +1.0} Rademacher signs from seed=0x48473431 and tensor name."""
    digest = hashlib.sha256(f"{HG4_SEED:#x}:{name}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.Generator(np.random.PCG64(seed))
    bits = rng.integers(0, 2, size=length, dtype=np.int8)
    return np.where(bits == 0, -1.0, 1.0).astype(np.float32)


def pack_tensor_hg4(lib: ctypes.CDLL, weight: np.ndarray, name: str) -> tuple[bytes, dict[str, Any]]:
    """Pack a 2D weight matrix `[R, K]` into canonical HG4-16R bytes using C11 `hg4_pack_16r_f32`."""
    r_orig, k_orig = weight.shape
    r_pad = _ceil_mult(r_orig, 16)
    k_pad = _ceil_mult(k_orig, 128)

    w_pad = np.zeros((r_pad, k_pad), dtype=np.float32)
    w_pad[:r_orig, :k_orig] = weight.astype(np.float32, copy=False)
    pre_diag = deterministic_rademacher(name, k_pad)

    nb = k_pad // 128
    rg = r_pad // 16
    out_sc = np.empty((rg, nb, 16), dtype=np.uint16)
    out_pk = np.empty((rg, nb, 16, 16, 4), dtype=np.uint8)

    w_c = np.ascontiguousarray(w_pad, dtype=np.float32)
    pd_c = np.ascontiguousarray(pre_diag, dtype=np.float32)

    lib.hg4_pack_16r_f32(
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        None,
        int(r_pad),
        int(k_pad),
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        None,
    )

    header = struct.pack("<4sIIII", MAGIC_HG4R, r_orig, k_orig, r_pad, k_pad)
    blob = header + pd_c.tobytes() + out_sc.tobytes() + out_pk.tobytes()
    meta = {
        "name": name,
        "bits": 4,
        "shape": [r_orig, k_orig],
        "padded_shape": [r_pad, k_pad],
        "bytes": len(blob),
    }
    return blob, meta


def _estimate_shard_bytes(file_meta: Any) -> int:
    """Estimate shard byte size from SafetensorsFileMetadata without downloading."""
    max_end = 0
    total_fallback = 0
    for tinfo in file_meta.tensors.values():
        offsets = getattr(tinfo, "data_offsets", None)
        if offsets and len(offsets) == 2:
            max_end = max(max_end, int(offsets[1]))
        else:
            n_elems = 1
            for d in tinfo.shape:
                n_elems *= int(d)
            total_fallback += n_elems * DTYPE_SIZES.get(str(tinfo.dtype).upper(), 2)
    return max_end if max_end > 0 else total_fallback


def _build_model_card(
    source_repo: str,
    target_repo: str,
    arch: str,
    quantized_count: int,
    passthrough_count: int,
    orig_bytes: int,
    hg_bytes: int,
    sha256_hex: str,
) -> str:
    ratio = orig_bytes / max(hg_bytes, 1)
    return f"""---
base_model: {source_repo}
tags:
  - hg4
  - hg4-16r
  - hadamard-quantization
  - hg4-engine
---

# {target_repo}

4-bit Hadamard-Grouped (**HG4-16R**) conversion of [`{source_repo}`](https://huggingface.co/{source_repo}).

- **Architecture:** `{arch}`
- **Deterministic Seed:** `0x{HG4_SEED:08x}`
- **Quantized Tensors:** {quantized_count} (`Passthrough`: {passthrough_count})
- **Size:** {orig_bytes / (1024**3):.2f} GiB -> {hg_bytes / (1024**3):.2f} GiB ({ratio:.2f}x compression)
- **Packed SHA-256:** `{sha256_hex}`

## Serve in 1 Line

Powered by [hg4-engine](https://github.com/santhoshsathish94/hg4-engine):

```bash
hg4 serve {target_repo} --port 8080
```
"""


def convert_model(
    source_repo: str,
    private_repo: bool,
    oauth_token: gr.OAuthToken | None,
    progress: gr.Progress = gr.Progress(),
) -> Generator[tuple[str, str], None, None]:
    """Stream-convert a Hugging Face safetensors repo to `<visitor>/<model>-HG4`."""
    if oauth_token is None or not oauth_token.token:
        raise gr.Error("Please sign in with Hugging Face first using the Login button.")

    source_repo = (source_repo or "").strip()
    if "/" not in source_repo or len(source_repo.split("/")) != 2:
        raise gr.Error("Enter a valid Hugging Face model repo ID (e.g. `Qwen/Qwen3-8B`).")

    token = oauth_token.token
    api = HfApi(token=token)
    logs: list[str] = []

    def emit(msg: str, result_md: str = "") -> tuple[str, str]:
        logs.append(msg)
        return "\n".join(logs), result_md

    try:
        user_info = api.whoami()
        username = user_info["name"]
    except Exception as exc:
        raise gr.Error(f"Failed to verify Hugging Face OAuth session: {exc}") from exc

    model_name = source_repo.split("/")[-1]
    target_repo = f"{username}/{model_name}-HG4"
    yield emit(f"[pre-flight] Authenticated as `{username}` -> target `{target_repo}`")

    with tempfile.TemporaryDirectory(prefix="hg4_space_") as tmp_root:
        work_dir = Path(tmp_root)
        cache_dir = work_dir / "hf_cache"
        raw_dir = work_dir / "raw"
        packed_dir = work_dir / "packed"
        raw_dir.mkdir(parents=True, exist_ok=True)
        packed_dir.mkdir(parents=True, exist_ok=True)

        # 1. Pre-flight check BEFORE downloading any shard bytes
        progress(0.02, desc="Pre-flight: checking config.json & safetensors metadata")
        try:
            cfg_file = hf_hub_download(
                repo_id=source_repo,
                filename="config.json",
                token=token,
                cache_dir=str(cache_dir),
            )
            cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
        except Exception as exc:
            raise gr.Error(f"Pre-flight failed: could not fetch `config.json` from `{source_repo}`: {exc}") from exc

        archs = cfg.get("architectures") or []
        if isinstance(archs, str):
            archs = [archs]
        arch = next((a for a in archs if a in SUPPORTED_ARCHITECTURES), None)
        if arch is None:
            raise gr.Error(
                f"Unsupported architecture {archs!r}. Supported: {', '.join(SUPPORTED_ARCHITECTURES)}"
            )

        try:
            st_meta = get_safetensors_metadata(source_repo, token=token)
        except Exception as exc:
            raise gr.Error(
                f"Pre-flight failed: `{source_repo}` does not expose valid safetensors metadata: {exc}"
            ) from exc

        shard_files = sorted(st_meta.files_metadata.keys())
        if not shard_files:
            raise gr.Error(f"Pre-flight failed: no `.safetensors` shards found in `{source_repo}`.")

        shard_sizes = {name: _estimate_shard_bytes(st_meta.files_metadata[name]) for name in shard_files}
        orig_total_bytes = sum(shard_sizes.values())
        max_shard_bytes = max(shard_sizes.values())
        total_params = sum((st_meta.parameter_count or {}).values())

        if orig_total_bytes > MAX_TOTAL_BYTES:
            raise gr.Error(
                f"Model too large ({orig_total_bytes / (1024**3):.1f} GiB > "
                f"{MAX_TOTAL_BYTES / (1024**3):.0f} GiB limit for this Space)."
            )
        if total_params > MAX_PARAM_COUNT:
            raise gr.Error(
                f"Model has {total_params / 1e9:.1f}B parameters (> {MAX_PARAM_COUNT / 1e9:.0f}B Space limit)."
            )

        disk_free = shutil.disk_usage(work_dir).free
        needed_headroom = max(256 * 1024**2, int(max_shard_bytes * 1.6))
        if disk_free < needed_headroom:
            raise gr.Error(
                f"Insufficient temporary disk space ({disk_free / (1024**3):.2f} GiB free, "
                f"need {needed_headroom / (1024**3):.2f} GiB for single-shard streaming)."
            )

        yield emit(
            f"[pre-flight] OK | arch={arch} | shards={len(shard_files)} | "
            f"params={total_params / 1e9:.2f}B | size={orig_total_bytes / (1024**3):.2f} GiB"
        )

        lib = load_hg4_packer()
        api.create_repo(repo_id=target_repo, repo_type="model", private=private_repo, exist_ok=True)

        t0 = time.perf_counter()
        sha256_all = hashlib.sha256()
        manifest_tensors: list[dict[str, Any]] = []
        all_commit_ops: list[CommitOperationAdd] = []
        hg_total_bytes = 0

        # 2. Anti-OOM 1-shard-at-a-time streaming pack + LFS pre-upload
        total_shards = len(shard_files)
        for idx, shard_name in enumerate(shard_files, start=1):
            progress((idx - 1) / total_shards, desc=f"Shard {idx}/{total_shards}: downloading {shard_name}")
            yield emit(f"[shard {idx}/{total_shards}] Downloading {shard_name} ...")

            local_shard = Path(
                hf_hub_download(
                    repo_id=source_repo,
                    filename=shard_name,
                    token=token,
                    local_dir=str(raw_dir),
                    cache_dir=str(cache_dir),
                )
            )

            shard_ops: list[CommitOperationAdd] = []
            shard_out_files: list[Path] = []

            progress((idx - 0.5) / total_shards, desc=f"Shard {idx}/{total_shards}: packing tensors")
            with safe_open(str(local_shard), framework="numpy") as sf:
                for key in sorted(sf.keys()):
                    arr = sf.get_tensor(key)
                    safe_name = key.replace("/", "_")
                    if arr.ndim == 2 and arr.shape[0] >= 16 and arr.shape[1] >= 128 and "embed" not in key.lower():
                        blob, tmeta = pack_tensor_hg4(lib, arr, name=key)
                        rel_path = f"weights/{safe_name}.hg4"
                        tmeta["file"] = rel_path
                        tmeta["quantized"] = True
                    else:
                        blob = arr.astype(np.float32, copy=False).tobytes()
                        rel_path = f"weights/{safe_name}.f32.hg4"
                        tmeta = {
                            "name": key,
                            "shape": list(arr.shape),
                            "file": rel_path,
                            "quantized": False,
                            "bytes": len(blob),
                        }

                    sha256_all.update(blob)
                    hg_total_bytes += len(blob)
                    out_file = packed_dir / f"{safe_name}.bin"
                    out_file.write_bytes(blob)
                    shard_out_files.append(out_file)
                    shard_ops.append(CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=out_file))
                    manifest_tensors.append(tmeta)

            progress((idx - 0.2) / total_shards, desc=f"Shard {idx}/{total_shards}: pre-uploading LFS")
            yield emit(f"[shard {idx}/{total_shards}] Pre-uploading {len(shard_ops)} packed tensors to LFS ...")
            api.preupload_lfs_files(repo_id=target_repo, additions=shard_ops, repo_type="model")
            all_commit_ops.extend(shard_ops)

            # Immediately delete raw shard, cache blobs, and local packed files
            if local_shard.exists():
                local_shard.unlink(missing_ok=True)
            shutil.rmtree(cache_dir, ignore_errors=True)
            cache_dir.mkdir(parents=True, exist_ok=True)
            for p in shard_out_files:
                p.unlink(missing_ok=True)

            yield emit(f"[shard {idx}/{total_shards}] Done & cleaned up local disk.")

        # 3. Auxiliary files, manifest, model card, and single atomic commit
        progress(0.95, desc="Finalizing manifest & creating atomic commit")
        for aux_name in AUX_FILES:
            try:
                aux_path = hf_hub_download(
                    repo_id=source_repo,
                    filename=aux_name,
                    token=token,
                    cache_dir=str(cache_dir),
                )
                all_commit_ops.append(
                    CommitOperationAdd(path_in_repo=aux_name, path_or_fileobj=Path(aux_path).read_bytes())
                )
            except Exception:
                pass

        sha256_hex = sha256_all.hexdigest()
        q_count = sum(1 for t in manifest_tensors if t.get("quantized"))
        p_count = len(manifest_tensors) - q_count

        manifest = {
            "format": "hg4-16r",
            "source_repo": source_repo,
            "architecture": arch,
            "bits": 4,
            "deterministic_seed": f"0x{HG4_SEED:08x}",
            "sha256": sha256_hex,
            "quantized_tensors": q_count,
            "passthrough_tensors": p_count,
            "orig_total_bytes": orig_total_bytes,
            "hg_total_bytes": hg_total_bytes,
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "tensors": manifest_tensors,
        }
        all_commit_ops.append(
            CommitOperationAdd(
                path_in_repo="hg4_manifest.json",
                path_or_fileobj=json.dumps(manifest, indent=2).encode("utf-8"),
            )
        )

        readme_md = _build_model_card(
            source_repo=source_repo,
            target_repo=target_repo,
            arch=arch,
            quantized_count=q_count,
            passthrough_count=p_count,
            orig_bytes=orig_total_bytes,
            hg_bytes=hg_total_bytes,
            sha256_hex=sha256_hex,
        )
        all_commit_ops.append(
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_md.encode("utf-8"))
        )

        api.create_commit(
            repo_id=target_repo,
            operations=all_commit_ops,
            commit_message=f"Convert {source_repo} to HG4-16R (sha256: {sha256_hex[:12]})",
            repo_type="model",
        )

        progress(1.0, desc="Complete!")
        repo_url = f"https://huggingface.co/{target_repo}"
        result_md = (
            f"### Conversion Complete\n"
            f"- **Repository:** [{target_repo}]({repo_url})\n"
            f"- **Deterministic SHA-256:** `{sha256_hex}`\n"
            f"- **Serve command:**\n"
            f"```bash\nhg4 serve {target_repo} --port 8080\n```"
        )
        yield emit(f"[done] Atomic commit succeeded in {manifest['wall_seconds']}s -> {repo_url}", result_md)


with gr.Blocks(title="HG4 My Repo") as demo:
    gr.Markdown(
        "# HG4 My Repo — 1-Click Zero-Server HG4-16R Converter\n"
        "Sign in with your Hugging Face account, enter a supported model repo, and stream-convert it "
        "directly to `<your-username>/<model>-HG4` without touching local disk or GPU.\n\n"
        "Powered by [hg4-engine](https://github.com/santhoshsathish94/hg4-engine)."
    )
    with gr.Row():
        login_btn = gr.LoginButton()
    with gr.Row():
        source_input = gr.Textbox(
            label="Source Hugging Face Model Repo",
            placeholder="e.g. Qwen/Qwen3-8B or meta-llama/Llama-3.1-8B-Instruct",
        )
        private_toggle = gr.Checkbox(label="Private output repository", value=False)
    convert_btn = gr.Button("Convert to HG4-16R", variant="primary")
    log_box = gr.Textbox(label="Live Conversion Log", lines=14, interactive=False)
    result_box = gr.Markdown()

    convert_btn.click(
        fn=convert_model,
        inputs=[source_input, private_toggle],
        outputs=[log_box, result_box],
    )

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
