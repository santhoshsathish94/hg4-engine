#!/usr/bin/env python3
"""Pure Python HG4F v1 container writer (64B-aligned, zero external deps)."""

from __future__ import annotations

import argparse
import os
import struct
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union


HG4F_MAGIC = b"HG4F"
HG4F_VERSION = 1
HG4F_ALIGN = 64
HG4F_FLAG_SPLIT = 1 << 0
HG4F_FLAG_BIG_ENDIAN = 1 << 1


class KVType(IntEnum):
    U8 = 0
    I8 = 1
    U16 = 2
    I16 = 3
    U32 = 4
    I32 = 5
    U64 = 6
    I64 = 7
    F32 = 8
    F64 = 9
    BOOL = 10
    STR = 11
    ARR = 12


class DType(IntEnum):
    HG4R = 0
    HG2R = 1
    RAW0_F32 = 2
    RAW0_F16 = 3
    RAW0_BF16 = 4


class Place(IntEnum):
    GPU = 0
    HOST = 1


_SCALAR_FMT = {
    KVType.U8: "<B",
    KVType.I8: "<b",
    KVType.U16: "<H",
    KVType.I16: "<h",
    KVType.U32: "<I",
    KVType.I32: "<i",
    KVType.U64: "<Q",
    KVType.I64: "<q",
    KVType.F32: "<f",
    KVType.F64: "<d",
    KVType.BOOL: "<B",
}


def _align_up(x: int, align: int = HG4F_ALIGN) -> int:
    return (x + align - 1) & ~(align - 1)


def _encode_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _encode_kv_value(kv_type: KVType, value: Any, arr_type: Optional[KVType] = None) -> bytes:
    if kv_type in _SCALAR_FMT:
        v = (1 if value else 0) if kv_type == KVType.BOOL else value
        return struct.pack(_SCALAR_FMT[kv_type], v)
    if kv_type == KVType.STR:
        return _encode_str(str(value))
    if kv_type == KVType.ARR:
        if arr_type is None or arr_type == KVType.ARR:
            raise ValueError("ARR requires a non-ARR arr_type")
        items = list(value)
        parts = [struct.pack("<IQ", int(arr_type), len(items))]
        if arr_type == KVType.STR:
            for item in items:
                parts.append(_encode_str(str(item)))
        else:
            fmt = _SCALAR_FMT[arr_type]
            for item in items:
                v = (1 if item else 0) if arr_type == KVType.BOOL else item
                parts.append(struct.pack(fmt, v))
        return b"".join(parts)
    raise ValueError(f"Unsupported KVType: {kv_type}")


class HG4FWriter:
    """Pure Python HG4F v1 writer with 64-byte tensor alignment."""

    def __init__(self, alignment: int = HG4F_ALIGN) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a power of two, got {alignment}")
        self.alignment = alignment
        self._kvs: List[Tuple[str, KVType, Any, Optional[KVType]]] = []
        self._tensors: List[Tuple[str, Tuple[int, ...], DType, Place, bytes]] = []

    def add_kv(
        self,
        key: str,
        value: Any,
        kv_type: Optional[KVType] = None,
        arr_type: Optional[KVType] = None,
    ) -> None:
        if kv_type is None:
            if isinstance(value, bool):
                kv_type = KVType.BOOL
            elif isinstance(value, int):
                kv_type = KVType.U32 if 0 <= value <= 0xFFFFFFFF else KVType.I64
            elif isinstance(value, float):
                kv_type = KVType.F32
            elif isinstance(value, str):
                kv_type = KVType.STR
            elif isinstance(value, (list, tuple)):
                kv_type = KVType.ARR
                if arr_type is None:
                    if not value:
                        arr_type = KVType.U8
                    elif isinstance(value[0], str):
                        arr_type = KVType.STR
                    elif isinstance(value[0], bool):
                        arr_type = KVType.BOOL
                    elif isinstance(value[0], int):
                        arr_type = KVType.U32
                    elif isinstance(value[0], float):
                        arr_type = KVType.F32
                    else:
                        raise TypeError(f"Cannot infer arr_type for {type(value[0])}")
            else:
                raise TypeError(f"Cannot infer KVType for {type(value)}")
        self._kvs.append((key, kv_type, value, arr_type))

    def add_llama_metadata(
        self,
        *,
        arch: str = "llama",
        n_layer: int,
        n_embd: int,
        n_head: int,
        n_head_kv: int,
        n_ff: int,
        ctx_len: int,
        n_expert: int = 0,
        n_expert_used: int = 0,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        layer_types: Optional[Sequence[int]] = None,
    ) -> None:
        self.add_kv("general.architecture", arch, KVType.STR)
        self.add_kv(f"{arch}.block_count", n_layer, KVType.U32)
        self.add_kv(f"{arch}.embedding_length", n_embd, KVType.U32)
        self.add_kv(f"{arch}.attention.head_count", n_head, KVType.U32)
        self.add_kv(f"{arch}.attention.head_count_kv", n_head_kv, KVType.U32)
        self.add_kv(f"{arch}.feed_forward_length", n_ff, KVType.U32)
        self.add_kv(f"{arch}.context_length", ctx_len, KVType.U32)
        self.add_kv(f"{arch}.expert_count", n_expert, KVType.U32)
        self.add_kv(f"{arch}.expert_used_count", n_expert_used, KVType.U32)
        self.add_kv(f"{arch}.rope.freq_base", float(rope_theta), KVType.F32)
        self.add_kv(f"{arch}.attention.layer_norm_rms_epsilon", float(norm_eps), KVType.F32)
        if layer_types is not None:
            self.add_kv(f"{arch}.layer_types", list(layer_types), KVType.ARR, KVType.U8)

    def add_tensor(
        self,
        name: str,
        data: Union[bytes, bytearray, memoryview],
        shape: Sequence[int],
        dtype: DType,
        place: Place = Place.GPU,
    ) -> None:
        if not (1 <= len(shape) <= 4):
            raise ValueError(f"Tensor {name} must have 1..4 dims, got {len(shape)}")
        raw = bytes(data)
        self._tensors.append((name, tuple(int(d) for d in shape), DType(dtype), Place(place), raw))

    def _serialize_shard(
        self,
        kvs: List[Tuple[str, KVType, Any, Optional[KVType]]],
        tensors: List[Tuple[str, Tuple[int, ...], DType, Place, bytes]],
        flags: int,
    ) -> bytes:
        kv_bytes = bytearray()
        for key, kv_type, val, arr_type in kvs:
            kv_bytes += _encode_str(key)
            kv_bytes += struct.pack("<I", int(kv_type))
            kv_bytes += _encode_kv_value(kv_type, val, arr_type)

        # Compute exact tensor descriptor table size to determine aligned data_start
        tdesc_size = 0
        for name, _shape, _dtype, _place, _raw in tensors:
            name_b = name.encode("utf-8")
            # name(4 + len) + n_dims(4) + ne[4](32) + dtype(4) + place(4) + offset(8) + nbytes(8)
            tdesc_size += 4 + len(name_b) + 4 + 32 + 4 + 4 + 8 + 8

        header_size = 32
        meta_end = header_size + len(kv_bytes) + tdesc_size
        data_start = _align_up(meta_end, self.alignment)

        cur_offset = data_start
        tdesc_bytes = bytearray()
        payload_chunks: List[bytes] = []

        for name, shape, dtype, place, raw in tensors:
            cur_offset = _align_up(cur_offset, self.alignment)
            ne = list(shape) + [1] * (4 - len(shape))
            tdesc_bytes += _encode_str(name)
            tdesc_bytes += struct.pack(
                "<I4qIIQQ",
                len(shape),
                ne[0],
                ne[1],
                ne[2],
                ne[3],
                int(dtype),
                int(place),
                cur_offset,
                len(raw),
            )
            payload_chunks.append(raw)
            cur_offset += len(raw)

        total_size = _align_up(cur_offset, self.alignment)
        header = struct.pack(
            "<4sIIIQQ",
            HG4F_MAGIC,
            HG4F_VERSION,
            flags,
            self.alignment,
            len(kvs),
            len(tensors),
        )
        assert len(header) == 32

        out = bytearray(total_size)
        pos = 0
        out[pos : pos + 32] = header
        pos += 32
        out[pos : pos + len(kv_bytes)] = kv_bytes
        pos += len(kv_bytes)
        out[pos : pos + len(tdesc_bytes)] = tdesc_bytes
        pos += len(tdesc_bytes)

        # Write payloads at their exact 64B-aligned offsets
        off = data_start
        for raw in payload_chunks:
            off = _align_up(off, self.alignment)
            out[off : off + len(raw)] = raw
            off += len(raw)

        return bytes(out)

    def write(self, path: Union[str, os.PathLike]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = self._serialize_shard(self._kvs, self._tensors, flags=0)
        p.write_bytes(blob)
        return p

    def write_split(self, prefix_path: Union[str, os.PathLike], n_shards: int = 2) -> List[Path]:
        if n_shards < 2:
            raise ValueError("n_shards must be >= 2 for write_split")
        prefix = Path(prefix_path)
        prefix.parent.mkdir(parents=True, exist_ok=True)

        buckets: List[List[Tuple[str, Tuple[int, ...], DType, Place, bytes]]] = [[] for _ in range(n_shards)]
        for idx, tensor in enumerate(self._tensors):
            buckets[idx % n_shards].append(tensor)

        paths: List[Path] = []
        for s in range(n_shards):
            shard_path = Path(f"{prefix}-{s + 1:05d}-of-{n_shards:05d}.hg4")
            kvs = self._kvs if s == 0 else []
            blob = self._serialize_shard(kvs, buckets[s], flags=HG4F_FLAG_SPLIT)
            shard_path.write_bytes(blob)
            paths.append(shard_path)
        return paths


def _deterministic_bytes(seed: int, nbytes: int) -> bytes:
    return bytes(((i * 31 + seed * 17 + 7) & 0xFF) for i in range(nbytes))


def build_synthetic_tiny_llama(
    output_path: Union[str, os.PathLike],
    split_shards: int = 1,
) -> List[Path]:
    """Generate a synthetic 2-layer Llama HG4F v1 model for verification."""
    w = HG4FWriter(alignment=HG4F_ALIGN)
    w.add_llama_metadata(
        arch="llama",
        n_layer=2,
        n_embd=64,
        n_head=4,
        n_head_kv=2,
        n_ff=128,
        ctx_len=512,
        n_expert=0,
        n_expert_used=0,
        rope_theta=500000.0,
        norm_eps=1e-6,
        layer_types=[0, 0],
    )
    # Exercise all KV types
    w.add_kv("test.u8", 250, KVType.U8)
    w.add_kv("test.i8", -42, KVType.I8)
    w.add_kv("test.u16", 60000, KVType.U16)
    w.add_kv("test.i16", -12345, KVType.I16)
    w.add_kv("test.u32", 3000000000, KVType.U32)
    w.add_kv("test.i32", -123456789, KVType.I32)
    w.add_kv("test.u64", (1 << 50) + 7, KVType.U64)
    w.add_kv("test.i64", -(1 << 50) - 9, KVType.I64)
    w.add_kv("test.f32", 3.25, KVType.F32)
    w.add_kv("test.f64", 2.718281828459045, KVType.F64)
    w.add_kv("test.bool", True, KVType.BOOL)
    w.add_kv("test.str", "hg4f-v1-ok", KVType.STR)
    w.add_kv("test.arr_str", ["tok0", "tok1", "tok2"], KVType.ARR, KVType.STR)

    # Tensors: token_embd (HOST, RAW0_F16), 2 layers (HG4R / HG2R / RAW0_F32 / RAW0_BF16), output
    specs = [
        ("token_embd.weight", (32, 64), DType.RAW0_F16, Place.HOST, 32 * 64 * 2),
        ("blk.0.attn_norm.weight", (64,), DType.RAW0_F32, Place.GPU, 64 * 4),
        ("blk.0.attn_q.weight", (64, 64), DType.HG4R, Place.GPU, (64 * 64) // 2 + 64),
        ("blk.0.attn_k.weight", (32, 64), DType.HG2R, Place.GPU, (32 * 64) // 4 + 32),
        ("blk.0.ffn_gate.weight", (128, 64), DType.HG4R, Place.GPU, (128 * 64) // 2 + 128),
        ("blk.1.attn_norm.weight", (64,), DType.RAW0_BF16, Place.GPU, 64 * 2),
        ("blk.1.attn_q.weight", (64, 64), DType.HG4R, Place.GPU, (64 * 64) // 2 + 64),
        ("blk.1.attn_k.weight", (32, 64), DType.HG2R, Place.GPU, (32 * 64) // 4 + 32),
        ("blk.1.ffn_down.weight", (64, 128), DType.HG4R, Place.GPU, (64 * 128) // 2 + 64),
        ("output_norm.weight", (64,), DType.RAW0_F32, Place.GPU, 64 * 4),
        ("output.weight", (32, 64), DType.RAW0_F16, Place.GPU, 32 * 64 * 2),
    ]
    for idx, (name, shape, dtype, place, nbytes) in enumerate(specs):
        w.add_tensor(name, _deterministic_bytes(idx + 1, nbytes), shape, dtype, place)

    if split_shards > 1:
        return w.write_split(output_path, n_shards=split_shards)
    return [w.write(output_path)]


def main() -> None:
    parser = argparse.ArgumentParser(description="HG4F v1 container writer")
    parser.add_argument("--tiny-llama", action="store_true", help="Write synthetic 2-layer Llama tiny.hg4")
    parser.add_argument("-o", "--output", required=True, help="Output .hg4 path (or prefix if --split-shards > 1)")
    parser.add_argument("--split-shards", type=int, default=1, help="Number of shards (default: 1)")
    args = parser.parse_args()

    if args.tiny_llama:
        paths = build_synthetic_tiny_llama(args.output, split_shards=args.split_shards)
        for p in paths:
            print(f"wrote {p} ({p.stat().st_size} bytes)")
    else:
        raise SystemExit("Specify --tiny-llama or import HG4FWriter from python")


if __name__ == "__main__":
    main()
