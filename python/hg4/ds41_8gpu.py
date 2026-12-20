#!/usr/bin/env python3
import argparse
import ctypes
import glob
import json
import math
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jinja2
import numpy as np
import sympy
import tokenizers
from tokenizers import Regex, normalizers

MODEL_DIR = Path('/workspace/ds41-hg4/model')
REF_DIR = Path('/workspace/ds41-hg4/ref_hf')
LIB_PATH = '/workspace/ds41-hg4/engine/libds41_8gpu.so'
MAX_SEQ_LEN = 2048

# FP8 E4M3 and E8M0 LUTs for Engram host-mmap lookup & wkv dequant
FP8_LUT = np.zeros(256, dtype=np.float32)
for _b in range(256):
    _s = -1.0 if (_b & 0x80) else 1.0
    _e = (_b >> 3) & 0x0F
    _m = _b & 0x07
    if _e == 15 and _m == 7:
        FP8_LUT[_b] = 0.0
    elif _e == 0:
        FP8_LUT[_b] = _s * (_m / 8.0) * (2.0 ** -6)
    else:
        FP8_LUT[_b] = _s * (1.0 + _m / 8.0) * (2.0 ** (_e - 7))

E8M0_LUT = (np.arange(256, dtype=np.uint32) << 23).view(np.float32).copy()
E8M0_LUT[255] = 0.0


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_f = ctypes.c_float
    c_sz = ctypes.c_size_t

    lib.ds41_init.argtypes = [c_i]
    lib.ds41_init.restype = c_i
    lib.ds41_alloc.argtypes = [c_i, c_sz]
    lib.ds41_alloc.restype = c_vp
    lib.ds41_free.argtypes = [c_i, c_vp]
    lib.ds41_h2d.argtypes = [c_i, c_vp, c_vp, c_sz]
    lib.ds41_h2d.restype = c_i
    lib.ds41_d2h.argtypes = [c_i, c_vp, c_vp, c_sz]
    lib.ds41_d2h.restype = c_i
    lib.ds41_p2p.argtypes = [c_i, c_vp, c_i, c_vp, c_sz]
    lib.ds41_p2p.restype = c_i
    lib.ds41_memset.argtypes = [c_i, c_vp, c_i, c_sz]
    lib.ds41_memset.restype = c_i
    lib.ds41_sync.argtypes = [c_i]
    lib.ds41_sync.restype = c_i

    lib.ds41_hg4_embed.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp]
    lib.ds41_hg4_embed.restype = c_i
    lib.ds41_hg_linear.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp, c_i, c_vp, c_i, c_i, c_vp, c_vp]
    lib.ds41_hg_linear.restype = c_i
    lib.ds41_hg2_moe.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp, c_vp, c_vp, c_i, c_i, c_f, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.ds41_hg2_moe.restype = c_i
    lib.ds41_moe_swiglu.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_f]
    lib.ds41_moe_swiglu.restype = c_i
    lib.ds41_moe_gate.argtypes = [c_i, c_vp, c_vp, c_i, c_i, c_i, c_f, c_vp, c_vp]
    lib.ds41_moe_gate.restype = c_i
    lib.ds41_rmsnorm.argtypes = [c_i, c_vp, c_vp, c_vp, c_i, c_i, c_f]
    lib.ds41_rmsnorm.restype = c_i
    lib.ds41_hc_expand.argtypes = [c_i, c_vp, c_vp, c_vp, c_i, c_i, c_i]
    lib.ds41_hc_expand.restype = c_i
    lib.ds41_hc_norm_sinkhorn.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_f, c_f]
    lib.ds41_hc_norm_sinkhorn.restype = c_i
    lib.ds41_hc_pre.argtypes = [c_i, c_vp, c_vp, c_vp, c_i, c_i, c_i]
    lib.ds41_hc_pre.restype = c_i
    lib.ds41_hc_post.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_i, c_i]
    lib.ds41_hc_post.restype = c_i
    lib.ds41_rope.argtypes = [c_i, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i]
    lib.ds41_rope.restype = c_i
    lib.ds41_compressor_pool2_prefill.argtypes = [c_i, c_vp, c_vp, c_vp, c_i, c_i]
    lib.ds41_compressor_pool2_prefill.restype = c_i
    lib.ds41_compressor_pool2_decode.argtypes = [c_i, c_vp, c_vp, c_vp, c_i]
    lib.ds41_compressor_pool2_decode.restype = c_i
    lib.ds41_indexer.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp, c_i, c_i, c_i, c_i, c_f, c_i, c_i, c_i, c_i, c_i, c_i]
    lib.ds41_indexer.restype = c_i
    lib.ds41_sparse_attn.argtypes = [c_i, c_vp, c_vp, c_i, c_vp, c_vp, c_vp, c_i, c_vp, c_i, c_vp, c_i, c_i, c_f]
    lib.ds41_sparse_attn.restype = c_i
    lib.ds41_engram_gate_add.argtypes = [c_i, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_f]
    lib.ds41_engram_gate_add.restype = c_i
    lib.ds41_dense_bf16_linear.argtypes = [c_i, c_vp, c_vp, c_vp, c_i, c_i, c_i]
    lib.ds41_dense_bf16_linear.restype = c_i
    lib.ds41_argmax.argtypes = [c_i, c_vp, c_i, c_vp]
    lib.ds41_argmax.restype = c_i
    return lib


def upload_np(lib, dev, arr: np.ndarray) -> int:
    arr = np.ascontiguousarray(arr)
    ptr = lib.ds41_alloc(dev, arr.nbytes)
    assert ptr, f'OOM allocating {arr.nbytes} bytes on GPU {dev}'
    rc = lib.ds41_h2d(dev, ptr, arr.ctypes.data, arr.nbytes)
    assert rc == 0
    return ptr


def build_manifest_index():
    idx = {}
    for p in sorted(glob.glob(str(MODEL_DIR / 'model-*.json'))):
        m = json.load(open(p))
        pack_path = str(MODEL_DIR / m['shard'].replace('.safetensors', '.hgpack'))
        for k, v in m['entries'].items():
            idx[k] = (pack_path, v)
    return idx


def load_tensor_to_gpu(lib, dev, index, name):
    pack_path, info = index[name]
    fmt = info['fmt']
    with open(pack_path, 'rb') as f:
        f.seek(info['offset'])
        buf = f.read(info['bytes'])
    mv = memoryview(buf)
    if fmt == 'RAW0':
        ptr = lib.ds41_alloc(dev, len(buf))
        assert ptr
        arr = np.frombuffer(buf, dtype=np.uint8)
        lib.ds41_h2d(dev, ptr, arr.ctypes.data, len(buf))
        return {'fmt': 'RAW0', 'ptr': ptr, 'shape': info['shape'], 'dtype': info['dtype']}
    elif fmt == 'HG4R':
        magic, R, K, r_pad, k_pad = struct.unpack_from('<4sIIII', mv, 0)
        assert magic == b'HG4R'
        pos = 20
        pd_bytes = k_pad * 4
        sc_bytes = (r_pad // 16) * (k_pad // 128) * 16 * 2
        pk_bytes = len(buf) - pos - pd_bytes - sc_bytes
        pd_arr = np.frombuffer(mv[pos:pos + pd_bytes], dtype=np.uint8)
        sc_arr = np.frombuffer(mv[pos + pd_bytes:pos + pd_bytes + sc_bytes], dtype=np.uint8)
        pk_arr = np.frombuffer(mv[pos + pd_bytes + sc_bytes:], dtype=np.uint8)
        return {
            'fmt': 'HG4R', 'R': R, 'K': K, 'r_pad': r_pad, 'k_pad': k_pad,
            'pd': upload_np(lib, dev, pd_arr),
            'sc': upload_np(lib, dev, sc_arr),
            'pk': upload_np(lib, dev, pk_arr),
        }
    elif fmt == 'HG2E':
        magic, n_exp, R, K, r_pad, k_pad = struct.unpack_from('<4sIIIII', mv, 0)
        assert magic == b'HG2E'
        pos = 24
        pd_bytes = k_pad * 4
        sc_bytes = n_exp * (r_pad // 16) * (k_pad // 128) * 16 * 2
        pd_arr = np.frombuffer(mv[pos:pos + pd_bytes], dtype=np.uint8)
        sc_arr = np.frombuffer(mv[pos + pd_bytes:pos + pd_bytes + sc_bytes], dtype=np.uint8)
        pk_arr = np.frombuffer(mv[pos + pd_bytes + sc_bytes:], dtype=np.uint8)
        return {
            'fmt': 'HG2E', 'n_exp': n_exp, 'R': R, 'K': K, 'r_pad': r_pad, 'k_pad': k_pad,
            'pd': upload_np(lib, dev, pd_arr),
            'sc': upload_np(lib, dev, sc_arr),
            'pk': upload_np(lib, dev, pk_arr),
        }
    raise ValueError(f'Unknown fmt {fmt}')


def precompute_rope(dim, seqlen, orig_len, base, factor, beta_fast, beta_slow):
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    if orig_len > 0:
        def corr_dim(rot):
            return dim * math.log(orig_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr_dim(beta_fast)), 0)
        high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    angles = np.outer(np.arange(seqlen, dtype=np.float32), freqs)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


class EngramHostState:
    def __init__(self, cfg, tok, lib):
        tc = cfg['text_config']
        self.layer_ids = tuple(tc['engram_layer_ids'])
        self.max_ngram = tc['engram_max_ngram_size']
        self.n_heads = tc['engram_n_heads']
        self.head_dim = tc['engram_head_dim']
        self.vocab_base = tc['engram_vocab_size']

        # Compressed token map
        sentinel = '\ue000'
        norm = normalizers.Sequence([
            normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
            normalizers.Lowercase(), normalizers.Replace(Regex(r'[ \t\r\n]+'), ' '),
            normalizers.Replace(Regex(r'^ $'), sentinel), normalizers.Strip(),
            normalizers.Replace(sentinel, ' '),
        ])
        key_to_new = {}
        n_tok = tok.get_vocab_size()
        tmap = np.zeros(n_tok, dtype=np.int64)
        for tid in range(n_tok):
            txt = tok.decode([tid], skip_special_tokens=False)
            if '\ufffd' in txt:
                key = tok.id_to_token(tid)
            else:
                nrm = norm.normalize_str(txt)
                key = nrm if nrm else txt
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            tmap[tid] = nid
        assert len(key_to_new) == tc['engram_compressed_vocab_size']
        self.token_map = tmap
        self.pad_id = int(tmap[tc['engram_pad_token_id']])

        # Primes
        primes = []
        seen = set()
        for _ in self.layer_ids:
            per_ng = []
            for _ in range(self.max_ngram - 1):
                szs, cur = [], self.vocab_base - 1
                for _ in range(self.n_heads):
                    cur += 1
                    while not sympy.isprime(cur) or cur in seen:
                        cur += 1
                    seen.add(cur)
                    szs.append(cur)
                per_ng.append(szs)
            primes.append(per_ng)
        self.primes = np.array(primes, dtype=np.int64)  # [2, 3, 8]
        flat = [[p for ng in lr for p in ng] for lr in primes]
        self.offsets = np.array([np.cumsum([0, *s[:-1]]) for s in flat], dtype=np.int64)  # [2, 24]

        # Multipliers
        max_long = np.iinfo(np.int64).max
        bound = max(1, (max_long // len(key_to_new)) // 2)
        mults = []
        for lid in self.layer_ids:
            rng = np.random.default_rng(10007 * lid)
            vals = rng.integers(0, bound, size=(self.max_ngram,), dtype=np.int64)
            mults.append(vals * 2 + 1)
        self.multipliers = np.stack(mults)  # [2, 4]
        self.cache = np.zeros(MAX_SEQ_LEN, dtype=np.int64)

        # Mmap model-00047 and model-00048
        self.tables = {}
        self.gpu_weights = {}
        files = {
            1: (MODEL_DIR / 'model-00047-of-00048.safetensors', 0),
            14: (MODEL_DIR / 'model-00048-of-00048.safetensors', 2),
        }
        for lid, (sf_path, dev) in files.items():
            f = open(sf_path, 'rb')
            hlen = struct.unpack('<Q', f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_off = 8 + hlen
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

            def get_np(name, dt):
                info = hdr[name]
                s, e = info['data_offsets']
                return np.frombuffer(mm, dtype=dt, count=(e - s) // np.dtype(dt).itemsize, offset=data_off + s).reshape(info['shape'])

            ew = get_np(f'layers.{lid}.engram.embed.weight', np.uint8)
            es = get_np(f'layers.{lid}.engram.embed.scale', np.uint8)
            qw = get_np(f'layers.{lid}.engram.q_weight', np.uint16)
            kw = get_np(f'layers.{lid}.engram.k_weight', np.uint16)
            wkv_w = get_np(f'layers.{lid}.engram.wkv.weight', np.uint8)
            wkv_s = get_np(f'layers.{lid}.engram.wkv.scale', np.uint8)

            # Dequant wkv [25600, 6144] -> BF16 uint16 on GPU
            R, K = wkv_w.shape
            wkv_f32 = (FP8_LUT[wkv_w].reshape(R // 32, 32, K // 32, 32) * E8M0_LUT[wkv_s][:, None, :, None]).reshape(R, K)
            wkv_bf16 = (wkv_f32.view(np.uint32) >> 16).astype(np.uint16)

            self.tables[lid] = (f, mm, ew, es)
            self.gpu_weights[lid] = {
                'dev': dev,
                'qw': upload_np(lib, dev, qw),
                'kw': upload_np(lib, dev, kw),
                'wkv': upload_np(lib, dev, wkv_bf16),
            }

    def compute_hashes(self, token_ids: np.ndarray, start_pos: int) -> np.ndarray:
        T = len(token_ids)
        comp = self.token_map[token_ids]
        self.cache[start_pos:start_pos + T] = comp
        pos = np.arange(start_pos, start_pos + T, dtype=np.int64)
        toks = []
        blocked = np.zeros(T, dtype=bool)
        for sh in range(self.max_ngram):
            src = self.cache[np.maximum(0, pos - sh)]
            blocked = blocked | (pos < sh)
            toks.append(np.where(blocked, self.pad_id, src))
        toks = np.stack(toks, axis=-1)  # [T, 4]
        prods = toks[:, None, :] * self.multipliers[None, :, :]  # [T, 2, 4]
        rolling = prods[:, :, 0]
        hashes = []
        for i in range(1, self.max_ngram):
            rolling = np.bitwise_xor(rolling, prods[:, :, i])
            hashes.append(rolling[:, :, None] % self.primes[None, :, i - 1])
        return np.concatenate(hashes, axis=-1) + self.offsets[None, :, :]  # [T, 2, 24]

    def lookup_f32(self, layer_idx: int, hashes: np.ndarray) -> np.ndarray:
        lid = self.layer_ids[layer_idx]
        _, _, ew, es = self.tables[lid]
        h_idx = hashes[:, layer_idx, :]  # [T, 24]
        T = h_idx.shape[0]
        w_rows = ew[h_idx]  # [T, 24, 256]
        s_rows = es[h_idx]  # [T, 24, 8]
        out = FP8_LUT[w_rows].reshape(T, 24, 8, 32) * E8M0_LUT[s_rows][:, :, :, None]
        return np.ascontiguousarray(out.reshape(T, 6144), dtype=np.float32)


def get_window_idxs_np(win: int, T: int, start_pos: int) -> np.ndarray:
    if start_pos == 0:
        end = np.arange(T)[:, None]
        idxs = np.maximum(0, end - win + 1) + np.arange(min(T, win))[None, :]
        idxs = np.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % win + 1
        idxs = np.concatenate([np.arange(oldest, win), np.arange(oldest)])[None, :]
        idxs = np.where(idxs > start_pos, -1, idxs)
    return np.ascontiguousarray(idxs, dtype=np.int32)


class DS41Engine:
    def __init__(self, cfg, n_layers_to_load=40, n_gpus=8):
        self.cfg = cfg
        self.tc = cfg['text_config']
        self.n_layers = n_layers_to_load
        self.n_gpus = n_gpus
        self.lib = load_lib()
        assert self.lib.ds41_init(n_gpus) == 0

        self.dim = self.tc['hidden_size']          # 5120
        self.inter_dim = self.tc['moe_intermediate_size']  # 2304
        self.n_heads = self.tc['num_attention_heads']      # 64
        self.head_dim = self.tc['head_dim']                # 512
        self.rope_dim = self.tc['qk_rope_head_dim']        # 64
        self.q_lora = self.tc['q_lora_rank']               # 1280
        self.o_lora = self.tc['o_lora_rank']               # 1024
        self.o_groups = self.tc['o_groups']                # 8
        self.win_sz = self.tc['sliding_window']            # 128
        self.hc_mult = self.tc['hc_mult']                  # 4
        self.hc_iters = self.tc['hc_sinkhorn_iters']       # 20
        self.hc_eps = self.tc['hc_eps']                    # 1e-6
        self.norm_eps = self.tc['rms_norm_eps']            # 1e-20
        self.n_exp = self.tc['n_routed_experts']           # 384
        self.topk_exp = self.tc['num_experts_per_tok']     # 6
        self.route_scale = self.tc['routed_scaling_factor']# 1.5
        self.swiglu_limit = self.tc['swiglu_limit']        # 10.0
        self.comp_ratios = self.tc['compress_ratios']
        self.kv_sources = set(self.tc['kv_source_layer_ids'])
        self.idx_sources = set(self.tc['index_source_layer_ids'])
        self.cand_src = self.tc['candidate_source_layer_id']
        self.idx_heads = self.tc['index_n_heads']          # 32
        self.idx_dim = self.tc['index_head_dim']           # 128
        self.idx_topk = self.tc['index_topk']              # 512
        self.cand_blks = self.tc['candidate_topk_blocks']  # 2048
        self.cand_bsz = self.tc['candidate_block_size']    # 8

        self.index = build_manifest_index()
        self.layers = [None] * n_layers_to_load
        self.gpu_ws = [None] * n_gpus

        # Precompute RoPE tables
        cos_base, sin_base = precompute_rope(self.rope_dim, MAX_SEQ_LEN, 0, self.tc['rope_theta'], 1.0, 32, 1)
        rs = self.tc['rope_scaling']
        cos_cmp, sin_cmp = precompute_rope(
            self.rope_dim, MAX_SEQ_LEN, rs['original_max_position_embeddings'],
            self.tc['compress_rope_theta'], rs['factor'], rs['beta_fast'], rs['beta_slow']
        )

        # Allocate per-GPU workspaces
        max_T = 256
        for dev in range(n_gpus):
            ws = {
                'cos_base': upload_np(self.lib, dev, cos_base),
                'sin_base': upload_np(self.lib, dev, sin_base),
                'cos_cmp': upload_np(self.lib, dev, cos_cmp),
                'sin_cmp': upload_np(self.lib, dev, sin_cmp),
                'h': self.lib.ds41_alloc(dev, max_T * 4 * 5120 * 4),
                'pre_mix': self.lib.ds41_alloc(dev, max_T * 4 * 4),
                'next_pre': self.lib.ds41_alloc(dev, max_T * 4 * 4),
                'post_mix': self.lib.ds41_alloc(dev, max_T * 4 * 4),
                'comb_mix': self.lib.ds41_alloc(dev, max_T * 16 * 4),
                'mixes': self.lib.ds41_alloc(dev, max_T * 24 * 4),
                'x_pre': self.lib.ds41_alloc(dev, max_T * 5120 * 4),
                'x_norm': self.lib.ds41_alloc(dev, max_T * 5120 * 4),
                'qr': self.lib.ds41_alloc(dev, max_T * 1280 * 4),
                'q': self.lib.ds41_alloc(dev, max_T * 64 * 512 * 4),
                'kv_tmp': self.lib.ds41_alloc(dev, max_T * 512 * 4),
                'attn_o': self.lib.ds41_alloc(dev, max_T * 64 * 512 * 4),
                'o_grp': self.lib.ds41_alloc(dev, max_T * 4096 * 4),
                'o_lora': self.lib.ds41_alloc(dev, max_T * 8192 * 4),
                'sub_out': self.lib.ds41_alloc(dev, max_T * 5120 * 4),
                'win_idxs': self.lib.ds41_alloc(dev, max_T * 128 * 4),
                'idx_q': self.lib.ds41_alloc(dev, max_T * 32 * 128 * 4),
                'idx_w': self.lib.ds41_alloc(dev, max_T * 32 * 4),
                'idx_sc': self.lib.ds41_alloc(dev, max_T * MAX_SEQ_LEN * 4),
                'comp_score': self.lib.ds41_alloc(dev, max_T * 512 * 4),
                'comp_lat': self.lib.ds41_alloc(dev, max_T * 512 * 4),
                'gate_logits': self.lib.ds41_alloc(dev, max_T * 384 * 4),
                'exp_idx': self.lib.ds41_alloc(dev, max_T * 6 * 4),
                'exp_w': self.lib.ds41_alloc(dev, max_T * 6 * 4),
                'sh_w1': self.lib.ds41_alloc(dev, max_T * 2304 * 4),
                'sh_w3': self.lib.ds41_alloc(dev, max_T * 2304 * 4),
                'sh_out': self.lib.ds41_alloc(dev, max_T * 5120 * 4),
                'moe_gate': self.lib.ds41_alloc(dev, max_T * 6 * 2304 * 4),
                'moe_up': self.lib.ds41_alloc(dev, max_T * 6 * 2304 * 4),
                'moe_out': self.lib.ds41_alloc(dev, max_T * 6 * 5120 * 4),
                'xq_buf': self.lib.ds41_alloc(dev, max_T * 6 * 20480),
                'xsc_buf': self.lib.ds41_alloc(dev, max_T * 6 * 160 * 4),
                # Shared across layers on this GPU
                'shared_comp_kv': self.lib.ds41_alloc(dev, MAX_SEQ_LEN * 512 * 4),
                'shared_idx_k': self.lib.ds41_alloc(dev, MAX_SEQ_LEN * 128 * 4),
                'shared_topk_idxs': self.lib.ds41_alloc(dev, max_T * 512 * 4),
                'shared_cands': self.lib.ds41_alloc(dev, max_T * MAX_SEQ_LEN),
                'engram_in': self.lib.ds41_alloc(dev, max_T * 6144 * 4),
                'engram_kv': self.lib.ds41_alloc(dev, max_T * 25600 * 4),
            }
            self.gpu_ws[dev] = ws

        # Load embed on GPU 0
        self.embed = load_tensor_to_gpu(self.lib, 0, self.index, 'embed.weight')
        self.d_toks = self.lib.ds41_alloc(0, max_T * 4)

        # Load layers in parallel across GPUs
        def load_layer(lid):
            dev = lid // 5 if n_gpus == 8 else 0
            p = f'layers.{lid}'
            d = {'dev': dev}
            names = [
                'hc_attn_base', 'hc_attn_fn', 'hc_attn_scale',
                'hc_ffn_base', 'hc_ffn_fn', 'hc_ffn_scale',
                'attn_norm.weight', 'ffn_norm.weight',
                'attn.attn_sink', 'attn.wq_a.weight', 'attn.q_norm.weight', 'attn.wq_b.weight',
                'attn.wkv.weight', 'attn.kv_norm.weight', 'attn.wo_a.weight', 'attn.wo_b.weight',
                'ffn.gate.weight', 'ffn.gate.bias',
                'ffn.shared_experts.w1.weight', 'ffn.shared_experts.w2.weight', 'ffn.shared_experts.w3.weight',
                'ffn.experts.w1.weight', 'ffn.experts.w2.weight', 'ffn.experts.w3.weight',
            ]
            if lid in self.kv_sources:
                names += ['attn.compressor.norm.weight', 'attn.compressor.wkv.weight']
                if self.comp_ratios[lid] > 1:
                    names += ['attn.compressor.wgate.weight']
            if lid in self.idx_sources:
                names += ['attn.indexer.wq_b.weight', 'attn.indexer.weights_proj.weight']
                if lid in self.kv_sources:
                    names += ['attn.indexer.wk.weight', 'attn.indexer.k_norm.weight']
            for n in names:
                d[n] = load_tensor_to_gpu(self.lib, dev, self.index, f'{p}.{n}')

            # Caches for this layer
            d['win_kv_cache'] = self.lib.ds41_alloc(dev, self.win_sz * 512 * 4)
            if lid in self.kv_sources:
                d['comp_kv_cache'] = self.lib.ds41_alloc(dev, MAX_SEQ_LEN * 512 * 4)
                d['idx_k_cache'] = self.lib.ds41_alloc(dev, MAX_SEQ_LEN * 128 * 4)
                if self.comp_ratios[lid] > 1:
                    d['comp_kv_st'] = self.lib.ds41_alloc(dev, 2 * 512 * 4)
                    d['comp_sc_st'] = self.lib.ds41_alloc(dev, 2 * 512 * 4)
            self.layers[lid] = d

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(load_layer, range(n_layers_to_load)))

        if n_layers_to_load == 40:
            last_dev = 7 if n_gpus == 8 else 0
            self.norm_w = load_tensor_to_gpu(self.lib, last_dev, self.index, 'norm.weight')
            self.head_w = load_tensor_to_gpu(self.lib, last_dev, self.index, 'head.weight')
            self.d_logits = self.lib.ds41_alloc(last_dev, 129280 * 4)
            self.d_argmax = self.lib.ds41_alloc(last_dev, 4)

    def hg_lin(self, dev, w, x_ptr, y_ptr, T, bias_ptr=0):
        ws = self.gpu_ws[dev]
        bits = 2 if w['fmt'] == 'HG2E' else 4
        rc = self.lib.ds41_hg_linear(
            dev, w['pk'], w['sc'], w['pd'], bias_ptr, 0,
            w['R'], w['r_pad'], w['K'], w['k_pad'], bits,
            x_ptr, 0, y_ptr, 0, T, ws['xq_buf'], ws['xsc_buf']
        )
        assert rc == 0

    def run_layer(self, lid: int, T: int, start_pos: int, engram_hashes=None, engram_host=None):
        L = self.layers[lid]
        dev = L['dev']
        ws = self.gpu_ws[dev]
        lib = self.lib
        ratio = self.comp_ratios[lid]

        # Engram at layer 1 or 14
        if engram_host is not None and lid in engram_host.layer_ids:
            e_idx = engram_host.layer_ids.index(lid)
            emb_f32 = engram_host.lookup_f32(e_idx, engram_hashes)
            lib.ds41_h2d(dev, ws['engram_in'], emb_f32.ctypes.data, emb_f32.nbytes)
            egw = engram_host.gpu_weights[lid]
            lib.ds41_dense_bf16_linear(dev, ws['engram_in'], egw['wkv'], ws['engram_kv'], T, 25600, 6144)
            lib.ds41_engram_gate_add(dev, ws['h'], ws['engram_kv'], egw['qw'], egw['kw'], T, 5120, self.norm_eps)

        # 1. hc_attn_mixes -> next_pre, post_mix, comb_mix
        self.hg_lin(dev, L['hc_attn_fn'], ws['h'], ws['mixes'], T)
        lib.ds41_hc_norm_sinkhorn(
            dev, ws['h'], ws['mixes'], L['hc_attn_scale']['ptr'], L['hc_attn_base']['ptr'],
            ws['next_pre'], ws['post_mix'], ws['comb_mix'], T, 20480, self.hc_iters, self.hc_eps, self.norm_eps
        )
        # Collapse h using OLD pre_mix -> x_pre, then norm -> x_norm
        lib.ds41_hc_pre(dev, ws['h'], ws['pre_mix'], ws['x_pre'], T, 5120, 4)
        lib.ds41_rmsnorm(dev, ws['x_pre'], L['attn_norm.weight']['ptr'], ws['x_norm'], T, 5120, self.norm_eps)

        # 2. Attention
        cos_p = ws['cos_cmp'] if ratio > 0 else ws['cos_base']
        sin_p = ws['sin_cmp'] if ratio > 0 else ws['sin_base']

        # Q: wq_a -> x_pre [T, 1280], q_norm -> qr [T, 1280], wq_b -> q [T, 64, 512], rope
        self.hg_lin(dev, L['attn.wq_a.weight'], ws['x_norm'], ws['x_pre'], T)
        lib.ds41_rmsnorm(dev, ws['x_pre'], L['attn.q_norm.weight']['ptr'], ws['qr'], T, 1280, self.norm_eps)
        self.hg_lin(dev, L['attn.wq_b.weight'], ws['qr'], ws['q'], T)
        lib.ds41_rope(dev, ws['q'], cos_p, sin_p, T, 64, 512, 64, start_pos, 1, 0)

        # Window KV: wkv -> kv_tmp [T, 512], kv_norm -> x_pre [T, 512], rope -> x_pre
        self.hg_lin(dev, L['attn.wkv.weight'], ws['x_norm'], ws['kv_tmp'], T)
        lib.ds41_rmsnorm(dev, ws['kv_tmp'], L['attn.kv_norm.weight']['ptr'], ws['x_pre'], T, 512, self.norm_eps)
        lib.ds41_rope(dev, ws['x_pre'], cos_p, sin_p, T, 1, 512, 64, start_pos, 1, 0)

        if start_pos == 0:
            if T <= 128:
                lib.ds41_p2p(dev, L['win_kv_cache'], dev, ws['x_pre'], T * 512 * 4)
            else:
                cutoff = T % 128
                tail = T - 128
                if 128 - cutoff > 0:
                    lib.ds41_p2p(dev, L['win_kv_cache'] + cutoff * 512 * 4, dev, ws['x_pre'] + tail * 512 * 4, (128 - cutoff) * 512 * 4)
                if cutoff > 0:
                    lib.ds41_p2p(dev, L['win_kv_cache'], dev, ws['x_pre'] + (T - cutoff) * 512 * 4, cutoff * 512 * 4)
            kv_win_ptr = ws['x_pre']
            W_len = T
        else:
            slot = start_pos % 128
            lib.ds41_p2p(dev, L['win_kv_cache'] + slot * 512 * 4, dev, ws['x_pre'], 512 * 4)
            kv_win_ptr = L['win_kv_cache']
            W_len = 128

        win_idxs_np = get_window_idxs_np(128, T, start_pos)
        W_topk = win_idxs_np.shape[1]
        lib.ds41_h2d(dev, ws['win_idxs'], win_idxs_np.ctypes.data, win_idxs_np.nbytes)

        # Compressed KV & Indexer (if ratio > 0)
        comp_kv_ptr = 0
        comp_idxs_ptr = 0
        C_topk = 0
        if ratio > 0:
            compress_len = (start_pos + T) // ratio
            lat_T = 0
            lat_ptr = 0
            if lid in self.kv_sources:
                if ratio == 1:
                    self.hg_lin(dev, L['attn.compressor.wkv.weight'], ws['x_norm'], ws['kv_tmp'], T)
                    lib.ds41_rmsnorm(dev, ws['kv_tmp'], L['attn.compressor.norm.weight']['ptr'], ws['comp_lat'], T, 512, self.norm_eps)
                    lat_T = T
                    lat_ptr = ws['comp_lat']
                else:
                    self.hg_lin(dev, L['attn.compressor.wkv.weight'], ws['x_norm'], ws['kv_tmp'], T)
                    self.hg_lin(dev, L['attn.compressor.wgate.weight'], ws['x_norm'], ws['comp_score'], T)
                    if start_pos == 0:
                        rem = T % 2
                        n_pairs = T // 2
                        if rem:
                            lib.ds41_p2p(dev, L['comp_kv_st'], dev, ws['kv_tmp'] + (T - 1) * 512 * 4, 512 * 4)
                            lib.ds41_p2p(dev, L['comp_sc_st'], dev, ws['comp_score'] + (T - 1) * 512 * 4, 512 * 4)
                        if n_pairs > 0:
                            lib.ds41_compressor_pool2_prefill(dev, ws['kv_tmp'], ws['comp_score'], ws['kv_tmp'], n_pairs, 512)
                            lib.ds41_rmsnorm(dev, ws['kv_tmp'], L['attn.compressor.norm.weight']['ptr'], ws['comp_lat'], n_pairs, 512, self.norm_eps)
                            lat_T = n_pairs
                            lat_ptr = ws['comp_lat']
                    else:
                        c_slot = start_pos % 2
                        lib.ds41_p2p(dev, L['comp_kv_st'] + c_slot * 512 * 4, dev, ws['kv_tmp'], 512 * 4)
                        lib.ds41_p2p(dev, L['comp_sc_st'] + c_slot * 512 * 4, dev, ws['comp_score'], 512 * 4)
                        if (start_pos + 1) % 2 == 0:
                            lib.ds41_compressor_pool2_decode(dev, L['comp_kv_st'], L['comp_sc_st'], ws['kv_tmp'], 512)
                            lib.ds41_rmsnorm(dev, ws['kv_tmp'], L['attn.compressor.norm.weight']['ptr'], ws['comp_lat'], 1, 512, self.norm_eps)
                            lat_T = 1
                            lat_ptr = ws['comp_lat']

                if lat_T > 0:
                    self.hg_lin(dev, L['attn.indexer.wk.weight'], lat_ptr, ws['kv_tmp'], lat_T)
                    lib.ds41_rmsnorm(dev, ws['kv_tmp'], L['attn.indexer.k_norm.weight']['ptr'], ws['kv_tmp'], lat_T, 128, self.norm_eps)
                    pos_off = 0 if start_pos == 0 else (start_pos + 1 - ratio)
                    lib.ds41_rope(dev, ws['kv_tmp'], cos_p, sin_p, lat_T, 1, 128, 64, pos_off, ratio, 0)
                    c_off = start_pos // ratio
                    lib.ds41_p2p(dev, L['idx_k_cache'] + c_off * 128 * 4, dev, ws['kv_tmp'], lat_T * 128 * 4)
                    if lid == 20 and self.n_gpus == 8:
                        for dst_d in (5, 6, 7):
                            lib.ds41_p2p(dst_d, self.gpu_ws[dst_d]['shared_idx_k'] + c_off * 128 * 4, dev, ws['kv_tmp'], lat_T * 128 * 4)
                lib.ds41_p2p(dev, ws['shared_idx_k'], dev, L['idx_k_cache'], compress_len * 128 * 4)

            if lid in self.idx_sources and compress_len > 0:
                self.hg_lin(dev, L['attn.indexer.wq_b.weight'], ws['qr'], ws['idx_q'], T)
                lib.ds41_rope(dev, ws['idx_q'], cos_p, sin_p, T, 32, 128, 64, start_pos, 1, 0)
                self.hg_lin(dev, L['attn.indexer.weights_proj.weight'], ws['x_norm'], ws['idx_w'], T)
                scale_w = (128.0 ** -0.5) * (32.0 ** -0.5)
                C_topk = min(self.idx_topk, compress_len)
                is_cand_src = 1 if lid == self.cand_src else 0
                use_cands = 1 if (0 <= self.cand_src < lid) else 0
                lib.ds41_indexer(
                    dev, ws['idx_q'], ws['shared_idx_k'], ws['idx_w'],
                    ws['idx_sc'], ws['shared_cands'], is_cand_src, use_cands,
                    ws['shared_topk_idxs'], T, compress_len, 32, 128, scale_w,
                    start_pos, ratio, C_topk, W_len, self.cand_bsz, self.cand_blks
                )
                if is_cand_src and self.n_gpus == 8:
                    for dst_d in (5, 6, 7):
                        lib.ds41_p2p(dst_d, self.gpu_ws[dst_d]['shared_cands'], dev, ws['shared_cands'], T * compress_len)
                if self.n_gpus == 8 and lid in (2, 8, 14, 24, 28, 32):
                    lib.ds41_p2p(dev + 1, self.gpu_ws[dev + 1]['shared_topk_idxs'], dev, ws['shared_topk_idxs'], T * C_topk * 4)

            if lid in self.kv_sources and lat_T > 0:
                pos_off = 0 if start_pos == 0 else (start_pos + 1 - ratio)
                lib.ds41_rope(dev, lat_ptr, cos_p, sin_p, lat_T, 1, 512, 64, pos_off, ratio, 0)
                c_off = start_pos // ratio
                lib.ds41_p2p(dev, L['comp_kv_cache'] + c_off * 512 * 4, dev, lat_ptr, lat_T * 512 * 4)
                lib.ds41_p2p(dev, ws['shared_comp_kv'] + c_off * 512 * 4, dev, lat_ptr, lat_T * 512 * 4)
                if self.n_gpus == 8:
                    if lid == 2:
                        lib.ds41_p2p(1, self.gpu_ws[1]['shared_comp_kv'] + c_off * 512 * 4, dev, lat_ptr, lat_T * 512 * 4)
                    elif lid == 8:
                        lib.ds41_p2p(2, self.gpu_ws[2]['shared_comp_kv'] + c_off * 512 * 4, dev, lat_ptr, lat_T * 512 * 4)
                    elif lid == 14:
                        lib.ds41_p2p(3, self.gpu_ws[3]['shared_comp_kv'] + c_off * 512 * 4, dev, lat_ptr, lat_T * 512 * 4)
                    elif lid == 20:
                        for dst_d in (5, 6, 7):
                            lib.ds41_p2p(dst_d, self.gpu_ws[dst_d]['shared_comp_kv'] + c_off * 512 * 4, dev, lat_ptr, lat_T * 512 * 4)

            if compress_len > 0:
                C_topk = min(self.idx_topk, compress_len)
                comp_kv_ptr = ws['shared_comp_kv']
                comp_idxs_ptr = ws['shared_topk_idxs']

        # Sparse attention
        lib.ds41_sparse_attn(
            dev, ws['q'], kv_win_ptr, W_len, comp_kv_ptr, L['attn.attn_sink']['ptr'],
            ws['win_idxs'], W_topk, comp_idxs_ptr, C_topk, ws['attn_o'], T, 64, 512.0 ** -0.5
        )
        lib.ds41_rope(dev, ws['attn_o'], cos_p, sin_p, T, 64, 512, 64, start_pos, 1, 1)

        # Grouped wo_a [8192, 4096] -> o_lora [T, 8192]
        wo_a = L['attn.wo_a.weight']
        nb_woa = 4096 // 128
        for g in range(8):
            pk_g = wo_a['pk'] + g * 64 * nb_woa * 1024
            sc_g = wo_a['sc'] + g * 64 * nb_woa * 16 * 2
            if T == 1:
                x_g = ws['attn_o'] + g * 4096 * 4
                y_g = ws['o_lora'] + g * 1024 * 4
            else:
                for ti in range(T):
                    lib.ds41_p2p(dev, ws['o_grp'] + ti * 4096 * 4, dev, ws['attn_o'] + (ti * 8 + g) * 4096 * 4, 4096 * 4)
                x_g = ws['o_grp']
                y_g = ws['qr']
            lib.ds41_hg_linear(
                dev, pk_g, sc_g, wo_a['pd'], 0, 0,
                1024, 1024, 4096, 4096, 4, x_g, 0, y_g, 0, T, ws['xq_buf'], ws['xsc_buf']
            )
            if T > 1:
                for ti in range(T):
                    lib.ds41_p2p(dev, ws['o_lora'] + (ti * 8 + g) * 1024 * 4, dev, y_g + ti * 1024 * 4, 1024 * 4)

        self.hg_lin(dev, L['attn.wo_b.weight'], ws['o_lora'], ws['sub_out'], T)
        lib.ds41_hc_post(dev, ws['sub_out'], ws['h'], ws['post_mix'], ws['comb_mix'], T, 5120)

        # 3. hc_ffn_mixes -> pre_mix (for next layer!), post_mix, comb_mix
        self.hg_lin(dev, L['hc_ffn_fn'], ws['h'], ws['mixes'], T)
        lib.ds41_hc_norm_sinkhorn(
            dev, ws['h'], ws['mixes'], L['hc_ffn_scale']['ptr'], L['hc_ffn_base']['ptr'],
            ws['pre_mix'], ws['post_mix'], ws['comb_mix'], T, 20480, self.hc_iters, self.hc_eps, self.norm_eps
        )
        lib.ds41_hc_pre(dev, ws['h'], ws['next_pre'], ws['x_pre'], T, 5120, 4)
        lib.ds41_rmsnorm(dev, ws['x_pre'], L['ffn_norm.weight']['ptr'], ws['x_norm'], T, 5120, self.norm_eps)

        # 4. MoE: Gate + Shared Expert + 6 Routed HG2 Experts
        self.hg_lin(dev, L['ffn.gate.weight'], ws['x_norm'], ws['gate_logits'], T)
        lib.ds41_moe_gate(dev, ws['gate_logits'], L['ffn.gate.bias']['ptr'], T, 384, 6, self.route_scale, ws['exp_idx'], ws['exp_w'])

        self.hg_lin(dev, L['ffn.shared_experts.w1.weight'], ws['x_norm'], ws['sh_w1'], T)
        self.hg_lin(dev, L['ffn.shared_experts.w3.weight'], ws['x_norm'], ws['sh_w3'], T)
        lib.ds41_moe_swiglu(dev, ws['sh_w1'], ws['sh_w3'], 0, ws['sh_w1'], T, 2304, self.swiglu_limit)
        self.hg_lin(dev, L['ffn.shared_experts.w2.weight'], ws['sh_w1'], ws['sh_out'], T)

        ew1, ew3, ew2 = L['ffn.experts.w1.weight'], L['ffn.experts.w3.weight'], L['ffn.experts.w2.weight']
        lib.ds41_hg2_moe(
            dev, ew1['pk'], ew1['sc'], ew1['pd'],
            ew3['pk'], ew3['sc'], ew3['pd'],
            ew2['pk'], ew2['sc'], ew2['pd'],
            2304, 5120, ws['x_norm'], ws['exp_idx'], ws['exp_w'], T, 6, self.swiglu_limit,
            ws['sh_out'], ws['sub_out'],
            ws['xq_buf'], ws['xsc_buf'], ws['moe_gate'], ws['moe_up'], ws['moe_out']
        )
        lib.ds41_hc_post(dev, ws['sub_out'], ws['h'], ws['post_mix'], ws['comb_mix'], T, 5120)

    def forward_tokens(self, token_ids: np.ndarray, start_pos: int, engram_host=None) -> int:
        T = len(token_ids)
        lib = self.lib
        engram_hashes = engram_host.compute_hashes(token_ids, start_pos) if engram_host is not None else None

        tok_arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        lib.ds41_h2d(0, self.d_toks, tok_arr.ctypes.data, tok_arr.nbytes)
        ws0 = self.gpu_ws[0]
        lib.ds41_hg4_embed(0, self.embed['pk'], self.embed['sc'], self.embed['pd'], self.d_toks, T, 5120, ws0['x_pre'])
        lib.ds41_hc_expand(0, ws0['x_pre'], ws0['h'], ws0['pre_mix'], T, 5120, 4)

        for lid in range(self.n_layers):
            dev = self.layers[lid]['dev']
            if lid > 0 and dev != self.layers[lid - 1]['dev']:
                prev_dev = self.layers[lid - 1]['dev']
                lib.ds41_sync(prev_dev)
                lib.ds41_p2p(dev, self.gpu_ws[dev]['h'], prev_dev, self.gpu_ws[prev_dev]['h'], T * 4 * 5120 * 4)
                lib.ds41_p2p(dev, self.gpu_ws[dev]['pre_mix'], prev_dev, self.gpu_ws[prev_dev]['pre_mix'], T * 4 * 4)
                lib.ds41_sync(dev)
            self.run_layer(lid, T, start_pos, engram_hashes, engram_host)

        last_dev = self.layers[-1]['dev']
        ws_last = self.gpu_ws[last_dev]
        if self.n_layers < 40:
            lib.ds41_sync(last_dev)
            out_h = np.empty((T, 4, 5120), dtype=np.float32)
            lib.ds41_d2h(last_dev, out_h.ctypes.data, ws_last['h'], out_h.nbytes)
            return out_h

        lib.ds41_hc_pre(last_dev, ws_last['h'], ws_last['pre_mix'], ws_last['x_pre'], T, 5120, 4)
        lib.ds41_rmsnorm(last_dev, ws_last['x_pre'], self.norm_w['ptr'], ws_last['x_norm'], T, 5120, self.norm_eps)
        last_tok_ptr = ws_last['x_norm'] + (T - 1) * 5120 * 4
        self.hg_lin(last_dev, self.head_w, last_tok_ptr, self.d_logits, 1)
        lib.ds41_argmax(last_dev, self.d_logits, 129280, self.d_argmax)
        next_tok = np.zeros(1, dtype=np.int32)
        lib.ds41_d2h(last_dev, next_tok.ctypes.data, self.d_argmax, 4)
        return int(next_tok[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n1', action='store_true', help='Run Turtle Cycle N=1 Layer 0 proof on GPU 0')
    ap.add_argument('--max-new-tokens', type=int, default=48)
    args = ap.parse_args()

    cfg = json.load(open(REF_DIR / 'config.json'))
    if args.n1:
        t0 = time.perf_counter()
        eng = DS41Engine(cfg, n_layers_to_load=1, n_gpus=1)
        t_load = time.perf_counter() - t0
        out_h = eng.forward_tokens(np.array([0], dtype=np.int32), 0)
        finite = bool(np.all(np.isfinite(out_h)))
        norm = float(np.linalg.norm(out_h))
        print(f'[N=1 Layer 0 Proof] load={t_load:.2f}s finite={finite} shape={out_h.shape} l2_norm={norm:.4f} std={float(np.std(out_h)):.6f}')
        assert finite and norm > 0.0
        return

    t0 = time.perf_counter()
    tok = tokenizers.Tokenizer.from_file(str(REF_DIR / 'tokenizer.json'))
    tc = json.load(open(REF_DIR / 'tokenizer_config.json'))
    tpl = jinja2.Environment().from_string((REF_DIR / 'chat_template.jinja').read_text())
    engram_host = EngramHostState(cfg, tok, load_lib())
    eng = DS41Engine(cfg, n_layers_to_load=40, n_gpus=8)
    t_load = time.perf_counter() - t0
    print(f'[8x RTX 3090 Loaded 40 Layers + Host-mmap Engram] load_time={t_load:.2f}s')
    import subprocess
    print('[VRAM per GPU]')
    print(subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader'], text=True).strip())

    prompts = [
        'What is 17 * 23?',
        'Write a Python function to check if a number is prime.',
    ]
    eos_id = cfg['eos_token_id']
    for p_idx, prompt in enumerate(prompts):
        rendered = tpl.render(
            messages=[{'role': 'user', 'content': prompt}],
            add_generation_prompt=True,
            bos_token=tc.get('bos_token', ''),
            eos_token=tc.get('eos_token', ''),
        )
        in_ids = np.array(tok.encode(rendered, add_special_tokens=False).ids, dtype=np.int32)
        t_pre0 = time.perf_counter()
        next_id = eng.forward_tokens(in_ids, 0, engram_host=engram_host)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        gen_ids = [next_id]
        pos = len(in_ids)
        t_dec0 = time.perf_counter()
        for _ in range(args.max_new_tokens - 1):
            if next_id == eos_id:
                break
            next_id = eng.forward_tokens(np.array([next_id], dtype=np.int32), pos, engram_host=engram_host)
            gen_ids.append(next_id)
            pos += 1
        dec_s = time.perf_counter() - t_dec0
        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / dec_s if dec_s > 0 else 0.0
        text = tok.decode(gen_ids, skip_special_tokens=True)
        print(f'\n--- Prompt {p_idx+1}: {prompt!r} ---')
        print(f'prefill_toks={len(in_ids)} prefill_ms={prefill_ms:.1f}ms | decode_toks={n_dec} decode_s={dec_s:.2f}s ({tok_s:.2f} tok/s)')
        print(f'generated: {text!r}')


if __name__ == '__main__':
    main()
