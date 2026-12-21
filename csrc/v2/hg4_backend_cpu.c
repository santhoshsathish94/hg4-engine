#define _POSIX_C_SOURCE 200809L
#include "hg4_backend.h"
#include "hg4_format.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const float HG4_LUT16_NORM[16] = {
    -127.0f / 127.0f, -96.0f / 127.0f, -75.0f / 127.0f, -58.0f / 127.0f,
     -44.0f / 127.0f, -31.0f / 127.0f, -18.0f / 127.0f,  -6.0f / 127.0f,
       6.0f / 127.0f,  18.0f / 127.0f,  31.0f / 127.0f,  44.0f / 127.0f,
      58.0f / 127.0f,  75.0f / 127.0f,  96.0f / 127.0f, 127.0f / 127.0f
};

typedef struct {
    int dev;
} hg4_cpu_ctx_t;

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t out = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static inline float read_weight_elem(const void *base, size_t idx, uint32_t dtype) {
    if (dtype == HG4_DTYPE_RAW0_F16) {
        return fp16_to_f32(((const uint16_t *)base)[idx]);
    } else if (dtype == HG4_DTYPE_RAW0_BF16) {
        return bf16_to_f32(((const uint16_t *)base)[idx]);
    }
    return ((const float *)base)[idx];
}

static inline void fwht16_norm(float x[16]) {
    for (int i = 0; i < 16; i += 2) {
        float a = x[i], b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
    }
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float a = x[i + j], b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            float a = x[i + j], b = x[i + j + 4];
            x[i + j] = a + b;
            x[i + j + 4] = a - b;
        }
    }
    for (int j = 0; j < 8; ++j) {
        float a = x[j], b = x[j + 8];
        x[j]     = (a + b) * 0.25f;
        x[j + 8] = (a - b) * 0.25f;
    }
}

static void *cpu_alloc_buf(void *ctx, size_t bytes, size_t align, int host_pinned) {
    (void)ctx;
    (void)host_pinned;
    if (bytes == 0) bytes = 1;
    if (align < sizeof(void *)) align = sizeof(void *);
    /* aligned_alloc requires size to be a multiple of alignment */
    size_t padded = (bytes + align - 1) & ~(align - 1);
    void *ptr = aligned_alloc(align, padded);
    if (ptr) memset(ptr, 0, padded);
    return ptr;
}

static void cpu_free_buf(void *ctx, void *buf) {
    (void)ctx;
    free(buf);
}

static int cpu_copy_async(void *ctx, void *dst, const void *src, size_t n, hg4_cpy_t kind, int stream) {
    (void)ctx;
    (void)kind;
    (void)stream;
    if (!dst || !src) return -1;
    if (n > 0 && dst != src) memcpy(dst, src, n);
    return 0;
}

static bool cpu_supports_op(void *ctx, const hg4_op_desc_t *op) {
    (void)ctx;
    if (!op) return false;
    switch (op->op) {
        case HG4_OP_EMBED:
        case HG4_OP_RMSNORM:
        case HG4_OP_MATMUL_RAW:
        case HG4_OP_MATMUL_HG4R:
        case HG4_OP_ROPE:
        case HG4_OP_ATTN_PAGED:
        case HG4_OP_SWIGLU:
        case HG4_OP_ADD:
        case HG4_OP_MOE_ROUTE:
        case HG4_OP_MOE_FFN:
        case HG4_OP_CONV1D_CAUSAL:
        case HG4_OP_GDN_STEP:
        case HG4_OP_GET_ROWS:
        case HG4_OP_COPY:
            return true;
        default:
            return false;
    }
}

static int cpu_op_embed(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const int32_t *tok = (const int32_t *)op->src[0];
    const void *table = op->src[1];
    int64_t D = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t V = op->ne[2];
    if (!dst || !tok || !table || D <= 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M * D > 4096)
#endif
    for (int64_t m = 0; m < M; ++m) {
        int32_t id = tok[m];
        if (id < 0 || (V > 0 && id >= V)) {
            memset(dst + m * D, 0, (size_t)D * sizeof(float));
        } else {
            size_t base = (size_t)id * (size_t)D;
            for (int64_t d = 0; d < D; ++d) {
                dst[m * D + d] = read_weight_elem(table, base + (size_t)d, op->dtype);
            }
        }
    }
    return 0;
}

static int cpu_op_rmsnorm(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *x = (const float *)op->src[0];
    const float *w = (const float *)op->src[1];
    int64_t D = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    float eps = op->fp[0] > 0.0f ? op->fp[0] : 1e-6f;
    if (!dst || !x || D <= 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M * D > 4096)
#endif
    for (int64_t m = 0; m < M; ++m) {
        const float *xr = x + m * D;
        float *yr = dst + m * D;
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            double v = (double)xr[d];
            ss += v * v;
        }
        float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
        if (w) {
            for (int64_t d = 0; d < D; ++d) yr[d] = xr[d] * inv * w[d];
        } else {
            for (int64_t d = 0; d < D; ++d) yr[d] = xr[d] * inv;
        }
    }
    return 0;
}

static int cpu_op_matmul_raw(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *x = (const float *)op->src[0];
    const void *w = op->src[1];
    const float *bias = (const float *)op->src[2];
    int64_t N = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t K = op->ne[2];
    if (!dst || !x || !w || N <= 0 || K <= 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M * N * K > 16384)
#endif
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const float *xr = x + m * K;
            size_t w_base = (size_t)n * (size_t)K;
            float acc = bias ? bias[n] : 0.0f;
            if (op->dtype == HG4_DTYPE_RAW0_F32) {
                const float *wr = (const float *)w + w_base;
                for (int64_t k = 0; k < K; ++k) acc += xr[k] * wr[k];
            } else {
                for (int64_t k = 0; k < K; ++k) {
                    acc += xr[k] * read_weight_elem(w, w_base + (size_t)k, op->dtype);
                }
            }
            dst[m * N + n] = acc;
        }
    }
    return 0;
}

static int cpu_op_matmul_hg4r(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *x = (const float *)op->src[0];
    const uint8_t *w = (const uint8_t *)op->src[1];
    const float *bias = (const float *)op->src[2];
    int64_t N = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t K = op->ne[2];
    if (!dst || !x || !w || N <= 0 || K <= 0 || (K % 16) != 0) return -1;

    int64_t n_blk = K / 16;
    size_t row_bytes = (size_t)n_blk * 10u; /* 2B fp16 scale + 8B packed nibbles */

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M * N * K > 16384)
#endif
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const float *xr = x + m * K;
            const uint8_t *wr = w + (size_t)n * row_bytes;
            float acc = bias ? bias[n] : 0.0f;
            for (int64_t b = 0; b < n_blk; ++b) {
                float x_rot[16];
                memcpy(x_rot, xr + b * 16, 16 * sizeof(float));
                fwht16_norm(x_rot);

                const uint8_t *blk = wr + (size_t)b * 10u;
                uint16_t s16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float scale = fp16_to_f32(s16);
                float dot = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = blk[2 + j];
                    dot += x_rot[2 * j]     * HG4_LUT16_NORM[byte & 0x0Fu];
                    dot += x_rot[2 * j + 1] * HG4_LUT16_NORM[(byte >> 4) & 0x0Fu];
                }
                acc += dot * scale;
            }
            dst[m * N + n] = acc;
        }
    }
    return 0;
}

static int cpu_op_rope(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *src = (const float *)op->src[0];
    const int32_t *pos = (const int32_t *)op->src[1];
    int64_t head_dim = op->ne[0];
    int64_t n_head = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t M = op->ne[2] > 0 ? op->ne[2] : 1;
    float theta = op->fp[0] > 0.0f ? op->fp[0] : 10000.0f;
    int32_t rot_dim = op->ip[0] > 0 ? op->ip[0] : (int32_t)head_dim;
    int32_t neox = op->ip[1];
    if (!dst || !src || !pos || head_dim <= 0 || rot_dim > head_dim) return -1;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M * n_head > 64)
#endif
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t h = 0; h < n_head; ++h) {
            int32_t p = pos[m];
            const float *xh = src + (m * n_head + h) * head_dim;
            float *yh = dst + (m * n_head + h) * head_dim;
            int32_t half = rot_dim / 2;
            for (int32_t i = 0; i < half; ++i) {
                float freq = powf(theta, -((float)(2 * i) / (float)rot_dim));
                float angle = (float)p * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                if (neox) {
                    float x0 = xh[i];
                    float x1 = xh[i + half];
                    yh[i]        = x0 * c - x1 * s;
                    yh[i + half] = x0 * s + x1 * c;
                } else {
                    float x0 = xh[2 * i];
                    float x1 = xh[2 * i + 1];
                    yh[2 * i]     = x0 * c - x1 * s;
                    yh[2 * i + 1] = x0 * s + x1 * c;
                }
            }
            for (int64_t d = rot_dim; d < head_dim; ++d) {
                yh[d] = xh[d];
            }
        }
    }
    return 0;
}

typedef struct {
    const int32_t  *q_pos;
    const uint64_t *q_seq;
    const int32_t  *cell_pos;
    const uint64_t *cell_seq;
    int32_t         n_cells;
} hg4_slot_attn_meta_t;

static int cpu_op_attn_paged(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *q = (const float *)op->src[0];
    const float *k_cache = (const float *)op->src[1];
    const float *v_cache = (const float *)op->src[2];
    const int32_t *q_pos = (op->ip[3] == 2) ? NULL : (const int32_t *)op->src[3];
    const hg4_slot_attn_meta_t *smeta = (op->ip[3] == 2) ? (const hg4_slot_attn_meta_t *)op->src[3] : NULL;
    int64_t head_dim = op->ne[0];
    int64_t n_head = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t n_head_kv = op->ne[2] > 0 ? op->ne[2] : n_head;
    int64_t M = op->ne[3] > 0 ? op->ne[3] : 1;
    int32_t kv_len = op->ip[0];
    int32_t q_pos_offset = op->ip[1];
    float scale = op->fp[0] > 0.0f ? op->fp[0] : (1.0f / sqrtf((float)head_dim));
    if (!dst || !q || !k_cache || !v_cache || head_dim <= 0 || kv_len <= 0) return -1;
    if (n_head % n_head_kv != 0) return -1;
    int64_t gqa_group = n_head / n_head_kv;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (M * n_head > 16)
#endif
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t h = 0; h < n_head; ++h) {
            int64_t h_kv = h / gqa_group;
            const float *qh = q + (m * n_head + h) * head_dim;
            float *oh = dst + (m * n_head + h) * head_dim;
            int32_t cur_pos = smeta ? smeta->q_pos[m] : (q_pos ? q_pos[m] : (q_pos_offset + (int32_t)m));
            uint64_t cur_seq = smeta ? smeta->q_seq[m] : 0ULL;

            for (int64_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;

            float max_score = -INFINITY;
            float sum_exp = 0.0f;
            int32_t t_end = (op->ip[3] == 1)
                                ? ((cur_pos + 1 < kv_len) ? (cur_pos + 1) : kv_len)
                                : ((smeta && smeta->n_cells > 0 && smeta->n_cells < kv_len) ? smeta->n_cells : kv_len);
            for (int32_t t = 0; t < t_end; ++t) {
                if (smeta) {
                    if ((smeta->cell_seq[t] & cur_seq) == 0ULL) continue;
                    if (smeta->cell_pos[t] < 0 || smeta->cell_pos[t] > cur_pos) continue;
                } else {
                    if (t > cur_pos) continue;
                }
                const float *kh = k_cache + ((int64_t)t * n_head_kv + h_kv) * head_dim;
                const float *vh = v_cache + ((int64_t)t * n_head_kv + h_kv) * head_dim;
                float score = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) score += qh[d] * kh[d];
                score *= scale;

                if (score > max_score) {
                    float alpha = isfinite(max_score) ? expf(max_score - score) : 0.0f;
                    sum_exp = sum_exp * alpha + 1.0f;
                    for (int64_t d = 0; d < head_dim; ++d) oh[d] = oh[d] * alpha + vh[d];
                    max_score = score;
                } else {
                    float w = expf(score - max_score);
                    sum_exp += w;
                    for (int64_t d = 0; d < head_dim; ++d) oh[d] += w * vh[d];
                }
            }
            if (sum_exp > 0.0f) {
                float inv = 1.0f / sum_exp;
                for (int64_t d = 0; d < head_dim; ++d) oh[d] *= inv;
            }
        }
    }
    return 0;
}

static int cpu_op_swiglu(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *gate = (const float *)op->src[0];
    const float *up = (const float *)op->src[1];
    int64_t D = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    if (!dst || !gate || D <= 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M * D > 4096)
#endif
    for (int64_t m = 0; m < M; ++m) {
        const float *gr = up ? (gate + m * D) : (gate + m * (2 * D));
        const float *ur = up ? (up + m * D)   : (gate + m * (2 * D) + D);
        float *yr = dst + m * D;
        for (int64_t d = 0; d < D; ++d) {
            float g = gr[d];
            float silu = g / (1.0f + expf(-g));
            yr[d] = silu * ur[d];
        }
    }
    return 0;
}

static int cpu_op_add(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *a = (const float *)op->src[0];
    const float *b = (const float *)op->src[1];
    int64_t n = op->ne[0] * (op->ne[1] > 0 ? op->ne[1] : 1);
    if (!dst || !a || !b || n <= 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 8192)
#endif
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
    return 0;
}

static int cpu_op_get_rows(const hg4_op_desc_t *op) {
    return cpu_op_embed(op);
}

static int cpu_op_copy(const hg4_op_desc_t *op) {
    void *dst = op->dst;
    const void *src = op->src[0];
    if (!dst || !src) return -1;
    if (op->ip[3] == 2) {
        const float *logits = (const float *)src;
        int32_t *out_idx = (int32_t *)dst;
        int64_t V = op->ne[0];
        int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
        for (int64_t m = 0; m < M; ++m) {
            const float *row = logits + m * V;
            int32_t best = 0;
            float bv = row[0];
            for (int64_t i = 1; i < V; ++i) if (row[i] > bv) { bv = row[i]; best = (int32_t)i; }
            out_idx[m] = best;
        }
        return 0;
    }
    if (op->ip[3] == 1 && op->src[1]) {
        float *cache = (float *)dst;
        const float *in = (const float *)src;
        const int32_t *pos = (const int32_t *)op->src[1];
        int64_t kv_dim = op->ne[0];
        int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
        int64_t kv_cells = op->ne[2] > 0 ? op->ne[2] : 1;
        for (int64_t m = 0; m < M; ++m) {
            int32_t p = pos[m];
            if (p >= 0 && (int64_t)p < kv_cells) {
                memcpy(cache + (int64_t)p * kv_dim, in + m * kv_dim, (size_t)kv_dim * sizeof(float));
            }
        }
        return 0;
    }
    size_t nbytes = 0;
    if (op->ip[0] > 0) {
        nbytes = (size_t)op->ip[0];
    } else {
        int64_t ne = op->ne[0] * (op->ne[1] > 0 ? op->ne[1] : 1);
        size_t esz = (op->dtype == HG4_DTYPE_RAW0_F16 || op->dtype == HG4_DTYPE_RAW0_BF16) ? 2u : 4u;
        nbytes = (size_t)ne * esz;
    }
    if (nbytes > 0 && dst != src) memcpy(dst, src, nbytes);
    return 0;
}

static int cpu_op_moe_route(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *logits = (const float *)op->src[0];
    int64_t top_k = op->ip[2] > 0 ? op->ip[2] : (op->ne[0] > 0 ? op->ne[0] : 1);
    int64_t M     = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t n_exp = op->ip[1] > 0 ? op->ip[1] : top_k;
    if (!dst || !logits || top_k <= 0 || n_exp <= 0) return -1;
    if (top_k > n_exp) top_k = n_exp;

    for (int64_t m = 0; m < M; ++m) {
        const float *row = logits + m * n_exp;
        int32_t *out_idx = (int32_t *)(dst + m * (2 * top_k));
        float   *out_w   = dst + m * (2 * top_k) + top_k;

        float maxv = row[0];
        for (int64_t e = 1; e < n_exp; ++e) if (row[e] > maxv) maxv = row[e];

        float sum_all = 0.0f;
        for (int64_t e = 0; e < n_exp; ++e) sum_all += expf(row[e] - maxv);
        float inv_all = sum_all > 0.0f ? (1.0f / sum_all) : (1.0f / (float)n_exp);

        /* Pick top_k experts */
        for (int64_t k = 0; k < top_k; ++k) {
            int64_t best_e = -1;
            float best_v = -INFINITY;
            for (int64_t e = 0; e < n_exp; ++e) {
                int used = 0;
                for (int64_t prev = 0; prev < k; ++prev) {
                    if (out_idx[prev] == (int32_t)e) { used = 1; break; }
                }
                if (!used && row[e] > best_v) { best_v = row[e]; best_e = e; }
            }
            out_idx[k] = (int32_t)(best_e >= 0 ? best_e : 0);
            out_w[k]   = expf(best_v - maxv) * inv_all;
        }
        float wsum = 0.0f;
        for (int64_t k = 0; k < top_k; ++k) wsum += out_w[k];
        if (wsum > 0.0f) {
            for (int64_t k = 0; k < top_k; ++k) out_w[k] /= wsum;
        }
    }
    return 0;
}

static int cpu_op_moe_ffn(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *x = (const float *)op->src[0];
    const float *route = (const float *)op->src[1];
    const float *w_up = (const float *)op->src[2];
    const float *w_dn = (const float *)op->src[3];
    int64_t D     = op->ne[0];
    int64_t M     = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t n_exp = op->ip[1] > 0 ? op->ip[1] : 1;
    int64_t top_k = op->ip[2] > 0 ? op->ip[2] : 1;
    int64_t F     = op->ip[3] > 0 ? op->ip[3] : D;
    if (!dst || !x || !route || D <= 0) return -1;

    if (!w_up || !w_dn) {
        memcpy(dst, x, (size_t)(M * D) * sizeof(float));
        return 0;
    }

    for (int64_t m = 0; m < M; ++m) {
        const float *xr = x + m * D;
        float *yr = dst + m * D;
        for (int64_t d = 0; d < D; ++d) yr[d] = 0.0f;

        const int32_t *idx = (const int32_t *)(route + m * (2 * top_k));
        const float   *wt  = route + m * (2 * top_k) + top_k;

        for (int64_t k = 0; k < top_k; ++k) {
            int64_t e = idx[k];
            if (e < 0 || e >= n_exp) continue;
            float we = wt[k];
            const float *eg = w_up + (size_t)e * (size_t)(2 * F * D);
            const float *eu = eg + (size_t)(F * D);
            const float *ed = w_dn + (size_t)e * (size_t)(D * F);

            float *h = (float *)malloc((size_t)F * sizeof(float));
            if (!h) return -1;
            for (int64_t f = 0; f < F; ++f) {
                float gv = 0.0f, uv = 0.0f;
                const float *egr = eg + (size_t)f * (size_t)D;
                const float *eur = eu + (size_t)f * (size_t)D;
                for (int64_t d = 0; d < D; ++d) {
                    gv += xr[d] * egr[d];
                    uv += xr[d] * eur[d];
                }
                h[f] = (gv / (1.0f + expf(-gv))) * uv;
            }
            for (int64_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                const float *edr = ed + (size_t)d * (size_t)F;
                for (int64_t f = 0; f < F; ++f) acc += h[f] * edr[f];
                yr[d] += we * acc;
            }
            free(h);
        }
    }
    return 0;
}

static int cpu_op_conv1d_causal(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *x = (const float *)op->src[0];
    const float *w = (const float *)op->src[1];
    float *state = (float *)(uintptr_t)op->src[2];
    int64_t D = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    int64_t K = op->ip[1] > 0 ? op->ip[1] : 4;
    if (!dst || !x || D <= 0) return -1;

    for (int64_t m = 0; m < M; ++m) {
        const float *xr = x + m * D;
        float *yr = dst + m * D;
        for (int64_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            if (state) {
                float *sd = state + d * K;
                for (int64_t k = 0; k < K - 1; ++k) sd[k] = sd[k + 1];
                sd[K - 1] = xr[d];
                for (int64_t k = 0; k < K; ++k) {
                    float wk = w ? w[d * K + k] : (k == K - 1 ? 1.0f : 0.0f);
                    acc += sd[k] * wk;
                }
            } else {
                acc = xr[d] * (w ? w[d * K + (K - 1)] : 1.0f);
            }
            yr[d] = acc / (1.0f + expf(-acc)); /* SiLU */
        }
    }
    return 0;
}

static int cpu_op_gdn_step(const hg4_op_desc_t *op) {
    float *dst = (float *)op->dst;
    const float *x = (const float *)op->src[0];
    const float *decay_w = (const float *)op->src[1];
    float *state = (float *)(uintptr_t)op->src[2];
    int64_t D = op->ne[0];
    int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
    if (!dst || !x || D <= 0) return -1;

    for (int64_t m = 0; m < M; ++m) {
        const float *xr = x + m * D;
        float *yr = dst + m * D;
        for (int64_t d = 0; d < D; ++d) {
            float alpha = decay_w ? (1.0f / (1.0f + expf(-decay_w[d]))) : 0.9f;
            float prev = state ? state[d] : 0.0f;
            float next = alpha * prev + (1.0f - alpha) * xr[d];
            if (state) state[d] = next;
            yr[d] = next;
        }
    }
    return 0;
}

static int cpu_dispatch_op(void *ctx, const hg4_op_desc_t *op, int stream) {
    (void)ctx;
    (void)stream;
    if (!op) return -1;
    switch (op->op) {
        case HG4_OP_EMBED:         return cpu_op_embed(op);
        case HG4_OP_RMSNORM:       return cpu_op_rmsnorm(op);
        case HG4_OP_MATMUL_RAW:    return cpu_op_matmul_raw(op);
        case HG4_OP_MATMUL_HG4R:   return cpu_op_matmul_hg4r(op);
        case HG4_OP_ROPE:          return cpu_op_rope(op);
        case HG4_OP_ATTN_PAGED:    return cpu_op_attn_paged(op);
        case HG4_OP_SWIGLU:        return cpu_op_swiglu(op);
        case HG4_OP_ADD:           return cpu_op_add(op);
        case HG4_OP_MOE_ROUTE:     return cpu_op_moe_route(op);
        case HG4_OP_MOE_FFN:       return cpu_op_moe_ffn(op);
        case HG4_OP_CONV1D_CAUSAL: return cpu_op_conv1d_causal(op);
        case HG4_OP_GDN_STEP:      return cpu_op_gdn_step(op);
        case HG4_OP_GET_ROWS:      return cpu_op_get_rows(op);
        case HG4_OP_COPY:          return cpu_op_copy(op);
        default:                   return -1;
    }
}

static int cpu_graph_exec(void *ctx, uint64_t key, const hg4_op_desc_t *ops, int n_ops, int stream) {
    (void)key;
    if (!ops || n_ops < 0) return -1;
    for (int i = 0; i < n_ops; ++i) {
        int rc = cpu_dispatch_op(ctx, &ops[i], stream);
        if (rc != 0) return rc;
    }
    return 0;
}

static int cpu_event_sync(void *ctx, int stream_wait, int stream_signal) {
    (void)ctx;
    (void)stream_wait;
    (void)stream_signal;
    return 0;
}

static void cpu_synchronize(void *ctx, int stream) {
    (void)ctx;
    (void)stream;
}

static const hg4_backend_i CPU_VTABLE = {
    .alloc_buf   = cpu_alloc_buf,
    .free_buf    = cpu_free_buf,
    .copy_async  = cpu_copy_async,
    .supports_op = cpu_supports_op,
    .dispatch_op = cpu_dispatch_op,
    .graph_exec  = cpu_graph_exec,
    .event_sync  = cpu_event_sync,
    .synchronize = cpu_synchronize,
};

int hg4_backend_cpu_init(int dev, hg4_backend_t *out) {
    if (!out) return -1;
    hg4_cpu_ctx_t *ctx = (hg4_cpu_ctx_t *)calloc(1, sizeof(hg4_cpu_ctx_t));
    if (!ctx) return -1;
    ctx->dev = dev;
    out->i = &CPU_VTABLE;
    out->ctx = ctx;
    out->dev = dev;
    out->name = "cpu";
    return 0;
}

void hg4_backend_cpu_free(hg4_backend_t *be) {
    if (!be) return;
    free(be->ctx);
    memset(be, 0, sizeof(*be));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak))
#endif
int hg4_backend_init(const char *kind, int dev, hg4_backend_t *out) {
    if (!kind || !out) return -1;
    if (strcmp(kind, "cpu") == 0) {
        return hg4_backend_cpu_init(dev, out);
    }
    return -1;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak))
#endif
void hg4_backend_free(hg4_backend_t *be) {
    if (!be) return;
    if (be->name && strcmp(be->name, "cpu") == 0) {
        hg4_backend_cpu_free(be);
    } else {
        free(be->ctx);
        memset(be, 0, sizeof(*be));
    }
}
