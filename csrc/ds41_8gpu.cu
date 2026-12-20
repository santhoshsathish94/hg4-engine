#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_GPUS 8
#define CHK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        return -1; \
    } \
} while (0)

static cudaStream_t g_streams[MAX_GPUS];
static int g_n_gpus = 0;

__constant__ int8_t c_lut16_acc[16];
static const int8_t h_lut16_acc[16] = {
    -127, -96, -75, -60, -44, -31, -18, -6,
       6,  18,  31,  44,  60,  75,  96, 127
};

__device__ __forceinline__ float d_fp16_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

__device__ __forceinline__ float d_bf16_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ float d_load_elem(const void *ptr, size_t idx, int dtype_code) {
    if (dtype_code == 2) {
        uint16_t u = __ldg(&reinterpret_cast<const uint16_t *>(ptr)[idx]);
        return __uint_as_float(((uint32_t)u) << 16);
    }
    if (dtype_code == 1) {
        uint16_t h = __ldg(&reinterpret_cast<const uint16_t *>(ptr)[idx]);
        return __half2float(*reinterpret_cast<const __half *>(&h));
    }
    return __ldg(&reinterpret_cast<const float *>(ptr)[idx]);
}

__device__ __forceinline__ void d_store_elem(void *ptr, size_t idx, float val, int dtype_code) {
    if (dtype_code == 2) {
        uint32_t u = __float_as_uint(val);
        if ((u & 0x7FFFFFFFu) < 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
        reinterpret_cast<uint16_t *>(ptr)[idx] = (uint16_t)(u >> 16);
    } else if (dtype_code == 1) {
        *reinterpret_cast<__half *>(&reinterpret_cast<uint16_t *>(ptr)[idx]) = __float2half(val);
    } else {
        reinterpret_cast<float *>(ptr)[idx] = val;
    }
}

__device__ __forceinline__ int d_lut16_lo(uint32_t pk) {
    uint32_t n = pk & 0x0F0F0F0Fu;
    uint32_t neg_bit = ((~n) >> 3) & 0x01010101u;
    uint32_t mask8 = neg_bit * 0xFFu;
    uint32_t idx3 = (n ^ mask8) & 0x07070707u;
    uint32_t p2 = (idx3 | (idx3 >> 4)) & 0x00FF00FFu;
    uint32_t sel = p2 | (p2 >> 8);
    uint32_t mag4 = __byte_perm(0x2C1F1206u, 0x7F604B3Au, sel);
    return (int)((mag4 ^ mask8) + neg_bit);
}

__device__ __forceinline__ int d_lut16_hi(uint32_t pk) {
    return d_lut16_lo(pk >> 4);
}

__device__ __forceinline__ int d_lut4_crumb(uint32_t pk, int shift, int lut4_pk) {
    uint32_t u = (pk >> shift) & 0x03030303u;
    uint32_t p2 = (u | (u >> 4)) & 0x00FF00FFu;
    uint32_t sel = p2 | (p2 >> 8);
    return (int)__byte_perm((uint32_t)lut4_pk, 0u, sel);
}

/* ============================================================================
 * 1. Rotation + Quantization (WHT-128) & HG4/HG2 Matmul Kernels
 * ============================================================================ */

__global__ void k_dev_rot_quant(
    const void * __restrict__ d_x, int dtype_code,
    const float * __restrict__ d_pre_diag,
    int T, int K_orig, int K_pad,
    int8_t * __restrict__ X_q, float * __restrict__ X_sc
) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int nb = K_pad >> 7;
    if (b >= nb || t >= T) return;

    __shared__ float s_abs[128];
    __shared__ int32_t s_rot[128];
    __shared__ int32_t s_rmax[128];

    int col = b * 128 + tid;
    float x_val = (col < K_orig) ? d_load_elem(d_x, (size_t)t * (size_t)K_orig + (size_t)col, dtype_code) : 0.0f;
    float val = x_val * __ldg(&d_pre_diag[col]);
    s_abs[tid] = fabsf(val);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_abs[tid + st] > s_abs[tid]) s_abs[tid] = s_abs[tid + st];
        __syncthreads();
    }
    float max_abs = s_abs[0];
    if (max_abs < 1e-12f || !isfinite(max_abs)) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K_pad + col] = 0;
        return;
    }
    float in_sc = max_abs * (1.0f / 2048.0f);
    s_rot[tid] = (int32_t)rintf(fminf(2048.0f, fmaxf(-2048.0f, val * (2048.0f / max_abs))));
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        int grp = tid / h, k = tid & (h - 1);
        int i0 = grp * (h << 1) + k, i1 = i0 + h;
        int32_t a = (tid < 64) ? s_rot[i0] : 0;
        int32_t bv = (tid < 64) ? s_rot[i1] : 0;
        __syncthreads();
        if (tid < 64) { s_rot[i0] = a + bv; s_rot[i1] = a - bv; }
        __syncthreads();
    }
    int32_t rv = s_rot[tid];
    s_rmax[tid] = rv < 0 ? -rv : rv;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_rmax[tid + st] > s_rmax[tid]) s_rmax[tid] = s_rmax[tid + st];
        __syncthreads();
    }
    int32_t max_rot = s_rmax[0];
    if (max_rot == 0) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K_pad + col] = 0;
    } else {
        if (tid == 0) X_sc[(size_t)t * nb + b] = (in_sc * (float)max_rot) * (0.08838834764831845f / 127.0f);
        X_q[(size_t)t * K_pad + col] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, (float)rv * (127.0f / (float)max_rot))));
    }
}

__global__ void k_dev_hg_16r(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const void * __restrict__ d_bias,
    int R_orig, int R_pad, int K_pad, int bits, int dtype_code,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    void * __restrict__ d_y,
    int T
) {
    int rg = blockIdx.x;
    int t_base = blockIdx.y * 4;
    int n_rg = R_pad >> 4;
    if (rg >= n_rg || t_base >= T) return;

    int tblk = (t_base + 4 <= T) ? 4 : (T - t_base);
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K_pad >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;

    const uint8_t  *wt  = tiles + (size_t)rg * (size_t)nb * bstride;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * (size_t)nb * 16;
    const int lut4_pk = 0x7F26DA81;

    float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = warp_id; b < nb; b += 8) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc[4] = {0, 0, 0, 0};

        if (bits == 4) {
            if (tblk == 1) {
                const int2 *xp2 = reinterpret_cast<const int2 *>(X_q + (size_t)t_base * K_pad + b * 128);
                int acc0 = 0;
                #pragma unroll
                for (int it = 0; it < 8; it++) {
                    uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                    int s = (it << 1) + sub;
                    int2 xv = __ldg(&xp2[s]);
                    acc0 = __dp4a(d_lut16_lo(pk), xv.x, acc0);
                    acc0 = __dp4a(d_lut16_hi(pk), xv.y, acc0);
                }
                acc[0] = acc0;
            } else {
                #pragma unroll
                for (int it = 0; it < 8; it++) {
                    uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                    int wlo = d_lut16_lo(pk);
                    int whi = d_lut16_hi(pk);
                    int s = (it << 1) + sub;
                    for (int ti = 0; ti < tblk; ti++) {
                        const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K_pad + b * 128);
                        int2 xv = __ldg(reinterpret_cast<const int2 *>(&xp[2 * s]));
                        acc[ti] = __dp4a(wlo, xv.x, acc[ti]);
                        acc[ti] = __dp4a(whi, xv.y, acc[ti]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut4_crumb(pk, 0, lut4_pk);
                int w1 = d_lut4_crumb(pk, 2, lut4_pk);
                int w2 = d_lut4_crumb(pk, 4, lut4_pk);
                int w3 = d_lut4_crumb(pk, 6, lut4_pk);
                int s = (it << 1) + sub;
                for (int ti = 0; ti < tblk; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K_pad + b * 128);
                    int4 xv = __ldg(reinterpret_cast<const int4 *>(&xp[4 * s]));
                    acc[ti] = __dp4a(w0, xv.x, acc[ti]);
                    acc[ti] = __dp4a(w1, xv.y, acc[ti]);
                    acc[ti] = __dp4a(w2, xv.z, acc[ti]);
                    acc[ti] = __dp4a(w3, xv.w, acc[ti]);
                }
            }
        }

        for (int ti = 0; ti < tblk; ti++) {
            int sum32 = acc[ti] + __shfl_xor_sync(0xffffffffu, acc[ti], 16);
            if (sub == 0) vs[ti] += (float)sum32 * (ws * X_sc[(size_t)(t_base + ti) * nb + b]);
        }
    }

    __shared__ float smem[8][4][16];
    if (sub == 0) {
        for (int ti = 0; ti < tblk; ti++) smem[warp_id][ti][r] = vs[ti];
    }
    __syncthreads();

    if (warp_id == 0 && sub == 0) {
        int out_r = rg * 16 + r;
        if (out_r < R_orig) {
            float b_add = d_bias ? d_load_elem(d_bias, (size_t)out_r, dtype_code) : 0.0f;
            for (int ti = 0; ti < tblk; ti++) {
                float tot = (smem[0][ti][r] + smem[1][ti][r] + smem[2][ti][r] + smem[3][ti][r]) +
                            (smem[4][ti][r] + smem[5][ti][r] + smem[6][ti][r] + smem[7][ti][r]) + b_add;
                d_store_elem(d_y, (size_t)(t_base + ti) * (size_t)R_orig + (size_t)out_r, tot, dtype_code);
            }
        }
    }
}

__global__ void k_hg4_embed_rows(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const float * __restrict__ pd,
    const int32_t * __restrict__ token_ids,
    int T, int K_pad,
    float * __restrict__ out
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int nb = K_pad >> 7;
    if (b >= nb || t >= T) return;

    int row = token_ids[t];
    int rg = row >> 4;
    int r_in = row & 15;

    __shared__ float s_w[128];

    if (tid < 16) {
        int it = tid >> 1;
        int sub = tid & 1;
        int lane = (sub << 4) | r_in;
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(
            tiles + ((size_t)rg * nb + b) * 1024u
        );
        float ws = d_fp16_f32(__ldg(&scales_fp16[((size_t)rg * nb + b) * 16 + r_in]));
        uint32_t pk = __ldg(&wb32[it * 32 + lane]);
        int wlo = d_lut16_lo(pk);
        int whi = d_lut16_hi(pk);
        int s = (it << 1) + sub;
        const int8_t *plo = reinterpret_cast<const int8_t *>(&wlo);
        const int8_t *phi = reinterpret_cast<const int8_t *>(&whi);
        s_w[s * 8 + 0] = (float)plo[0] * ws;
        s_w[s * 8 + 1] = (float)plo[1] * ws;
        s_w[s * 8 + 2] = (float)plo[2] * ws;
        s_w[s * 8 + 3] = (float)plo[3] * ws;
        s_w[s * 8 + 4] = (float)phi[0] * ws;
        s_w[s * 8 + 5] = (float)phi[1] * ws;
        s_w[s * 8 + 6] = (float)phi[2] * ws;
        s_w[s * 8 + 7] = (float)phi[3] * ws;
    }
    __syncthreads();

    for (int h = 1; h < 128; h <<= 1) {
        int grp = tid / h, k = tid & (h - 1);
        int i0 = grp * (h << 1) + k, i1 = i0 + h;
        float a = (tid < 64) ? s_w[i0] : 0.0f;
        float bv = (tid < 64) ? s_w[i1] : 0.0f;
        __syncthreads();
        if (tid < 64) { s_w[i0] = a + bv; s_w[i1] = a - bv; }
        __syncthreads();
    }

    int col = b * 128 + tid;
    out[(size_t)t * K_pad + col] = s_w[tid] * 0.08838834764831845f * __ldg(&pd[col]);
}

/* ============================================================================
 * 2. Batched HG2 MoE Kernels (all `topk=6` experts in parallel)
 * ============================================================================ */

__global__ void k_dev_hg2_moe_16r(
    const uint8_t * __restrict__ tiles_base,
    const uint16_t * __restrict__ scales_base,
    int R_orig, int R_pad, int K_pad,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    int x_per_expert,
    const int32_t * __restrict__ exp_ids,
    int topk,
    float * __restrict__ d_y,
    int T
) {
    int rg = blockIdx.x;
    int top_idx = blockIdx.y;
    int t = blockIdx.z;
    int n_rg = R_pad >> 4;
    if (rg >= n_rg || top_idx >= topk || t >= T) return;

    int exp_id = exp_ids[t * topk + top_idx];
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K_pad >> 7;
    size_t exp_tile_stride = (size_t)n_rg * (size_t)nb * 512u;
    size_t exp_sc_stride   = (size_t)n_rg * (size_t)nb * 16u;

    const uint8_t  *wt  = tiles_base  + (size_t)exp_id * exp_tile_stride + (size_t)rg * (size_t)nb * 512u;
    const uint16_t *wsc = scales_base + (size_t)exp_id * exp_sc_stride   + (size_t)rg * (size_t)nb * 16u;
    const int lut4_pk = 0x7F26DA81;

    size_t x_row = x_per_expert ? ((size_t)t * topk + top_idx) : (size_t)t;
    const int8_t *xq_row = X_q + x_row * K_pad;
    const float  *xsc_row = X_sc + x_row * nb;

    float vs = 0.0f;
    for (int b = warp_id; b < nb; b += 8) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * 512u);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        const int *xp = reinterpret_cast<const int *>(xq_row + b * 128);
        int acc = 0;
        #pragma unroll
        for (int it = 0; it < 4; it++) {
            uint32_t pk = __ldg(&wb32[it * 32 + lane]);
            int s = (it << 1) + sub;
            int4 xv = __ldg(reinterpret_cast<const int4 *>(&xp[4 * s]));
            acc = __dp4a(d_lut4_crumb(pk, 0, lut4_pk), xv.x, acc);
            acc = __dp4a(d_lut4_crumb(pk, 2, lut4_pk), xv.y, acc);
            acc = __dp4a(d_lut4_crumb(pk, 4, lut4_pk), xv.z, acc);
            acc = __dp4a(d_lut4_crumb(pk, 6, lut4_pk), xv.w, acc);
        }
        int sum32 = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
        if (sub == 0) vs += (float)sum32 * (ws * xsc_row[b]);
    }

    __shared__ float smem[8][16];
    if (sub == 0) smem[warp_id][r] = vs;
    __syncthreads();

    if (warp_id == 0 && sub == 0) {
        int out_r = rg * 16 + r;
        if (out_r < R_orig) {
            float tot = (smem[0][r] + smem[1][r] + smem[2][r] + smem[3][r]) +
                        (smem[4][r] + smem[5][r] + smem[6][r] + smem[7][r]);
            d_y[((size_t)t * topk + top_idx) * (size_t)R_orig + (size_t)out_r] = tot;
        }
    }
}

__global__ void k_moe_swiglu_weighted(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    const float * __restrict__ weights,
    float * __restrict__ out,
    int n_rows, int inter_dim, float limit
) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || c >= inter_dim) return;
    size_t idx = (size_t)r * inter_dim + c;
    float g = gate[idx];
    float u = up[idx];
    if (limit > 0.0f) {
        g = fminf(limit, g);
        u = fminf(limit, fmaxf(-limit, u));
    }
    float sig = 1.0f / (1.0f + expf(-g));
    float val = (g * sig) * u;
    if (weights) val *= weights[r];
    out[idx] = val;
}

__global__ void k_moe_reduce_add(
    const float * __restrict__ routed_out,
    const float * __restrict__ shared_out,
    float * __restrict__ y,
    int T, int topk, int D
) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float acc = shared_out ? shared_out[(size_t)t * D + d] : 0.0f;
    for (int k = 0; k < topk; k++) {
        acc += routed_out[((size_t)t * topk + k) * D + d];
    }
    y[(size_t)t * D + d] = acc;
}

__global__ void k_moe_gate_route(
    const float * __restrict__ logits,
    const float * __restrict__ bias,
    int T, int E, int topk, float route_scale,
    int32_t * __restrict__ out_idx,
    float * __restrict__ out_w
) {
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_score[384];
    __shared__ float s_biased[384];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float v = logits[(size_t)t * E + i];
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        float sc = sqrtf(fmaxf(sp, 0.0f));
        s_score[i] = sc;
        s_biased[i] = sc + bias[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; k++) {
            int best_i = 0;
            float best_v = -1e30f;
            for (int i = 0; i < E; i++) {
                if (s_biased[i] > best_v) {
                    best_v = s_biased[i];
                    best_i = i;
                }
            }
            s_biased[best_i] = -1e30f;
            out_idx[t * topk + k] = best_i;
            float w = s_score[best_i];
            out_w[t * topk + k] = w;
            wsum += w;
        }
        float inv = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < topk; k++) {
            out_w[t * topk + k] *= inv;
        }
    }
}

/* ============================================================================
 * 3. RMSNorm, Hyper-Connections (Sinkhorn), RoPE, Sparse Attention, Engram
 * ============================================================================ */

__global__ void k_rmsnorm_bf16w(
    const float * __restrict__ x,
    const uint16_t * __restrict__ w_bf16,
    float * __restrict__ y,
    int rows, int D, float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float *xr = x + (size_t)r * D;
    float *yr = y + (size_t)r * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float s_warp[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
        if (lane == 0) s_warp[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float rstd = s_warp[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * rstd * d_bf16_f32(__ldg(&w_bf16[i]));
    }
}

__global__ void k_hc_expand(const float * __restrict__ src, float * __restrict__ dst, float * __restrict__ pre_mix, int T, int D, int hc) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float v = src[(size_t)t * D + d];
    for (int c = 0; c < hc; c++) {
        dst[((size_t)t * hc + c) * D + d] = v;
    }
    if (d < hc) pre_mix[(size_t)t * hc + d] = (d == 0) ? 1.0f : 0.0f;
}

__global__ void k_hc_norm_sinkhorn(
    const float * __restrict__ h_flat,
    const float * __restrict__ mixes,
    const float * __restrict__ hc_scale,
    const float * __restrict__ hc_base,
    float * __restrict__ pre,
    float * __restrict__ post,
    float * __restrict__ comb,
    int T, int hc_dim, int hc_iters, float hc_eps, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float *ht = h_flat + (size_t)t * hc_dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hc_dim; i += 32) {
        float v = ht[i];
        ss += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    float rstd = rsqrtf(ss / (float)hc_dim + norm_eps);

    __shared__ float c[4][4];
    if (threadIdx.x < 4) {
        int j = threadIdx.x;
        float m0 = mixes[t * 24 + j] * rstd;
        pre[t * 4 + j] = 1.0f / (1.0f + expf(-(m0 * hc_scale[0] + hc_base[j]))) + hc_eps;
        float m1 = mixes[t * 24 + 4 + j] * rstd;
        post[t * 4 + j] = 2.0f / (1.0f + expf(-(m1 * hc_scale[1] + hc_base[4 + j])));
    }
    if (threadIdx.x < 16) {
        int j = threadIdx.x >> 2, k = threadIdx.x & 3;
        float m2 = mixes[t * 24 + 8 + threadIdx.x] * rstd;
        c[j][k] = m2 * hc_scale[2] + hc_base[8 + threadIdx.x];
    }
    __syncwarp();

    if (threadIdx.x == 0) {
        for (int j = 0; j < 4; j++) {
            float mx = fmaxf(fmaxf(c[j][0], c[j][1]), fmaxf(c[j][2], c[j][3]));
            float rs = 0.0f;
            for (int k = 0; k < 4; k++) { c[j][k] = expf(c[j][k] - mx); rs += c[j][k]; }
            for (int k = 0; k < 4; k++) { c[j][k] = c[j][k] / rs + hc_eps; }
        }
        for (int k = 0; k < 4; k++) {
            float cs = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
            for (int j = 0; j < 4; j++) c[j][k] /= cs;
        }
        for (int it = 1; it < hc_iters; it++) {
            for (int j = 0; j < 4; j++) {
                float rs = c[j][0] + c[j][1] + c[j][2] + c[j][3] + hc_eps;
                for (int k = 0; k < 4; k++) c[j][k] /= rs;
            }
            for (int k = 0; k < 4; k++) {
                float cs = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
                for (int j = 0; j < 4; j++) c[j][k] /= cs;
            }
        }
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) comb[t * 16 + j * 4 + k] = c[j][k];
        }
    }
}

__global__ void k_hc_pre(const float * __restrict__ h, const float * __restrict__ pre_mix, float * __restrict__ out, int T, int D, int hc) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; c++) {
        acc += pre_mix[t * hc + c] * h[((size_t)t * hc + c) * D + d];
    }
    out[(size_t)t * D + d] = acc;
}

__global__ void k_hc_post(const float * __restrict__ sub_out, float * __restrict__ h, const float * __restrict__ post, const float * __restrict__ comb, int T, int D) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float x = sub_out[(size_t)t * D + d];
    float r0 = h[((size_t)t * 4 + 0) * D + d];
    float r1 = h[((size_t)t * 4 + 1) * D + d];
    float r2 = h[((size_t)t * 4 + 2) * D + d];
    float r3 = h[((size_t)t * 4 + 3) * D + d];
    for (int c = 0; c < 4; c++) {
        const float *cb = &comb[t * 16 + c * 4];
        float v = post[t * 4 + c] * x + cb[0] * r0 + cb[1] * r1 + cb[2] * r2 + cb[3] * r3;
        h[((size_t)t * 4 + c) * D + d] = v;
    }
}

__global__ void k_rope_f32(
    float * __restrict__ x,
    const float * __restrict__ freqs_cos,
    const float * __restrict__ freqs_sin,
    int T, int n_heads, int head_dim, int rope_dim, int pos_offset, int pos_stride, int inverse
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rd = rope_dim >> 1;
    int total = T * n_heads * half_rd;
    if (idx >= total) return;
    int p = idx % half_rd;
    int rem = idx / half_rd;
    int h = rem % n_heads;
    int t = rem / n_heads;

    int pos = pos_offset + t * pos_stride;
    float c = freqs_cos[pos * half_rd + p];
    float s = freqs_sin[pos * half_rd + p];
    if (inverse) s = -s;

    int base = ((t * n_heads + h) * head_dim) + (head_dim - rope_dim) + 2 * p;
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base]     = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}

__global__ void k_compressor_pool2_prefill(
    const float * __restrict__ kv, const float * __restrict__ score,
    float * __restrict__ out_latent, int n_pairs, int D
) {
    int j = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_pairs || d >= D) return;
    float s0 = score[(size_t)(2 * j) * D + d];
    float s1 = score[(size_t)(2 * j + 1) * D + d];
    float mx = fmaxf(s0, s1);
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    float inv = 1.0f / (e0 + e1);
    out_latent[(size_t)j * D + d] = (e0 * kv[(size_t)(2 * j) * D + d] + e1 * kv[(size_t)(2 * j + 1) * D + d]) * inv;
}

__global__ void k_compressor_pool2_decode(
    const float * __restrict__ kv_state, const float * __restrict__ score_state,
    float * __restrict__ out_latent, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s0 = score_state[d];
    float s1 = score_state[D + d];
    float mx = fmaxf(s0, s1);
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    float inv = 1.0f / (e0 + e1);
    out_latent[d] = (e0 * kv_state[d] + e1 * kv_state[D + d]) * inv;
}

__global__ void k_indexer_score(
    const float * __restrict__ q,
    const float * __restrict__ index_k,
    const float * __restrict__ weights,
    float * __restrict__ scores,
    int T, int C, int H, int D, float scale_w, int start_pos, int ratio,
    const uint8_t * __restrict__ candidates
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || s >= C) return;

    int compress_len = (start_pos + t + 1) / ratio;
    if (s >= compress_len) {
        scores[(size_t)t * C + s] = -1e30f;
        return;
    }
    if (candidates && candidates[(size_t)t * C + s] == 0) {
        scores[(size_t)t * C + s] = -1e30f;
        return;
    }
    const float *ks = index_k + (size_t)s * D;
    float tot = 0.0f;
    for (int h = 0; h < H; h++) {
        const float *qh = q + ((size_t)t * H + h) * D;
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += qh[d] * ks[d];
        if (dot > 0.0f) tot += dot * weights[(size_t)t * H + h] * scale_w;
    }
    scores[(size_t)t * C + s] = tot;
}

__global__ void k_select_candidate_blocks(
    const float * __restrict__ scores,
    uint8_t * __restrict__ candidates,
    int T, int C, int start_pos, int ratio, int block_size, int topk_blocks
) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    int compress_len = (start_pos + t + 1) / ratio;
    int num_blocks = (C + block_size - 1) / block_size;
    int last_blk = (compress_len > 0) ? ((compress_len - 1) / block_size) : 0;

    for (int s = 0; s < C; s++) candidates[(size_t)t * C + s] = 0;
    if (compress_len <= 0) return;

    for (int k = 0; k < topk_blocks && k < num_blocks; k++) {
        int best_b = -1;
        float best_v = -1e29f;
        for (int b = 0; b < num_blocks; b++) {
            if (candidates[(size_t)t * C + b * block_size]) continue;
            float bmax = -1e30f;
            if (b == last_blk) {
                bmax = 1e30f;
            } else {
                for (int i = 0; i < block_size && b * block_size + i < C; i++) {
                    float v = scores[(size_t)t * C + b * block_size + i];
                    if (v > bmax) bmax = v;
                }
            }
            if (bmax > best_v) { best_v = bmax; best_b = b; }
        }
        if (best_b < 0) break;
        for (int i = 0; i < block_size && best_b * block_size + i < C; i++) {
            candidates[(size_t)t * C + best_b * block_size + i] = 1;
        }
    }
}

__global__ void k_indexer_topk(
    const float * __restrict__ scores,
    int32_t * __restrict__ out_idxs,
    int T, int C, int topk, int offset, int start_pos, int ratio
) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    int compress_len = (start_pos + t + 1) / ratio;
    int k_take = (C < topk) ? C : topk;

    for (int k = 0; k < k_take; k++) {
        int best_s = -1;
        float best_v = -1e29f;
        for (int s = 0; s < C; s++) {
            float v = scores[(size_t)t * C + s];
            bool used = false;
            for (int p = 0; p < k; p++) {
                if (out_idxs[(size_t)t * k_take + p] == s) { used = true; break; }
            }
            if (!used && v > best_v) { best_v = v; best_s = s; }
        }
        out_idxs[(size_t)t * k_take + k] = best_s;
    }
    for (int i = 1; i < k_take; i++) {
        int key = out_idxs[(size_t)t * k_take + i];
        int j = i - 1;
        while (j >= 0 && out_idxs[(size_t)t * k_take + j] > key) {
            out_idxs[(size_t)t * k_take + j + 1] = out_idxs[(size_t)t * k_take + j];
            j--;
        }
        out_idxs[(size_t)t * k_take + j + 1] = key;
    }
    for (int k = 0; k < k_take; k++) {
        int idx = out_idxs[(size_t)t * k_take + k];
        out_idxs[(size_t)t * k_take + k] = (idx >= 0 && idx < compress_len) ? (idx + offset) : -1;
    }
}

__global__ void k_sparse_attn(
    const float * __restrict__ q,
    const float * __restrict__ kv_win,
    int W,
    const float * __restrict__ kv_comp,
    const float * __restrict__ attn_sink,
    const int32_t * __restrict__ win_idxs,
    int W_topk,
    const int32_t * __restrict__ comp_idxs,
    int C_topk,
    float * __restrict__ out,
    int T, int H, float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= H || t >= T) return;

    const float *qh = q + ((size_t)t * H + h) * 512;
    float q0 = qh[tid];
    float q1 = qh[tid + 256];
    float o0 = 0.0f, o1 = 0.0f;
    float scores_max = -1e30f;
    float sum_exp = 0.0f;

    __shared__ float s_warp[8];
    int wid = tid >> 5, lane = tid & 31;

    int total_k = W_topk + C_topk;
    for (int ki = 0; ki < total_k; ki++) {
        int idx = (ki < W_topk) ? win_idxs[(size_t)t * W_topk + ki] : comp_idxs[(size_t)t * C_topk + (ki - W_topk)];
        if (idx < 0) continue;
        const float *kvec = (idx < W) ? (kv_win + (size_t)idx * 512) : (kv_comp + (size_t)(idx - W) * 512);
        float k0 = kvec[tid];
        float k1 = kvec[tid + 256];
        float dot = q0 * k0 + q1 * k1;
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (lane == 0) s_warp[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_warp[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
            if (lane == 0) s_warp[0] = tot * scale;
        }
        __syncthreads();
        float sc = s_warp[0];
        float new_max = fmaxf(scores_max, sc);
        float exp_scale = expf(scores_max - new_max);
        float p = expf(sc - new_max);
        o0 = o0 * exp_scale + p * k0;
        o1 = o1 * exp_scale + p * k1;
        sum_exp = sum_exp * exp_scale + p;
        scores_max = new_max;
    }

    sum_exp += expf(attn_sink[h] - scores_max);
    float inv_sum = 1.0f / sum_exp;
    float *oh = out + ((size_t)t * H + h) * 512;
    oh[tid]       = o0 * inv_sum;
    oh[tid + 256] = o1 * inv_sum;
}

__global__ void k_engram_gate_add(
    float * __restrict__ h,
    const float * __restrict__ kv,
    const uint16_t * __restrict__ q_w_bf16,
    const uint16_t * __restrict__ k_w_bf16,
    int T, int D, float eps
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    if (c >= 4 || t >= T) return;

    float *hc = h + ((size_t)t * 4 + c) * D;
    const float *kc = kv + (size_t)t * 25600 + (size_t)c * D;
    const float *val = kv + (size_t)t * 25600 + 20480;

    float ss_h = 0.0f, ss_k = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float hv = hc[d];
        float kv_d = kc[d];
        float w = d_bf16_f32(__ldg(&q_w_bf16[c * D + d])) * d_bf16_f32(__ldg(&k_w_bf16[c * D + d]));
        ss_h += hv * hv;
        ss_k += kv_d * kv_d;
        dot += hv * w * kv_d;
    }
    for (int m = 16; m > 0; m >>= 1) {
        ss_h += __shfl_xor_sync(0xffffffffu, ss_h, m);
        ss_k += __shfl_xor_sync(0xffffffffu, ss_k, m);
        dot  += __shfl_xor_sync(0xffffffffu, dot, m);
    }
    __shared__ float sw_h[8], sw_k[8], sw_d[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sw_h[wid] = ss_h; sw_k[wid] = ss_k; sw_d[wid] = dot; }
    __syncthreads();
    if (wid == 0) {
        float th = (lane < 8) ? sw_h[lane] : 0.0f;
        float tk = (lane < 8) ? sw_k[lane] : 0.0f;
        float td = (lane < 8) ? sw_d[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) {
            th += __shfl_xor_sync(0xffffffffu, th, m);
            tk += __shfl_xor_sync(0xffffffffu, tk, m);
            td += __shfl_xor_sync(0xffffffffu, td, m);
        }
        if (lane == 0) {
            float rstd = rsqrtf(th / (float)D + eps) * rsqrtf(tk / (float)D + eps);
            float dnorm = td * rstd * rsqrtf((float)D);
            float mag = sqrtf(fmaxf(fabsf(dnorm), 1e-6f));
            float signed_sq = copysignf(mag, dnorm);
            sw_d[0] = 1.0f / (1.0f + expf(-signed_sq));
        }
    }
    __syncthreads();
    float gate = sw_d[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        hc[d] += gate * val[d];
    }
}

__global__ void k_dense_bf16_linear(
    const float * __restrict__ x,        /* [T, K] */
    const uint16_t * __restrict__ w_bf16,/* [R, K] */
    float * __restrict__ y,              /* [T, R] */
    int T, int R, int K
) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (r >= R || t >= T) return;
    const float *xt = x + (size_t)t * K;
    const uint16_t *wr = w_bf16 + (size_t)r * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += xt[k] * d_bf16_f32(__ldg(&wr[k]));
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t)t * R + r] = acc;
}

__global__ void k_argmax_f32(const float * __restrict__ v, int n, int32_t * __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float x = v[i];
        if (x > best_v) { best_v = x; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && s_val[tid + st] > s_val[tid]) {
            s_val[tid] = s_val[tid + st];
            s_idx[tid] = s_idx[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

/* ============================================================================
 * 4. C ABI Exports for Python Driver
 * ============================================================================ */

extern "C" {

int ds41_init(int n_gpus) {
    g_n_gpus = n_gpus;
    for (int d = 0; d < n_gpus; d++) {
        CHK(cudaSetDevice(d));
        CHK(cudaStreamCreate(&g_streams[d]));
        CHK(cudaMemcpyToSymbol(c_lut16_acc, h_lut16_acc, sizeof(h_lut16_acc)));
        for (int p = 0; p < n_gpus; p++) {
            if (p == d) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, d, p);
            if (can) cudaDeviceEnablePeerAccess(p, 0);
        }
    }
    cudaGetLastError();
    return 0;
}

void* ds41_alloc(int dev, size_t bytes) {
    if (cudaSetDevice(dev) != cudaSuccess) return NULL;
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    return p;
}

void ds41_free(int dev, void *p) {
    if (!p) return;
    cudaSetDevice(dev);
    cudaFree(p);
}

int ds41_h2d(int dev, void *dst, const void *src, size_t bytes) {
    CHK(cudaSetDevice(dev));
    CHK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_streams[dev]));
    CHK(cudaStreamSynchronize(g_streams[dev]));
    return 0;
}

int ds41_d2h(int dev, void *dst, const void *src, size_t bytes) {
    CHK(cudaSetDevice(dev));
    CHK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_streams[dev]));
    CHK(cudaStreamSynchronize(g_streams[dev]));
    return 0;
}

int ds41_p2p(int dst_dev, void *dst, int src_dev, const void *src, size_t bytes) {
    if (dst_dev == src_dev) {
        CHK(cudaSetDevice(dst_dev));
        CHK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_streams[dst_dev]));
        return 0;
    }
    CHK(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, g_streams[dst_dev]));
    return 0;
}

int ds41_memset(int dev, void *dst, int val, size_t bytes) {
    CHK(cudaSetDevice(dev));
    CHK(cudaMemsetAsync(dst, val, bytes, g_streams[dev]));
    return 0;
}

int ds41_sync(int dev) {
    CHK(cudaSetDevice(dev));
    CHK(cudaStreamSynchronize(g_streams[dev]));
    return 0;
}

int ds41_hg4_embed(int dev, const void *tiles, const void *scales, const void *pd, const int32_t *d_toks, int T, int K_pad, float *d_out) {
    CHK(cudaSetDevice(dev));
    dim3 grid(K_pad >> 7, T);
    k_hg4_embed_rows<<<grid, 128, 0, g_streams[dev]>>>(
        (const uint8_t *)tiles, (const uint16_t *)scales, (const float *)pd, d_toks, T, K_pad, d_out
    );
    return 0;
}

int ds41_hg_linear(
    int dev, const void *tiles, const void *scales, const void *pd, const void *d_bias, int dtype_bias,
    int R_orig, int R_pad, int K_orig, int K_pad, int bits,
    const void *d_x, int dtype_x, void *d_y, int dtype_y, int T,
    int8_t *d_xq_buf, float *d_xsc_buf
) {
    CHK(cudaSetDevice(dev));
    dim3 qg(K_pad >> 7, T);
    k_dev_rot_quant<<<qg, 128, 0, g_streams[dev]>>>(d_x, dtype_x, (const float *)pd, T, K_orig, K_pad, d_xq_buf, d_xsc_buf);
    dim3 mg(R_pad >> 4, (T + 3) >> 2);
    k_dev_hg_16r<<<mg, 256, 0, g_streams[dev]>>>(
        (const uint8_t *)tiles, (const uint16_t *)scales, d_bias, R_orig, R_pad, K_pad, bits, dtype_y, d_xq_buf, d_xsc_buf, d_y, T
    );
    return 0;
}

int ds41_hg2_moe(
    int dev,
    const void *w1_tiles, const void *w1_sc, const void *w1_pd,
    const void *w3_tiles, const void *w3_sc, const void *w3_pd,
    const void *w2_tiles, const void *w2_sc, const void *w2_pd,
    int R_inter, int D_hidden,
    const float *d_x, const int32_t *d_exp_ids, const float *d_exp_w, int T, int topk, float swiglu_limit,
    const float *d_shared_out, float *d_y,
    int8_t *d_xq_buf, float *d_xsc_buf, float *d_gate_buf, float *d_up_buf, float *d_routed_buf
) {
    CHK(cudaSetDevice(dev));
    cudaStream_t st = g_streams[dev];
    int nb_d = D_hidden >> 7;
    k_dev_rot_quant<<<dim3(nb_d, T), 128, 0, st>>>(d_x, 0, (const float *)w1_pd, T, D_hidden, D_hidden, d_xq_buf, d_xsc_buf);
    k_dev_hg2_moe_16r<<<dim3(R_inter >> 4, topk, T), 256, 0, st>>>(
        (const uint8_t *)w1_tiles, (const uint16_t *)w1_sc, R_inter, R_inter, D_hidden,
        d_xq_buf, d_xsc_buf, 0, d_exp_ids, topk, d_gate_buf, T
    );

    k_dev_rot_quant<<<dim3(nb_d, T), 128, 0, st>>>(d_x, 0, (const float *)w3_pd, T, D_hidden, D_hidden, d_xq_buf, d_xsc_buf);
    k_dev_hg2_moe_16r<<<dim3(R_inter >> 4, topk, T), 256, 0, st>>>(
        (const uint8_t *)w3_tiles, (const uint16_t *)w3_sc, R_inter, R_inter, D_hidden,
        d_xq_buf, d_xsc_buf, 0, d_exp_ids, topk, d_up_buf, T
    );

    int n_rows = T * topk;
    k_moe_swiglu_weighted<<<dim3((R_inter + 255) >> 8, n_rows), 256, 0, st>>>(
        d_gate_buf, d_up_buf, d_exp_w, d_gate_buf, n_rows, R_inter, swiglu_limit
    );

    int nb_i = R_inter >> 7;
    k_dev_rot_quant<<<dim3(nb_i, n_rows), 128, 0, st>>>(d_gate_buf, 0, (const float *)w2_pd, n_rows, R_inter, R_inter, d_xq_buf, d_xsc_buf);
    k_dev_hg2_moe_16r<<<dim3(D_hidden >> 4, topk, T), 256, 0, st>>>(
        (const uint8_t *)w2_tiles, (const uint16_t *)w2_sc, D_hidden, D_hidden, R_inter,
        d_xq_buf, d_xsc_buf, 1, d_exp_ids, topk, d_routed_buf, T
    );

    k_moe_reduce_add<<<dim3((D_hidden + 255) >> 8, T), 256, 0, st>>>(d_routed_buf, d_shared_out, d_y, T, topk, D_hidden);
    return 0;
}

int ds41_moe_swiglu(int dev, float *d_gate, const float *d_up, const float *d_w, float *d_out, int n_rows, int inter_dim, float limit) {
    CHK(cudaSetDevice(dev));
    k_moe_swiglu_weighted<<<dim3((inter_dim + 255) >> 8, n_rows), 256, 0, g_streams[dev]>>>(d_gate, d_up, d_w, d_out, n_rows, inter_dim, limit);
    return 0;
}

int ds41_moe_gate(int dev, const float *d_logits, const float *d_bias, int T, int E, int topk, float route_scale, int32_t *d_idx, float *d_w) {
    CHK(cudaSetDevice(dev));
    k_moe_gate_route<<<T, 128, 0, g_streams[dev]>>>(d_logits, d_bias, T, E, topk, route_scale, d_idx, d_w);
    return 0;
}

int ds41_rmsnorm(int dev, const float *d_x, const uint16_t *d_w_bf16, float *d_y, int rows, int D, float eps) {
    CHK(cudaSetDevice(dev));
    int thr = (D >= 256) ? 256 : 128;
    k_rmsnorm_bf16w<<<rows, thr, 0, g_streams[dev]>>>(d_x, d_w_bf16, d_y, rows, D, eps);
    return 0;
}

int ds41_hc_expand(int dev, const float *d_x, float *d_h, float *d_pre_mix, int T, int D, int hc) {
    CHK(cudaSetDevice(dev));
    k_hc_expand<<<dim3((D + 255) >> 8, T), 256, 0, g_streams[dev]>>>(d_x, d_h, d_pre_mix, T, D, hc);
    return 0;
}

int ds41_hc_norm_sinkhorn(int dev, const float *d_h, const float *d_mixes, const float *d_scale, const float *d_base, float *d_pre, float *d_post, float *d_comb, int T, int hc_dim, int iters, float hc_eps, float norm_eps) {
    CHK(cudaSetDevice(dev));
    k_hc_norm_sinkhorn<<<T, 32, 0, g_streams[dev]>>>(d_h, d_mixes, d_scale, d_base, d_pre, d_post, d_comb, T, hc_dim, iters, hc_eps, norm_eps);
    return 0;
}

int ds41_hc_pre(int dev, const float *d_h, const float *d_pre_mix, float *d_out, int T, int D, int hc) {
    CHK(cudaSetDevice(dev));
    k_hc_pre<<<dim3((D + 255) >> 8, T), 256, 0, g_streams[dev]>>>(d_h, d_pre_mix, d_out, T, D, hc);
    return 0;
}

int ds41_hc_post(int dev, const float *d_sub, float *d_h, const float *d_post, const float *d_comb, int T, int D) {
    CHK(cudaSetDevice(dev));
    k_hc_post<<<dim3((D + 255) >> 8, T), 256, 0, g_streams[dev]>>>(d_sub, d_h, d_post, d_comb, T, D);
    return 0;
}

int ds41_rope(int dev, float *d_x, const float *d_cos, const float *d_sin, int T, int n_heads, int head_dim, int rope_dim, int pos_offset, int pos_stride, int inverse) {
    CHK(cudaSetDevice(dev));
    int total = T * n_heads * (rope_dim >> 1);
    k_rope_f32<<<(total + 255) >> 8, 256, 0, g_streams[dev]>>>(d_x, d_cos, d_sin, T, n_heads, head_dim, rope_dim, pos_offset, pos_stride, inverse);
    return 0;
}

int ds41_compressor_pool2_prefill(int dev, const float *d_kv, const float *d_sc, float *d_out, int n_pairs, int D) {
    CHK(cudaSetDevice(dev));
    k_compressor_pool2_prefill<<<dim3((D + 255) >> 8, n_pairs), 256, 0, g_streams[dev]>>>(d_kv, d_sc, d_out, n_pairs, D);
    return 0;
}

int ds41_compressor_pool2_decode(int dev, const float *d_kv_st, const float *d_sc_st, float *d_out, int D) {
    CHK(cudaSetDevice(dev));
    k_compressor_pool2_decode<<<(D + 255) >> 8, 256, 0, g_streams[dev]>>>(d_kv_st, d_sc_st, d_out, D);
    return 0;
}

int ds41_indexer(
    int dev, const float *d_q, const float *d_index_k, const float *d_weights,
    float *d_scores, uint8_t *d_cands, int is_cand_src, int use_cands,
    int32_t *d_out_idxs, int T, int C, int H, int D, float scale_w, int start_pos, int ratio,
    int topk, int offset, int blk_sz, int topk_blks
) {
    CHK(cudaSetDevice(dev));
    cudaStream_t st = g_streams[dev];
    k_indexer_score<<<dim3((C + 255) >> 8, T), 256, 0, st>>>(
        d_q, d_index_k, d_weights, d_scores, T, C, H, D, scale_w, start_pos, ratio, use_cands ? d_cands : NULL
    );
    if (is_cand_src) {
        k_select_candidate_blocks<<<T, 1, 0, st>>>(d_scores, d_cands, T, C, start_pos, ratio, blk_sz, topk_blks);
    }
    k_indexer_topk<<<T, 1, 0, st>>>(d_scores, d_out_idxs, T, C, topk, offset, start_pos, ratio);
    return 0;
}

int ds41_sparse_attn(
    int dev, const float *d_q, const float *d_kv_win, int W, const float *d_kv_comp,
    const float *d_sink, const int32_t *d_win_idxs, int W_topk,
    const int32_t *d_comp_idxs, int C_topk, float *d_out, int T, int H, float scale
) {
    CHK(cudaSetDevice(dev));
    k_sparse_attn<<<dim3(H, T), 256, 0, g_streams[dev]>>>(
        d_q, d_kv_win, W, d_kv_comp, d_sink, d_win_idxs, W_topk, d_comp_idxs, C_topk, d_out, T, H, scale
    );
    return 0;
}

int ds41_engram_gate_add(int dev, float *d_h, const float *d_kv, const uint16_t *d_qw, const uint16_t *d_kw, int T, int D, float eps) {
    CHK(cudaSetDevice(dev));
    k_engram_gate_add<<<dim3(4, T), 256, 0, g_streams[dev]>>>(d_h, d_kv, d_qw, d_kw, T, D, eps);
    return 0;
}

int ds41_dense_bf16_linear(int dev, const float *d_x, const uint16_t *d_w_bf16, float *d_y, int T, int R, int K) {
    CHK(cudaSetDevice(dev));
    k_dense_bf16_linear<<<dim3((R + 7) >> 3, T), 256, 0, g_streams[dev]>>>(d_x, d_w_bf16, d_y, T, R, K);
    return 0;
}

int ds41_argmax(int dev, const float *d_v, int n, int32_t *d_out_idx) {
    CHK(cudaSetDevice(dev));
    k_argmax_f32<<<1, 256, 0, g_streams[dev]>>>(d_v, n, d_out_idx);
    return 0;
}

}
