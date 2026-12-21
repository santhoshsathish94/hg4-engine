#ifdef __cplusplus
extern "C" {
#endif
#include "hg4_backend.h"
#include "hg4_format.h"
#ifdef __cplusplus
}
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif
int  hg4_backend_cpu_init(int dev, hg4_backend_t *out);
void hg4_backend_cpu_free(hg4_backend_t *be);
#ifdef __cplusplus
}
#endif

#define HG4_CUDA_MAX_STREAMS    16
#define HG4_CUDA_GRAPH_CACHE    64
#define HG4_CUDA_GRAPH_CHUNK    512

__constant__ float d_HG4_LUT16_NORM[16] = {
    -127.0f / 127.0f, -96.0f / 127.0f, -75.0f / 127.0f, -58.0f / 127.0f,
     -44.0f / 127.0f, -31.0f / 127.0f, -18.0f / 127.0f,  -6.0f / 127.0f,
       6.0f / 127.0f,  18.0f / 127.0f,  31.0f / 127.0f,  44.0f / 127.0f,
      58.0f / 127.0f,  75.0f / 127.0f,  96.0f / 127.0f, 127.0f / 127.0f
};

typedef struct {
    uint64_t        key;
    int             in_use;
    int             warmup_count;
    int             n_ops;
    hg4_op_desc_t  *ops_snap;
    int             n_chunks;
    cudaGraphExec_t *chunks;
} hg4_cuda_graph_entry_t;

typedef struct {
    int                    dev;
    int                    disable_graphs;
    cudaStream_t           streams[HG4_CUDA_MAX_STREAMS];
    cudaEvent_t            events[HG4_CUDA_MAX_STREAMS];
    hg4_cuda_graph_entry_t graphs[HG4_CUDA_GRAPH_CACHE];
    uint64_t               graph_rr;
    int8_t                *d_xq;
    float                 *d_xsc;
    float                 *d_split_buf;
    size_t                 xq_cap;
    size_t                 xsc_cap;
    size_t                 split_cap;
} hg4_cuda_ctx_t;

__device__ __forceinline__ float d_fp16_u16_f32(uint16_t bits);
__device__ __forceinline__ int d_lut16_lo(uint32_t pk);
__device__ __forceinline__ int d_lut16_hi(uint32_t pk);

/* Battle-tested v1 Ampere/Ada INT8 Tensor-Core HG4-16R kernel (lifted from csrc/hg_cuda_accel.cu:1964).
 * Zero-spill 64x128x128 tile: decodes HG4 directly into shared memory (zero global-memory FP16 rewrite)
 * and executes hardware mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with exact per-128-block scales. */
__global__ __launch_bounds__(128, 2) void k_v2_hg4_16r_imma64(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const float * __restrict__ d_bias,
    int R_orig, int R_pad, int K_pad,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    float * __restrict__ d_y,
    int T
) {
#if __CUDA_ARCH__ >= 800
    int rg_base = blockIdx.x * 4;
    int t_base  = blockIdx.y * 128;
    int n_rg    = R_pad >> 4;
    if (rg_base >= n_rg || t_base >= T) return;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int gid     = lane >> 2;
    int tid4    = lane & 3;
    int w_m     = warp_id >> 1;
    int w_n     = warp_id & 1;
    int nb      = K_pad >> 7;
    int my_rg   = rg_base + warp_id;

    __shared__ uint32_t sm_W[64][33];
    __shared__ uint32_t sm_X[128][33];
    __shared__ float    sm_ws[64];
    __shared__ float    sm_xs[128];

    float f_acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            f_acc[mt][nt][0] = 0.0f; f_acc[mt][nt][1] = 0.0f;
            f_acc[mt][nt][2] = 0.0f; f_acc[mt][nt][3] = 0.0f;
        }

    for (int b = 0; b < nb; b++) {
        int w_row = warp_id * 16 + r;
        if (my_rg < n_rg) {
            const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(
                tiles + ((size_t)my_rg * (size_t)nb + (size_t)b) * 1024u);
            const uint16_t *wsc = scales_fp16 + ((size_t)my_rg * (size_t)nb + (size_t)b) * 16;
            if (sub == 0) sm_ws[w_row] = d_fp16_u16_f32(__ldg(&wsc[r]));
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                sm_W[w_row][2 * s + 0] = (uint32_t)d_lut16_lo(pk);
                sm_W[w_row][2 * s + 1] = (uint32_t)d_lut16_hi(pk);
            }
        } else {
            if (sub == 0) sm_ws[w_row] = 0.0f;
            #pragma unroll
            for (int it = 0; it < 16; it++) sm_W[w_row][(it << 1) + sub] = 0u;
        }

        #pragma unroll
        for (int ld = 0; ld < 8; ld++) {
            int idx = tid + ld * 128;
            int ti  = idx >> 3;
            int c4  = (idx & 7) << 2;
            int gt  = t_base + ti;
            if (gt < T) {
                int4 xv = __ldg(reinterpret_cast<const int4 *>(X_q + (size_t)gt * K_pad + b * 128 + c4 * 4));
                sm_X[ti][c4 + 0] = (uint32_t)xv.x;
                sm_X[ti][c4 + 1] = (uint32_t)xv.y;
                sm_X[ti][c4 + 2] = (uint32_t)xv.z;
                sm_X[ti][c4 + 3] = (uint32_t)xv.w;
            } else {
                sm_X[ti][c4 + 0] = 0u; sm_X[ti][c4 + 1] = 0u;
                sm_X[ti][c4 + 2] = 0u; sm_X[ti][c4 + 3] = 0u;
            }
        }
        {
            int gt = t_base + tid;
            sm_xs[tid] = (gt < T) ? X_sc[(size_t)gt * nb + b] : 0.0f;
        }
        __syncthreads();

        int c_acc[2][8][4];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                c_acc[mt][nt][0] = 0; c_acc[mt][nt][1] = 0;
                c_acc[mt][nt][2] = 0; c_acc[mt][nt][3] = 0;
            }

        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            int kc = ks * 8;
            uint32_t a0_0 = sm_W[(w_m * 2 + 0) * 16 + gid][kc + tid4];
            uint32_t a1_0 = sm_W[(w_m * 2 + 0) * 16 + gid + 8][kc + tid4];
            uint32_t a2_0 = sm_W[(w_m * 2 + 0) * 16 + gid][kc + 4 + tid4];
            uint32_t a3_0 = sm_W[(w_m * 2 + 0) * 16 + gid + 8][kc + 4 + tid4];

            uint32_t a0_1 = sm_W[(w_m * 2 + 1) * 16 + gid][kc + tid4];
            uint32_t a1_1 = sm_W[(w_m * 2 + 1) * 16 + gid + 8][kc + tid4];
            uint32_t a2_1 = sm_W[(w_m * 2 + 1) * 16 + gid][kc + 4 + tid4];
            uint32_t a3_1 = sm_W[(w_m * 2 + 1) * 16 + gid + 8][kc + 4 + tid4];

            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int tr = w_n * 64 + nt * 8 + gid;
                uint32_t b0 = sm_X[tr][kc + tid4];
                uint32_t b1 = sm_X[tr][kc + 4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c_acc[0][nt][0]), "=r"(c_acc[0][nt][1]), "=r"(c_acc[0][nt][2]), "=r"(c_acc[0][nt][3])
                    : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0),
                      "r"(b0), "r"(b1),
                      "r"(c_acc[0][nt][0]), "r"(c_acc[0][nt][1]), "r"(c_acc[0][nt][2]), "r"(c_acc[0][nt][3])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c_acc[1][nt][0]), "=r"(c_acc[1][nt][1]), "=r"(c_acc[1][nt][2]), "=r"(c_acc[1][nt][3])
                    : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1),
                      "r"(b0), "r"(b1),
                      "r"(c_acc[1][nt][0]), "r"(c_acc[1][nt][1]), "r"(c_acc[1][nt][2]), "r"(c_acc[1][nt][3])
                );
            }
        }

        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int wr0 = (w_m * 2 + mt) * 16 + gid;
            float ws0 = sm_ws[wr0];
            float ws1 = sm_ws[wr0 + 8];
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int tb = w_n * 64 + nt * 8 + 2 * tid4;
                float xs0 = sm_xs[tb + 0];
                float xs1 = sm_xs[tb + 1];
                float v0 = __int_as_float(c_acc[mt][nt][0] + 0x4B400000) - 12582912.0f;
                float v1 = __int_as_float(c_acc[mt][nt][1] + 0x4B400000) - 12582912.0f;
                float v2 = __int_as_float(c_acc[mt][nt][2] + 0x4B400000) - 12582912.0f;
                float v3 = __int_as_float(c_acc[mt][nt][3] + 0x4B400000) - 12582912.0f;
                f_acc[mt][nt][0] += v0 * (ws0 * xs0);
                f_acc[mt][nt][1] += v1 * (ws0 * xs1);
                f_acc[mt][nt][2] += v2 * (ws1 * xs0);
                f_acc[mt][nt][3] += v3 * (ws1 * xs1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        int out_r0 = (rg_base + w_m * 2 + mt) * 16 + gid;
        int out_r1 = out_r0 + 8;
        float b0_add = (d_bias && out_r0 < R_orig) ? d_bias[out_r0] : 0.0f;
        float b1_add = (d_bias && out_r1 < R_orig) ? d_bias[out_r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int gt0 = t_base + w_n * 64 + nt * 8 + 2 * tid4 + 0;
            int gt1 = gt0 + 1;
            if (out_r0 < R_orig) {
                if (gt0 < T) d_y[(size_t)gt0 * (size_t)R_orig + (size_t)out_r0] = f_acc[mt][nt][0] + b0_add;
                if (gt1 < T) d_y[(size_t)gt1 * (size_t)R_orig + (size_t)out_r0] = f_acc[mt][nt][1] + b0_add;
            }
            if (out_r1 < R_orig) {
                if (gt0 < T) d_y[(size_t)gt0 * (size_t)R_orig + (size_t)out_r1] = f_acc[mt][nt][2] + b1_add;
                if (gt1 < T) d_y[(size_t)gt1 * (size_t)R_orig + (size_t)out_r1] = f_acc[mt][nt][3] + b1_add;
            }
        }
    }
#else
    (void)tiles; (void)scales_fp16; (void)d_bias; (void)R_orig; (void)R_pad; (void)K_pad;
    (void)X_q; (void)X_sc; (void)d_y; (void)T;
#endif
}

static int ensure_rot_scratch(hg4_cuda_ctx_t *c, size_t xq_bytes, size_t xsc_bytes, size_t split_bytes) {
    if (xq_bytes > c->xq_cap) {
        if (c->d_xq) cudaFree(c->d_xq);
        c->d_xq = NULL;
        c->xq_cap = 0;
        size_t alloc_sz = xq_bytes < (1u << 20) ? (1u << 20) : xq_bytes;
        if (cudaMalloc(&c->d_xq, alloc_sz) != cudaSuccess) return -1;
        c->xq_cap = alloc_sz;
    }
    if (xsc_bytes > c->xsc_cap) {
        if (c->d_xsc) cudaFree(c->d_xsc);
        c->d_xsc = NULL;
        c->xsc_cap = 0;
        size_t alloc_sz = xsc_bytes < (1u << 16) ? (1u << 16) : xsc_bytes;
        if (cudaMalloc(&c->d_xsc, alloc_sz) != cudaSuccess) return -1;
        c->xsc_cap = alloc_sz;
    }
    if (split_bytes > c->split_cap) {
        if (c->d_split_buf) cudaFree(c->d_split_buf);
        c->d_split_buf = NULL;
        c->split_cap = 0;
        size_t alloc_sz = split_bytes < (8u << 20) ? (8u << 20) : split_bytes;
        if (cudaMalloc(&c->d_split_buf, alloc_sz) != cudaSuccess) return -1;
        c->split_cap = alloc_sz;
    }
    return 0;
}

__device__ __forceinline__ float d_fp16_u16_f32(uint16_t bits);
__device__ __forceinline__ int d_lut16_lo(uint32_t pk);
__device__ __forceinline__ int d_lut16_hi(uint32_t pk);

__global__ void k_v2_hg4_16r_splitk(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    int R_pad, int K_pad,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    float * __restrict__ d_split_buf,
    int T, int split_k
) {
    int rg = blockIdx.x;
    int sk = blockIdx.y;
    int n_rg = R_pad >> 4;
    if (rg >= n_rg || sk >= split_k) return;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K_pad >> 7;
    int b_chunk = (nb + split_k - 1) / split_k;
    int b_start = sk * b_chunk;
    int b_end   = b_start + b_chunk;
    if (b_end > nb) b_end = nb;

    const uint8_t  *wt  = tiles + (size_t)rg * (size_t)nb * 1024u;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * (size_t)nb * 16;

    float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start + warp_id; b < b_end; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * 1024u);
        float ws = d_fp16_u16_f32(__ldg(&wsc[b * 16 + r]));
        int acc[4] = {0, 0, 0, 0};

        if (T == 1) {
            const int2 *xp2 = reinterpret_cast<const int2 *>(X_q + b * 128);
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
                for (int ti = 0; ti < T; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)ti * K_pad + b * 128);
                    int2 xv = __ldg(reinterpret_cast<const int2 *>(&xp[2 * s]));
                    acc[ti] = __dp4a(wlo, xv.x, acc[ti]);
                    acc[ti] = __dp4a(whi, xv.y, acc[ti]);
                }
            }
        }
        for (int ti = 0; ti < T; ti++) {
            int sum32 = acc[ti] + __shfl_xor_sync(0xffffffffu, acc[ti], 16);
            if (sub == 0) vs[ti] += (float)sum32 * (ws * X_sc[(size_t)ti * nb + b]);
        }
    }

    __shared__ float smem[4][4][16];
    if (sub == 0) {
        for (int ti = 0; ti < T; ti++) smem[warp_id][ti][r] = vs[ti];
    }
    __syncthreads();

    if (warp_id == 0 && sub == 0) {
        int out_r = rg * 16 + r;
        for (int ti = 0; ti < T; ti++) {
            float tot = (smem[0][ti][r] + smem[1][ti][r]) + (smem[2][ti][r] + smem[3][ti][r]);
            d_split_buf[((size_t)ti * (size_t)split_k + (size_t)sk) * (size_t)R_pad + (size_t)out_r] = tot;
        }
    }
}

__global__ void k_v2_hg4_splitk_reduce(
    const float * __restrict__ d_split_buf,
    const float * __restrict__ d_bias,
    float * __restrict__ d_y,
    int R_orig, int R_pad, int split_k
) {
    int t = blockIdx.y;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= R_orig) return;
    const float *base = d_split_buf + (size_t)t * (size_t)split_k * (size_t)R_pad;
    float v = d_bias ? d_bias[idx] : 0.0f;
    for (int sk = 0; sk < split_k; sk++) {
        v += base[(size_t)sk * (size_t)R_pad + (size_t)idx];
    }
    d_y[(size_t)t * (size_t)R_orig + (size_t)idx] = v;
}

__device__ __forceinline__ float d_fp16_u16_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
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

__global__ void k_v2_rot_quant_f32(
    const float * __restrict__ d_x,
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
    float x_val = (col < K_orig) ? d_x[(size_t)t * (size_t)K_orig + (size_t)col] : 0.0f;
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

__global__ void k_v2_hg4_16r_f32(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const float * __restrict__ d_bias,
    int R_orig, int R_pad, int K_pad,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    float * __restrict__ d_y,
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

    const uint8_t  *wt  = tiles + (size_t)rg * (size_t)nb * 1024u;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * (size_t)nb * 16;

    float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = warp_id; b < nb; b += 8) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * 1024u);
        float ws = d_fp16_u16_f32(__ldg(&wsc[b * 16 + r]));
        int acc[4] = {0, 0, 0, 0};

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
            float b_add = d_bias ? d_bias[out_r] : 0.0f;
            for (int ti = 0; ti < tblk; ti++) {
                float tot = (smem[0][ti][r] + smem[1][ti][r] + smem[2][ti][r] + smem[3][ti][r]) +
                            (smem[4][ti][r] + smem[5][ti][r] + smem[6][ti][r] + smem[7][ti][r]) + b_add;
                d_y[(size_t)(t_base + ti) * (size_t)R_orig + (size_t)out_r] = tot;
            }
        }
    }
}

__global__ void k_v2_hg4_16r_embed(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const float * __restrict__ pd,
    const int32_t * __restrict__ token_ids,
    int T, int K_pad, int V,
    float * __restrict__ out
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int nb = K_pad >> 7;
    if (b >= nb || t >= T) return;

    int row = token_ids[t];
    int col = b * 128 + tid;
    if (row < 0 || (V > 0 && row >= V)) {
        out[(size_t)t * K_pad + col] = 0.0f;
        return;
    }
    int rg = row >> 4;
    int r_in = row & 15;

    __shared__ float s_w[128];
    if (tid < 16) {
        int it = tid >> 1;
        int sub = tid & 1;
        int lane = (sub << 4) | r_in;
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(tiles + ((size_t)rg * nb + b) * 1024u);
        float ws = d_fp16_u16_f32(__ldg(&scales_fp16[((size_t)rg * nb + b) * 16 + r_in]));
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
    out[(size_t)t * K_pad + col] = s_w[tid] * 0.08838834764831845f * __ldg(&pd[col]);
}

__global__ void k_v2_kv_scatter(
    float * __restrict__ cache,
    const float * __restrict__ src,
    const int32_t * __restrict__ pos,
    int64_t kv_dim, int64_t M, int64_t kv_cells
) {
    int64_t d = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t m = blockIdx.y;
    if (d >= kv_dim || m >= M) return;
    int32_t p = pos[m];
    if (p >= 0 && (int64_t)p < kv_cells) {
        cache[(int64_t)p * kv_dim + d] = src[m * kv_dim + d];
    }
}

static inline cudaStream_t get_stream(hg4_cuda_ctx_t *c, int stream_idx) {
    if (stream_idx < 0 || stream_idx >= HG4_CUDA_MAX_STREAMS) stream_idx = 0;
    if (!c->streams[stream_idx]) {
        cudaStreamCreateWithFlags(&c->streams[stream_idx], cudaStreamNonBlocking);
    }
    return c->streams[stream_idx];
}

__device__ __forceinline__ float d_read_elem(const void *base, size_t idx, uint32_t dtype) {
    if (dtype == HG4_DTYPE_RAW0_F16) {
        return __half2float(((const __half *)base)[idx]);
    } else if (dtype == HG4_DTYPE_RAW0_BF16) {
        return __bfloat162float(((const __nv_bfloat16 *)base)[idx]);
    }
    return ((const float *)base)[idx];
}

__device__ __forceinline__ void d_fwht16_norm(float x[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = x[i], b = x[i + 1];
        x[i] = a + b;
        x[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float a = x[i + j], b = x[i + j + 2];
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = x[i + j], b = x[i + j + 4];
            x[i + j] = a + b;
            x[i + j + 4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = x[j], b = x[j + 8];
        x[j]     = (a + b) * 0.25f;
        x[j + 8] = (a - b) * 0.25f;
    }
}

__global__ void cuda_embed_kernel(float *dst, const int32_t *tok, const void *table,
                                  int64_t D, int64_t M, int64_t V, uint32_t dtype) {
    int64_t m = blockIdx.y;
    int64_t d = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    int32_t id = tok[m];
    if (id < 0 || (V > 0 && id >= V)) {
        dst[m * D + d] = 0.0f;
    } else {
        dst[m * D + d] = d_read_elem(table, (size_t)id * (size_t)D + (size_t)d, dtype);
    }
}

__global__ void cuda_rmsnorm_kernel(float *dst, const float *x, const float *w,
                                    int64_t D, int64_t M, float eps) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    const float *xr = x + m * D;
    float *yr = dst + m * D;

    __shared__ float s_sum[256];
    float local_ss = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        local_ss += v * v;
    }
    s_sum[threadIdx.x] = local_ss;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] / (float)D + eps);
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float val = xr[d] * inv;
        yr[d] = w ? (val * w[d]) : val;
    }
}

__global__ void cuda_matmul_raw_kernel(float *dst, const float *x, const void *w, const float *bias,
                                       int64_t N, int64_t M, int64_t K, uint32_t dtype) {
    int64_t n = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t m = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N || m >= M) return;

    const float *xr = x + m * K;
    size_t w_base = (size_t)n * (size_t)K;
    float acc = bias ? bias[n] : 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        acc += xr[k] * d_read_elem(w, w_base + (size_t)k, dtype);
    }
    dst[m * N + n] = acc;
}

__global__ void cuda_matmul_hg4r_kernel(float *dst, const float *x, const uint8_t *w, const float *bias,
                                        int64_t N, int64_t M, int64_t K) {
    int64_t n = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t m = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N || m >= M) return;

    int64_t n_blk = K / 16;
    size_t row_bytes = (size_t)n_blk * 10u;
    const float *xr = x + m * K;
    const uint8_t *wr = w + (size_t)n * row_bytes;
    float acc = bias ? bias[n] : 0.0f;

    for (int64_t b = 0; b < n_blk; ++b) {
        float x_rot[16];
        const float *xb = xr + b * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x_rot[i] = xb[i];
        d_fwht16_norm(x_rot);

        const uint8_t *blk = wr + (size_t)b * 10u;
        uint16_t s16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        __half hs;
        memcpy(&hs, &s16, sizeof(hs));
        float scale = __half2float(hs);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t byte = blk[2 + j];
            dot += x_rot[2 * j]     * d_HG4_LUT16_NORM[byte & 0x0Fu];
            dot += x_rot[2 * j + 1] * d_HG4_LUT16_NORM[(byte >> 4) & 0x0Fu];
        }
        acc += dot * scale;
    }
    dst[m * N + n] = acc;
}

__global__ void cuda_rope_kernel(float *dst, const float *src, const int32_t *pos,
                                 int64_t head_dim, int64_t n_head, int64_t M,
                                 float theta, int32_t rot_dim, int32_t neox) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t half = rot_dim / 2;
    int64_t total_pairs = M * n_head * half;
    if (idx < total_pairs) {
        int64_t i = idx % half;
        int64_t rem = idx / half;
        int64_t h = rem % n_head;
        int64_t m = rem / n_head;
        int32_t p = pos[m];
        float freq = powf(theta, -((float)(2 * i) / (float)rot_dim));
        float angle = (float)p * freq;
        float c, s;
        __sincosf(angle, &s, &c);
        const float *xh = src + (m * n_head + h) * head_dim;
        float *yh = dst + (m * n_head + h) * head_dim;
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
    if (rot_dim < head_dim) {
        int64_t tail = head_dim - rot_dim;
        int64_t total_tail = M * n_head * tail;
        if (idx < total_tail) {
            int64_t d = rot_dim + (idx % tail);
            int64_t rem = idx / tail;
            int64_t h = rem % n_head;
            int64_t m = rem / n_head;
            int64_t off = (m * n_head + h) * head_dim + d;
            dst[off] = src[off];
        }
    }
}

typedef struct {
    const int32_t  *q_pos;
    const uint64_t *q_seq;
    const int32_t  *cell_pos;
    const uint64_t *cell_seq;
    int32_t         n_cells;
} hg4_cuda_slot_meta_t;

__global__ void cuda_attn_paged_kernel(float *dst, const float *q, const float *k_cache,
                                       const float *v_cache, const void *q_meta,
                                       int64_t head_dim, int64_t n_head, int64_t n_head_kv,
                                       int64_t M, int32_t kv_len, int32_t q_pos_offset, float scale,
                                       int32_t dynamic_pos) {
    int64_t h = blockIdx.x;
    int64_t m = blockIdx.y;
    if (h >= n_head || m >= M) return;

    int64_t gqa_group = n_head / n_head_kv;
    int64_t h_kv = h / gqa_group;
    const float *qh = q + (m * n_head + h) * head_dim;
    float *oh = dst + (m * n_head + h) * head_dim;
    const hg4_cuda_slot_meta_t *smeta = (dynamic_pos == 2) ? (const hg4_cuda_slot_meta_t *)q_meta : NULL;
    const int32_t *q_pos = (dynamic_pos == 2) ? NULL : (const int32_t *)q_meta;
    int32_t cur_pos = smeta ? smeta->q_pos[m] : (q_pos ? q_pos[m] : (q_pos_offset + (int32_t)m));
    uint64_t cur_seq = smeta ? smeta->q_seq[m] : 0ULL;
    int32_t t_end = (dynamic_pos == 1)
                        ? (cur_pos + 1 < kv_len ? cur_pos + 1 : kv_len)
                        : ((smeta && smeta->n_cells > 0 && smeta->n_cells < kv_len) ? smeta->n_cells : kv_len);

    if (head_dim == 128 && blockDim.x == 32) {
        /* Ultra-fast 1-warp (32 threads x float4 = 128 dims) path: zero __syncthreads(), zero smem! */
        int lane = threadIdx.x;
        float4 q4 = reinterpret_cast<const float4 *>(qh)[lane];
        float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float max_score = -1e30f;
        float sum_exp = 0.0f;

        for (int32_t t = 0; t < t_end; ++t) {
            if (smeta) {
                if ((smeta->cell_seq[t] & cur_seq) == 0ULL) continue;
                if (smeta->cell_pos[t] < 0 || smeta->cell_pos[t] > cur_pos) continue;
            } else {
                if (t > cur_pos) continue;
            }
            const float4 *kh4 = reinterpret_cast<const float4 *>(k_cache + ((int64_t)t * n_head_kv + h_kv) * 128);
            const float4 *vh4 = reinterpret_cast<const float4 *>(v_cache + ((int64_t)t * n_head_kv + h_kv) * 128);
            float4 k4 = __ldg(&kh4[lane]);
            float4 v4 = __ldg(&vh4[lane]);
            float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            float score = dot * scale;

            if (score > max_score) {
                float alpha = (sum_exp > 0.0f) ? expf(max_score - score) : 0.0f;
                sum_exp = sum_exp * alpha + 1.0f;
                o4.x = o4.x * alpha + v4.x;
                o4.y = o4.y * alpha + v4.y;
                o4.z = o4.z * alpha + v4.z;
                o4.w = o4.w * alpha + v4.w;
                max_score = score;
            } else {
                float w = expf(score - max_score);
                sum_exp += w;
                o4.x += w * v4.x;
                o4.y += w * v4.y;
                o4.z += w * v4.z;
                o4.w += w * v4.w;
            }
        }
        if (sum_exp > 0.0f) {
            float inv = 1.0f / sum_exp;
            o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
        }
        reinterpret_cast<float4 *>(oh)[lane] = o4;
        return;
    }

    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) oh[d] = 0.0f;
    __syncthreads();

    __shared__ float s_reduce[256];
    float max_score = -1e30f;
    float sum_exp = 0.0f;

    for (int32_t t = 0; t < t_end; ++t) {
        if (smeta) {
            if ((smeta->cell_seq[t] & cur_seq) == 0ULL) continue;
            if (smeta->cell_pos[t] < 0 || smeta->cell_pos[t] > cur_pos) continue;
        } else {
            if (t > cur_pos) continue;
        }
        const float *kh = k_cache + ((int64_t)t * n_head_kv + h_kv) * head_dim;
        const float *vh = v_cache + ((int64_t)t * n_head_kv + h_kv) * head_dim;

        float dot = 0.0f;
        for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot += qh[d] * kh[d];
        }
        s_reduce[threadIdx.x] = dot;
        __syncthreads();
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_reduce[threadIdx.x] += s_reduce[threadIdx.x + s];
            __syncthreads();
        }
        float score = s_reduce[0] * scale;

        if (score > max_score) {
            float alpha = (sum_exp > 0.0f) ? expf(max_score - score) : 0.0f;
            sum_exp = sum_exp * alpha + 1.0f;
            for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                oh[d] = oh[d] * alpha + vh[d];
            }
            max_score = score;
        } else {
            float w = expf(score - max_score);
            sum_exp += w;
            for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                oh[d] += w * vh[d];
            }
        }
        __syncthreads();
    }

    if (sum_exp > 0.0f) {
        float inv = 1.0f / sum_exp;
        for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            oh[d] *= inv;
        }
    }
}

__global__ void cuda_swiglu_kernel(float *dst, const float *gate, const float *up, int64_t D, int64_t M) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int64_t m = idx / D;
    int64_t d = idx % D;
    float g = up ? gate[idx] : gate[m * (2 * D) + d];
    float u = up ? up[idx]   : gate[m * (2 * D) + D + d];
    dst[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void cuda_argmax_rows_kernel(const float * __restrict__ logits, int32_t * __restrict__ out_idx,
                                        int64_t V, int64_t M) {
    int64_t m = blockIdx.x;
    if (m >= M) return;
    const float *row = logits + m * V;
    int tid = threadIdx.x;

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int64_t i = tid; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (unsigned int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < (int)st && s_val[tid + st] > s_val[tid]) {
            s_val[tid] = s_val[tid + st];
            s_idx[tid] = s_idx[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[m] = s_idx[0];
}

__global__ void cuda_add_kernel(float *dst, const float *a, const float *b, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = a[idx] + b[idx];
}

__global__ void cuda_moe_route_kernel(float *dst, const float *logits, int64_t M, int64_t n_exp, int64_t top_k) {
    int64_t m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    const float *row = logits + m * n_exp;
    int32_t *out_idx = (int32_t *)(dst + m * (2 * top_k));
    float   *out_w   = dst + m * (2 * top_k) + top_k;

    float maxv = row[0];
    for (int64_t e = 1; e < n_exp; ++e) if (row[e] > maxv) maxv = row[e];
    float sum_all = 0.0f;
    for (int64_t e = 0; e < n_exp; ++e) sum_all += expf(row[e] - maxv);
    float inv_all = sum_all > 0.0f ? (1.0f / sum_all) : (1.0f / (float)n_exp);

    for (int64_t k = 0; k < top_k; ++k) {
        int64_t best_e = 0;
        float best_v = -1e30f;
        for (int64_t e = 0; e < n_exp; ++e) {
            int used = 0;
            for (int64_t p = 0; p < k; ++p) if (out_idx[p] == (int32_t)e) { used = 1; break; }
            if (!used && row[e] > best_v) { best_v = row[e]; best_e = e; }
        }
        out_idx[k] = (int32_t)best_e;
        out_w[k]   = expf(best_v - maxv) * inv_all;
    }
    float wsum = 0.0f;
    for (int64_t k = 0; k < top_k; ++k) wsum += out_w[k];
    if (wsum > 0.0f) for (int64_t k = 0; k < top_k; ++k) out_w[k] /= wsum;
}

__global__ void cuda_moe_ffn_kernel(
    float *dst, const float *x, const float *route,
    const float *w_up, const float *w_dn,
    int64_t D, int64_t M, int64_t n_exp, int64_t top_k, int64_t F
) {
    int64_t d = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t m = blockIdx.y;
    if (d >= D || m >= M) return;
    if (!w_up || !w_dn) { dst[m * D + d] = x[m * D + d]; return; }

    const float   *xr  = x + m * D;
    const int32_t *idx = (const int32_t *)(route + m * (2 * top_k));
    const float   *wt  = route + m * (2 * top_k) + top_k;
    float out_v = 0.0f;
    for (int64_t k = 0; k < top_k; ++k) {
        int64_t e = idx[k];
        if (e < 0 || e >= n_exp) continue;
        float we = wt[k];
        const float *eg = w_up + (size_t)e * (size_t)(2 * F * D);
        const float *eu = eg + (size_t)(F * D);
        const float *ed = w_dn + (size_t)e * (size_t)(D * F) + (size_t)d * (size_t)F;
        float acc = 0.0f;
        for (int64_t f = 0; f < F; ++f) {
            float gv = 0.0f, uv = 0.0f;
            const float *egr = eg + (size_t)f * (size_t)D;
            const float *eur = eu + (size_t)f * (size_t)D;
            for (int64_t c = 0; c < D; ++c) { gv += xr[c] * egr[c]; uv += xr[c] * eur[c]; }
            acc += ((gv / (1.0f + expf(-gv))) * uv) * ed[f];
        }
        out_v += we * acc;
    }
    dst[m * D + d] = out_v;
}

__global__ void cuda_conv1d_causal_kernel(
    float *dst, const float *x, const float *w, float *state, int64_t D, int64_t M, int64_t K
) {
    int64_t d = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    for (int64_t m = 0; m < M; ++m) {
        float xv = x[m * D + d];
        float acc = 0.0f;
        if (state) {
            float *sd = state + d * K;
            for (int64_t k = 0; k < K - 1; ++k) sd[k] = sd[k + 1];
            sd[K - 1] = xv;
            for (int64_t k = 0; k < K; ++k) acc += sd[k] * (w ? w[d * K + k] : (k == K - 1 ? 1.0f : 0.0f));
        } else {
            acc = xv * (w ? w[d * K + (K - 1)] : 1.0f);
        }
        dst[m * D + d] = acc / (1.0f + expf(-acc));
    }
}

__global__ void cuda_gdn_step_kernel(
    float *dst, const float *x, const float *decay_w, float *state, int64_t D, int64_t M
) {
    int64_t d = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float alpha = decay_w ? (1.0f / (1.0f + expf(-decay_w[d]))) : 0.9f;
    float prev = state ? state[d] : 0.0f;
    for (int64_t m = 0; m < M; ++m) {
        float next = alpha * prev + (1.0f - alpha) * x[m * D + d];
        prev = next;
        dst[m * D + d] = next;
    }
    if (state) state[d] = prev;
}

static void *cuda_alloc_buf(void *ctx, size_t bytes, size_t align, int host_pinned) {
    (void)align;
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c) return NULL;
    cudaSetDevice(c->dev);
    if (bytes == 0) bytes = 1;
    void *ptr = NULL;
    cudaError_t err = host_pinned ? cudaMallocHost(&ptr, bytes) : cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) return NULL;
    return ptr;
}

static void cuda_free_buf(void *ctx, void *buf) {
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c || !buf) return;
    cudaSetDevice(c->dev);
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, buf) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
        cudaFreeHost(buf);
    } else {
        cudaFree(buf);
    }
}

static int cuda_copy_async(void *ctx, void *dst, const void *src, size_t n, hg4_cpy_t kind, int stream) {
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c || !dst || !src) return -1;
    cudaSetDevice(c->dev);
    cudaStream_t s = get_stream(c, stream);
    cudaError_t err = cudaSuccess;
    switch (kind) {
        case HG4_CPY_H2D:
            err = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
            break;
        case HG4_CPY_D2H:
            err = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s);
            break;
        case HG4_CPY_D2D:
            err = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s);
            break;
        case HG4_CPY_P2P: {
            cudaPointerAttributes adst, asrc;
            int dst_dev = c->dev, src_dev = c->dev;
            if (cudaPointerGetAttributes(&adst, dst) == cudaSuccess && adst.device >= 0) dst_dev = adst.device;
            if (cudaPointerGetAttributes(&asrc, src) == cudaSuccess && asrc.device >= 0) src_dev = asrc.device;
            err = cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n, s);
            break;
        }
        default:
            return -1;
    }
    return (err == cudaSuccess) ? 0 : -1;
}

static bool cuda_supports_op(void *ctx, const hg4_op_desc_t *op) {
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

static int cuda_dispatch_op(void *ctx, const hg4_op_desc_t *op, int stream) {
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c || !op) return -1;
    cudaSetDevice(c->dev);
    cudaStream_t s = get_stream(c, stream);

    switch (op->op) {
        case HG4_OP_EMBED:
        case HG4_OP_GET_ROWS: {
            int64_t D = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t V = op->ne[2];
            if (!op->dst || !op->src[0] || !op->src[1] || D <= 0) return -1;
            if (op->dtype == HG4_DTYPE_HG4R && op->ip[2] == 128) {
                size_t hdr_sz = (op->ip[4] == 20) ? 20u : 28u;
                const uint8_t *blob = (const uint8_t *)op->src[1];
                int K_pad = (int)((D + 127) & ~127LL);
                int R_pad = (int)((V + 15) & ~15LL);
                size_t nb = (size_t)(K_pad >> 7);
                const float    *pd     = (const float *)(blob + hdr_sz);
                const uint16_t *scales = (const uint16_t *)(blob + hdr_sz + (size_t)K_pad * 4u);
                const uint8_t  *tiles  = (const uint8_t *)(blob + hdr_sz + (size_t)K_pad * 4u + (size_t)R_pad * nb * 2u);
                dim3 grid((unsigned int)nb, (unsigned int)M, 1);
                k_v2_hg4_16r_embed<<<grid, 128, 0, s>>>(
                    tiles, scales, pd, (const int32_t *)op->src[0], (int)M, K_pad, (int)V, (float *)op->dst);
            } else {
                dim3 block(256, 1, 1);
                dim3 grid((unsigned int)((D + 255) / 256), (unsigned int)M, 1);
                cuda_embed_kernel<<<grid, block, 0, s>>>(
                    (float *)op->dst, (const int32_t *)op->src[0], op->src[1], D, M, V, op->dtype);
            }
            break;
        }
        case HG4_OP_RMSNORM: {
            int64_t D = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            float eps = op->fp[0] > 0.0f ? op->fp[0] : 1e-6f;
            if (!op->dst || !op->src[0] || D <= 0) return -1;
            cuda_rmsnorm_kernel<<<(unsigned int)M, 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1], D, M, eps);
            break;
        }
        case HG4_OP_MATMUL_RAW: {
            int64_t N = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t K = op->ne[2];
            if (!op->dst || !op->src[0] || !op->src[1] || N <= 0 || K <= 0) return -1;
            dim3 block(16, 16, 1);
            dim3 grid((unsigned int)((N + 15) / 16), (unsigned int)((M + 15) / 16), 1);
            cuda_matmul_raw_kernel<<<grid, block, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], op->src[1], (const float *)op->src[2],
                N, M, K, op->dtype);
            break;
        }
        case HG4_OP_MATMUL_HG4R: {
            int64_t N = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t K = op->ne[2];
            if (!op->dst || !op->src[0] || !op->src[1] || N <= 0 || K <= 0 || (K % 16) != 0) return -1;
            if (op->ip[0] == 128) {
                size_t hdr_sz = (op->ip[4] == 20) ? 20u : 28u;
                int K_pad = (int)((K + 127) & ~127LL);
                int R_pad = (int)((N + 15) & ~15LL);
                int nb = K_pad >> 7;
                int n_rg = R_pad >> 4;
                int split_k = 1;
                if (M <= 4 && n_rg < 160 && nb >= 8) {
                    while (split_k < 8 && (n_rg * split_k) < 256 && (nb >= split_k * 8)) split_k <<= 1;
                    if (nb < split_k * 4) split_k = 1;
                }
                size_t split_bytes = (split_k > 1) ? ((size_t)M * (size_t)split_k * (size_t)R_pad * sizeof(float)) : 0u;
                if (ensure_rot_scratch(c, (size_t)M * (size_t)K_pad, (size_t)M * (size_t)nb * sizeof(float), split_bytes) != 0) return -1;
                const uint8_t  *blob   = (const uint8_t *)op->src[1];
                const float    *pd     = (const float *)(blob + hdr_sz);
                const uint16_t *scales = (const uint16_t *)(blob + hdr_sz + (size_t)K_pad * 4u);
                const uint8_t  *tiles  = (const uint8_t *)(blob + hdr_sz + (size_t)K_pad * 4u + (size_t)R_pad * (size_t)nb * 2u);
                dim3 qg((unsigned int)nb, (unsigned int)M, 1);
                k_v2_rot_quant_f32<<<qg, 128, 0, s>>>(
                    (const float *)op->src[0], pd, (int)M, (int)K, K_pad, c->d_xq, c->d_xsc);
                if (M >= 8) {
                    dim3 tg((unsigned int)((n_rg + 3) >> 2), (unsigned int)((M + 127) >> 7), 1);
                    k_v2_hg4_16r_imma64<<<tg, 128, 0, s>>>(
                        tiles, scales, (const float *)op->src[2], (int)N, R_pad, K_pad,
                        c->d_xq, c->d_xsc, (float *)op->dst, (int)M);
                } else if (split_k > 1) {
                    k_v2_hg4_16r_splitk<<<dim3((unsigned int)n_rg, (unsigned int)split_k, 1), 128, 0, s>>>(
                        tiles, scales, R_pad, K_pad, c->d_xq, c->d_xsc, c->d_split_buf, (int)M, split_k);
                    k_v2_hg4_splitk_reduce<<<dim3((unsigned int)((N + 255) >> 8), (unsigned int)M, 1), 256, 0, s>>>(
                        c->d_split_buf, (const float *)op->src[2], (float *)op->dst, (int)N, R_pad, split_k);
                } else {
                    dim3 mg((unsigned int)n_rg, (unsigned int)((M + 3) / 4), 1);
                    k_v2_hg4_16r_f32<<<mg, 256, 0, s>>>(
                        tiles, scales, (const float *)op->src[2], (int)N, R_pad, K_pad,
                        c->d_xq, c->d_xsc, (float *)op->dst, (int)M);
                }
            } else {
                dim3 block(16, 16, 1);
                dim3 grid((unsigned int)((N + 15) / 16), (unsigned int)((M + 15) / 16), 1);
                cuda_matmul_hg4r_kernel<<<grid, block, 0, s>>>(
                    (float *)op->dst, (const float *)op->src[0], (const uint8_t *)op->src[1],
                    (const float *)op->src[2], N, M, K);
            }
            break;
        }
        case HG4_OP_ROPE: {
            int64_t head_dim = op->ne[0];
            int64_t n_head = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t M = op->ne[2] > 0 ? op->ne[2] : 1;
            float theta = op->fp[0] > 0.0f ? op->fp[0] : 10000.0f;
            int32_t rot_dim = op->ip[0] > 0 ? op->ip[0] : (int32_t)head_dim;
            int32_t neox = op->ip[1];
            if (!op->dst || !op->src[0] || !op->src[1] || head_dim <= 0 || rot_dim > head_dim) return -1;
            int64_t total = M * n_head * (rot_dim / 2);
            int64_t tail = M * n_head * (head_dim - rot_dim);
            int64_t n = (tail > total) ? tail : total;
            cuda_rope_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const int32_t *)op->src[1],
                head_dim, n_head, M, theta, rot_dim, neox);
            break;
        }
        case HG4_OP_ATTN_PAGED: {
            int64_t head_dim = op->ne[0];
            int64_t n_head = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t n_head_kv = op->ne[2] > 0 ? op->ne[2] : n_head;
            int64_t M = op->ne[3] > 0 ? op->ne[3] : 1;
            int32_t kv_len = op->ip[0];
            int32_t q_pos_offset = op->ip[1];
            float scale = op->fp[0] > 0.0f ? op->fp[0] : (1.0f / sqrtf((float)head_dim));
            if (!op->dst || !op->src[0] || !op->src[1] || !op->src[2] || head_dim <= 0 || kv_len <= 0) return -1;
            if (n_head % n_head_kv != 0) return -1;
            dim3 grid((unsigned int)n_head, (unsigned int)M, 1);
            unsigned int attn_thr = (head_dim == 128) ? 32u : 256u;
            cuda_attn_paged_kernel<<<grid, attn_thr, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1],
                (const float *)op->src[2], op->src[3],
                head_dim, n_head, n_head_kv, M, kv_len, q_pos_offset, scale, op->ip[3]);
            break;
        }
        case HG4_OP_SWIGLU: {
            int64_t D = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            if (!op->dst || !op->src[0] || D <= 0) return -1;
            int64_t n = M * D;
            cuda_swiglu_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1], D, M);
            break;
        }
        case HG4_OP_ADD: {
            int64_t n = op->ne[0] * (op->ne[1] > 0 ? op->ne[1] : 1);
            if (!op->dst || !op->src[0] || !op->src[1] || n <= 0) return -1;
            cuda_add_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1], n);
            break;
        }
        case HG4_OP_MOE_ROUTE: {
            int64_t top_k = op->ip[2] > 0 ? op->ip[2] : (op->ne[0] > 0 ? op->ne[0] : 1);
            int64_t M     = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t n_exp = op->ip[1] > 0 ? op->ip[1] : top_k;
            if (!op->dst || !op->src[0] || top_k <= 0 || n_exp <= 0) return -1;
            if (top_k > n_exp) top_k = n_exp;
            cuda_moe_route_kernel<<<(unsigned int)M, 1, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], M, n_exp, top_k);
            break;
        }
        case HG4_OP_MOE_FFN: {
            int64_t D     = op->ne[0];
            int64_t M     = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t n_exp = op->ip[1] > 0 ? op->ip[1] : 1;
            int64_t top_k = op->ip[2] > 0 ? op->ip[2] : 1;
            int64_t F     = op->ip[3] > 0 ? op->ip[3] : D;
            if (!op->dst || !op->src[0] || !op->src[1] || D <= 0) return -1;
            dim3 grid((unsigned int)((D + 255) / 256), (unsigned int)M, 1);
            cuda_moe_ffn_kernel<<<grid, 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1],
                (const float *)op->src[2], (const float *)op->src[3], D, M, n_exp, top_k, F);
            break;
        }
        case HG4_OP_CONV1D_CAUSAL: {
            int64_t D = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            int64_t K = op->ip[1] > 0 ? op->ip[1] : 4;
            if (!op->dst || !op->src[0] || D <= 0) return -1;
            cuda_conv1d_causal_kernel<<<(unsigned int)((D + 255) / 256), 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1],
                (float *)(uintptr_t)op->src[2], D, M, K);
            break;
        }
        case HG4_OP_GDN_STEP: {
            int64_t D = op->ne[0];
            int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
            if (!op->dst || !op->src[0] || D <= 0) return -1;
            cuda_gdn_step_kernel<<<(unsigned int)((D + 255) / 256), 256, 0, s>>>(
                (float *)op->dst, (const float *)op->src[0], (const float *)op->src[1],
                (float *)(uintptr_t)op->src[2], D, M);
            break;
        }
        case HG4_OP_COPY: {
            if (!op->dst || !op->src[0]) return -1;
            if (op->ip[3] == 2) {
                /* GPU-side row argmax: src[0]=logits [M, V], dst=int32[M], ne[0]=V, ne[1]=M */
                int64_t V = op->ne[0];
                int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
                cuda_argmax_rows_kernel<<<(unsigned int)M, 256, 0, s>>>(
                    (const float *)op->src[0], (int32_t *)op->dst, V, M);
                break;
            }
            if (op->ip[3] == 1 && op->src[1]) {
                int64_t kv_dim = op->ne[0];
                int64_t M = op->ne[1] > 0 ? op->ne[1] : 1;
                int64_t kv_cells = op->ne[2] > 0 ? op->ne[2] : 1;
                dim3 grid((unsigned int)((kv_dim + 255) / 256), (unsigned int)M, 1);
                k_v2_kv_scatter<<<grid, 256, 0, s>>>(
                    (float *)op->dst, (const float *)op->src[0], (const int32_t *)op->src[1],
                    kv_dim, M, kv_cells);
                break;
            }
            if (op->ip[2] == HG4_CPY_P2P) {
                int64_t ne = op->ne[0] * (op->ne[1] > 0 ? op->ne[1] : 1);
                size_t nbytes = (size_t)ne * sizeof(float);
                if (nbytes > 0 && op->dst != op->src[0]) {
                    if (cuda_copy_async(ctx, op->dst, op->src[0], nbytes, HG4_CPY_P2P, stream) != 0) return -1;
                }
                break;
            }
            size_t nbytes = 0;
            if (op->ip[0] > 0) {
                nbytes = (size_t)op->ip[0];
            } else {
                int64_t ne = op->ne[0] * (op->ne[1] > 0 ? op->ne[1] : 1);
                size_t esz = (op->dtype == HG4_DTYPE_RAW0_F16 || op->dtype == HG4_DTYPE_RAW0_BF16) ? 2u : 4u;
                nbytes = (size_t)ne * esz;
            }
            if (nbytes > 0 && op->dst != op->src[0]) {
                cudaMemcpyAsync(op->dst, op->src[0], nbytes, cudaMemcpyDeviceToDevice, s);
            }
            break;
        }
        default:
            return -1;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static void free_graph_entry(hg4_cuda_graph_entry_t *e) {
    if (!e) return;
    for (int i = 0; i < e->n_chunks; ++i) {
        if (e->chunks[i]) cudaGraphExecDestroy(e->chunks[i]);
    }
    free(e->chunks);
    free(e->ops_snap);
    memset(e, 0, sizeof(*e));
}

static int cuda_graph_exec(void *ctx, uint64_t key, const hg4_op_desc_t *ops, int n_ops, int stream) {
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c || n_ops < 0) return -1;
    if (!ops && n_ops == 0) {
        /* Fast-path direct replay of an already-captured graph by key (zero memcmp!) */
        if (c->disable_graphs) return -2;
        cudaSetDevice(c->dev);
        cudaStream_t s = get_stream(c, stream);
        for (int i = 0; i < HG4_CUDA_GRAPH_CACHE; ++i) {
            if (c->graphs[i].in_use && c->graphs[i].key == key && c->graphs[i].n_chunks > 0) {
                for (int ch = 0; ch < c->graphs[i].n_chunks; ++ch) {
                    if (cudaGraphLaunch(c->graphs[i].chunks[ch], s) != cudaSuccess) return -1;
                }
                return 0;
            }
        }
        return -2; /* Not yet captured — caller falls through to normal build+capture */
    }
    if (!ops) return -1;
    if (n_ops == 0) return 0;

    if (c->disable_graphs) {
        for (int i = 0; i < n_ops; ++i) {
            int rc = cuda_dispatch_op(ctx, &ops[i], stream);
            if (rc != 0) return rc;
        }
        return 0;
    }

    cudaSetDevice(c->dev);
    cudaStream_t s = get_stream(c, stream);

    hg4_cuda_graph_entry_t *e = NULL;
    for (int i = 0; i < HG4_CUDA_GRAPH_CACHE; ++i) {
        if (c->graphs[i].in_use && c->graphs[i].key == key) {
            e = &c->graphs[i];
            break;
        }
    }
    if (!e) {
        for (int i = 0; i < HG4_CUDA_GRAPH_CACHE; ++i) {
            if (!c->graphs[i].in_use) {
                e = &c->graphs[i];
                break;
            }
        }
        if (!e) {
            e = &c->graphs[c->graph_rr % HG4_CUDA_GRAPH_CACHE];
            c->graph_rr++;
            free_graph_entry(e);
        }
        e->in_use = 1;
        e->key = key;
        e->warmup_count = 0;
    }

    /* 2-call warmup before CUDA graph capture */
    if (e->warmup_count < 2) {
        e->warmup_count++;
        for (int i = 0; i < n_ops; ++i) {
            int rc = cuda_dispatch_op(ctx, &ops[i], stream);
            if (rc != 0) return rc;
        }
        return 0;
    }

    size_t snap_bytes = (size_t)n_ops * sizeof(hg4_op_desc_t);
    int snap_match = (e->n_chunks > 0 && e->n_ops == n_ops && e->ops_snap &&
                      memcmp(e->ops_snap, ops, snap_bytes) == 0);

    if (!snap_match) {
        int n_chunks = (n_ops + HG4_CUDA_GRAPH_CHUNK - 1) / HG4_CUDA_GRAPH_CHUNK;
        if (e->n_chunks != n_chunks) {
            for (int i = 0; i < e->n_chunks; ++i) {
                if (e->chunks[i]) cudaGraphExecDestroy(e->chunks[i]);
            }
            free(e->chunks);
            e->chunks = (cudaGraphExec_t *)calloc((size_t)n_chunks, sizeof(cudaGraphExec_t));
            if (!e->chunks) return -1;
            e->n_chunks = n_chunks;
        }

        for (int ch = 0; ch < n_chunks; ++ch) {
            int start = ch * HG4_CUDA_GRAPH_CHUNK;
            int end = start + HG4_CUDA_GRAPH_CHUNK;
            if (end > n_ops) end = n_ops;

            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                return -1;
            }
            for (int i = start; i < end; ++i) {
                if (cuda_dispatch_op(ctx, &ops[i], stream) != 0) {
                    cudaGraph_t tmp = NULL;
                    cudaStreamEndCapture(s, &tmp);
                    if (tmp) cudaGraphDestroy(tmp);
                    return -1;
                }
            }
            cudaGraph_t g = NULL;
            if (cudaStreamEndCapture(s, &g) != cudaSuccess || !g) {
                if (g) cudaGraphDestroy(g);
                return -1;
            }

            if (e->chunks[ch]) {
                cudaGraphExecUpdateResultInfo upd_info;
                memset(&upd_info, 0, sizeof(upd_info));
                cudaError_t uerr = cudaGraphExecUpdate(e->chunks[ch], g, &upd_info);
                if (uerr != cudaSuccess || upd_info.result != cudaGraphExecUpdateSuccess) {
                    cudaGraphExecDestroy(e->chunks[ch]);
                    e->chunks[ch] = NULL;
                    if (cudaGraphInstantiate(&e->chunks[ch], g, 0) != cudaSuccess) {
                        cudaGraphDestroy(g);
                        return -1;
                    }
                }
            } else {
                if (cudaGraphInstantiate(&e->chunks[ch], g, 0) != cudaSuccess) {
                    cudaGraphDestroy(g);
                    return -1;
                }
            }
            cudaGraphDestroy(g);
        }

        hg4_op_desc_t *new_snap = (hg4_op_desc_t *)realloc(e->ops_snap, snap_bytes);
        if (!new_snap) return -1;
        memcpy(new_snap, ops, snap_bytes);
        e->ops_snap = new_snap;
        e->n_ops = n_ops;
    }

    for (int ch = 0; ch < e->n_chunks; ++ch) {
        if (cudaGraphLaunch(e->chunks[ch], s) != cudaSuccess) return -1;
    }
    return 0;
}

static int cuda_event_sync(void *ctx, int stream_wait, int stream_signal) {
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c) return -1;
    cudaSetDevice(c->dev);
    int idx = (stream_signal >= 0 && stream_signal < HG4_CUDA_MAX_STREAMS) ? stream_signal : 0;
    if (!c->events[idx]) {
        if (cudaEventCreateWithFlags(&c->events[idx], cudaEventDisableTiming) != cudaSuccess) return -1;
    }
    cudaStream_t s_sig = get_stream(c, stream_signal);
    cudaStream_t s_wait = get_stream(c, stream_wait);
    if (cudaEventRecord(c->events[idx], s_sig) != cudaSuccess) return -1;
    if (cudaStreamWaitEvent(s_wait, c->events[idx], 0) != cudaSuccess) return -1;
    return 0;
}

static void cuda_synchronize(void *ctx, int stream) {
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)ctx;
    if (!c) return;
    cudaSetDevice(c->dev);
    if (stream < 0) {
        cudaDeviceSynchronize();
    } else {
        cudaStreamSynchronize(get_stream(c, stream));
    }
}

static const hg4_backend_i CUDA_VTABLE = {
    cuda_alloc_buf,
    cuda_free_buf,
    cuda_copy_async,
    cuda_supports_op,
    cuda_dispatch_op,
    cuda_graph_exec,
    cuda_event_sync,
    cuda_synchronize,
};

extern "C" int hg4_backend_cuda_init(int dev, hg4_backend_t *out) {
    if (!out) return -1;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev < 0 || dev >= count) return -1;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;

    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)calloc(1, sizeof(hg4_cuda_ctx_t));
    if (!c) return -1;
    c->dev = dev;
    const char *env = getenv("HG4_DISABLE_GRAPHS");
    c->disable_graphs = (env && strcmp(env, "1") == 0) ? 1 : 0;

    out->i = &CUDA_VTABLE;
    out->ctx = c;
    out->dev = dev;
    out->name = "cuda";
    return 0;
}

extern "C" void hg4_backend_cuda_free(hg4_backend_t *be) {
    if (!be || !be->ctx) return;
    hg4_cuda_ctx_t *c = (hg4_cuda_ctx_t *)be->ctx;
    cudaSetDevice(c->dev);
    if (c->d_xq)        { cudaFree(c->d_xq);        c->d_xq = NULL; }
    if (c->d_xsc)       { cudaFree(c->d_xsc);       c->d_xsc = NULL; }
    if (c->d_split_buf) { cudaFree(c->d_split_buf); c->d_split_buf = NULL; }
    cudaSetDevice(c->dev);
    for (int i = 0; i < HG4_CUDA_GRAPH_CACHE; ++i) {
        if (c->graphs[i].in_use) free_graph_entry(&c->graphs[i]);
    }
    for (int i = 0; i < HG4_CUDA_MAX_STREAMS; ++i) {
        if (c->events[i]) cudaEventDestroy(c->events[i]);
        if (c->streams[i]) cudaStreamDestroy(c->streams[i]);
    }
    free(c);
    memset(be, 0, sizeof(*be));
}

extern "C" int hg4_backend_init(const char *kind, int dev, hg4_backend_t *out) {
    if (!kind || !out) return -1;
    if (strcmp(kind, "cpu") == 0) {
        return hg4_backend_cpu_init(dev, out);
    }
    if (strcmp(kind, "cuda") == 0) {
        return hg4_backend_cuda_init(dev, out);
    }
    return -1;
}

extern "C" void hg4_backend_free(hg4_backend_t *be) {
    if (!be) return;
    if (be->name && strcmp(be->name, "cuda") == 0) {
        hg4_backend_cuda_free(be);
    } else if (be->name && strcmp(be->name, "cpu") == 0) {
        hg4_backend_cpu_free(be);
    } else {
        free(be->ctx);
        memset(be, 0, sizeof(*be));
    }
}
