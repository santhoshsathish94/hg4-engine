#include "hg4_backend.h"
#include "hg4_format.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float TEST_LUT16_NORM[16] = {
    -127.0f / 127.0f, -96.0f / 127.0f, -75.0f / 127.0f, -58.0f / 127.0f,
     -44.0f / 127.0f, -31.0f / 127.0f, -18.0f / 127.0f,  -6.0f / 127.0f,
       6.0f / 127.0f,  18.0f / 127.0f,  31.0f / 127.0f,  44.0f / 127.0f,
      58.0f / 127.0f,  75.0f / 127.0f,  96.0f / 127.0f, 127.0f / 127.0f
};

static uint16_t f32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = ((int32_t)((u >> 23) & 0xFFu)) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void ref_fwht16_norm(float x[16]) {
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

static int closef(float a, float b, float tol) {
    return fabsf(a - b) <= tol;
}

static void test_rmsnorm(const hg4_backend_t *be) {
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float w[4] = {1.0f, 0.5f, 2.0f, 1.0f};
    float y[4] = {0};
    hg4_op_desc_t op = {0};
    op.op = HG4_OP_RMSNORM;
    op.dst = y;
    op.src[0] = x;
    op.src[1] = w;
    op.ne[0] = 4;
    op.ne[1] = 1;
    op.fp[0] = 1e-6f;
    assert(be->i->supports_op(be->ctx, &op));
    assert(be->i->dispatch_op(be->ctx, &op, 0) == 0);
    float rms = sqrtf((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        assert(closef(y[i], (x[i] / rms) * w[i], 1e-5f));
    }
    printf("[PASS] HG4_OP_RMSNORM\n");
}

static void test_rope(const hg4_backend_t *be) {
    float x[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float y[4] = {0};
    int32_t pos[1] = {3};
    hg4_op_desc_t op = {0};
    op.op = HG4_OP_ROPE;
    op.dst = y;
    op.src[0] = x;
    op.src[1] = pos;
    op.ne[0] = 4;
    op.ne[1] = 1;
    op.ne[2] = 1;
    op.fp[0] = 10000.0f;
    op.ip[0] = 4;
    op.ip[1] = 0; /* interleaved */
    assert(be->i->supports_op(be->ctx, &op));
    assert(be->i->dispatch_op(be->ctx, &op, 0) == 0);
    float ang0 = 3.0f * 1.0f;
    float ang1 = 3.0f * powf(10000.0f, -0.5f);
    assert(closef(y[0], cosf(ang0), 1e-5f));
    assert(closef(y[1], sinf(ang0), 1e-5f));
    assert(closef(y[2], -sinf(ang1), 1e-5f));
    assert(closef(y[3], cosf(ang1), 1e-5f));
    printf("[PASS] HG4_OP_ROPE\n");
}

static void test_swiglu(const hg4_backend_t *be) {
    float g[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    float u[4] = {2.0f, 3.0f, 4.0f, 0.5f};
    float y[4] = {0};
    hg4_op_desc_t op = {0};
    op.op = HG4_OP_SWIGLU;
    op.dst = y;
    op.src[0] = g;
    op.src[1] = u;
    op.ne[0] = 4;
    op.ne[1] = 1;
    assert(be->i->dispatch_op(be->ctx, &op, 0) == 0);
    for (int i = 0; i < 4; ++i) {
        float exp_val = (g[i] / (1.0f + expf(-g[i]))) * u[i];
        assert(closef(y[i], exp_val, 1e-5f));
    }
    printf("[PASS] HG4_OP_SWIGLU\n");
}

static void test_add_copy_embed(const hg4_backend_t *be) {
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    float y[4] = {0};
    hg4_op_desc_t add_op = {0};
    add_op.op = HG4_OP_ADD;
    add_op.dst = y;
    add_op.src[0] = a;
    add_op.src[1] = b;
    add_op.ne[0] = 4;
    add_op.ne[1] = 1;
    assert(be->i->dispatch_op(be->ctx, &add_op, 0) == 0);
    for (int i = 0; i < 4; ++i) assert(closef(y[i], a[i] + b[i], 1e-6f));

    float cpy[4] = {0};
    hg4_op_desc_t copy_op = {0};
    copy_op.op = HG4_OP_COPY;
    copy_op.dst = cpy;
    copy_op.src[0] = y;
    copy_op.ne[0] = 4;
    copy_op.dtype = HG4_DTYPE_RAW0_F32;
    assert(be->i->dispatch_op(be->ctx, &copy_op, 0) == 0);
    for (int i = 0; i < 4; ++i) assert(closef(cpy[i], y[i], 1e-6f));

    float emb_table[3 * 2] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    int32_t tok[2] = {2, 0};
    float emb_out[2 * 2] = {0};
    hg4_op_desc_t emb_op = {0};
    emb_op.op = HG4_OP_EMBED;
    emb_op.dst = emb_out;
    emb_op.src[0] = tok;
    emb_op.src[1] = emb_table;
    emb_op.ne[0] = 2;
    emb_op.ne[1] = 2;
    emb_op.ne[2] = 3;
    emb_op.dtype = HG4_DTYPE_RAW0_F32;
    assert(be->i->dispatch_op(be->ctx, &emb_op, 0) == 0);
    assert(closef(emb_out[0], 5.0f, 1e-6f) && closef(emb_out[1], 6.0f, 1e-6f));
    assert(closef(emb_out[2], 1.0f, 1e-6f) && closef(emb_out[3], 2.0f, 1e-6f));
    printf("[PASS] HG4_OP_ADD, HG4_OP_COPY, HG4_OP_EMBED\n");
}

static void test_matmul_raw(const hg4_backend_t *be) {
    float x[2 * 3] = {1.0f, 2.0f, 3.0f,  -1.0f, 0.5f, 2.0f};
    float w[2 * 3] = {1.0f, 0.0f, -1.0f,  2.0f, 1.0f, 0.5f};
    float bias[2] = {0.5f, -0.5f};
    float y[2 * 2] = {0};
    hg4_op_desc_t op = {0};
    op.op = HG4_OP_MATMUL_RAW;
    op.dst = y;
    op.src[0] = x;
    op.src[1] = w;
    op.src[2] = bias;
    op.ne[0] = 2; /* N */
    op.ne[1] = 2; /* M */
    op.ne[2] = 3; /* K */
    op.dtype = HG4_DTYPE_RAW0_F32;
    assert(be->i->dispatch_op(be->ctx, &op, 0) == 0);
    assert(closef(y[0], (1*1 + 2*0 + 3*-1) + 0.5f, 1e-5f));
    assert(closef(y[1], (1*2 + 2*1 + 3*0.5f) - 0.5f, 1e-5f));
    assert(closef(y[2], (-1*1 + 0.5f*0 + 2*-1) + 0.5f, 1e-5f));
    assert(closef(y[3], (-1*2 + 0.5f*1 + 2*0.5f) - 0.5f, 1e-5f));
    printf("[PASS] HG4_OP_MATMUL_RAW\n");
}

static void test_matmul_hg4r(const hg4_backend_t *be) {
    /* M=1, N=2, K=16 */
    float x[16];
    float w_plain[2][16];
    for (int k = 0; k < 16; ++k) {
        x[k] = 0.1f * (float)(k - 7);
        w_plain[0][k] = 0.25f * sinf((float)k * 0.7f);
        w_plain[1][k] = 0.30f * cosf((float)k * 0.5f);
    }

    uint8_t w_hg4r[2 * 10];
    for (int n = 0; n < 2; ++n) {
        float w_rot[16];
        memcpy(w_rot, w_plain[n], sizeof(w_rot));
        ref_fwht16_norm(w_rot);
        float max_abs = 0.0f;
        for (int k = 0; k < 16; ++k) {
            float a = fabsf(w_rot[k]);
            if (a > max_abs) max_abs = a;
        }
        if (max_abs < 1e-6f) max_abs = 1e-6f;
        uint16_t s16 = f32_to_fp16(max_abs);
        uint8_t *blk = w_hg4r + n * 10;
        blk[0] = (uint8_t)(s16 & 0xFFu);
        blk[1] = (uint8_t)(s16 >> 8);
        for (int j = 0; j < 8; ++j) {
            uint8_t q[2] = {0, 0};
            for (int sub = 0; sub < 2; ++sub) {
                float target = w_rot[2 * j + sub] / max_abs;
                int best = 0;
                float best_err = 1e30f;
                for (int idx = 0; idx < 16; ++idx) {
                    float err = fabsf(TEST_LUT16_NORM[idx] - target);
                    if (err < best_err) { best_err = err; best = idx; }
                }
                q[sub] = (uint8_t)best;
            }
            blk[2 + j] = (uint8_t)((q[0] & 0x0Fu) | ((q[1] & 0x0Fu) << 4));
        }
    }

    float y[2] = {0};
    hg4_op_desc_t op = {0};
    op.op = HG4_OP_MATMUL_HG4R;
    op.dst = y;
    op.src[0] = x;
    op.src[1] = w_hg4r;
    op.ne[0] = 2;  /* N */
    op.ne[1] = 1;  /* M */
    op.ne[2] = 16; /* K */
    assert(be->i->dispatch_op(be->ctx, &op, 0) == 0);

    for (int n = 0; n < 2; ++n) {
        float ref = 0.0f;
        for (int k = 0; k < 16; ++k) ref += x[k] * w_plain[n][k];
        assert(closef(y[n], ref, 0.15f));
    }
    printf("[PASS] HG4_OP_MATMUL_HG4R\n");
}

static void test_attn_paged(const hg4_backend_t *be) {
    /* M=1, n_head=2, n_head_kv=1 (GQA), head_dim=2, kv_len=2 */
    float q[4] = {1.0f, 0.0f,  0.0f, 1.0f};
    float k[4] = {1.0f, 0.0f,  0.0f, 1.0f}; /* [kv_len=2, n_head_kv=1, head_dim=2] */
    float v[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    int32_t q_pos[1] = {1};
    float out[4] = {0};

    hg4_op_desc_t op = {0};
    op.op = HG4_OP_ATTN_PAGED;
    op.dst = out;
    op.src[0] = q;
    op.src[1] = k;
    op.src[2] = v;
    op.src[3] = q_pos;
    op.ne[0] = 2; /* head_dim */
    op.ne[1] = 2; /* n_head */
    op.ne[2] = 1; /* n_head_kv */
    op.ne[3] = 1; /* M */
    op.ip[0] = 2; /* kv_len */
    op.fp[0] = 1.0f / sqrtf(2.0f);
    assert(be->i->dispatch_op(be->ctx, &op, 0) == 0);

    float s = 1.0f / sqrtf(2.0f);
    float w0 = expf(s) / (expf(s) + 1.0f);
    float w1 = 1.0f / (expf(s) + 1.0f);
    assert(closef(out[0], w0 * 10.0f + w1 * 30.0f, 1e-4f));
    assert(closef(out[1], w0 * 20.0f + w1 * 40.0f, 1e-4f));
    /* head 1: q=(0,1), k0=(1,0)->0, k1=(0,1)->s */
    assert(closef(out[2], w1 * 10.0f + w0 * 30.0f, 1e-4f));
    assert(closef(out[3], w1 * 20.0f + w0 * 40.0f, 1e-4f));
    printf("[PASS] HG4_OP_ATTN_PAGED\n");
}

static void test_graph_exec(const hg4_backend_t *be) {
    float *buf_x = (float *)be->i->alloc_buf(be->ctx, 4 * sizeof(float), 64, 0);
    float *buf_norm = (float *)be->i->alloc_buf(be->ctx, 4 * sizeof(float), 64, 0);
    float *buf_out = (float *)be->i->alloc_buf(be->ctx, 4 * sizeof(float), 64, 0);
    assert(buf_x && buf_norm && buf_out);

    float x_host[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    assert(be->i->copy_async(be->ctx, buf_x, x_host, sizeof(x_host), HG4_CPY_H2D, 0) == 0);

    hg4_op_desc_t ops[2];
    memset(ops, 0, sizeof(ops));
    ops[0].op = HG4_OP_RMSNORM;
    ops[0].dst = buf_norm;
    ops[0].src[0] = buf_x;
    ops[0].ne[0] = 4;
    ops[0].ne[1] = 1;
    ops[0].fp[0] = 1e-6f;

    ops[1].op = HG4_OP_ADD;
    ops[1].dst = buf_out;
    ops[1].src[0] = buf_norm;
    ops[1].src[1] = buf_x;
    ops[1].ne[0] = 4;
    ops[1].ne[1] = 1;

    assert(be->i->graph_exec(be->ctx, 0xCAFEBABEULL, ops, 2, 0) == 0);
    assert(be->i->event_sync(be->ctx, 0, 0) == 0);
    be->i->synchronize(be->ctx, 0);

    for (int i = 0; i < 4; ++i) assert(closef(buf_out[i], 2.0f, 1e-5f));

    be->i->free_buf(be->ctx, buf_x);
    be->i->free_buf(be->ctx, buf_norm);
    be->i->free_buf(be->ctx, buf_out);
    printf("[PASS] graph_exec + alloc/free/copy/sync\n");
}

int main(void) {
    hg4_backend_t be;
    assert(hg4_backend_init("cpu", 0, &be) == 0);
    assert(strcmp(be.name, "cpu") == 0);

    test_rmsnorm(&be);
    test_rope(&be);
    test_swiglu(&be);
    test_add_copy_embed(&be);
    test_matmul_raw(&be);
    test_matmul_hg4r(&be);
    test_attn_paged(&be);
    test_graph_exec(&be);

    hg4_backend_free(&be);
    printf("ALL CPU BACKEND TESTS PASSED!\n");
    return 0;
}
