#include "../../csrc/v2/hg4_backend.h"
#include "../../csrc/v2/hg4_format.h"
#include "../../csrc/v2/hg4_pool.h"
#include "../../csrc/v2/hg4_graph.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const hg4_arch_t hg4_arch_llama;

/* --- Minimal hg4_format.h lookup implementations for standalone test --- */
const hg4_kv_t *hg4_model_kv(const hg4_model_t *m, const char *key) {
    if (!m || !key || !m->kvs) return NULL;
    for (uint64_t i = 0; i < m->n_kv; ++i) {
        if (m->kvs[i].key && strcmp(m->kvs[i].key, key) == 0) {
            return &m->kvs[i];
        }
    }
    return NULL;
}

const hg4_tensor_t *hg4_model_tensor(const hg4_model_t *m, const char *name) {
    if (!m || !name || !m->tensors) return NULL;
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        if (m->tensors[i].name && strcmp(m->tensors[i].name, name) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}

/* --- Mock recording backend --- */
#define MAX_REC_OPS 512

typedef struct {
    hg4_op_desc_t ops[MAX_REC_OPS];
    int           n_ops;
    int           copy_async_calls;
    int           sync_calls;
    int           graph_exec_calls;
    int           allocs_live;
} mock_rec_t;

typedef struct {
    int         dev;
    mock_rec_t *rec;
} mock_ctx_t;

static void *mock_alloc(void *ctx, size_t bytes, size_t align, int host_pinned) {
    (void)align; (void)host_pinned;
    mock_ctx_t *mc = (mock_ctx_t *)ctx;
    mc->rec->allocs_live++;
    return calloc(1, bytes ? bytes : 1);
}

static void mock_free(void *ctx, void *buf) {
    mock_ctx_t *mc = (mock_ctx_t *)ctx;
    if (buf) {
        mc->rec->allocs_live--;
        free(buf);
    }
}

static int mock_copy_async(void *ctx, void *dst, const void *src, size_t n, hg4_cpy_t kind, int stream) {
    (void)kind; (void)stream;
    mock_ctx_t *mc = (mock_ctx_t *)ctx;
    mc->rec->copy_async_calls++;
    memcpy(dst, src, n);
    return 0;
}

static bool mock_supports_op(void *ctx, const hg4_op_desc_t *op) {
    (void)ctx; (void)op;
    return true;
}

static int mock_dispatch_op(void *ctx, const hg4_op_desc_t *op, int stream) {
    (void)stream;
    mock_ctx_t *mc = (mock_ctx_t *)ctx;
    assert(mc->rec->n_ops < MAX_REC_OPS);
    mc->rec->ops[mc->rec->n_ops++] = *op;
    return 0;
}

static int mock_graph_exec(void *ctx, uint64_t key, const hg4_op_desc_t *ops, int n_ops, int stream) {
    (void)key; (void)stream;
    mock_ctx_t *mc = (mock_ctx_t *)ctx;
    mc->rec->graph_exec_calls++;
    for (int i = 0; i < n_ops; ++i) {
        assert(mc->rec->n_ops < MAX_REC_OPS);
        mc->rec->ops[mc->rec->n_ops++] = ops[i];
    }
    return 0;
}

static int mock_event_sync(void *ctx, int w, int s) {
    (void)w; (void)s;
    mock_ctx_t *mc = (mock_ctx_t *)ctx;
    mc->rec->sync_calls++;
    return 0;
}

static void mock_sync(void *ctx, int stream) {
    (void)ctx; (void)stream;
}

static const hg4_backend_i g_mock_iface = {
    .alloc_buf   = mock_alloc,
    .free_buf    = mock_free,
    .copy_async  = mock_copy_async,
    .supports_op = mock_supports_op,
    .dispatch_op = mock_dispatch_op,
    .graph_exec  = mock_graph_exec,
    .event_sync  = mock_event_sync,
    .synchronize = mock_sync,
};

static const char *op_name(hg4_op_t op) {
    static const char *names[HG4_OP__N] = {
        "EMBED", "RMSNORM", "MATMUL_HG4R", "MATMUL_HG2R", "MATMUL_RAW",
        "ROPE", "ATTN_PAGED", "SWIGLU", "ADD", "MOE_ROUTE", "MOE_FFN",
        "GDN_STEP", "MAMBA2_STEP", "CONV1D_CAUSAL", "GET_ROWS", "COPY"
    };
    return (op >= 0 && op < HG4_OP__N) ? names[op] : "UNKNOWN";
}

static void test_pool(hg4_backend_t *be, int n_be, mock_rec_t *rec) {
    hg4_model_t m;
    memset(&m, 0, sizeof(m));
    m.n_layer   = 2;
    m.n_embd    = 128;
    m.n_head    = 4;
    m.n_head_kv = 2;

    hg4_memory_pool_t pool;
    /* Enforce n_slots <= 64 */
    assert(hg4_pool_init(&pool, &m, 256, 65, be, n_be) != 0);
    assert(hg4_pool_init(&pool, &m, 256, 0, be, n_be) != 0);
    assert(hg4_pool_init(&pool, &m, 256, 32, be, n_be) == 0);

    /* 1. Slot 0 gets 4 shared prefix tokens */
    int32_t  p_tok[4]  = {1, 2, 3, 4};
    int32_t  p_pos[4]  = {0, 1, 2, 3};
    uint64_t p_mask[4] = {1ULL, 1ULL, 1ULL, 1ULL};
    int32_t  p_cells[4];
    hg4_batch_t pb = { .tok = p_tok, .pos = p_pos, .seq_mask = p_mask, .n = 4 };
    assert(hg4_pool_find_slot(&pool, &pb, p_cells) == 0);
    assert(pool.kv_used == 4);

    /* 2. Zero-copy seq_cp to slots 1..31 (32 concurrent slots) */
    for (int s = 1; s < 32; ++s) {
        hg4_pool_seq_cp(&pool, 0, s, 0, 4);
    }
    assert(pool.kv_used == 4); /* still 4, zero-copy! */

    /* 3. Each of the 32 slots appends 2 unique decode tokens */
    for (int s = 0; s < 32; ++s) {
        int32_t  dtok[2]  = {100 + s, 200 + s};
        int32_t  dpos[2]  = {4, 5};
        uint64_t dmask[2] = {1ULL << s, 1ULL << s};
        int32_t  dcells[2];
        hg4_batch_t db = { .tok = dtok, .pos = dpos, .seq_mask = dmask, .n = 2 };
        assert(hg4_pool_find_slot(&pool, &db, dcells) == 0);
    }
    uint32_t solo_sum = 32u * 6u;
    assert(pool.kv_used == 4u + 32u * 2u);
    assert(pool.kv_used < solo_sum);

    /* 4. Non-contiguous first-fit packing check */
    hg4_pool_seq_rm(&pool, 5, 4, 5); /* free 1 cell from slot 5 */
    assert(pool.kv_used == 67);
    int32_t  ftok = 999, fpos = 4, fcell = -1;
    uint64_t fmask = 1ULL << 5;
    hg4_batch_t fb = { .tok = &ftok, .pos = &fpos, .seq_mask = &fmask, .n = 1 };
    assert(hg4_pool_find_slot(&pool, &fb, &fcell) == 0);
    assert(fcell >= 0 && pool.kv_used == 68);

    /* 5. seq_rm reclamation */
    for (int s = 1; s < 32; ++s) {
        hg4_pool_seq_rm(&pool, s, 0, -1);
    }
    /* Shared prefix (4) + slot 0's 2 unique tokens remain */
    assert(pool.kv_used == 6);
    hg4_pool_seq_rm(&pool, 0, 0, -1);
    assert(pool.kv_used == 0);

    /* 6. rs_cow copy-on-write */
    int c0 = hg4_pool_rs_cow(&pool, 0);
    assert(c0 >= 0 && pool.rs_ref[c0] == 1);
    memset((uint8_t *)pool.rs_conv[0] + (size_t)c0 * pool.rs_conv_bytes, 0xA5, pool.rs_conv_bytes);
    memset((uint8_t *)pool.rs_ssm[0]  + (size_t)c0 * pool.rs_ssm_bytes,  0x5A, pool.rs_ssm_bytes);

    hg4_pool_seq_cp(&pool, 0, 1, 0, 0);
    assert(pool.slot_tail[1] == c0 && pool.rs_ref[c0] == 2);

    int prev_copies = rec->copy_async_calls;
    int c1 = hg4_pool_rs_cow(&pool, 1);
    assert(c1 >= 0 && c1 != c0);
    assert(pool.rs_ref[c0] == 1 && pool.rs_ref[c1] == 1);
    assert(rec->copy_async_calls > prev_copies);
    assert(((uint8_t *)pool.rs_conv[0])[(size_t)c1 * pool.rs_conv_bytes] == 0xA5);
    assert(((uint8_t *)pool.rs_ssm[0])[(size_t)c1 * pool.rs_ssm_bytes] == 0x5A);

    /* Calling rs_cow when rs_ref == 1 is a no-op */
    prev_copies = rec->copy_async_calls;
    assert(hg4_pool_rs_cow(&pool, 0) == c0);
    assert(rec->copy_async_calls == prev_copies);

    /* 7. state_io round-trip */
    int32_t  stok[3] = {10, 11, 12}, spos[3] = {0, 1, 2};
    uint64_t smask[3] = {1ULL << 7, 1ULL << 7, 1ULL << 7};
    hg4_batch_t sb = { .tok = stok, .pos = spos, .seq_mask = smask, .n = 3 };
    assert(hg4_pool_find_slot(&pool, &sb, NULL) == 0);
    uint8_t iobuf[256];
    int io_bytes = hg4_pool_state_io(&pool, 7, iobuf, sizeof(iobuf), 0);
    assert(io_bytes > 0);
    hg4_pool_seq_rm(&pool, 7, 0, -1);
    assert(pool.kv_used == 0);
    assert(hg4_pool_state_io(&pool, 7, iobuf, (size_t)io_bytes, 1) == io_bytes);
    assert(pool.kv_used == 3);

    hg4_pool_free(&pool);
    assert(rec->allocs_live == 0);
    printf("[PASS] test_pool: 32 slots, zero-copy seq_cp (kv_used=68 < 192), seq_rm, rs_cow, state_io\n");
}

static void add_tensor(hg4_tensor_t *arr, uint64_t *idx, const char *name,
                       int64_t ne0, int64_t ne1, uint32_t dtype, void *data) {
    hg4_tensor_t *t = &arr[(*idx)++];
    memset(t, 0, sizeof(*t));
    t->name  = (char *)name;
    t->n_dims = 2;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->dtype = dtype;
    t->data  = data;
}

static void test_graph_llama_2gpu(hg4_backend_t *be, int n_be, mock_rec_t *rec) {
    assert(hg4_register_arch(&hg4_arch_llama) == 0);
    assert(hg4_find_arch("llama") == &hg4_arch_llama);

    static uint8_t dummy_w[64];
    hg4_tensor_t tensors[64];
    uint64_t nt = 0;

    /* Tied output: omit output.weight, provide token_embd.weight */
    add_tensor(tensors, &nt, "token_embd.weight", 128, 32000, HG4_DTYPE_HG4R, dummy_w);
    add_tensor(tensors, &nt, "output_norm.weight", 128, 1, HG4_DTYPE_RAW0_F32, dummy_w);

    const char *l0_names[] = {
        "blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
        "blk.0.attn_v.weight", "blk.0.attn_q.bias", "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight", "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight"
    };
    const char *l1_names[] = {
        "blk.1.attn_norm.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight",
        "blk.1.attn_v.weight", "blk.1.attn_output.weight",
        "blk.1.ffn_norm.weight", "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight",
        "blk.1.ffn_down.weight"
    };
    for (size_t i = 0; i < sizeof(l0_names) / sizeof(l0_names[0]); ++i) {
        add_tensor(tensors, &nt, l0_names[i], 128, 128, HG4_DTYPE_HG4R, dummy_w);
    }
    for (size_t i = 0; i < sizeof(l1_names) / sizeof(l1_names[0]); ++i) {
        add_tensor(tensors, &nt, l1_names[i], 128, 128, HG4_DTYPE_HG4R, dummy_w);
    }

    hg4_kv_t kvs[1];
    memset(kvs, 0, sizeof(kvs));
    kvs[0].key   = "llama.attention.sliding_window";
    kvs[0].type  = HG4_KV_U64;
    kvs[0].v.u64 = 512;

    hg4_model_t m;
    memset(&m, 0, sizeof(m));
    snprintf(m.arch, sizeof(m.arch), "llama");
    m.n_layer    = 2;
    m.n_embd     = 128;
    m.n_head     = 4;
    m.n_head_kv  = 2;
    m.n_ff       = 256;
    m.rope_theta = 10000.0f;
    m.norm_eps   = 1e-5f;
    m.kvs        = kvs;
    m.n_kv       = 1;
    m.tensors    = tensors;
    m.n_tensors  = nt;

    assert(hg4_arch_llama.load(&m) == 0);
    assert(m.layer_types != NULL && m.layer_types[0] == HG4_LYR_SWA && m.layer_types[1] == HG4_LYR_SWA);

    hg4_memory_pool_t pool;
    assert(hg4_pool_init(&pool, &m, 128, 8, be, n_be) == 0);

    rec->n_ops = 0;
    rec->sync_calls = 0;
    int32_t  tok[3]  = {11, 22, 33};
    int32_t  pos[3]  = {0, 1, 2};
    uint64_t mask[3] = {1ULL, 1ULL, 1ULL};
    hg4_batch_t b = { .tok = tok, .pos = pos, .seq_mask = mask, .n = 3 };

    assert(hg4_forward(&m, &pool, &b, NULL) == 0);

    /* Verify expected op trace:
     * 0: EMBED (dev 0, bucketed 3 -> 4)
     * Layer 0 (dev 0) with QK-norm (2 extra RMSNORM) + SWA flag
     * Automatic P2P COPY (dev 0 -> dev 1)
     * Layer 1 (dev 1)
     * Automatic P2P COPY (dev 1 -> dev 0)
     * output_norm (dev 0) + tied output MATMUL_HG4R (dev 0)
     */
    assert(rec->n_ops > 0);
    assert(rec->ops[0].op == HG4_OP_EMBED && rec->ops[0].dev == 0 && rec->ops[0].ip[1] == 4);

    int p2p_0_to_1 = 0, p2p_1_to_0 = 0, swa_seen = 0, dev0_ops = 0, dev1_ops = 0;
    for (int i = 0; i < rec->n_ops; ++i) {
        if (rec->ops[i].dev == 0) dev0_ops++;
        if (rec->ops[i].dev == 1) dev1_ops++;
        if (rec->ops[i].op == HG4_OP_ATTN_PAGED && rec->ops[i].ip[1] == HG4_LYR_SWA) {
            swa_seen++;
        }
        if (rec->ops[i].op == HG4_OP_COPY && rec->ops[i].ip[2] == HG4_CPY_P2P) {
            if (rec->ops[i].ip[0] == 0 && rec->ops[i].ip[1] == 1) p2p_0_to_1++;
            if (rec->ops[i].ip[0] == 1 && rec->ops[i].ip[1] == 0) p2p_1_to_0++;
        }
    }
    assert(dev0_ops > 0 && dev1_ops > 0);
    assert(swa_seen == 2);
    assert(p2p_0_to_1 == 1);
    assert(p2p_1_to_0 == 1);
    assert(rec->sync_calls >= 2);
    assert(rec->ops[rec->n_ops - 1].op == HG4_OP_MATMUL_HG4R &&
           rec->ops[rec->n_ops - 1].dev == 0 &&
           rec->ops[rec->n_ops - 1].src[1] == dummy_w);

    printf("[PASS] test_graph_llama_2gpu: n_ops=%d (dev0=%d, dev1=%d, p2p_0->1=%d, p2p_1->0=%d, swa=%d, bucket=4)\n",
           rec->n_ops, dev0_ops, dev1_ops, p2p_0_to_1, p2p_1_to_0, swa_seen);
    printf("       op trace:");
    for (int i = 0; i < rec->n_ops; ++i) {
        printf(" %s@d%d", op_name(rec->ops[i].op), rec->ops[i].dev);
    }
    printf("\n");

    hg4_pool_free(&pool);
    free(m.layer_types);
    assert(rec->allocs_live == 0);
}

int main(void) {
    mock_rec_t rec;
    memset(&rec, 0, sizeof(rec));
    mock_ctx_t ctxs[2] = { { .dev = 0, .rec = &rec }, { .dev = 1, .rec = &rec } };
    hg4_backend_t be[2] = {
        { .i = &g_mock_iface, .ctx = &ctxs[0], .dev = 0, .name = "mock0" },
        { .i = &g_mock_iface, .ctx = &ctxs[1], .dev = 1, .name = "mock1" },
    };

    test_pool(be, 2, &rec);
    test_graph_llama_2gpu(be, 2, &rec);
    printf("ALL TESTS PASSED\n");
    return 0;
}
