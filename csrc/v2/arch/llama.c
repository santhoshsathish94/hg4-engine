#include "../hg4_graph.h"
#include <stdio.h>
#include <stdlib.h>

/* Access model tensor helper via gctx's model? We only use hg4_g_* primitives + hg4_model_tensor */
static const hg4_tensor_t *wt(const hg4_model_t *m, uint32_t il, const char *suffix) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
    return hg4_model_tensor(m, name);
}

/* Note: hg4_arch_t.build_layer receives (hg4_gctx *g, uint32_t il, void *x).
 * To look up layer tensors without exposing hg4_gctx internals, llama_load caches
 * the active model pointer, or we can pass NULL-safe tensor lookups.
 * Wait: in C11, llama_load(m) is called on model load; let's store m in g_llama_model
 * or look up via a small static array? Better: hg4_gctx's first member is `const hg4_model_t *m`!
 * Wait: let's NOT rely on struct layout punning! Let's store `static const hg4_model_t *g_llama_m`
 * set in `llama_load(m)`, AND also allow `llama_set_model` if needed. */
static const hg4_model_t *g_llama_m = NULL;

static int llama_load(hg4_model_t *m) {
    if (!m) return -1;
    g_llama_m = m;

    if (!hg4_model_tensor(m, "token_embd.weight")) return -1;
    if (!hg4_model_tensor(m, "output_norm.weight")) return -1;
    /* Tied output fallback: output.weight is optional if token_embd.weight exists */

    const hg4_kv_t *swa = hg4_model_kv(m, "llama.attention.sliding_window");
    if (!swa) swa = hg4_model_kv(m, "sliding_window");
    if (swa && ((swa->type == HG4_KV_U64 && swa->v.u64 > 0) ||
                (swa->type == HG4_KV_I64 && swa->v.i64 > 0))) {
        if (!m->layer_types && m->n_layer > 0) {
            m->layer_types = (uint8_t *)calloc(m->n_layer, sizeof(uint8_t));
        }
        if (m->layer_types) {
            for (uint32_t i = 0; i < m->n_layer; ++i) {
                m->layer_types[i] = (uint8_t)HG4_LYR_SWA;
            }
        }
    }
    return 0;
}

static void *llama_build_layer(hg4_gctx *g, uint32_t il, void *x) {
    const hg4_model_t *m = g_llama_m;
    float eps = (m && m->norm_eps > 0.0f) ? m->norm_eps : 1e-5f;

    const hg4_tensor_t *attn_norm = m ? wt(m, il, "attn_norm.weight") : NULL;
    void *xn = hg4_g_norm(g, x, attn_norm, eps);

    const hg4_tensor_t *wq = m ? wt(m, il, "attn_q.weight") : NULL;
    const hg4_tensor_t *wk = m ? wt(m, il, "attn_k.weight") : NULL;
    const hg4_tensor_t *wv = m ? wt(m, il, "attn_v.weight") : NULL;
    const hg4_tensor_t *bq = m ? wt(m, il, "attn_q.bias") : NULL;
    const hg4_tensor_t *bk = m ? wt(m, il, "attn_k.bias") : NULL;
    const hg4_tensor_t *bv = m ? wt(m, il, "attn_v.bias") : NULL;

    void *q = hg4_g_linear(g, xn, wq, bq);
    void *k = hg4_g_linear(g, xn, wk, bk);
    void *v = hg4_g_linear(g, xn, wv, bv);

    const hg4_tensor_t *qn = m ? wt(m, il, "attn_q_norm.weight") : NULL;
    const hg4_tensor_t *kn = m ? wt(m, il, "attn_k_norm.weight") : NULL;
    if (qn) q = hg4_g_norm(g, q, qn, eps);
    if (kn) k = hg4_g_norm(g, k, kn, eps);

    q = hg4_g_rope(g, q, (int)il);
    k = hg4_g_rope(g, k, (int)il);

    void *attn = hg4_g_attn(g, q, k, v, (int)il);

    const hg4_tensor_t *wo = m ? wt(m, il, "attn_output.weight") : NULL;
    const hg4_tensor_t *bo = m ? wt(m, il, "attn_output.bias") : NULL;
    void *attn_out = hg4_g_linear(g, attn, wo, bo);

    void *h = hg4_g_add(g, x, attn_out);

    const hg4_tensor_t *ffn_norm = m ? wt(m, il, "ffn_norm.weight") : NULL;
    void *hn  = hg4_g_norm(g, h, ffn_norm, eps);
    void *ffn = hg4_g_ffn_swiglu(g, hn, (int)il);

    return hg4_g_add(g, h, ffn);
}

const hg4_arch_t hg4_arch_llama = {
    .arch        = "llama",
    .load        = llama_load,
    .build_layer = llama_build_layer,
};
