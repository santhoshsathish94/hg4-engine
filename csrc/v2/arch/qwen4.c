/* Declarative Qwen4 Hybrid (Gated DeltaNet + Full Attention + MoE) architecture plugin. */
#include "../hg4_graph.h"
#include <stdio.h>

static const hg4_tensor_t *q4_wt(const hg4_model_t *m, uint32_t il, const char *suffix) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
    return hg4_model_tensor(m, name);
}

static int qwen4_load(hg4_model_t *m) {
    if (!m) return -1;
    if (!hg4_model_tensor(m, "token_embd.weight")) return -1;
    if (!hg4_model_tensor(m, "output_norm.weight")) return -1;
    return 0;
}

static void *qwen4_build_layer(hg4_gctx *g, uint32_t il, void *x) {
    const hg4_model_t *m = hg4_g_model(g);
    float eps = (m && m->norm_eps > 0.0f) ? m->norm_eps : 1e-6f;

    const hg4_tensor_t *attn_norm = m ? q4_wt(m, il, "attn_norm.weight") : NULL;
    void *xn = hg4_g_norm(g, x, attn_norm, eps);

    uint8_t lyr_type = (m && m->layer_types && il < m->n_layer)
                           ? m->layer_types[il]
                           : (uint8_t)HG4_LYR_ATTN;

    void *mix_out = NULL;
    if (lyr_type == (uint8_t)HG4_LYR_GDN) {
        mix_out = hg4_g_gdn(g, xn, (int)il);
    } else {
        const hg4_tensor_t *wq = m ? q4_wt(m, il, "attn_q.weight") : NULL;
        const hg4_tensor_t *wk = m ? q4_wt(m, il, "attn_k.weight") : NULL;
        const hg4_tensor_t *wv = m ? q4_wt(m, il, "attn_v.weight") : NULL;
        const hg4_tensor_t *wo = m ? q4_wt(m, il, "attn_output.weight") : NULL;
        void *q = hg4_g_linear(g, xn, wq, NULL);
        void *k = hg4_g_linear(g, xn, wk, NULL);
        void *v = hg4_g_linear(g, xn, wv, NULL);
        const hg4_tensor_t *qn = m ? q4_wt(m, il, "attn_q_norm.weight") : NULL;
        const hg4_tensor_t *kn = m ? q4_wt(m, il, "attn_k_norm.weight") : NULL;
        if (qn) q = hg4_g_norm(g, q, qn, eps);
        if (kn) k = hg4_g_norm(g, k, kn, eps);
        q = hg4_g_rope(g, q, (int)il);
        k = hg4_g_rope(g, k, (int)il);
        void *attn = hg4_g_attn(g, q, k, v, (int)il);
        mix_out = hg4_g_linear(g, attn, wo, NULL);
    }

    void *h = hg4_g_add(g, x, mix_out);

    const hg4_tensor_t *ffn_norm = m ? q4_wt(m, il, "ffn_norm.weight") : NULL;
    void *hn = hg4_g_norm(g, h, ffn_norm, eps);
    void *ffn = (m && m->n_expert > 0) ? hg4_g_moe(g, hn, (int)il)
                                       : hg4_g_ffn_swiglu(g, hn, (int)il);

    return hg4_g_add(g, h, ffn);
}

const hg4_arch_t hg4_arch_qwen4 = {
    .arch        = "qwen4",
    .load        = qwen4_load,
    .build_layer = qwen4_build_layer,
};
