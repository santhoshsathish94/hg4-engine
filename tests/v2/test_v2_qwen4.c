/* ASAN-verified E2E test for Qwen4 Hybrid (Layer 0 GDN + Layer 1 Attn + 4-expert top-2 MoE). */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "hg4_format.h"
#include "hg4_backend.h"
#include "hg4_pool.h"
#include "hg4_graph.h"

extern const hg4_arch_t hg4_arch_qwen4;

int main(void) {
    assert(hg4_register_arch(&hg4_arch_qwen4) == 0);
    hg4_model_t m;
    assert(hg4_model_open("build/tiny_qwen4.hg4", &m) == 0);
    assert(m.n_layer == 2);
    assert(m.n_expert == 4);
    assert(m.n_expert_used == 2);
    assert(m.layer_types != NULL && m.layer_types[0] == HG4_LYR_GDN && m.layer_types[1] == HG4_LYR_ATTN);

    hg4_backend_t be;
    assert(hg4_backend_init("cpu", 0, &be) == 0);
    hg4_memory_pool_t pool;
    assert(hg4_pool_init(&pool, &m, 64, 4, &be, 1) == 0);

    const hg4_tensor_t *emb = hg4_model_tensor(&m, "token_embd.weight");
    assert(emb != NULL);
    int64_t vocab = emb->ne[0];
    float *logits1 = calloc((size_t)vocab, sizeof(float));
    float *logits2 = calloc((size_t)vocab, sizeof(float));
    assert(logits1 && logits2);

    int32_t tok1[2] = {1, 3}, pos1[2] = {0, 1};
    uint64_t sm1[2] = {1ull, 1ull};
    uint8_t out1[2] = {0, 1};
    hg4_batch_t b1 = { .tok = tok1, .pos = pos1, .seq_mask = sm1, .out = out1, .n = 2 };
    assert(hg4_forward(&m, &pool, &b1, logits1) == 0);

    /* Next decode step updates GDN recurrent state & KV cache */
    int32_t tok2[1] = {5}, pos2[1] = {2};
    uint64_t sm2[1] = {1ull};
    uint8_t out2[1] = {1};
    hg4_batch_t b2 = { .tok = tok2, .pos = pos2, .seq_mask = sm2, .out = out2, .n = 1 };
    assert(hg4_forward(&m, &pool, &b2, logits2) == 0);

    float max_diff = 0.0f;
    for (int64_t i = 0; i < vocab; ++i) {
        assert(isfinite(logits1[i]));
        assert(isfinite(logits2[i]));
        float d = fabsf(logits1[i] - logits2[i]);
        if (d > max_diff) max_diff = d;
    }
    assert(max_diff > 1e-5f);
    printf("PASS: QWEN4 HYBRID GDN+ATTN+MOE E2E (vocab=%lld, step1[0]=%.5f, step2[0]=%.5f, diff=%.5f)\n",
           (long long)vocab, logits1[0], logits2[0], max_diff);

    free(logits1);
    free(logits2);
    hg4_pool_free(&pool);
    hg4_backend_free(&be);
    hg4_model_close(&m);
    return 0;
}
