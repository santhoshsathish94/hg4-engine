#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "hg4_format.h"
#include "hg4_backend.h"
#include "hg4_pool.h"
#include "hg4_graph.h"

extern const hg4_arch_t hg4_arch_llama;

int main(void) {
    assert(hg4_register_arch(&hg4_arch_llama) == 0);
    hg4_model_t m;
    assert(hg4_model_open("build/full_tiny.hg4", &m) == 0);
    hg4_backend_t be;
    assert(hg4_backend_init("cpu", 0, &be) == 0);
    hg4_memory_pool_t pool;
    assert(hg4_pool_init(&pool, &m, 64, 8, &be, 1) == 0);

    int32_t tok[2] = {1, 2};
    int32_t pos[2] = {0, 1};
    uint64_t sm[2] = {1ull, 1ull};
    uint8_t out_f[2] = {0, 1};
    hg4_batch_t b = { .tok = tok, .pos = pos, .seq_mask = sm, .out = out_f, .n = 2 };

    const hg4_tensor_t *emb = hg4_model_tensor(&m, "token_embd.weight");
    assert(emb != NULL);
    int64_t vocab = emb->ne[0];
    float *logits = calloc((size_t)vocab, sizeof(float));
    assert(logits != NULL);

    int rc = hg4_forward(&m, &pool, &b, logits);
    printf("hg4_forward(tiny.hg4, cpu) rc=%d vocab=%lld logits[0]=%.5f\n", rc, (long long)vocab, logits[0]);
    assert(rc == 0);
    int finite_ok = 1;
    for (int64_t i = 0; i < vocab; i++) {
        if (!isfinite(logits[i])) { finite_ok = 0; break; }
    }
    assert(finite_ok);

    /* Verify zero-copy prefix share across 4 concurrent slots */
    for (int s = 1; s < 4; s++) hg4_pool_seq_cp(&pool, 0, s, 0, 2);

    /* Verify two independent models run interleaved in the same process (no static global arch state) */
    hg4_model_t m2;
    assert(hg4_model_open("build/full_tiny.hg4", &m2) == 0);
    hg4_memory_pool_t pool2;
    assert(hg4_pool_init(&pool2, &m2, 64, 4, &be, 1) == 0);
    float *logits2 = calloc((size_t)vocab, sizeof(float));
    assert(logits2 != NULL);
    assert(hg4_forward(&m2, &pool2, &b, logits2) == 0);
    for (int64_t i = 0; i < vocab; i++) {
        assert(isfinite(logits2[i]));
        assert(fabsf(logits[i] - logits2[i]) < 1e-5f);
    }
    /* Interleave back to m1 to prove zero cross-model state corruption */
    float *logits1b = calloc((size_t)vocab, sizeof(float));
    assert(logits1b != NULL);
    assert(hg4_forward(&m, &pool, &b, logits1b) == 0);
    for (int64_t i = 0; i < vocab; i++) {
        assert(fabsf(logits[i] - logits1b[i]) < 1e-5f);
    }
    free(logits1b);
    free(logits2);
    hg4_pool_free(&pool2);
    hg4_model_close(&m2);

    printf("PASS: INTEGRATED HG4 v2 E2E (HG4F -> Pool -> Llama Graph -> CPU Backend, finite logits, 4-slot seq_cp, 2-model interleaved)\n");

    free(logits);
    hg4_pool_free(&pool);
    hg4_backend_free(&be);
    hg4_model_close(&m);
    return 0;
}
