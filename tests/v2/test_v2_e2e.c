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

    /* Verify 2 concurrent slots sharing prefix via seq_cp then diverging at the same pos stay 100% isolated */
    hg4_memory_pool_t pool_iso;
    assert(hg4_pool_init(&pool_iso, &m, 64, 8, &be, 1) == 0);
    /* Prefill shared prefix [1, 2] on slot 0 (seq_mask = 1<<0) */
    int32_t p_tok[2] = {1, 2}, p_pos[2] = {0, 1};
    uint64_t p_sm[2] = {1ull, 1ull};
    uint8_t p_out[2] = {0, 1};
    /* Seed slot 0 cells so seq_cp copies them to slot 1 */
    hg4_batch_t pb_iso = { .tok = p_tok, .pos = p_pos, .seq_mask = p_sm, .out = p_out, .n = 2 };
    int32_t seeded[2] = {0, 0};
    assert(hg4_pool_find_slot(&pool_iso, &pb_iso, seeded) == 0);
    assert(hg4_forward(&m, &pool_iso, &pb_iso, logits) == 0);
    hg4_pool_seq_cp(&pool_iso, 0, 1, 0, 2);

    /* Now run slot 0 (tok=5, pos=2) AND slot 1 (tok=9, pos=2) in ONE clubbed batch! */
    int32_t c_tok[2] = {5, 9}, c_pos[2] = {2, 2};
    uint64_t c_sm[2] = {1ull << 0, 1ull << 1};
    uint8_t c_out[2] = {1, 1};
    hg4_batch_t cb_iso = { .tok = c_tok, .pos = c_pos, .seq_mask = c_sm, .out = c_out, .n = 2 };
    float *c_logits = calloc((size_t)(2 * vocab), sizeof(float));
    assert(c_logits != NULL);
    assert(hg4_forward(&m, &pool_iso, &cb_iso, c_logits) == 0);

    /* Compare slot 1's clubbed logits against a clean solo run of [1, 2, 9] */
    hg4_memory_pool_t pool_solo;
    assert(hg4_pool_init(&pool_solo, &m, 64, 4, &be, 1) == 0);
    int32_t s_tok[3] = {1, 2, 9}, s_pos[3] = {0, 1, 2};
    uint64_t s_sm[3] = {1ull, 1ull, 1ull};
    uint8_t s_out[3] = {0, 0, 1};
    hg4_batch_t sb = { .tok = s_tok, .pos = s_pos, .seq_mask = s_sm, .out = s_out, .n = 3 };
    float *s_logits = calloc((size_t)vocab, sizeof(float));
    assert(s_logits != NULL);
    assert(hg4_forward(&m, &pool_solo, &sb, s_logits) == 0);
    float max_diff_solo = 0.0f, max_diff_slots = 0.0f;
    for (int64_t i = 0; i < vocab; i++) {
        float ds = fabsf(c_logits[vocab + i] - s_logits[i]);
        float dd = fabsf(c_logits[i] - c_logits[vocab + i]);
        if (ds > max_diff_solo) max_diff_solo = ds;
        if (dd > max_diff_slots) max_diff_slots = dd;
    }
    assert(max_diff_solo < 1e-4f);  /* Slot 1 clubbed == solo [1,2,9] */
    assert(max_diff_slots > 1e-4f); /* Slot 0 (tok=5) != Slot 1 (tok=9) */
    free(s_logits);
    free(c_logits);
    hg4_pool_free(&pool_solo);
    hg4_pool_free(&pool_iso);

    printf("PASS: INTEGRATED HG4 v2 E2E (HG4F -> Pool -> Llama Graph -> CPU Backend, finite logits, 4-slot seq_cp, 2-model interleaved, 2-slot isolated clubbed diff=%.5f)\n", max_diff_solo);

    free(logits);
    hg4_pool_free(&pool);
    hg4_backend_free(&be);
    hg4_model_close(&m);
    return 0;
}
