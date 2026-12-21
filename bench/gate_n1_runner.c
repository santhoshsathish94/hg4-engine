/* Reproducible HG4 v2 Gate N=1 greedy runner (CPU or CUDA, Graph vs No-Graph). */
#define _POSIX_C_SOURCE 200809L
#include "hg4_format.h"
#include "hg4_backend.h"
#include "hg4_pool.h"
#include "hg4_graph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern const hg4_arch_t hg4_arch_llama;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int argmax_f32(const float *v, int n, float *max_out) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    if (max_out) *max_out = bv;
    return best;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.hg4 <cpu|cuda> <dev> <n_gen> <tok0> [tok1 ...]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    const char *kind = argv[2];
    int dev = atoi(argv[3]);
    int n_gen = atoi(argv[4]);
    int n_prompt = argc - 5;
    if (n_prompt <= 0) return 1;

    hg4_register_arch(&hg4_arch_llama);
    hg4_model_t m;
    if (hg4_model_open(path, &m) != 0) { fprintf(stderr, "hg4_model_open failed\n"); return 2; }
    const hg4_tensor_t *emb = hg4_model_tensor(&m, "token_embd.weight");
    int vocab = (int)(emb ? emb->ne[0] : 128256);

    hg4_backend_t be;
    if (hg4_backend_init(kind, dev, &be) != 0) {
        fprintf(stderr, "hg4_backend_init(%s, %d) failed\n", kind, dev);
        return 3;
    }

    hg4_memory_pool_t pool;
    if (hg4_pool_init(&pool, &m, 2048, 4, &be, 1) != 0) { fprintf(stderr, "pool init failed\n"); return 4; }

    int32_t  *ptoks = (int32_t *)malloc((size_t)n_prompt * sizeof(int32_t));
    int32_t  *ppos  = (int32_t *)malloc((size_t)n_prompt * sizeof(int32_t));
    uint64_t *pmask = (uint64_t *)malloc((size_t)n_prompt * sizeof(uint64_t));
    uint8_t  *pout  = (uint8_t *)calloc((size_t)n_prompt, 1);
    for (int i = 0; i < n_prompt; ++i) {
        ptoks[i] = atoi(argv[5 + i]);
        ppos[i]  = i;
        pmask[i] = 1ULL;
    }
    pout[n_prompt - 1] = 1;

    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    hg4_batch_t pb = { ptoks, ppos, pmask, pout, (uint32_t)n_prompt };

    double t0 = now_s();
    if (hg4_forward(&m, &pool, &pb, logits) != 0) { fprintf(stderr, "prefill failed\n"); return 5; }
    double t_prefill = now_s() - t0;

    float maxv = 0.0f;
    int next_tok = argmax_f32(logits, vocab, &maxv);
    printf("PREFILL_MS=%.1f FIRST_TOK=%d MAX_LOGIT=%.4f\nTOKENS: %d", t_prefill * 1000.0, next_tok, maxv, next_tok);

    double td0 = now_s();
    int cur_pos = n_prompt;
    int gen_count = 1;
    for (int g = 1; g < n_gen; ++g) {
        int32_t tok1 = next_tok;
        int32_t pos1 = cur_pos++;
        uint64_t m1 = 1ULL;
        uint8_t o1 = 1;
        hg4_batch_t db = { &tok1, &pos1, &m1, &o1, 1 };
        if (hg4_forward(&m, &pool, &db, logits) != 0) { fprintf(stderr, "decode failed at %d\n", g); return 6; }
        next_tok = argmax_f32(logits, vocab, &maxv);
        printf(" %d", next_tok);
        gen_count++;
        if (next_tok == 128001 || next_tok == 128009 || next_tok == 2) break;
    }
    double td = now_s() - td0;
    printf("\nDECODE_TOKS=%d DECODE_S=%.3f TOK_PER_S=%.2f\n",
           gen_count - 1, td, (gen_count - 1) / (td > 1e-6 ? td : 1e-6));

    free(logits); free(ptoks); free(ppos); free(pmask); free(pout);
    hg4_pool_free(&pool);
    hg4_backend_free(&be);
    hg4_model_close(&m);
    return 0;
}
