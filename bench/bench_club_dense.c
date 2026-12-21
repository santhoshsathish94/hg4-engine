/* Reproducible HG4 v2 clubbed dense decode benchmark (B=1..64). */
#define _POSIX_C_SOURCE 200809L
#include "hg4_format.h"
#include "hg4_backend.h"
#include "hg4_pool.h"
#include "hg4_graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern const hg4_arch_t hg4_arch_llama;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.hg4 <dev> <batch_B> [steps=24]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int dev = atoi(argv[2]);
    int B = atoi(argv[3]);
    int steps = (argc >= 5) ? atoi(argv[4]) : 24;

    hg4_register_arch(&hg4_arch_llama);
    hg4_model_t m;
    if (hg4_model_open(path, &m) != 0) { fprintf(stderr, "open failed\n"); return 2; }
    const hg4_tensor_t *emb = hg4_model_tensor(&m, "token_embd.weight");
    int vocab = (int)(emb ? emb->ne[0] : 128256);

    hg4_backend_t be;
    if (hg4_backend_init("cuda", dev, &be) != 0) { fprintf(stderr, "cuda init failed\n"); return 3; }
    hg4_memory_pool_t pool;
    if (hg4_pool_init(&pool, &m, 2048, (uint32_t)(B > 32 ? B : 32), &be, 1) != 0) {
        fprintf(stderr, "pool init failed\n");
        return 4;
    }

    int32_t  *toks   = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    int32_t  *pos    = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    uint64_t *mask   = (uint64_t *)malloc((size_t)B * sizeof(uint64_t));
    uint8_t  *out    = (uint8_t *)malloc((size_t)B);
    int32_t  *argmax = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    (void)vocab;

    for (int i = 0; i < B; ++i) {
        toks[i] = 791 + i;
        pos[i]  = i;
        mask[i] = (1ULL << (i & 63));
        out[i]  = 1;
    }
    hg4_batch_t b = { toks, pos, mask, out, (uint32_t)B };

    /* 3 warmup steps (one-time H2D weight residency + CUDA Graph capture) */
    for (int w = 0; w < 3; ++w) {
        if (hg4_forward_argmax(&m, &pool, &b, argmax) != 0) { fprintf(stderr, "warmup fail\n"); return 5; }
    }

    double t0 = now_s();
    for (int s = 0; s < steps; ++s) {
        for (int i = 0; i < B; ++i) pos[i] = (s + i) % 1024;
        if (hg4_forward_argmax(&m, &pool, &b, argmax) != 0) { fprintf(stderr, "step fail\n"); return 6; }
    }
    double dt = now_s() - t0;
    double agg_tps = (double)(B * steps) / dt;
    printf("B=%2d | step_ms=%6.2f | aggregate=%7.1f tok/s | per_slot=%5.1f tok/s\n",
           B, (dt / steps) * 1000.0, agg_tps, agg_tps / B);

    free(argmax); free(toks); free(pos); free(mask); free(out);
    hg4_pool_free(&pool);
    hg4_backend_free(&be);
    hg4_model_close(&m);
    return 0;
}
