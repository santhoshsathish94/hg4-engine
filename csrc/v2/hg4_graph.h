#ifndef HG4_GRAPH_H
#define HG4_GRAPH_H
#include <stdint.h>
#include "hg4_backend.h"
#include "hg4_format.h"
#include "hg4_pool.h"

typedef struct hg4_gctx hg4_gctx;

typedef struct {
    const char *arch;
    int   (*load)(hg4_model_t *m);
    void *(*build_layer)(hg4_gctx *g, uint32_t il, void *x);
} hg4_arch_t;

const hg4_model_t *hg4_g_model(const hg4_gctx *g);
void *hg4_g_norm(hg4_gctx *g, void *x, const hg4_tensor_t *w, float eps);
void *hg4_g_linear(hg4_gctx *g, void *x, const hg4_tensor_t *w, const hg4_tensor_t *b);
void *hg4_g_rope(hg4_gctx *g, void *x, int il);
void *hg4_g_attn(hg4_gctx *g, void *q, void *k, void *v, int il);
void *hg4_g_add(hg4_gctx *g, void *a, void *b);
void *hg4_g_ffn_swiglu(hg4_gctx *g, void *x, int il);
void *hg4_g_moe(hg4_gctx *g, void *x, int il);
void *hg4_g_gdn(hg4_gctx *g, void *x, int il);
void *hg4_g_mamba2(hg4_gctx *g, void *x, int il);

int               hg4_register_arch(const hg4_arch_t *a);
const hg4_arch_t *hg4_find_arch(const char *arch);
int               hg4_forward(const hg4_model_t *m, hg4_memory_pool_t *pool, const hg4_batch_t *b, float *logits_out);
int               hg4_forward_argmax(const hg4_model_t *m, hg4_memory_pool_t *pool, const hg4_batch_t *b, int32_t *argmax_out);

#endif
