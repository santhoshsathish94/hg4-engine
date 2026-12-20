#ifndef HG4_BACKEND_H
#define HG4_BACKEND_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define HG4_MAX_DEV 16

typedef enum { HG4_CPY_H2D, HG4_CPY_D2H, HG4_CPY_D2D, HG4_CPY_P2P } hg4_cpy_t;

typedef enum {
    HG4_OP_EMBED, HG4_OP_RMSNORM, HG4_OP_MATMUL_HG4R, HG4_OP_MATMUL_HG2R, HG4_OP_MATMUL_RAW,
    HG4_OP_ROPE, HG4_OP_ATTN_PAGED, HG4_OP_SWIGLU, HG4_OP_ADD, HG4_OP_MOE_ROUTE, HG4_OP_MOE_FFN,
    HG4_OP_GDN_STEP, HG4_OP_MAMBA2_STEP, HG4_OP_CONV1D_CAUSAL, HG4_OP_GET_ROWS, HG4_OP_COPY,
    HG4_OP__N
} hg4_op_t;

typedef struct {
    hg4_op_t    op;
    int32_t     dev;
    void       *dst;
    const void *src[4];
    int64_t     ne[4];
    uint32_t    dtype;
    float       fp[4];
    int32_t     ip[8];
} hg4_op_desc_t; /* POD, memcmp-able */

typedef struct hg4_backend_i {
    void *(*alloc_buf)  (void *ctx, size_t bytes, size_t align, int host_pinned);
    void  (*free_buf)   (void *ctx, void *buf);
    int   (*copy_async) (void *ctx, void *dst, const void *src, size_t n, hg4_cpy_t kind, int stream);
    bool  (*supports_op)(void *ctx, const hg4_op_desc_t *op);
    int   (*dispatch_op)(void *ctx, const hg4_op_desc_t *op, int stream);
    int   (*graph_exec) (void *ctx, uint64_t key, const hg4_op_desc_t *ops, int n_ops, int stream);
    int   (*event_sync) (void *ctx, int stream_wait, int stream_signal);
    void  (*synchronize)(void *ctx, int stream);
} hg4_backend_i;

typedef struct {
    const hg4_backend_i *i;
    void                *ctx;
    int                  dev;
    const char          *name;
} hg4_backend_t;

int  hg4_backend_init(const char *kind /*cuda|hip|metal|vulkan|cpu*/, int dev, hg4_backend_t *out);
void hg4_backend_free(hg4_backend_t *be);

#endif
