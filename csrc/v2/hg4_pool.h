#ifndef HG4_POOL_H
#define HG4_POOL_H
#include <stddef.h>
#include <stdint.h>
#include "hg4_backend.h"
#include "hg4_format.h"

#define HG4_MAX_SLOTS 64

typedef enum { HG4_LYR_ATTN = 0, HG4_LYR_SWA, HG4_LYR_MLA, HG4_LYR_GDN, HG4_LYR_MAMBA2 } hg4_lyr_t;

typedef struct {
    int32_t  *tok;
    int32_t  *pos;
    uint64_t *seq_mask;
    uint8_t  *out;
    uint32_t  n;
} hg4_batch_t;

typedef struct {
    void            *k[HG4_MAX_DEV], *v[HG4_MAX_DEV];
    int32_t         *cell_pos;
    uint64_t        *cell_seq;
    uint32_t         kv_cap, kv_head, kv_used, kv_dim;
    void            *rs_conv[HG4_MAX_DEV], *rs_ssm[HG4_MAX_DEV];
    int32_t          slot_tail[HG4_MAX_SLOTS];
    uint16_t        *rs_ref;
    uint32_t         rs_cap, rs_conv_bytes, rs_ssm_bytes;
    const hg4_lyr_t *lyr;
    uint32_t         n_layers;
    uint32_t         n_slots;
    hg4_backend_t   *backends;
    int              n_be;
} hg4_memory_pool_t;

int  hg4_pool_init(hg4_memory_pool_t *p, const hg4_model_t *m, uint32_t kv_cap, uint32_t n_slots, hg4_backend_t *be, int n_be);
void hg4_pool_free(hg4_memory_pool_t *p);
int  hg4_pool_find_slot(hg4_memory_pool_t *p, const hg4_batch_t *b, int32_t *cell_idx_out);
void hg4_pool_seq_cp(hg4_memory_pool_t *p, int src, int dst, int32_t p0, int32_t p1);
void hg4_pool_seq_rm(hg4_memory_pool_t *p, int seq, int32_t p0, int32_t p1);
int  hg4_pool_rs_cow(hg4_memory_pool_t *p, int seq);
int  hg4_pool_state_io(hg4_memory_pool_t *p, int seq, void *buf, size_t cap, int write);

#endif
