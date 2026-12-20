#include "hg4_pool.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HG4_STATE_MAGIC 0x48473453u

typedef struct {
    uint32_t magic;
    int32_t  seq;
    uint32_t n_cells;
    int32_t  slot_tail;
} hg4_state_hdr_t;

int hg4_pool_init(hg4_memory_pool_t *p, const hg4_model_t *m, uint32_t kv_cap,
                  uint32_t n_slots, hg4_backend_t *be, int n_be) {
    if (!p || !m || kv_cap == 0 || n_slots == 0 || n_slots > HG4_MAX_SLOTS ||
        !be || n_be <= 0 || n_be > HG4_MAX_DEV) {
        return -1;
    }

    memset(p, 0, sizeof(*p));
    for (int i = 0; i < HG4_MAX_SLOTS; ++i) {
        p->slot_tail[i] = -1;
    }

    p->kv_cap   = kv_cap;
    p->n_slots  = n_slots;
    p->n_layers = m->n_layer;
    p->backends = be;
    p->n_be     = n_be;

    char kl_key[160];
    snprintf(kl_key, sizeof(kl_key), "%s.attention.key_length", m->arch);
    const hg4_kv_t *kl_kv = hg4_model_kv(m, kl_key);
    uint32_t head_dim = (kl_kv && (kl_kv->type == HG4_KV_U32 || kl_kv->type == HG4_KV_U64) && kl_kv->v.u64 > 0)
                            ? (uint32_t)kl_kv->v.u64
                            : ((m->n_head > 0 && m->n_embd >= m->n_head) ? (m->n_embd / m->n_head) : 128u);
    p->kv_dim = (m->n_head_kv > 0) ? (m->n_head_kv * head_dim)
                                   : (m->n_embd > 0 ? m->n_embd : 64u);

    uint32_t lyr_n = p->n_layers > 0 ? p->n_layers : 1u;
    hg4_lyr_t *lyr_copy = (hg4_lyr_t *)calloc(lyr_n, sizeof(hg4_lyr_t));
    if (!lyr_copy) {
        hg4_pool_free(p);
        return -1;
    }
    if (m->layer_types) {
        for (uint32_t i = 0; i < p->n_layers; ++i) {
            lyr_copy[i] = (hg4_lyr_t)m->layer_types[i];
        }
    }
    p->lyr = lyr_copy;

    p->cell_pos = (int32_t *)malloc((size_t)kv_cap * sizeof(int32_t));
    p->cell_seq = (uint64_t *)calloc((size_t)kv_cap, sizeof(uint64_t));
    if (!p->cell_pos || !p->cell_seq) {
        hg4_pool_free(p);
        return -1;
    }
    for (uint32_t i = 0; i < kv_cap; ++i) {
        p->cell_pos[i] = -1;
    }

    p->rs_cap        = n_slots * 2u;
    uint32_t embd    = m->n_embd > 0 ? m->n_embd : 64u;
    p->rs_conv_bytes = embd * 4u * (uint32_t)sizeof(float);
    p->rs_ssm_bytes  = embd * 16u * (uint32_t)sizeof(float);
    p->rs_ref        = (uint16_t *)calloc((size_t)p->rs_cap, sizeof(uint16_t));
    if (!p->rs_ref) {
        hg4_pool_free(p);
        return -1;
    }

    size_t kv_bytes   = (size_t)lyr_n * (size_t)kv_cap * (size_t)p->kv_dim * sizeof(float);
    size_t conv_bytes = (size_t)p->rs_cap * (size_t)p->rs_conv_bytes;
    size_t ssm_bytes  = (size_t)p->rs_cap * (size_t)p->rs_ssm_bytes;

    for (int d = 0; d < n_be; ++d) {
        if (!be[d].i || !be[d].i->alloc_buf) {
            hg4_pool_free(p);
            return -1;
        }
        p->k[d]       = be[d].i->alloc_buf(be[d].ctx, kv_bytes, 64, 0);
        p->v[d]       = be[d].i->alloc_buf(be[d].ctx, kv_bytes, 64, 0);
        p->rs_conv[d] = be[d].i->alloc_buf(be[d].ctx, conv_bytes, 64, 0);
        p->rs_ssm[d]  = be[d].i->alloc_buf(be[d].ctx, ssm_bytes, 64, 0);
        if (!p->k[d] || !p->v[d] || !p->rs_conv[d] || !p->rs_ssm[d]) {
            hg4_pool_free(p);
            return -1;
        }
    }

    return 0;
}

void hg4_pool_free(hg4_memory_pool_t *p) {
    if (!p) return;

    for (int d = 0; d < p->n_be; ++d) {
        if (p->backends && p->backends[d].i && p->backends[d].i->free_buf) {
            void *ctx = p->backends[d].ctx;
            if (p->k[d])       p->backends[d].i->free_buf(ctx, p->k[d]);
            if (p->v[d])       p->backends[d].i->free_buf(ctx, p->v[d]);
            if (p->rs_conv[d]) p->backends[d].i->free_buf(ctx, p->rs_conv[d]);
            if (p->rs_ssm[d])  p->backends[d].i->free_buf(ctx, p->rs_ssm[d]);
        }
    }

    free(p->cell_pos);
    free(p->cell_seq);
    free(p->rs_ref);
    free((void *)p->lyr);
    memset(p, 0, sizeof(*p));
}

int hg4_pool_find_slot(hg4_memory_pool_t *p, const hg4_batch_t *b, int32_t *cell_idx_out) {
    if (!p || !b || !b->seq_mask || !p->cell_seq || !p->cell_pos) return -1;
    if (b->n == 0) return 0;

    int32_t *picked = (int32_t *)malloc((size_t)b->n * sizeof(int32_t));
    if (!picked) return -1;

    for (uint32_t i = 0; i < b->n; ++i) {
        if (b->seq_mask[i] == 0) {
            for (uint32_t r = 0; r < i; ++r) {
                p->cell_seq[picked[r]] = 0;
                p->cell_pos[picked[r]] = -1;
                if (p->kv_used > 0) p->kv_used--;
            }
            free(picked);
            return -1;
        }

        int found = 0;
        for (uint32_t c = 0; c < p->kv_cap; ++c) {
            if (p->cell_seq[c] == 0) {
                p->cell_seq[c] = b->seq_mask[i];
                p->cell_pos[c] = b->pos ? b->pos[i] : 0;
                p->kv_used++;
                p->kv_head = (c + 1u) % p->kv_cap;
                picked[i]  = (int32_t)c;
                if (cell_idx_out) cell_idx_out[i] = (int32_t)c;
                found = 1;
                break;
            }
        }

        if (!found) {
            for (uint32_t r = 0; r < i; ++r) {
                p->cell_seq[picked[r]] = 0;
                p->cell_pos[picked[r]] = -1;
                if (p->kv_used > 0) p->kv_used--;
            }
            free(picked);
            return -1;
        }
    }

    free(picked);
    return 0;
}

void hg4_pool_seq_cp(hg4_memory_pool_t *p, int src, int dst, int32_t p0, int32_t p1) {
    if (!p || src < 0 || src >= (int)p->n_slots || dst < 0 || dst >= (int)p->n_slots) return;
    if (src == dst || !p->cell_seq || !p->cell_pos) return;

    uint64_t sbit = 1ULL << (uint32_t)src;
    uint64_t dbit = 1ULL << (uint32_t)dst;

    for (uint32_t c = 0; c < p->kv_cap; ++c) {
        if ((p->cell_seq[c] & sbit) != 0 &&
            p->cell_pos[c] >= p0 && (p1 < 0 || p->cell_pos[c] < p1)) {
            p->cell_seq[c] |= dbit;
        }
    }

    if (p->rs_ref && p->slot_tail[src] >= 0) {
        int32_t old_dst = p->slot_tail[dst];
        int32_t src_tail = p->slot_tail[src];
        if (old_dst != src_tail) {
            if (old_dst >= 0 && p->rs_ref[old_dst] > 0) {
                p->rs_ref[old_dst]--;
            }
            p->slot_tail[dst] = src_tail;
            p->rs_ref[src_tail]++;
        }
    }
}

void hg4_pool_seq_rm(hg4_memory_pool_t *p, int seq, int32_t p0, int32_t p1) {
    if (!p || seq < 0 || seq >= (int)p->n_slots || !p->cell_seq || !p->cell_pos) return;

    uint64_t bit = 1ULL << (uint32_t)seq;
    for (uint32_t c = 0; c < p->kv_cap; ++c) {
        if ((p->cell_seq[c] & bit) != 0 &&
            p->cell_pos[c] >= p0 && (p1 < 0 || p->cell_pos[c] < p1)) {
            p->cell_seq[c] &= ~bit;
            if (p->cell_seq[c] == 0) {
                p->cell_pos[c] = -1;
                if (p->kv_used > 0) p->kv_used--;
            }
        }
    }

    if (p->rs_ref && p0 <= 0 && (p1 < 0 || p1 == INT32_MAX)) {
        int32_t rc = p->slot_tail[seq];
        if (rc >= 0) {
            if (p->rs_ref[rc] > 0) p->rs_ref[rc]--;
            p->slot_tail[seq] = -1;
        }
    }
}

int hg4_pool_rs_cow(hg4_memory_pool_t *p, int seq) {
    if (!p || seq < 0 || seq >= (int)p->n_slots || !p->rs_ref) return -1;

    int32_t cur = p->slot_tail[seq];
    if (cur >= 0 && p->rs_ref[cur] <= 1) {
        return cur;
    }

    int32_t nc = -1;
    for (uint32_t i = 0; i < p->rs_cap; ++i) {
        if (p->rs_ref[i] == 0) {
            nc = (int32_t)i;
            break;
        }
    }
    if (nc < 0) return -1;

    if (cur >= 0) {
        for (int d = 0; d < p->n_be; ++d) {
            if (p->backends && p->backends[d].i && p->backends[d].i->copy_async) {
                void *ctx = p->backends[d].ctx;
                if (p->rs_conv[d] && p->rs_conv_bytes > 0) {
                    uint8_t *base = (uint8_t *)p->rs_conv[d];
                    p->backends[d].i->copy_async(
                        ctx,
                        base + (size_t)nc * p->rs_conv_bytes,
                        base + (size_t)cur * p->rs_conv_bytes,
                        p->rs_conv_bytes,
                        HG4_CPY_D2D,
                        0);
                }
                if (p->rs_ssm[d] && p->rs_ssm_bytes > 0) {
                    uint8_t *base = (uint8_t *)p->rs_ssm[d];
                    p->backends[d].i->copy_async(
                        ctx,
                        base + (size_t)nc * p->rs_ssm_bytes,
                        base + (size_t)cur * p->rs_ssm_bytes,
                        p->rs_ssm_bytes,
                        HG4_CPY_D2D,
                        0);
                }
            }
        }
        if (p->rs_ref[cur] > 0) p->rs_ref[cur]--;
    }

    p->rs_ref[nc]      = 1;
    p->slot_tail[seq]  = nc;
    return nc;
}

int hg4_pool_state_io(hg4_memory_pool_t *p, int seq, void *buf, size_t cap, int write) {
    if (!p || seq < 0 || seq >= (int)p->n_slots || !buf || !p->cell_seq || !p->cell_pos) {
        return -1;
    }

    uint64_t bit = 1ULL << (uint32_t)seq;

    if (!write) {
        uint32_t n_cells = 0;
        for (uint32_t c = 0; c < p->kv_cap; ++c) {
            if (p->cell_seq[c] & bit) n_cells++;
        }
        size_t need = sizeof(hg4_state_hdr_t) + (size_t)n_cells * sizeof(int32_t);
        if (cap < need) return -1;

        hg4_state_hdr_t hdr = {
            .magic     = HG4_STATE_MAGIC,
            .seq       = (int32_t)seq,
            .n_cells   = n_cells,
            .slot_tail = p->slot_tail[seq]
        };
        uint8_t *dst = (uint8_t *)buf;
        memcpy(dst, &hdr, sizeof(hdr));
        dst += sizeof(hdr);

        for (uint32_t c = 0; c < p->kv_cap; ++c) {
            if (p->cell_seq[c] & bit) {
                memcpy(dst, &p->cell_pos[c], sizeof(int32_t));
                dst += sizeof(int32_t);
            }
        }
        return (int)need;
    } else {
        if (cap < sizeof(hg4_state_hdr_t)) return -1;
        hg4_state_hdr_t hdr;
        memcpy(&hdr, buf, sizeof(hdr));
        if (hdr.magic != HG4_STATE_MAGIC) return -1;

        size_t need = sizeof(hg4_state_hdr_t) + (size_t)hdr.n_cells * sizeof(int32_t);
        if (cap < need) return -1;

        hg4_pool_seq_rm(p, seq, 0, -1);

        const uint8_t *src = (const uint8_t *)buf + sizeof(hdr);
        for (uint32_t i = 0; i < hdr.n_cells; ++i) {
            int32_t pos_val = 0;
            memcpy(&pos_val, src + (size_t)i * sizeof(int32_t), sizeof(int32_t));
            int placed = 0;
            for (uint32_t c = 0; c < p->kv_cap; ++c) {
                if (p->cell_seq[c] == 0) {
                    p->cell_seq[c] = bit;
                    p->cell_pos[c] = pos_val;
                    p->kv_used++;
                    placed = 1;
                    break;
                }
            }
            if (!placed) {
                hg4_pool_seq_rm(p, seq, 0, -1);
                return -1;
            }
        }

        if (hdr.slot_tail >= 0 && (uint32_t)hdr.slot_tail < p->rs_cap && p->rs_ref) {
            p->slot_tail[seq] = hdr.slot_tail;
            p->rs_ref[hdr.slot_tail]++;
        }
        return (int)need;
    }
}
