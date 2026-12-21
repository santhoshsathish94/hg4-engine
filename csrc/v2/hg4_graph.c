#include "hg4_graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HG4_MAX_ARCHS 32

static const hg4_arch_t *g_archs[HG4_MAX_ARCHS];
static int g_n_archs = 0;

typedef struct {
    void    *ptr;
    int32_t  dev;
    int64_t  ne[4];
    uint32_t dtype;
    int      owned;
} hg4_gval_t;

typedef struct {
    const int32_t  *q_pos;
    const uint64_t *q_seq;
    const int32_t  *cell_pos;
    const uint64_t *cell_seq;
    int32_t         n_cells;
} hg4_graph_slot_meta_t;

struct hg4_gctx {
    const hg4_model_t *m;
    hg4_memory_pool_t *pool;
    const hg4_batch_t *batch;
    hg4_op_desc_t     *ops;
    int                n_ops;
    int                cap_ops;
    hg4_gval_t        *vals;
    int                n_vals;
    int                cap_vals;
    int32_t           *layer_dev;
    int32_t           *cell_idx;
    int                use_slot_mask;
    hg4_graph_slot_meta_t slot_meta_host;
    int32_t            cur_dev;
    int32_t            cur_layer;
    uint32_t           n_tok_bucket;
    int32_t            group_size;
    int64_t            head_dim;
    uintptr_t          next_ptr;
};

int hg4_register_arch(const hg4_arch_t *a) {
    if (!a || !a->arch) return -1;
    for (int i = 0; i < g_n_archs; ++i) {
        if (strcmp(g_archs[i]->arch, a->arch) == 0) {
            g_archs[i] = a;
            return 0;
        }
    }
    if (g_n_archs >= HG4_MAX_ARCHS) return -1;
    g_archs[g_n_archs++] = a;
    return 0;
}

const hg4_arch_t *hg4_find_arch(const char *arch) {
    if (!arch) return NULL;
    for (int i = 0; i < g_n_archs; ++i) {
        if (strcmp(g_archs[i]->arch, arch) == 0) {
            return g_archs[i];
        }
    }
    return NULL;
}

static uint32_t bucket_tokens(uint32_t n) {
    if (n <= 1u)  return 1u;
    if (n <= 2u)  return 2u;
    if (n <= 4u)  return 4u;
    if (n <= 8u)  return 8u;
    if (n <= 16u) return 16u;
    if (n <= 32u) return 32u;
    if (n <= 64u) return 64u;
    return n;
}

typedef struct {
    const void *host_ptr;
    void       *dev_ptr;
    int32_t     dev;
} hg4_wcache_entry_t;

#define HG4_WCACHE_CAP 4096
static hg4_wcache_entry_t g_wcache[HG4_WCACHE_CAP];
static int g_wcache_n = 0;

typedef struct {
    void  *base;
    size_t cap;
    size_t used;
    void  *d_tok;
    void  *d_pos;
    void  *d_cells;
    void  *d_seq;
    void  *d_cell_pos;
    void  *d_cell_seq;
    void  *d_smeta;
    size_t tok_cap;
    size_t kv_meta_cap;
} hg4_dev_arena_t;

static hg4_dev_arena_t g_arenas[HG4_MAX_DEV];

static int32_t hg4_blob_hdr_size(const hg4_tensor_t *w, int64_t R, int64_t K) {
    if (!w || w->dtype != HG4_DTYPE_HG4R) return 28;
    int64_t kp = (K + 127) & ~127LL;
    int64_t rp = (R + 15) & ~15LL;
    size_t nb = (size_t)(kp >> 7);
    size_t body = (size_t)kp * 4u + (size_t)rp * nb * 2u + (size_t)(rp >> 4) * nb * 1024u;
    if (w->nbytes == (uint64_t)(body + 20u)) return 20;
    return 28;
}

static int is_gpu_backend(const hg4_backend_t *be) {
    if (!be || !be->name || !be->i || !be->i->alloc_buf || !be->i->copy_async) return 0;
    return (strcmp(be->name, "cuda") == 0 || strcmp(be->name, "hip") == 0 ||
            strcmp(be->name, "metal") == 0 || strcmp(be->name, "vulkan") == 0);
}

static const void *resolve_weight(hg4_gctx *g, const hg4_tensor_t *w, int32_t dev) {
    if (!w || !w->data) return NULL;
    if (!g || !g->pool || !g->pool->backends || dev < 0 || dev >= g->pool->n_be) return w->data;
    const hg4_backend_t *be = &g->pool->backends[dev];
    if (!is_gpu_backend(be)) return w->data;

    for (int i = 0; i < g_wcache_n; ++i) {
        if (g_wcache[i].host_ptr == w->data && g_wcache[i].dev == dev) {
            return g_wcache[i].dev_ptr;
        }
    }
    size_t nb = (size_t)w->nbytes;
    if (nb == 0) return w->data;
    void *dptr = be->i->alloc_buf(be->ctx, nb, 64u, 0);
    if (!dptr) return NULL;
    if (be->i->copy_async(be->ctx, dptr, w->data, nb, HG4_CPY_H2D, 0) != 0) {
        be->i->free_buf(be->ctx, dptr);
        return NULL;
    }
    if (g_wcache_n < HG4_WCACHE_CAP) {
        g_wcache[g_wcache_n].host_ptr = w->data;
        g_wcache[g_wcache_n].dev_ptr  = dptr;
        g_wcache[g_wcache_n].dev      = dev;
        g_wcache_n++;
    }
    return dptr;
}

static void *arena_alloc(hg4_gctx *g, int32_t dev, size_t nbytes, int *owned_out) {
    *owned_out = 0;
    if (!g || !g->pool || !g->pool->backends || dev < 0 || dev >= g->pool->n_be) {
        g->next_ptr += 256u;
        return (void *)g->next_ptr;
    }
    const hg4_backend_t *be = &g->pool->backends[dev];
    if (is_gpu_backend(be)) {
        hg4_dev_arena_t *a = &g_arenas[dev];
        size_t need = a->used + nbytes;
        if (need > a->cap) {
            size_t new_cap = a->cap ? a->cap : (512u * 1024u * 1024u);
            while (new_cap < need) new_cap *= 2u;
            if (!a->base) {
                a->base = be->i->alloc_buf(be->ctx, new_cap, 256u, 0);
                if (!a->base) return NULL;
                a->cap = new_cap;
            } else {
                void *p = be->i->alloc_buf(be->ctx, nbytes, 64u, 0);
                *owned_out = (p != NULL);
                return p;
            }
        }
        void *p = (uint8_t *)a->base + a->used;
        a->used += (nbytes + 255u) & ~(size_t)255u;
        return p;
    }
    if (be->i && be->i->alloc_buf) {
        void *p = be->i->alloc_buf(be->ctx, nbytes, 64u, 0);
        *owned_out = (p != NULL);
        return p;
    }
    g->next_ptr += 256u;
    return (void *)g->next_ptr;
}

static const void *batch_tok_ptr(hg4_gctx *g, int32_t dev) {
    if (!g || !g->batch) return NULL;
    if (!g->pool || !g->pool->backends || dev < 0 || dev >= g->pool->n_be) return g->batch->tok;
    const hg4_backend_t *be = &g->pool->backends[dev];
    if (!is_gpu_backend(be)) return g->batch->tok;
    return g_arenas[dev].d_tok;
}

static const void *batch_pos_ptr(hg4_gctx *g, int32_t dev) {
    if (!g || !g->batch) return NULL;
    if (!g->pool || !g->pool->backends || dev < 0 || dev >= g->pool->n_be) return g->batch->pos;
    const hg4_backend_t *be = &g->pool->backends[dev];
    if (!is_gpu_backend(be)) return g->batch->pos;
    return g_arenas[dev].d_pos;
}

static hg4_gval_t *alloc_val(hg4_gctx *g, int32_t dev, int64_t ne0, int64_t ne1,
                             int64_t ne2, int64_t ne3, uint32_t dtype) {
    if (!g || g->n_vals >= g->cap_vals) return NULL;
    hg4_gval_t *v = &g->vals[g->n_vals++];
    v->owned = 0;
    size_t elems = (size_t)(ne0 > 0 ? ne0 : 1) * (size_t)(ne1 > 0 ? ne1 : 1)
                 * (size_t)(ne2 > 0 ? ne2 : 1) * (size_t)(ne3 > 0 ? ne3 : 1);
    size_t nbytes = ((elems * 4u + 63u) & ~(size_t)63u);
    if (nbytes < 256u) nbytes = 256u;
    v->ptr   = arena_alloc(g, dev, nbytes, &v->owned);
    v->dev   = dev;
    v->ne[0] = ne0;
    v->ne[1] = ne1;
    v->ne[2] = ne2;
    v->ne[3] = ne3;
    v->dtype = dtype;
    return v;
}

static hg4_op_desc_t *push_op(hg4_gctx *g, hg4_op_t op_type, int32_t dev) {
    if (!g || g->n_ops >= g->cap_ops) return NULL;
    hg4_op_desc_t *op = &g->ops[g->n_ops++];
    memset(op, 0, sizeof(*op));
    op->op  = op_type;
    op->dev = dev;
    return op;
}

static hg4_gval_t *ensure_dev(hg4_gctx *g, hg4_gval_t *v, int32_t target_dev) {
    if (!v || v->dev == target_dev) return v;
    hg4_gval_t *dst = alloc_val(g, target_dev, v->ne[0], v->ne[1], v->ne[2], v->ne[3], v->dtype);
    if (!dst) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_COPY, target_dev);
    if (!op) return NULL;
    op->dst    = dst->ptr;
    op->src[0] = v->ptr;
    memcpy(op->ne, v->ne, sizeof(op->ne));
    op->dtype  = v->dtype;
    op->ip[0]  = v->dev;
    op->ip[1]  = target_dev;
    op->ip[2]  = HG4_CPY_P2P;
    return dst;
}

const hg4_model_t *hg4_g_model(const hg4_gctx *g) {
    return g ? g->m : NULL;
}

void *hg4_g_norm(hg4_gctx *g, void *x_ptr, const hg4_tensor_t *w, float eps) {
    if (!g || !x_ptr) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;
    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_RMSNORM, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = x->ptr;
    op->src[1] = resolve_weight(g, w, g->cur_dev);
    memcpy(op->ne, out->ne, sizeof(op->ne));
    if (w && w->ne[0] > 0 && w->ne[0] < x->ne[0] && (x->ne[0] % w->ne[0]) == 0) {
        int64_t sub = x->ne[0] / w->ne[0];
        op->ne[0] = w->ne[0];
        op->ne[1] = (x->ne[1] > 0 ? x->ne[1] : 1) * sub;
    }
    op->dtype  = out->dtype;
    op->fp[0]  = eps;
    return out;
}

void *hg4_g_linear(hg4_gctx *g, void *x_ptr, const hg4_tensor_t *w, const hg4_tensor_t *b) {
    if (!g || !x_ptr) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;

    hg4_op_t mop = HG4_OP_MATMUL_RAW;
    uint32_t dt  = x->dtype;
    int64_t  out_dim = x->ne[0];
    if (w) {
        dt = w->dtype;
        if (w->dtype == HG4_DTYPE_HG4R)      mop = HG4_OP_MATMUL_HG4R;
        else if (w->dtype == HG4_DTYPE_HG2R) mop = HG4_OP_MATMUL_HG2R;
        if (w->ne[1] == x->ne[0] && w->ne[0] > 0)      out_dim = w->ne[0];
        else if (w->ne[0] == x->ne[0] && w->ne[1] > 0) out_dim = w->ne[1];
        else if (w->ne[0] > 0)                         out_dim = w->ne[0];
    }

    hg4_gval_t *out = alloc_val(g, g->cur_dev, out_dim, x->ne[1], x->ne[2], x->ne[3], HG4_DTYPE_RAW0_F32);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, mop, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = x->ptr;
    op->src[1] = resolve_weight(g, w, g->cur_dev);
    op->src[2] = resolve_weight(g, b, g->cur_dev);
    memcpy(op->ne, out->ne, sizeof(op->ne));
    op->ne[2]  = x->ne[0];
    op->dtype  = dt;
    op->ip[0]  = g->group_size > 0 ? g->group_size : 16;
    op->ip[4]  = hg4_blob_hdr_size(w, out_dim, x->ne[0]);
    return out;
}

void *hg4_g_rope(hg4_gctx *g, void *x_ptr, int il) {
    if (!g || !x_ptr) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;
    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_ROPE, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = x->ptr;
    op->src[1] = batch_pos_ptr(g, g->cur_dev);
    int64_t hd = (g->head_dim > 0) ? g->head_dim : ((g->m && g->m->n_head > 0) ? (int64_t)(g->m->n_embd / g->m->n_head) : x->ne[0]);
    if (hd <= 0) hd = x->ne[0];
    op->ne[0]  = hd;
    op->ne[1]  = (x->ne[0] >= hd) ? (x->ne[0] / hd) : 1;
    op->ne[2]  = x->ne[1] > 0 ? x->ne[1] : 1;
    op->ne[3]  = 1;
    op->dtype  = out->dtype;
    op->fp[0]  = g->m ? g->m->rope_theta : 10000.0f;
    op->ip[0]  = (int32_t)hd;
    op->ip[1]  = 1;
    (void)il;
    return out;
}

void *hg4_g_attn(hg4_gctx *g, void *q_ptr, void *k_ptr, void *v_ptr, int il) {
    if (!g || !q_ptr || !k_ptr || !v_ptr) return NULL;
    hg4_gval_t *q = ensure_dev(g, (hg4_gval_t *)q_ptr, g->cur_dev);
    hg4_gval_t *k = ensure_dev(g, (hg4_gval_t *)k_ptr, g->cur_dev);
    hg4_gval_t *v = ensure_dev(g, (hg4_gval_t *)v_ptr, g->cur_dev);
    if (!q || !k || !v) return NULL;

    int64_t ahd = (g->head_dim > 0) ? g->head_dim : ((g->m && g->m->n_head > 0) ? (int64_t)(g->m->n_embd / g->m->n_head) : q->ne[0]);
    if (ahd <= 0) ahd = q->ne[0];
    int64_t n_head    = (g->m && g->m->n_head > 0) ? (int64_t)g->m->n_head : 1;
    int64_t n_head_kv = (g->m && g->m->n_head_kv > 0) ? (int64_t)g->m->n_head_kv : n_head;
    int64_t kv_dim    = n_head_kv * ahd;
    const void *pos_p = batch_pos_ptr(g, g->cur_dev);

    const void *k_cache_p = k->ptr;
    const void *v_cache_p = v->ptr;
    const void *attn_meta = pos_p;
    int32_t kv_len        = (int32_t)(k->ne[1] > 0 ? k->ne[1] : 1);
    int32_t dyn_pos       = 0;

    if (g->pool && g->pool->k[g->cur_dev] && g->pool->v[g->cur_dev] && g->pool->kv_cap > 0 && pos_p) {
        size_t layer_floats = (size_t)g->pool->kv_cap * (size_t)kv_dim;
        float *kl = (float *)g->pool->k[g->cur_dev] + (size_t)il * layer_floats;
        float *vl = (float *)g->pool->v[g->cur_dev] + (size_t)il * layer_floats;
        const hg4_backend_t *be = (g->pool->backends && g->cur_dev >= 0 && g->cur_dev < g->pool->n_be)
                                      ? &g->pool->backends[g->cur_dev]
                                      : NULL;
        const void *scatter_idx = pos_p;
        if (g->use_slot_mask && g->cell_idx) {
            scatter_idx = is_gpu_backend(be) ? g_arenas[g->cur_dev].d_cells : (const void *)g->cell_idx;
            attn_meta   = is_gpu_backend(be) ? g_arenas[g->cur_dev].d_smeta : (const void *)&g->slot_meta_host;
            dyn_pos     = 2;
        } else {
            dyn_pos     = 1;
        }

        hg4_op_desc_t *ck = push_op(g, HG4_OP_COPY, g->cur_dev);
        hg4_op_desc_t *cv = push_op(g, HG4_OP_COPY, g->cur_dev);
        if (!ck || !cv) return NULL;
        ck->dst = kl; ck->src[0] = k->ptr; ck->src[1] = scatter_idx;
        ck->ne[0] = kv_dim; ck->ne[1] = k->ne[1]; ck->ne[2] = g->pool->kv_cap; ck->ip[3] = 1;
        cv->dst = vl; cv->src[0] = v->ptr; cv->src[1] = scatter_idx;
        cv->ne[0] = kv_dim; cv->ne[1] = v->ne[1]; cv->ne[2] = g->pool->kv_cap; cv->ip[3] = 1;

        k_cache_p = kl;
        v_cache_p = vl;
        kv_len    = (int32_t)g->pool->kv_cap;
    }

    hg4_gval_t *out = alloc_val(g, g->cur_dev, q->ne[0], q->ne[1], q->ne[2], q->ne[3], q->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_ATTN_PAGED, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = q->ptr;
    op->src[1] = k_cache_p;
    op->src[2] = v_cache_p;
    op->src[3] = attn_meta;
    op->ne[0]  = ahd;
    op->ne[1]  = n_head;
    op->ne[2]  = n_head_kv;
    op->ne[3]  = q->ne[1] > 0 ? q->ne[1] : 1;
    op->dtype  = out->dtype;
    op->ip[0]  = kv_len;
    op->ip[1]  = (g->m && g->m->layer_types && (uint32_t)il < g->m->n_layer)
                     ? (int32_t)g->m->layer_types[il]
                     : (int32_t)HG4_LYR_ATTN;
    op->ip[2]  = il;
    op->ip[3]  = dyn_pos;
    return out;
}

void *hg4_g_add(hg4_gctx *g, void *a_ptr, void *b_ptr) {
    if (!g || !a_ptr || !b_ptr) return NULL;
    hg4_gval_t *a = ensure_dev(g, (hg4_gval_t *)a_ptr, g->cur_dev);
    hg4_gval_t *b = ensure_dev(g, (hg4_gval_t *)b_ptr, g->cur_dev);
    if (!a || !b) return NULL;

    hg4_gval_t *out = alloc_val(g, g->cur_dev, a->ne[0], a->ne[1], a->ne[2], a->ne[3], a->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_ADD, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = a->ptr;
    op->src[1] = b->ptr;
    memcpy(op->ne, out->ne, sizeof(op->ne));
    op->dtype  = out->dtype;
    return out;
}

void *hg4_g_ffn_swiglu(hg4_gctx *g, void *x_ptr, int il) {
    if (!g || !x_ptr || !g->m) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;

    char name[96];
    snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", il);
    const hg4_tensor_t *w_gate = hg4_model_tensor(g->m, name);
    snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", il);
    const hg4_tensor_t *w_up   = hg4_model_tensor(g->m, name);
    snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", il);
    const hg4_tensor_t *w_down = hg4_model_tensor(g->m, name);

    if (w_gate && w_up && w_down) {
        void *gate = hg4_g_linear(g, x, w_gate, NULL);
        void *up   = hg4_g_linear(g, x, w_up, NULL);
        if (!gate || !up) return NULL;
        hg4_gval_t *gv = (hg4_gval_t *)gate;
        hg4_gval_t *uv = (hg4_gval_t *)up;
        hg4_gval_t *act = alloc_val(g, g->cur_dev, gv->ne[0], gv->ne[1], gv->ne[2], gv->ne[3], gv->dtype);
        if (!act) return NULL;
        hg4_op_desc_t *op = push_op(g, HG4_OP_SWIGLU, g->cur_dev);
        if (!op) return NULL;
        op->dst    = act->ptr;
        op->src[0] = gv->ptr;
        op->src[1] = uv->ptr;
        memcpy(op->ne, act->ne, sizeof(op->ne));
        op->dtype  = act->dtype;
        op->ip[0]  = il;
        return hg4_g_linear(g, act, w_down, NULL);
    }

    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_SWIGLU, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = x->ptr;
    memcpy(op->ne, out->ne, sizeof(op->ne));
    op->dtype  = out->dtype;
    op->ip[0]  = il;
    return out;
}

void *hg4_g_moe(hg4_gctx *g, void *x_ptr, int il) {
    if (!g || !x_ptr || !g->m) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;

    char name[96];
    snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp.weight", il);
    const hg4_tensor_t *w_router = hg4_model_tensor(g->m, name);
    snprintf(name, sizeof(name), "blk.%d.ffn_up_exps.weight", il);
    const hg4_tensor_t *w_up_exps = hg4_model_tensor(g->m, name);
    snprintf(name, sizeof(name), "blk.%d.ffn_down_exps.weight", il);
    const hg4_tensor_t *w_dn_exps = hg4_model_tensor(g->m, name);

    hg4_gval_t *r_in = x;
    if (w_router) {
        r_in = (hg4_gval_t *)hg4_g_linear(g, x, w_router, NULL);
        if (!r_in) return NULL;
    }

    int64_t top_k = g->m->n_expert_used > 0 ? (int64_t)g->m->n_expert_used : 1;
    int64_t n_exp = g->m->n_expert > 0 ? (int64_t)g->m->n_expert : top_k;
    int64_t f_exp = (w_dn_exps && w_dn_exps->ne[2] > 0) ? w_dn_exps->ne[2] : (g->m->n_ff > 0 ? (int64_t)g->m->n_ff : x->ne[0]);

    hg4_gval_t *route = alloc_val(g, g->cur_dev, 2 * top_k, x->ne[1], 1, 1, HG4_DTYPE_RAW0_F32);
    if (!route) return NULL;
    hg4_op_desc_t *rop = push_op(g, HG4_OP_MOE_ROUTE, g->cur_dev);
    if (!rop) return NULL;
    rop->dst    = route->ptr;
    rop->src[0] = r_in->ptr;
    memcpy(rop->ne, route->ne, sizeof(rop->ne));
    rop->dtype  = route->dtype;
    rop->ip[0]  = il;
    rop->ip[1]  = (int32_t)n_exp;
    rop->ip[2]  = (int32_t)top_k;

    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *fop = push_op(g, HG4_OP_MOE_FFN, g->cur_dev);
    if (!fop) return NULL;
    fop->dst    = out->ptr;
    fop->src[0] = x->ptr;
    fop->src[1] = route->ptr;
    fop->src[2] = resolve_weight(g, w_up_exps, g->cur_dev);
    fop->src[3] = resolve_weight(g, w_dn_exps, g->cur_dev);
    memcpy(fop->ne, out->ne, sizeof(fop->ne));
    fop->dtype  = out->dtype;
    fop->ip[0]  = il;
    fop->ip[1]  = (int32_t)n_exp;
    fop->ip[2]  = (int32_t)top_k;
    fop->ip[3]  = (int32_t)f_exp;
    return out;
}

void *hg4_g_gdn(hg4_gctx *g, void *x_ptr, int il) {
    if (!g || !x_ptr) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;

    char name[96];
    const hg4_tensor_t *w_conv  = NULL;
    const hg4_tensor_t *w_decay = NULL;
    if (g->m) {
        snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", il);
        w_conv = hg4_model_tensor(g->m, name);
        snprintf(name, sizeof(name), "blk.%d.ssm_a.weight", il);
        w_decay = hg4_model_tensor(g->m, name);
    }

    hg4_gval_t *conv = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!conv) return NULL;
    hg4_op_desc_t *cop = push_op(g, HG4_OP_CONV1D_CAUSAL, g->cur_dev);
    if (!cop) return NULL;
    cop->dst    = conv->ptr;
    cop->src[0] = x->ptr;
    cop->src[1] = resolve_weight(g, w_conv, g->cur_dev);
    cop->src[2] = (g->pool && g->pool->rs_conv[g->cur_dev]) ? g->pool->rs_conv[g->cur_dev] : NULL;
    memcpy(cop->ne, conv->ne, sizeof(cop->ne));
    cop->dtype  = conv->dtype;
    cop->ip[0]  = il;
    cop->ip[1]  = 4;

    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *gop = push_op(g, HG4_OP_GDN_STEP, g->cur_dev);
    if (!gop) return NULL;
    gop->dst    = out->ptr;
    gop->src[0] = conv->ptr;
    gop->src[1] = resolve_weight(g, w_decay, g->cur_dev);
    gop->src[2] = (g->pool && g->pool->rs_ssm[g->cur_dev]) ? g->pool->rs_ssm[g->cur_dev] : NULL;
    memcpy(gop->ne, out->ne, sizeof(gop->ne));
    gop->dtype  = out->dtype;
    gop->ip[0]  = il;
    return out;
}

void *hg4_g_mamba2(hg4_gctx *g, void *x_ptr, int il) {
    if (!g || !x_ptr) return NULL;
    hg4_gval_t *x = ensure_dev(g, (hg4_gval_t *)x_ptr, g->cur_dev);
    if (!x) return NULL;

    hg4_gval_t *conv = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!conv) return NULL;
    hg4_op_desc_t *cop = push_op(g, HG4_OP_CONV1D_CAUSAL, g->cur_dev);
    if (!cop) return NULL;
    cop->dst    = conv->ptr;
    cop->src[0] = x->ptr;
    memcpy(cop->ne, conv->ne, sizeof(cop->ne));
    cop->dtype  = conv->dtype;
    cop->ip[0]  = il;

    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *mop = push_op(g, HG4_OP_MAMBA2_STEP, g->cur_dev);
    if (!mop) return NULL;
    mop->dst    = out->ptr;
    mop->src[0] = conv->ptr;
    memcpy(mop->ne, out->ne, sizeof(mop->ne));
    mop->dtype  = out->dtype;
    mop->ip[0]  = il;
    return out;
}

static void assign_layer_devices(const hg4_model_t *m, int n_be, int32_t *layer_dev) {
    if (!m || m->n_layer == 0) return;
    if (n_be <= 1) {
        for (uint32_t il = 0; il < m->n_layer; ++il) layer_dev[il] = 0;
        return;
    }

    float split[HG4_MAX_DEV];
    float sum = 0.0f;
    const hg4_kv_t *kv = hg4_model_kv(m, "tensor_split");
    if (!kv) kv = hg4_model_kv(m, "hg4.tensor_split");

    if (kv && kv->type == HG4_KV_ARR && kv->v.arr && kv->arr_len > 0) {
        int cnt = (int)kv->arr_len < n_be ? (int)kv->arr_len : n_be;
        for (int d = 0; d < n_be; ++d) split[d] = 0.0f;
        for (int d = 0; d < cnt; ++d) {
            float w = 0.0f;
            if (kv->arr_type == HG4_KV_F32)      w = ((const float *)kv->v.arr)[d];
            else if (kv->arr_type == HG4_KV_F64) w = (float)((const double *)kv->v.arr)[d];
            if (w > 0.0f) {
                split[d] = w;
                sum += w;
            }
        }
    }

    if (sum <= 0.0f) {
        for (int d = 0; d < n_be; ++d) split[d] = 1.0f / (float)n_be;
    } else {
        for (int d = 0; d < n_be; ++d) split[d] /= sum;
    }

    float cum[HG4_MAX_DEV];
    float acc = 0.0f;
    for (int d = 0; d < n_be; ++d) {
        acc += split[d];
        cum[d] = acc;
    }
    cum[n_be - 1] = 1.01f;

    for (uint32_t il = 0; il < m->n_layer; ++il) {
        float pos = ((float)il + 0.5f) / (float)m->n_layer;
        int32_t assigned = n_be - 1;
        for (int d = 0; d < n_be; ++d) {
            if (pos <= cum[d]) {
                assigned = d;
                break;
            }
        }
        layer_dev[il] = assigned;
    }
}

static uint64_t hash_graph_key(uint32_t n_tok_bucket, const hg4_op_desc_t *ops, int n_ops) {
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t)n_tok_bucket;
    h *= 1099511628211ULL;
    for (int i = 0; i < n_ops; ++i) {
        h ^= (uint64_t)ops[i].op | ((uint64_t)(uint32_t)ops[i].dev << 16) | ((uint64_t)ops[i].dtype << 32);
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    const hg4_model_t *m;
    hg4_memory_pool_t *pool;
    uint32_t           n_tok;
    int                use_slot_mask;
    uint64_t           gkey;
    void              *arg_ptr;
    int                hits;
} hg4_fast_replay_t;

static hg4_fast_replay_t g_fast_replay;

static int hg4_forward_impl(const hg4_model_t *m, hg4_memory_pool_t *pool, const hg4_batch_t *b,
                            float *logits_out, int32_t *argmax_out) {
    if (!m || !pool || !b || pool->n_be <= 0 || !pool->backends) return -1;

    /* Fast-path replay for single-GPU argmax decode (skips calloc, 100k strcmp tensor lookups, and op memcmp) */
    if (argmax_out && !logits_out && pool->n_be == 1 && b->n > 0 && b->n <= 64u &&
        is_gpu_backend(&pool->backends[0]) && pool->backends[0].i->graph_exec &&
        g_fast_replay.m == m && g_fast_replay.pool == pool && g_fast_replay.n_tok == b->n &&
        g_fast_replay.arg_ptr != NULL && g_fast_replay.hits >= 3) {
        int multi_slot_fp = 0;
        if (b->seq_mask && pool->cell_seq && pool->cell_pos && pool->kv_cap > 0) {
            for (uint32_t i = 0; i < b->n; ++i) {
                if (b->seq_mask[i] != 0ULL && b->seq_mask[i] != 1ULL) { multi_slot_fp = 1; break; }
            }
        }
        if (multi_slot_fp == g_fast_replay.use_slot_mask && !multi_slot_fp) {
            const hg4_backend_t *be = &pool->backends[0];
            if (b->tok && g_arenas[0].d_tok) {
                be->i->copy_async(be->ctx, g_arenas[0].d_tok, b->tok, (size_t)b->n * sizeof(int32_t), HG4_CPY_H2D, 0);
            }
            if (b->pos && g_arenas[0].d_pos) {
                be->i->copy_async(be->ctx, g_arenas[0].d_pos, b->pos, (size_t)b->n * sizeof(int32_t), HG4_CPY_H2D, 0);
            }
            if (be->i->graph_exec(be->ctx, g_fast_replay.gkey, NULL, 0, 0) == 0) {
                int32_t all_arg[64];
                be->i->copy_async(be->ctx, all_arg, g_fast_replay.arg_ptr, (size_t)b->n * sizeof(int32_t), HG4_CPY_D2H, 0);
                if (be->i->synchronize) be->i->synchronize(be->ctx, 0);
                size_t out_row = 0;
                for (uint32_t ti = 0; ti < b->n; ++ti) {
                    int want = b->out ? (b->out[ti] != 0) : (ti == b->n - 1u);
                    if (want) argmax_out[out_row++] = all_arg[ti];
                }
                return 0;
            }
        }
    }

    const hg4_arch_t *arch = hg4_find_arch(m->arch);
    if (!arch || !arch->build_layer) return -1;
    if (arch->load) {
        static const hg4_model_t *s_loaded[64];
        static int s_loaded_n = 0;
        int seen = 0;
        for (int i = 0; i < s_loaded_n; ++i) {
            if (s_loaded[i] == m) { seen = 1; break; }
        }
        if (!seen) {
            if (arch->load((hg4_model_t *)m) != 0) return -1;
            if (s_loaded_n < 64) s_loaded[s_loaded_n++] = m;
        }
    }

    hg4_gctx g;
    memset(&g, 0, sizeof(g));
    g.m            = m;
    g.pool         = pool;
    g.batch        = b;
    g.n_tok_bucket = bucket_tokens(b->n);
    g.group_size   = 16;
    const hg4_kv_t *gskv = hg4_model_kv(m, "hg4.group_size");
    if (gskv && gskv->type == HG4_KV_U64 && gskv->v.u64 > 0) g.group_size = (int32_t)gskv->v.u64;
    else if (gskv && gskv->type == HG4_KV_U32 && gskv->v.u64 > 0) g.group_size = (int32_t)gskv->v.u64;
    char kl_key[160];
    snprintf(kl_key, sizeof(kl_key), "%s.attention.key_length", m->arch);
    const hg4_kv_t *klkv = hg4_model_kv(m, kl_key);
    if (klkv && (klkv->type == HG4_KV_U32 || klkv->type == HG4_KV_U64) && klkv->v.u64 > 0) {
        g.head_dim = (int64_t)klkv->v.u64;
    } else if (m->n_head > 0 && m->n_embd >= m->n_head) {
        g.head_dim = (int64_t)(m->n_embd / m->n_head);
    } else {
        g.head_dim = 128;
    }
    g.cap_ops      = 64 + (int)m->n_layer * 36;
    g.cap_vals     = g.cap_ops * 2;
    g.next_ptr     = 0x10000u;

    g.ops       = (hg4_op_desc_t *)calloc((size_t)g.cap_ops, sizeof(hg4_op_desc_t));
    g.vals      = (hg4_gval_t *)calloc((size_t)g.cap_vals, sizeof(hg4_gval_t));
    g.layer_dev = (int32_t *)calloc(m->n_layer > 0 ? m->n_layer : 1u, sizeof(int32_t));
    if (!g.ops || !g.vals || !g.layer_dev) {
        free(g.ops);
        free(g.vals);
        free(g.layer_dev);
        return -1;
    }

    assign_layer_devices(m, pool->n_be, g.layer_dev);

    /* Detect multi-slot KV isolation mode (any non-slot0 seq_mask or existing multi-slot pool state) */
    int multi_slot = 0;
    if (b->seq_mask && pool->cell_seq && pool->cell_pos && pool->kv_cap > 0) {
        for (uint32_t i = 0; i < b->n; ++i) {
            if (b->seq_mask[i] != 0ULL && b->seq_mask[i] != 1ULL) { multi_slot = 1; break; }
        }
        if (!multi_slot && pool->kv_used > 0) {
            for (uint32_t c = 0; c < pool->kv_cap; ++c) {
                if (pool->cell_seq[c] != 0ULL && pool->cell_seq[c] != 1ULL) { multi_slot = 1; break; }
            }
        }
    }
    if (multi_slot && b->n > 0) {
        g.cell_idx = (int32_t *)malloc((size_t)b->n * sizeof(int32_t));
        if (!g.cell_idx) {
            free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
        for (uint32_t i = 0; i < b->n; ++i) {
            int32_t found_c = -1;
            int32_t want_p = b->pos ? b->pos[i] : 0;
            uint64_t want_s = b->seq_mask[i];
            for (uint32_t c = 0; c < pool->kv_cap; ++c) {
                if (pool->cell_seq[c] == want_s && pool->cell_pos[c] == want_p) {
                    found_c = (int32_t)c;
                    break;
                }
            }
            if (found_c < 0) {
                for (uint32_t c = 0; c < pool->kv_cap; ++c) {
                    if (pool->cell_seq[c] == 0ULL) {
                        pool->cell_seq[c] = want_s;
                        pool->cell_pos[c] = want_p;
                        pool->kv_used++;
                        found_c = (int32_t)c;
                        break;
                    }
                }
            }
            if (found_c < 0) {
                free(g.cell_idx); free(g.ops); free(g.vals); free(g.layer_dev);
                return -1;
            }
            g.cell_idx[i] = found_c;
        }
        int32_t hi_cell = 0;
        for (uint32_t c = 0; c < pool->kv_cap; ++c) {
            if (pool->cell_seq[c] != 0ULL) hi_cell = (int32_t)c + 1;
        }
        if (hi_cell <= 0) hi_cell = 1;
        g.use_slot_mask = 1;
        g.slot_meta_host.q_pos    = b->pos;
        g.slot_meta_host.q_seq    = b->seq_mask;
        g.slot_meta_host.cell_pos = pool->cell_pos;
        g.slot_meta_host.cell_seq = pool->cell_seq;
        g.slot_meta_host.n_cells  = hi_cell;
    }

    /* Reset per-device GPU arenas and upload batch tok/pos (+ slot metadata) into persistent device buffers */
    for (int d = 0; d < pool->n_be; ++d) {
        g_arenas[d].used = 0;
        const hg4_backend_t *be = &pool->backends[d];
        if (is_gpu_backend(be)) {
            size_t need_i32 = (size_t)g.n_tok_bucket * sizeof(int32_t);
            if (need_i32 < 256u) need_i32 = 256u;
            if (need_i32 > g_arenas[d].tok_cap) {
                if (g_arenas[d].d_tok)   be->i->free_buf(be->ctx, g_arenas[d].d_tok);
                if (g_arenas[d].d_pos)   be->i->free_buf(be->ctx, g_arenas[d].d_pos);
                if (g_arenas[d].d_cells) be->i->free_buf(be->ctx, g_arenas[d].d_cells);
                if (g_arenas[d].d_seq)   be->i->free_buf(be->ctx, g_arenas[d].d_seq);
                size_t cap = need_i32 < 4096u ? 4096u : need_i32;
                g_arenas[d].d_tok   = be->i->alloc_buf(be->ctx, cap, 64u, 0);
                g_arenas[d].d_pos   = be->i->alloc_buf(be->ctx, cap, 64u, 0);
                g_arenas[d].d_cells = be->i->alloc_buf(be->ctx, cap, 64u, 0);
                g_arenas[d].d_seq   = be->i->alloc_buf(be->ctx, cap * 2u, 64u, 0);
                g_arenas[d].tok_cap = (g_arenas[d].d_tok && g_arenas[d].d_pos) ? cap : 0;
            }
            if (b->tok && b->n > 0 && g_arenas[d].d_tok) {
                be->i->copy_async(be->ctx, g_arenas[d].d_tok, b->tok, (size_t)b->n * sizeof(int32_t), HG4_CPY_H2D, 0);
            }
            if (b->pos && b->n > 0 && g_arenas[d].d_pos) {
                be->i->copy_async(be->ctx, g_arenas[d].d_pos, b->pos, (size_t)b->n * sizeof(int32_t), HG4_CPY_H2D, 0);
            }
            if (g.use_slot_mask && b->n > 0) {
                if (pool->kv_cap > g_arenas[d].kv_meta_cap) {
                    if (g_arenas[d].d_cell_pos) be->i->free_buf(be->ctx, g_arenas[d].d_cell_pos);
                    if (g_arenas[d].d_cell_seq) be->i->free_buf(be->ctx, g_arenas[d].d_cell_seq);
                    if (!g_arenas[d].d_smeta)   g_arenas[d].d_smeta = be->i->alloc_buf(be->ctx, sizeof(hg4_graph_slot_meta_t), 64u, 0);
                    g_arenas[d].d_cell_pos = be->i->alloc_buf(be->ctx, (size_t)pool->kv_cap * sizeof(int32_t), 64u, 0);
                    g_arenas[d].d_cell_seq = be->i->alloc_buf(be->ctx, (size_t)pool->kv_cap * sizeof(uint64_t), 64u, 0);
                    g_arenas[d].kv_meta_cap = pool->kv_cap;
                }
                size_t nc = (size_t)g.slot_meta_host.n_cells;
                be->i->copy_async(be->ctx, g_arenas[d].d_cells, g.cell_idx, (size_t)b->n * sizeof(int32_t), HG4_CPY_H2D, 0);
                be->i->copy_async(be->ctx, g_arenas[d].d_seq, b->seq_mask, (size_t)b->n * sizeof(uint64_t), HG4_CPY_H2D, 0);
                be->i->copy_async(be->ctx, g_arenas[d].d_cell_pos, pool->cell_pos, nc * sizeof(int32_t), HG4_CPY_H2D, 0);
                be->i->copy_async(be->ctx, g_arenas[d].d_cell_seq, pool->cell_seq, nc * sizeof(uint64_t), HG4_CPY_H2D, 0);
                hg4_graph_slot_meta_t dmeta = {
                    (const int32_t *)g_arenas[d].d_pos,
                    (const uint64_t *)g_arenas[d].d_seq,
                    (const int32_t *)g_arenas[d].d_cell_pos,
                    (const uint64_t *)g_arenas[d].d_cell_seq,
                    g.slot_meta_host.n_cells,
                };
                be->i->copy_async(be->ctx, g_arenas[d].d_smeta, &dmeta, sizeof(dmeta), HG4_CPY_H2D, 0);
            }
        }
    }

    g.cur_dev = (m->n_layer > 0) ? g.layer_dev[0] : 0;
    const hg4_tensor_t *tok_embd = hg4_model_tensor(m, "token_embd.weight");
    int64_t embd_dim = m->n_embd > 0 ? (int64_t)m->n_embd : 64;
    hg4_gval_t *x_val = alloc_val(&g, g.cur_dev, embd_dim, (int64_t)b->n, 1, 1, HG4_DTYPE_RAW0_F32);
    if (!x_val) {
        free(g.ops); free(g.vals); free(g.layer_dev);
        return -1;
    }
    hg4_op_desc_t *eop = push_op(&g, HG4_OP_EMBED, g.cur_dev);
    if (!eop) {
        free(g.ops); free(g.vals); free(g.layer_dev);
        return -1;
    }
    eop->dst    = x_val->ptr;
    eop->src[0] = batch_tok_ptr(&g, g.cur_dev);
    eop->src[1] = resolve_weight(&g, tok_embd, g.cur_dev);
    memcpy(eop->ne, x_val->ne, sizeof(eop->ne));
    eop->ne[2]  = tok_embd ? tok_embd->ne[0] : 0;
    eop->dtype  = tok_embd ? tok_embd->dtype : HG4_DTYPE_RAW0_F32;
    eop->ip[0]  = (int32_t)b->n;
    eop->ip[1]  = (int32_t)g.n_tok_bucket;
    eop->ip[2]  = g.group_size;
    eop->ip[4]  = hg4_blob_hdr_size(tok_embd, eop->ne[2], embd_dim);

    void *x = x_val;
    for (uint32_t il = 0; il < m->n_layer; ++il) {
        g.cur_layer = (int32_t)il;
        g.cur_dev   = g.layer_dev[il];
        /* Ping-pong layer scratch: keep only residual x alive in first 64MB, reuse scratch above 64MB per layer */
        if (g.cur_dev >= 0 && g.cur_dev < pool->n_be &&
            is_gpu_backend(&pool->backends[g.cur_dev]) && g_arenas[g.cur_dev].cap >= (128u * 1024u * 1024u)) {
            size_t x_off = (size_t)((uint8_t *)((hg4_gval_t *)x)->ptr - (uint8_t *)g_arenas[g.cur_dev].base);
            size_t half = g_arenas[g.cur_dev].cap / 2u;
            g_arenas[g.cur_dev].used = (x_off < half) ? half : 0u;
        }
        x = ensure_dev(&g, (hg4_gval_t *)x, g.cur_dev);
        if (!x) {
            free(g.cell_idx); free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
        x = arch->build_layer(&g, il, x);
        if (!x) {
            free(g.cell_idx); free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
    }

    g.cur_dev = 0;
    const hg4_tensor_t *out_norm = hg4_model_tensor(m, "output_norm.weight");
    if (out_norm) {
        x = hg4_g_norm(&g, x, out_norm, m->norm_eps);
        if (!x) {
            free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
    }

    const hg4_tensor_t *out_w = hg4_model_tensor(m, "output.weight");
    if (!out_w) out_w = tok_embd;
    if (out_w) {
        x = hg4_g_linear(&g, x, out_w, NULL);
        if (!x) {
            free(g.cell_idx); free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
    }

    hg4_gval_t *arg_val = NULL;
    if (argmax_out && x && b->n > 0) {
        hg4_gval_t *xv = (hg4_gval_t *)x;
        arg_val = alloc_val(&g, xv->dev, (int64_t)b->n, 1, 1, 1, HG4_DTYPE_RAW0_F32);
        hg4_op_desc_t *aop = arg_val ? push_op(&g, HG4_OP_COPY, xv->dev) : NULL;
        if (!aop) {
            free(g.cell_idx); free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
        aop->dst    = arg_val->ptr;
        aop->src[0] = xv->ptr;
        aop->ne[0]  = xv->ne[0] > 0 ? xv->ne[0] : 1;
        aop->ne[1]  = (int64_t)b->n;
        aop->ip[3]  = 2; /* GPU/CPU row argmax inside captured graph */
    }

    int rc = 0;
    uint64_t gkey = hash_graph_key(g.n_tok_bucket, g.ops, g.n_ops);
    if (pool->n_be == 1 && b->n <= 64u && pool->backends[0].i && pool->backends[0].i->graph_exec) {
        rc = pool->backends[0].i->graph_exec(pool->backends[0].ctx, gkey, g.ops, g.n_ops, 0);
    } else {
        for (int i = 0; i < g.n_ops; ++i) {
            int d = g.ops[i].dev;
            if (d < 0 || d >= pool->n_be || !pool->backends[d].i) {
                rc = -1;
                break;
            }
            if (g.ops[i].op == HG4_OP_COPY && g.ops[i].ip[2] == HG4_CPY_P2P) {
                int src_d = g.ops[i].ip[0];
                if (src_d >= 0 && src_d < pool->n_be && pool->backends[src_d].i && pool->backends[src_d].i->synchronize) {
                    pool->backends[src_d].i->synchronize(pool->backends[src_d].ctx, 0);
                }
                if (pool->backends[d].i->event_sync) {
                    pool->backends[d].i->event_sync(pool->backends[d].ctx, 0, 0);
                }
            }
            if (pool->backends[d].i->dispatch_op) {
                rc = pool->backends[d].i->dispatch_op(pool->backends[d].ctx, &g.ops[i], 0);
                if (rc != 0) break;
            }
        }
    }

    if (rc == 0 && argmax_out && arg_val && b->n > 0) {
        if (!logits_out && pool->n_be == 1 && b->n <= 64u && is_gpu_backend(&pool->backends[0])) {
            if (g_fast_replay.m == m && g_fast_replay.pool == pool && g_fast_replay.n_tok == b->n &&
                g_fast_replay.use_slot_mask == g.use_slot_mask && g_fast_replay.gkey == gkey) {
                g_fast_replay.hits++;
                g_fast_replay.arg_ptr = arg_val->ptr;
            } else {
                g_fast_replay.m             = m;
                g_fast_replay.pool          = pool;
                g_fast_replay.n_tok         = b->n;
                g_fast_replay.use_slot_mask = g.use_slot_mask;
                g_fast_replay.gkey          = gkey;
                g_fast_replay.arg_ptr       = arg_val->ptr;
                g_fast_replay.hits          = 1;
            }
        }
        const hg4_backend_t *be = (arg_val->dev >= 0 && arg_val->dev < pool->n_be) ? &pool->backends[arg_val->dev] : NULL;
        int32_t *all_arg = (int32_t *)malloc((size_t)b->n * sizeof(int32_t));
        if (all_arg) {
            if (is_gpu_backend(be)) {
                be->i->copy_async(be->ctx, all_arg, arg_val->ptr, (size_t)b->n * sizeof(int32_t), HG4_CPY_D2H, 0);
                if (be->i->synchronize) be->i->synchronize(be->ctx, 0);
            } else {
                memcpy(all_arg, arg_val->ptr, (size_t)b->n * sizeof(int32_t));
            }
            size_t out_row = 0;
            for (uint32_t ti = 0; ti < b->n; ++ti) {
                int want = b->out ? (b->out[ti] != 0) : (ti == b->n - 1u);
                if (want) argmax_out[out_row++] = all_arg[ti];
            }
            free(all_arg);
        }
    }
    if (rc == 0 && logits_out && x && b->n > 0) {
        hg4_gval_t *xv = (hg4_gval_t *)x;
        size_t vocab = (size_t)(xv->ne[0] > 0 ? xv->ne[0] : 1);
        const hg4_backend_t *be = (xv->dev >= 0 && xv->dev < pool->n_be) ? &pool->backends[xv->dev] : NULL;
        int all_out = (b->out != NULL);
        if (all_out) {
            for (uint32_t ti = 0; ti < b->n; ++ti) {
                if (!b->out[ti]) { all_out = 0; break; }
            }
        }
        if (all_out) {
            size_t tot_bytes = (size_t)b->n * vocab * sizeof(float);
            if (is_gpu_backend(be)) {
                be->i->copy_async(be->ctx, logits_out, xv->ptr, tot_bytes, HG4_CPY_D2H, 0);
            } else if (xv->ptr) {
                memcpy(logits_out, xv->ptr, tot_bytes);
            }
        } else {
            size_t out_row = 0;
            for (uint32_t ti = 0; ti < b->n; ++ti) {
                int want = b->out ? (b->out[ti] != 0) : (ti == b->n - 1u);
                if (!want) continue;
                const float *src_row = (const float *)xv->ptr + (size_t)ti * vocab;
                float       *dst_row = logits_out + out_row * vocab;
                if (is_gpu_backend(be)) {
                    be->i->copy_async(be->ctx, dst_row, src_row, vocab * sizeof(float), HG4_CPY_D2H, 0);
                } else if (xv->ptr) {
                    memcpy(dst_row, src_row, vocab * sizeof(float));
                }
                out_row++;
            }
        }
        if (is_gpu_backend(be) && be->i->synchronize) be->i->synchronize(be->ctx, 0);
    }
    for (int vi = 0; vi < g.n_vals; vi++) {
        if (g.vals[vi].owned && g.vals[vi].ptr) {
            int d = g.vals[vi].dev;
            if (d >= 0 && d < pool->n_be && pool->backends[d].i && pool->backends[d].i->free_buf)
                pool->backends[d].i->free_buf(pool->backends[d].ctx, g.vals[vi].ptr);
        }
    }
    free(g.cell_idx);
    free(g.ops);
    free(g.vals);
    free(g.layer_dev);
    return rc;
}

int hg4_forward(const hg4_model_t *m, hg4_memory_pool_t *pool, const hg4_batch_t *b, float *logits_out) {
    return hg4_forward_impl(m, pool, b, logits_out, NULL);
}

int hg4_forward_argmax(const hg4_model_t *m, hg4_memory_pool_t *pool, const hg4_batch_t *b, int32_t *argmax_out) {
    return hg4_forward_impl(m, pool, b, NULL, argmax_out);
}
