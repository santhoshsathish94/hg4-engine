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
    int32_t            cur_dev;
    int32_t            cur_layer;
    uint32_t           n_tok_bucket;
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
    return n;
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
    if (g->pool && g->pool->backends && dev >= 0 && dev < g->pool->n_be &&
        g->pool->backends[dev].i && g->pool->backends[dev].i->alloc_buf) {
        v->ptr = g->pool->backends[dev].i->alloc_buf(g->pool->backends[dev].ctx, nbytes, 64u, 0);
        v->owned = (v->ptr != NULL);
    } else {
        g->next_ptr += 256u;
        v->ptr = (void *)g->next_ptr;
    }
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
    op->src[1] = w ? w->data : NULL;
    memcpy(op->ne, out->ne, sizeof(op->ne));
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
        if (w->ne[1] > 0)      out_dim = w->ne[1];
        else if (w->ne[0] > 0) out_dim = w->ne[0];
    }

    hg4_gval_t *out = alloc_val(g, g->cur_dev, out_dim, x->ne[1], x->ne[2], x->ne[3], dt);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, mop, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = x->ptr;
    op->src[1] = w ? w->data : NULL;
    op->src[2] = b ? b->data : NULL;
    memcpy(op->ne, out->ne, sizeof(op->ne));
    op->ne[2]  = x->ne[0];
    op->dtype  = dt;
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
    op->src[1] = g->batch ? g->batch->pos : NULL;
    int64_t hd = (g->m && g->m->n_head > 0) ? (int64_t)(g->m->n_embd / g->m->n_head) : x->ne[0];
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

    hg4_gval_t *out = alloc_val(g, g->cur_dev, q->ne[0], q->ne[1], q->ne[2], q->ne[3], q->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *op = push_op(g, HG4_OP_ATTN_PAGED, g->cur_dev);
    if (!op) return NULL;
    op->dst    = out->ptr;
    op->src[0] = q->ptr;
    op->src[1] = k->ptr;
    op->src[2] = v->ptr;
    int64_t ahd = (g->m && g->m->n_head > 0) ? (int64_t)(g->m->n_embd / g->m->n_head) : q->ne[0];
    if (ahd <= 0) ahd = q->ne[0];
    op->src[3] = g->batch ? g->batch->pos : NULL;
    op->ne[0]  = ahd;
    op->ne[1]  = (g->m && g->m->n_head > 0) ? (int64_t)g->m->n_head : 1;
    op->ne[2]  = (g->m && g->m->n_head_kv > 0) ? (int64_t)g->m->n_head_kv : op->ne[1];
    op->ne[3]  = q->ne[1] > 0 ? q->ne[1] : 1;
    op->dtype  = out->dtype;
    op->ip[0]  = (int32_t)(k->ne[1] > 0 ? k->ne[1] : 1);
    op->ip[1]  = (g->m && g->m->layer_types && (uint32_t)il < g->m->n_layer)
                     ? (int32_t)g->m->layer_types[il]
                     : (int32_t)HG4_LYR_ATTN;
    op->ip[2]  = il;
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

    hg4_gval_t *route = alloc_val(g, g->cur_dev, g->m->n_expert_used, x->ne[1], 1, 1, HG4_DTYPE_RAW0_F32);
    if (!route) return NULL;
    hg4_op_desc_t *rop = push_op(g, HG4_OP_MOE_ROUTE, g->cur_dev);
    if (!rop) return NULL;
    rop->dst    = route->ptr;
    rop->src[0] = x->ptr;
    memcpy(rop->ne, route->ne, sizeof(rop->ne));
    rop->dtype  = route->dtype;
    rop->ip[0]  = il;
    rop->ip[1]  = (int32_t)g->m->n_expert;
    rop->ip[2]  = (int32_t)g->m->n_expert_used;

    hg4_gval_t *out = alloc_val(g, g->cur_dev, x->ne[0], x->ne[1], x->ne[2], x->ne[3], x->dtype);
    if (!out) return NULL;
    hg4_op_desc_t *fop = push_op(g, HG4_OP_MOE_FFN, g->cur_dev);
    if (!fop) return NULL;
    fop->dst    = out->ptr;
    fop->src[0] = x->ptr;
    fop->src[1] = route->ptr;
    memcpy(fop->ne, out->ne, sizeof(fop->ne));
    fop->dtype  = out->dtype;
    fop->ip[0]  = il;
    return out;
}

void *hg4_g_gdn(hg4_gctx *g, void *x_ptr, int il) {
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
    hg4_op_desc_t *gop = push_op(g, HG4_OP_GDN_STEP, g->cur_dev);
    if (!gop) return NULL;
    gop->dst    = out->ptr;
    gop->src[0] = conv->ptr;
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

int hg4_forward(const hg4_model_t *m, hg4_memory_pool_t *pool, const hg4_batch_t *b, float *logits_out) {
    if (!m || !pool || !b || pool->n_be <= 0 || !pool->backends) return -1;

    const hg4_arch_t *arch = hg4_find_arch(m->arch);
    if (!arch || !arch->build_layer) return -1;

    hg4_gctx g;
    memset(&g, 0, sizeof(g));
    g.m            = m;
    g.pool         = pool;
    g.batch        = b;
    g.n_tok_bucket = bucket_tokens(b->n);
    g.cap_ops      = 64 + (int)m->n_layer * 32;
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

    g.cur_dev = (m->n_layer > 0) ? g.layer_dev[0] : 0;
    const hg4_tensor_t *tok_embd = hg4_model_tensor(m, "token_embd.weight");
    int64_t embd_dim = m->n_embd > 0 ? (int64_t)m->n_embd : 64;
    hg4_gval_t *x_val = alloc_val(&g, g.cur_dev, embd_dim, (int64_t)g.n_tok_bucket, 1, 1, HG4_DTYPE_RAW0_F16);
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
    eop->src[0] = tok_embd ? tok_embd->data : NULL;
    eop->src[1] = b->tok;
    memcpy(eop->ne, x_val->ne, sizeof(eop->ne));
    eop->dtype  = x_val->dtype;
    eop->ip[0]  = (int32_t)b->n;
    eop->ip[1]  = (int32_t)g.n_tok_bucket;

    void *x = x_val;
    for (uint32_t il = 0; il < m->n_layer; ++il) {
        g.cur_layer = (int32_t)il;
        g.cur_dev   = g.layer_dev[il];
        x = ensure_dev(&g, (hg4_gval_t *)x, g.cur_dev);
        if (!x) {
            free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
        x = arch->build_layer(&g, il, x);
        if (!x) {
            free(g.ops); free(g.vals); free(g.layer_dev);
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
            free(g.ops); free(g.vals); free(g.layer_dev);
            return -1;
        }
    }

    int rc = 0;
    uint64_t gkey = hash_graph_key(g.n_tok_bucket, g.ops, g.n_ops);
    if (pool->n_be == 1 && b->n <= 32u && pool->backends[0].i && pool->backends[0].i->graph_exec) {
        rc = pool->backends[0].i->graph_exec(pool->backends[0].ctx, gkey, g.ops, g.n_ops, 0);
    } else {
        for (int i = 0; i < g.n_ops; ++i) {
            int d = g.ops[i].dev;
            if (d < 0 || d >= pool->n_be || !pool->backends[d].i) {
                rc = -1;
                break;
            }
            if (g.ops[i].op == HG4_OP_COPY && g.ops[i].ip[0] != g.ops[i].ip[1]) {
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

    (void)logits_out;
    for (int vi = 0; vi < g.n_vals; vi++) {
        if (g.vals[vi].owned && g.vals[vi].ptr) {
            int d = g.vals[vi].dev;
            if (d >= 0 && d < pool->n_be && pool->backends[d].i && pool->backends[d].i->free_buf)
                pool->backends[d].i->free_buf(pool->backends[d].ctx, g.vals[vi].ptr);
        }
    }
    free(g.ops);
    free(g.vals);
    free(g.layer_dev);
    return rc;
}
