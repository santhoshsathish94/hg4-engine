/* Opaque-handle C ABI wrapper for HG4 v2 (safe for ctypes / FFI without struct mirroring). */
#include "hg4_backend.h"
#include "hg4_format.h"
#include "hg4_graph.h"
#include "hg4_pool.h"
#include <stdlib.h>
#include <string.h>

extern const hg4_arch_t hg4_arch_llama;
extern const hg4_arch_t hg4_arch_qwen4;

typedef struct hg4_v2_session {
    hg4_model_t       model;
    hg4_backend_t     backends[HG4_MAX_DEV];
    int               n_be;
    hg4_memory_pool_t pool;
    int               vocab_size;
} hg4_v2_session_t;

hg4_v2_session_t *hg4_v2_open(const char *hg4_path, const char *backend_kind,
                              const int *devs, int n_devs,
                              uint32_t kv_cap, uint32_t n_slots) {
    if (!hg4_path || !backend_kind || n_devs <= 0 || n_devs > HG4_MAX_DEV) return NULL;
    hg4_register_arch(&hg4_arch_llama);
    hg4_register_arch(&hg4_arch_qwen4);

    hg4_v2_session_t *s = (hg4_v2_session_t *)calloc(1, sizeof(hg4_v2_session_t));
    if (!s) return NULL;

    if (hg4_model_open(hg4_path, &s->model) != 0) {
        free(s);
        return NULL;
    }

    for (int i = 0; i < n_devs; ++i) {
        int d = devs ? devs[i] : i;
        if (hg4_backend_init(backend_kind, d, &s->backends[i]) != 0) {
            for (int j = 0; j < i; ++j) hg4_backend_free(&s->backends[j]);
            hg4_model_close(&s->model);
            free(s);
            return NULL;
        }
        s->n_be++;
    }

    if (hg4_pool_init(&s->pool, &s->model, kv_cap, n_slots, s->backends, s->n_be) != 0) {
        for (int j = 0; j < s->n_be; ++j) hg4_backend_free(&s->backends[j]);
        hg4_model_close(&s->model);
        free(s);
        return NULL;
    }

    const hg4_tensor_t *emb = hg4_model_tensor(&s->model, "token_embd.weight");
    s->vocab_size = (int)(emb ? emb->ne[0] : 0);
    return s;
}

void hg4_v2_close(hg4_v2_session_t *s) {
    if (!s) return;
    hg4_pool_free(&s->pool);
    for (int i = 0; i < s->n_be; ++i) hg4_backend_free(&s->backends[i]);
    hg4_model_close(&s->model);
    free(s);
}

int hg4_v2_vocab_size(const hg4_v2_session_t *s) {
    return s ? s->vocab_size : 0;
}

int hg4_v2_n_layers(const hg4_v2_session_t *s) {
    return s ? (int)s->model.n_layer : 0;
}

int hg4_v2_forward(hg4_v2_session_t *s, const int32_t *tok, const int32_t *pos,
                   const uint64_t *seq_mask, const uint8_t *out_flags,
                   uint32_t n, float *logits_out) {
    if (!s || !tok || !pos || n == 0) return -1;
    hg4_batch_t b;
    b.tok      = (int32_t *)tok;
    b.pos      = (int32_t *)pos;
    b.seq_mask = (uint64_t *)seq_mask;
    b.out      = (uint8_t *)out_flags;
    b.n        = n;
    return hg4_forward(&s->model, &s->pool, &b, logits_out);
}

int hg4_v2_forward_argmax(hg4_v2_session_t *s, const int32_t *tok, const int32_t *pos,
                          const uint64_t *seq_mask, const uint8_t *out_flags,
                          uint32_t n, int32_t *argmax_out) {
    if (!s || !tok || !pos || !argmax_out || n == 0 || s->vocab_size <= 0) return -1;
    uint32_t n_out = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (out_flags ? (out_flags[i] != 0) : (i == n - 1u)) n_out++;
    }
    if (n_out == 0) return 0;
    float *logits = (float *)malloc((size_t)n_out * (size_t)s->vocab_size * sizeof(float));
    if (!logits) return -1;
    int rc = hg4_v2_forward(s, tok, pos, seq_mask, out_flags, n, logits);
    if (rc == 0) {
        int V = s->vocab_size;
        for (uint32_t r = 0; r < n_out; ++r) {
            const float *row = logits + (size_t)r * (size_t)V;
            int best = 0;
            float bv = row[0];
            for (int i = 1; i < V; ++i) {
                if (row[i] > bv) { bv = row[i]; best = i; }
            }
            argmax_out[r] = best;
        }
    }
    free(logits);
    return rc;
}

void hg4_v2_seq_cp(hg4_v2_session_t *s, int src, int dst, int32_t p0, int32_t p1) {
    if (!s) return;
    hg4_pool_seq_cp(&s->pool, src, dst, p0, p1);
}

void hg4_v2_seq_rm(hg4_v2_session_t *s, int seq, int32_t p0, int32_t p1) {
    if (!s) return;
    hg4_pool_seq_rm(&s->pool, seq, p0, p1);
}
