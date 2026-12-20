#define _POSIX_C_SOURCE 200809L

#include "hg4_format.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(hg4f_header_t) == 32, "hg4f_header_t must be 32 bytes");

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} hg4_cursor_t;

static int read_bytes(hg4_cursor_t *c, void *dst, size_t n) {
    if (n > c->size - c->pos) {
        return -1;
    }
    if (n > 0) {
        memcpy(dst, c->base + c->pos, n);
        c->pos += n;
    }
    return 0;
}

static int read_u8(hg4_cursor_t *c, uint8_t *out) {
    return read_bytes(c, out, 1);
}

static int read_u16(hg4_cursor_t *c, uint16_t *out) {
    return read_bytes(c, out, 2);
}

static int read_u32(hg4_cursor_t *c, uint32_t *out) {
    return read_bytes(c, out, 4);
}

static int read_u64(hg4_cursor_t *c, uint64_t *out) {
    return read_bytes(c, out, 8);
}

static int read_i64(hg4_cursor_t *c, int64_t *out) {
    return read_bytes(c, out, 8);
}

static int read_str(hg4_cursor_t *c, char **out) {
    uint32_t len = 0;
    if (read_u32(c, &len) != 0) {
        return -1;
    }
    if ((size_t)len > c->size - c->pos) {
        return -1;
    }
    char *s = (char *)malloc((size_t)len + 1u);
    if (!s) {
        return -1;
    }
    if (len > 0) {
        memcpy(s, c->base + c->pos, len);
        c->pos += len;
    }
    s[len] = '\0';
    *out = s;
    return 0;
}

static size_t kv_elem_size(uint32_t t) {
    switch ((hg4_kv_type_t)t) {
        case HG4_KV_U8:
        case HG4_KV_I8:
        case HG4_KV_BOOL: return 1;
        case HG4_KV_U16:
        case HG4_KV_I16:  return 2;
        case HG4_KV_U32:
        case HG4_KV_I32:
        case HG4_KV_F32:  return 4;
        case HG4_KV_U64:
        case HG4_KV_I64:
        case HG4_KV_F64:  return 8;
        case HG4_KV_STR:  return sizeof(char *);
        default:          return 0;
    }
}

static void free_kv(hg4_kv_t *kv) {
    free(kv->key);
    kv->key = NULL;
    if (kv->type == HG4_KV_STR) {
        free(kv->v.str);
        kv->v.str = NULL;
    } else if (kv->type == HG4_KV_ARR) {
        if (kv->arr_type == HG4_KV_STR && kv->v.arr != NULL) {
            char **arr = (char **)kv->v.arr;
            for (uint64_t i = 0; i < kv->arr_len; i++) {
                free(arr[i]);
            }
        }
        free(kv->v.arr);
        kv->v.arr = NULL;
    }
}

static int read_kv_entry(hg4_cursor_t *c, hg4_kv_t *kv) {
    memset(kv, 0, sizeof(*kv));
    if (read_str(c, &kv->key) != 0) {
        return -1;
    }
    uint32_t t = 0;
    if (read_u32(c, &t) != 0 || t > (uint32_t)HG4_KV_ARR) {
        free_kv(kv);
        return -1;
    }
    kv->type = (hg4_kv_type_t)t;

    switch (kv->type) {
        case HG4_KV_U8: {
            uint8_t v = 0;
            if (read_u8(c, &v) != 0) goto fail;
            kv->v.u64 = v;
            break;
        }
        case HG4_KV_I8: {
            int8_t v = 0;
            if (read_bytes(c, &v, 1) != 0) goto fail;
            kv->v.i64 = v;
            break;
        }
        case HG4_KV_U16: {
            uint16_t v = 0;
            if (read_u16(c, &v) != 0) goto fail;
            kv->v.u64 = v;
            break;
        }
        case HG4_KV_I16: {
            int16_t v = 0;
            if (read_bytes(c, &v, 2) != 0) goto fail;
            kv->v.i64 = v;
            break;
        }
        case HG4_KV_U32: {
            uint32_t v = 0;
            if (read_u32(c, &v) != 0) goto fail;
            kv->v.u64 = v;
            break;
        }
        case HG4_KV_I32: {
            int32_t v = 0;
            if (read_bytes(c, &v, 4) != 0) goto fail;
            kv->v.i64 = v;
            break;
        }
        case HG4_KV_U64: {
            uint64_t v = 0;
            if (read_u64(c, &v) != 0) goto fail;
            kv->v.u64 = v;
            break;
        }
        case HG4_KV_I64: {
            int64_t v = 0;
            if (read_i64(c, &v) != 0) goto fail;
            kv->v.i64 = v;
            break;
        }
        case HG4_KV_F32: {
            float v = 0.0f;
            if (read_bytes(c, &v, 4) != 0) goto fail;
            kv->v.f64 = (double)v;
            break;
        }
        case HG4_KV_F64: {
            double v = 0.0;
            if (read_bytes(c, &v, 8) != 0) goto fail;
            kv->v.f64 = v;
            break;
        }
        case HG4_KV_BOOL: {
            uint8_t v = 0;
            if (read_u8(c, &v) != 0) goto fail;
            kv->v.b = (v != 0);
            break;
        }
        case HG4_KV_STR: {
            if (read_str(c, &kv->v.str) != 0) goto fail;
            break;
        }
        case HG4_KV_ARR: {
            uint32_t at = 0;
            uint64_t alen = 0;
            if (read_u32(c, &at) != 0 || at >= (uint32_t)HG4_KV_ARR) goto fail;
            if (read_u64(c, &alen) != 0) goto fail;
            kv->arr_type = at;
            kv->arr_len = alen;
            if (alen == 0) {
                kv->v.arr = NULL;
                break;
            }
            size_t esz = kv_elem_size(at);
            if (esz == 0 || alen > SIZE_MAX / esz) goto fail;
            if (at == (uint32_t)HG4_KV_STR) {
                char **arr = (char **)calloc((size_t)alen, sizeof(char *));
                if (!arr) goto fail;
                kv->v.arr = arr;
                for (uint64_t i = 0; i < alen; i++) {
                    if (read_str(c, &arr[i]) != 0) goto fail;
                }
            } else {
                size_t total = (size_t)alen * esz;
                if (total > c->size - c->pos) goto fail;
                void *arr = malloc(total);
                if (!arr) goto fail;
                if (read_bytes(c, arr, total) != 0) {
                    free(arr);
                    goto fail;
                }
                kv->v.arr = arr;
            }
            break;
        }
        default:
            goto fail;
    }
    return 0;

fail:
    free_kv(kv);
    return -1;
}

static int parse_split_pattern(const char *path, size_t *prefix_len, int *shard_no, int *total_shards) {
    /* Match: <prefix>-XXXXX-of-YYYYY.hg4 */
    size_t len = strlen(path);
    const char *suffix = ".hg4";
    size_t suf_len = 4;
    if (len <= 19) return 0; /* minimum: X-00001-of-00002.hg4 */
    if (strcmp(path + len - suf_len, suffix) != 0) return 0;

    const char *p = path + len - suf_len - 15; /* -XXXXX-of-YYYYY */
    if (p[0] != '-') return 0;
    for (int i = 1; i <= 5; i++) {
        if (!isdigit((unsigned char)p[i])) return 0;
    }
    if (memcmp(p + 6, "-of-", 4) != 0) return 0;
    for (int i = 10; i <= 14; i++) {
        if (!isdigit((unsigned char)p[i])) return 0;
    }

    int s_no = 0;
    int t_no = 0;
    for (int i = 1; i <= 5; i++) s_no = s_no * 10 + (p[i] - '0');
    for (int i = 10; i <= 14; i++) t_no = t_no * 10 + (p[i] - '0');
    if (t_no <= 1 || s_no < 1 || s_no > t_no) return 0;

    *prefix_len = (size_t)(p - path);
    *shard_no = s_no;
    *total_shards = t_no;
    return 1;
}

static uint32_t kv_to_u32(const hg4_model_t *m, const char *key, uint32_t def_val) {
    const hg4_kv_t *kv = hg4_model_kv(m, key);
    if (!kv) return def_val;
    switch (kv->type) {
        case HG4_KV_U8:
        case HG4_KV_U16:
        case HG4_KV_U32:
        case HG4_KV_U64:
            return (uint32_t)kv->v.u64;
        case HG4_KV_I8:
        case HG4_KV_I16:
        case HG4_KV_I32:
        case HG4_KV_I64:
            return kv->v.i64 >= 0 ? (uint32_t)kv->v.i64 : def_val;
        default:
            return def_val;
    }
}

static float kv_to_f32(const hg4_model_t *m, const char *key, float def_val) {
    const hg4_kv_t *kv = hg4_model_kv(m, key);
    if (!kv) return def_val;
    if (kv->type == HG4_KV_F32 || kv->type == HG4_KV_F64) {
        return (float)kv->v.f64;
    }
    return def_val;
}

static void populate_model_fields(hg4_model_t *m) {
    const hg4_kv_t *arch_kv = hg4_model_kv(m, "general.architecture");
    if (arch_kv && arch_kv->type == HG4_KV_STR && arch_kv->v.str) {
        snprintf(m->arch, sizeof(m->arch), "%s", arch_kv->v.str);
    } else {
        snprintf(m->arch, sizeof(m->arch), "llama");
    }

    char key[160];
    snprintf(key, sizeof(key), "%s.block_count", m->arch);
    m->n_layer = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.embedding_length", m->arch);
    m->n_embd = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.attention.head_count", m->arch);
    m->n_head = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.attention.head_count_kv", m->arch);
    m->n_head_kv = kv_to_u32(m, key, m->n_head);

    snprintf(key, sizeof(key), "%s.feed_forward_length", m->arch);
    m->n_ff = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.context_length", m->arch);
    m->ctx_len = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.expert_count", m->arch);
    m->n_expert = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.expert_used_count", m->arch);
    m->n_expert_used = kv_to_u32(m, key, 0);

    snprintf(key, sizeof(key), "%s.rope.freq_base", m->arch);
    m->rope_theta = kv_to_f32(m, key, 10000.0f);

    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", m->arch);
    m->norm_eps = kv_to_f32(m, key, 1e-5f);

    if (m->n_layer > 0) {
        m->layer_types = (uint8_t *)calloc(m->n_layer, sizeof(uint8_t));
        if (m->layer_types) {
            snprintf(key, sizeof(key), "%s.layer_types", m->arch);
            const hg4_kv_t *lt = hg4_model_kv(m, key);
            if (lt && lt->type == HG4_KV_ARR && lt->arr_type == HG4_KV_U8 && lt->v.arr) {
                uint64_t n = lt->arr_len < m->n_layer ? lt->arr_len : m->n_layer;
                memcpy(m->layer_types, lt->v.arr, (size_t)n);
            }
        }
    }
}

static int load_shard(const char *shard_path, int shard_idx, hg4_model_t *m) {
    int fd = open(shard_path, O_RDONLY);
    if (fd < 0) {
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(hg4f_header_t)) {
        close(fd);
        return -1;
    }
    size_t fsize = (size_t)st.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        return -1;
    }

    m->mmaps[shard_idx] = base;
    m->mmap_sizes[shard_idx] = fsize;

    hg4_cursor_t c = { (const uint8_t *)base, fsize, 0 };
    hg4f_header_t hdr;
    if (read_bytes(&c, &hdr, sizeof(hdr)) != 0) {
        return -1;
    }
    if (memcmp(hdr.magic, HG4F_MAGIC, 4) != 0) {
        return -1;
    }
    if (hdr.version != HG4F_VERSION) {
        return -1;
    }
    if ((hdr.flags & HG4F_FLAG_BIG_ENDIAN) != 0) {
        return -1;
    }
    uint32_t align = hdr.alignment ? hdr.alignment : HG4F_ALIGN;
    if (align == 0 || (align & (align - 1u)) != 0) {
        return -1;
    }

    /* Read KVs */
    if (hdr.n_kv > 0) {
        if (hdr.n_kv > SIZE_MAX / sizeof(hg4_kv_t) - m->n_kv) return -1;
        hg4_kv_t *new_kvs = (hg4_kv_t *)realloc(m->kvs, (size_t)(m->n_kv + hdr.n_kv) * sizeof(hg4_kv_t));
        if (!new_kvs) return -1;
        m->kvs = new_kvs;
        for (uint64_t i = 0; i < hdr.n_kv; i++) {
            hg4_kv_t tmp;
            if (read_kv_entry(&c, &tmp) != 0) {
                return -1;
            }
            if (shard_idx > 0 && hg4_model_kv(m, tmp.key) != NULL) {
                free_kv(&tmp);
            } else {
                m->kvs[m->n_kv++] = tmp;
            }
        }
    }

    /* Read tensors */
    uint64_t first_tensor_idx = m->n_tensors;
    if (hdr.n_tensors > 0) {
        if (hdr.n_tensors > SIZE_MAX / sizeof(hg4_tensor_t) - m->n_tensors) return -1;
        hg4_tensor_t *new_ts = (hg4_tensor_t *)realloc(m->tensors, (size_t)(m->n_tensors + hdr.n_tensors) * sizeof(hg4_tensor_t));
        if (!new_ts) return -1;
        m->tensors = new_ts;

        for (uint64_t i = 0; i < hdr.n_tensors; i++) {
            hg4_tensor_t *t = &m->tensors[m->n_tensors];
            memset(t, 0, sizeof(*t));
            if (read_str(&c, &t->name) != 0) {
                return -1;
            }
            m->n_tensors++;

            if (read_u32(&c, &t->n_dims) != 0 || t->n_dims == 0 || t->n_dims > 4) {
                return -1;
            }
            for (int d = 0; d < 4; d++) {
                if (read_i64(&c, &t->ne[d]) != 0) return -1;
            }
            if (read_u32(&c, &t->dtype) != 0 || t->dtype > (uint32_t)HG4_DTYPE_RAW0_BF16) {
                return -1;
            }
            if (read_u32(&c, &t->place) != 0 || t->place > (uint32_t)HG4_PLACE_HOST) {
                return -1;
            }
            if (read_u64(&c, &t->offset) != 0) return -1;
            if (read_u64(&c, &t->nbytes) != 0) return -1;

            if ((t->offset % align) != 0) return -1;
            if (t->offset > fsize || t->nbytes > fsize - t->offset) return -1;

            t->shard_idx = shard_idx;
            t->data = (const uint8_t *)base + t->offset;
        }
    }

    /* Ensure tensor payloads start at or after metadata end */
    size_t meta_end = (c.pos + align - 1u) & ~((size_t)align - 1u);
    for (uint64_t i = first_tensor_idx; i < m->n_tensors; i++) {
        if (m->tensors[i].offset < meta_end) {
            return -1;
        }
    }

    return 0;
}

int hg4_model_open(const char *path, hg4_model_t *out) {
    if (!path || !out) {
        return -EINVAL;
    }
    memset(out, 0, sizeof(*out));

    size_t prefix_len = 0;
    int shard_no = 0;
    int total_shards = 1;
    int is_split = parse_split_pattern(path, &prefix_len, &shard_no, &total_shards);
    int n_shards = is_split ? total_shards : 1;

    out->mmaps = (void **)calloc((size_t)n_shards, sizeof(void *));
    out->mmap_sizes = (size_t *)calloc((size_t)n_shards, sizeof(size_t));
    if (!out->mmaps || !out->mmap_sizes) {
        hg4_model_close(out);
        return -ENOMEM;
    }
    out->n_shards = n_shards;

    if (!is_split) {
        if (load_shard(path, 0, out) != 0) {
            hg4_model_close(out);
            return -1;
        }
    } else {
        size_t buf_len = prefix_len + 32;
        char *shard_path = (char *)malloc(buf_len);
        if (!shard_path) {
            hg4_model_close(out);
            return -ENOMEM;
        }
        for (int s = 0; s < n_shards; s++) {
            snprintf(shard_path, buf_len, "%.*s-%05d-of-%05d.hg4",
                     (int)prefix_len, path, s + 1, n_shards);
            if (load_shard(shard_path, s, out) != 0) {
                free(shard_path);
                hg4_model_close(out);
                return -1;
            }
        }
        free(shard_path);
    }

    populate_model_fields(out);
    return 0;
}

void hg4_model_close(hg4_model_t *m) {
    if (!m) return;

    if (m->kvs) {
        for (uint64_t i = 0; i < m->n_kv; i++) {
            free_kv(&m->kvs[i]);
        }
        free(m->kvs);
    }
    if (m->tensors) {
        for (uint64_t i = 0; i < m->n_tensors; i++) {
            free(m->tensors[i].name);
        }
        free(m->tensors);
    }
    if (m->mmaps && m->mmap_sizes) {
        for (int i = 0; i < m->n_shards; i++) {
            if (m->mmaps[i] && m->mmaps[i] != MAP_FAILED && m->mmap_sizes[i] > 0) {
                munmap(m->mmaps[i], m->mmap_sizes[i]);
            }
        }
    }
    free(m->mmaps);
    free(m->mmap_sizes);
    free(m->layer_types);
    memset(m, 0, sizeof(*m));
}

const hg4_kv_t *hg4_model_kv(const hg4_model_t *m, const char *key) {
    if (!m || !key || !m->kvs) return NULL;
    for (uint64_t i = 0; i < m->n_kv; i++) {
        if (m->kvs[i].key && strcmp(m->kvs[i].key, key) == 0) {
            return &m->kvs[i];
        }
    }
    return NULL;
}

const hg4_tensor_t *hg4_model_tensor(const hg4_model_t *m, const char *name) {
    if (!m || !name || !m->tensors) return NULL;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        if (m->tensors[i].name && strcmp(m->tensors[i].name, name) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}
