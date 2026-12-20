#ifndef HG4_FORMAT_H
#define HG4_FORMAT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define HG4F_MAGIC "HG4F"
#define HG4F_VERSION 1u
#define HG4F_ALIGN 64u
#define HG4F_FLAG_SPLIT (1u << 0)
#define HG4F_FLAG_BIG_ENDIAN (1u << 1)

typedef enum {
    HG4_KV_U8 = 0, HG4_KV_I8, HG4_KV_U16, HG4_KV_I16,
    HG4_KV_U32, HG4_KV_I32, HG4_KV_U64, HG4_KV_I64,
    HG4_KV_F32, HG4_KV_F64, HG4_KV_BOOL, HG4_KV_STR, HG4_KV_ARR
} hg4_kv_type_t;

typedef enum {
    HG4_DTYPE_HG4R = 0,
    HG4_DTYPE_HG2R = 1,
    HG4_DTYPE_RAW0_F32 = 2,
    HG4_DTYPE_RAW0_F16 = 3,
    HG4_DTYPE_RAW0_BF16 = 4
} hg4_dtype_t;

typedef enum {
    HG4_PLACE_GPU = 0,
    HG4_PLACE_HOST = 1
} hg4_place_t;

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t flags;
    uint32_t alignment;
    uint64_t n_kv;
    uint64_t n_tensors;
} hg4f_header_t; /* 32 bytes exact */

typedef struct {
    char        *name;
    uint32_t     n_dims;
    int64_t      ne[4];
    uint32_t     dtype;
    uint32_t     place;
    uint64_t     offset;
    uint64_t     nbytes;
    int32_t      shard_idx;
    const void  *data; /* mmap pointer */
} hg4_tensor_t;

typedef struct {
    char         *key;
    hg4_kv_type_t type;
    uint32_t      arr_type;
    uint64_t      arr_len;
    union {
        uint64_t u64;
        int64_t  i64;
        double   f64;
        bool     b;
        char    *str;
        void    *arr;
    } v;
} hg4_kv_t;

typedef struct hg4_model {
    hg4_kv_t     *kvs;
    uint64_t      n_kv;
    hg4_tensor_t *tensors;
    uint64_t      n_tensors;
    void        **mmaps;
    size_t       *mmap_sizes;
    int           n_shards;
    char          arch[64];
    uint32_t      n_layer, n_embd, n_head, n_head_kv, n_ff, ctx_len;
    uint32_t      n_expert, n_expert_used;
    float         rope_theta, norm_eps;
    uint8_t      *layer_types; /* [n_layer] = hg4_lyr_t */
} hg4_model_t;

int                 hg4_model_open(const char *path, hg4_model_t *out);
void                hg4_model_close(hg4_model_t *m);
const hg4_kv_t     *hg4_model_kv(const hg4_model_t *m, const char *key);
const hg4_tensor_t *hg4_model_tensor(const hg4_model_t *m, const char *name);

#endif
