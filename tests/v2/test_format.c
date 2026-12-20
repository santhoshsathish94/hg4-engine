#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hg4_format.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

typedef struct {
    const char *name;
    uint32_t    n_dims;
    int64_t     ne[4];
    uint32_t    dtype;
    uint32_t    place;
    uint64_t    nbytes;
} expected_tensor_t;

static const expected_tensor_t EXPECTED_TENSORS[] = {
    { "token_embd.weight",      1 + 1, {  32,  64, 1, 1 }, HG4_DTYPE_RAW0_F16,  HG4_PLACE_HOST, 32u * 64u * 2u },
    { "blk.0.attn_norm.weight", 1,     {  64,   1, 1, 1 }, HG4_DTYPE_RAW0_F32,  HG4_PLACE_GPU,  64u * 4u },
    { "blk.0.attn_q.weight",    2,     {  64,  64, 1, 1 }, HG4_DTYPE_HG4R,      HG4_PLACE_GPU,  (64u * 64u) / 2u + 64u },
    { "blk.0.attn_k.weight",    2,     {  32,  64, 1, 1 }, HG4_DTYPE_HG2R,      HG4_PLACE_GPU,  (32u * 64u) / 4u + 32u },
    { "blk.0.ffn_gate.weight",  2,     { 128,  64, 1, 1 }, HG4_DTYPE_HG4R,      HG4_PLACE_GPU,  (128u * 64u) / 2u + 128u },
    { "blk.1.attn_norm.weight", 1,     {  64,   1, 1, 1 }, HG4_DTYPE_RAW0_BF16, HG4_PLACE_GPU,  64u * 2u },
    { "blk.1.attn_q.weight",    2,     {  64,  64, 1, 1 }, HG4_DTYPE_HG4R,      HG4_PLACE_GPU,  (64u * 64u) / 2u + 64u },
    { "blk.1.attn_k.weight",    2,     {  32,  64, 1, 1 }, HG4_DTYPE_HG2R,      HG4_PLACE_GPU,  (32u * 64u) / 4u + 32u },
    { "blk.1.ffn_down.weight",  2,     {  64, 128, 1, 1 }, HG4_DTYPE_HG4R,      HG4_PLACE_GPU,  (64u * 128u) / 2u + 64u },
    { "output_norm.weight",     1,     {  64,   1, 1, 1 }, HG4_DTYPE_RAW0_F32,  HG4_PLACE_GPU,  64u * 4u },
    { "output.weight",          2,     {  32,  64, 1, 1 }, HG4_DTYPE_RAW0_F16,  HG4_PLACE_GPU,  32u * 64u * 2u },
};

static int verify_model(const hg4_model_t *m, int expected_shards) {
    CHECK(m->n_shards == expected_shards);
    CHECK(strcmp(m->arch, "llama") == 0);
    CHECK(m->n_layer == 2);
    CHECK(m->n_embd == 64);
    CHECK(m->n_head == 4);
    CHECK(m->n_head_kv == 2);
    CHECK(m->n_ff == 128);
    CHECK(m->ctx_len == 512);
    CHECK(m->n_expert == 0);
    CHECK(m->n_expert_used == 0);
    CHECK(fabsf(m->rope_theta - 500000.0f) < 1e-3f);
    CHECK(fabsf(m->norm_eps - 1e-6f) < 1e-9f);
    CHECK(m->layer_types != NULL);
    CHECK(m->layer_types[0] == 0 && m->layer_types[1] == 0);

    /* Verify typed KVs */
    const hg4_kv_t *kv = NULL;
    kv = hg4_model_kv(m, "general.architecture");
    CHECK(kv && kv->type == HG4_KV_STR && strcmp(kv->v.str, "llama") == 0);

    kv = hg4_model_kv(m, "test.u8");
    CHECK(kv && kv->type == HG4_KV_U8 && kv->v.u64 == 250u);

    kv = hg4_model_kv(m, "test.i8");
    CHECK(kv && kv->type == HG4_KV_I8 && kv->v.i64 == -42);

    kv = hg4_model_kv(m, "test.u16");
    CHECK(kv && kv->type == HG4_KV_U16 && kv->v.u64 == 60000u);

    kv = hg4_model_kv(m, "test.i16");
    CHECK(kv && kv->type == HG4_KV_I16 && kv->v.i64 == -12345);

    kv = hg4_model_kv(m, "test.u32");
    CHECK(kv && kv->type == HG4_KV_U32 && kv->v.u64 == 3000000000ULL);

    kv = hg4_model_kv(m, "test.i32");
    CHECK(kv && kv->type == HG4_KV_I32 && kv->v.i64 == -123456789LL);

    kv = hg4_model_kv(m, "test.u64");
    CHECK(kv && kv->type == HG4_KV_U64 && kv->v.u64 == ((1ULL << 50) + 7ULL));

    kv = hg4_model_kv(m, "test.i64");
    CHECK(kv && kv->type == HG4_KV_I64 && kv->v.i64 == (-(1LL << 50) - 9LL));

    kv = hg4_model_kv(m, "test.f32");
    CHECK(kv && kv->type == HG4_KV_F32 && fabs(kv->v.f64 - 3.25) < 1e-6);

    kv = hg4_model_kv(m, "test.f64");
    CHECK(kv && kv->type == HG4_KV_F64 && fabs(kv->v.f64 - 2.718281828459045) < 1e-12);

    kv = hg4_model_kv(m, "test.bool");
    CHECK(kv && kv->type == HG4_KV_BOOL && kv->v.b == true);

    kv = hg4_model_kv(m, "test.str");
    CHECK(kv && kv->type == HG4_KV_STR && strcmp(kv->v.str, "hg4f-v1-ok") == 0);

    kv = hg4_model_kv(m, "test.arr_str");
    CHECK(kv && kv->type == HG4_KV_ARR && kv->arr_type == HG4_KV_STR && kv->arr_len == 3);
    {
        char **arr = (char **)kv->v.arr;
        CHECK(strcmp(arr[0], "tok0") == 0);
        CHECK(strcmp(arr[1], "tok1") == 0);
        CHECK(strcmp(arr[2], "tok2") == 0);
    }

    CHECK(hg4_model_kv(m, "nonexistent.key") == NULL);

    /* Verify tensors, 64B alignment, and byte-exact payload */
    size_t n_exp = sizeof(EXPECTED_TENSORS) / sizeof(EXPECTED_TENSORS[0]);
    CHECK(m->n_tensors == n_exp);

    for (size_t idx = 0; idx < n_exp; idx++) {
        const expected_tensor_t *e = &EXPECTED_TENSORS[idx];
        const hg4_tensor_t *t = hg4_model_tensor(m, e->name);
        CHECK(t != NULL);
        CHECK(t->n_dims == e->n_dims);
        for (int d = 0; d < 4; d++) {
            CHECK(t->ne[d] == e->ne[d]);
        }
        CHECK(t->dtype == e->dtype);
        CHECK(t->place == e->place);
        CHECK(t->nbytes == e->nbytes);
        CHECK((t->offset % HG4F_ALIGN) == 0);
        CHECK(((uintptr_t)t->data % HG4F_ALIGN) == 0);
        if (expected_shards == 1) {
            CHECK(t->shard_idx == 0);
        } else {
            CHECK(t->shard_idx == (int32_t)(idx % (size_t)expected_shards));
        }

        const uint8_t *p = (const uint8_t *)t->data;
        uint64_t seed = (uint64_t)(idx + 1);
        for (uint64_t i = 0; i < t->nbytes; i++) {
            uint8_t want = (uint8_t)((i * 31ULL + seed * 17ULL + 7ULL) & 0xFFULL);
            if (p[i] != want) {
                fprintf(stderr, "Payload mismatch in %s at byte %llu: got %u want %u\n",
                        e->name, (unsigned long long)i, p[i], want);
                return 1;
            }
        }
    }

    CHECK(hg4_model_tensor(m, "missing.weight") == NULL);
    return 0;
}

int main(void) {
    int rc = system("python3 python/hg4/hg4f_writer.py --tiny-llama -o build/tiny.hg4");
    CHECK(rc == 0);

    hg4_model_t m;
    CHECK(hg4_model_open("build/tiny.hg4", &m) == 0);
    CHECK(verify_model(&m, 1) == 0);
    hg4_model_close(&m);
    CHECK(m.kvs == NULL && m.tensors == NULL && m.mmaps == NULL && m.n_shards == 0);
    printf("PASS: single-file tiny.hg4 (11 tensors, 25 KVs, 64B-aligned, byte-exact)\n");

    rc = system("python3 python/hg4/hg4f_writer.py --tiny-llama --split-shards 3 -o build/tiny_split");
    CHECK(rc == 0);

    CHECK(hg4_model_open("build/tiny_split-00001-of-00003.hg4", &m) == 0);
    CHECK(verify_model(&m, 3) == 0);
    hg4_model_close(&m);
    printf("PASS: split-shard tiny_split-00001-of-00003.hg4 (3 shards auto-discovered, byte-exact)\n");

    remove("build/tiny.hg4");
    remove("build/tiny_split-00001-of-00003.hg4");
    remove("build/tiny_split-00002-of-00003.hg4");
    remove("build/tiny_split-00003-of-00003.hg4");
    return 0;
}
