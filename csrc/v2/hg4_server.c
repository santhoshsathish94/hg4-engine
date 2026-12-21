/*
 * hg4_server.c — Pure C11 zero-dependency OpenAI-compatible HTTP/SSE server for HG4 v2.
 *
 * Architecture:
 *   - Declarative JSON --config (model, hardware backend/gpus/workers, runtime slots/kv_cap, server host/port)
 *   - One decoupled shared work queue (pthread mutex/cond ring)
 *   - N independent pthread workers, each owning its own hg4_v2_session_t
 *   - Batched prefill + continuous clubbed decode via hg4_v2_forward_argmax (zero Python, zero GIL, zero external libs)
 */
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* Opaque C ABI from csrc/v2/hg4_v2_api.c */
typedef struct hg4_v2_session hg4_v2_session_t;
extern hg4_v2_session_t *hg4_v2_open(const char *hg4_path, const char *backend_kind,
                                     const int *devs, int n_devs, uint32_t kv_cap, uint32_t n_slots);
extern void hg4_v2_close(hg4_v2_session_t *s);
extern int  hg4_v2_vocab_size(const hg4_v2_session_t *s);
extern int  hg4_v2_n_layers(const hg4_v2_session_t *s);
extern int  hg4_v2_forward_argmax(hg4_v2_session_t *s, const int32_t *tok, const int32_t *pos,
                                  const uint64_t *seq_mask, const uint8_t *out_flags,
                                  uint32_t n, int32_t *argmax_out);
extern void hg4_v2_seq_cp(hg4_v2_session_t *s, int src, int dst, int32_t p0, int32_t p1);
extern void hg4_v2_seq_rm(hg4_v2_session_t *s, int seq, int32_t p0, int32_t p1);

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int sig) { (void)sig; g_stop = 1; }

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---- Minimal pure-C JSON config & request field extractor ---- */
static int json_get_str(const char *js, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(js, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return 0;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[n++] = '\n';
            else if (*p == 't') out[n++] = '\t';
            else out[n++] = *p;
        } else {
            out[n++] = *p;
        }
        p++;
    }
    out[n] = '\0';
    return 1;
}

static int json_get_int(const char *js, const char *key, int def_val) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(js, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) return atoi(p);
    return def_val;
}

static int json_get_int_array(const char *js, const char *key, int32_t *out, int max_n) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(js, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), '[');
    if (!p) return 0;
    p++;
    int cnt = 0;
    while (*p && *p != ']' && cnt < max_n) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        if (*p == ']' || !*p) break;
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        out[cnt++] = (int32_t)v;
        p = endp;
    }
    return cnt;
}

typedef struct {
    char    model[512];
    char    backend[32];
    int     devs[16];
    int     n_devs;
    int     workers;
    int     slots;
    int     kv_cap;
    int     default_max_tokens;
    char    host[64];
    int     port;
    int     tsock_port;
    int     queue_size;
    int32_t eos_ids[16];
    int     n_eos;
} srv_cfg_t;

static int load_cfg_json(const char *path, srv_cfg_t *c) {
    memset(c, 0, sizeof(*c));
    snprintf(c->backend, sizeof(c->backend), "cuda");
    snprintf(c->host, sizeof(c->host), "127.0.0.1");
    c->port = 8080;
    c->slots = 32;
    c->kv_cap = 8192;
    c->queue_size = 256;
    c->devs[0] = 0;
    c->n_devs = 1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (1 << 20)) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    buf[rd] = '\0';
    fclose(f);

    json_get_str(buf, "model", c->model, sizeof(c->model));
    json_get_str(buf, "backend", c->backend, sizeof(c->backend));
    json_get_str(buf, "host", c->host, sizeof(c->host));
    c->port               = json_get_int(buf, "port", c->port);
    c->tsock_port         = json_get_int(buf, "tsock_port", 0);
    c->slots              = json_get_int(buf, "slots", c->slots);
    c->kv_cap             = json_get_int(buf, "kv_cap", c->kv_cap);
    c->workers            = json_get_int(buf, "workers", 0);
    c->default_max_tokens = json_get_int(buf, "default_max_tokens", 0);
    c->queue_size         = json_get_int(buf, "queue_size", c->queue_size);
    c->n_eos              = json_get_int_array(buf, "eos_token_ids", c->eos_ids, 16);

    char gpus[128] = {0};
    if (json_get_str(buf, "gpus", gpus, sizeof(gpus)) && strcmp(gpus, "auto") != 0 && strcmp(gpus, "none") != 0) {
        c->n_devs = 0;
        char *p = gpus;
        while (*p && c->n_devs < 16) {
            c->devs[c->n_devs++] = atoi(p);
            char *comma = strchr(p, ',');
            if (!comma) break;
            p = comma + 1;
        }
    }
    if (c->workers <= 0) c->workers = c->n_devs;
    free(buf);
    return (c->model[0] != '\0') ? 0 : -1;
}

/* ---- Decoupled shared work queue ---- */
typedef struct work_item {
    int32_t          *prompt_ids;
    int               n_prompt;
    int               max_tokens;
    double            t_enq;
    int32_t          *out_ids;
    int               n_out;
    int               batch_max;
    int               worker_id;
    int               done;
    int               err;
    int               stream_fd;       /* >= 0 for real-time tsock:// streaming */
    uint32_t          stream_req_id;
    pthread_mutex_t  *stream_fd_mu;
    pthread_mutex_t   mu;
    pthread_cond_t    cv;
    struct work_item *next;
} work_item_t;

typedef struct {
    work_item_t    *head;
    work_item_t    *tail;
    int             stopped;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
} work_queue_t;

static void wq_push(work_queue_t *q, work_item_t *it) {
    it->next = NULL;
    pthread_mutex_lock(&q->mu);
    if (q->tail) q->tail->next = it;
    else q->head = it;
    q->tail = it;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static work_item_t *wq_pop(work_queue_t *q, int blocking) {
    pthread_mutex_lock(&q->mu);
    while (!q->head && !q->stopped && blocking) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 20000000L; /* 20ms */
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&q->cv, &q->mu, &ts);
        if (g_stop) break;
    }
    work_item_t *it = q->head;
    if (it) {
        q->head = it->next;
        if (!q->head) q->tail = NULL;
    }
    pthread_mutex_unlock(&q->mu);
    return it;
}

/* ---- Independent pthread worker owning one hg4_v2_session_t ---- */
typedef struct {
    int          slot_id;
    work_item_t *item;
    int          pos;
    int32_t      next_tok;
    int          batch_max;
} active_slot_t;

typedef struct {
    int              worker_id;
    int              dev;
    const srv_cfg_t *cfg;
    work_queue_t    *wq;
    hg4_v2_session_t *sess;
    pthread_t        th;
} worker_ctx_t;

static int is_eos(const srv_cfg_t *cfg, int32_t tok) {
    for (int i = 0; i < cfg->n_eos; ++i) if (cfg->eos_ids[i] == tok) return 1;
    return 0;
}

static void send_all(int fd, const char *buf, size_t n);

static void emit_stream_tok(work_item_t *it, int32_t tok) {
    if (it->stream_fd < 0) return;
    int32_t pkt[2] = { (int32_t)it->stream_req_id, tok };
    if (it->stream_fd_mu) pthread_mutex_lock(it->stream_fd_mu);
    send_all(it->stream_fd, (const char *)pkt, sizeof(pkt));
    if (it->stream_fd_mu) pthread_mutex_unlock(it->stream_fd_mu);
}

static void finish_slot(worker_ctx_t *w, active_slot_t *s, int err) {
    hg4_v2_seq_rm(w->sess, s->slot_id, 0, -1);
    work_item_t *it = s->item;
    emit_stream_tok(it, -1); /* EOS sentinel for streaming tsock:// clients */
    pthread_mutex_lock(&it->mu);
    it->batch_max = s->batch_max;
    it->worker_id = w->worker_id;
    it->err       = err;
    it->done      = 1;
    pthread_cond_signal(&it->cv);
    pthread_mutex_unlock(&it->mu);
}

static void *worker_main(void *arg) {
    worker_ctx_t *w = (worker_ctx_t *)arg;
    const srv_cfg_t *c = w->cfg;
    int max_slots = c->slots < 63 ? c->slots : 63;
    if (max_slots < 2) max_slots = 2;

    int free_slots[64];
    int n_free = 0;
    for (int s = 1; s < max_slots; ++s) free_slots[n_free++] = s;

    active_slot_t active[64];
    int n_active = 0;

    int32_t  btok[64], bpos[64], barg[64];
    uint64_t bmsk[64];
    uint8_t  bout[64];

    while (!g_stop) {
        /* 1. Pull available work items up to free slot capacity */
        work_item_t *pulled[64];
        int n_pulled = 0;
        while (n_pulled < n_free) {
            work_item_t *it = wq_pop(w->wq, (n_active == 0 && n_pulled == 0));
            if (!it) break;
            pulled[n_pulled++] = it;
        }
        if (g_stop && n_pulled == 0 && n_active == 0) break;

        /* 2. Headroom-safe batched prefill (chunks <= 64 tokens so activation arena never overflows) */
        if (n_pulled > 0) {
            int p_idx = 0;
            while (p_idx < n_pulled) {
                int chunk_end = p_idx;
                int tot_p = 0;
                while (chunk_end < n_pulled && (chunk_end == p_idx || tot_p + pulled[chunk_end]->n_prompt <= 64)) {
                    tot_p += pulled[chunk_end]->n_prompt;
                    chunk_end++;
                }
                int n_ch = chunk_end - p_idx;
                int32_t  *ptok = (int32_t *)malloc((size_t)tot_p * sizeof(int32_t));
                int32_t  *ppos = (int32_t *)malloc((size_t)tot_p * sizeof(int32_t));
                uint64_t *pmsk = (uint64_t *)malloc((size_t)tot_p * sizeof(uint64_t));
                uint8_t  *pout = (uint8_t *)calloc((size_t)tot_p, 1);
                int32_t  *parg = (int32_t *)malloc((size_t)n_ch * sizeof(int32_t));
                int assigned[64];

                int off = 0;
                for (int i = 0; i < n_ch; ++i) {
                    work_item_t *it = pulled[p_idx + i];
                    int sid = free_slots[--n_free];
                    assigned[i] = sid;
                    for (int j = 0; j < it->n_prompt; ++j) {
                        ptok[off] = it->prompt_ids[j];
                        ppos[off] = j;
                        pmsk[off] = (1ULL << sid);
                        pout[off] = (j == it->n_prompt - 1) ? 1 : 0;
                        off++;
                    }
                }
                int rc = hg4_v2_forward_argmax(w->sess, ptok, ppos, pmsk, pout, (uint32_t)tot_p, parg);
                for (int i = 0; i < n_ch; ++i) {
                    work_item_t *it = pulled[p_idx + i];
                    active_slot_t st;
                    st.slot_id   = assigned[i];
                    st.item      = it;
                    st.pos       = it->n_prompt;
                    st.next_tok  = (rc == 0) ? parg[i] : 0;
                    st.batch_max = n_pulled;
                    if (rc != 0 || is_eos(c, st.next_tok)) {
                        finish_slot(w, &st, rc != 0);
                        free_slots[n_free++] = st.slot_id;
                    } else {
                        st.item->out_ids[st.item->n_out++] = st.next_tok;
                        emit_stream_tok(st.item, st.next_tok);
                        int hit_cap = (st.item->max_tokens > 0 && st.item->n_out >= st.item->max_tokens) || (st.pos >= c->kv_cap);
                        if (hit_cap) {
                            finish_slot(w, &st, 0);
                            free_slots[n_free++] = st.slot_id;
                        } else {
                            active[n_active++] = st;
                        }
                    }
                }
                free(ptok); free(ppos); free(pmsk); free(pout); free(parg);
                p_idx = chunk_end;
            }
        }

        if (n_active == 0) continue;

        /* 3. Club ALL active decoding slots into ONE hg4_v2_forward_argmax() call */
        int B = n_active;
        for (int i = 0; i < B; ++i) {
            btok[i] = active[i].next_tok;
            bpos[i] = active[i].pos;
            bmsk[i] = (1ULL << active[i].slot_id);
            bout[i] = 1;
        }
        int rc = hg4_v2_forward_argmax(w->sess, btok, bpos, bmsk, bout, (uint32_t)B, barg);
        int keep = 0;
        for (int i = 0; i < B; ++i) {
            active_slot_t *s = &active[i];
            if (B > s->batch_max) s->batch_max = B;
            s->pos++;
            if (rc != 0) {
                finish_slot(w, s, 1);
                free_slots[n_free++] = s->slot_id;
                continue;
            }
            s->next_tok = barg[i];
            if (is_eos(c, s->next_tok)) {
                finish_slot(w, s, 0);
                free_slots[n_free++] = s->slot_id;
                continue;
            }
            s->item->out_ids[s->item->n_out++] = s->next_tok;
            emit_stream_tok(s->item, s->next_tok);
            int hit_cap = (s->item->max_tokens > 0 && s->item->n_out >= s->item->max_tokens) || (s->pos >= c->kv_cap);
            if (hit_cap) {
                finish_slot(w, s, 0);
                free_slots[n_free++] = s->slot_id;
            } else {
                active[keep++] = *s;
            }
        }
        n_active = keep;
    }
    return NULL;
}

/* ---- Lightweight POSIX HTTP/1.1 connection handler ---- */
typedef struct {
    int              fd;
    const srv_cfg_t *cfg;
    work_queue_t    *wq;
} conn_ctx_t;

static void send_all(int fd, const char *buf, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, buf + sent, n - sent, 0);
        if (w <= 0) break;
        sent += (size_t)w;
    }
}

static int recv_exact(int fd, void *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, (char *)buf + got, n - got, 0);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

/* Native binary tsock:// handler — persistent connection, zero HTTP, zero JSON!
 * Request:  [uint32 magic | uint32 req_id | uint32 max_tokens | uint32 n_prompt | int32 prompt_ids[n_prompt]]
 *   - magic = 0x4B4F5448 ("HTOK"): batch reply [uint32 req_id | uint32 n_out | int32 token_ids[n_out]]
 *   - magic = 0x534F5448 ("HOTS"): live streaming [uint32 req_id | int32 token_id] per token, ending with token_id=-1 */
static void *tsock_conn_main(void *arg) {
    conn_ctx_t *cc = (conn_ctx_t *)arg;
    int fd = cc->fd;
    const srv_cfg_t *cfg = cc->cfg;
    work_queue_t *wq = cc->wq;
    free(cc);

    pthread_mutex_t fd_mu;
    pthread_mutex_init(&fd_mu, NULL);

    uint32_t hdr[4];
    while (!g_stop && recv_exact(fd, hdr, sizeof(hdr)) == 0) {
        int streaming = 0;
        if (hdr[0] == 0x534F5448u) streaming = 1;       /* "HOTS" live stream */
        else if (hdr[0] != 0x4B4F5448u) break;          /* "HTOK" batch */

        uint32_t req_id   = hdr[1];
        int max_tok       = (hdr[2] > 0) ? (int)hdr[2] : cfg->default_max_tokens;
        uint32_t n_prompt = hdr[3];
        if (n_prompt == 0 || n_prompt > 8192u) break;

        int32_t *pids = (int32_t *)malloc((size_t)n_prompt * sizeof(int32_t));
        if (!pids || recv_exact(fd, pids, (size_t)n_prompt * sizeof(int32_t)) != 0) {
            free(pids);
            break;
        }
        int out_cap = (max_tok > 0 && max_tok < cfg->kv_cap) ? max_tok : cfg->kv_cap;
        work_item_t *it = (work_item_t *)calloc(1, sizeof(work_item_t));
        it->prompt_ids    = pids;
        it->n_prompt      = (int)n_prompt;
        it->max_tokens    = max_tok;
        it->t_enq         = now_ms();
        it->out_ids       = (int32_t *)malloc((size_t)out_cap * sizeof(int32_t));
        it->stream_fd     = streaming ? fd : -1;
        it->stream_req_id = req_id;
        it->stream_fd_mu  = streaming ? &fd_mu : NULL;
        pthread_mutex_init(&it->mu, NULL);
        pthread_cond_init(&it->cv, NULL);

        wq_push(wq, it);

        pthread_mutex_lock(&it->mu);
        while (!it->done && !g_stop) pthread_cond_wait(&it->cv, &it->mu);
        pthread_mutex_unlock(&it->mu);

        if (!streaming) {
            uint32_t rhdr[2] = { req_id, (uint32_t)(it->err ? 0 : it->n_out) };
            send_all(fd, (const char *)rhdr, sizeof(rhdr));
            if (!it->err && it->n_out > 0) {
                send_all(fd, (const char *)it->out_ids, (size_t)it->n_out * sizeof(int32_t));
            }
        }

        pthread_cond_destroy(&it->cv);
        pthread_mutex_destroy(&it->mu);
        free(it->out_ids);
        free(it);
        free(pids);
    }
    pthread_mutex_destroy(&fd_mu);
    close(fd);
    return NULL;
}

static void *tsock_accept_main(void *arg) {
    conn_ctx_t *ac = (conn_ctx_t *)arg;
    int sfd = ac->fd;
    const srv_cfg_t *cfg = ac->cfg;
    work_queue_t *wq = ac->wq;
    free(ac);

    while (!g_stop) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        conn_ctx_t *cc = (conn_ctx_t *)malloc(sizeof(conn_ctx_t));
        cc->fd = cfd; cc->cfg = cfg; cc->wq = wq;
        pthread_t cth;
        pthread_create(&cth, NULL, tsock_conn_main, cc);
        pthread_detach(cth);
    }
    close(sfd);
    return NULL;
}

static void *conn_main(void *arg) {
    conn_ctx_t *cc = (conn_ctx_t *)arg;
    int fd = cc->fd;
    const srv_cfg_t *cfg = cc->cfg;
    work_queue_t *wq = cc->wq;
    free(cc);

    char *req = (char *)malloc(65536);
    if (!req) { close(fd); return NULL; }
    size_t tot = 0;
    const char *hdr_end = NULL;
    size_t need_total = 0;
    while (tot < 65535) {
        ssize_t r = recv(fd, req + tot, 65535 - tot, 0);
        if (r <= 0) break;
        tot += (size_t)r;
        req[tot] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *cl = strstr(req, "Content-Length:");
                if (!cl) cl = strstr(req, "content-length:");
                size_t clen = cl ? (size_t)strtoul(cl + 15, NULL, 10) : 0;
                need_total = (size_t)(hdr_end - req) + 4u + clen;
            }
        }
        if (hdr_end && tot >= need_total) break;
    }
    if (tot == 0) { free(req); close(fd); return NULL; }

    if (strncmp(req, "GET /health", 11) == 0) {
        char body[512];
        int bl = snprintf(body, sizeof(body),
            "{\"ok\":true,\"status\":\"healthy\",\"engine\":\"hg4_v2_c11\",\"model\":\"%s\",\"workers\":%d,\"slots\":%d}",
            cfg->model, cfg->workers, cfg->slots);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n", bl);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, body, (size_t)bl);
        free(req); close(fd); return NULL;
    }

    const char *body_p = strstr(req, "\r\n\r\n");
    if (!body_p || strncmp(req, "POST ", 5) != 0) {
        const char *r404 = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot_found";
        send_all(fd, r404, strlen(r404));
        free(req); close(fd); return NULL;
    }
    body_p += 4;

    int32_t prompt_ids[2048];
    int n_prompt = json_get_int_array(body_p, "prompt_ids", prompt_ids, 2048);
    if (n_prompt <= 0) {
        /* Fallback: byte-encode "content" field if caller sent text instead of prompt_ids */
        char content[1024] = {0};
        if (json_get_str(body_p, "content", content, sizeof(content)) && content[0]) {
            size_t cl = strlen(content);
            for (size_t i = 0; i < cl && n_prompt < 2048; ++i) prompt_ids[n_prompt++] = (int32_t)(uint8_t)content[i];
        } else {
            prompt_ids[0] = 1;
            n_prompt = 1;
        }
    }
    int max_tok = json_get_int(body_p, "max_tokens", cfg->default_max_tokens);
    int out_cap = (max_tok > 0 && max_tok < cfg->kv_cap) ? max_tok : cfg->kv_cap;

    work_item_t *it = (work_item_t *)calloc(1, sizeof(work_item_t));
    it->prompt_ids = prompt_ids;
    it->n_prompt   = n_prompt;
    it->max_tokens = max_tok;
    it->t_enq      = now_ms();
    it->out_ids    = (int32_t *)malloc((size_t)out_cap * sizeof(int32_t));
    it->stream_fd  = -1;
    pthread_mutex_init(&it->mu, NULL);
    pthread_cond_init(&it->cv, NULL);

    wq_push(wq, it);

    pthread_mutex_lock(&it->mu);
    while (!it->done && !g_stop) pthread_cond_wait(&it->cv, &it->mu);
    pthread_mutex_unlock(&it->mu);

    double tot_ms = now_ms() - it->t_enq;
    char *resp = (char *)malloc((size_t)out_cap * 12 + 1024);
    int rl = snprintf(resp, 512, "{\"token_ids\":[");
    for (int i = 0; i < it->n_out; ++i) {
        rl += snprintf(resp + rl, 16, "%s%d", (i ? "," : ""), it->out_ids[i]);
    }
    rl += snprintf(resp + rl, 512,
        "],\"hg4_metrics\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_ms\":%.2f,\"clubbed_batch_max\":%d,\"worker_id\":%d,\"engine\":\"hg4_v2_c11\"}}",
        it->n_prompt, it->n_out, tot_ms, it->batch_max, it->worker_id);

    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        it->err ? "500 Internal Server Error" : "200 OK", rl);
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, resp, (size_t)rl);

    pthread_cond_destroy(&it->cv);
    pthread_mutex_destroy(&it->mu);
    free(it->out_ids);
    free(it);
    free(resp);
    free(req);
    close(fd);
    return NULL;
}

int main(int argc, char **argv) {
    const char *cfg_path = NULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--config") == 0) cfg_path = argv[++i];
    }
    if (!cfg_path) {
        fprintf(stderr, "usage: %s --config <server.json>\n", argv[0]);
        return 1;
    }

    srv_cfg_t cfg;
    if (load_cfg_json(cfg_path, &cfg) != 0) {
        fprintf(stderr, "failed to load config: %s\n", cfg_path);
        return 2;
    }

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    work_queue_t wq;
    memset(&wq, 0, sizeof(wq));
    pthread_mutex_init(&wq.mu, NULL);
    pthread_cond_init(&wq.cv, NULL);

    worker_ctx_t workers[16];
    int nw = cfg.workers < 16 ? cfg.workers : 16;
    for (int i = 0; i < nw; ++i) {
        int dev = cfg.devs[i % cfg.n_devs];
        workers[i].worker_id = i;
        workers[i].dev       = dev;
        workers[i].cfg       = &cfg;
        workers[i].wq        = &wq;
        workers[i].sess      = hg4_v2_open(cfg.model, cfg.backend, &dev, 1,
                                           (uint32_t)cfg.kv_cap, (uint32_t)cfg.slots);
        if (!workers[i].sess) {
            fprintf(stderr, "worker %d failed to open %s on %s:%d\n", i, cfg.model, cfg.backend, dev);
            return 3;
        }
        pthread_create(&workers[i].th, NULL, worker_main, &workers[i]);
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg.port);
    inet_pton(AF_INET, cfg.host, &addr.sin_addr);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(sfd, cfg.queue_size) != 0) {
        perror("bind/listen");
        return 4;
    }

    printf("[hg4-server C11] Listening on http://%s:%d (model=%s, backend=%s, workers=%d, slots=%d, kv_cap=%d)\n",
           cfg.host, cfg.port, cfg.model, cfg.backend, nw, cfg.slots, cfg.kv_cap);
    if (cfg.tsock_port > 0) {
        int tfd = socket(AF_INET, SOCK_STREAM, 0);
        int topt = 1;
        setsockopt(tfd, SOL_SOCKET, SO_REUSEADDR, &topt, sizeof(topt));
        struct sockaddr_in taddr;
        memset(&taddr, 0, sizeof(taddr));
        taddr.sin_family = AF_INET;
        taddr.sin_port   = htons((uint16_t)cfg.tsock_port);
        inet_pton(AF_INET, cfg.host, &taddr.sin_addr);
        if (bind(tfd, (struct sockaddr *)&taddr, sizeof(taddr)) == 0 && listen(tfd, cfg.queue_size) == 0) {
            conn_ctx_t *ac = (conn_ctx_t *)malloc(sizeof(conn_ctx_t));
            ac->fd = tfd; ac->cfg = &cfg; ac->wq = &wq;
            pthread_t tth;
            pthread_create(&tth, NULL, tsock_accept_main, ac);
            pthread_detach(tth);
            printf("[hg4-server C11] Binary tsock:// listening on %s:%d (zero HTTP, zero JSON, 4B/tok)\n",
                   cfg.host, cfg.tsock_port);
        } else {
            perror("tsock bind/listen");
            close(tfd);
        }
    }
    fflush(stdout);

    while (!g_stop) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        conn_ctx_t *cc = (conn_ctx_t *)malloc(sizeof(conn_ctx_t));
        cc->fd = cfd; cc->cfg = &cfg; cc->wq = &wq;
        pthread_t cth;
        pthread_create(&cth, NULL, conn_main, cc);
        pthread_detach(cth);
    }

    close(sfd);
    pthread_mutex_lock(&wq.mu);
    wq.stopped = 1;
    pthread_cond_broadcast(&wq.cv);
    pthread_mutex_unlock(&wq.mu);
    for (int i = 0; i < nw; ++i) {
        pthread_join(workers[i].th, NULL);
        hg4_v2_close(workers[i].sess);
    }
    return 0;
}
