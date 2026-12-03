#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/defs.h"

extern unsigned char g_ctx[];
int model_load(const char *dir, long ctx_tokens, long threads);
void matmul4_prep(const float *x, long in_dim, void *prep);
void matmul4_rows(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const void *prep, float *out, long row0, long row1, long in_dim);
int gpu_init(void *const *bases, const long *lens, long n, const void *cache_lo, const void *cache_hi);
void *gpu_alloc(long bytes);
void gpu_begin(void);
void gpu_matmul4(const uint8_t *w, const uint16_t *scales, const uint16_t *biases, const float *x, long x_stride, float *out, long out_stride, long rows, long in_dim, long nbatch);
void gpu_commit_wait(void);
void gpu_router(const uint16_t *w, const float *x, float *out, long n, long rows, long in_dim);
void dot_bf16_rows(const uint16_t *w, const float *x, float *out, long rows, long in_dim);
void gpu_attn(const float *q, const _Float16 *kb, const _Float16 *vb, const _Float16 *kc, const _Float16 *vc, float *out, const void *args, long kv_heads);

#define NB 256
#define PAD 64

typedef struct {
    const char *name;
    const uint8_t *w;
    const uint16_t *s, *b;
    long rows, in_dim, xs, os;
    float *x, *out;
    double *cpu, *exact;
} mat;

static int fails;

static const void *ctxp(long off) {
    const void *p;
    memcpy(&p, g_ctx + off, sizeof p);
    return p;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double frand(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (double)(rng >> 11) / (1ull << 52) - 1.0;
}

static double bf(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const char *pass(int ok) {
    fails += !ok;
    return ok ? "ok" : "FAIL";
}

static double maxrel(const float *a, long as, const double *r, long rows, long nb, double k) {
    double d = 0, m = 0;
    for (long n = 0; n < nb; n++)
        for (long i = 0; i < rows; i++) {
            double e = fabs(a[n * as + i] - k * r[n * rows + i]);
            if (!(e <= d)) d = e;
            m = fmax(m, fabs(k * r[n * rows + i]));
        }
    return d / m;
}

static mat setup(const char *name, long layer, long wo, long so, long bo, long rows, long in_dim) {
    const uint8_t *lr = g_ctx + CTX_LAYERS + layer * LR_SIZE;
    mat m = {name, ctxp(lr - g_ctx + wo), ctxp(lr - g_ctx + so), ctxp(lr - g_ctx + bo), rows, in_dim, in_dim + PAD, rows + PAD, 0, 0, 0, 0};
    m.x = gpu_alloc(NB * m.xs * 4);
    m.out = gpu_alloc(2 * NB * m.os * 4);
    m.cpu = malloc(NB * rows * 8);
    m.exact = malloc(NB * rows * 8);
    double *xd = malloc(NB * in_dim * 8), *wd = malloc(in_dim * 8);
    float *c = malloc(rows * 4);
    uint8_t *prep = aligned_alloc(64, PREP_SIZE);
    for (long n = 0; n < NB; n++) {
        for (long i = 0; i < in_dim; i++) m.x[n * m.xs + i] = (float)frand(), xd[n * in_dim + i] = m.x[n * m.xs + i];
        matmul4_prep(m.x + n * m.xs, in_dim, prep);
        matmul4_rows(m.w, m.s, m.b, prep, c, 0, rows, in_dim);
        for (long r = 0; r < rows; r++) m.cpu[n * rows + r] = c[r];
    }
    long G = in_dim / GROUP;
    for (long r = 0; r < rows; r++) {
        for (long i = 0; i < in_dim; i++)
            wd[i] = ((m.w[r * in_dim / 2 + i / 2] >> (4 * (i & 1))) & 15) * bf(m.s[r * G + i / GROUP]) + bf(m.b[r * G + i / GROUP]);
        for (long n = 0; n < NB; n++) {
            double acc = 0;
            for (long i = 0; i < in_dim; i++) acc += wd[i] * xd[n * in_dim + i];
            m.exact[n * rows + r] = acc;
        }
    }
    free(xd), free(wd), free(c), free(prep);
    return m;
}

static double run(const mat *m, long nb) {
    double t0 = now();
    gpu_begin();
    gpu_matmul4(m->w, m->s, m->b, m->x, m->xs, m->out, m->os, m->rows, m->in_dim, nb);
    gpu_commit_wait();
    return now() - t0;
}

static void bench(const mat *m) {
    static const long nbs[] = {1, 2, 7, 8, 9, 31, 32, 64, 256};
    for (int k = 0; k < 9; k++) {
        long nb = nbs[k];
        memset(m->out, 0xff, NB * m->os * 4);
        for (int i = 0; i < 10; i++) run(m, nb);
        double t = 1e9;
        for (int i = 0; i < 5; i++) t = fmin(t, run(m, nb));
        double ec = maxrel(m->out, m->os, m->cpu, m->rows, nb, 1), ee = maxrel(m->out, m->os, m->exact, m->rows, nb, 1);
        printf("%s %s nbatch %ld: %.3f ns/(row x input), max|d|/max|ref| vs cpu %.2e vs exact %.2e\n", pass(ec < 1e-3 && ee < 1e-4), m->name, nb, t * 1e9 / (m->rows * nb), ec, ee);
    }
}

static void overflow(const mat *m, long nb, double k) {
    float *x = malloc(NB * m->xs * 4);
    memcpy(x, m->x, NB * m->xs * 4);
    for (long i = 0; i < NB * m->xs; i++) m->x[i] *= k;
    memset(m->out, 0xff, NB * m->os * 4);
    run(m, nb);
    memcpy(m->x, x, NB * m->xs * 4);
    free(x);
    double ee = maxrel(m->out, m->os, m->exact, m->rows, nb, k);
    printf("%s %s nbatch %ld inputs x%g: vs exact %.2e\n", pass(ee < 1e-4), m->name, nb, k, ee);
}

static void attn_case(long n, long L, long win) {
    struct {
        uint32_t n, L, win, ks, cs, pad[3];
        float sink[N_HEADS];
    } a = {n, L, win, n * HEAD_DIM, (L + 1) * HEAD_DIM, {0}, {0}};
    _Static_assert(sizeof a == ATTN_ARGS, "attn args");
    long kvn = N_KV_HEADS * (a.ks + a.cs);
    float *q = gpu_alloc(2 * n * Q_DIM * 4 + 2 * kvn * 2), *out = q + n * Q_DIM;
    _Float16 *kb = (_Float16 *)(out + n * Q_DIM), *vb = kb + N_KV_HEADS * a.ks, *kc = vb + N_KV_HEADS * a.ks, *vc = kc + N_KV_HEADS * a.cs;
    double *ref = malloc(n * Q_DIM * 8), *s = malloc((L + n) * 8);
    for (long i = 0; i < n * Q_DIM; i++) q[i] = (float)(0.5 * frand());
    for (long i = 0; i < kvn; i++) kb[i] = (_Float16)frand(), vb[i] = (_Float16)frand();
    for (long h = 0; h < N_HEADS; h++) a.sink[h] = (float)(3 * frand());
    for (long t = 0; t < n; t++)
        for (long h = 0; h < N_HEADS; h++) {
            long g = h / 8, hi = L + t, lo = win && hi > win ? hi - win : 0;
            const float *qh = q + t * Q_DIM + h * HEAD_DIM;
            double m = a.sink[h], den = 0;
            for (long j = lo; j <= hi; j++) {
                const _Float16 *k = j < L ? kc + g * a.cs + j * HEAD_DIM : kb + g * a.ks + (j - L) * HEAD_DIM;
                s[j] = 0;
                for (long d = 0; d < HEAD_DIM; d++) s[j] += (double)qh[d] * k[d];
                m = fmax(m, s[j]);
            }
            double *o = ref + t * Q_DIM + h * HEAD_DIM;
            for (long d = 0; d < HEAD_DIM; d++) o[d] = 0;
            for (long j = lo; j <= hi; j++) {
                const _Float16 *v = j < L ? vc + g * a.cs + j * HEAD_DIM : vb + g * a.ks + (j - L) * HEAD_DIM;
                double p = exp(s[j] - m);
                den += p;
                for (long d = 0; d < HEAD_DIM; d++) o[d] += p * v[d];
            }
            den += exp(a.sink[h] - m);
            for (long d = 0; d < HEAD_DIM; d++) o[d] /= den;
        }
    memset(out, 0xff, n * Q_DIM * 4);
    double t0 = now();
    gpu_begin();
    gpu_attn(q, kb, vb, kc, vc, out, &a, N_KV_HEADS);
    gpu_commit_wait();
    double t = now() - t0, e = maxrel(out, Q_DIM, ref, Q_DIM, n, 1);
    printf("%s attention n %ld prefix %ld window %ld, %.2f ms: vs exact %.2e\n", pass(e < 1e-4), n, L, win, t * 1e3, e);
    free(ref), free(s);
}

static void router_case(long layer, long n) {
    const uint16_t *w = ctxp(CTX_LAYERS + layer * LR_SIZE + LR_ROUTER);
    float *x = gpu_alloc(n * (DIM + N_EXPERTS) * 4), *out = x + n * DIM, *c = malloc(N_EXPERTS * 4);
    double *ref = malloc(n * N_EXPERTS * 8), *cpu = malloc(n * N_EXPERTS * 8);
    for (long i = 0; i < n * DIM; i++) x[i] = (float)(4 * frand());
    for (long t = 0; t < n; t++) {
        dot_bf16_rows(w, x + t * DIM, c, N_EXPERTS, DIM);
        for (long r = 0; r < N_EXPERTS; r++) {
            double acc = 0;
            for (long i = 0; i < DIM; i++) acc += bf(w[r * DIM + i]) * x[t * DIM + i];
            ref[t * N_EXPERTS + r] = acc, cpu[t * N_EXPERTS + r] = c[r];
        }
    }
    memset(out, 0xff, n * N_EXPERTS * 4);
    double t0 = now();
    gpu_begin();
    gpu_router(w, x, out, n, N_EXPERTS, DIM);
    gpu_commit_wait();
    double t = now() - t0, e = maxrel(out, N_EXPERTS, ref, N_EXPERTS, n, 1), ec = maxrel(out, N_EXPERTS, cpu, N_EXPERTS, n, 1);
    printf("%s L%ld router n %ld, %.2f ms: max|d|/max|ref| vs exact %.2e vs cpu %.2e\n", pass(e < 1e-5), layer, n, t * 1e3, e, ec);
    free(c), free(ref), free(cpu);
}

static void three(const mat *q, const mat *d) {
    long n3 = 64;
    memset(q->out, 0xff, 2 * NB * q->os * 4);
    memset(d->out, 0xff, NB * d->os * 4);
    double t0 = now();
    gpu_begin();
    gpu_matmul4(q->w, q->s, q->b, q->x, q->xs, q->out, q->os, q->rows, q->in_dim, NB);
    gpu_matmul4(d->w, d->s, d->b, d->x, d->xs, d->out, d->os, d->rows, d->in_dim, NB);
    gpu_matmul4(q->w, q->s, q->b, q->x + n3 * q->xs, q->xs, q->out + NB * q->os, q->os, q->rows, q->in_dim, 8);
    gpu_commit_wait();
    double t = now() - t0;
    double e1 = maxrel(q->out, q->os, q->exact, q->rows, NB, 1), e2 = maxrel(d->out, d->os, d->exact, d->rows, NB, 1);
    double e3 = maxrel(q->out + NB * q->os, q->os, q->exact + n3 * q->rows, q->rows, 8, 1);
    printf("%s three products in one command buffer (q_proj x256, down_proj x256, q_proj x8), %.2f ms: vs exact %.2e %.2e %.2e\n",
           pass(e1 < 1e-4 && e2 < 1e-4 && e3 < 1e-4), t * 1e3, e1, e2, e3);
}

int main(int argc, char **argv) {
    if (argc < 2 || model_load(argv[1], 4096, 10)) {
        printf("FAIL model_load\n");
        return 1;
    }
    double t0 = now();
    if (gpu_init((void *const *)(g_ctx + CTX_SHARD), (const long *)(g_ctx + CTX_SHARD_LEN), N_SHARDS, ctxp(CTX_K_FULL), (const char *)ctxp(CTX_ARENA) + (long)ctxp(CTX_ARENA_SIZE))) {
        printf("FAIL gpu_init\n");
        return 1;
    }
    printf("info gpu_init %.1f ms\n", (now() - t0) * 1e3);
    mat q = setup("L5 q_proj", 5, LR_Q_W, LR_Q_S, LR_Q_B, Q_DIM, DIM);
    mat d = setup("L0 down_proj", 0, LR_DOWN_W, LR_DOWN_S, LR_DOWN_B, DIM, MLP_DIM);
    bench(&q);
    bench(&d);
    overflow(&q, 1, 1e6);
    overflow(&q, 64, 1e6);
    overflow(&q, 64, 1e-6);
    overflow(&d, 256, 1e6);
    overflow(&d, 256, 1e-6);
    three(&q, &d);
    attn_case(64, 700, 0);
    attn_case(64, WINDOW - 1, WINDOW - 1);
    attn_case(600, 0, 0);
    attn_case(600, 300, WINDOW - 1);
    router_case(5, 300);
    router_case(40, 2048);
    if (fails) return 1;
    printf("gpu-driver ok\n");
    return 0;
}
