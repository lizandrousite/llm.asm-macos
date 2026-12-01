#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "../src/defs.h"

void quantize_x_q8(const float *x, int8_t *xq, float *xs, size_t K);
void matmul_q8_rows(const uint8_t *W, const int8_t *xq, const float *xs, float *out, size_t row0, size_t row1, size_t K);
void matmul_q8_tokens(const uint8_t *W, const int8_t *xp, const float *sp, float *out, size_t rows, size_t K, size_t pairs, size_t out_stride);
void pack_q8_pairs(const int8_t *xq, const float *xs, int8_t *xp, float *sp, size_t K, size_t pair0, size_t pair1, size_t pairs);
void dequant_row_q8(const uint8_t *row, float *out, size_t K);
void rmsnorm_f32(float *out, const float *x, const float *w, size_t n, float eps);
void softmax_f32(float *x, size_t n);
void silu_mul_f32(float *gate, const float *up, size_t n);
void rope_apply_f32(float *v, const float *cos, const float *sin, size_t n_heads, size_t head_dim);
void vec_add_f32(float *dst, const float *src, size_t n);
float dot_f32(const float *a, const float *b, size_t n);
void saxpy_f32(float *dst, const float *src, size_t n, float a);
void exp_f32(float *x, size_t n);
uint64_t sample_top_p(const float *logits, float *probs, size_t vocab, float temp, float topp, uint64_t *rng);

#define REL_BOUND 1e-6
#define MATMUL_BOUND 1e-5
#define MAG_FLOOR 1e-25
#define EXP_FLOOR 1e-37
#define MAX_N 8192
#define MATMUL_ROWS 37
#define TOKENS_MAX_K 3072
#define CANARY 12345.678f
#define BENCH_BYTES ((size_t)256 << 20)
#define README_1T_GBS 88.92
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

enum kind { RANDOM, ZEROS, EQUAL, HUGE_VALUES, TINY, NEGATIVE, KINDS };

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static int failed;

static uint64_t rnd(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1DULL;
}

static float uniform(float lo, float hi) {
    return lo + (hi - lo) * (float)(rnd() >> 40) * 0x1p-24f;
}

static void fill(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = uniform(lo, hi);
}

static void fill_kind(float *p, size_t n, enum kind k) {
    for (size_t i = 0; i < n; i++)
        p[i] = k == ZEROS      ? 0
               : k == EQUAL    ? 3.0f
               : k == HUGE_VALUES ? uniform(-1, 1) * 1e15f
               : k == TINY     ? uniform(-1, 1) * 1e-20f
               : k == NEGATIVE ? uniform(-4, -0.001f)
                               : uniform(-4, 4);
}

static void *alloc(size_t bytes) {
    void *p = aligned_alloc(128, (bytes + 127) / 128 * 128);
    if (!p) {
        perror("aligned_alloc");
        exit(1);
    }
    return p;
}

static void worst(double *err, double got, double ref, double mag, double floor) {
    double e = fabs(got - ref) / fmax(mag, floor);
    if (isnan(e)) e = INFINITY;
    if (e > *err) *err = e;
}

static void check(const char *name, int cases, double err, double bound) {
    int ok = err < bound;
    printf("%-4s %-18s %5d cases  max err %.3e  bound %.0e\n", ok ? "ok" : "FAIL", name, cases, err, bound);
    failed += !ok;
}

static void check_exact(const char *name, int cases, int mismatches) {
    printf("%-4s %-18s %5d cases  %d mismatches, bit-exact required\n", mismatches ? "FAIL" : "ok", name, cases, mismatches);
    failed += mismatches != 0;
}

static double ref_exp(float x) {
    return x < (float)EXP_LO ? 0.0 : exp(fmin((double)x, (double)(float)EXP_HI));
}

static void test_exp(void) {
    static const size_t sizes[] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 33, 1000, 8191};
    static const float edges[] = {0,      -0.0f,   1,      -1,   0.5f,   88,     88.3762626647949f,
                                  89,     1000,    3e38f,  -87,  -87.33f, -87.34f, -88,
                                  -1000,  -3e38f,  1e-30f, -1e-30f, 1e-45f, 80,  -120};
    float *x = alloc(MAX_N * 4), *y = alloc(MAX_N * 4);
    double err = 0;
    int cases = 0;
    for (size_t s = 0; s <= COUNT(sizes); s++) {
        size_t n = s < COUNT(sizes) ? sizes[s] : COUNT(edges);
        if (s < COUNT(sizes))
            fill(x, n, -120, 80);
        else
            memcpy(x, edges, sizeof edges);
        memcpy(y, x, n * 4);
        exp_f32(y, n);
        for (size_t i = 0; i < n; i++) worst(&err, y[i], ref_exp(x[i]), ref_exp(x[i]), EXP_FLOOR);
        cases++;
    }
    check("exp_f32", cases, err, REL_BOUND);
    free(x);
    free(y);
}

static void softmax_case(const float *x, size_t n, double *err) {
    float *y = alloc(n * 4);
    double *e = malloc(n * sizeof *e), sum = 0;
    float m = x[0];
    for (size_t i = 1; i < n; i++) m = fmaxf(m, x[i]);
    for (size_t i = 0; i < n; i++) {
        float d = x[i] - m;
        e[i] = d < (float)EXP_LO ? 0.0 : exp((double)d);
        sum += e[i];
    }
    memcpy(y, x, n * 4);
    softmax_f32(y, n);
    for (size_t i = 0; i < n; i++) worst(err, y[i], e[i] / sum, e[i] / sum, MAG_FLOOR);
    free(y);
    free(e);
}

static void test_softmax(void) {
    static const size_t sizes[] = {1, 2, 3, 4, 5, 8, 13, 128, 1000, 4099, 8192};
    static const float spread[] = {1e4f, -1e4f, 0, 1e4f, 9999, 3e38f, -3e38f};
    static const float maxima[] = {2.5f, -1, 2.5f, 0, 2.5f, 2.5f, 1, 2.5f, -7};
    float *x = alloc(MAX_N * 4);
    double err = 0;
    int cases = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int k = 0; k < KINDS; k++) {
            if (k == RANDOM)
                fill(x, sizes[s], -20, 20);
            else
                fill_kind(x, sizes[s], k);
            softmax_case(x, sizes[s], &err);
            cases++;
        }
    softmax_case(spread, COUNT(spread), &err);
    softmax_case(maxima, COUNT(maxima), &err);
    check("softmax_f32", cases + 2, err, REL_BOUND);
    free(x);
}

static size_t ref_sample(const float *logits, float *probs, size_t n, float temp, float topp, uint64_t *rng) {
    float inv = 1.0f / temp;
    for (size_t i = 0; i < n; i++) probs[i] = logits[i] * inv;
    softmax_f32(probs, n);
    uint64_t x = *rng;
    x ^= x >> XORSHIFT_A;
    x ^= x << XORSHIFT_B;
    x ^= x >> XORSHIFT_C;
    *rng = x;
    float u = (float)((x * 0x2545F4914F6CDD1DULL) >> (64 - UNIFORM_BITS)) * 0x1p-24f;
    float rest = 1.0f - topp, sum = 0;
    if (rest <= (float)TOPP_FULL_EPS) {
        for (size_t i = 0; i < n; i++) {
            sum += probs[i];
            if (sum >= u) return i;
        }
        return n - 1;
    }
    float top = probs[0], kept = 0;
    for (size_t i = 1; i < n; i++) top = fmaxf(top, probs[i]);
    float threshold = top * rest;
    for (size_t i = 0; i < n; i++)
        if (probs[i] >= threshold) kept += probs[i];
    float target = u * kept;
    size_t last = 0;
    for (size_t i = 0; i < n; i++) {
        if (probs[i] < threshold) continue;
        last = i;
        sum += probs[i];
        if (sum >= target) return i;
    }
    return last;
}

static void test_sample(void) {
    static const size_t sizes[] = {1, 5, 37, 1000, 4099, 8192};
    static const float temps[] = {0.3f, 0.7f, 1.0f, 2.5f};
    static const float topps[] = {0.5f, 0.9f, 0.95f, 0.99999f, 1.0f};
    float *logits = alloc(MAX_N * 4), *got = alloc(MAX_N * 4), *ref = alloc(MAX_N * 4);
    int cases = 0, mismatches = 0, distinct = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (size_t t = 0; t < COUNT(temps); t++)
            for (size_t p = 0; p < COUNT(topps); p++) {
                size_t n = sizes[s], first = 0;
                uint64_t state_got = 42 + cases, state_ref = state_got;
                fill(logits, n, -6, 6);
                for (int draw = 0; draw < 8; draw++) {
                    size_t a = sample_top_p(logits, got, n, temps[t], topps[p], &state_got);
                    size_t b = ref_sample(logits, ref, n, temps[t], topps[p], &state_ref);
                    mismatches += a != b || state_got != state_ref || memcmp(got, ref, n * 4) != 0;
                    if (draw == 0) first = a;
                    distinct += a != first;
                    cases++;
                }
            }
    check_exact("sample_top_p", cases, mismatches);
    printf("%-4s %-18s %5d of %d draws differ from the first draw of their case\n", distinct ? "ok" : "FAIL", "sample_top_p", distinct, cases);
    failed += distinct == 0;
    free(logits);
    free(got);
    free(ref);
}

static void silu_case(const float *gate, const float *up, size_t n, double *err) {
    float *y = alloc(n * 4);
    memcpy(y, gate, n * 4);
    silu_mul_f32(y, up, n);
    for (size_t i = 0; i < n; i++) {
        double g = gate[i], ref = g / (1.0 + exp(-g)) * (double)up[i];
        worst(err, y[i], ref, fabs(ref), MAG_FLOOR);
    }
    free(y);
}

static void test_silu(void) {
    static const size_t sizes[] = {4, 8, 12, 64, 1000, 3072, 8192};
    static const float edge_gate[] = {0, -0.0f, 1e4f, -1e4f, 1e-30f, -1e-30f, 87.5f, -87.5f, 20, -20, 0.5f, -0.5f};
    float *gate = alloc(MAX_N * 4), *up = alloc(MAX_N * 4);
    double err = 0;
    int cases = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int k = 0; k < KINDS; k++) {
            if (k == RANDOM)
                fill(gate, sizes[s], -150, 150);
            else
                fill_kind(gate, sizes[s], k);
            fill(up, sizes[s], -3, 3);
            silu_case(gate, up, sizes[s], &err);
            cases++;
        }
    fill(up, COUNT(edge_gate), -3, 3);
    silu_case(edge_gate, up, COUNT(edge_gate), &err);
    check("silu_mul_f32", cases + 1, err, REL_BOUND);
    free(gate);
    free(up);
}

static void test_rmsnorm(void) {
    static const size_t sizes[] = {16, 32, 128, 1024, 8192};
    float *x = alloc(MAX_N * 4), *w = alloc(MAX_N * 4), *out = alloc(MAX_N * 4), *inplace = alloc(MAX_N * 4);
    float eps = 1e-6f;
    double err = 0;
    int cases = 0, alias_mismatches = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int k = 0; k < KINDS; k++) {
            size_t n = sizes[s];
            fill_kind(x, n, k);
            fill(w, n, -2, 2);
            rmsnorm_f32(out, x, w, n, eps);
            memcpy(inplace, x, n * 4);
            rmsnorm_f32(inplace, inplace, w, n, eps);
            alias_mismatches += memcmp(out, inplace, n * 4) != 0;
            double ss = 0;
            for (size_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
            double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
            for (size_t i = 0; i < n; i++) {
                double ref = (double)x[i] * inv * (double)w[i];
                worst(&err, out[i], ref, fabs(ref), MAG_FLOOR);
            }
            cases++;
        }
    check("rmsnorm_f32", cases, err, REL_BOUND);
    check_exact("rmsnorm in place", cases, alias_mismatches);
    free(x);
    free(w);
    free(out);
    free(inplace);
}

static void test_rope(void) {
    static const size_t heads[] = {1, 2, 16}, dims[] = {8, 16, 128};
    float *v = alloc(16 * 128 * 4), *orig = alloc(16 * 128 * 4), c[64], s[64];
    double err = 0;
    int cases = 0;
    for (size_t h = 0; h < COUNT(heads); h++)
        for (size_t d = 0; d < COUNT(dims); d++)
            for (int k = 0; k < KINDS; k++) {
                size_t n_heads = heads[h], dim = dims[d], half = dim / 2;
                fill_kind(orig, n_heads * dim, k);
                for (size_t i = 0; i < half; i++) {
                    float angle = uniform(-100, 100);
                    c[i] = cosf(angle);
                    s[i] = sinf(angle);
                }
                memcpy(v, orig, n_heads * dim * 4);
                rope_apply_f32(v, c, s, n_heads, dim);
                for (size_t head = 0; head < n_heads; head++)
                    for (size_t i = 0; i < half; i++) {
                        double a = orig[head * dim + i], b = orig[head * dim + half + i];
                        double mag = fabs(a * c[i]) + fabs(b * s[i]), mag2 = fabs(a * s[i]) + fabs(b * c[i]);
                        worst(&err, v[head * dim + i], a * c[i] - b * s[i], mag, MAG_FLOOR);
                        worst(&err, v[head * dim + half + i], a * s[i] + b * c[i], mag2, MAG_FLOOR);
                    }
                cases++;
            }
    check("rope_apply_f32", cases, err, REL_BOUND);
    free(v);
    free(orig);
}

static void test_vectors(void) {
    static const size_t sizes[] = {16, 32, 128, 1024, 8192};
    float *a = alloc(MAX_N * 4), *b = alloc(MAX_N * 4), *dst = alloc(MAX_N * 4);
    double err_add = 0, err_dot = 0, err_saxpy = 0;
    int cases = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int k = 0; k < KINDS; k++) {
            size_t n = sizes[s];
            float alpha = uniform(-2, 2);
            fill_kind(a, n, k);
            fill(b, n, -4, 4);

            memcpy(dst, a, n * 4);
            vec_add_f32(dst, b, n);
            for (size_t i = 0; i < n; i++)
                worst(&err_add, dst[i], (double)a[i] + b[i], fabs((double)a[i]) + fabs((double)b[i]), MAG_FLOOR);

            memcpy(dst, a, n * 4);
            saxpy_f32(dst, b, n, alpha);
            for (size_t i = 0; i < n; i++)
                worst(&err_saxpy, dst[i], (double)a[i] + (double)alpha * b[i],
                      fabs((double)a[i]) + fabs((double)alpha * b[i]), MAG_FLOOR);

            double ref = 0, mag = 0;
            for (size_t i = 0; i < n; i++) {
                ref += (double)a[i] * b[i];
                mag += fabs((double)a[i] * b[i]);
            }
            worst(&err_dot, dot_f32(a, b, n), ref, mag, MAG_FLOOR);
            cases++;
        }
    check("vec_add_f32", cases, err_add, REL_BOUND);
    check("saxpy_f32", cases, err_saxpy, REL_BOUND);
    check("dot_f32", cases, err_dot, REL_BOUND);
    free(a);
    free(b);
    free(dst);
}

static void ref_quantize(const float *x, int8_t *xq, float *xs, size_t K) {
    for (size_t b = 0; b < K / Q8_BLOCK; b++) {
        const float *block = x + b * Q8_BLOCK;
        float amax = 0;
        for (size_t i = 0; i < Q8_BLOCK; i++) amax = fmaxf(amax, fabsf(block[i]));
        xs[b] = amax / (float)Q8_MAX;
        float id = amax > 0 ? (float)Q8_MAX / amax : 0;
        for (size_t i = 0; i < Q8_BLOCK; i++) {
            float v = block[i] * id;
            xq[b * Q8_BLOCK + i] = isnan(v) ? 0 : v >= 127 ? 127 : v <= -128 ? -128 : (int8_t)nearbyintf(v);
        }
    }
}

static int quantize_case(const float *x, size_t K) {
    int8_t *xq = alloc(K), *ref_xq = alloc(K);
    float *xs = alloc(K / Q8_BLOCK * 4), *ref_xs = alloc(K / Q8_BLOCK * 4);
    quantize_x_q8(x, xq, xs, K);
    ref_quantize(x, ref_xq, ref_xs, K);
    int bad = memcmp(xq, ref_xq, K) != 0 || memcmp(xs, ref_xs, K / Q8_BLOCK * 4) != 0;
    free(xq);
    free(ref_xq);
    free(xs);
    free(ref_xs);
    return bad;
}

static void test_quantize(void) {
    static const size_t sizes[] = {32, 64, 96, 128, 160, 1024, 3072, 8192};
    float *x = alloc(MAX_N * 4);
    int cases = 0, mismatches = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int k = 0; k < KINDS; k++) {
            fill_kind(x, sizes[s], k);
            mismatches += quantize_case(x, sizes[s]);
            cases++;
        }
    for (size_t i = 0; i < Q8_BLOCK; i++) x[i] = (float)i - 15.5f;
    x[0] = 127;
    x[1] = -127;
    for (size_t i = 0; i < Q8_BLOCK; i++) x[Q8_BLOCK + i] = i % 3 == 0 ? 1e-40f : i % 3 == 1 ? -1e-40f : 0;
    for (size_t i = 0; i < Q8_BLOCK; i++) x[2 * Q8_BLOCK + i] = i % 2 ? 3e38f : -3e38f;
    for (size_t i = 0; i < Q8_BLOCK; i++) x[3 * Q8_BLOCK + i] = i % 5 == 0 ? -7.25f : 7.25f * uniform(-1, 1);
    mismatches += quantize_case(x, 4 * Q8_BLOCK);
    check_exact("quantize_x_q8", cases + 1, mismatches);
    free(x);
}

static float half_to_float(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, sizeof h);
    return h;
}

static void random_rows(uint8_t *W, size_t rows, size_t K) {
    size_t stride = K + (K >> Q8_SCALE_SHIFT);
    for (size_t i = 0; i < rows * stride; i++) W[i] = (uint8_t)rnd();
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b < K / Q8_BLOCK; b++) {
            __fp16 h = uniform(1e-4f, 0.1f);
            memcpy(W + r * stride + K + 2 * b, &h, sizeof h);
        }
}

static void test_dequant(void) {
    static const size_t sizes[] = {32, 64, 96, 1024, 3072, 8192};
    uint8_t *row = alloc(MAX_N + MAX_N / 16);
    float *out = alloc(MAX_N * 4);
    double err = 0;
    for (size_t s = 0; s < COUNT(sizes); s++) {
        size_t K = sizes[s];
        random_rows(row, 1, K);
        dequant_row_q8(row, out, K);
        for (size_t i = 0; i < K; i++) {
            double ref = (double)(int8_t)row[i] * (double)half_to_float(row + K + 2 * (i / Q8_BLOCK));
            worst(&err, out[i], ref, fabs(ref), MAG_FLOOR);
        }
    }
    check("dequant_row_q8", (int)COUNT(sizes), err, REL_BOUND);
    free(row);
    free(out);
}

static double ref_row(const uint8_t *row, const int8_t *xq, const float *xs, size_t K, double *mag) {
    double ref = 0;
    *mag = 0;
    for (size_t b = 0; b < K / Q8_BLOCK; b++) {
        int32_t dot = 0;
        for (size_t i = 0; i < Q8_BLOCK; i++) dot += (int8_t)row[b * Q8_BLOCK + i] * xq[b * Q8_BLOCK + i];
        double term = (double)dot * (double)half_to_float(row + K + 2 * b) * (double)xs[b];
        ref += term;
        *mag += fabs(term);
    }
    return ref;
}

static void test_matmul(void) {
    static const size_t sizes[] = {32, 64, 96, 128, 160, 224, 1024, 2048, 3072, 8192};
    size_t M = MATMUL_ROWS;
    uint8_t *W = alloc(M * (MAX_N + MAX_N / 16));
    float *x = alloc(MAX_N * 4), *xs = alloc(MAX_N / Q8_BLOCK * 4);
    int8_t *xq = alloc(MAX_N);
    float full[MATMUL_ROWS + 2], split[MATMUL_ROWS + 2];
    double err = 0;
    int cases = 0, split_cases = 0, split_mismatches = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int k = 0; k < KINDS; k++) {
            size_t K = sizes[s], stride = K + (K >> Q8_SCALE_SHIFT);
            random_rows(W, M, K);
            if (k == EQUAL) memset(W, 127, K);
            fill_kind(x, K, k);
            quantize_x_q8(x, xq, xs, K);
            for (size_t i = 0; i < M + 2; i++) full[i] = CANARY;
            matmul_q8_rows(W, xq, xs, full + 1, 0, M, K);
            for (size_t r = 0; r < M; r++) {
                double mag, ref = ref_row(W + r * stride, xq, xs, K, &mag);
                worst(&err, full[1 + r], ref, mag, MAG_FLOOR);
            }
            cases++;
            for (int trial = 0; trial < 8; trial++) {
                for (size_t i = 0; i < M + 2; i++) split[i] = CANARY;
                for (size_t row = 0; row < M;) {
                    size_t next = trial == 0 ? row + 1 : row + 1 + rnd() % 6;
                    if (next > M) next = M;
                    matmul_q8_rows(W, xq, xs, split + 1, row, next, K);
                    matmul_q8_rows(W, xq, xs, split + 1, next, next, K);
                    row = next;
                }
                split_mismatches += memcmp(full, split, sizeof full) != 0;
                split_cases++;
            }
        }
    check("matmul_q8_rows", cases, err, MATMUL_BOUND);
    check_exact("matmul row splits", split_cases, split_mismatches);
    free(W);
    free(x);
    free(xs);
    free(xq);
}

static void test_matmul_tokens(void) {
    static const size_t sizes[] = {128, 256, 384, 1024, 2048, 3072}, counts[] = {2, 4, 6, 8, 10, 14, 16, 30, 64};
    size_t M = MATMUL_ROWS, width = M + 2;
    uint8_t *W = alloc(M * (TOKENS_MAX_K + TOKENS_MAX_K / 16));
    float *x = alloc(TOKENS_MAX_K * 4), *xs = alloc(MAX_BLOCK * TOKENS_MAX_K / 8), *sp = alloc(MAX_BLOCK * TOKENS_MAX_K / 4);
    int8_t *xq = alloc(MAX_BLOCK * TOKENS_MAX_K), *xp = alloc(MAX_BLOCK * TOKENS_MAX_K);
    float *full = alloc(MAX_BLOCK * width * 4), *split = alloc(MAX_BLOCK * width * 4), single[MATMUL_ROWS + 2];
    double err = 0;
    int cases = 0, single_mismatches = 0, split_cases = 0, split_mismatches = 0;
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (size_t c = 0; c < COUNT(counts); c++) {
            size_t K = sizes[s], n = counts[c], pairs = n / 2, stride = K + (K >> Q8_SCALE_SHIFT);
            random_rows(W, M, K);
            for (size_t t = 0; t < n; t++) {
                fill_kind(x, K, (enum kind)((t + c) % KINDS));
                quantize_x_q8(x, xq + t * K, xs + t * K / Q8_BLOCK, K);
            }
            pack_q8_pairs(xq, xs, xp, sp, K, 0, pairs, pairs);
            for (size_t i = 0; i < n * width; i++) full[i] = CANARY;
            matmul_q8_tokens(W, xp, sp, full + 1, M, K, pairs, width * 4);
            for (size_t t = 0; t < n; t++) {
                for (size_t r = 0; r < M; r++) {
                    double mag, ref = ref_row(W + r * stride, xq + t * K, xs + t * K / Q8_BLOCK, K, &mag);
                    worst(&err, full[t * width + 1 + r], ref, mag, MAG_FLOOR);
                }
                for (size_t i = 0; i < width; i++) single[i] = CANARY;
                matmul_q8_rows(W, xq + t * K, xs + t * K / Q8_BLOCK, single + 1, 0, M, K);
                single_mismatches += memcmp(single, full + t * width, sizeof single) != 0;
                cases++;
            }
            for (int trial = 0; trial < 4; trial++) {
                size_t cut = rnd() % (pairs + 1);
                memset(xp, 0, n * K);
                memset(sp, 0, n * K / 4);
                pack_q8_pairs(xq, xs, xp, sp, K, cut, pairs, pairs);
                pack_q8_pairs(xq, xs, xp, sp, K, 0, cut, pairs);
                for (size_t i = 0; i < n * width; i++) split[i] = CANARY;
                for (size_t row = 0; row < M;) {
                    size_t next = trial == 0 ? row + 1 : row + 1 + rnd() % 6;
                    if (next > M) next = M;
                    matmul_q8_tokens(W + row * stride, xp, sp, split + 1 + row, next - row, K, pairs, width * 4);
                    matmul_q8_tokens(W + next * stride, xp, sp, split + 1 + next, 0, K, pairs, width * 4);
                    row = next;
                }
                split_mismatches += memcmp(full, split, n * width * 4) != 0;
                split_cases++;
            }
        }
    check("matmul_q8_tokens", cases, err, MATMUL_BOUND);
    check_exact("tokens vs rows", cases, single_mismatches);
    check_exact("tokens row splits", split_cases, split_mismatches);
    free(W);
    free(x);
    free(xs);
    free(sp);
    free(xq);
    free(xp);
    free(full);
    free(split);
}

static uint64_t now(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t plain_read(const uint64_t *p, size_t bytes) {
    uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t i = 0; i + 16 <= bytes / 8; i += 16) {
        a0 = vaddq_u64(a0, vld1q_u64(p + i));
        a1 = vaddq_u64(a1, vld1q_u64(p + i + 2));
        a2 = vaddq_u64(a2, vld1q_u64(p + i + 4));
        a3 = vaddq_u64(a3, vld1q_u64(p + i + 6));
        a4 = vaddq_u64(a4, vld1q_u64(p + i + 8));
        a5 = vaddq_u64(a5, vld1q_u64(p + i + 10));
        a6 = vaddq_u64(a6, vld1q_u64(p + i + 12));
        a7 = vaddq_u64(a7, vld1q_u64(p + i + 14));
    }
    a0 = vaddq_u64(vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3)), vaddq_u64(vaddq_u64(a4, a5), vaddq_u64(a6, a7)));
    return vgetq_lane_u64(a0, 0) + vgetq_lane_u64(a0, 1);
}

static void bench_matmul(void) {
    static const size_t sizes[] = {1024, 2048, 3072};
    uint8_t *W = mmap(NULL, BENCH_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (W == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }
    for (size_t i = 0; i < BENCH_BYTES / 8; i++) ((uint64_t *)W)[i] = rnd();
    float *x = alloc(MAX_N * 4), *xs = alloc(MAX_N / Q8_BLOCK * 4), *out = alloc(BENCH_BYTES / 1024 * 4);
    int8_t *xq = alloc(MAX_N);
    volatile uint64_t sink = 0;
    double read_gbs = 0;
    for (int run = 0; run < 15; run++) {
        uint64_t t0 = now();
        sink += plain_read((const uint64_t *)W, BENCH_BYTES);
        double gbs = (double)BENCH_BYTES / (double)(now() - t0);
        if (gbs > read_gbs) read_gbs = gbs;
    }
    printf("bench plain 128-bit read of %zu MiB, 1 thread: %.2f GB/s (README bwprobe, 1 thread: %.2f GB/s)\n",
           BENCH_BYTES >> 20, read_gbs, README_1T_GBS);
    for (size_t s = 0; s < COUNT(sizes); s++) {
        size_t K = sizes[s], stride = K + (K >> Q8_SCALE_SHIFT), rows = BENCH_BYTES / stride;
        for (size_t r = 0; r < rows; r++)
            for (size_t b = 0; b < K / Q8_BLOCK; b++) {
                __fp16 h = 0.01f;
                memcpy(W + r * stride + K + 2 * b, &h, sizeof h);
            }
        fill(x, K, -4, 4);
        quantize_x_q8(x, xq, xs, K);
        double gbs = 0;
        for (int run = 0; run < 15; run++) {
            uint64_t t0 = now();
            matmul_q8_rows(W, xq, xs, out, 0, rows, K);
            double g = (double)(rows * stride) / (double)(now() - t0);
            if (g > gbs) gbs = g;
        }
        printf("bench matmul_q8_rows K=%zu rows=%zu (%zu MiB), 1 thread: %.2f GB/s = %.0f %% of plain read, %.0f %% of %.2f GB/s\n",
               K, rows, rows * stride >> 20, gbs, 100 * gbs / read_gbs, 100 * gbs / README_1T_GBS, README_1T_GBS);
    }
    munmap(W, BENCH_BYTES);
    free(x);
    free(xs);
    free(out);
    free(xq);
}

#define BENCH(label, reps, call)                                   \
    do {                                                           \
        double best = INFINITY;                                    \
        for (int batch = 0; batch < 7; batch++) {                  \
            uint64_t t0 = now();                                   \
            for (int rep = 0; rep < (reps); rep++) call;           \
            double ns = (double)(now() - t0) / (double)(reps);     \
            if (ns < best) best = ns;                              \
        }                                                          \
        printf("bench %-34s %9.1f ns/call\n", label, best);        \
    } while (0)

static void bench_small(void) {
    uint8_t *row = alloc(3072 + 3072 / 16);
    float *a = alloc(3072 * 4), *b = alloc(3072 * 4), *c = alloc(3072 * 4), *xs = alloc(3072 / Q8_BLOCK * 4);
    int8_t *xq = alloc(3072);
    float cs[64], sn[64];
    volatile float sink = 0;
    random_rows(row, 1, 3072);
    fill(a, 3072, -4, 4);
    fill(b, 3072, -1, 1);
    for (int i = 0; i < 64; i++) {
        cs[i] = cosf((float)i);
        sn[i] = sinf((float)i);
    }
    BENCH("quantize_x_q8 K=1024", 20000, quantize_x_q8(a, xq, xs, 1024));
    BENCH("quantize_x_q8 K=3072", 20000, quantize_x_q8(a, xq, xs, 3072));
    BENCH("dequant_row_q8 K=1024", 20000, dequant_row_q8(row, c, 1024));
    BENCH("rmsnorm_f32 n=1024", 20000, rmsnorm_f32(c, a, b, 1024, 1e-6f));
    BENCH("rmsnorm_f32 n=128", 200000, rmsnorm_f32(c, a, b, 128, 1e-6f));
    BENCH("rope_apply_f32 16 heads x 128", 20000, rope_apply_f32(a, cs, sn, 16, 128));
    BENCH("vec_add_f32 n=1024", 20000, vec_add_f32(c, b, 1024));
    BENCH("dot_f32 n=128", 500000, sink = sink + dot_f32(a, b, 128));
    BENCH("saxpy_f32 n=128", 500000, saxpy_f32(c, b, 128, 0.001f));
    BENCH("silu_mul_f32 n=3072", 5000, silu_mul_f32(a, b, 3072));
    BENCH("softmax_f32 n=1024", 10000, softmax_f32(a, 1024));
    BENCH("softmax_f32 n=37", 200000, softmax_f32(a, 37));
    BENCH("exp_f32 n=1024", 10000, exp_f32(b, 1024));
    free(row);
    free(a);
    free(b);
    free(c);
    free(xs);
    free(xq);
}

int main(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    test_exp();
    test_softmax();
    test_sample();
    test_silu();
    test_rmsnorm();
    test_rope();
    test_vectors();
    test_quantize();
    test_dequant();
    test_matmul();
    test_matmul_tokens();
    if (failed) {
        printf("%d kernel checks FAILED\n", failed);
        return 1;
    }
    printf("all kernel checks passed\n");
    bench_matmul();
    bench_small();
    return 0;
}
