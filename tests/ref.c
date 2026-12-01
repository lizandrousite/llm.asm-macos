#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#pragma STDC FP_CONTRACT OFF

#define FLAG_FP16_SCALES 4u
#define HT_EMPTY_RANK 0xFFFFFFFFu
#define HT_SHIFT 45
#define FIB_MULT 0x9E3779B97F4A7C15ull
#define MAX_PROMPT_TOKENS 8192
#define MAX_K 4096

enum {
    TOK_USER = 872,
    TOK_ASSISTANT = 77091,
    TOK_NL = 198,
    TOK_NL2 = 271,
    TOK_IM_START = 151644,
    TOK_IM_END = 151645,
    TOK_THINK_START = 151667,
    TOK_THINK_END = 151668,
};

typedef struct {
    char magic[4];
    uint32_t version, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, max_seq_len;
    float rms_eps, rope_theta;
    uint32_t eos_1, eos_2, ht_mask, flags;
    uint64_t off_tokenizer, off_embed, off_layers, layer_stride, off_final_norm, file_size;
    uint8_t reserved[16];
} header;
typedef struct { uint64_t key; uint32_t merged, rank; } merge;
_Static_assert(sizeof(header) == 128, "header must be 128 bytes");
_Static_assert(sizeof(merge) == 16, "merge entry must be 16 bytes");

static const uint8_t *base;
static header h;
static const uint32_t *byte_to_tok, *tok_offsets;
static const uint8_t *tok_bytes;
static const merge *ht;
static const int8_t *embed;
static const float *final_norm;

static size_t dim, hidden, hd, q_dim, kv_dim, seq;
static int act_q8 = 1;
static float *x, *xb, *q, *k, *v, *att, *gate, *up, *logits, *scores, *k_cache, *v_cache, *rope_cos, *rope_sin;
static double *inv_freq;
static int8_t xq[MAX_K];
static float xs[MAX_K / 32];

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ref: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    exit(1);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static float *alloc_f32(size_t n) {
    float *p = calloc(n, sizeof *p);
    if (!p) die("out of memory");
    return p;
}

static void load(const char *path) {
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) die("cannot open %s", path);
    if ((size_t)st.st_size < sizeof h) die("%s is too short", path);
    base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) die("cannot mmap %s", path);
    close(fd);
    memcpy(&h, base, sizeof h);
    if (memcmp(h.magic, "ASML", 4) || h.version != 2 || !(h.flags & FLAG_FP16_SCALES))
        die("%s is not an .asmbin v2 file with fp16 scales", path);
    if (h.file_size != (uint64_t)st.st_size) die("%s has %lld bytes, header says %llu", path, (long long)st.st_size,
                                                 (unsigned long long)h.file_size);
    dim = h.dim;
    hidden = h.hidden_dim;
    hd = h.head_dim;
    q_dim = h.n_heads * hd;
    kv_dim = h.n_kv_heads * hd;
    if (dim % 32 || hidden % 32 || q_dim % 32 || hd % 2 || dim > MAX_K || hidden > MAX_K || q_dim > MAX_K ||
        !h.n_kv_heads || h.n_heads % h.n_kv_heads)
        die("unsupported model shape");

    const uint8_t *t = base + h.off_tokenizer;
    uint64_t off[4];
    memcpy(off, t, sizeof off);
    byte_to_tok = (const uint32_t *)(t + off[0]);
    tok_offsets = (const uint32_t *)(t + off[1]);
    tok_bytes = t + off[2];
    ht = (const merge *)(t + off[3]);
    embed = (const int8_t *)(base + h.off_embed);
    final_norm = (const float *)(base + h.off_final_norm);
}

static size_t encode(const uint8_t *text, size_t len, uint32_t *t, size_t max) {
    size_t n = len < max ? len : max;
    for (size_t i = 0; i < n; i++) t[i] = byte_to_tok[text[i]];
    while (n >= 2) {
        uint32_t best_rank = HT_EMPTY_RANK, best_merged = 0;
        size_t best = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            uint64_t key = (uint64_t)t[i] << 32 | t[i + 1];
            for (uint64_t s = key * FIB_MULT >> HT_SHIFT; ht[s].rank != HT_EMPTY_RANK; s = (s + 1) & h.ht_mask) {
                if (ht[s].key != key) continue;
                if (ht[s].rank < best_rank) {
                    best_rank = ht[s].rank;
                    best_merged = ht[s].merged;
                    best = i;
                }
                break;
            }
        }
        if (best_rank == HT_EMPTY_RANK) break;
        t[best] = best_merged;
        memmove(&t[best + 1], &t[best + 2], (n - best - 2) * sizeof *t);
        n--;
    }
    return n;
}

static size_t build_prompt(const char *prompt, uint32_t *t, int raw) {
    if (raw) return encode((const uint8_t *)prompt, strlen(prompt), t, MAX_PROMPT_TOKENS);
    size_t n = 0;
    t[n++] = TOK_IM_START;
    t[n++] = TOK_USER;
    t[n++] = TOK_NL;
    n += encode((const uint8_t *)prompt, strlen(prompt), t + n, MAX_PROMPT_TOKENS - 16);
    t[n++] = TOK_IM_END;
    t[n++] = TOK_NL;
    t[n++] = TOK_IM_START;
    t[n++] = TOK_ASSISTANT;
    t[n++] = TOK_NL;
    t[n++] = TOK_THINK_START;
    t[n++] = TOK_NL2;
    t[n++] = TOK_THINK_END;
    t[n++] = TOK_NL2;
    return n;
}

static size_t parse_csv(const char *s, uint32_t *t) {
    size_t n = 0;
    while (*s && n < MAX_PROMPT_TOKENS) {
        char *end;
        unsigned long id = strtoul(s, &end, 10);
        if (end == s || id >= h.vocab_size) die("bad token id in --tokens at \"%s\"", s);
        t[n++] = (uint32_t)id;
        s = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') die("bad separator in --tokens at \"%s\"", end);
    }
    return n;
}

static void print_tokens(const char *label, const uint32_t *t, size_t n) {
    fputs(label, stderr);
    for (size_t i = 0; i < n; i++) fprintf(stderr, i ? ",%u" : "%u", t[i]);
    fputc('\n', stderr);
}

static size_t row_stride(size_t row_len) { return row_len + row_len / 32 * 2; }

static float weight_scale(const int8_t *row, size_t row_len, size_t block) {
    _Float16 s;
    memcpy(&s, row + row_len + block * 2, 2);
    return (float)s;
}

static void dequant_row(float *out, const int8_t *row, size_t row_len) {
    for (size_t i = 0; i < row_len; i++) out[i] = (float)row[i] * weight_scale(row, row_len, i / 32);
}

static void quantize(const float *in, size_t n) {
    for (size_t b = 0; b < n / 32; b++) {
        const float *p = in + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++)
            if (fabsf(p[i]) > amax) amax = fabsf(p[i]);
        float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        xs[b] = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            long r = lrintf(p[i] * inv);
            xq[b * 32 + i] = (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
        }
    }
}

static void matmul(float *out, const int8_t *w, const float *in, size_t rows, size_t row_len) {
    if (act_q8) quantize(in, row_len);
    size_t lane_blocks = row_len / 128 * 4;
    for (size_t r = 0; r < rows; r++, w += row_stride(row_len)) {
        float sum = 0.0f, lane[4] = {0};
        for (size_t b = 0; b < row_len / 32; b++) {
            const int8_t *wq = w + b * 32;
            if (act_q8) {
                int32_t isum = 0;
                for (int i = 0; i < 32; i++) isum += wq[i] * xq[b * 32 + i];
                float scale = weight_scale(w, row_len, b) * xs[b];
                if (b < lane_blocks) lane[b % 4] = fmaf((float)isum, scale, lane[b % 4]);
                else sum = fmaf((float)isum, scale, sum);
                if (b + 1 == lane_blocks) sum = (lane[0] + lane[1]) + (lane[2] + lane[3]);
            } else {
                float fsum = 0.0f;
                for (int i = 0; i < 32; i++) fsum += (float)wq[i] * in[b * 32 + i];
                sum += fsum * weight_scale(w, row_len, b);
            }
        }
        out[r] = sum;
    }
}

static float dot16(const float *a, const float *b, size_t n) {
    float acc[16] = {0}, lane[4];
    for (size_t i = 0; i < n; i++) acc[i % 16] = fmaf(a[i], b[i], acc[i % 16]);
    for (int i = 0; i < 4; i++) lane[i] = (acc[i] + acc[4 + i]) + (acc[8 + i] + acc[12 + i]);
    return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

static float exp_poly(float x) {
    int keep = x >= -87.3365447504f;
    x = fminf(fmaxf(x, -87.3365447504f), 88.3762626647949f);
    float n = rintf(x * 1.4426950408889634f);
    uint32_t bits = ((uint32_t)(int32_t)n << 23) + 0x3f800000u;
    float pow2;
    memcpy(&pow2, &bits, sizeof pow2);
    x = fmaf(-n, 0.693359375f, x);
    x = fmaf(-n, -0.000212194440f, x);
    float p = fmaf(0.0013888889225199819f, x, 0.008333333767950535f);
    p = fmaf(p, x, 0.0416666679084301f);
    p = fmaf(p, x, 0.1666666716337204f);
    p = fmaf(p, x, 0.5f);
    p = fmaf(p, x, 1.0f);
    p = fmaf(p, x, 1.0f);
    return keep ? p * pow2 : 0.0f;
}

static void rmsnorm(float *out, const float *in, const float *w, size_t n) {
    float inv = 1.0f / sqrtf(dot16(in, in, n) / (float)n + h.rms_eps);
    for (size_t i = 0; i < n; i++) out[i] = in[i] * inv * w[i];
}

static void rope(float *vec, size_t n_heads) {
    size_t half = hd / 2;
    for (size_t head = 0; head < n_heads; head++, vec += hd)
        for (size_t i = 0; i < half; i++) {
            float a = vec[i], b = vec[i + half];
            vec[i] = fmaf(-b, rope_sin[i], a * rope_cos[i]);
            vec[i + half] = fmaf(a, rope_sin[i], b * rope_cos[i]);
        }
}

static void softmax(float *p, size_t n) {
    float max = p[0], lane[4] = {0};
    size_t quads = n / 4 * 4;
    for (size_t i = 1; i < n; i++)
        if (p[i] > max) max = p[i];
    for (size_t i = 0; i < quads; i++) lane[i % 4] += p[i] = exp_poly(p[i] - max);
    float sum = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (size_t i = quads; i < n; i++) sum += p[i] = exp_poly(p[i] - max);
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; i++) p[i] *= inv;
}

static const float *take_f32(const uint8_t **p, size_t n) {
    const float *w = (const float *)*p;
    *p += n * 4;
    return w;
}

static const int8_t *take_q8(const uint8_t **p, size_t rows, size_t row_len) {
    const uint8_t *w = base + (((size_t)(*p - base) + 63) & ~(size_t)63);
    *p = w + rows * row_stride(row_len);
    return (const int8_t *)w;
}

static void forward(uint32_t token, size_t pos, int want_logits) {
    size_t group = h.n_heads / h.n_kv_heads;
    float att_scale = 1.0f / sqrtf((float)hd);

    dequant_row(x, embed + token * row_stride(dim), dim);
    for (size_t i = 0; i < hd / 2; i++) {
        double angle = (double)pos * inv_freq[i];
        rope_cos[i] = (float)cos(angle);
        rope_sin[i] = (float)sin(angle);
    }

    for (size_t l = 0; l < h.n_layers; l++) {
        const uint8_t *p = base + h.off_layers + l * h.layer_stride;
        const float *attn_norm = take_f32(&p, dim);
        const float *q_norm = take_f32(&p, hd);
        const float *k_norm = take_f32(&p, hd);
        const float *ffn_norm = take_f32(&p, dim);
        const int8_t *w_q = take_q8(&p, q_dim, dim);
        const int8_t *w_k = take_q8(&p, kv_dim, dim);
        const int8_t *w_v = take_q8(&p, kv_dim, dim);
        const int8_t *w_o = take_q8(&p, dim, q_dim);
        const int8_t *w_gate = take_q8(&p, hidden, dim);
        const int8_t *w_up = take_q8(&p, hidden, dim);
        const int8_t *w_down = take_q8(&p, dim, hidden);
        float *kc = k_cache + l * seq * kv_dim, *vc = v_cache + l * seq * kv_dim;

        rmsnorm(xb, x, attn_norm, dim);
        matmul(q, w_q, xb, q_dim, dim);
        matmul(k, w_k, xb, kv_dim, dim);
        matmul(v, w_v, xb, kv_dim, dim);
        for (size_t head = 0; head < h.n_heads; head++) rmsnorm(q + head * hd, q + head * hd, q_norm, hd);
        for (size_t head = 0; head < h.n_kv_heads; head++) rmsnorm(k + head * hd, k + head * hd, k_norm, hd);
        rope(q, h.n_heads);
        rope(k, h.n_kv_heads);
        memcpy(kc + pos * kv_dim, k, kv_dim * sizeof *k);
        memcpy(vc + pos * kv_dim, v, kv_dim * sizeof *v);

        for (size_t head = 0; head < h.n_heads; head++) {
            const float *qh = q + head * hd;
            size_t kv_off = head / group * hd;
            float *out = att + head * hd;
            for (size_t t = 0; t <= pos; t++) {
                const float *kt = kc + t * kv_dim + kv_off;
                scores[t] = dot16(qh, kt, hd) * att_scale;
            }
            softmax(scores, pos + 1);
            memset(out, 0, hd * sizeof *out);
            for (size_t t = 0; t <= pos; t++) {
                const float *vt = vc + t * kv_dim + kv_off;
                for (size_t i = 0; i < hd; i++) out[i] = fmaf(vt[i], scores[t], out[i]);
            }
        }
        matmul(xb, w_o, att, dim, q_dim);
        for (size_t i = 0; i < dim; i++) x[i] += xb[i];

        rmsnorm(xb, x, ffn_norm, dim);
        matmul(gate, w_gate, xb, hidden, dim);
        matmul(up, w_up, xb, hidden, dim);
        for (size_t i = 0; i < hidden; i++) {
            float e = exp_poly(-fabsf(gate[i]));
            gate[i] = (gate[i] < 0.0f ? e : 1.0f) * gate[i] / (e + 1.0f) * up[i];
        }
        matmul(xb, w_down, gate, dim, hidden);
        for (size_t i = 0; i < dim; i++) x[i] += xb[i];
    }

    if (!want_logits) return;
    rmsnorm(x, x, final_norm, dim);
    matmul(logits, embed, x, h.vocab_size, dim);
}

static uint32_t argmax(void) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < h.vocab_size; i++)
        if (logits[i] > logits[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    const char *model = "models/qwen3-0.6b-q8_0.asmbin", *prompt = "Hello!", *csv = NULL, *dump = NULL;
    long max_new = 128;
    int raw = 0, show_tokens = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *val = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--raw")) raw = 1;
        else if (!strcmp(a, "--print-tokens")) show_tokens = 1;
        else if (!val) die("usage: ref [-m model.asmbin] [-p prompt] [-n max_tokens] [--act fp32|q8] [--raw] "
                           "[--tokens csv] [--print-tokens] [--dump-logits path]");
        else if (!strcmp(a, "-m")) model = argv[++i];
        else if (!strcmp(a, "-p")) prompt = argv[++i];
        else if (!strcmp(a, "-n")) max_new = strtol(argv[++i], NULL, 10);
        else if (!strcmp(a, "--tokens")) csv = argv[++i];
        else if (!strcmp(a, "--dump-logits")) dump = argv[++i];
        else if (!strcmp(a, "--act") && !strcmp(val, "q8")) act_q8 = 1, i++;
        else if (!strcmp(a, "--act") && !strcmp(val, "fp32")) act_q8 = 0, i++;
        else die("unknown argument %s %s", a, val);
    }
    if (max_new < 0) die("-n must not be negative");
    load(model);

    uint32_t *prompt_toks = malloc(MAX_PROMPT_TOKENS * sizeof *prompt_toks);
    uint32_t *gen = malloc(((size_t)max_new + 1) * sizeof *gen);
    if (!prompt_toks || !gen) die("out of memory");
    size_t n_prompt = csv ? parse_csv(csv, prompt_toks) : build_prompt(prompt, prompt_toks, raw);
    if (!n_prompt) die("empty prompt");
    if (n_prompt > h.max_seq_len) die("prompt has %zu tokens, the model takes %u", n_prompt, h.max_seq_len);
    seq = n_prompt + (size_t)max_new;
    if (seq > h.max_seq_len) seq = h.max_seq_len;

    x = alloc_f32(dim);
    xb = alloc_f32(dim);
    q = alloc_f32(q_dim);
    k = alloc_f32(kv_dim);
    v = alloc_f32(kv_dim);
    att = alloc_f32(q_dim);
    gate = alloc_f32(hidden);
    up = alloc_f32(hidden);
    logits = alloc_f32(h.vocab_size);
    scores = alloc_f32(seq);
    rope_cos = alloc_f32(hd / 2);
    rope_sin = alloc_f32(hd / 2);
    k_cache = alloc_f32(h.n_layers * seq * kv_dim);
    v_cache = alloc_f32(h.n_layers * seq * kv_dim);
    inv_freq = malloc(hd / 2 * sizeof *inv_freq);
    if (!inv_freq) die("out of memory");
    for (size_t i = 0; i < hd / 2; i++) inv_freq[i] = pow((double)h.rope_theta, -(double)(2 * i) / (double)hd);

    if (show_tokens) print_tokens("PROMPT_TOKENS:", prompt_toks, n_prompt);

    double t0 = now_ms();
    size_t pos = 0;
    for (; pos < n_prompt; pos++) forward(prompt_toks[pos], pos, pos + 1 == n_prompt);
    double t1 = now_ms();

    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (!f || fwrite(logits, sizeof *logits, h.vocab_size, f) != h.vocab_size || fclose(f))
            die("cannot write %s", dump);
    }

    size_t n_gen = 0;
    uint32_t next = argmax();
    while (n_gen < (size_t)max_new && next != h.eos_1 && next != h.eos_2) {
        gen[n_gen++] = next;
        fwrite(tok_bytes + tok_offsets[next], 1, tok_offsets[next + 1] - tok_offsets[next], stdout);
        fflush(stdout);
        if (n_gen == (size_t)max_new || pos >= seq) break;
        forward(next, pos++, 1);
        next = argmax();
    }
    double t2 = now_ms();
    putchar('\n');
    fflush(stdout);

    if (show_tokens) print_tokens("GEN_TOKENS:", gen, n_gen);
    fprintf(stderr, "[ref] prefill: %zu tok in %.1f ms (%.2f tok/s)\n", n_prompt, t1 - t0,
            (double)n_prompt * 1e3 / (t1 - t0));
    fprintf(stderr, "[ref] decode : %zu tok in %.1f ms (%.2f tok/s, act=%s)\n", n_gen, t2 - t1,
            t2 > t1 ? (double)n_gen * 1e3 / (t2 - t1) : 0.0, act_q8 ? "q8" : "fp32");
    return 0;
}
