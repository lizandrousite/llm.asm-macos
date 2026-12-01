#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HT_BITS 19
#define HT_SIZE (1u << HT_BITS)
#define HT_MASK (HT_SIZE - 1)
#define FIB_MULT 0x9E3779B97F4A7C15ull
#define EMPTY 0xFFFFFFFFu
#define MAX_SEQ_LEN 4096
#define GGUF_F32 0
#define GGUF_Q8_0 8

typedef struct { const char *p; uint64_t n; } str;
typedef struct { str key; uint32_t type; const uint8_t *val; } kvrec;
typedef struct { str name; uint32_t ndim; uint64_t dim[4]; uint32_t type; uint64_t off; } tinfo;
typedef struct { uint64_t key; uint32_t merged, rank; } merge;
typedef struct {
    char magic[4];
    uint32_t version, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, max_seq_len;
    float rms_eps, rope_theta;
    uint32_t eos_1, eos_2, ht_mask, flags;
    uint64_t off_tokenizer, off_embed, off_layers, layer_stride, off_final_norm, file_size;
    uint8_t reserved[16];
} header;
_Static_assert(sizeof(header) == 128, "header must be 128 bytes");
_Static_assert(sizeof(merge) == 16, "merge entry must be 16 bytes");

static const uint8_t *g, *gcur, *gend, *gdata;
static kvrec *kvs;
static tinfo *tis;
static uint64_t n_kv, n_ti;
static FILE *out;
static const uint8_t *ob;
static uint64_t osize, pos, bad, rows_checked, f32_checked;
static int vfy;

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "gguf2asmbin: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    exit(1);
}

static const uint8_t *map(const char *path, uint64_t *size) {
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) die("cannot open %s", path);
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) die("cannot mmap %s", path);
    close(fd);
    *size = (uint64_t)st.st_size;
    return p;
}

static const uint8_t *take(uint64_t n) {
    if (n > (uint64_t)(gend - gcur)) die("GGUF header is truncated");
    const uint8_t *p = gcur;
    gcur += n;
    return p;
}

static uint32_t u32(void) { uint32_t v; memcpy(&v, take(4), 4); return v; }
static uint64_t u64(void) { uint64_t v; memcpy(&v, take(8), 8); return v; }
static str gstr(void) { str s; s.n = u64(); s.p = (const char *)take(s.n); return s; }
static int eq(str s, const char *z) { return s.n == strlen(z) && !memcmp(s.p, z, s.n); }

static void skip(uint32_t type) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type > 12) die("unknown GGUF value type %u", type);
    if (type == 8) {
        gstr();
    } else if (type == 9) {
        uint32_t at = u32();
        uint64_t n = u64();
        if (at > 12) die("unknown GGUF array type %u", at);
        if (n > (uint64_t)(gend - gcur)) die("GGUF header is truncated");
        if (size[at]) take(n * size[at]);
        else for (uint64_t i = 0; i < n; i++) skip(at);
    } else {
        take(size[type]);
    }
}

static const kvrec *find(const char *key) {
    for (uint64_t i = 0; i < n_kv; i++)
        if (eq(kvs[i].key, key)) return &kvs[i];
    return NULL;
}

static const uint8_t *kv(const char *key, uint32_t type) {
    const kvrec *k = find(key);
    if (!k) die("GGUF key %s is missing", key);
    if (k->type != type) die("GGUF key %s has type %u, expected %u", key, k->type, type);
    return k->val;
}

static uint32_t kv_u32(const char *key) { uint32_t v; memcpy(&v, kv(key, 4), 4); return v; }
static float kv_f32(const char *key) { float v; memcpy(&v, kv(key, 6), 4); return v; }
static str kv_str(const char *key) { gcur = kv(key, 8); return gstr(); }

static uint64_t kv_array(const char *key, uint32_t elem_type) {
    gcur = kv(key, 9);
    uint32_t at = u32();
    if (at != elem_type) die("GGUF array %s has element type %u, expected %u", key, at, elem_type);
    return u64();
}

static void parse(void) {
    gcur = g;
    if (memcmp(take(4), "GGUF", 4)) die("not a GGUF file");
    uint32_t version = u32();
    if (version != 3) die("GGUF version %u, only 3 is supported", version);
    n_ti = u64();
    n_kv = u64();
    if (n_ti > (uint64_t)(gend - g) || n_kv > (uint64_t)(gend - g)) die("GGUF header is truncated");
    kvs = calloc(n_kv + 1, sizeof *kvs);
    tis = calloc(n_ti + 1, sizeof *tis);
    if (!kvs || !tis) die("out of memory");
    for (uint64_t i = 0; i < n_kv; i++) {
        kvs[i].key = gstr();
        kvs[i].type = u32();
        kvs[i].val = gcur;
        skip(kvs[i].type);
    }
    for (uint64_t i = 0; i < n_ti; i++) {
        tis[i].name = gstr();
        tis[i].ndim = u32();
        if (tis[i].ndim > 4) die("tensor %.*s has %u dimensions", (int)tis[i].name.n, tis[i].name.p, tis[i].ndim);
        for (uint32_t d = 0; d < tis[i].ndim; d++) tis[i].dim[d] = u64();
        tis[i].type = u32();
        tis[i].off = u64();
    }
    uint64_t align = find("general.alignment") ? kv_u32("general.alignment") : 32;
    if (!align) die("general.alignment is 0");
    uint64_t start = ((uint64_t)(gcur - g) + align - 1) / align * align;
    if (start > (uint64_t)(gend - g)) die("GGUF has no tensor data");
    gdata = g + start;
}

static const uint8_t *tensor(const char *name, uint32_t type, uint64_t k, uint64_t m) {
    for (uint64_t i = 0; i < n_ti; i++) {
        const tinfo *t = &tis[i];
        if (!eq(t->name, name)) continue;
        if (t->type != type) die("tensor %s has type %u, expected %u", name, t->type, type);
        if (t->ndim != (m ? 2u : 1u) || t->dim[0] != k || (m && t->dim[1] != m))
            die("tensor %s has shape [%llu, %llu], expected [%llu, %llu]", name,
                (unsigned long long)t->dim[0], (unsigned long long)t->dim[1], (unsigned long long)k, (unsigned long long)m);
        uint64_t size = type == GGUF_Q8_0 ? m * (k / 32) * 34 : k * 4;
        if (t->off > (uint64_t)(gend - gdata) || size > (uint64_t)(gend - gdata) - t->off)
            die("tensor %s data is outside the file", name);
        return gdata + t->off;
    }
    die("tensor %s is missing", name);
    return NULL;
}

static uint64_t align64(uint64_t n) { return (n + 63) & ~63ull; }

static void emit(const void *p, uint64_t n) {
    if (vfy) {
        if (n > osize || pos > osize - n) die("asmbin is shorter than its layout");
        bad += memcmp(ob + pos, p, n) != 0;
    } else if (fwrite(p, 1, n, out) != n) {
        die("write failed");
    }
    pos += n;
}

static uint64_t pad64(void) {
    static const uint8_t zero[64];
    emit(zero, -pos & 63);
    return pos;
}

static void emit_f32(const char *name, uint64_t k) {
    emit(tensor(name, GGUF_F32, k, 0), k * 4);
    f32_checked += vfy;
}

static void emit_q8(const char *name, uint64_t k, uint64_t m) {
    uint8_t row[4096];
    uint64_t nb = k / 32, stride = k + nb * 2;
    if (k % 32 || stride > sizeof row) die("tensor %s row length %llu is not supported", name, (unsigned long long)k);
    const uint8_t *src = tensor(name, GGUF_Q8_0, k, m);
    pad64();
    for (uint64_t r = 0; r < m; r++, src += nb * 34) {
        if (!vfy) {
            for (uint64_t b = 0; b < nb; b++) {
                memcpy(row + b * 32, src + b * 34 + 2, 32);
                memcpy(row + k + b * 2, src + b * 34, 2);
            }
            emit(row, stride);
            continue;
        }
        if (stride > osize || pos > osize - stride) die("asmbin is shorter than its layout");
        const uint8_t *dst = ob + pos;
        int diff = 0;
        for (uint64_t b = 0; b < nb; b++) {
            _Float16 ds, dd;
            memcpy(&ds, src + b * 34, 2);
            memcpy(&dd, dst + k + b * 2, 2);
            diff |= memcmp(&ds, &dd, 2) || memcmp(src + b * 34 + 2, dst + b * 32, 32);
            for (int i = 0; i < 32; i++) {
                float x = (float)ds * (float)(int8_t)src[b * 34 + 2 + i];
                float y = (float)dd * (float)(int8_t)dst[b * 32 + i];
                diff |= memcmp(&x, &y, 4);
            }
        }
        bad += diff != 0;
        rows_checked++;
        pos += stride;
    }
}

static uint32_t *smap, smask;
static str *tok;

static uint32_t shash(const char *p, uint64_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ (uint8_t)p[i]) * 0x100000001B3ull;
    return (uint32_t)(h ^ h >> 32) & smask;
}

static uint32_t slookup(const char *p, uint64_t n) {
    for (uint32_t s = shash(p, n); smap[s]; s = (s + 1) & smask)
        if (tok[smap[s] - 1].n == n && !memcmp(tok[smap[s] - 1].p, p, n)) return smap[s] - 1;
    return EMPTY;
}

static uint8_t *tokenizer(uint32_t vocab, uint64_t *blob_size) {
    if (!eq(kv_str("tokenizer.ggml.model"), "gpt2")) die("tokenizer model is not gpt2");
    if (kv_array("tokenizer.ggml.tokens", 8) != vocab) die("token count differs from the embedding rows");
    tok = calloc(vocab, sizeof *tok);
    uint32_t *offsets = calloc(vocab + 1, 4);
    if (!tok || !offsets) die("out of memory");
    uint64_t pool_cap = 0;
    for (uint32_t i = 0; i < vocab; i++) pool_cap += (tok[i] = gstr()).n;
    uint8_t *pool = malloc(pool_cap + 1);
    if (kv_array("tokenizer.ggml.token_type", 5) != vocab) die("token_type count differs from the token count");
    const uint8_t *types = take((uint64_t)vocab * 4);

    int16_t u2b[324];
    memset(u2b, -1, sizeof u2b);
    for (int b = 0, n = 0; b < 256; b++) {
        int direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        u2b[direct ? b : 256 + n++] = (int16_t)b;
    }

    for (smask = 1; smask < 2 * vocab; smask <<= 1) {}
    smap = calloc(smask--, 4);
    if (!pool || !smap) die("out of memory");

    uint32_t byte_to_tok[256];
    memset(byte_to_tok, 0xFF, sizeof byte_to_tok);
    uint64_t len = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        int32_t type;
        memcpy(&type, types + (uint64_t)i * 4, 4);
        const uint8_t *s = (const uint8_t *)tok[i].p, *e = s + tok[i].n;
        offsets[i] = (uint32_t)len;
        if (type == 5) {
            continue;
        } else if (type == 3 || type == 4) {
            memcpy(pool + len, s, tok[i].n);
            len += tok[i].n;
        } else if (type == 1) {
            uint64_t first = len;
            while (s < e) {
                uint32_t cp = *s++;
                if (cp >= 0x80) cp = cp >= 0xC0 && cp < 0xE0 && s < e ? (cp & 0x1F) << 6 | (*s++ & 0x3F) : 324;
                if (cp >= 324 || u2b[cp] < 0) die("token %u is not GPT-2 byte-to-unicode text", i);
                pool[len++] = (uint8_t)u2b[cp];
            }
            if (len - first == 1) byte_to_tok[pool[first]] = i;
        } else {
            die("token %u has unsupported type %d", i, type);
        }
        uint32_t slot = shash(tok[i].p, tok[i].n);
        while (smap[slot]) slot = (slot + 1) & smask;
        smap[slot] = i + 1;
    }
    offsets[vocab] = (uint32_t)len;
    for (int b = 0; b < 256; b++)
        if (byte_to_tok[b] == EMPTY) die("no single-byte token for byte %d", b);

    uint64_t n_merges = kv_array("tokenizer.ggml.merges", 8);
    if (n_merges >= HT_SIZE) die("%llu merges do not fit the %u-slot table", (unsigned long long)n_merges, HT_SIZE);
    merge *ht = calloc(HT_SIZE, sizeof *ht);
    if (!ht) die("out of memory");
    for (uint32_t i = 0; i < HT_SIZE; i++) ht[i].rank = EMPTY;
    uint64_t inserted = 0, unresolved = 0;
    char joined[4096];
    for (uint64_t rank = 0; rank < n_merges; rank++) {
        str m = gstr();
        const char *sp = memchr(m.p, ' ', m.n);
        if (!sp || m.n > sizeof joined) die("merge %llu is malformed", (unsigned long long)rank);
        uint64_t na = (uint64_t)(sp - m.p), nb = m.n - na - 1;
        memcpy(joined, m.p, na);
        memcpy(joined + na, sp + 1, nb);
        uint32_t a = slookup(m.p, na), b = slookup(sp + 1, nb), c = slookup(joined, na + nb);
        if (a == EMPTY || b == EMPTY || c == EMPTY) {
            unresolved++;
            continue;
        }
        uint64_t key = (uint64_t)a << 32 | b;
        uint32_t slot = (uint32_t)(key * FIB_MULT >> (64 - HT_BITS));
        while (ht[slot].rank != EMPTY) slot = (slot + 1) & HT_MASK;
        ht[slot] = (merge){key, c, (uint32_t)rank};
        inserted++;
    }
    printf("tokenizer: %u tokens, %llu token bytes, %llu merges inserted, %llu unresolved\n", vocab,
           (unsigned long long)len, (unsigned long long)inserted, (unsigned long long)unresolved);
    if (unresolved) die("%llu merges reference unknown tokens", (unsigned long long)unresolved);

    uint64_t off[4];
    off[0] = 64;
    off[1] = align64(off[0] + sizeof byte_to_tok);
    off[2] = align64(off[1] + ((uint64_t)vocab + 1) * 4);
    off[3] = align64(off[2] + len);
    *blob_size = align64(off[3] + (uint64_t)HT_SIZE * sizeof *ht);
    uint8_t *blob = calloc(1, *blob_size);
    if (!blob) die("out of memory");
    memcpy(blob, off, sizeof off);
    memcpy(blob + off[0], byte_to_tok, sizeof byte_to_tok);
    memcpy(blob + off[1], offsets, ((uint64_t)vocab + 1) * 4);
    memcpy(blob + off[2], pool, len);
    memcpy(blob + off[3], ht, (uint64_t)HT_SIZE * sizeof *ht);
    free(ht);
    free(pool);
    free(offsets);
    return blob;
}

static void walk(header *h, const uint8_t *blob, uint64_t blob_size) {
    uint64_t hd = h->head_dim, dim = h->dim, hidden = h->hidden_dim;
    const struct { const char *name; uint32_t type; uint64_t k, m; } spec[11] = {
        {"attn_norm", GGUF_F32, dim, 0},
        {"attn_q_norm", GGUF_F32, hd, 0},
        {"attn_k_norm", GGUF_F32, hd, 0},
        {"ffn_norm", GGUF_F32, dim, 0},
        {"attn_q", GGUF_Q8_0, dim, h->n_heads * hd},
        {"attn_k", GGUF_Q8_0, dim, h->n_kv_heads * hd},
        {"attn_v", GGUF_Q8_0, dim, h->n_kv_heads * hd},
        {"attn_output", GGUF_Q8_0, h->n_heads * hd, dim},
        {"ffn_gate", GGUF_Q8_0, dim, hidden},
        {"ffn_up", GGUF_Q8_0, dim, hidden},
        {"ffn_down", GGUF_Q8_0, hidden, dim},
    };
    pos = sizeof *h;
    h->off_tokenizer = pad64();
    emit(blob, blob_size);
    h->off_embed = pad64();
    emit_q8("token_embd.weight", dim, h->vocab_size);
    h->off_layers = pad64();
    for (uint32_t l = 0; l < h->n_layers; l++) {
        uint64_t start = pad64();
        for (int i = 0; i < 11; i++) {
            char name[64];
            snprintf(name, sizeof name, "blk.%u.%s.weight", l, spec[i].name);
            if (spec[i].type == GGUF_F32) emit_f32(name, spec[i].k);
            else emit_q8(name, spec[i].k, spec[i].m);
        }
        uint64_t stride = pad64() - start;
        if (l == 0) h->layer_stride = stride;
        else if (stride != h->layer_stride)
            die("layer %u stride %llu differs from %llu", l, (unsigned long long)stride, (unsigned long long)h->layer_stride);
    }
    h->off_final_norm = pad64();
    emit_f32("output_norm.weight", dim);
    h->file_size = pad64();
}

static void print_bytes(const uint8_t *p, uint64_t n) {
    putchar('"');
    for (uint64_t i = 0; i < n; i++) {
        if (p[i] == '\n') printf("\\n");
        else if (p[i] >= 0x20 && p[i] < 0x7F && p[i] != '"' && p[i] != '\\') putchar(p[i]);
        else printf("\\x%02X", p[i]);
    }
    putchar('"');
}

static void report(void) {
    header h;
    memcpy(&h, ob, sizeof h);
    const uint8_t *t = ob + h.off_tokenizer;
    uint64_t off[4];
    memcpy(off, t, sizeof off);
    const merge *ht = (const merge *)(t + off[3]);
    uint64_t used = 0, max_probe = 0, total_probe = 0;
    for (uint32_t s = 0; s < HT_SIZE; s++) {
        if (ht[s].rank == EMPTY) continue;
        uint64_t probe = ((s - (uint32_t)(ht[s].key * FIB_MULT >> (64 - HT_BITS))) & HT_MASK) + 1;
        used++;
        total_probe += probe;
        if (probe > max_probe) max_probe = probe;
    }
    printf("merge table: %llu of %u slots used, load %.3f, avg probe %.2f, max probe %llu\n", (unsigned long long)used,
           HT_SIZE, (double)used / HT_SIZE, used ? (double)total_probe / (double)used : 0.0, (unsigned long long)max_probe);
    const uint8_t probe_bytes[3] = {'a', ' ', '\n'};
    for (int i = 0; i < 3; i++) {
        uint32_t id;
        memcpy(&id, t + off[0] + probe_bytes[i] * 4, 4);
        printf("byte_to_tok[");
        print_bytes(&probe_bytes[i], 1);
        printf("] = %u\n", id);
    }
    const uint32_t ids[4] = {198, 271, 151644, 151667};
    for (int i = 0; i < 4; i++) {
        uint32_t range[2];
        if (ids[i] >= h.vocab_size) continue;
        memcpy(range, t + off[1] + (uint64_t)ids[i] * 4, 8);
        printf("token %u = ", ids[i]);
        print_bytes(t + off[2] + range[0], range[1] - range[0]);
        putchar('\n');
    }
    printf("header: dim %u, hidden %u, layers %u, heads %u, kv heads %u, head dim %u, vocab %u, flags %u\n", h.dim,
           h.hidden_dim, h.n_layers, h.n_heads, h.n_kv_heads, h.head_dim, h.vocab_size, h.flags);
    printf("offsets: tokenizer %llu, embed %llu, layers %llu, final norm %llu\n", (unsigned long long)h.off_tokenizer,
           (unsigned long long)h.off_embed, (unsigned long long)h.off_layers, (unsigned long long)h.off_final_norm);
    printf("layer stride: %llu B, equal for all %u layers\n", (unsigned long long)h.layer_stride, h.n_layers);
    printf("file size: %llu B\n", (unsigned long long)h.file_size);
}

int main(int argc, char **argv) {
    int verify_only = argc == 4 && !strcmp(argv[1], "--verify");
    if (argc != 3 + verify_only) die("usage: gguf2asmbin [--verify] model.gguf model.asmbin");
    const char *out_path = argv[2 + verify_only];
    uint64_t gsize;
    g = map(argv[1 + verify_only], &gsize);
    gend = g + gsize;
    parse();

    if (!eq(kv_str("general.architecture"), "qwen3")) die("architecture is not qwen3");
    for (uint64_t i = 0; i < n_ti; i++)
        if (eq(tis[i].name, "output.weight")) die("untied output.weight is not supported");
    header h = {
        .magic = {'A', 'S', 'M', 'L'},
        .version = 2,
        .dim = kv_u32("qwen3.embedding_length"),
        .hidden_dim = kv_u32("qwen3.feed_forward_length"),
        .n_layers = kv_u32("qwen3.block_count"),
        .n_heads = kv_u32("qwen3.attention.head_count"),
        .n_kv_heads = kv_u32("qwen3.attention.head_count_kv"),
        .head_dim = kv_u32("qwen3.attention.key_length"),
        .max_seq_len = MAX_SEQ_LEN,
        .rms_eps = kv_f32("qwen3.attention.layer_norm_rms_epsilon"),
        .rope_theta = kv_f32("qwen3.rope.freq_base"),
        .eos_1 = kv_u32("tokenizer.ggml.eos_token_id"),
        .eos_2 = kv_u32("tokenizer.ggml.padding_token_id"),
        .ht_mask = HT_MASK,
        .flags = 7,
    };
    uint64_t vocab = kv_array("tokenizer.ggml.tokens", 8);
    if (!vocab || vocab >= 1u << 24) die("vocabulary size %llu is not supported", (unsigned long long)vocab);
    h.vocab_size = (uint32_t)vocab;
    if (n_ti != 2 + 11ull * h.n_layers) die("%llu tensors, expected %llu", (unsigned long long)n_ti, 2 + 11ull * h.n_layers);
    uint64_t blob_size;
    uint8_t *blob = tokenizer(h.vocab_size, &blob_size);

    char tmp[4096];
    const char *check_path = out_path;
    if (!verify_only) {
        if ((size_t)snprintf(tmp, sizeof tmp, "%s.tmp", out_path) >= sizeof tmp) die("output path is too long");
        check_path = tmp;
        header zero = {0};
        if (!(out = fopen(tmp, "wb"))) die("cannot create %s", tmp);
        setvbuf(out, NULL, _IOFBF, 1 << 22);
        if (fwrite(&zero, 1, sizeof zero, out) != sizeof zero) die("write failed");
        walk(&h, blob, blob_size);
        if (fseek(out, 0, SEEK_SET) || fwrite(&h, 1, sizeof h, out) != sizeof h || fclose(out)) die("write failed");
    }

    header expected = h;
    ob = map(check_path, &osize);
    if (osize < sizeof h) die("%s is too short", check_path);
    vfy = 1;
    walk(&expected, blob, blob_size);
    bad += memcmp(ob, &expected, sizeof expected) != 0;
    bad += expected.file_size != osize;
    report();
    printf("verify: %llu Q8_0 rows dequantized bit-exact vs GGUF, %llu F32 vectors byte-exact, %llu mismatches\n",
           (unsigned long long)rows_checked, (unsigned long long)f32_checked, (unsigned long long)bad);
    if (bad) {
        if (!verify_only) unlink(tmp);
        die("verification of %s failed", check_path);
    }
    if (!verify_only && rename(tmp, out_path)) die("cannot rename %s to %s", tmp, out_path);
    printf("%s %s\n", verify_only ? "verified" : "wrote", out_path);
    return 0;
}
