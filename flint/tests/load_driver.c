#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../src/defs.h"

extern unsigned char g_ctx[];
int model_load(const char *dir, long ctx_tokens, long threads);

static float bf16(uint16_t v)
{
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static const void *ctx_ptr(long offset)
{
    const void *p;
    memcpy(&p, g_ctx + offset, sizeof p);
    return p;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s model_dir\n", argv[0]);
        return 1;
    }
    if (model_load(argv[1], 4096, 4))
        return 1;
    long tensors;
    memcpy(&tensors, g_ctx + CTX_TENSORS, sizeof tensors);
    printf("tensors %ld\n", tensors);

    const uint8_t *w = (const uint8_t *)ctx_ptr(CTX_EMB_W) + (size_t)TOK_ASSISTANT * DIM;
    const uint16_t *s = (const uint16_t *)ctx_ptr(CTX_EMB_S) + (size_t)TOK_ASSISTANT * (DIM / GROUP);
    const uint16_t *b = (const uint16_t *)ctx_ptr(CTX_EMB_B) + (size_t)TOK_ASSISTANT * (DIM / GROUP);
    float ref[4];
    FILE *f = fopen("tests/fixtures/layers/02-emb.x", "rb");
    if (!f || fread(ref, sizeof ref[0], 4, f) != 4) {
        fprintf(stderr, "error: cannot read tests/fixtures/layers/02-emb.x\n");
        return 1;
    }
    fclose(f);
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        float v = w[i] * bf16(s[i / GROUP]) + bf16(b[i / GROUP]);
        printf("%d %.6g %.6g\n", i, v, ref[i]);
        if (fabsf(v - ref[i]) > 1e-2f * fabsf(ref[i]) + 1e-6f)
            ok = 0;
    }
    puts(ok ? "embed ok" : "embed MISMATCH");
    return !ok;
}
