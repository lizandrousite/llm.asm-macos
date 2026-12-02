#include <stdio.h>
#include <stdlib.h>

#include "../src/defs.h"

int model_load(const char *dir, long ctx_tokens, long threads);
int pool_init(long threads);
int tok_load(const char *dir, long vocab);
void serve_main(void);
int model_gpu_init(void);

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model dir> [threads] [ctx]\n", argv[0]);
        return 1;
    }
    long threads = argc > 2 ? atol(argv[2]) : 10;
    long ctx = argc > 3 ? atol(argv[3]) : 8192;
    if (model_load(argv[1], ctx, threads) || pool_init(threads) || tok_load(argv[1], VOCAB)) {
        fprintf(stderr, "error: init failed\n");
        return 1;
    }
    model_gpu_init();
    serve_main();
    return 0;
}
