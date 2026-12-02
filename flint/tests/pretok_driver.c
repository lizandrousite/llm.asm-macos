#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

long pretok_split(const uint8_t *text, long nbytes, uint32_t *ends, long max_pieces);

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: pretok_driver <file>\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(n + 1);
    uint32_t *ends = malloc((n + 1) * sizeof *ends);
    if (!buf || !ends || fread(buf, 1, n, f) != (size_t)n) {
        fprintf(stderr, "error: cannot read %s\n", argv[1]);
        return 1;
    }
    fclose(f);
    long k = pretok_split(buf, n, ends, n + 1);
    if (k < 0 || (k > 0 && pretok_split(buf, n, ends, k - 1) != -1)) {
        fprintf(stderr, "error: max_pieces check failed\n");
        return 1;
    }
    for (long i = 0; i < k; i++) printf(i ? ",%u" : "%u", ends[i]);
    printf("\n");
    return 0;
}
