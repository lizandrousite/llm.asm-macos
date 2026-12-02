#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float *read_f32(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) {
        fprintf(stderr, "logitcmp: cannot read %s\n", path);
        exit(2);
    }
    *n = ftell(f) / 4;
    rewind(f);
    float *p = malloc((size_t)*n * 4 + 1);
    if (!p || fread(p, 4, (size_t)*n, f) != (size_t)*n) {
        fprintf(stderr, "logitcmp: cannot read %s\n", path);
        exit(2);
    }
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: logitcmp a.f32 b.f32\n");
        return 2;
    }
    long na, nb, max_at = 0;
    float *a = read_f32(argv[1], &na), *b = read_f32(argv[2], &nb);
    if (na != nb || !na) {
        fprintf(stderr, "logitcmp: %ld and %ld values\n", na, nb);
        return 2;
    }
    double max = 0, sum = 0, dot = 0, aa = 0, bb = 0;
    for (long i = 0; i < na; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > max) max = d, max_at = i;
        sum += d;
        dot += (double)a[i] * b[i];
        aa += (double)a[i] * a[i];
        bb += (double)b[i] * b[i];
    }
    printf("values=%ld max_abs_diff=%.6g at=%ld mean_abs_diff=%.6g cosine=%.9f\n", na, max, max_at, sum / (double)na,
           dot / sqrt(aa * bb));
    return 0;
}
