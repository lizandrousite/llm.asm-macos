#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>

#define BUF_BYTES (1ULL << 30)
#define CHUNK_BYTES (1ULL << 20)
#define RUNS 3
#define RUN_BYTES (32ULL << 30)
#define FILL_WORD 0x0101010101010101ULL

struct job {
    const uint64_t *base;
    size_t bytes;
    uint64_t done;
    uint64_t sum;
};

static atomic_int ready, go, nthreads;

static uint64_t stream(const uint64_t *p, size_t bytes) {
    uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t i = 0; i < bytes / 8; i += 16) {
        a0 = vaddq_u64(a0, vld1q_u64(p + i));
        a1 = vaddq_u64(a1, vld1q_u64(p + i + 2));
        a2 = vaddq_u64(a2, vld1q_u64(p + i + 4));
        a3 = vaddq_u64(a3, vld1q_u64(p + i + 6));
        a4 = vaddq_u64(a4, vld1q_u64(p + i + 8));
        a5 = vaddq_u64(a5, vld1q_u64(p + i + 10));
        a6 = vaddq_u64(a6, vld1q_u64(p + i + 12));
        a7 = vaddq_u64(a7, vld1q_u64(p + i + 14));
    }
    a0 = vaddq_u64(vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3)),
                   vaddq_u64(vaddq_u64(a4, a5), vaddq_u64(a6, a7)));
    return vgetq_lane_u64(a0, 0) + vgetq_lane_u64(a0, 1);
}

static void *worker(void *arg) {
    struct job *j = arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    atomic_fetch_add(&ready, 1);
    while (!atomic_load(&go)) {
    }
    size_t off = 0;
    uint64_t done = 0, sum = 0;
    for (uint64_t todo = RUN_BYTES / (uint64_t)atomic_load(&nthreads); done < todo;) {
        sum += stream(j->base + off / 8, CHUNK_BYTES);
        done += CHUNK_BYTES;
        off += CHUNK_BYTES;
        if (off == j->bytes) off = 0;
    }
    j->done = done;
    j->sum = sum;
    return NULL;
}

static double run(const uint64_t *buf, int n) {
    pthread_t th[n];
    struct job jobs[n];
    size_t slice = BUF_BYTES / n / CHUNK_BYTES * CHUNK_BYTES;
    atomic_store(&ready, 0);
    atomic_store(&go, 0);
    atomic_store(&nthreads, n);
    for (int i = 0; i < n; i++) {
        jobs[i] = (struct job){buf + i * slice / 8, slice, 0, 0};
        if (pthread_create(&th[i], NULL, worker, &jobs[i])) {
            perror("pthread_create");
            exit(1);
        }
    }
    while (atomic_load(&ready) != n) {
    }
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    atomic_store(&go, 1);
    uint64_t total = 0;
    for (int i = 0; i < n; i++) {
        pthread_join(th[i], NULL);
        if (jobs[i].sum != jobs[i].done / 8 * FILL_WORD) {
            fprintf(stderr, "checksum mismatch in thread %d of %d\n", i, n);
            exit(1);
        }
        total += jobs[i].done;
    }
    uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    return (double)total / (double)(t1 - t0);
}

static int sysctl_int(const char *name) {
    int v = 0;
    size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, NULL, 0)) {
        perror(name);
        exit(1);
    }
    return v;
}

static uint64_t cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

int main(void) {
    char brand[128] = "";
    size_t len = sizeof brand;
    sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0);
    int pcores = sysctl_int("hw.perflevel0.physicalcpu");
    int ecores = sysctl_int("hw.perflevel1.physicalcpu");
    uint64_t frq;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frq));
    uint64_t step = UINT64_MAX;
    for (int i = 0; i < 1000000; i++) {
        uint64_t a = cntvct(), b = cntvct();
        if (b != a && b - a < step) step = b - a;
    }
    printf("cpu: %s\n", brand);
    printf("hw.perflevel0.physicalcpu: %d\n", pcores);
    printf("hw.perflevel1.physicalcpu: %d\n", ecores);
    printf("cntfrq_el0: %llu Hz\n", frq);
    printf("cntvct_el0 smallest step: %llu ticks = %.2f ns\n", step, (double)step * 1e9 / (double)frq);

    uint64_t *buf = mmap(NULL, BUF_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (buf == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    memset(buf, 1, BUF_BYTES);
    printf("buffer: %llu bytes, %d runs of %llu bytes read per thread count, best run shown, 1 GB = 1e9 bytes\n",
           BUF_BYTES, RUNS, RUN_BYTES);

    double peak = 0;
    int peak_n = 0;
    for (int n = 1; n <= pcores + ecores; n++) {
        double best = 0;
        for (int r = 0; r < RUNS; r++) {
            double v = run(buf, n);
            if (v > best) best = v;
        }
        printf("threads %2d: %7.2f GB/s\n", n, best);
        fflush(stdout);
        if (best > peak) {
            peak = best;
            peak_n = n;
        }
    }
    printf("peak: %.2f GB/s at %d threads\n", peak, peak_n);
    return 0;
}
