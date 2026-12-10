/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Multi-threaded workload that stresses what a binary translator pays for in
 * C++-style code: returns, indirect calls through many distinct targets
 * (virtual-call style), qsort comparators, recursion.  Every thread works on
 * its own data.
 *
 * Usage: mtbench <threads> <rounds>   prints wall ms.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t (*op_fn)(uint64_t);

/* 256 distinct small functions = 256 indirect-branch targets */
#define F(n)                                                                         \
    static __attribute__((noinline)) uint64_t f##n(uint64_t x)                       \
    {                                                                                \
        return (x * (2 * n + 1)) ^ (x >> ((n % 13) + 1));                            \
    }
#define F8(a) F(a##0) F(a##1) F(a##2) F(a##3) F(a##4) F(a##5) F(a##6) F(a##7)
#define F64(a) F8(a##0) F8(a##1) F8(a##2) F8(a##3) F8(a##4) F8(a##5) F8(a##6) F8(a##7)
F64(1) F64(2) F64(3) F64(4)
#define R(n) f##n,
#define R8(a) R(a##0) R(a##1) R(a##2) R(a##3) R(a##4) R(a##5) R(a##6) R(a##7)
#define R64(a) R8(a##0) R8(a##1) R8(a##2) R8(a##3) R8(a##4) R8(a##5) R8(a##6) R8(a##7)
static const op_fn ops[256] = { R64(1) R64(2) R64(3) R64(4) };

static __attribute__((noinline)) uint64_t
fib(int n)
{
    return n < 2 ? (uint64_t)n : fib(n - 1) + fib(n - 2);
}

static int
cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

typedef struct {
    int rounds;
    uint64_t out;
} job_t;

static job_t jobs[256];

static void *
worker(void *arg)
{
    job_t *j = (job_t *)arg;
    uint64_t s = 0x1234567 + (uint64_t)(j - jobs), acc = 0;
    enum { N = 100000 };
    uint32_t *v = malloc(N * sizeof(uint32_t));
    const char *ph = getenv("PHASE");
    int pv = !ph || strchr(ph, 'v'), pf = !ph || strchr(ph, 'f'), ps = !ph || strchr(ph, 's');
    for (int r = 0; r < j->rounds; r++) {
        /* virtual-call style dispatch over 256 targets */
        for (int i = 0; pv && i < 2000000; i++) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            acc += ops[s & 255](acc + i);
        }
        /* recursion: calls and returns */
        if (pf)
            acc += fib(25);
        /* comparator calls */
        for (int i = 0; ps && i < N; i++) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v[i] = (uint32_t)s;
        }
        if (ps)
            qsort(v, N, sizeof(uint32_t), cmp_u32);
        acc += v[N / 2];
    }
    free(v);
    j->out = acc;
    return NULL;
}

int
main(int argc, char **argv)
{
    int nt = argc > 1 ? atoi(argv[1]) : 2;
    int rounds = argc > 2 ? atoi(argv[2]) : 3;
    pthread_t th[256];
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < nt; i++) {
        jobs[i].rounds = rounds;
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    uint64_t x = 0;
    for (int i = 0; i < nt; i++) {
        pthread_join(th[i], NULL);
        x ^= jobs[i].out;
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("%.1f\n", (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6);
    fprintf(stderr, "%llx\n", (unsigned long long)x);
    return 0;
}
