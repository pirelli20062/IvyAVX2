/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Multithreading / signal / fork stress test.
 *
 *  - 32 (argv[1]) threads are released by a barrier and execute the same
 *    AVX2/FMA/BMI kernel for the first time simultaneously (concurrent
 *    block translation, per-thread spill slots and slow-path areas);
 *  - a 2 kHz SIGPROF timer interrupts the kernels; the handler itself runs
 *    AVX2 code (clobbering ymm registers and exercising signal-frame state
 *    save/restore around spilled temporaries);
 *  - a forked child repeats the computation.
 * Prints one checksum line per run; all lines must be identical and equal
 * to the native output.  Integer + exactly representable FP only, so the
 * result does not depend on -fma_mode.
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

static pthread_barrier_t barrier;
static volatile long g_signals;

__attribute__((noinline, target("avx2,fma,bmi,bmi2,lzcnt")))
static uint64_t
kernel(uint64_t seed, int rounds)
{
    __m256i acc = _mm256_set1_epi64x((long long)seed);
    __m256i idx = _mm256_setr_epi32(7, 3, 5, 1, 6, 2, 4, 0);
    __m256 facc = _mm256_set1_ps(1.0f);
    uint64_t g = seed | 1;
    for (int i = 0; i < rounds; i++) {
        __m256i v = _mm256_set1_epi32(i * 2654435761u);
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, _mm256_srli_epi32(acc, 3)));
        acc = _mm256_permutevar8x32_epi32(acc, idx);
        acc = _mm256_xor_si256(acc, _mm256_sllv_epi32(v, _mm256_and_si256(acc, _mm256_set1_epi32(31))));
        acc = _mm256_shuffle_epi8(acc, _mm256_add_epi8(v, _mm256_set1_epi8(1)));
        acc = _mm256_permute4x64_epi64(acc, 0x93);
        acc = _mm256_sub_epi64(acc, _mm256_cmpgt_epi32(acc, v));
        /* small integers in float: every product/sum is exact */
        __m256 f = _mm256_cvtepi32_ps(_mm256_and_si256(acc, _mm256_set1_epi32(0xff)));
        facc = _mm256_fmadd_ps(f, _mm256_set1_ps(3.0f), _mm256_set1_ps((float)(i & 7)));
        acc = _mm256_add_epi32(acc, _mm256_cvttps_epi32(facc));
        g = _pext_u64(g * 0x9e3779b97f4a7c15ULL, 0x0f0f0f0f0f0f0f0fULL) ^
            _pdep_u64(g, 0xaaaaaaaa55555555ULL) ^ _bzhi_u64(g, (unsigned)(i & 63)) ^
            _lzcnt_u64(g | 1) ^ _tzcnt_u64(g | 0x100) ^ _blsr_u64(g) ^
            (uint64_t)_mm256_movemask_epi8(acc);
        g = _andn_u64(g >> 7, g) + ((g >> 13) | (g << 51));
    }
    uint64_t out[4];
    _mm256_storeu_si256((__m256i *)out, acc);
    return out[0] ^ out[1] ^ out[2] ^ out[3] ^ g;
}

__attribute__((target("avx2")))
static void
on_prof(int sig)
{
    (void)sig;
    /* deliberately dirty every ymm register class the kernels use */
    volatile __m256i x = _mm256_set1_epi32((int)g_signals);
    __m256i y = _mm256_add_epi32(x, _mm256_permute4x64_epi64(x, 0x1b));
    volatile __m256i z = _mm256_shuffle_epi8(y, y);
    (void)z;
    __sync_fetch_and_add(&g_signals, 1);
}

static void *
worker(void *arg)
{
    uint64_t *res = (uint64_t *)arg;
    pthread_barrier_wait(&barrier);
    *res = kernel(0x123456789abcdefULL, 60000);
    return NULL;
}

int
main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 32;
    pthread_t *th = calloc((size_t)n, sizeof(*th));
    uint64_t *res = calloc((size_t)n, sizeof(*res));
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_prof;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGPROF, &sa, NULL);
    struct itimerval it = { { 0, 500 }, { 0, 500 } };
    setitimer(ITIMER_PROF, &it, NULL);

    pthread_barrier_init(&barrier, NULL, (unsigned)n);
    for (int i = 0; i < n; i++)
        pthread_create(&th[i], NULL, worker, &res[i]);
    int bad = 0;
    for (int i = 0; i < n; i++) {
        pthread_join(th[i], NULL);
        if (res[i] != res[0])
            bad++;
    }
    printf("threads=%d checksum=%016lx mismatching=%d\n", n, (unsigned long)res[0], bad);
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        printf("child checksum=%016lx\n", (unsigned long)kernel(0x123456789abcdefULL, 60000));
        fflush(stdout);
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    memset(&it, 0, sizeof(it));
    setitimer(ITIMER_PROF, &it, NULL);
    printf("child exit=%d signals_seen=%s\n", WEXITSTATUS(status), g_signals > 0 ? "yes" : "no");
    return bad != 0;
}
