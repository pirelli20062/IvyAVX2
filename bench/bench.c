/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Micro/macro kernels for avx2_to_avx1.
 *
 * The same source is built twice:
 *   bench_avx2 : -O3 -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mmovbe  (run under the client)
 *   bench_avx1 : -O3 -mavx                                      (native baseline)
 * Kernels are written with GCC vector extensions / plain C so that the
 * compiler chooses the instructions for each ISA level, as a real "native
 * AVX1 rebuild" would.
 *
 *   bench [kernel substring] [seconds per kernel]
 * prints: name, ns per element and a checksum of one more call (state
 * dependent, only meaningful for a fixed iteration count).
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef float v8f __attribute__((vector_size(32), aligned(4)));
typedef int32_t v8i __attribute__((vector_size(32), aligned(4)));

#define N 4096
static float fa[N], fb[N], fc[N];
static int8_t qa[N], qb[N];
static uint8_t ua[N], ub[N], uc[N];
static int32_t ia[N], ib[N], ic[N];
static uint64_t wa[N];

static double
now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* 1. f32 dot product with 4 accumulators (ggml_vec_dot_f32 shape) */
__attribute__((noinline)) static uint64_t
k_dot_f32(void)
{
    v8f s0 = { 0 }, s1 = { 0 }, s2 = { 0 }, s3 = { 0 };
    for (int i = 0; i < N; i += 32) {
        s0 += *(v8f *)(fa + i) * *(v8f *)(fb + i);
        s1 += *(v8f *)(fa + i + 8) * *(v8f *)(fb + i + 8);
        s2 += *(v8f *)(fa + i + 16) * *(v8f *)(fb + i + 16);
        s3 += *(v8f *)(fa + i + 24) * *(v8f *)(fb + i + 24);
    }
    s0 += s1 + s2 + s3;
    float r = 0;
    for (int i = 0; i < 8; i++)
        r += s0[i];
    return (uint64_t)(int64_t)r;
}

/* 2. saxpy: y = a*x + y (ggml_vec_mad_f32 shape) */
__attribute__((noinline)) static uint64_t
k_axpy_f32(void)
{
    const float a = 0.5f;
    for (int i = 0; i < N; i++)
        fc[i] = fa[i] * a + fc[i] * 0.25f;
    return (uint64_t)(int64_t)fc[17];
}

/* 3. int8 dot product (quantized matmul inner loop; the AVX2 build uses
 *    vpmovsxbw/vpmaddwd or vpmaddubsw chains) */
__attribute__((noinline)) static uint64_t
k_dot_i8(void)
{
    int32_t s = 0;
    for (int i = 0; i < N; i++)
        s += (int32_t)qa[i] * (int32_t)qb[i];
    return (uint64_t)(int64_t)s;
}

/* 4. sum of absolute differences + rounding average (video codec shapes) */
__attribute__((noinline)) static uint64_t
k_sad_avg_u8(void)
{
    uint32_t s = 0;
    for (int i = 0; i < N; i++) {
        s += (uint32_t)abs((int)ua[i] - (int)ub[i]);
        uc[i] = (uint8_t)((ua[i] + ub[i] + 1) >> 1);
    }
    return s + uc[5];
}

/* 5. 32-bit integer mix: add/mul/min/compare/select */
__attribute__((noinline)) static uint64_t
k_int32_mix(void)
{
    for (int i = 0; i < N; i++) {
        int32_t t = ia[i] * 3 + ib[i];
        ic[i] = t > ib[i] ? t - ia[i] : (t ^ ib[i]);
    }
    return (uint32_t)ic[100];
}

/* 6. per-element variable shifts */
__attribute__((noinline)) static uint64_t
k_var_shift(void)
{
    for (int i = 0; i < N; i++)
        ic[i] = (ia[i] << (ib[i] & 31)) ^ (int32_t)((uint32_t)ia[i] >> (ib[i] & 15));
    return (uint32_t)ic[200];
}

/* 7. scalar bit manipulation (zstd/hash-like): shifts by variable counts,
 *    masks, leading/trailing zero counts */
__attribute__((noinline)) static uint64_t
k_bits_scalar(void)
{
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < N; i++) {
        uint64_t v = wa[i];
        unsigned n = (unsigned)(v & 63);
        h ^= (v << n) | (v >> ((64 - n) & 63));
        h += v & ((1ULL << (n & 31)) - 1);
        h ^= (uint64_t)__builtin_ctzll(v | 0x8000000000000000ULL) +
            (uint64_t)__builtin_clzll(v | 1);
        h = (h & ~v) + (h >> 7);
    }
    return h;
}

/* 8. bignum limb multiply-accumulate (crypto shape: MULX in the AVX2 build) */
static uint64_t wr[N];
__attribute__((noinline)) static uint64_t
k_mul128(void)
{
    uint64_t carry = 0;
    const uint64_t m = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < N; i++) {
        unsigned __int128 t = (unsigned __int128)wa[i] * m + wr[i] + carry;
        wr[i] = (uint64_t)t;
        carry = (uint64_t)(t >> 64);
    }
    return carry ^ wr[7];
}

/* 9. llama.cpp/ggml q4_0 x q8_0 block dot product, written with the same
 *    intrinsics as ggml-cpu (bytes_from_nibbles_32, mul_sum_i8_pairs_float,
 *    fmadd), in a portable form: GCC chooses AVX2 or AVX1 code. */
#define QK 32
struct blk_q4 { float d; uint8_t qs[QK / 2]; };
struct blk_q8 { float d; int8_t qs[QK]; };
#define NB (N / QK)
static struct blk_q4 q4[NB];
static struct blk_q8 q8[NB];
#include <immintrin.h>
/* The AVX2 branch mirrors ggml-cpu's ggml_vec_dot_q4_0_q8_0 (AVX2 path), the
 * #else branch mirrors its AVX (Sandy/Ivy Bridge) path. */
__attribute__((noinline)) static uint64_t
k_q4dot(void)
{
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < NB; b++) {
        const __m256 d = _mm256_set1_ps(q4[b].d * q8[b].d);
#ifdef __AVX2__
        const __m128i tmp = _mm_loadu_si128((const __m128i *)q4[b].qs);
        __m256i qx = _mm256_and_si256(_mm256_set1_epi8(0x0F),
                                      _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp));
        qx = _mm256_sub_epi8(qx, _mm256_set1_epi8(8));
        const __m256i qy = _mm256_loadu_si256((const __m256i *)q8[b].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        const __m256i sy = _mm256_sign_epi8(qy, qx);
        const __m256i dot = _mm256_maddubs_epi16(ax, sy);
        const __m256 q = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), dot));
        acc = _mm256_fmadd_ps(d, q, acc);
#else
        const __m128i lowMask = _mm_set1_epi8(0x0F), off = _mm_set1_epi8(8),
                      ones = _mm_set1_epi16(1);
        const __m128i tmp = _mm_loadu_si128((const __m128i *)q4[b].qs);
        __m128i bx0 = _mm_sub_epi8(_mm_and_si128(lowMask, tmp), off);
        __m128i bx1 = _mm_sub_epi8(_mm_and_si128(lowMask, _mm_srli_epi64(tmp, 4)), off);
        __m128i by0 = _mm_loadu_si128((const __m128i *)q8[b].qs);
        __m128i by1 = _mm_loadu_si128((const __m128i *)(q8[b].qs + 16));
        __m128i i0 = _mm_madd_epi16(ones, _mm_maddubs_epi16(_mm_sign_epi8(bx0, bx0),
                                                            _mm_sign_epi8(by0, bx0)));
        __m128i i1 = _mm_madd_epi16(ones, _mm_maddubs_epi16(_mm_sign_epi8(bx1, bx1),
                                                            _mm_sign_epi8(by1, bx1)));
        const __m256 q = _mm256_cvtepi32_ps(_mm256_set_m128i(i1, i0));
        acc = _mm256_add_ps(_mm256_mul_ps(d, q), acc);
#endif
    }
    float out[8];
    _mm256_storeu_ps(out, acc);
    float r = 0;
    for (int i = 0; i < 8; i++)
        r += out[i];
    return (uint64_t)(int64_t)(r * 1000.0f);
}

struct kern {
    const char *name;
    uint64_t (*fn)(void);
};
static const struct kern kerns[] = {
    { "dot_f32", k_dot_f32 },     { "axpy_f32", k_axpy_f32 },   { "dot_i8", k_dot_i8 },
    { "sad_avg_u8", k_sad_avg_u8 }, { "int32_mix", k_int32_mix }, { "var_shift", k_var_shift },
    { "bits_scalar", k_bits_scalar }, { "mul128", k_mul128 },     { "q4dot", k_q4dot },
};

int
main(int argc, char **argv)
{
    const char *filter = argc > 1 ? argv[1] : "";
    double secs = argc > 2 ? atof(argv[2]) : 0.3;
    uint64_t s = 42;
    for (int i = 0; i < N; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        fa[i] = (float)((int)(s >> 40) % 64) * 0.125f;
        fb[i] = (float)((int)(s >> 20) % 32) * 0.25f;
        fc[i] = 0.0f;
        qa[i] = (int8_t)(s >> 33);
        qb[i] = (int8_t)(s >> 17);
        ua[i] = (uint8_t)(s >> 9);
        ub[i] = (uint8_t)(s >> 25);
        ia[i] = (int32_t)(s >> 13);
        ib[i] = (int32_t)(s >> 29);
        wa[i] = s ^ (s >> 31);
    }
    for (int b = 0; b < NB; b++) {
        q4[b].d = 0.01f * (float)(b % 7 + 1);
        q8[b].d = 0.02f * (float)(b % 5 + 1);
        for (int j = 0; j < QK; j++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            if (j < QK / 2)
                q4[b].qs[j] = (uint8_t)(s >> 56);
            q8[b].qs[j] = (int8_t)(s >> 40);
        }
    }
    for (size_t k = 0; k < sizeof(kerns) / sizeof(kerns[0]); k++) {
        if (strstr(kerns[k].name, filter) == NULL)
            continue;
        uint64_t sum = 0;
        long iters = 0;
        kerns[k].fn(); /* warm up: translation happens here */
        double t0 = now(), t1;
        do {
            for (int r = 0; r < 64; r++)
                sum += kerns[k].fn();
            iters += 64;
            t1 = now();
        } while (t1 - t0 < secs);
        printf("%-12s %8.3f ns/elem  (checksum %016lx)\n", kerns[k].name,
               (t1 - t0) * 1e9 / ((double)iters * N), (unsigned long)kerns[k].fn());
        (void)sum;
    }
    return 0;
}
