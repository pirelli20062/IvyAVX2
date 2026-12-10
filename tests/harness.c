/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Test harness: runs every generated instruction test on deterministic
 * pseudo-random and edge-case inputs and prints one hash per (test, vector).
 *
 *   harness [--filter SUBSTR] [--exclude SUBSTR] [--vectors N] [--canon] [--dump NAME VEC]
 *           [--mxcsr HEX] [--list]
 *
 * Run it natively on AVX2 hardware or under `sde64 -hsw` for the reference
 * and under the avx2_to_avx1 client for the result; outputs must be equal.
 * --canon replaces every NaN lane of FMA tests with one canonical NaN, used
 * when comparing "-fma_mode fast" with the mul+add reference binary.
 */
#define _GNU_SOURCE
#include "harness.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint8_t a2a_membuf[64] __attribute__((aligned(64)));
__thread uint8_t a2a_tlsbuf[64] __attribute__((aligned(64)));

static uint64_t rng_s;
static uint64_t
rnd(void)
{
    /* splitmix64 */
    uint64_t z = (rng_s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static const uint32_t f32_special[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
    0x7fc00000, 0xffc01234, 0x7f812345, 0x00000001, 0x80000001, 0x007fffff,
    0x00800000, 0x7f7fffff, 0xff7fffff, 0x3f800001, 0x3f7fffff, 0x40490fdb,
    0x33800000, 0x4b800000, 0x00400000, 0x5f000000, 0x1e3ce508, 0x3effffff
};
static const uint64_t f64_special[] = {
    0x0000000000000000ULL, 0x8000000000000000ULL, 0x3ff0000000000000ULL,
    0xbff0000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
    0x7ff8000000000000ULL, 0xfff8000000001234ULL, 0x7ff0000000012345ULL,
    0x0000000000000001ULL, 0x8000000000000001ULL, 0x000fffffffffffffULL,
    0x0010000000000000ULL, 0x7fefffffffffffffULL, 0xffefffffffffffffULL,
    0x3ff0000000000001ULL, 0x3fefffffffffffffULL, 0x400921fb54442d18ULL,
    0x3ca0000000000000ULL, 0x4330000000000000ULL, 0x0008000000000000ULL,
    0x5fe0000000000000ULL, 0x1ff0000000000000ULL, 0x3fdfffffffffffffULL
};
static const uint64_t int_special[] = {
    0, ~0ULL, 0x8000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000080000000ULL,
    0x000000007fffffffULL, 0x00000000ffffffffULL, 0xffffffff00000000ULL, 1, 2,
    0x8000800080008000ULL, 0x7fff7fff7fff7fffULL, 0x8080808080808080ULL,
    0x7f7f7f7f7f7f7f7fULL, 0x0001000100010001ULL, 0xff00ff00ff00ff00ULL,
    0x0000000100000000ULL, 0x8000000000000001ULL, 0x00000000000000ffULL, 64, 63, 32, 31
};
#define NELEM(a) (sizeof(a) / sizeof((a)[0]))

static float
rand_f32(int mode)
{
    uint32_t b;
    float f;
    if (mode == 0) {
        b = (uint32_t)rnd();
    } else if (mode == 1) {
        b = f32_special[rnd() % NELEM(f32_special)];
    } else {
        /* moderate magnitudes: exercises rounding rather than overflow */
        b = ((uint32_t)rnd() & 0x807fffff) | ((uint32_t)(118 + rnd() % 20) << 23);
    }
    memcpy(&f, &b, 4);
    return f;
}

static double
rand_f64(int mode)
{
    uint64_t b;
    double d;
    if (mode == 0) {
        b = rnd();
    } else if (mode == 1) {
        b = f64_special[rnd() % NELEM(f64_special)];
    } else {
        b = (rnd() & 0x800fffffffffffffULL) | ((uint64_t)(1014 + rnd() % 20) << 52);
    }
    memcpy(&d, &b, 8);
    return d;
}

static void
fill_inputs(struct state *st, const struct test_entry *t, int vec)
{
    int mode = vec % 4;
    for (int r = 0; r < 16; r++) {
        for (int q = 0; q < 4; q++) {
            uint64_t v;
            switch (t->kind) {
            case 'f': {
                float a = rand_f32(mode == 3 ? (int)(rnd() % 3) : mode);
                float b = rand_f32(mode == 3 ? (int)(rnd() % 3) : mode);
                uint32_t x, y;
                memcpy(&x, &a, 4);
                memcpy(&y, &b, 4);
                v = x | ((uint64_t)y << 32);
                break;
            }
            case 'd': {
                double a = rand_f64(mode == 3 ? (int)(rnd() % 3) : mode);
                memcpy(&v, &a, 8);
                break;
            }
            case 's':
                /* shift counts / permutation indices: mostly small values */
                if (mode == 0)
                    v = (rnd() % 40) | ((rnd() % 40) << 32);
                else if (mode == 1)
                    v = (rnd() % 70) | ((rnd() % 9) << 32);
                else if (mode == 2)
                    v = int_special[rnd() % NELEM(int_special)];
                else
                    v = rnd();
                break;
            default:
                if (mode == 1)
                    v = int_special[rnd() % NELEM(int_special)];
                else if (mode == 2)
                    v = (rnd() & 0x00ff00ff00ff00ffULL) | ((rnd() & 1) ? 0x8000000000000000ULL : 0);
                else
                    v = rnd();
                break;
            }
            memcpy(&st->ymm[r][q * 8], &v, 8);
        }
    }
    if (t->kind == 'g' || t->kind == 'G') {
        /* gather index register (ymm1 unless fix_reg == -2 names another
         * one in fix_val): in-bounds indices 0..7 */
        int ir = t->fix_reg == -2 ? t->fix_val : 1;
        for (int i = 0; i < 8; i++) {
            if (t->kind == 'g') {
                uint32_t idx = (uint32_t)(rnd() % 8);
                memcpy(&st->ymm[ir][i * 4], &idx, 4);
            } else if (i < 4) {
                uint64_t idx = rnd() % 8;
                memcpy(&st->ymm[ir][i * 8], &idx, 8);
            }
        }
    }
    for (int r = 0; r < 16; r++) {
        uint64_t v;
        int m = (t->kind == 'b' || t->kind == 'z') ? (int)(rnd() % 6) : (int)(rnd() % 4);
        switch (m) {
        case 0: v = rnd(); break;
        case 1: v = int_special[rnd() % NELEM(int_special)]; break;
        case 2: v = 1ULL << (rnd() % 64); break;
        case 3: v = rnd() & rnd() & rnd(); break;
        case 4: v = rnd() % 70 | ((rnd() % 70) << 8); break; /* bextr/bzhi controls */
        default: v = (rnd() % 3) ? rnd() % 130 : 0; break;
        }
        st->gpr[r] = v;
    }
    if (t->fix_reg >= 0)
        st->gpr[t->fix_reg] = (uint64_t)t->fix_val;
    st->rflags = (rnd() & 0x8d5) | 0x202;
    for (int i = 0; i < 64; i += 8) {
        uint64_t v;
        if (t->kind == 'f') {
            float a = rand_f32(mode == 3 ? (int)(rnd() % 3) : mode), b = rand_f32(mode);
            uint32_t x, y;
            memcpy(&x, &a, 4);
            memcpy(&y, &b, 4);
            v = x | ((uint64_t)y << 32);
        } else if (t->kind == 'd') {
            double a = rand_f64(mode == 3 ? (int)(rnd() % 3) : mode);
            memcpy(&v, &a, 8);
        } else if (t->kind == 's' && mode < 2) {
            v = (rnd() % 40) | ((rnd() % 70) << 32);
        } else if (mode == 1) {
            v = int_special[rnd() % NELEM(int_special)];
        } else {
            v = rnd();
        }
        memcpy(&st->mem[i], &v, 8);
    }
}

static void
canon_nans(struct state *st, char kind)
{
    for (int r = 0; r < 16; r++) {
        if (kind == 'f') {
            for (int i = 0; i < 8; i++) {
                uint32_t b;
                memcpy(&b, &st->ymm[r][i * 4], 4);
                if ((b & 0x7f800000) == 0x7f800000 && (b & 0x007fffff) != 0) {
                    b = 0x7fc00000;
                    memcpy(&st->ymm[r][i * 4], &b, 4);
                }
            }
        } else if (kind == 'd') {
            for (int i = 0; i < 4; i++) {
                uint64_t b;
                memcpy(&b, &st->ymm[r][i * 8], 8);
                if ((b & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
                    (b & 0x000fffffffffffffULL) != 0) {
                    b = 0x7ff8000000000000ULL;
                    memcpy(&st->ymm[r][i * 8], &b, 8);
                }
            }
        }
    }
}

static uint64_t
hash_state(const struct state *st, uint32_t flag_mask)
{
    uint64_t h = 0xcbf29ce484222325ULL;
#define MIX(p, n)                                         \
    for (size_t k_ = 0; k_ < (n); k_++)                   \
        h = (h ^ ((const uint8_t *)(p))[k_]) * 0x100000001b3ULL
    MIX(st->ymm, sizeof(st->ymm));
    for (int r = 0; r < 14; r++) {
        if (r != 4) /* rsp */
            MIX(&st->gpr[r], 8);
    }
    uint64_t fl = st->rflags & flag_mask;
    MIX(&fl, 8);
    MIX(st->mem, sizeof(st->mem));
    return h;
}

static void
dump_state(const char *title, const struct state *st, uint32_t flag_mask)
{
    static const char *const gn[16] = { "rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                        "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                        "r12", "r13", "r14", "r15" };
    printf("  %s\n", title);
    for (int r = 0; r < 16; r++) {
        printf("    ymm%-2d", r);
        for (int q = 3; q >= 0; q--) {
            uint64_t v;
            memcpy(&v, &st->ymm[r][q * 8], 8);
            printf(" %016lx", (unsigned long)v);
        }
        printf("\n");
    }
    for (int r = 0; r < 14; r++) {
        if (r != 4)
            printf("    %-3s %016lx\n", gn[r], (unsigned long)st->gpr[r]);
    }
    printf("    flags %04lx (mask %04x)\n", (unsigned long)(st->rflags & flag_mask), flag_mask);
    printf("    mem  ");
    for (int i = 0; i < 64; i++)
        printf("%02x%s", st->mem[i], (i % 8) == 7 ? " " : "");
    printf("\n");
}

static void
run_one(const struct test_entry *t, struct state *st, int canon)
{
    memcpy(a2a_membuf, st->mem, 64);
    memcpy(a2a_tlsbuf, st->mem, 64);
    t->fn(st);
    if (t->memvar == 1)
        memcpy(st->mem, a2a_membuf, 64);
    else if (t->memvar == 2)
        memcpy(st->mem, a2a_tlsbuf, 64);
    if (canon)
        canon_nans(st, t->kind);
}

int
main(int argc, char **argv)
{
    const char *filter = NULL, *exclude = NULL, *dump = NULL;
    int vectors = 24, canon = 0, dump_vec = -1, list = 0;
    long mxcsr = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--filter") && i + 1 < argc)
            filter = argv[++i];
        else if (!strcmp(argv[i], "--exclude") && i + 1 < argc)
            exclude = argv[++i];
        else if (!strcmp(argv[i], "--vectors") && i + 1 < argc)
            vectors = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--canon"))
            canon = 1;
        else if (!strcmp(argv[i], "--list"))
            list = 1;
        else if (!strcmp(argv[i], "--mxcsr") && i + 1 < argc)
            mxcsr = strtol(argv[++i], NULL, 16);
        else if (!strcmp(argv[i], "--dump") && i + 2 < argc) {
            dump = argv[++i];
            dump_vec = atoi(argv[++i]);
        } else {
            fprintf(stderr, "bad argument %s\n", argv[i]);
            return 2;
        }
    }
    static struct state st __attribute__((aligned(64)));
    for (int ti = 0; ti < a2a_num_tests; ti++) {
        const struct test_entry *t = &a2a_tests[ti];
        if (list) {
            puts(t->name);
            continue;
        }
        if (dump != NULL ? strcmp(t->name, dump) != 0
                         : ((filter != NULL && strstr(t->name, filter) == NULL) ||
                            (exclude != NULL && strstr(t->name, exclude) != NULL)))
            continue;
        for (int v = 0; v < vectors; v++) {
            if (dump != NULL && v != dump_vec)
                continue;
            /* seed depends on the name without the ".D" suffix so that both
             * liveness variants see identical inputs */
            uint64_t s = 0x1234567 + (uint64_t)v * 7919;
            for (const char *p = t->name; *p && *p != '.'; p++)
                s = s * 131 + (uint8_t)*p;
            rng_s = s;
            fill_inputs(&st, t, v);
            if (dump != NULL)
                dump_state("input", &st, 0x8d5);
            if (mxcsr >= 0)
                __builtin_ia32_ldmxcsr((unsigned)mxcsr);
            run_one(t, &st, canon);
            if (mxcsr >= 0)
                __builtin_ia32_ldmxcsr(0x1f80);
            if (dump != NULL)
                dump_state("output", &st, t->flag_mask);
            else
                printf("%s %d %016lx\n", t->name, v,
                       (unsigned long)hash_state(&st, t->flag_mask));
        }
    }
    return 0;
}
