/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Driver for the generated loop fuzzer (gen_fuzz_loops.py).
 *   t_fuzz [first] [last]   prints one hash per function; must equal the
 * native output.  Each function runs 300 iterations (crosses the 256
 * iteration parking budget) over 300*32+64 bytes of data. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void (*const fz_tab[])(void *, const void *, long);
extern const int fz_count;

#define ITERS 300
static uint8_t data[ITERS * 32 + 128] __attribute__((aligned(64)));

int
main(int argc, char **argv)
{
    int first = argc > 1 ? atoi(argv[1]) : 0;
    int last = argc > 2 ? atoi(argv[2]) : fz_count - 1;
    static uint8_t st[640] __attribute__((aligned(64)));
    for (int i = first; i <= last && i < fz_count; i++) {
        /* FZ_DATA_INDEX: reproduce the inputs of another function (reducer) */
        const char *di = getenv("FZ_DATA_INDEX");
        uint64_t s = 0x9e3779b97f4a7c15ULL * (uint64_t)((di != NULL ? atoi(di) : i) + 1);
        for (size_t k = 0; k < sizeof(st); k++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            st[k] = (uint8_t)(s >> 56);
        }
        for (size_t k = 0; k < sizeof(data); k++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            data[k] = (uint8_t)(s >> 56);
        }
        fz_tab[i](st, data, ITERS);
        uint64_t h = 0xcbf29ce484222325ULL;
        for (size_t k = 0; k < 608; k++)
            h = (h ^ st[k]) * 0x100000001b3ULL;
        printf("fz_%d %016lx\n", i, (unsigned long)h);
        fflush(stdout);
    }
    return 0;
}
