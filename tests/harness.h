/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Shared declarations of the single-instruction test harness. */
#ifndef A2A_HARNESS_H
#define A2A_HARNESS_H
#include <stdint.h>

struct state {
    uint8_t ymm[16][32]; /* 0   */
    uint64_t gpr[16];    /* 512: rax rcx rdx rbx rsp rbp rsi rdi r8..r15 */
    uint64_t rflags;     /* 640 */
    uint8_t pad[24];     /* 648 */
    uint8_t mem[64];     /* 672 */
};

struct test_entry {
    const char *name;
    void (*fn)(struct state *);
    uint32_t flag_mask; /* arithmetic flags with defined values */
    char kind;          /* input class, see harness.c */
    int memvar;         /* 0 = st->mem, 1 = a2a_membuf, 2 = a2a_tlsbuf */
    int fix_reg;        /* GPR forced to fix_val, or -1 */
    int fix_val;
};

extern const struct test_entry a2a_tests[];
extern const int a2a_num_tests;
#endif
