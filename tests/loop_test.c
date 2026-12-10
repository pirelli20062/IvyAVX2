/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Loop parking test (src/loops.cpp).
 *
 * Single-block loops in which all 16 ymm registers and most GPRs are live
 * (so the translator must spill and, with parking, keeps the victim parked
 * across iterations), running longer than the 256-iteration budget.  One
 * variant hits a PROT_NONE page in iteration 300; the SIGSEGV handler
 * prints a hash of the full register context (all ymm, GPRs, flags), so a
 * wrong restoration of parked state shows up as a diff against the native
 * run.  Output must be identical natively and under the translator.
 */
#define _GNU_SOURCE
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

struct lstate {
    uint8_t ymm[16][32];  /* 0 */
    uint64_t gpr[16];     /* 512, DR order rax rcx rdx rbx rsp rbp rsi rdi r8..r15 */
};

/* rdi = state, rsi = data pointer, rdx = iteration count.
 * Loop registers: rsi (pointer), rdx (counter).  Everything else holds a
 * value that is stored after the loop. */
#define LOOP_FN(name, body)                                                     \
    __asm__(".intel_syntax noprefix\n.text\n.globl " #name "\n" #name ":\n"     \
            "  push rbx\n push rbp\n push r12\n push r13\n push r14\n push r15\n" \
            "  push rdi\n"                                                      \
            "  mov rax, rdi\n"                                                  \
            "  vmovdqu ymm0, [rax+0*32]\n  vmovdqu ymm1, [rax+1*32]\n"          \
            "  vmovdqu ymm2, [rax+2*32]\n  vmovdqu ymm3, [rax+3*32]\n"          \
            "  vmovdqu ymm4, [rax+4*32]\n  vmovdqu ymm5, [rax+5*32]\n"          \
            "  vmovdqu ymm6, [rax+6*32]\n  vmovdqu ymm7, [rax+7*32]\n"          \
            "  vmovdqu ymm8, [rax+8*32]\n  vmovdqu ymm9, [rax+9*32]\n"          \
            "  vmovdqu ymm10, [rax+10*32]\n  vmovdqu ymm11, [rax+11*32]\n"      \
            "  vmovdqu ymm12, [rax+12*32]\n  vmovdqu ymm13, [rax+13*32]\n"      \
            "  vmovdqu ymm14, [rax+14*32]\n  vmovdqu ymm15, [rax+15*32]\n"      \
            "  mov rcx, [rax+512+1*8]\n  mov rbx, [rax+512+3*8]\n"              \
            "  mov rbp, [rax+512+5*8]\n  mov r8, [rax+512+8*8]\n"               \
            "  mov r9, [rax+512+9*8]\n  mov r10, [rax+512+10*8]\n"              \
            "  mov r11, [rax+512+11*8]\n  mov r12, [rax+512+12*8]\n"            \
            "  mov r13, [rax+512+13*8]\n  mov r14, [rax+512+14*8]\n"            \
            "  mov r15, [rax+512+15*8]\n  mov rax, [rax+512+0*8]\n"             \
            "  mov rdi, 0\n"                                                    \
            ".p2align 4\n" #name "_loop:\n" body                                \
            "  add rsi, 32\n  sub rdx, 1\n  jnz " #name "_loop\n"               \
            "  pop rdi\n"                                                       \
            "  mov [rdi+512+0*8], rax\n  mov [rdi+512+1*8], rcx\n"              \
            "  mov [rdi+512+3*8], rbx\n  mov [rdi+512+5*8], rbp\n"              \
            "  mov [rdi+512+8*8], r8\n  mov [rdi+512+9*8], r9\n"                \
            "  mov [rdi+512+10*8], r10\n  mov [rdi+512+11*8], r11\n"            \
            "  mov [rdi+512+12*8], r12\n  mov [rdi+512+13*8], r13\n"            \
            "  mov [rdi+512+14*8], r14\n  mov [rdi+512+15*8], r15\n"            \
            "  vmovdqu [rdi+0*32], ymm0\n  vmovdqu [rdi+1*32], ymm1\n"          \
            "  vmovdqu [rdi+2*32], ymm2\n  vmovdqu [rdi+3*32], ymm3\n"          \
            "  vmovdqu [rdi+4*32], ymm4\n  vmovdqu [rdi+5*32], ymm5\n"          \
            "  vmovdqu [rdi+6*32], ymm6\n  vmovdqu [rdi+7*32], ymm7\n"          \
            "  vmovdqu [rdi+8*32], ymm8\n  vmovdqu [rdi+9*32], ymm9\n"          \
            "  vmovdqu [rdi+10*32], ymm10\n  vmovdqu [rdi+11*32], ymm11\n"      \
            "  vmovdqu [rdi+12*32], ymm12\n  vmovdqu [rdi+13*32], ymm13\n"      \
            "  vmovdqu [rdi+14*32], ymm14\n  vmovdqu [rdi+15*32], ymm15\n"      \
            "  vzeroupper\n  pop r15\n pop r14\n pop r13\n pop r12\n pop rbp\n pop rbx\n ret\n" \
            ".att_syntax prefix\n");                                            \
    extern void name(struct lstate *, const void *, long);

/* FP: fast-mode FMA with 16 live registers (needs one temp per FMA). */
LOOP_FN(loop_fma,
        "  vfmadd231ps ymm0, ymm1, [rsi]\n"
        "  vfmadd231ps ymm2, ymm3, [rsi]\n"
        "  vfnmadd213ps ymm4, ymm5, ymm6\n")
/* Integer: splits, permutes, variable shifts, all registers live. */
LOOP_FN(loop_int,
        "  vpaddd ymm0, ymm0, [rsi]\n"
        "  vpshufb ymm1, ymm1, ymm2\n"
        "  vpermq ymm3, ymm0, 0x93\n"
        "  vpsllvd ymm4, ymm4, ymm2\n"
        "  vpmaddubsw ymm5, ymm1, ymm3\n"
        "  vpmaddwd ymm6, ymm5, ymm7\n"
        "  vpaddd ymm8, ymm8, ymm6\n"
        "  vpermd ymm9, ymm2, ymm8\n"
        "  vpxor ymm10, ymm10, ymm9\n")
/* Pairs pending at a fault: the split results of ymm1/ymm3/ymm9 are kept as
 * (low, high) pairs when the load into ymm4 faults. */
LOOP_FN(loop_pair,
        "  vpaddd ymm1, ymm1, ymm2\n"
        "  vpshufb ymm3, ymm3, ymm1\n"
        "  vpsubw ymm9, ymm3, ymm9\n"
        "  vpaddd ymm4, ymm4, [rsi]\n"
        "  vpmaxsw ymm1, ymm1, ymm4\n"
        "  vpxor ymm5, ymm5, ymm9\n")
/* GPR-heavy: BMI with flags dead at the loop head. */
LOOP_FN(loop_bmi,
        "  mov rax, [rsi]\n"
        "  shlx rbx, rax, rcx\n"
        "  andn rbp, rbx, rax\n"
        "  lzcnt r8, rbp\n"
        "  tzcnt r9, rax\n"
        "  add r10, r8\n"
        "  bzhi r11, rax, r9\n"
        "  xor r12, r11\n"
        "  vpaddq ymm0, ymm0, ymm1\n")

static uint8_t *g_buf;
static long g_pagesz = 4096;
static int g_fault_iter;
static int g_no_ctx; /* gathers: dead temps (rdi, ymm5) legitimately differ */

static uint64_t
fnv(uint64_t h, const void *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        h = (h ^ ((const uint8_t *)p)[i]) * 0x100000001b3ULL;
    return h;
}

static void
on_segv(int sig, siginfo_t *si, void *ucv)
{
    (void)sig;
    ucontext_t *uc = (ucontext_t *)ucv;
    const uint8_t *fp = (const uint8_t *)uc->uc_mcontext.fpregs;
    greg_t *g = uc->uc_mcontext.gregs;
    uint64_t h = 0xcbf29ce484222325ULL;
    h = fnv(h, fp + 160, 256); /* xmm0-15 */
    h = fnv(h, fp + 576, 256); /* ymm high halves (XSAVE layout) */
    static const int regs[] = { REG_RAX, REG_RBX, REG_RCX, REG_RDX, REG_RSI, REG_RDI,
                                REG_RBP, REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12,
                                REG_R13, REG_R14, REG_R15 };
    for (size_t i = 0; i < sizeof(regs) / sizeof(regs[0]); i++) {
        /* rsi points into g_buf, whose address differs between runs */
        uint64_t v = regs[i] == REG_RSI ? (uint64_t)((uint8_t *)g[REG_RSI] - g_buf)
                                        : (uint64_t)g[regs[i]];
        h = fnv(h, &v, 8);
    }
    uint64_t fl = (uint64_t)g[REG_EFL] & 0x8d5;
    h = fnv(h, &fl, 8);
    if (getenv("A2A_VERBOSE") != NULL) {
        for (int r = 0; r < 16; r++) {
            printf("    ymm%-2d %016lx%016lx %016lx%016lx\n", r,
                   (unsigned long)*(const uint64_t *)(fp + 576 + r * 16 + 8),
                   (unsigned long)*(const uint64_t *)(fp + 576 + r * 16),
                   (unsigned long)*(const uint64_t *)(fp + 160 + r * 16 + 8),
                   (unsigned long)*(const uint64_t *)(fp + 160 + r * 16));
        }
        for (size_t i = 0; i < sizeof(regs) / sizeof(regs[0]); i++)
            printf("    gpr[%zu] %016lx\n", i,
                   regs[i] == REG_RSI ? (unsigned long)((uint8_t *)g[REG_RSI] - g_buf)
                                      : (unsigned long)g[regs[i]]);
        printf("    flags %03lx\n", (unsigned long)fl);
    }
    if (g_no_ctx)
        h = 0;
    printf("  fault at data+%ld, context %016lx\n",
           (long)((uint8_t *)si->si_addr - g_buf), (unsigned long)h);
    mprotect(g_buf + (long)g_fault_iter * 32 / g_pagesz * g_pagesz, g_pagesz,
             PROT_READ | PROT_WRITE);
}

/* Gathers in a loop, one of them with live flags around it. */
__asm__(".data\n.balign 4\ng_lmask: .long 63\n.text\n");
LOOP_FN(loop_gather,
        "  vpbroadcastd ymm14, dword ptr [rip + g_lmask]\n"
        "  vpand ymm6, ymm14, [rsi]\n"
        "  vpcmpeqd ymm7, ymm7, ymm7\n"
        "  vpgatherdd ymm8, [rsi + ymm6*4], ymm7\n"
        "  vpaddd ymm9, ymm9, ymm8\n"
        "  cmp rax, rbx\n"
        "  vpcmpeqd xmm7, xmm7, xmm7\n"
        "  vgatherdpd ymm10, [rsi + xmm6*8 + 8], ymm7\n"
        "  adc r13, 0\n"
        "  vpxor ymm11, ymm11, ymm10\n"
        "  vpsrlq ymm5, ymm6, 32\n"
        "  vgatherqps xmm12, [rsi + ymm5*2], xmm13\n")

static void
run(const char *name, void (*fn)(struct lstate *, const void *, long), long iters,
    int fault_iter)
{
    static struct lstate st __attribute__((aligned(64)));
    uint64_t s = 0x1234 + (uint64_t)iters * 7 + (uint64_t)fault_iter;
    for (size_t i = 0; i < sizeof(st); i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        ((uint8_t *)&st)[i] = (uint8_t)(s >> 56);
    }
    bool fp = fn == loop_fma;
    if (fp) {
        /* Small integers as floats: every product and sum of the FMA loop is
         * exact, so the result does not depend on -fma_mode.  ymm5 = +-1
         * keeps the vfnmadd213 recurrence bounded. */
        for (int r = 0; r < 16; r++) {
            for (int k = 0; k < 8; k++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                float f = r == 5 ? ((s >> 63) ? 1.0f : -1.0f) : (float)((int)(s >> 60) - 8);
                memcpy(&st.ymm[r][k * 4], &f, 4);
            }
        }
    }
    st.gpr[1] &= 63; /* rcx: shift count */
    long bytes = iters * 32 + g_pagesz;
    for (long i = 0; i < bytes; i += 4) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        if (fp) {
            float f = (float)(s >> 61);
            memcpy(&g_buf[i], &f, 4);
        } else {
            uint32_t v = (uint32_t)(s >> 32);
            memcpy(&g_buf[i], &v, 4);
        }
    }
    g_fault_iter = fault_iter;
    if (fault_iter >= 0)
        mprotect(g_buf + (long)fault_iter * 32 / g_pagesz * g_pagesz, g_pagesz, PROT_NONE);
    printf("%s iters=%ld fault=%d\n", name, iters, fault_iter);
    fflush(stdout);
    fn(&st, g_buf, iters);
    uint64_t h = fnv(0xcbf29ce484222325ULL, st.ymm, sizeof(st.ymm));
    for (int r = 0; r < 16; r++) {
        if (r != 4 && r != 6 && r != 2 && r != 7) /* rsp, rsi, rdx, rdi: loop/ABI */
            h = fnv(h, &st.gpr[r], 8);
    }
    printf("  result %016lx\n", (unsigned long)h);
    fflush(stdout);
}

int
main(void)
{
    g_buf = mmap(NULL, 64 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    static const long iters[] = { 1, 255, 256, 257, 1000, 5000 };
    for (size_t i = 0; i < sizeof(iters) / sizeof(iters[0]); i++) {
        run("fma", loop_fma, iters[i], -1);
        run("int", loop_int, iters[i], -1);
        run("bmi", loop_bmi, iters[i], -1);
        run("pair", loop_pair, iters[i], -1);
        run("gather", loop_gather, iters[i], -1);
    }
    g_no_ctx = 1;
    run("gather", loop_gather, 1000, 300);
    g_no_ctx = 0;
    run("pair", loop_pair, 1000, 300);
    run("pair", loop_pair, 1000, 1);
    run("fma", loop_fma, 1000, 300);
    run("int", loop_int, 1000, 300);
    run("bmi", loop_bmi, 1000, 300);
    run("fma", loop_fma, 1000, 512);
    run("int", loop_int, 1000, 768);
    return 0;
}
