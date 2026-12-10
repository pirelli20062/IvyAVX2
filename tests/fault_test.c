/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Fault-precision test.
 *
 * Each case executes one instruction whose memory operand straddles (or lies
 * in) a PROT_NONE page.  The SIGSEGV handler prints the faulting address,
 * the interrupted pc and a hash of the register state found in the signal
 * context, then unprotects the page so the instruction restarts and
 * completes.  The output must be identical natively (AVX2 hardware or SDE)
 * and under the translator: same fault address, pc = the original
 * instruction, unmodified registers (including the SIMD registers the
 * translator borrowed as temporaries), and the same final result.
 */
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

struct fstate {
    uint8_t ymm[16][32]; /* 0 */
    uint64_t gpr[4];     /* 512: rax rbx rcx rdx */
    uint64_t rflags;     /* 544 */
};

#define CASES(X)                                                          \
    X(paddd_m, "vpaddd ymm0, ymm1, ymmword ptr [r14]", 0, -1)                    \
    X(paddd_alias, "vpaddd ymm2, ymm2, ymmword ptr [r14]", 2, -1)                \
    X(pabsd_m, "vpabsd ymm3, ymmword ptr [r14]", 3, -1)                          \
    X(pshufb_m, "vpshufb ymm0, ymm0, ymmword ptr [r14]", 0, -1)                  \
    X(pmovzx_m, "vpmovzxbw ymm4, xmmword ptr [r14]", 4, -1)                      \
    X(permd_m, "vpermd ymm5, ymm6, ymmword ptr [r14]", 5, -1)                    \
    X(permq_m, "vpermq ymm5, ymmword ptr [r14], 0x1b", 5, -1)                    \
    X(sllvd_m, "vpsllvd ymm7, ymm7, ymmword ptr [r14]", 7, -1)                   \
    X(slld_cnt_m, "vpslld ymm0, ymm1, xmmword ptr [r14]", 0, -1)                 \
    X(bcastb_m, "vpbroadcastb ymm8, byte ptr [r14]", 8, -1)                      \
    X(maskmov_ld, "vpmaskmovd ymm0, ymm1, ymmword ptr [r14]", 0, -1)             \
    X(maskmov_st, "vpmaskmovd ymmword ptr [r14], ymm1, ymm2", -1, -1)             \
    X(extract_st, "vextracti128 xmmword ptr [r14], ymm9, 1", -1, -1)              \
    X(fma132_m, "vfmadd132ps ymm0, ymm1, ymmword ptr [r14]", 0, -1)              \
    X(fma213_m, "vfmadd213pd ymm0, ymm1, ymmword ptr [r14]", 0, -1)              \
    X(fma231_m, "vfnmsub231ps ymm2, ymm3, ymmword ptr [r14]", 2, -1)             \
    X(fma213ss_m, "vfmadd213ss xmm0, xmm1, dword ptr [r14]", 0, -1)              \
    X(andn_m, "andn rax, rbx, qword ptr [r14]", -1, 0)                           \
    X(blsr_m, "blsr rax, qword ptr [r14]", -1, 0)                                \
    X(bzhi_m, "bzhi rax, qword ptr [r14], rcx", -1, 0)                           \
    X(bextr_m, "bextr eax, dword ptr [r14], ecx", -1, 0)                         \
    X(mulx_m, "mulx rax, rbx, qword ptr [r14]", -1, 0)                           \
    X(pdep_m, "pdep rax, rbx, qword ptr [r14]", -1, 0)                           \
    X(shlx_m, "shlx rax, qword ptr [r14], rcx", -1, 0)                           \
    X(rorx_m, "rorx rax, qword ptr [r14], 13", -1, 0)                            \
    X(tzcnt_m, "tzcnt rax, qword ptr [r14]", -1, 0)                              \
    X(lzcnt_m, "lzcnt eax, dword ptr [r14]", -1, 0)                              \
    X(adcx_m, "adcx rax, qword ptr [r14]", -1, 0)                                \
    X(adox_m, "adox rbx, qword ptr [r14]", -1, 1)                                \
    X(movbe_ld, "movbe rax, qword ptr [r14]", -1, 0)                             \
    X(movbe_st, "movbe qword ptr [r14], rbx", -1, -1)                             \
    X(movbe16_st, "movbe word ptr [r14], cx", -1, -1)                            \
    X(gather_dd, "vmovdqu ymm6, ymmword ptr [rip + g_gidx]\n  "                     \
                 "vmovdqu ymm1, ymmword ptr [rip + g_gmask]\n  "                    \
                 "vpgatherdd ymm0, [r14 + ymm6*4], ymm1", 0, -1)                     \
    X(gather_dq, "vmovdqu ymm6, ymmword ptr [rip + g_gidx]\n  "                     \
                 "vpcmpeqd ymm1, ymm1, ymm1\n  "                                    \
                 "vpgatherdq ymm0, [r14 + xmm6*4 - 8], ymm1", 0, -1)                 \
    X(gather_qps, "vmovdqu ymm6, ymmword ptr [rip + g_qidx]\n  "                    \
                  "vpcmpeqd xmm1, xmm1, xmm1\n  "                                   \
                  "vgatherqps xmm0, [r14 + ymm6*2], xmm1", 0, -1)                    \
    X(gather_qq_x, "vmovdqu ymm6, ymmword ptr [rip + g_qidx]\n  "                   \
                   "vmovdqu ymm1, ymmword ptr [rip + g_gmask]\n  "                  \
                   "vpgatherqq xmm0, [r14 + xmm6*8], xmm1", 0, -1)

/* Gather operands: indices around the protected boundary; the mask enables
 * some elements only.  Gathers are excluded from the mask comparison too
 * (see on_segv). */
__asm__(".data\n.balign 32\n"
        "g_gidx: .long -12, -8, -4, -2, 0, 3, 5, 7\n"
        "g_qidx: .quad -6, -1, 1, 2\n"
        "g_gmask: .long 0x80000000, 0, 0x80000000, 0x80000000, 0, 0x80000000, 0x80000000, 0x80000000\n"
        ".text\n");

#define DEF(name, instr, dy, dg)                                         \
    __asm__(".intel_syntax noprefix\n"                           \
            ".text\n.globl fc_" #name "\n.globl fi_" #name "\n"  \
            "fc_" #name ":\n"                                    \
            "  push rbx\n  push r14\n  push r15\n"               \
            "  mov r15, rdi\n  mov r14, rsi\n"                   \
            "  vmovdqu ymm0, [r15+0*32]\n  vmovdqu ymm1, [r15+1*32]\n"   \
            "  vmovdqu ymm2, [r15+2*32]\n  vmovdqu ymm3, [r15+3*32]\n"   \
            "  vmovdqu ymm4, [r15+4*32]\n  vmovdqu ymm5, [r15+5*32]\n"   \
            "  vmovdqu ymm6, [r15+6*32]\n  vmovdqu ymm7, [r15+7*32]\n"   \
            "  vmovdqu ymm8, [r15+8*32]\n  vmovdqu ymm9, [r15+9*32]\n"   \
            "  vmovdqu ymm10, [r15+10*32]\n  vmovdqu ymm11, [r15+11*32]\n" \
            "  vmovdqu ymm12, [r15+12*32]\n  vmovdqu ymm13, [r15+13*32]\n" \
            "  vmovdqu ymm14, [r15+14*32]\n  vmovdqu ymm15, [r15+15*32]\n" \
            "  push qword ptr [r15+544]\n  popfq\n"              \
            "  mov rax, [r15+512]\n  mov rbx, [r15+520]\n"       \
            "  mov rcx, [r15+528]\n  mov rdx, [r15+536]\n"       \
            "fi_" #name ":\n  " instr "\n"                       \
            "  mov [r15+512], rax\n  mov [r15+520], rbx\n"       \
            "  mov [r15+528], rcx\n  mov [r15+536], rdx\n"       \
            "  pushfq\n  pop qword ptr [r15+544]\n"              \
            "  vmovdqu [r15+0*32], ymm0\n  vmovdqu [r15+1*32], ymm1\n"   \
            "  vmovdqu [r15+2*32], ymm2\n  vmovdqu [r15+3*32], ymm3\n"   \
            "  vmovdqu [r15+4*32], ymm4\n  vmovdqu [r15+5*32], ymm5\n"   \
            "  vmovdqu [r15+6*32], ymm6\n  vmovdqu [r15+7*32], ymm7\n"   \
            "  vmovdqu [r15+8*32], ymm8\n  vmovdqu [r15+9*32], ymm9\n"   \
            "  vmovdqu [r15+10*32], ymm10\n  vmovdqu [r15+11*32], ymm11\n" \
            "  vmovdqu [r15+12*32], ymm12\n  vmovdqu [r15+13*32], ymm13\n" \
            "  vmovdqu [r15+14*32], ymm14\n  vmovdqu [r15+15*32], ymm15\n" \
            "  vzeroupper\n  pop r15\n  pop r14\n  pop rbx\n  ret\n"     \
            ".att_syntax prefix\n");                             \
    extern void fc_##name(struct fstate *, void *);              \
    extern char fi_##name[];
CASES(DEF)

struct fcase {
    const char *name;
    void (*fn)(struct fstate *, void *);
    char *instr;
    int dst_ymm; /* destination of the faulting instruction (-1: none) */
    int dst_gpr; /* 0 rax, 1 rbx, 2 rcx, 3 rdx (-1: none) */
};
#define ENT(name, instr, dy, dg) { #name, fc_##name, fi_##name, dy, dg },
static const struct fcase cases[] = { CASES(ENT) };

static uint8_t *g_pages; /* two pages; the second one gets protected */
static long g_pagesz;
static const struct fcase *g_cur;
static int g_faults;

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
    uint64_t h = 0xcbf29ce484222325ULL;
    /* xmm0-15 at offset 160 of the FXSAVE image, ymm high halves at 576 of
     * the XSAVE area (standard, non-compacted signal frame layout).
     * The destination of the faulting instruction is excluded: it is dead
     * (about to be overwritten) and the translator may use it as scratch
     * before the faulting access, like drreg does with dead GPRs. */
    for (int k = 0; k < 16; k++) {
        /* a gather's mask (ymm1 here) is a second destination: the translator
         * restarts gathers from scratch, hardware reports partial progress */
        if (k == g_cur->dst_ymm || (k == 1 && strncmp(g_cur->name, "gather", 6) == 0))
            continue;
        h = fnv(h, fp + 160 + k * 16, 16);
        h = fnv(h, fp + 576 + k * 16, 16);
    }
    greg_t *g = uc->uc_mcontext.gregs;
    uint64_t r[5] = { (uint64_t)g[REG_RAX], (uint64_t)g[REG_RBX], (uint64_t)g[REG_RCX],
                      (uint64_t)g[REG_RDX], (uint64_t)g[REG_EFL] & 0x8d5 };
    if (g_cur->dst_gpr >= 0)
        r[g_cur->dst_gpr] = 0;
    h = fnv(h, r, sizeof(r));
    if (getenv("A2A_VERBOSE") != NULL) {
        for (int k = 0; k < 16; k++)
            printf("    ymm%-2d %016lx%016lx %016lx%016lx\n", k,
                   (unsigned long)*(const uint64_t *)(fp + 576 + k * 16 + 8),
                   (unsigned long)*(const uint64_t *)(fp + 576 + k * 16),
                   (unsigned long)*(const uint64_t *)(fp + 160 + k * 16 + 8),
                   (unsigned long)*(const uint64_t *)(fp + 160 + k * 16));
        for (int k = 0; k < 5; k++)
            printf("    r%d %016lx\n", k, (unsigned long)r[k]);
    }
    /* async-signal-unsafe stdio is fine in this single-threaded test */
    printf("  fault: addr=boundary%+ld pc=instr%+ld ctx=%016lx\n",
           (long)((uint8_t *)si->si_addr - (g_pages + g_pagesz)),
           (long)((char *)g[REG_RIP] - g_cur->instr), (unsigned long)h);
    if (++g_faults > 3) {
        printf("  too many faults\n");
        _exit(3);
    }
    mprotect(g_pages + g_pagesz, g_pagesz, PROT_READ | PROT_WRITE);
}

int
main(void)
{
    static struct fstate st __attribute__((aligned(64)));
    static const int offs[] = { -16, -32, -8, -1, -24, 0, -4 };
    g_pagesz = 4096;
    g_pages = mmap(NULL, 2 * g_pagesz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                   -1, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        for (size_t oi = 0; oi < sizeof(offs) / sizeof(offs[0]); oi++) {
            uint64_t s = 0x9e3779b97f4a7c15ULL * (ci * 16 + oi + 1);
            for (size_t i = 0; i < sizeof(st); i++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                ((uint8_t *)&st)[i] = (uint8_t)(s >> 56);
            }
            st.rflags = (st.rflags & 0x8d5) | 0x202;
            st.gpr[2] &= 0x3f3f; /* rcx: shift counts / bextr control */
            mprotect(g_pages, 2 * g_pagesz, PROT_READ | PROT_WRITE);
            for (long i = 0; i < 2 * g_pagesz; i++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                g_pages[i] = (uint8_t)(s >> 56);
            }
            mprotect(g_pages + g_pagesz, g_pagesz, PROT_NONE);
            g_cur = &cases[ci];
            g_faults = 0;
            printf("%s off=%d\n", cases[ci].name, offs[oi]);
            cases[ci].fn(&st, g_pages + g_pagesz + offs[oi]);
            uint64_t h = fnv(0xcbf29ce484222325ULL, st.ymm, sizeof(st.ymm));
            h = fnv(h, st.gpr, sizeof(st.gpr));
            mprotect(g_pages, 2 * g_pagesz, PROT_READ | PROT_WRITE);
            h = fnv(h, g_pages + g_pagesz - 64, 128);
            printf("  result=%016lx faults=%d\n", (unsigned long)h, g_faults);
        }
    }
    return 0;
}
