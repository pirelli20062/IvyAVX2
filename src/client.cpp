/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* avx2_to_avx1 client entry point: options, events, dispatch, statistics. */
#include "common.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "droption.h"
#pragma GCC diagnostic pop
#include <stdarg.h>
#include <stdio.h>
#include <string>

using ::dynamorio::droption::DROPTION_SCOPE_CLIENT;
using ::dynamorio::droption::droption_parser_t;
using ::dynamorio::droption::droption_t;

static droption_t<std::string> op_fma_mode(
    DROPTION_SCOPE_CLIENT, "fma_mode", "fast", "FMA translation: fast|exact",
    "fast = mul+add (two roundings), exact = bit-exact software FMA (slow).");
static droption_t<std::string> op_cpuid_mode(
    DROPTION_SCOPE_CLIENT, "cpuid_mode", "native", "CPUID policy: native|spoof|mask|auto",
    "native = untouched; spoof = report AVX2/FMA/BMI1/BMI2/MOVBE/LZCNT; mask = report "
    "an Ivy Bridge feature set (testing on newer hosts); auto = per-process from -conf.");
static droption_t<std::string> op_conf(
    DROPTION_SCOPE_CLIENT, "conf", "", "Path of avx2_to_avx1.conf for -cpuid_mode auto",
    "Lines of '<process name> <native|spoof|mask>'. Default: next to the client.");
static droption_t<std::string> op_liveness(
    DROPTION_SCOPE_CLIENT, "liveness", "scan", "Liveness at block ends: none|scan|abi",
    "none = everything live; scan = decode successors; abi = scan + SysV ABI "
    "assumptions at call/ret (faster, unsafe for non-ABI code).");
static droption_t<int> op_lookahead(DROPTION_SCOPE_CLIENT, "lookahead", 48,
                                    "Instructions decoded past a block end",
                                    "Budget of the liveness look-ahead (0 disables).");
static droption_t<std::string> op_unhandled(
    DROPTION_SCOPE_CLIENT, "unhandled", "pass", "Unsupported instruction policy",
    "pass = leave it (SIGILL on the target), abort = terminate, ud2 = insert ud2.");
static droption_t<bool> op_trace_unhandled(DROPTION_SCOPE_CLIENT, "trace_unhandled", false,
                                           "Report unsupported instructions",
                                           "Prints address, module, bytes, mnemonic.");
static droption_t<bool> op_stats(DROPTION_SCOPE_CLIENT, "stats", false,
                                 "Print translation-time counters at exit", "");
static droption_t<bool> op_profile(DROPTION_SCOPE_CLIENT, "profile", false,
                                   "Count executions of rewritten instructions",
                                   "Inline counters (slows execution down).");
static droption_t<bool> op_verify(
    DROPTION_SCOPE_CLIENT, "verify", false, "Check the output of every block",
    "Aborts if an instruction unsupported on Ivy Bridge is left in a block.");
static droption_t<bool> op_dump(DROPTION_SCOPE_CLIENT, "dump_blocks", false,
                                "Disassemble every rewritten block to stderr", "");
static droption_t<std::string> op_native_ops(
    DROPTION_SCOPE_CLIENT, "debug_native_ops", "", "Comma list of opcodes left untranslated",
    "Debugging aid for hosts that do have AVX2: bisects a miscompare to one opcode.");
static droption_t<bool> op_no_emul(DROPTION_SCOPE_CLIENT, "no_emul_markers", false,
                                   "Do not insert drmgr emulation labels", "");
static droption_t<bool> op_no_hi_cache(DROPTION_SCOPE_CLIENT, "no_hi_cache", false,
                                       "Disable the ymm high-half cache", "");
static droption_t<bool> op_no_inplace(
    DROPTION_SCOPE_CLIENT, "no_inplace", false, "Only emit restartable sequences",
    "Costs extra scratch registers; see docs/DESIGN.md.");
static droption_t<bool> op_no_loop_park(DROPTION_SCOPE_CLIENT, "no_loop_park", false,
                                        "Do not hoist spills out of loops", "");
static droption_t<bool> op_no_lazy_ymm(DROPTION_SCOPE_CLIENT, "no_lazy_ymm", false,
                                       "Assemble every split ymm result immediately", "");
static droption_t<bool> op_no_hide_fsgsbase(
    DROPTION_SCOPE_CLIENT, "no_hide_fsgsbase", false,
    "do not hide FSGSBASE from the application",
    "By default the FSGSBASE bit is cleared in the initial auxiliary vector "
    "(AT_HWCAP2): Wine would otherwise switch the FS base with WRFSBASE behind "
    "DynamoRIO's back and crash.");
static droption_t<bool> op_no_shx_sse(
    DROPTION_SCOPE_CLIENT, "no_shx_sse", false,
    "SHLX/SHRX/SARX always through CL",
    "By default SHLX/SHRX/SARX go through an xmm register when the flags are "
    "live or rcx would have to be spilled.");
static droption_t<bool> op_no_vshl_mul(
    DROPTION_SCOPE_CLIENT, "no_vshl_mul", false, "VPSLLVD by per-element shifts",
    "By default VPSLLVD multiplies by 2^count (7 instructions per 128 bits instead of 12).");
static droption_t<bool> op_cpuid_libc_spoof(
    DROPTION_SCOPE_CLIENT, "cpuid_libc_spoof", false,
    "with -cpuid_mode spoof, also show AVX2 to glibc (ld.so, libc.so)",
    "By default glibc keeps seeing the real CPU under -cpuid_mode spoof, so its "
    "string/memory functions stay on the native SSE/AVX variants instead of the "
    "translated AVX2 ones.");
static droption_t<bool> op_no_hoist(DROPTION_SCOPE_CLIENT, "no_hoist", false,
                                    "Do not hoist high halves of loop invariants", "");
static droption_t<bool> op_no_lazy(DROPTION_SCOPE_CLIENT, "no_lazy_spill", false,
                                   "Restore SIMD temps after every rewrite", "");

namespace a2a {

config_t g_cfg;
opinfo_t g_optab[OP_LAST + 1];
bool g_op_is_vex[OP_LAST + 1];
reg_id_t g_tls_seg;
uint g_tls_offs;
int g_tls_idx = -1;

static uint g_xlate_count[OP_LAST + 1];
static uint64 g_exec_count[OP_LAST + 1];
static uint g_unhandled_count[OP_LAST + 1];
static uint g_bb_count, g_bb_touched;
static byte *g_consts;
byte *g_bzhi_tab64, *g_bzhi_tab32;
#define BZHI_TAB_SIZE (256 * 8 + 256 * 4)
#define CONST_POOL_SIZE 4096
static client_id_t g_id;

/* ------------------------------------------------------------------ */
void
a2a_fatal(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    dr_vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    buf[sizeof(buf) - 1] = 0;
    dr_fprintf(STDERR, "avx2_to_avx1: FATAL: %s\n", buf);
    dr_abort();
}

void
optable_init(void)
{
    memset(g_optab, 0, sizeof(g_optab));
#define X(op, k_, c_, a_, b_)                 \
    g_optab[OP_##op].kind = (uint8_t)(k_);    \
    g_optab[OP_##op].cond = (uint8_t)(c_);    \
    g_optab[OP_##op].p1 = (int)(a_);          \
    g_optab[OP_##op].p2 = (int)(b_);
#include "optable.def"
#undef X
    for (int op = OP_FIRST; op <= OP_LAST; op++) {
        const char *n = decode_opcode_name(op);
        g_op_is_vex[op] = n != NULL && n[0] == 'v';
    }
}

static bool
opnd_is_256(opnd_t o)
{
    if (opnd_is_reg(o)) {
        reg_id_t r = opnd_get_reg(o);
        return r >= DR_REG_YMM0 && r <= DR_REG_YMM15;
    }
    return opnd_is_memory_reference(o) && opnd_get_size(o) == OPSZ_32;
}

bool
needs_rewrite(instr_t *in, const opinfo_t *oi)
{
    switch (oi->cond) {
    case C_ALWAYS: return true;
    case C_YMM:
        for (int i = 0; i < instr_num_dsts(in); i++) {
            if (opnd_is_256(instr_get_dst(in, i)))
                return true;
        }
        for (int i = 0; i < instr_num_srcs(in); i++) {
            if (opnd_is_256(instr_get_src(in, i)))
                return true;
        }
        return false;
    case C_REGSRC: return opnd_is_reg(instr_get_src(in, 0));
    default: return false;
    }
}

opnd_t
mem_part(opnd_t mem, int off, opnd_size_t sz)
{
    if (opnd_is_base_disp(mem)) {
        opnd_t o = mem;
        opnd_set_disp(&o, opnd_get_disp(mem) + off);
        opnd_set_size(&o, sz);
        return o;
    }
    byte *addr = (byte *)opnd_get_addr(mem) + off;
    reg_id_t seg = opnd_get_segment(mem);
    if (opnd_is_rel_addr(mem))
        return seg == DR_REG_NULL ? opnd_create_rel_addr(addr, sz)
                                  : opnd_create_far_rel_addr(seg, addr, sz);
    return seg == DR_REG_NULL ? opnd_create_abs_addr(addr, sz)
                              : opnd_create_far_abs_addr(seg, addr, sz);
}

opnd_t
const_opnd(const_t k, opnd_size_t sz)
{
    return opnd_create_rel_addr(g_consts + (int)k * 32, sz);
}

static void
consts_init(void)
{
    /* Reachable from the code cache with a 32-bit displacement. */
    g_consts = (byte *)dr_custom_alloc(
        NULL, (dr_alloc_flags_t)(DR_ALLOC_NON_HEAP | DR_ALLOC_CACHE_REACHABLE),
        CONST_POOL_SIZE, DR_MEMPROT_READ | DR_MEMPROT_WRITE, NULL);
    memset(g_consts, 0, CONST_POOL_SIZE);
    uint32_t *p;
    uint64_t *q;
    float *f;
    p = (uint32_t *)(g_consts + CST_SIGN_PS * 32);
    for (int i = 0; i < 8; i++)
        p[i] = 0x80000000u;
    q = (uint64_t *)(g_consts + CST_SIGN_PD * 32);
    for (int i = 0; i < 4; i++)
        q[i] = 0x8000000000000000ULL;
    p = (uint32_t *)(g_consts + CST_SIGN_SS * 32);
    p[0] = 0x80000000u;
    q = (uint64_t *)(g_consts + CST_SIGN_SD * 32);
    q[0] = 0x8000000000000000ULL;
    p = (uint32_t *)(g_consts + CST_FOUR_D * 32);
    for (int i = 0; i < 8; i++)
        p[i] = 4;
    f = (float *)(g_consts + CST_TWO_PS * 32);
    for (int i = 0; i < 8; i++)
        f[i] = 2.0f;
    f = (float *)(g_consts + CST_ONE_PS * 32);
    for (int i = 0; i < 8; i++)
        f[i] = 1.0f;
    p = (uint32_t *)(g_consts + CST_31_D * 32);
    for (int i = 0; i < 8; i++)
        p[i] = 31;
    static const struct {
        const_t k;
        uint64_t v;
    } scal[] = { { CST_16, 16 }, { CST_32, 32 }, { CST_64, 64 },
                 { CST_31, 31 }, { CST_63, 63 }, { CST_127, 127 } };
    for (size_t i = 0; i < sizeof(scal) / sizeof(scal[0]); i++)
        *(uint64_t *)(g_consts + scal[i].k * 32) = scal[i].v;
    dr_memory_protect(g_consts, CONST_POOL_SIZE, DR_MEMPROT_READ);

    /* BZHI masks indexed by the 8-bit bit index: (1 << n) - 1, or all ones
     * for n >= operand size.  Low 2 GB so that [disp32 + reg*scale] works
     * without a base register; the optimization is skipped if unavailable. */
    /* Wine's preloader reserves the low address space for Windows
     * (0x110000-0x68000000 and 0x7f000000-0x7fff0000 in Wine 10; all of the
     * low 8 GB in newer versions) and loses what is already mapped there, so
     * in Wine processes the table is not used (BZHI takes the generic path).
     * Elsewhere it goes to 0x68000000..0x7f000000 rather than wherever
     * MAP_32BIT puts it. */
    const char *app = dr_get_application_name();
    bool wine = app != NULL && strncmp(app, "wine", 4) == 0;
    byte *t = NULL;
    for (ptr_uint_t hint = 0x7e000000; !wine && hint >= 0x68000000 && t == NULL;
         hint -= 0x100000) {
        byte *m = (byte *)dr_raw_mem_alloc(BZHI_TAB_SIZE, DR_MEMPROT_READ | DR_MEMPROT_WRITE,
                                           (void *)hint);
        if (m == NULL)
            continue;
        if ((ptr_uint_t)m >= 0x68000000 && (ptr_uint_t)m + BZHI_TAB_SIZE < 0x80000000ULL)
            t = m;
        else
            dr_raw_mem_free(m, BZHI_TAB_SIZE);
    }
    if (t != NULL && (ptr_uint_t)t + BZHI_TAB_SIZE < 0x80000000ULL) {
        uint64_t *m64 = (uint64_t *)t;
        uint32_t *m32 = (uint32_t *)(t + 256 * 8);
        for (int n = 0; n < 256; n++) {
            m64[n] = n >= 64 ? ~0ULL : (1ULL << n) - 1;
            m32[n] = n >= 32 ? ~0u : (uint32_t)((1ULL << n) - 1);
        }
        dr_memory_protect(t, BZHI_TAB_SIZE, DR_MEMPROT_READ);
        g_bzhi_tab64 = t;
        g_bzhi_tab32 = t + 256 * 8;
    }
}

/* ------------------------------------------------------------------ */
/* Emission                                                            */
/* ------------------------------------------------------------------ */
static bool
has_app_segment(instr_t *in)
{
    for (int i = 0; i < instr_num_srcs(in); i++) {
        opnd_t o = instr_get_src(in, i);
        if (opnd_is_far_memory_reference(o))
            return true;
    }
    for (int i = 0; i < instr_num_dsts(in); i++) {
        opnd_t o = instr_get_dst(in, i);
        if (opnd_is_far_memory_reference(o))
            return true;
    }
    return false;
}

static void
check_encodable(bbctx *c, instr_t *in)
{
    if (instr_is_label(in) || instr_is_encoding_possible(in))
        return;
    char buf[256];
    instr_disassemble_to_buffer(c->dc, in, buf, sizeof(buf));
    a2a_fatal("cannot encode replacement '%s' for app pc " PFX, buf, c->pc);
}

void
emit(bbctx *c, instr_t *in)
{
    instr_set_translation(in, c->pc);
    /* DR only mangles application instructions.  Operands that need
     * mangling (rip-relative data out of rel32 reach of the code cache, app
     * fs:/gs: segments, which DR redirects) therefore go in as app
     * instructions; everything else is meta with a translation so that a
     * fault is attributed to the original instruction. */
    bool app = !instr_is_label(in) &&
        (instr_has_rel_addr_reference(in) || has_app_segment(in));
    if (g_cfg.verify)
        check_encodable(c, in);
    if (app)
        instrlist_preinsert(c->bb, c->where, in);
    else
        instrlist_meta_preinsert(c->bb, c->where, in);
}

void
emit_tls(bbctx *c, instr_t *in)
{
    instr_set_translation(in, c->pc);
    if (g_cfg.verify)
        check_encodable(c, in);
    instrlist_meta_preinsert(c->bb, c->where, in);
}

/* ------------------------------------------------------------------ */
/* Block processing                                                    */
/* ------------------------------------------------------------------ */
/* Handlers that understand lazily assembled pairs in their sources. */
static bool
pair_aware(int kind)
{
    switch (kind) {
    case K_RENAME: /* decides itself (h_rename) */
    case K_SPLIT:
    case K_MPSADBW:
    case K_SHIFT:
    case K_PMOVX:
    case K_VSHIFT:
    case K_MOVMSKB:
    case K_BCAST:
    case K_BCASTF: return true;
    default: return false;
    }
}

/* True if `j` will be rewritten by a handler that reads ymm sources as
 * pairs (used to decide pair-producing loads). */
static bool
aware_reader(instr_t *j)
{
    const opinfo_t *oi = &g_optab[instr_get_opcode(j)];
    switch (oi->kind) {
    case K_SPLIT:
    case K_MPSADBW:
    case K_SHIFT:
    case K_VSHIFT:
    case K_MOVMSKB: return needs_rewrite(j, oi);
    case K_RENAME: return instr_get_opcode(j) == OP_vextracti128;
    default: return false;
    }
}

static handler_fn
handler_for(int kind)
{
    switch (kind) {
    case K_RENAME: return h_rename;
    case K_SPLIT:
    case K_MPSADBW: return h_split;
    case K_SHIFT: return h_shift;
    case K_PMOVX: return h_pmovx;
    case K_MOVMSKB: return h_movmskb;
    case K_MOVNTDQA: return h_movntdqa;
    case K_BCAST: return h_bcast;
    case K_BCASTF: return h_bcastf;
    case K_PERMQ: return h_permq;
    case K_PERMD: return h_permd;
    case K_VSHIFT: return h_vshift;
    case K_FMA: return h_fma;
    case K_BMI: return h_bmi;
    case K_CPUID: return h_cpuid;
    case K_GATHER: return h_gather;
    default: return NULL;
    }
}

static bool
is_evex(instr_t *in)
{
    /* EVEX is the 0x62 escape in 64-bit mode (after segment/address-size
     * prefixes); also catch it by operands when raw bytes are unavailable. */
    if (instr_raw_bits_valid(in)) {
        byte *b = instr_get_raw_bits(in);
        uint len = instr_length(GLOBAL_DCONTEXT, in), i = 0;
        while (i < len && (b[i] == 0x67 || b[i] == 0x64 || b[i] == 0x65 || b[i] == 0x2e ||
                           b[i] == 0x3e || b[i] == 0x26 || b[i] == 0x36))
            i++;
        if (i < len && b[i] == 0x62)
            return true;
    }
    for (int k = 0; k < 2; k++) {
        int n = k ? instr_num_dsts(in) : instr_num_srcs(in);
        for (int i = 0; i < n; i++) {
            opnd_t o = k ? instr_get_dst(in, i) : instr_get_src(in, i);
            if (!opnd_is_reg(o))
                continue;
            reg_id_t r = opnd_get_reg(o);
            if ((r >= DR_REG_ZMM0 && r <= DR_REG_ZMM31) ||
                (r >= DR_REG_XMM16 && r <= DR_REG_XMM31) ||
                (r >= DR_REG_YMM16 && r <= DR_REG_YMM31) ||
                (r >= DR_REG_K0 && r <= DR_REG_K7))
                return true;
        }
    }
    return false;
}

static void
report_unhandled(void *dc, instr_t *in, const char *why)
{
    app_pc pc = instr_get_app_pc(in);
    char dis[160], bytes[64];
    instr_disassemble_to_buffer(dc, in, dis, sizeof(dis));
    int len = instr_length(dc, in), n = 0;
    bytes[0] = 0;
    for (int i = 0; i < len && i < 15; i++)
        n += dr_snprintf(bytes + n, sizeof(bytes) - n, "%02x ", pc[i]);
    module_data_t *m = dr_lookup_module(pc);
    dr_fprintf(STDERR, "avx2_to_avx1: %s: " PFX " %s+0x%lx: %s| %s\n", why, pc,
               m != NULL ? dr_module_preferred_name(m) : "?",
               m != NULL ? (unsigned long)(pc - m->start) : 0UL, bytes, dis);
    if (m != NULL)
        dr_free_module_data(m);
}

/* Returns false if the block still contains something Ivy Bridge cannot run. */
static void
verify_block(void *dc, instrlist_t *bb)
{
    for (instr_t *in = instrlist_first(bb); in != NULL; in = instr_get_next(in)) {
        if (instr_is_label(in) || !instr_opcode_valid(in))
            continue;
        int op = instr_get_opcode(in);
        const opinfo_t *oi = &g_optab[op];
        bool bad = false;
        if (oi->kind == K_CPUID)
            continue;
        if (is_evex(in))
            continue; /* reported as unhandled, never produced by us */
        if (oi->kind != K_NONE && needs_rewrite(in, oi))
            bad = true;
        if (bad) {
            char dis[160];
            instr_disassemble_to_buffer(dc, in, dis, sizeof(dis));
            a2a_fatal("-verify: '%s' (%s) left in block, xl8 " PFX, dis,
                      instr_is_meta(in) ? "meta" : "app", instr_get_app_pc(in));
        }
    }
}

static void
insert_exec_counter(bbctx *c, int op)
{
    /* load/lea/store: leaves the flags alone (not atomic: approximate under
     * contention, which is fine for a profile) */
    reg_id_t r = gpr_reserve_any(c, c->where);
    opnd_t cnt = opnd_create_rel_addr(&g_exec_count[op], OPSZ_8);
    emit_tls(c, INSTR_CREATE_mov_ld(c->dc, opnd_create_reg(r), cnt));
    emit_tls(c, INSTR_CREATE_lea(c->dc, opnd_create_reg(r),
                                 opnd_create_base_disp(r, DR_REG_NULL, 0, 1, OPSZ_lea)));
    emit_tls(c, INSTR_CREATE_mov_st(c->dc, cnt, opnd_create_reg(r)));
    gpr_unreserve(c, r);
}

void
diag_set(void *drcontext, app_pc tag, app_pc pc, const char *stage)
{
    per_thread_t *pt = (per_thread_t *)drmgr_get_tls_field(drcontext, g_tls_idx);
    if (pt == NULL)
        return;
    if (tag != NULL)
        pt->diag_tag = tag;
    pt->diag_pc = pc;
    pt->diag_stage = stage;
}

/* Prints where the client was when one of its own faults happened, so that a
 * report from a program we cannot run here pinpoints the instruction. */
static void
diag_report(void *dc, const char *what)
{
    per_thread_t *pt = (per_thread_t *)drmgr_get_tls_field(dc, g_tls_idx);
    app_pc tag = pt != NULL ? (app_pc)pt->diag_tag : NULL;
    app_pc pc = pt != NULL ? (app_pc)pt->diag_pc : NULL;
    const char *stage = pt != NULL && pt->diag_stage != NULL ? (const char *)pt->diag_stage : "?";
    dr_fprintf(STDERR, "avx2_to_avx1: INTERNAL ERROR in %s (stage: %s)\n", what, stage);
    module_data_t *m = tag != NULL ? dr_lookup_module(tag) : NULL;
    dr_fprintf(STDERR, "  block " PFX " %s+0x%lx\n", tag,
               m != NULL ? dr_module_preferred_name(m) : "?",
               m != NULL ? (unsigned long)(tag - m->start) : 0UL);
    if (m != NULL)
        dr_free_module_data(m);
    if (pc != NULL) {
        instr_t in;
        instr_init(dc, &in);
        char dis[160] = "<undecodable>";
        bool ok = false;
        DR_TRY_EXCEPT(dc, { ok = decode(dc, pc, &in) != NULL; }, { ok = false; });
        if (ok)
            instr_disassemble_to_buffer(dc, &in, dis, sizeof(dis));
        instr_free(dc, &in);
        byte bytes[16];
        size_t got = 0;
        dr_safe_read(pc, sizeof(bytes), bytes, &got);
        char hex[64] = "";
        int n = 0;
        for (size_t i = 0; i < got && i < 15; i++)
            n += dr_snprintf(hex + n, sizeof(hex) - n, "%02x ", bytes[i]);
        dr_fprintf(STDERR, "  instruction " PFX ": %s| %s\n", pc, hex, dis);
    }
    dr_fprintf(STDERR, "  client options: please include this whole message in the report\n");
}

static dr_emit_flags_t event_app2app_impl(void *dc, void *tag, instrlist_t *bb,
                                          bool for_trace, bool translating);

static volatile uint64 g_xlate_cycles, g_xlate_calls;

static dr_emit_flags_t
event_app2app(void *dc, void *tag, instrlist_t *bb, bool for_trace, bool translating)
{
    volatile dr_emit_flags_t res = DR_EMIT_DEFAULT;
    uint64 t0 = g_cfg.stats ? __builtin_ia32_rdtsc() : 0;
    diag_set(dc, (app_pc)tag, NULL, "scan");
    DR_TRY_EXCEPT(dc, { res = event_app2app_impl(dc, tag, bb, for_trace, translating); },
                  {
                      diag_report(dc, "basic-block translation");
                      dr_abort();
                  });
    diag_set(dc, NULL, NULL, "idle");
    if (g_cfg.stats) {
        dr_atomic_add64_return_sum((volatile int64 *)&g_xlate_cycles,
                                   (int64)(__builtin_ia32_rdtsc() - t0));
        dr_atomic_add64_return_sum((volatile int64 *)&g_xlate_calls, 1);
    }
    return res;
}

static dr_emit_flags_t
event_app2app_impl(void *dc, void *tag, instrlist_t *bb, bool for_trace, bool translating)
{
    /* Pass 1: O(1) table lookups only; most blocks need nothing. */
    bool any = false;
    int n = 0;
    for (instr_t *in = instrlist_first_app(bb); in != NULL; in = instr_get_next_app(in)) {
        n++;
        const opinfo_t *oi = &g_optab[instr_get_opcode(in)];
        if (oi->kind == K_NONE)
            continue;
        if (oi->kind == K_CPUID && g_cfg.cpuid == CPUID_NATIVE)
            continue;
        if (needs_rewrite(in, oi))
            any = true;
    }
    if (!for_trace && !translating)
        __sync_fetch_and_add(&g_bb_count, 1);
    if (!any && !g_cfg.trace_unhandled && g_cfg.unhandled == UNH_PASS)
        return DR_EMIT_DEFAULT;

    bbctx ctx;
    bbctx *c = &ctx;
    memset(c, 0, sizeof(*c));
    c->dc = dc;
    c->bb = bb;
    c->for_trace = for_trace;
    c->translating = translating;

    for (instr_t *in = instrlist_first(bb); in != NULL; in = instr_get_next(in)) {
        if (instr_is_label(in))
            continue;
        if (instr_is_cti(in) && in != instrlist_last_app(bb))
            c->complex_cf = true;
    }
    if (n == 0)
        return DR_EMIT_DEFAULT;

    c->n = n;
    size_t asz = (size_t)n * (4 * sizeof(uint16_t) + sizeof(uint));
    byte *arrays = (byte *)dr_thread_alloc(dc, asz);
    c->fl_after = (uint *)arrays; /* first: keeps the uint array aligned */
    c->use = (uint16_t *)(c->fl_after + n);
    c->def = c->use + n;
    c->live_after = c->def + n;
    c->gpr_after = c->live_after + n;
    diag_set(dc, NULL, NULL, "liveness");
    liveness_compute(c);
    temps_bb_begin(c);
    /* GPRs of the original instructions: replaced instructions (e.g. a
     * slow-path call) may read registers the emitted code never names. */
    c->app_gpr_use = 0;
    for (instr_t *in = instrlist_first_app(bb); in != NULL; in = instr_get_next_app(in)) {
        for (reg_id_t r = DR_REG_RAX; r <= DR_REG_R15; r++) {
            if (instr_uses_reg(in, r))
                c->app_gpr_use |= (uint16_t)(1u << (r - DR_REG_RAX));
        }
    }
    {
        instr_t *last = instrlist_last(bb);
        (void)last;
        c->is_loop = loop_shape_ok(c, (app_pc)tag);
        loop_hoist_invariants(c, (app_pc)tag, aware_reader);
    }

    bool touched = false;
    instr_t *next;
    c->idx = 0;
    for (instr_t *in = instrlist_first_app(bb); in != NULL; in = next, c->idx++) {
        next = instr_get_next_app(in);
        int op = instr_get_opcode(in);
        const opinfo_t *oi = &g_optab[op];
        bool rewrite = oi->kind != K_NONE &&
            oi->kind != K_UNSUPPORTED && needs_rewrite(in, oi) &&
            !(oi->kind == K_CPUID && g_cfg.cpuid == CPUID_NATIVE) && !is_evex(in);
        c->where = in;
        c->pc = instr_get_app_pc(in);
        diag_set(dc, NULL, c->pc, "translate");
        c->simd_live = c->live_after[c->idx];
        c->gpr_live = c->gpr_after[c->idx];
        if (c->gspill_used != 0)
            a2a_fatal("GPR spill slot leaked before " PFX, c->pc);
        c->gpr_taken = 0;
        c->fl_live = c->fl_after[c->idx];
        /* lazy-ymm moves: stores of pairs, loads that feed split operations */
        int pair_mv = 0;
        if (!rewrite && pair_store_candidate(c, in))
            pair_mv = 1;
        else if (!rewrite && pair_load_candidate(c, in, aware_reader))
            pair_mv = 2;
        temps_before_instr(c, in, rewrite || pair_mv != 0);

        if (pair_mv != 0) {
            instr_t *label_pos = instr_get_prev(in);
            bool ok = pair_mv == 1 ? h_pair_store(c, in) : h_pair_load(c, in);
            if (!ok) {
                pairs_materialize_mask(c, c->use[c->idx]);
                continue;
            }
            touched = true;
            if (pair_mv == 2) {
                /* pair_set() recorded the new pair; nothing else to drop */
            }
            if (next == NULL) {
                instr_t *nop = INSTR_CREATE_nop(dc);
                instr_set_translation(nop, c->pc);
                instrlist_preinsert(bb, in, nop);
            }
            if (g_cfg.emul_markers) {
                emulated_instr_t emu;
                emu.size = sizeof(emu);
                emu.pc = c->pc;
                emu.instr = in;
                emu.flags = (dr_emulate_options_t)0;
                instr_t *first = label_pos == NULL ? instrlist_first(bb)
                                                   : instr_get_next(label_pos);
                drmgr_insert_emulation_start(dc, bb, first, &emu);
                drmgr_insert_emulation_end(dc, bb, in);
                instrlist_remove(bb, in);
            } else {
                instrlist_remove(bb, in);
                instr_destroy(dc, in);
            }
            continue;
        }

        if (!rewrite) {
            bool unsup = oi->kind == K_UNSUPPORTED || is_evex(in);
            if (unsup) {
                if (!for_trace && !translating) {
                    __sync_fetch_and_add(&g_unhandled_count[op], 1);
                    if (g_cfg.trace_unhandled)
                        report_unhandled(dc, in, "unhandled instruction");
                }
                if (g_cfg.unhandled == UNH_ABORT) {
                    report_unhandled(dc, in, "aborting on unhandled instruction");
                    dr_abort();
                } else if (g_cfg.unhandled == UNH_UD2) {
                    instr_t *ud = INSTR_CREATE_ud2(dc);
                    instr_set_translation(ud, c->pc);
                    instrlist_meta_preinsert(bb, in, ud);
                }
            }
            continue;
        }

        handler_fn fn = handler_for(oi->kind);
        c->pair_hint = false;
        if (op == OP_vinserti128 && opnd_is_reg(instr_get_dst(in, 0))) {
            int dr = simd_idx(opnd_get_reg(instr_get_dst(in, 0)));
            for (instr_t *j = next; j != NULL; j = instr_get_next_app(j)) {
                uint16_t u, df, kl;
                simd_summarize(j, &u, &df, &kl);
                if (!(u & (1u << dr)))
                    continue;
                int jop = instr_get_opcode(j);
                c->pair_hint = !(kl & (1u << dr)) &&
                    (aware_reader(j) || jop == OP_vpand || jop == OP_vpandn ||
                     jop == OP_vpor || jop == OP_vpxor);
                break;
            }
        }
        if (!pair_aware(oi->kind))
            pairs_materialize_mask(c, c->use[c->idx]);
        instr_t *label_pos = instr_get_prev(in);
        if (g_cfg.profile)
            insert_exec_counter(c, op);
        bool ok = fn != NULL && fn(c, in, oi);
        if (!ok) {
            /* left untranslated: it must see assembled registers */
            pairs_materialize_mask(c, c->use[c->idx]);
            if (!for_trace && !translating) {
                __sync_fetch_and_add(&g_unhandled_count[op], 1);
                if (g_cfg.trace_unhandled || oi->kind != K_CPUID)
                    report_unhandled(dc, in, "no translation for this form");
            }
            continue;
        }
        touched = true;
        /* A destination that got no new pair from the handler was written
         * as a whole: its old pair (if any) is gone. */
        for (int r = 0; r < 16; r++) {
            if ((c->def[c->idx] & (1u << r)) && !(c->pair_made & (1u << r)))
                pair_drop(c, r);
        }
        if (!for_trace && !translating)
            __sync_fetch_and_add(&g_xlate_count[op], 1);
        if (c->where == NULL)
            continue; /* rewritten in place (K_RENAME) */

        if (next == NULL && !instr_is_cti(in)) {
            /* The block falls through and its last app instruction is about
             * to disappear.  DR derives the fall-through address from the
             * translation of the LAST APP instruction (decode_next_pc(xl8)),
             * so without one it would resume at - and re-execute - the
             * instruction we replaced.  Leave an app-level NOP carrying the
             * original translation at the end of the sequence. */
            instr_t *nop = INSTR_CREATE_nop(dc);
            instr_set_translation(nop, c->pc);
            instrlist_preinsert(bb, in, nop);
        }
        /* Replace the original: [emulation start] sequence [emulation end]. */
        if (g_cfg.emul_markers) {
            emulated_instr_t emu;
            emu.size = sizeof(emu);
            emu.pc = c->pc;
            emu.instr = in;
            emu.flags = (dr_emulate_options_t)0;
            instr_t *first = label_pos == NULL ? instrlist_first(bb)
                                               : instr_get_next(label_pos);
            drmgr_insert_emulation_start(dc, bb, first, &emu);
            drmgr_insert_emulation_end(dc, bb, in);
            instrlist_remove(bb, in); /* now owned by the start label */
        } else {
            instrlist_remove(bb, in);
            instr_destroy(dc, in);
        }
    }
    diag_set(dc, NULL, NULL, "block end");
    temps_bb_end(c);
    diag_set(dc, NULL, NULL, "loop parking");
    if (touched)
        loop_park(c, (app_pc)tag);
    dr_thread_free(dc, arrays, asz);
    if (touched && !for_trace && !translating)
        __sync_fetch_and_add(&g_bb_touched, 1);
    if (g_cfg.verify)
        verify_block(dc, bb);
    if (touched && op_dump.get_value() && !for_trace && !translating) {
        dr_fprintf(STDERR, "---- rewritten block (tag " PFX ")\n", tag);
        instrlist_disassemble(dc, (app_pc)tag, bb, STDERR);
    }
    return DR_EMIT_DEFAULT;
}

static bool
restore_state_guarded(void *dc, bool restore_memory, dr_restore_state_info_t *info)
{
    volatile bool res = true;
    DR_TRY_EXCEPT(dc, { res = temps_restore_state(dc, restore_memory, info); },
                  {
                      dr_fprintf(STDERR,
                                 "avx2_to_avx1: INTERNAL ERROR in state restoration, fragment "
                                 PFX " pc " PFX "\n",
                                 info->fragment_info.cache_start_pc,
                                 info->raw_mcontext != NULL ? info->raw_mcontext->pc : NULL);
                      dr_abort();
                  });
    return res;
}

/* ------------------------------------------------------------------ */
/* Threads, exit                                                       */
/* ------------------------------------------------------------------ */
/* Wine (ntdll, x86-64) switches the FS base between Linux and Windows with
 * WRFSBASE when the kernel reports FSGSBASE (AT_HWCAP2 bit 1).  Those writes
 * are invisible to DynamoRIO, which keeps its own idea of the application's
 * FS base for switching to the client's private libraries; the thread then
 * runs with a stale base and the process dies ("default action in native
 * thread").  Clearing the bit in the initial auxiliary vector, before ld.so
 * reads it, makes Wine use its arch_prctl/selector path, which DynamoRIO
 * follows.  Programs that do not use WRFSBASE are not affected. */
static void
hide_fsgsbase(void *drcontext)
{
    static bool done;
    if (done || !g_cfg.hide_fsgsbase)
        return;
    done = true;
    (void)drcontext;
    /* initial stack pointer (argc) = field 28 "startstack" of /proc/self/stat */
    file_t f = dr_open_file("/proc/self/stat", DR_FILE_READ);
    if (f == INVALID_FILE)
        return;
    char buf[1024];
    ssize_t n = dr_read_file(f, buf, sizeof(buf) - 1);
    dr_close_file(f);
    if (n <= 0)
        return;
    buf[n] = 0;
    char *q = strrchr(buf, ')'); /* comm may contain spaces */
    if (q == NULL)
        return;
    int field = 2;
    unsigned long long start = 0;
    for (char *t = q + 1; *t != 0; t++) {
        if (*t == ' ') {
            field++;
            if (field == 28) {
                start = strtoull(t + 1, NULL, 10);
                break;
            }
        }
    }
    if (start == 0)
        return;
    reg_t *sp = (reg_t *)(ptr_uint_t)start;
    reg_t argc;
    if (!dr_safe_read(sp, sizeof(argc), &argc, NULL) || argc > 100000)
        return;
    reg_t *p = sp + 1 + argc + 1; /* envp */
    for (int i = 0; i < 100000; i++, p++) {
        reg_t v;
        if (!dr_safe_read(p, sizeof(v), &v, NULL))
            return;
        if (v == 0)
            break;
    }
    p++; /* auxv */
    for (int i = 0; i < 64; i++, p += 2) {
        reg_t kv[2];
        if (!dr_safe_read(p, sizeof(kv), kv, NULL) || kv[0] == 0 /* AT_NULL */)
            return;
        if (kv[0] == 26 /* AT_HWCAP2 */ && (kv[1] & 2)) {
            reg_t nv = kv[1] & ~(reg_t)2;
            dr_safe_write(p + 1, sizeof(nv), &nv, NULL);
            return;
        }
    }
}

static void
event_thread_init(void *drcontext)
{
    per_thread_t *pt = (per_thread_t *)dr_thread_alloc(drcontext, sizeof(per_thread_t));
    memset(pt, 0, sizeof(*pt));
    pt->tls_base = (byte *)dr_get_dr_segment_base(g_tls_seg) + g_tls_offs;
    slowpath_thread_init(drcontext, pt);
    *(emu_area_t **)(pt->tls_base + TLS_AREA * sizeof(void *)) = pt->area;
    drmgr_set_tls_field(drcontext, g_tls_idx, pt);
}

static void
event_thread_exit(void *drcontext)
{
    per_thread_t *pt = (per_thread_t *)drmgr_get_tls_field(drcontext, g_tls_idx);
    if (pt == NULL)
        return;
    slowpath_thread_exit(drcontext, pt);
    dr_thread_free(drcontext, pt, sizeof(per_thread_t));
}

static void
print_stats(void)
{
    static const char *const kinds[K_COUNT] = {
        "none", "rename", "split", "shift", "mpsadbw", "pmovx", "movmskb", "movntdqa",
        "bcast", "bcastf", "permq", "permd", "vshift", "gather", "fma", "bmi",
        "cpuid", "unsupported"
    };
    dr_fprintf(STDERR, "avx2_to_avx1 statistics (counted at translation time)\n");
    dr_fprintf(STDERR, "  basic blocks built: %u, with rewrites: %u\n", g_bb_count,
               g_bb_touched);
    dr_fprintf(STDERR, "  client translation time: %llu Mcycles in %llu calls (%llu cycles/call)\n",
               (unsigned long long)(g_xlate_cycles / 1000000),
               (unsigned long long)g_xlate_calls,
               (unsigned long long)(g_xlate_calls ? g_xlate_cycles / g_xlate_calls : 0));
    dr_fprintf(STDERR, "  %-16s %-10s %10s %14s\n", "opcode", "kind", "translated",
               g_cfg.profile ? "executed" : "");
    for (int op = OP_FIRST; op <= OP_LAST; op++) {
        if (g_xlate_count[op] == 0)
            continue;
        if (g_cfg.profile)
            dr_fprintf(STDERR, "  %-16s %-10s %10u %14llu\n", decode_opcode_name(op),
                       kinds[g_optab[op].kind], g_xlate_count[op],
                       (unsigned long long)g_exec_count[op]);
        else
            dr_fprintf(STDERR, "  %-16s %-10s %10u\n", decode_opcode_name(op),
                       kinds[g_optab[op].kind], g_xlate_count[op]);
    }
    for (int op = OP_FIRST; op <= OP_LAST; op++) {
        if (g_unhandled_count[op] != 0)
            dr_fprintf(STDERR, "  UNHANDLED %-16s %10u\n", decode_opcode_name(op),
                       g_unhandled_count[op]);
    }
}

static void
event_exit(void)
{
    if (g_cfg.stats || g_cfg.profile)
        print_stats();
    slowpath_exit();
    dr_custom_free(NULL, (dr_alloc_flags_t)(DR_ALLOC_NON_HEAP | DR_ALLOC_CACHE_REACHABLE),
                   g_consts, CONST_POOL_SIZE);
    if (g_bzhi_tab64 != NULL)
        dr_raw_mem_free(g_bzhi_tab64, BZHI_TAB_SIZE);
    dr_raw_tls_cfree(g_tls_offs, TLS_NUM_SLOTS);
    drmgr_unregister_tls_field(g_tls_idx);
    drmgr_exit();
}

/* ------------------------------------------------------------------ */
/* Configuration                                                       */
/* ------------------------------------------------------------------ */
static bool
parse_cpuid_mode(const char *s, cpuid_mode_t *out)
{
    if (strcmp(s, "native") == 0)
        *out = CPUID_NATIVE;
    else if (strcmp(s, "spoof") == 0)
        *out = CPUID_SPOOF;
    else if (strcmp(s, "mask") == 0)
        *out = CPUID_MASK;
    else
        return false;
    return true;
}

/* avx2_to_avx1.conf: "<process name> <mode>" per line, '#' starts a comment. */
static cpuid_mode_t
cpuid_mode_from_conf(const char *path_opt)
{
    char path[MAXIMUM_PATH];
    if (path_opt[0] != 0) {
        dr_snprintf(path, sizeof(path), "%s", path_opt);
    } else {
        dr_snprintf(path, sizeof(path), "%s", dr_get_client_path(g_id));
        char *slash = strrchr(path, '/');
        if (slash != NULL)
            dr_snprintf(slash + 1, sizeof(path) - (slash + 1 - path), "avx2_to_avx1.conf");
    }
    path[sizeof(path) - 1] = 0;
    cpuid_mode_t mode = CPUID_NATIVE;
    file_t f = dr_open_file(path, DR_FILE_READ);
    if (f == INVALID_FILE)
        return mode;
    uint64 size = 0;
    if (dr_file_size(f, &size) && size > 0 && size < 1024 * 1024) {
        char *buf = (char *)dr_global_alloc((size_t)size + 1);
        ssize_t got = dr_read_file(f, buf, (size_t)size);
        if (got > 0) {
            buf[got] = 0;
            const char *app = dr_get_application_name();
            char *line = buf;
            while (line != NULL && *line != 0) {
                char *nl = strchr(line, '\n');
                if (nl != NULL)
                    *nl = 0;
                char name[256], m[32];
                if (line[0] != '#' && dr_sscanf(line, "%255s %31s", name, m) == 2) {
                    cpuid_mode_t parsed;
                    if ((strcmp(name, app) == 0 || strcmp(name, "*") == 0) &&
                        parse_cpuid_mode(m, &parsed))
                        mode = parsed;
                }
                line = nl != NULL ? nl + 1 : NULL;
            }
        }
        dr_global_free(buf, (size_t)size + 1);
    }
    dr_close_file(f);
    return mode;
}

static void
config_init(int argc, const char *argv[])
{
    std::string err;
    if (!droption_parser_t::parse_argv(DROPTION_SCOPE_CLIENT, argc, argv, &err, NULL))
        a2a_fatal("option error: %s\n%s", err.c_str(),
                  droption_parser_t::usage_short(DROPTION_SCOPE_CLIENT).c_str());
    const std::string fma = op_fma_mode.get_value();
    if (fma == "fast")
        g_cfg.fma = FMA_FAST;
    else if (fma == "exact")
        g_cfg.fma = FMA_EXACT;
    else
        a2a_fatal("bad -fma_mode '%s'", fma.c_str());

    const std::string cm = op_cpuid_mode.get_value();
    if (cm == "auto")
        g_cfg.cpuid = cpuid_mode_from_conf(op_conf.get_value().c_str());
    else if (!parse_cpuid_mode(cm.c_str(), &g_cfg.cpuid))
        a2a_fatal("bad -cpuid_mode '%s'", cm.c_str());

    const std::string lv = op_liveness.get_value();
    if (lv == "none")
        g_cfg.live = LIVE_NONE;
    else if (lv == "scan")
        g_cfg.live = LIVE_SCAN;
    else if (lv == "abi")
        g_cfg.live = LIVE_ABI;
    else
        a2a_fatal("bad -liveness '%s'", lv.c_str());

    const std::string un = op_unhandled.get_value();
    if (un == "pass")
        g_cfg.unhandled = UNH_PASS;
    else if (un == "abort")
        g_cfg.unhandled = UNH_ABORT;
    else if (un == "ud2")
        g_cfg.unhandled = UNH_UD2;
    else
        a2a_fatal("bad -unhandled '%s'", un.c_str());

    {
        /* -debug_native_ops: drop table entries so those opcodes pass through */
        std::string list = op_native_ops.get_value() + ",";
        size_t pos = 0, comma;
        while ((comma = list.find(',', pos)) != std::string::npos) {
            std::string name = list.substr(pos, comma - pos);
            pos = comma + 1;
            for (int op = OP_FIRST; op <= OP_LAST && !name.empty(); op++) {
                if (name == decode_opcode_name(op))
                    g_optab[op].kind = K_NONE;
            }
        }
    }
    g_cfg.lookahead = op_lookahead.get_value();
    g_cfg.stats = op_stats.get_value();
    g_cfg.profile = op_profile.get_value();
    g_cfg.trace_unhandled = op_trace_unhandled.get_value();
    g_cfg.verify = op_verify.get_value();
    g_cfg.emul_markers = !op_no_emul.get_value();
    g_cfg.hi_cache = !op_no_hi_cache.get_value();
    g_cfg.inplace = !op_no_inplace.get_value();
    g_cfg.lazy_spill = !op_no_lazy.get_value();
    g_cfg.loop_park = !op_no_loop_park.get_value();
    g_cfg.lazy_ymm = !op_no_lazy_ymm.get_value();
    g_cfg.hoist = !op_no_hoist.get_value();
    g_cfg.cpuid_libc_spoof = op_cpuid_libc_spoof.get_value();
    g_cfg.hide_fsgsbase = !op_no_hide_fsgsbase.get_value();
    g_cfg.shx_sse = !op_no_shx_sse.get_value();
    g_cfg.vshl_mul = !op_no_vshl_mul.get_value();
    hide_fsgsbase(NULL);
}

} /* namespace a2a */

DR_EXPORT void
dr_client_main(client_id_t id, int argc, const char *argv[])
{
    using namespace a2a;
    dr_set_client_name("avx2_to_avx1", "https://github.com/DynamoRIO/dynamorio/issues");
    g_id = id;
    if (!drmgr_init())
        a2a_fatal("drmgr_init failed");
    optable_init();
    config_init(argc, argv);

    /* Up to 4 GPR scratch registers + rax/rcx/rdx exact reservations can be
     * alive at once (BZHI/MULX/slow path), plus one slot for aflags. */
    if (!dr_raw_tls_calloc(&g_tls_seg, &g_tls_offs, TLS_NUM_SLOTS, 0))
        a2a_fatal("dr_raw_tls_calloc failed");
    g_tls_idx = drmgr_register_tls_field();
    if (g_tls_idx < 0)
        a2a_fatal("drmgr_register_tls_field failed");

    consts_init();
    slowpath_init();
    temps_init();

    /* Run before other clients' app2app passes so they see AVX1 code. */
    drmgr_priority_t pri = { sizeof(pri), "avx2_to_avx1", NULL, NULL, -1000 };
    if (!drmgr_register_bb_app2app_event(event_app2app, &pri) ||
        !drmgr_register_thread_init_event(event_thread_init) ||
        !drmgr_register_thread_exit_event(event_thread_exit) ||
        !drmgr_register_restore_state_ex_event(restore_state_guarded))
        a2a_fatal("event registration failed");
    dr_register_exit_event(event_exit);
}
