/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* BMI1 / BMI2 / LZCNT / MOVBE / ADX and CPUID.
 *
 * GPR scratch registers come from gpr_reserve_*() below and the arithmetic
 * flags travel through a private TLS slot; temps_restore_state() undoes both
 * on faults.  Rules shared by all sequences:
 *  - a memory source is read exactly once, by the FIRST emitted instruction
 *    that modifies anything, so a fault observes the original state;
 *  - EFLAGS: instructions that do not write flags (MULX, RORX, SARX, SHLX,
 *    SHRX, PDEP, PEXT, MOVBE) save the flags only when the block
 *    liveness says some flag is live; instructions that define flags
 *    reproduce every *defined* flag exactly when it is live (flags left
 *    "undefined" by the SDM are not reproduced).
 */
#include "common.h"

namespace a2a {

#define R(reg) opnd_create_reg(reg)
#define IMM32(v) opnd_create_immed_int((ptr_int_t)(v), OPSZ_4)
#define IMM8(v) opnd_create_immed_int((ptr_int_t)(int8_t)(v), OPSZ_1)

static inline instr_t *
cmovcc(void *dc, int op, opnd_t d, opnd_t s)
{
    /* INSTR_CREATE_cmovcc() does not compile as C++ (int -> enum). */
    instr_t *in = instr_create_1dst_1src(dc, op, d, s);
    instr_set_predicate(in, (dr_pred_type_t)(DR_PRED_O + (op - OP_cmovo)));
    return in;
}

static inline reg_id_t
sized(reg_id_t r, opnd_size_t sz)
{
    return reg_resize_to_opsz(r, sz);
}

static inline reg_id_t
r64(reg_id_t r)
{
    return reg_to_pointer_sized(r);
}

/* ------------------------------------------------------------------ */
/* GPR scratch registers (own allocator; drreg is not used)            */
/* ------------------------------------------------------------------ */
/* A register that is neither used by the instruction being replaced nor live
 * after it is handed out for free.  Otherwise its application value is saved
 * in one of our TLS slots (TLS_GSPILL0..) and put back by gpr_unreserve();
 * temps_restore_state() recognises these spills, so a fault or a thread
 * suspension in between sees the application value.  rax/rcx/rdx are kept
 * out of the "any"/"dead" pools: sequences ask for them by name (flags via
 * LAHF, shift counts in CL, MULX in RDX:RAX).  Preference: registers least
 * likely to be wanted later. */
static const reg_id_t k_private_order[] = { DR_REG_R11, DR_REG_R10, DR_REG_R9,
                                            DR_REG_R8,  DR_REG_RSI, DR_REG_RDI,
                                            DR_REG_RBX, DR_REG_RBP, DR_REG_R12,
                                            DR_REG_R13, DR_REG_R14, DR_REG_R15 };

static inline uint16_t
gbit(reg_id_t r)
{
    return (uint16_t)(1u << (r - DR_REG_RAX));
}

static reg_id_t
gpr_take_private(bbctx *c, instr_t *orig, bool abcd_only)
{
    for (size_t i = 0; i < sizeof(k_private_order) / sizeof(k_private_order[0]); i++) {
        reg_id_t r = k_private_order[i];
        if (abcd_only && r != DR_REG_RBX)
            continue;
        if ((c->gpr_live & gbit(r)) || (c->gpr_taken & gbit(r)) || instr_uses_reg(orig, r))
            continue;
        c->gpr_taken |= gbit(r);
        return r;
    }
    return DR_REG_NULL;
}

static void
gpr_spill(bbctx *c, reg_id_t r)
{
    for (int k = 0; k < A2A_NUM_GPR_SLOTS; k++) {
        if (c->gspill_used & (1u << k))
            continue;
        c->gspill_used |= (uint8_t)(1u << k);
        c->gspill_of[r - DR_REG_RAX] = (int8_t)(k + 1);
        emit_tls(c, INSTR_CREATE_mov_st(c->dc, tls_opnd(TLS_GSPILL0 + k, OPSZ_8), R(r)));
        return;
    }
    char dis[160];
    instr_disassemble_to_buffer(c->dc, c->where, dis, sizeof(dis));
    a2a_fatal("out of GPR spill slots at " PFX " (%s)", c->pc, dis);
}

reg_id_t
gpr_reserve_any(bbctx *c, instr_t *orig, bool abcd_only)
{
    reg_id_t out = gpr_take_private(c, orig, abcd_only);
    if (out != DR_REG_NULL)
        return out;
    static const reg_id_t abcd[] = { DR_REG_RBX, DR_REG_RAX, DR_REG_RCX, DR_REG_RDX };
    size_t n = abcd_only ? 4 : sizeof(k_private_order) / sizeof(k_private_order[0]);
    for (size_t i = 0; i < n; i++) {
        reg_id_t r = abcd_only ? abcd[i] : k_private_order[i];
        if ((c->gpr_taken & gbit(r)) || instr_uses_reg(orig, r))
            continue;
        c->gpr_taken |= gbit(r);
        if (c->gpr_live & gbit(r))
            gpr_spill(c, r);
        return r;
    }
    a2a_fatal("no GPR scratch available at " PFX, c->pc);
    return DR_REG_NULL;
}

bool
gpr_reserve_dead(bbctx *c, instr_t *orig, reg_id_t *out)
{
    *out = gpr_take_private(c, orig, false);
    return *out != DR_REG_NULL;
}

void
gpr_reserve_exact(bbctx *c, reg_id_t r)
{
    r = reg_to_pointer_sized(r);
    if (c->gpr_taken & gbit(r))
        a2a_fatal("GPR %s reserved twice at " PFX, get_register_name(r), c->pc);
    c->gpr_taken |= gbit(r);
    /* the instruction may read it: keep the application value around */
    if ((c->gpr_live & gbit(r)) || instr_uses_reg(c->where, r))
        gpr_spill(c, r);
}

void
gpr_unreserve(bbctx *c, reg_id_t r)
{
    r = reg_to_pointer_sized(r);
    c->gpr_taken &= (uint16_t)~gbit(r);
    int k = c->gspill_of[r - DR_REG_RAX] - 1;
    if (k < 0)
        return;
    c->gspill_of[r - DR_REG_RAX] = 0;
    c->gspill_used &= (uint8_t)~(1u << k);
    emit_tls(c, INSTR_CREATE_mov_ld(c->dc, R(r), tls_opnd(TLS_GSPILL0 + k, OPSZ_8)));
}

/* Preserves the arithmetic flags around a sequence when any of `clobbered`
 * is live.  rax is reserved by name (spilled only if needed) and
 * the flags travel through a private TLS slot:
 *     lahf ; seto al ; mov [tls], ax     ...     mov ax, [tls] ; add al,0x7f ; sahf
 * Callers must not leave a result in rax before aflags_unreserve(), and must
 * not nest two flag reservations. */
bool
aflags_reserve_if(bbctx *c, uint clobbered, bool rax_owned)
{
    if ((c->fl_live & clobbered) == 0)
        return false;
    if (!rax_owned)
        gpr_reserve_exact(c, DR_REG_RAX);
    emit(c, INSTR_CREATE_lahf(c->dc));
    emit(c, INSTR_CREATE_setcc(c->dc, OP_seto, R(DR_REG_AL)));
    emit_tls(c, INSTR_CREATE_mov_st(c->dc, tls_opnd(TLS_FLAGS_SAVE, OPSZ_2), R(DR_REG_AX)));
    return true;
}

void
aflags_unreserve(bbctx *c, bool reserved, bool rax_owned)
{
    if (!reserved)
        return;
    emit_tls(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_AX), tls_opnd(TLS_FLAGS_SAVE, OPSZ_2)));
    emit(c, INSTR_CREATE_add(c->dc, R(DR_REG_AL), IMM8(0x7f)));
    emit(c, INSTR_CREATE_sahf(c->dc));
    if (!rax_owned)
        gpr_unreserve(c, DR_REG_RAX);
}

static void
mov(bbctx *c, reg_id_t dst, opnd_t src)
{
    if (opnd_is_reg(src) && opnd_get_reg(src) == dst)
        return;
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(dst), src));
}

static bool
opnd_uses(opnd_t o, reg_id_t r)
{
    return opnd_uses_reg(o, r);
}

/* Scratch that is free when possible; `dst` itself when the sequence may
 * build the result in place. */
static reg_id_t
work_reg(bbctx *c, instr_t *in, reg_id_t dst, bool dst_is_source, bool *is_scratch)
{
    *is_scratch = false;
    if (!dst_is_source)
        return dst;
    reg_id_t s;
    if (gpr_reserve_dead(c, in, &s)) {
        *is_scratch = true;
        return sized(s, reg_get_size(dst));
    }
    if (g_cfg.inplace)
        return dst;
    *is_scratch = true;
    return sized(gpr_reserve_any(c, in), reg_get_size(dst));
}

/* CF := (K == all-ones), OF := 0, SF/ZF from `res`.
 * TEST sets SF/ZF and clears CF/OF; ROL r,1 of 0 or -1 then produces
 * CF = bit rotated out and OF = MSB(result) xor CF = 0 in both cases while
 * leaving SF/ZF/AF/PF untouched (SDM vol.2 RCL/RCR/ROL/ROR flags). */
static void
flags_res_cf(bbctx *c, reg_id_t res, reg_id_t k32)
{
    emit(c, INSTR_CREATE_test(c->dc, R(res), R(res)));
    emit(c, INSTR_CREATE_rol(c->dc, R(k32), IMM8(1)));
}

/* ------------------------------------------------------------------ */
/* individual instructions                                             */
/* ------------------------------------------------------------------ */
static bool
do_andn(bbctx *c, instr_t *in)
{
    /* dst = ~src1 & src2; SF/ZF from result, CF = OF = 0: exactly the flags
     * of AND.  3 uops. */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t s1 = instr_get_src(in, 0), s2 = instr_get_src(in, 1);
    opnd_size_t sz = reg_get_size(dst);
    bool sc;
    reg_id_t W;
    if (opnd_is_memory_reference(s2) ||
        opnd_get_reg(s2) == dst) {
        /* memory source: the fault must precede any write to dst;
         * dst == src2: "mov dst, src1" would destroy src2 */
        W = sized(gpr_reserve_any(c, in), sz);
        sc = true;
    } else {
        W = work_reg(c, in, dst, opnd_get_reg(s1) == dst, &sc);
    }
    mov(c, W, s1);
    emit(c, INSTR_CREATE_not(c->dc, R(W)));
    emit(c, INSTR_CREATE_and(c->dc, R(W), s2));
    if (sc) {
        mov(c, dst, R(W));
        gpr_unreserve(c, r64(W));
    }
    return true;
}

static bool
do_bls(bbctx *c, instr_t *in, int which)
{
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    opnd_size_t sz = reg_get_size(dst);
    /* AND/XOR already give SF/ZF and OF = CF = 0; only CF needs fixing. */
    bool fix = (c->fl_live & EFLAGS_READ_CF) != 0;
    reg_id_t S, Ssc = DR_REG_NULL, Wsc = DR_REG_NULL, W = dst;
    bool same = opnd_is_reg(src) && opnd_get_reg(src) == dst;
    if (opnd_is_memory_reference(src) || same) {
        Ssc = gpr_reserve_any(c, in);
        S = sized(Ssc, sz);
        mov(c, S, src);
        if (same && !g_cfg.inplace) {
            Wsc = gpr_reserve_any(c, in);
            W = sized(Wsc, sz);
        }
    } else {
        S = opnd_get_reg(src);
    }
    opnd_t m1 = opnd_create_base_disp(r64(S), DR_REG_NULL, 0, -1, OPSZ_lea);
    switch (which) {
    case B_BLSR:
        /* dst = src & (src-1); CF = (src == 0); ZF/SF from result; OF = 0 */
        emit(c, INSTR_CREATE_lea(c->dc, R(W), m1));
        emit(c, INSTR_CREATE_and(c->dc, R(W), R(S)));
        if (fix) {
            /* CMP gives CF = (src < 1); INC/DEC then recompute ZF/SF/OF from
             * the result while preserving CF.  The result always has bit 0
             * clear, hence is never 0x7f..f and INC cannot overflow. */
            emit(c, INSTR_CREATE_cmp(c->dc, R(S), IMM8(1)));
            emit(c, INSTR_CREATE_inc(c->dc, R(W)));
            emit(c, INSTR_CREATE_dec(c->dc, R(W)));
        }
        break;
    case B_BLSMSK:
        /* dst = src ^ (src-1); CF = (src == 0); ZF = 0; SF from result */
        emit(c, INSTR_CREATE_lea(c->dc, R(W), m1));
        emit(c, INSTR_CREATE_xor(c->dc, R(W), R(S)));
        if (fix) {
            /* result is 0..01..1: never 0x80..0, so DEC;INC cannot overflow */
            emit(c, INSTR_CREATE_cmp(c->dc, R(S), IMM8(1)));
            emit(c, INSTR_CREATE_dec(c->dc, R(W)));
            emit(c, INSTR_CREATE_inc(c->dc, R(W)));
        }
        break;
    default:
        /* BLSI: dst = src & -src; CF = (src != 0); ZF/SF from result; OF = 0 */
        mov(c, W, R(S));
        emit(c, INSTR_CREATE_neg(c->dc, R(W)));
        emit(c, INSTR_CREATE_and(c->dc, R(W), R(S)));
        if (fix) {
            /* NEG;NEG leaves the value and sets CF = (res != 0); INC;DEC
             * rebuilds ZF/SF/OF without touching CF.  The result is a single
             * bit (or 0), never 0x7f..f, so INC cannot overflow. */
            emit(c, INSTR_CREATE_neg(c->dc, R(W)));
            emit(c, INSTR_CREATE_neg(c->dc, R(W)));
            emit(c, INSTR_CREATE_inc(c->dc, R(W)));
            emit(c, INSTR_CREATE_dec(c->dc, R(W)));
        }
        break;
    }
    if (Wsc != DR_REG_NULL) {
        mov(c, dst, R(W));
        gpr_unreserve(c, Wsc);
    }
    if (Ssc != DR_REG_NULL)
        gpr_unreserve(c, Ssc);
    return true;
}

/* SHLX/SHRX/SARX through an xmm register: no CL, no flags.
 *     vmovd/q t, src ; vmovd tc, cnt ; vpand tc, tc, [31|63] ;
 *     vps{ll,rl,ra}{d,q} t, t, tc ; vmovd/q dst, t
 * 6 uops whatever is live; used when the CL path would have to save the
 * flags (~12 instructions) or spill rcx.  No 64-bit arithmetic right shift
 * exists in SSE/AVX1, so SARX r64 keeps the CL path. */
static bool
do_shx_sse(bbctx *c, instr_t *in, int sop)
{
    void *dc = c->dc;
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    reg_id_t cnt = opnd_get_reg(instr_get_src(in, 1));
    bool q = reg_get_size(dst) == OPSZ_8;
    int t = tmp_alloc(c);
    tmp_pin(c, t);
    int tc = tmp_alloc(c);
    tmp_pin(c, tc);
    opnd_t T = opnd_create_reg((reg_id_t)(DR_REG_XMM0 + t));
    opnd_t TC = opnd_create_reg((reg_id_t)(DR_REG_XMM0 + tc));
    if (opnd_is_memory_reference(src))
        opnd_set_size(&src, q ? OPSZ_8 : OPSZ_4);
    emit(c, q ? INSTR_CREATE_vmovq(dc, T, src) : INSTR_CREATE_vmovd(dc, T, src));
    emit(c, INSTR_CREATE_vmovd(dc, TC, R(sized(cnt, OPSZ_4))));
    emit_tls(c, I2(OP_vpand, TC, TC, const_opnd(q ? CST_63 : CST_31, OPSZ_16)));
    int op = sop == OP_shl ? (q ? OP_vpsllq : OP_vpslld)
        : sop == OP_shr    ? (q ? OP_vpsrlq : OP_vpsrld)
                           : OP_vpsrad;
    emit(c, I2(op, T, T, TC));
    emit(c, q ? INSTR_CREATE_vmovq(dc, R(dst), T) : INSTR_CREATE_vmovd(dc, R(dst), T));
    return true;
}

static bool
do_shx(bbctx *c, instr_t *in, int sop)
{
    /* dst = src SHIFT (cnt mod opsize), flags untouched.  Ivy Bridge has no
     * flag-less variable shift, so CL is used: 3 uops for the shift itself. */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    reg_id_t cnt = opnd_get_reg(instr_get_src(in, 1));
    opnd_size_t sz = reg_get_size(dst);
    /* The flags are reserved only after the (possibly faulting) source load,
     * so that a fault context never shows a half-saved state. */
    bool af = (c->fl_live & FL_ALL) != 0;
    bool cnt_is_cx = r64(cnt) == DR_REG_RCX;
    bool rcx_spill = !cnt_is_cx &&
        ((c->gpr_live & (1u << (DR_REG_RCX - DR_REG_RAX))) != 0 || instr_uses_reg(in, DR_REG_RCX));
    if ((af || rcx_spill) && g_cfg.shx_sse && !(sop == OP_sar && sz == OPSZ_8))
        return do_shx_sse(c, in, sop);
    bool need_scratch = r64(dst) == DR_REG_RCX || r64(dst) == r64(cnt) || af ||
        (opnd_is_reg(src) && opnd_get_reg(src) == dst && !g_cfg.inplace);
    reg_id_t Wsc = DR_REG_NULL, W = dst;
    /* Exact reservations come first so that "any" never hands out rcx;
     * a reserved register keeps its app value until we write it. */
    if (!cnt_is_cx)
        gpr_reserve_exact(c, DR_REG_RCX);
    if (af)
        gpr_reserve_exact(c, DR_REG_RAX);
    if (need_scratch) {
        Wsc = gpr_reserve_any(c, in);
        W = sized(Wsc, sz);
    }
    mov(c, W, src); /* reads src (and any rcx in its address) first */
    if (!cnt_is_cx) /* before LAHF: the count may live in rax */
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_ECX), R(sized(cnt, OPSZ_4))));
    if (af)
        aflags_reserve_if(c, FL_ALL, true);
    emit(c, instr_create_1dst_2src(c->dc, sop, R(W), R(DR_REG_CL), R(W)));
    if (!cnt_is_cx)
        gpr_unreserve(c, DR_REG_RCX);
    aflags_unreserve(c, af, true);
    if (af)
        gpr_unreserve(c, DR_REG_RAX);
    if (Wsc != DR_REG_NULL) {
        mov(c, dst, R(W));
        gpr_unreserve(c, Wsc);
    }
    return true;
}

static bool
do_rorx(bbctx *c, instr_t *in)
{
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    int imm = (int)opnd_get_immed_int(instr_get_src(in, 1));
    int bits = reg_get_size(dst) == OPSZ_8 ? 64 : 32;
    imm &= bits - 1;
    /* ROR by an immediate writes CF and OF only. */
    bool af = imm != 0 && (c->fl_live & (EFLAGS_READ_CF | EFLAGS_READ_OF)) != 0;
    reg_id_t Wsc = DR_REG_NULL, W = dst;
    if (af) {
        gpr_reserve_exact(c, DR_REG_RAX);
        Wsc = gpr_reserve_any(c, in);
        W = sized(Wsc, reg_get_size(dst));
    }
    mov(c, W, src); /* load before reserving flags, see do_shx */
    if (af)
        aflags_reserve_if(c, EFLAGS_READ_CF | EFLAGS_READ_OF, true);
    if (imm != 0)
        emit(c, INSTR_CREATE_ror(c->dc, R(W), IMM8(imm)));
    else if (opnd_is_reg(src) && opnd_get_reg(src) == dst && bits == 32)
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(dst), R(dst))); /* zero-extend */
    aflags_unreserve(c, af, true);
    if (af)
        gpr_unreserve(c, DR_REG_RAX);
    if (Wsc != DR_REG_NULL) {
        mov(c, dst, R(W));
        gpr_unreserve(c, Wsc);
    }
    return true;
}

/* MULX using its own destinations as scratch (requires -inplace).
 *   [mov lo, src]        memory/rax source: the only access, done first
 *   mov hi, rax          park app rax in the high destination (64-bit)
 *   [lahf/seto -> TLS]   only if some flag is live (MULX keeps all flags)
 *   [mov TLS, rdx]       only if rdx is live afterwards
 *   mov rax, rdx ; mul K ; mov lo, rax
 *   [restore flags]      add al,0x7f ; sahf from the TLS image
 *   mov rax, hi ; mov hi, rdx ; [mov rdx, TLS]
 * versus three spill/restore pairs in the generic path.  Not
 * restartable in the middle (DESIGN.md section 5). */
static bool
do_mulx_inplace(bbctx *c, instr_t *in)
{
    reg_id_t lo = opnd_get_reg(instr_get_dst(in, 0));
    reg_id_t hi = opnd_get_reg(instr_get_dst(in, 1));
    opnd_t src = instr_get_src(in, 0);
    opnd_size_t sz = reg_get_size(hi);
    reg_id_t L = r64(lo), H = r64(hi);
    if (!g_cfg.inplace || L == H || L == DR_REG_RAX || L == DR_REG_RDX ||
        H == DR_REG_RAX || H == DR_REG_RDX)
        return false;
    bool src_mem = opnd_is_memory_reference(src);
    reg_id_t sreg = src_mem ? (reg_id_t)DR_REG_NULL : r64(opnd_get_reg(src));
    opnd_t K = src;
    if (src_mem || sreg == DR_REG_RAX || sreg == H) {
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(lo), src));
        K = R(lo);
    }
    bool fl = (c->fl_live & FL_ALL) != 0;
    bool rdx_live = (c->gpr_live & (1u << (DR_REG_RDX - DR_REG_RAX))) != 0;
    reg_id_t ax = sized(DR_REG_RAX, sz), dx = sized(DR_REG_RDX, sz);
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(H), R(DR_REG_RAX)));
    if (fl) {
        emit(c, INSTR_CREATE_lahf(c->dc));
        emit(c, INSTR_CREATE_setcc(c->dc, OP_seto, R(DR_REG_AL)));
        emit_tls(c, INSTR_CREATE_mov_st(c->dc, tls_opnd(TLS_FLAGS_SAVE, OPSZ_8),
                                        R(DR_REG_RAX)));
    }
    if (rdx_live)
        emit_tls(c, INSTR_CREATE_mov_st(c->dc, tls_opnd(TLS_GPR_SAVE, OPSZ_8),
                                        R(DR_REG_RDX)));
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(ax), R(dx)));
    emit(c, instr_create_2dst_2src(c->dc, OP_mul, R(dx), R(ax), K, R(ax)));
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(lo), R(ax)));
    if (fl) {
        emit_tls(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_RAX),
                                        tls_opnd(TLS_FLAGS_SAVE, OPSZ_8)));
        emit(c, INSTR_CREATE_add(c->dc, R(DR_REG_AL), IMM8(0x7f)));
        emit(c, INSTR_CREATE_sahf(c->dc));
    }
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_RAX), R(H)));
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(hi), R(dx)));
    if (rdx_live)
        emit_tls(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_RDX),
                                        tls_opnd(TLS_GPR_SAVE, OPSZ_8)));
    return true;
}

static bool
do_mulx(bbctx *c, instr_t *in)
{
    if (do_mulx_inplace(c, in))
        return true;
    /* DR lists dsts as (VEX.vvvv = low half, ModRM.reg = high half) and
     * srcs as (r/m, rdx).  If both destinations are the same register it
     * receives the high half (SDM vol.2 MULX). */
    reg_id_t lo = opnd_get_reg(instr_get_dst(in, 0));
    reg_id_t hi = opnd_get_reg(instr_get_dst(in, 1));
    opnd_t src = instr_get_src(in, 0);
    opnd_size_t sz = reg_get_size(hi);
    reg_id_t ax = sized(DR_REG_RAX, sz), dx = sized(DR_REG_RDX, sz);
    reg_id_t Ksc = DR_REG_NULL, Lsc = DR_REG_NULL, Hsc = DR_REG_NULL;
    opnd_t K = src;
    gpr_reserve_exact(c, DR_REG_RAX);
    gpr_reserve_exact(c, DR_REG_RDX);
    if (opnd_is_memory_reference(src) || opnd_uses(src, DR_REG_RAX)) {
        Ksc = gpr_reserve_any(c, in);
        mov(c, sized(Ksc, sz), src);
        K = R(sized(Ksc, sz));
    }
    /* after the load (see do_shx); rax is already ours */
    bool af = aflags_reserve_if(c, FL_ALL, true);
    emit(c, INSTR_CREATE_mov_ld(c->dc, R(ax), R(dx)));
    emit(c, instr_create_2dst_2src(c->dc, OP_mul, R(dx), R(ax), K, R(ax)));
    bool lo_special = af || r64(lo) == DR_REG_RAX || r64(lo) == DR_REG_RDX;
    bool hi_special = af || r64(hi) == DR_REG_RAX || r64(hi) == DR_REG_RDX;
    if (lo != hi) {
        if (lo_special) {
            Lsc = gpr_reserve_any(c, in);
            mov(c, sized(Lsc, sz), R(ax));
        } else {
            mov(c, lo, R(ax));
        }
    }
    if (hi_special) {
        Hsc = gpr_reserve_any(c, in);
        mov(c, sized(Hsc, sz), R(dx));
    } else {
        mov(c, hi, R(dx));
    }
    aflags_unreserve(c, af, true);
    gpr_unreserve(c, DR_REG_RDX);
    gpr_unreserve(c, DR_REG_RAX);
    if (Lsc != DR_REG_NULL) {
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(lo), R(sized(Lsc, sz))));
        gpr_unreserve(c, Lsc);
    }
    if (Hsc != DR_REG_NULL) {
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(hi), R(sized(Hsc, sz))));
        gpr_unreserve(c, Hsc);
    }
    if (Ksc != DR_REG_NULL)
        gpr_unreserve(c, Ksc);
    return true;
}

/* BZHI through the mask table: dst = src & mask[idx[7:0]].
 *   movzx Z32, idx8 ; and/mov with [table + Z*scale]
 * 2-3 instructions, no CL dependency, no flag preservation needed (AND
 * yields the defined SF/ZF/OF of BZHI).  Used when CF is dead and the source
 * is a register (a memory source must be read before dst is written). */
static bool
do_bzhi_table(bbctx *c, instr_t *in)
{
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    reg_id_t idx = opnd_get_reg(instr_get_src(in, 1));
    opnd_size_t sz = reg_get_size(dst);
    bool q = sz == OPSZ_8;
    byte *tab = q ? g_bzhi_tab64 : g_bzhi_tab32;
    if (tab == NULL || !opnd_is_reg(src) || (c->fl_live & EFLAGS_READ_CF) != 0)
        return false;
    reg_id_t s = opnd_get_reg(src);
    reg_id_t idx8 = sized(r64(idx), OPSZ_1);
    if (idx8 == DR_REG_NULL)
        return false;
    reg_id_t Zsc = DR_REG_NULL, Z;
    if (r64(dst) != r64(s)) {
        Z = r64(dst); /* dst is free once idx has been read into it */
    } else {
        Zsc = gpr_reserve_any(c, in);
        Z = Zsc;
    }
    emit(c, INSTR_CREATE_movzx(c->dc, R(sized(Z, OPSZ_4)), R(idx8)));
    opnd_t m = opnd_create_base_disp(DR_REG_NULL, Z, q ? 8 : 4, (int)(ptr_int_t)tab, sz);
    if (Zsc == DR_REG_NULL) {
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(dst), m));
        emit(c, INSTR_CREATE_and(c->dc, R(dst), R(s)));
    } else {
        emit(c, INSTR_CREATE_and(c->dc, R(dst), m));
        gpr_unreserve(c, Zsc);
    }
    return true;
}

static bool
do_bzhi(bbctx *c, instr_t *in)
{
    if (do_bzhi_table(c, in))
        return true;
    /* n = idx[7:0]; dst = n < opsize ? src & ((1 << n) - 1) : src
     * CF = (n > opsize-1), ZF/SF from result, OF = 0. */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    reg_id_t idx = opnd_get_reg(instr_get_src(in, 1));
    opnd_size_t sz = reg_get_size(dst);
    int bits = sz == OPSZ_8 ? 64 : 32;
    bool idx_is_cx = r64(idx) == DR_REG_RCX;
    if (!idx_is_cx)
        gpr_reserve_exact(c, DR_REG_RCX);
    reg_id_t Wsc = gpr_reserve_any(c, in), Msc = gpr_reserve_any(c, in);
    reg_id_t W = sized(Wsc, sz), M = sized(Msc, sz);
    mov(c, W, src);
    if (!idx_is_cx) {
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_ECX), R(sized(idx, OPSZ_4))));
    }
    emit(c, INSTR_CREATE_mov_imm(c->dc, R(M), IMM32(-1)));
    emit(c, INSTR_CREATE_shl(c->dc, R(M), R(DR_REG_CL)));
    emit(c, INSTR_CREATE_not(c->dc, R(M)));
    emit(c, INSTR_CREATE_and(c->dc, R(M), R(W)));
    emit(c, INSTR_CREATE_cmp(c->dc, R(DR_REG_CL), IMM8(bits - 1)));
    emit(c, cmovcc(c->dc, OP_cmovnbe, R(M), R(W)));
    if (c->fl_live & EFLAGS_READ_CF) {
        /* W is free now: W = -(n > opsize-1) via CMP/SBB, then merge */
        reg_id_t W32 = sized(Wsc, OPSZ_4);
        emit(c, INSTR_CREATE_mov_imm(c->dc, R(W32), IMM32(bits - 1)));
        emit(c, INSTR_CREATE_cmp(c->dc, R(sized(Wsc, OPSZ_1)), R(DR_REG_CL)));
        emit(c, INSTR_CREATE_sbb(c->dc, R(W32), R(W32)));
        flags_res_cf(c, M, W32);
    } else if (c->fl_live & FL_ALL) {
        emit(c, INSTR_CREATE_test(c->dc, R(M), R(M)));
    }
    if (!idx_is_cx)
        gpr_unreserve(c, DR_REG_RCX);
    mov(c, dst, R(M));
    gpr_unreserve(c, Msc);
    gpr_unreserve(c, Wsc);
    return true;
}

static bool
do_bextr(bbctx *c, instr_t *in)
{
    /* start = ctl[7:0], len = ctl[15:8]
     * dst = (start < opsize ? src >> start : 0) & (len < opsize ? (1<<len)-1 : -1)
     * ZF from result, CF = OF = 0. */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    reg_id_t ctl = opnd_get_reg(instr_get_src(in, 1));
    opnd_size_t sz = reg_get_size(dst);
    int bits = sz == OPSZ_8 ? 64 : 32;
    gpr_reserve_exact(c, DR_REG_RCX);
    reg_id_t Wsc = gpr_reserve_any(c, in), Msc = gpr_reserve_any(c, in);
    reg_id_t W = sized(Wsc, sz), M = sized(Msc, sz);
    reg_id_t M32 = sized(Msc, OPSZ_4);
    mov(c, W, src);
    if (r64(ctl) != DR_REG_RCX)
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(DR_REG_ECX), R(sized(ctl, OPSZ_4))));
    emit(c, INSTR_CREATE_xor(c->dc, R(M32), R(M32)));
    emit(c, INSTR_CREATE_shr(c->dc, R(W), R(DR_REG_CL)));
    emit(c, INSTR_CREATE_cmp(c->dc, R(DR_REG_CL), IMM8(bits - 1)));
    emit(c, cmovcc(c->dc, OP_cmovnbe, R(W), R(M)));
    emit(c, INSTR_CREATE_shr(c->dc, R(DR_REG_ECX), IMM8(8)));
    emit(c, INSTR_CREATE_mov_imm(c->dc, R(M), IMM32(-1)));
    emit(c, INSTR_CREATE_shl(c->dc, R(M), R(DR_REG_CL)));
    emit(c, INSTR_CREATE_not(c->dc, R(M)));
    emit(c, INSTR_CREATE_and(c->dc, R(M), R(W)));
    emit(c, INSTR_CREATE_cmp(c->dc, R(DR_REG_CL), IMM8(bits - 1)));
    emit(c, cmovcc(c->dc, OP_cmovnbe, R(M), R(W)));
    if (c->fl_live & FL_ALL)
        emit(c, INSTR_CREATE_test(c->dc, R(M), R(M)));
    gpr_unreserve(c, DR_REG_RCX);
    mov(c, dst, R(M));
    gpr_unreserve(c, Msc);
    gpr_unreserve(c, Wsc);
    return true;
}

static bool
do_cnt(bbctx *c, instr_t *in, bool lz)
{
    /* TZCNT: dst = src ? bsf(src) : opsize      LZCNT: dst = src ? opsize-1-bsr(src) : opsize
     * CF = (src == 0), ZF = (dst == 0); the other flags are undefined.
     *
     *   bsf/bsr  W, src            ZF = (src == 0); W undefined if src == 0
     *   cmovz    W, [const]        constant pool, no scratch register
     *   xor      W, opsize-1       (lzcnt only: 31-x == x^31 for x in [0,31],
     *                               (2*opsize-1) ^ (opsize-1) == opsize)
     * 2-3 instructions / 3-4 uops (+2 when CF/ZF are live).  The constant is a
     * rip-relative load from the cache-reachable pool. */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    opnd_size_t sz = reg_get_size(dst);
    int bits = sz == OPSZ_8 ? 64 : (sz == OPSZ_4 ? 32 : 16);
    int log2bits = bits == 64 ? 6 : (bits == 32 ? 5 : 4);
    const_t k = lz ? (bits == 64 ? CST_127 : bits == 32 ? CST_63 : CST_31)
                   : (bits == 64 ? CST_64 : bits == 32 ? CST_32 : CST_16);
    reg_id_t Wsc = DR_REG_NULL, W = dst;
    /* BSF/BSR with a 32-bit destination always write it (zero-extended) on
     * real hardware for src != 0; for src == 0 CMOVZ supplies the value. */
    if (opnd_is_reg(src) && opnd_get_reg(src) == dst && !g_cfg.inplace) {
        Wsc = gpr_reserve_any(c, in);
        W = sized(Wsc, sz);
    }
    emit(c, lz ? INSTR_CREATE_bsr(c->dc, R(W), src) : INSTR_CREATE_bsf(c->dc, R(W), src));
    emit(c, cmovcc(c->dc, OP_cmovz, R(W), const_opnd(k, sz)));
    if (lz) {
        emit(c, INSTR_CREATE_xor(c->dc, R(W), IMM8(bits - 1)));
    } else if (c->fl_live & (EFLAGS_READ_ZF | EFLAGS_READ_CF)) {
        emit(c, INSTR_CREATE_test(c->dc, R(W), R(W)));
    }
    if (c->fl_live & EFLAGS_READ_CF) {
        /* BT copies bit log2(opsize) (set only for the "zero source" result)
         * into CF and leaves ZF unchanged (SDM vol.2 BT). */
        emit(c, INSTR_CREATE_bt(c->dc, R(W), IMM8(log2bits)));
    }
    if (Wsc != DR_REG_NULL) {
        mov(c, dst, R(W));
        gpr_unreserve(c, Wsc);
    }
    return true;
}

static bool
do_movbe(bbctx *c, instr_t *in)
{
    opnd_t d = instr_get_dst(in, 0), s = instr_get_src(in, 0);
    if (opnd_is_reg(d)) {
        /* load */
        reg_id_t dst = opnd_get_reg(d);
        opnd_size_t sz = reg_get_size(dst);
        if (sz != OPSZ_2) {
            mov(c, dst, s);
            emit(c, INSTR_CREATE_bswap(c->dc, R(dst)));
            return true;
        }
        /* 16-bit: XCHG of the two byte registers is flag-free, but needs a
         * legacy high-byte register (a/b/c/d). */
        reg_id_t Ssc = gpr_reserve_any(c, in, true);
        reg_id_t S16 = sized(Ssc, OPSZ_2);
        reg_id_t Sl = sized(Ssc, OPSZ_1);
        reg_id_t Sh = (reg_id_t)(DR_REG_AH + (Ssc - DR_REG_RAX));
        mov(c, S16, s);
        emit(c, INSTR_CREATE_xchg(c->dc, R(Sl), R(Sh)));
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(dst), R(S16)));
        gpr_unreserve(c, Ssc);
        return true;
    }
    /* store */
    reg_id_t src = opnd_get_reg(s);
    opnd_size_t sz = reg_get_size(src);
    reg_id_t Ssc = gpr_reserve_any(c, in, sz == OPSZ_2);
    reg_id_t S = sized(Ssc, sz);
    if (sz == OPSZ_2) {
        reg_id_t Sl = sized(Ssc, OPSZ_1);
        reg_id_t Sh = (reg_id_t)(DR_REG_AH + (Ssc - DR_REG_RAX));
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(sized(Ssc, OPSZ_4)),
                                    R(sized(r64(src), OPSZ_4))));
        emit(c, INSTR_CREATE_xchg(c->dc, R(Sl), R(Sh)));
    } else {
        emit(c, INSTR_CREATE_mov_ld(c->dc, R(S), R(src)));
        emit(c, INSTR_CREATE_bswap(c->dc, R(S)));
    }
    emit(c, INSTR_CREATE_mov_st(c->dc, d, R(S)));
    gpr_unreserve(c, Ssc);
    return true;
}

static bool
do_adx(bbctx *c, instr_t *in, bool ox)
{
    /* ADCX: dst += src + CF, only CF written.  ADOX: dst += src + OF, only
     * OF written.  The remaining flags are carried around the ADC in AH/AL
     * (LAHF/SETO ... ADD AL,0x7f/SAHF).  DR lists srcs as (r/m, dst). */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t src = instr_get_src(in, 0);
    opnd_size_t sz = reg_get_size(dst);
    reg_id_t Vsc = DR_REG_NULL, Wsc = DR_REG_NULL, W = dst;
    opnd_t V = src;
    gpr_reserve_exact(c, DR_REG_RAX);
    if (opnd_is_memory_reference(src) || opnd_uses(src, DR_REG_RAX)) {
        Vsc = gpr_reserve_any(c, in);
        mov(c, sized(Vsc, sz), src);
        V = R(sized(Vsc, sz));
    }
    if (r64(dst) == DR_REG_RAX) {
        Wsc = gpr_reserve_any(c, in);
        W = sized(Wsc, sz);
        mov(c, W, R(dst));
    }
    emit(c, INSTR_CREATE_lahf(c->dc));
    emit(c, INSTR_CREATE_setcc(c->dc, OP_seto, R(DR_REG_AL)));
    if (ox) {
        /* CF := old OF */
        emit(c, INSTR_CREATE_add(c->dc, R(DR_REG_AL), IMM8(-1)));
        emit(c, INSTR_CREATE_adc(c->dc, R(W), V));
        emit(c, INSTR_CREATE_setcc(c->dc, OP_setb, R(DR_REG_AL)));
    } else {
        emit(c, INSTR_CREATE_adc(c->dc, R(W), V));
        /* AH bit 0 := new CF (RCR shifts CF into bit 7, ROL brings it to
         * bit 0 and restores bits 7:1) */
        emit(c, INSTR_CREATE_rcr(c->dc, R(DR_REG_AH), IMM8(1)));
        emit(c, INSTR_CREATE_rol(c->dc, R(DR_REG_AH), IMM8(1)));
    }
    emit(c, INSTR_CREATE_add(c->dc, R(DR_REG_AL), IMM8(0x7f)));
    emit(c, INSTR_CREATE_sahf(c->dc));
    gpr_unreserve(c, DR_REG_RAX);
    if (Wsc != DR_REG_NULL) {
        mov(c, dst, R(W));
        gpr_unreserve(c, Wsc);
    }
    if (Vsc != DR_REG_NULL)
        gpr_unreserve(c, Vsc);
    return true;
}

/* PDEP/PEXT inline: one iteration per set bit of the mask
 * (previously a call into C through the slow path, ~10x slower):
 *
 *     mov M, mask                 the only memory access (may fault)
 *     [save flags]
 *     xor R, R ; mov K, 1
 *   loop:
 *     test M, M ; jz done
 *     mov T, M ; neg T ; and T, M     T = lowest set bit of M
 *     X = R | (PEXT ? K : T) ; test V, (PEXT ? T : K) ; cmovnz R, X
 *     add K, K ; xor M, T ; jmp loop
 *   done:
 *     [restore flags] ; mov dst, R
 * Sources are not modified and dst is written last, so a suspension inside
 * the loop restarts the instruction. */
static bool
do_pdep_pext(bbctx *c, instr_t *in, bool pext)
{
    void *dc = c->dc;
    /* DR lists srcs as (r/m = mask, VEX.vvvv = value). */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    opnd_t mask = instr_get_src(in, 0);
    reg_id_t val = r64(opnd_get_reg(instr_get_src(in, 1)));
    opnd_size_t sz = reg_get_size(dst);

    reg_id_t M = gpr_reserve_any(c, in), Q = gpr_reserve_any(c, in);
    reg_id_t K = gpr_reserve_any(c, in), T = gpr_reserve_any(c, in);
    reg_id_t X = gpr_reserve_any(c, in);
    reg_id_t V = val, Vsc = DR_REG_NULL;
    /* lahf below clobbers AH: keep a copy of a value living in rax */
    if (val == DR_REG_RAX && (c->fl_live & FL_ALL) != 0) {
        Vsc = gpr_reserve_any(c, in);
        mov(c, Vsc, R(val));
        V = Vsc;
    }
    if (sz == OPSZ_4)
        mov(c, sized(M, OPSZ_4), mask); /* zero-extends */
    else
        mov(c, M, mask);
    bool af = aflags_reserve_if(c, FL_ALL);

    instr_t *loop = INSTR_CREATE_label(dc);
    instr_t *done = INSTR_CREATE_label(dc);
    emit(c, INSTR_CREATE_xor(dc, R(sized(Q, OPSZ_4)), R(sized(Q, OPSZ_4))));
    emit(c, INSTR_CREATE_mov_imm(dc, R(sized(K, OPSZ_4)), OPND_CREATE_INT32(1)));
    emit_tls(c, loop);
    emit(c, INSTR_CREATE_test(dc, R(M), R(M)));
    emit_tls(c, INSTR_CREATE_jcc(dc, OP_jz, opnd_create_instr(done)));
    emit(c, INSTR_CREATE_mov_ld(dc, R(T), R(M)));
    emit(c, INSTR_CREATE_neg(dc, R(T)));
    emit(c, INSTR_CREATE_and(dc, R(T), R(M)));
    /* branchless: the tested bits are data, a jz here mispredicts ~50 % */
    emit(c, INSTR_CREATE_mov_ld(dc, R(X), R(Q)));
    emit(c, INSTR_CREATE_or(dc, R(X), R(pext ? K : T)));
    emit(c, INSTR_CREATE_test(dc, R(V), R(pext ? T : K)));
    emit(c, cmovcc(dc, OP_cmovnz, R(Q), R(X)));
    emit(c, INSTR_CREATE_add(dc, R(K), R(K)));
    emit(c, INSTR_CREATE_xor(dc, R(M), R(T)));
    emit_tls(c, INSTR_CREATE_jmp(dc, opnd_create_instr(loop)));
    emit_tls(c, done);
    c->meta_cf = true;

    aflags_unreserve(c, af);
    mov(c, dst, R(sized(Q, sz)));
    if (Vsc != DR_REG_NULL)
        gpr_unreserve(c, Vsc);
    gpr_unreserve(c, X);
    gpr_unreserve(c, T);
    gpr_unreserve(c, K);
    gpr_unreserve(c, Q);
    gpr_unreserve(c, M);
    return true;
}

bool
h_bmi(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    switch (oi->p1) {
    case B_ANDN: return do_andn(c, in);
    case B_BLSI:
    case B_BLSMSK:
    case B_BLSR: return do_bls(c, in, oi->p1);
    case B_SARX:
    case B_SHLX:
    case B_SHRX: return do_shx(c, in, oi->p2);
    case B_RORX: return do_rorx(c, in);
    case B_MULX: return do_mulx(c, in);
    case B_BZHI: return do_bzhi(c, in);
    case B_BEXTR: return do_bextr(c, in);
    case B_TZCNT: return do_cnt(c, in, false);
    case B_LZCNT: return do_cnt(c, in, true);
    case B_MOVBE: return do_movbe(c, in);
    case B_ADCX: return do_adx(c, in, false);
    case B_ADOX: return do_adx(c, in, true);
    case B_PDEP: return do_pdep_pext(c, in, false);
    case B_PEXT: return do_pdep_pext(c, in, true);
    default: return false;
    }
}

/* ------------------------------------------------------------------ */
/* CPUID                                                               */
/* ------------------------------------------------------------------ */
struct cpuid_fix_t {
    uint leaf;
    int subleaf; /* 0 = subleaf 0 only, -1 = any */
    reg_id_t reg;
    uint and_mask;
    uint or_mask;
};

/* Feature bits of Ivy Bridge-EP (CPUID signature 306E4), used to clamp the
 * report so that software never selects paths this client does not handle
 * (AVX-512, VAES, SHA, ...).  On the real target the masks are no-ops. */
#define IVB_L1_ECX 0x7fbee3ffu
#define IVB_L7_EBX 0x00000281u /* FSGSBASE, SMEP, ERMS */
#define IVB_L7_EDX 0xfc000400u /* speculation-control bits only */
#define IVB_X1_ECX 0x00000001u /* LAHF/SAHF */

static const cpuid_fix_t k_fix_mask[] = {
    { 1, -1, DR_REG_ECX, IVB_L1_ECX, 0 },
    { 7, 0, DR_REG_EBX, IVB_L7_EBX, 0 },
    { 7, 0, DR_REG_ECX, 0, 0 },
    { 7, 0, DR_REG_EDX, IVB_L7_EDX, 0 },
    { 0x80000001u, -1, DR_REG_ECX, IVB_X1_ECX, 0 },
};
/* spoof = clamp + the Haswell features this client emulates:
 * leaf 1 ECX: FMA(12), MOVBE(22); leaf 7.0 EBX: BMI1(3), AVX2(5), BMI2(8);
 * leaf 0x80000001 ECX: ABM/LZCNT(5). */
static const cpuid_fix_t k_fix_spoof[] = {
    { 1, -1, DR_REG_ECX, IVB_L1_ECX, (1u << 12) | (1u << 22) },
    { 7, 0, DR_REG_EBX, IVB_L7_EBX, (1u << 3) | (1u << 5) | (1u << 8) },
    { 7, 0, DR_REG_ECX, 0, 0 },
    { 7, 0, DR_REG_EDX, IVB_L7_EDX, 0 },
    { 0x80000001u, -1, DR_REG_ECX, IVB_X1_ECX, 1u << 5 },
};

/* ld.so and libc.so pick their string/memory function variants (and the
 * glibc-hwcaps library directory) from CPUID.  With -cpuid_mode spoof those
 * would be the AVX2 variants, which then run translated and slower than the
 * SSE2/AVX variants that run natively.  The application still sees AVX2. */
static bool
is_libc_module(app_pc pc)
{
    module_data_t *m = dr_lookup_module(pc);
    if (m == NULL)
        return false;
    const char *n = dr_module_preferred_name(m);
    bool res = n != NULL &&
        (strncmp(n, "ld-linux", 8) == 0 || strncmp(n, "libc.so", 7) == 0 ||
         strncmp(n, "ld64.so", 7) == 0);
    dr_free_module_data(m);
    return res;
}

bool
h_cpuid(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    (void)in;
    if (g_cfg.cpuid == CPUID_NATIVE)
        return false; /* leave the instruction alone */
    bool spoof = g_cfg.cpuid == CPUID_SPOOF;
    if (spoof && !g_cfg.cpuid_libc_spoof && is_libc_module(c->pc))
        spoof = false; /* glibc keeps its SSE/AVX string functions (see README) */
    const cpuid_fix_t *fix = spoof ? k_fix_spoof : k_fix_mask;
    c->meta_cf = true;
    int nfix = 5;
    void *dc = c->dc;
    opnd_t leaf = tls_opnd(TLS_CPUID_LEAF, OPSZ_4);
    opnd_t sub = tls_opnd(TLS_CPUID_SUB, OPSZ_4);

    /* Remember leaf/subleaf, run the real CPUID, then patch the outputs.
     * CPUID does not modify EFLAGS, the compare chain does: reserve them. */
    emit_tls(c, INSTR_CREATE_mov_st(dc, leaf, R(DR_REG_EAX)));
    emit_tls(c, INSTR_CREATE_mov_st(dc, sub, R(DR_REG_ECX)));
    emit(c, INSTR_CREATE_cpuid(dc));
    /* CPUID leaves EFLAGS alone but the compare chain below does not.
     * drreg is not used here: it could borrow ebx/edx (pure destinations of
     * CPUID, "dead" from its point of view) as temporaries.  eax is parked
     * in a TLS slot and the flags are kept in ax (LAHF/SETO) meanwhile. */
    opnd_t eax_out = tls_opnd(TLS_PAD, OPSZ_4);
    emit_tls(c, INSTR_CREATE_mov_st(dc, eax_out, R(DR_REG_EAX)));
    emit(c, INSTR_CREATE_lahf(dc));
    emit(c, INSTR_CREATE_setcc(dc, OP_seto, R(DR_REG_AL)));
    instr_t *done = INSTR_CREATE_label(dc);
    static const uint leaves[] = { 1, 7, 0x80000001u };
    for (int li = 0; li < 3; li++) {
        instr_t *next = INSTR_CREATE_label(dc);
        emit_tls(c, INSTR_CREATE_cmp(dc, leaf, IMM32((int)leaves[li])));
        emit(c, INSTR_CREATE_jcc(dc, OP_jne, opnd_create_instr(next)));
        if (leaves[li] == 7) {
            /* subleaves > 0 describe post-Haswell features only: zero them */
            instr_t *sub0 = INSTR_CREATE_label(dc);
            emit_tls(c, INSTR_CREATE_cmp(dc, sub, IMM32(0)));
            emit(c, INSTR_CREATE_jcc(dc, OP_je, opnd_create_instr(sub0)));
            emit_tls(c, INSTR_CREATE_mov_st(dc, eax_out, IMM32(0)));
            emit(c, INSTR_CREATE_mov_imm(dc, R(DR_REG_EBX), IMM32(0)));
            emit(c, INSTR_CREATE_mov_imm(dc, R(DR_REG_ECX), IMM32(0)));
            emit(c, INSTR_CREATE_mov_imm(dc, R(DR_REG_EDX), IMM32(0)));
            emit(c, INSTR_CREATE_jmp(dc, opnd_create_instr(done)));
            emit(c, sub0);
        }
        for (int i = 0; i < nfix; i++) {
            if (fix[i].leaf != leaves[li])
                continue;
            if (fix[i].and_mask == 0 && fix[i].or_mask == 0) {
                emit(c, INSTR_CREATE_mov_imm(dc, R(fix[i].reg), IMM32(0)));
                continue;
            }
            uint andm = fix[i].and_mask;
            /* FSGSBASE (leaf 7 EBX bit 0): Wine writes the GS base with
             * WRGSBASE when it sees it, behind DynamoRIO's back (see
             * hide_fsgsbase() in client.cpp) */
            if (fix[i].leaf == 7 && fix[i].reg == DR_REG_EBX && g_cfg.hide_fsgsbase)
                andm &= ~1u;
            emit(c, INSTR_CREATE_and(dc, R(fix[i].reg), IMM32((int)andm)));
            if (fix[i].or_mask != 0)
                emit(c, INSTR_CREATE_or(dc, R(fix[i].reg), IMM32((int)fix[i].or_mask)));
        }
        emit(c, INSTR_CREATE_jmp(dc, opnd_create_instr(done)));
        emit(c, next);
    }
    emit(c, done);
    emit(c, INSTR_CREATE_add(dc, R(DR_REG_AL), IMM8(0x7f)));
    emit(c, INSTR_CREATE_sahf(dc));
    emit_tls(c, INSTR_CREATE_mov_ld(dc, R(DR_REG_EAX), eax_out));
    return true;
}

} /* namespace a2a */
