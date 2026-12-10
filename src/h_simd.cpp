/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* SIMD rewrites: opcode renames, 256 -> 2x128 splits and special sequences.
 *
 * Design rules shared by every sequence in this file:
 *  (1) Every byte of an app memory operand is read exactly once, low half
 *      first, and all memory reads happen before the first write to
 *      app-visible state.  A fault therefore always sees the pre-instruction
 *      state (SIMD temps are fixed up by temps_restore_state()).
 *  (2) App-visible state is written either by the last instruction only, or
 *      by several instructions when the destination is not a source
 *      ("restartable": re-executing the sequence from the top is harmless).
 *  (3) Only VEX encodings are emitted, so no SSE/AVX transition penalty is
 *      introduced (SDM vol.1 14.3, Optimization Manual 11.3).
 *
 * Cost notes use Ivy Bridge numbers (Agner Fog, uops.info):
 *   vextractf128 r,r: 1 uop p5 lat 2    vinsertf128 r,r,r: 1 uop p5 lat 2
 *   128-bit integer ALU: 1 uop p015 lat 1, vperm2f128: 1 uop p5 lat 2
 * A reg-reg split therefore costs 2 (extract) + 2 (op) + 1 (insert) = 5 uops
 * with a critical path of 2 + lat(op) + 2 cycles; with the high-half cache
 * (hold_*) chained operations drop to 3-4 uops.
 */
#include "common.h"

namespace a2a {

static bool
is_ymm_reg(opnd_t o)
{
    return opnd_is_reg(o) && opnd_get_reg(o) >= DR_REG_YMM0 &&
        opnd_get_reg(o) <= DR_REG_YMM15;
}

static int
ridx(opnd_t o)
{
    return opnd_is_reg(o) ? simd_idx(opnd_get_reg(o)) : -1;
}

static instr_t *
build(bbctx *c, int opcode, opnd_t dst, int nsrc, const opnd_t *src)
{
    instr_t *in = instr_build(c->dc, opcode, 1, nsrc);
    instr_set_dst(in, 0, dst);
    for (int i = 0; i < nsrc; i++)
        instr_set_src(in, i, src[i]);
    return in;
}

static void
emit_insert(bbctx *c, int d, int lo, int hi)
{
    emit(c, I3(OP_vinsertf128, Y(d), Y(lo), X(hi), I8(1)));
}

/* A high-half result may not overwrite a register that still carries the
 * pending high half of some other ymm (see pair_set). */
static int
hi_dest(bbctx *c, int cand, int d)
{
    if (cand >= 0 && !(c->perm & (1u << cand)) &&
        (c->pend_owner[cand] < 0 || c->pend_owner[cand] == d)) {
        /* cand caches the high half of some register: keep that cache if
         * the register is read again and another cheap temp exists */
        int src = c->hold_src[cand];
        if (src >= 0 && src != d && c->pend_owner[cand] < 0 && reg_read_later(c, src)) {
            int t = tmp_cheap(c);
            if (t >= 0)
                return t;
        }
        return cand;
    }
    return tmp_alloc(c);
}

/* Returns an xmm register holding bits 255:128 of ymm `r`. */
static int
hi_reg(bbctx *c, int r)
{
    int h = hold_find(c, r);
    if (h >= 0 && !(c->pinned & (1u << h))) {
        tmp_pin(c, h);
        return h;
    }
    h = tmp_alloc(c);
    emit(c, I2(OP_vextractf128, X(h), Y(r), I8(1)));
    hold_set(c, h, r);
    return h;
}

/* ------------------------------------------------------------------ */
/* K_RENAME                                                            */
/* ------------------------------------------------------------------ */
static bool split_impl(bbctx *c, instr_t *in, int imm_lo, int imm_hi);

bool
h_rename(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    int op0 = instr_get_opcode(in);
    if (op0 == OP_vextracti128) {
        /* VEXTRACTI128 of a pair is a plain register copy (move-eliminated). */
        opnd_t src = instr_get_src(in, 0);
        int r = ridx(src);
        if (r >= 0 && c->pend[r] >= 0) {
            int imm = (int)opnd_get_immed_int(instr_get_src(in, 1)) & 1;
            opnd_t from = X(imm ? c->pend[r] : r);
            opnd_t dst = instr_get_dst(in, 0);
            if (opnd_is_reg(dst))
                emit(c, I1(OP_vmovaps, X(ridx(dst)), from));
            else
                emit(c, I1(OP_vmovups, mem_part(dst, 0, OPSZ_16), from));
            return true;
        }
    }
    if (op0 == OP_vinserti128 && g_cfg.lazy_ymm && !c->complex_cf &&
        (opnd_get_immed_int(instr_get_src(in, 2)) & 1) == 1 &&
        opnd_is_reg(instr_get_src(in, 1)) && c->pair_hint) {
        /* VINSERTI128 d, a, xmm b, 1 feeding split operations: the result
         * is the pair (low of a, b).  b is an application register that may
         * change, so it is copied into a temp (move-eliminated). */
        int d = ridx(instr_get_dst(in, 0));
        int a = ridx(instr_get_src(in, 0));
        int b = ridx(instr_get_src(in, 1));
        int t = tmp_cheap(c);
        if (t >= 0) {
            emit(c, I1(OP_vmovaps, X(t), X(b)));
            if (d != a)
                emit(c, I1(OP_vmovaps, X(d), X(a)));
            pair_set(c, d, t);
            return true;
        }
    }
    if (op0 == OP_vpand || op0 == OP_vpandn || op0 == OP_vpor || op0 == OP_vpxor) {
        /* Logic op with a pair as input: two VEX.128 ops keep the result as
         * a pair, instead of assembling the input and splitting again. */
        for (int i = 0; i < instr_num_srcs(in); i++) {
            int r = ridx(instr_get_src(in, i));
            if (r >= 0 && c->pend[r] >= 0)
                return split_impl(c, in, -1, -1);
        }
    }
    /* The renamed instruction reads architectural ymm registers. */
    for (int i = 0; i < instr_num_srcs(in); i++) {
        int r = ridx(instr_get_src(in, i));
        if (r >= 0)
            pairs_materialize_mask(c, (uint16_t)(1u << r));
    }
    /* Operand encodings are identical (e.g. VPAND ymm = VEX.256.66.0F DB,
     * VANDPS ymm = VEX.256.0F 54), so the instruction stays an ordinary app
     * instruction; only the opcode changes.  On Ivy Bridge the FP-domain
     * logic ops run on p5 with a 1-cycle bypass delay when feeding integer
     * consumers, still far cheaper than splitting. */
    instr_set_opcode(in, oi->p1);
    if ((oi->p1 == OP_vmaskmovps || oi->p1 == OP_vmaskmovpd) &&
        opnd_is_memory_reference(instr_get_dst(in, 0))) {
        /* Store form: DR lists the sources of VPMASKMOVD/Q as (data, mask)
         * but those of VMASKMOVPS/PD as (mask, data). */
        opnd_t a = instr_get_src(in, 0), b = instr_get_src(in, 1);
        instr_set_src(in, 0, b);
        instr_set_src(in, 1, a);
    }
    c->where = NULL; /* signals "kept in place" to the dispatcher */
    return true;
}

/* ------------------------------------------------------------------ */
/* K_SPLIT / K_MPSADBW                                                 */
/* ------------------------------------------------------------------ */
static bool
is_all_ones_idiom(int op)
{
    return op == OP_vpcmpeqb || op == OP_vpcmpeqw || op == OP_vpcmpeqd ||
        op == OP_vpcmpeqq;
}

static bool
is_zero_idiom(int op)
{
    switch (op) {
    case OP_vpsubb:
    case OP_vpsubw:
    case OP_vpsubd:
    case OP_vpsubq:
    case OP_vpsubsb:
    case OP_vpsubsw:
    case OP_vpsubusb:
    case OP_vpsubusw:
    case OP_vpcmpgtb:
    case OP_vpcmpgtw:
    case OP_vpcmpgtd:
    case OP_vpcmpgtq: return true;
    default: return false;
    }
}

static bool
split_impl(bbctx *c, instr_t *in, int imm_lo, int imm_hi)
{
    /* Note: also used for VPAND/VPOR/VPXOR/VPANDN (h_rename) with pairs. */
    int op = instr_get_opcode(in);
    int nsrc = instr_num_srcs(in);
    if (nsrc > 4 || !opnd_is_reg(instr_get_dst(in, 0)))
        return false;
    int d = ridx(instr_get_dst(in, 0));
    int reg[4] = { 0, 0, 0, 0 }, nreg = 0;
    bool has_mem = false, alias = false;
    opnd_t src[4];
    for (int i = 0; i < nsrc; i++) {
        src[i] = instr_get_src(in, i);
        int r = ridx(src[i]);
        if (r >= 0) {
            bool seen = false;
            for (int k = 0; k < nreg; k++)
                seen = seen || reg[k] == r;
            if (!seen)
                reg[nreg++] = r;
            if (r == d)
                alias = true;
        } else if (opnd_is_memory_reference(src[i])) {
            has_mem = true;
        } else if (!opnd_is_immed_int(src[i])) {
            return false;
        }
    }

    /* Dependency-breaking idioms (peephole): a single AVX1 instruction. */
    if (nsrc == 2 && nreg == 1 && !has_mem && opnd_is_reg(src[0]) && opnd_is_reg(src[1])) {
        if (is_all_ones_idiom(op)) {
            /* VCMPPS with predicate 0x0F (TRUE_UQ) yields all-ones for any
             * input, including NaN bit patterns (SDM vol.2 CMPPS table 3-1). */
            emit(c, I3(OP_vcmpps, Y(d), Y(d), Y(d), I8(0x0f)));
            return true;
        }
        if (is_zero_idiom(op)) {
            emit(c, I2(OP_vxorps, Y(d), Y(d), Y(d)));
            return true;
        }
    }

    opnd_t lo[4], hi[4];
    int map[16];
    for (int i = 0; i < 16; i++)
        map[i] = i;

    auto fill = [&](opnd_t *out, bool high) {
        for (int i = 0; i < nsrc; i++) {
            int r = ridx(src[i]);
            if (r >= 0)
                out[i] = X(high ? map[r] : r);
            else if (opnd_is_memory_reference(src[i]))
                out[i] = mem_part(src[i], high ? 16 : 0, OPSZ_16);
            else if (high && imm_hi >= 0)
                out[i] = I8(imm_hi);
            else if (!high && imm_lo >= 0)
                out[i] = I8(imm_lo);
            else
                out[i] = src[i];
        }
    };

    int TH, L;
    if (has_mem) {
        /* low half first: preserves the access order of the original load */
        L = tmp_alloc(c);
        fill(lo, false);
        emit(c, build(c, op, X(L), nsrc, lo));
        for (int k = 0; k < nreg; k++)
            map[reg[k]] = hi_reg(c, reg[k]);
        TH = hi_dest(c, nreg > 0 ? map[reg[0]] : -1, d);
        fill(hi, true);
        emit(c, build(c, op, X(TH), nsrc, hi));
        hold_drop_temp(c, TH);
        finish_split(c, d, L, TH);
        return true;
    } else {
        for (int k = 0; k < nreg; k++) {
            int h = hold_find(c, reg[k]);
            if (h >= 0) {
                tmp_pin(c, h);
                map[reg[k]] = h;
            } else if (!alias && k > 0 && map[d] == d) {
                /* dst is not a source: use its low half as scratch for one
                 * of the non-result high halves */
                emit(c, I2(OP_vextractf128, X(d), Y(reg[k]), I8(1)));
                map[reg[k]] = d;
                map[d] = -1; /* mark used */
            } else {
                map[reg[k]] = hi_reg(c, reg[k]);
            }
        }
        TH = hi_dest(c, map[reg[0]], d);
        fill(hi, true);
        emit(c, build(c, op, X(TH), nsrc, hi));
        hold_drop_temp(c, TH);
        if (!alias || (g_cfg.lazy_ymm && !c->complex_cf)) {
            /* With pairs the low result can go straight into X(d) even when
             * d is a source: that single instruction is the only write of
             * application state (the high half is already computed). */
            L = d;
        } else {
            L = tmp_try_free(c);
            if (L < 0 && nreg >= 2 && !(c->perm & (1u << map[reg[1]]))) {
                L = map[reg[1]];
                hold_drop_temp(c, L);
            } else if (L < 0) {
                L = tmp_alloc(c);
            }
        }
        fill(lo, false);
        emit(c, build(c, op, X(L), nsrc, lo));
        finish_split(c, d, L, TH);
    }
    return true;
}

bool
h_split(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    if (oi->kind == K_MPSADBW) {
        /* VMPSADBW ymm: imm8[2:0] controls the low lane, imm8[5:3] the high
         * lane (SDM vol.2 MPSADBW, VEX.256 operation). */
        int imm = (int)opnd_get_immed_int(instr_get_src(in, instr_num_srcs(in) - 1));
        return split_impl(c, in, imm & 7, (imm >> 3) & 7);
    }
    return split_impl(c, in, -1, -1);
}

/* ------------------------------------------------------------------ */
/* K_SHIFT: vpsll/srl/sra{w,d,q} ymm, ymm, xmm/m128                    */
/* ------------------------------------------------------------------ */
bool
h_shift(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    opnd_t s0 = instr_get_src(in, 0);
    if (opnd_is_immed_int(s0))
        return split_impl(c, in, -1, -1);
    int op = instr_get_opcode(in);
    int d = ridx(instr_get_dst(in, 0));
    int v = ridx(s0);
    opnd_t cs = instr_get_src(in, 1);
    opnd_t cnt;
    int ci = -1;
    if (v < 0)
        return false;
    if (opnd_is_memory_reference(cs)) {
        /* The count is an m128 used by both halves: load it once. */
        int ct = tmp_alloc(c);
        emit(c, I1(OP_vmovdqu, X(ct), mem_part(cs, 0, OPSZ_16)));
        cnt = X(ct);
    } else {
        ci = ridx(cs);
        cnt = X(ci);
    }
    bool alias = d == v || d == ci;
    int VH = hi_reg(c, v);
    int TH = hi_dest(c, VH, d);
    emit(c, I2(op, X(TH), X(VH), cnt));
    hold_drop_temp(c, TH);
    int L = d;
    if (alias && !(g_cfg.lazy_ymm && !c->complex_cf)) {
        L = tmp_try_free(c);
        if (L < 0)
            L = tmp_alloc(c);
    }
    emit(c, I2(op, X(L), X(v), cnt));
    finish_split(c, d, L, TH);
    return true;
}

/* ------------------------------------------------------------------ */
/* K_PMOVX: vpmovsx/zx ymm, xmm/mem                                    */
/* ------------------------------------------------------------------ */
bool
h_pmovx(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    int op = instr_get_opcode(in);
    int d = ridx(instr_get_dst(in, 0));
    opnd_t s = instr_get_src(in, 0);
    int P = oi->p1;
    opnd_size_t psz = P == 8 ? OPSZ_8 : (P == 4 ? OPSZ_4 : OPSZ_2);
    int T, L;
    if (opnd_is_memory_reference(s)) {
        L = tmp_alloc(c);
        emit(c, I1(op, X(L), mem_part(s, 0, psz)));
        T = tmp_alloc(c);
        emit(c, I1(op, X(T), mem_part(s, P, psz)));
    } else {
        int sr = ridx(s);
        T = tmp_alloc(c);
        /* bring source bytes P..2P-1 down to byte 0 */
        emit(c, I2(OP_vpsrldq, X(T), I8(P), X(sr)));
        emit(c, I1(op, X(T), XP(T, psz)));
        L = d;
        if (d == sr && !(g_cfg.lazy_ymm && !c->complex_cf)) {
            L = tmp_try_free(c);
            if (L < 0)
                L = tmp_alloc(c);
        }
        emit(c, I1(op, X(L), XP(sr, psz)));
    }
    finish_split(c, d, L, T);
    return true;
}

/* ------------------------------------------------------------------ */
/* K_MOVMSKB: vpmovmskb r32, ymm                                       */
/* ------------------------------------------------------------------ */
bool
h_movmskb(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    /* Flag-free combination of the two 16-bit masks: the high half is
     * qword-swapped first (vpshufd 0x4E), so its mask comes out as
     * (m[7:0] << 8 | m[15:8]); BSWAP r32 then yields exactly mask << 16
     * and LEA merges it (the bit ranges are disjoint, add == or).
     * VPMOVMSKB itself leaves EFLAGS untouched, so shl/or are avoided.
     * 6 instructions, ~7 uops, no flags; needs one GPR scratch. */
    reg_id_t dst = opnd_get_reg(instr_get_dst(in, 0));
    reg_id_t dst32 = reg_resize_to_opsz(dst, OPSZ_4);
    reg_id_t dst64 = reg_resize_to_opsz(dst, OPSZ_8);
    int s = ridx(instr_get_src(in, 0));
    int h = hold_find(c, s);
    if (h >= 0)
        tmp_pin(c, h);
    int U = tmp_alloc(c);
    if (h >= 0)
        emit(c, I2(OP_vpshufd, X(U), X(h), I8(0x4e)));
    else {
        emit(c, I2(OP_vextractf128, X(U), Y(s), I8(1)));
        emit(c, I2(OP_vpshufd, X(U), X(U), I8(0x4e)));
    }
    reg_id_t S = gpr_reserve_any(c, in);
    reg_id_t S32 = reg_resize_to_opsz(S, OPSZ_4);
    emit(c, I1(OP_vpmovmskb, opnd_create_reg(S32), X(U)));
    emit(c, INSTR_CREATE_bswap(c->dc, opnd_create_reg(S32)));
    emit(c, I1(OP_vpmovmskb, opnd_create_reg(dst32), X(s)));
    emit(c, INSTR_CREATE_lea(c->dc, opnd_create_reg(dst32),
                             opnd_create_base_disp(dst64, S, 1, 0, OPSZ_lea)));
    gpr_unreserve(c, S);
    return true;
}

/* ------------------------------------------------------------------ */
/* K_MOVNTDQA ymm, m256                                                */
/* ------------------------------------------------------------------ */
bool
h_movntdqa(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    /* DR 11.3 decodes the VEX.256 form with source and destination swapped;
     * locate the operands by type instead of by position.
     * VMOVDQA ymm keeps the 32-byte alignment check (#GP) of the original;
     * the WC streaming-load hint is lost, which only matters for
     * write-combining (video) memory. */
    opnd_t a = instr_get_dst(in, 0), b = instr_get_src(in, 0);
    opnd_t r = opnd_is_reg(a) ? a : b;
    opnd_t m = opnd_is_reg(a) ? b : a;
    if (!opnd_is_reg(r) || !opnd_is_memory_reference(m))
        return false;
    emit(c, I1(OP_vmovdqa, Y(ridx(r)), mem_part(m, 0, OPSZ_32)));
    return true;
}

/* ------------------------------------------------------------------ */
/* K_BCAST / K_BCASTF                                                  */
/* ------------------------------------------------------------------ */
bool
h_bcast(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    opnd_t dop = instr_get_dst(in, 0);
    bool y = is_ymm_reg(dop);
    int d = ridx(dop);
    opnd_t s = instr_get_src(in, 0);
    int es = oi->p1;
    if (opnd_is_memory_reference(s)) {
        /* The memory forms read exactly `es` bytes, like the original. */
        switch (es) {
        case 4:
            emit(c, I1(OP_vbroadcastss, y ? Y(d) : X(d), mem_part(s, 0, OPSZ_4)));
            return true;
        case 8:
            if (y)
                emit(c, I1(OP_vbroadcastsd, Y(d), mem_part(s, 0, OPSZ_8)));
            else
                emit(c, I1(OP_vmovddup, X(d), mem_part(s, 0, OPSZ_16)));
            return true;
        case 1:
            emit(c, I3(OP_vpinsrb, X(d), XP(d, OPSZ_15), mem_part(s, 0, OPSZ_1), I8(0)));
            emit(c, I2(OP_vpunpcklbw, X(d), X(d), X(d)));
            break;
        default:
            emit(c, I3(OP_vpinsrw, X(d), XP(d, OPSZ_14), mem_part(s, 0, OPSZ_2), I8(0)));
            break;
        }
        emit(c, I2(OP_vpshuflw, X(d), X(d), I8(0)));
        emit(c, I2(OP_vpunpcklqdq, X(d), X(d), X(d)));
        if (y)
            emit_insert(c, d, d, d);
        return true;
    }
    int sr = ridx(s);
    int W = d;
    if (d == sr && (y || es <= 2))
        W = tmp_alloc(c);
    switch (es) {
    case 4:
        emit(c, I2(OP_vpshufd, X(y ? W : d), X(sr), I8(0)));
        break;
    case 8:
        emit(c, I2(OP_vpunpcklqdq, X(y ? W : d), X(sr), X(sr)));
        break;
    case 2:
        emit(c, I2(OP_vpshuflw, X(W), X(sr), I8(0)));
        emit(c, I2(OP_vpunpcklqdq, X(y ? W : d), X(W), X(W)));
        break;
    default:
        /* byte: PSHUFB with an all-zero index vector */
        emit(c, I2(OP_vpxor, X(W), X(W), X(W)));
        emit(c, I2(OP_vpshufb, X(y ? W : d), X(sr), X(W)));
        break;
    }
    if (y)
        emit_insert(c, d, W, W);
    return true;
}

bool
h_bcastf(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    opnd_t dop = instr_get_dst(in, 0);
    bool y = is_ymm_reg(dop);
    int d = ridx(dop);
    int sr = ridx(instr_get_src(in, 0));
    if (sr < 0)
        return false;
    int W = d;
    if (y && d == sr)
        W = tmp_alloc(c);
    if (oi->p1 == 4)
        emit(c, I3(OP_vshufps, X(W), X(sr), X(sr), I8(0)));
    else
        emit(c, I2(OP_vunpcklpd, X(W), X(sr), X(sr)));
    if (y)
        emit_insert(c, d, W, W);
    return true;
}

/* ------------------------------------------------------------------ */
/* K_PERMQ: vpermq/vpermpd ymm, ymm/m256, imm8                         */
/* ------------------------------------------------------------------ */
bool
h_permq(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    /* dst.q[i] = src.q[sel_i].  AVX1 building blocks:
     *   VPERM2F128 picks whole lanes, VPERMILPD/VSHUFPD pick within a lane.
     * A = lanes(sel0>>1, sel2>>1), B = lanes(sel1>>1, sel3>>1) and
     * VSHUFPD(A, B, low bits) builds any permutation in <= 3 uops (all p5,
     * latency 2+1).  When both elements of each destination lane come from
     * the same source lane a single VPERM2F128 (+ optional VPERMILPD) is
     * enough; this covers the very common 0x44/0xEE/0x4E/0x00 immediates. */
    int d = ridx(instr_get_dst(in, 0));
    opnd_t so = instr_get_src(in, 0);
    int imm = (int)opnd_get_immed_int(instr_get_src(in, 1)) & 0xff;
    int sel[4];
    for (int i = 0; i < 4; i++)
        sel[i] = (imm >> (2 * i)) & 3;
    int s;
    bool dst_free; /* may dst be written before the final instruction? */
    if (opnd_is_memory_reference(so)) {
        s = tmp_alloc(c);
        emit(c, I1(OP_vmovups, Y(s), mem_part(so, 0, OPSZ_32)));
        dst_free = true;
    } else {
        s = ridx(so);
        dst_free = d != s;
    }
    int laneA = (sel[0] >> 1) | ((sel[2] >> 1) << 4);
    int laneB = (sel[1] >> 1) | ((sel[3] >> 1) << 4);
    int shuf = (sel[0] & 1) | ((sel[1] & 1) << 1) | ((sel[2] & 1) << 2) |
        ((sel[3] & 1) << 3);
    if (laneA == laneB) {
        if (shuf == 0xa) {
            if (laneA == 0x10)
                emit(c, I1(OP_vmovaps, Y(d), Y(s)));
            else
                emit(c, I3(OP_vperm2f128, Y(d), Y(s), Y(s), I8(laneA)));
            return true;
        }
        int A = s;
        if (laneA != 0x10) {
            A = dst_free ? d : tmp_alloc(c);
            emit(c, I3(OP_vperm2f128, Y(A), Y(s), Y(s), I8(laneA)));
        }
        emit(c, I2(OP_vpermilpd, Y(d), Y(A), I8(shuf)));
        return true;
    }
    int A = s, B = s;
    if (laneA != 0x10) {
        A = dst_free ? d : tmp_alloc(c);
        dst_free = false;
        emit(c, I3(OP_vperm2f128, Y(A), Y(s), Y(s), I8(laneA)));
    }
    if (laneB != 0x10) {
        B = dst_free ? d : tmp_alloc(c);
        emit(c, I3(OP_vperm2f128, Y(B), Y(s), Y(s), I8(laneB)));
    }
    emit(c, I3(OP_vshufpd, Y(d), Y(A), Y(B), I8(shuf)));
    return true;
}

/* ------------------------------------------------------------------ */
/* K_PERMD: vpermd/vpermps ymm, ymm(idx), ymm/m256                     */
/* ------------------------------------------------------------------ */
bool
h_permd(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    /* dst.d[i] = src.d[idx.d[i] & 7].
     * VPERMILPS ymm,ymm,ymm (AVX1) selects by idx[1:0] inside each lane, so
     * both source lanes are replicated into both lanes (VPERM2F128 0x00 /
     * 0x11), permuted, and VBLENDVPS picks by idx bit 2.  The blend mask
     * needs bit 2 in the sign position; a 256-bit integer shift does not
     * exist in AVX1, so it is derived in the FP domain:
     *   (float)(idx & 4) >= 2.0f   ->  VANDPS, VCVTDQ2PS, VCMPPS(NLT)
     * (4.0f is a normal number: unaffected by DAZ/rounding mode).
     * 8 instructions / ~10 uops, critical path ~9 cycles vs 3 for VPERMD. */
    int d = ridx(instr_get_dst(in, 0));
    int idx = ridx(instr_get_src(in, 0));
    opnd_t so = instr_get_src(in, 1);
    bool mem = opnd_is_memory_reference(so);
    int s = mem ? -1 : ridx(so);
    int M = tmp_alloc(c);
    int X0 = tmp_alloc(c);
    int X1 = (d != idx && d != s) ? d : tmp_alloc(c);
    if (mem) {
        emit(c, I1(OP_vmovups, Y(X1), mem_part(so, 0, OPSZ_32)));
        s = X1;
    }
    emit(c, I2(OP_vandps, Y(M), Y(idx), const_opnd(CST_FOUR_D, OPSZ_32)));
    emit(c, I1(OP_vcvtdq2ps, Y(M), Y(M)));
    emit(c, I3(OP_vcmpps, Y(M), Y(M), const_opnd(CST_TWO_PS, OPSZ_32), I8(5)));
    emit(c, I3(OP_vperm2f128, Y(X0), Y(s), Y(s), I8(0x00)));
    emit(c, I2(OP_vpermilps, Y(X0), Y(X0), Y(idx)));
    emit(c, I3(OP_vperm2f128, Y(X1), Y(s), Y(s), I8(0x11)));
    emit(c, I2(OP_vpermilps, Y(X1), Y(X1), Y(idx)));
    emit(c, I3(OP_vblendvps, Y(d), Y(X0), Y(X1), Y(M)));
    return true;
}

/* ------------------------------------------------------------------ */
/* K_VSHIFT: vpsllv/vpsrlv/vpsrav                                      */
/* ------------------------------------------------------------------ */
/* One 128-bit lane.  `out` is written by the last instruction only; `val`
 * and `cnt` stay intact; R and C are scratch (R may equal out).
 *
 * The legacy shifts take one count for all elements from the low 64 bits of
 * the count operand and saturate exactly like the per-element AVX2 forms
 * (count > width-1 gives 0, or sign fill for arithmetic shifts), so each
 * element is shifted separately with its zero-extended count and the results
 * are merged with VPBLENDW.  dword: 13 instructions (~17 uops, PSLLD xmm,xmm
 * is 2 uops on IVB); qword: 4 instructions (~6 uops). */
static void
vshift_lane(bbctx *c, int sop, int es, int out, int val, int cnt, int R, int C)
{
    if (es == 8) {
        emit(c, I2(sop, X(R), X(val), X(cnt)));
        emit(c, I2(OP_vpsrldq, X(C), I8(8), X(cnt)));
        emit(c, I2(sop, X(C), X(val), X(C)));
        emit(c, I3(OP_vpblendw, X(out), X(R), X(C), I8(0xf0)));
        return;
    }
    if (sop == OP_vpslld && g_cfg.vshl_mul) {
        /* x << c == x * 2^c: 2^c built as a float (c << 23 added to the
         * bits of 1.0f) and converted; c == 31 converts to 0x80000000 = 2^31.
         * Counts above 31 give 0: C = (min(c, 31) == c). 7 instructions
         * instead of 12. */
        emit_tls(c, I2(OP_vpminud, X(C), X(cnt), const_opnd(CST_31_D, OPSZ_16)));
        emit(c, I2(OP_vpcmpeqd, X(C), X(C), X(cnt)));
        emit(c, I2(OP_vpslld, X(R), I8(23), X(cnt))); /* DR order: imm, src */
        emit_tls(c, I2(OP_vpaddd, X(R), X(R), const_opnd(CST_ONE_PS, OPSZ_16)));
        emit(c, I1(OP_vcvttps2dq, X(R), X(R)));
        emit(c, I2(OP_vpmulld, X(R), X(val), X(R)));
        emit(c, I2(OP_vpand, X(out), X(R), X(C)));
        return;
    }
    emit(c, I1(OP_vpmovzxdq, X(C), XP(cnt, OPSZ_8)));
    emit(c, I2(sop, X(R), X(val), X(C)));
    emit(c, I2(OP_vpsrldq, X(C), I8(8), X(C)));
    emit(c, I2(sop, X(C), X(val), X(C)));
    emit(c, I3(OP_vpblendw, X(R), X(R), X(C), I8(0x0c)));
    emit(c, I2(OP_vpsrldq, X(C), I8(8), X(cnt)));
    emit(c, I1(OP_vpmovzxdq, X(C), XP(C, OPSZ_8)));
    emit(c, I2(sop, X(C), X(val), X(C)));
    emit(c, I3(OP_vpblendw, X(R), X(R), X(C), I8(0x30)));
    emit(c, I2(OP_vpsrldq, X(C), I8(12), X(cnt)));
    emit(c, I2(sop, X(C), X(val), X(C)));
    emit(c, I3(OP_vpblendw, X(out), X(R), X(C), I8(0xc0)));
}

bool
h_vshift(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    opnd_t dop = instr_get_dst(in, 0);
    bool y = is_ymm_reg(dop);
    int d = ridx(dop);
    int val = ridx(instr_get_src(in, 0));
    opnd_t co = instr_get_src(in, 1);
    int cnt;
    int es = oi->p1, sop = oi->p2;
    if (val < 0)
        return false;
    if (opnd_is_memory_reference(co)) {
        cnt = tmp_alloc(c);
        if (y)
            emit(c, I1(OP_vmovups, Y(cnt), mem_part(co, 0, OPSZ_32)));
        else
            emit(c, I1(OP_vmovdqu, X(cnt), mem_part(co, 0, OPSZ_16)));
    } else {
        cnt = ridx(co);
    }
    if (!y) {
        int R = (d != val && d != cnt) ? d : tmp_alloc(c);
        int C = tmp_alloc(c);
        vshift_lane(c, sop, es, d, val, cnt, R, C);
        return true;
    }
    int VH = hi_reg(c, val);
    int CH = (cnt == val) ? VH : hi_reg(c, cnt);
    int R = tmp_alloc(c);
    int C = tmp_alloc(c);
    vshift_lane(c, sop, es, R, VH, CH, R, C);
    int R2 = (d != val && d != cnt) ? d : tmp_alloc(c);
    vshift_lane(c, sop, es, R2, val, cnt, R2, C);
    finish_split(c, d, R2, R);
    return true;
}

} /* namespace a2a */

namespace a2a {

/* ------------------------------------------------------------------ */
/* Pair-producing loads and pair stores (lazy ymm)                     */
/* ------------------------------------------------------------------ */
static bool
is_ymm_move(int op)
{
    return op == OP_vmovdqu || op == OP_vmovdqa || op == OP_vmovups || op == OP_vmovaps ||
        op == OP_vmovupd || op == OP_vmovapd;
}

/* 128-bit form with the same alignment requirement class. */
static int
half_move(int op)
{
    return op == OP_vmovdqa ? OP_vmovdqa : (op == OP_vmovaps || op == OP_vmovapd) ? OP_vmovaps
                                                                                  : OP_vmovdqu;
}

/* Store of a pending pair: two 16-byte stores instead of VINSERTF128 + one
 * 32-byte store (Ivy Bridge moves 256-bit store data in two cycles anyway).
 * Deviation: if the second half faults, the first half is already written. */
bool
pair_store_candidate(bbctx *c, instr_t *in)
{
    if (!g_cfg.lazy_ymm || c->complex_cf || !is_ymm_move(instr_get_opcode(in)))
        return false;
    opnd_t d = instr_get_dst(in, 0), s = instr_get_src(in, 0);
    return opnd_is_memory_reference(d) && opnd_get_size(d) == OPSZ_32 && is_ymm_reg(s) &&
        c->pend[ridx(s)] >= 0;
}

bool
h_pair_store(bbctx *c, instr_t *in)
{
    int op = half_move(instr_get_opcode(in));
    opnd_t m = instr_get_dst(in, 0);
    int r = ridx(instr_get_src(in, 0));
    int t = c->pend[r];
    if (t < 0)
        return false; /* assembled meanwhile (e.g. -no_lazy_spill): keep the store */
    emit(c, I1(op, mem_part(m, 0, OPSZ_16), X(r)));
    emit(c, I1(op, mem_part(m, 16, OPSZ_16), X(t)));
    return true;
}

/* Load whose next consumer in the block is a pair-aware split operation:
 * load the halves separately (ports 2/3) instead of extracting the high half
 * later (port 5).  Both loads complete before the destination is written.
 * Deviation: VMOVDQA/VMOVAPS check 16-byte instead of 32-byte alignment. */
bool
pair_load_candidate(bbctx *c, instr_t *in, bool (*aware_reader)(instr_t *))
{
    if (!g_cfg.lazy_ymm || c->complex_cf || !is_ymm_move(instr_get_opcode(in)))
        return false;
    opnd_t d = instr_get_dst(in, 0), s = instr_get_src(in, 0);
    if (!is_ymm_reg(d) || !opnd_is_memory_reference(s) || opnd_get_size(s) != OPSZ_32)
        return false;
    int r = ridx(d);
    for (instr_t *j = instr_get_next_app(in); j != NULL; j = instr_get_next_app(j)) {
        uint16_t use, def, kill;
        simd_summarize(j, &use, &def, &kill);
        if (!(use & (1u << r)))
            continue;
        if ((kill & (1u << r)) || !aware_reader(j))
            return false;
        return true;
    }
    return false;
}

bool
h_pair_load(bbctx *c, instr_t *in)
{
    int op = half_move(instr_get_opcode(in));
    opnd_t m = instr_get_src(in, 0);
    int r = ridx(instr_get_dst(in, 0));
    /* In loops spills are parked outside the loop, so they are acceptable. */
    int L = tmp_cheap(c);
    if (L < 0)
        return false;
    int T = tmp_cheap(c);
    if (T < 0)
        return false;
    emit(c, I1(op, X(L), mem_part(m, 0, OPSZ_16)));
    emit(c, I1(op, X(T), mem_part(m, 16, OPSZ_16)));
    emit(c, I1(OP_vmovaps, X(r), X(L)));
    pair_set(c, r, T);
    return true;
}

} /* namespace a2a */
