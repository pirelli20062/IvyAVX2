/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* FMA3 translation.
 *
 * -fma_mode fast : VMULxx + VADDxx/VSUBxx (two roundings instead of one).
 *                  2 uops (mul p0 lat 5, add p1 lat 3 on Ivy Bridge), i.e. the
 *                  same throughput as a non-FMA build and 8 cycles latency
 *                  versus 5 on Haswell.  The result differs from a real FMA
 *                  by at most one rounding of the product; in case of
 *                  catastrophic cancellation (a*b ~ -c) the relative error is
 *                  unbounded, exactly as for code compiled without FMA.
 * -fma_mode exact: bit-exact software FMA through the C slow path
 *                  (slowpath.cpp / softfma.cpp), ~150-400 cycles/instruction.
 *
 * Operand roles (SDM vol.2 VFMADD132PD etc.), with op1 = dst, op2 = VEX.vvvv,
 * op3 = r/m:
 *   132: op1 = op1*op3 + op2     213: op1 = op2*op1 + op3
 *   231: op1 = op2*op3 + op1
 * The memory operand (op3) is read exactly once in every path below.
 */
#include "common.h"

namespace a2a {

bool
h_fma(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    int order = FMA_ORDER(oi->p1), op = FMA_OP(oi->p1), type = FMA_TYPE(oi->p1);
    opnd_t dop = instr_get_dst(in, 0);
    opnd_t o2 = instr_get_src(in, 0), o3 = instr_get_src(in, 1);
    if (!opnd_is_reg(dop) || !opnd_is_reg(o2))
        return false;
    int d = simd_idx(opnd_get_reg(dop));
    int s1 = simd_idx(opnd_get_reg(o2));
    bool mem = opnd_is_memory_reference(o3);
    int s2 = mem ? -1 : simd_idx(opnd_get_reg(o3));
    bool y = opnd_get_reg(dop) >= DR_REG_YMM0 && opnd_get_reg(dop) <= DR_REG_YMM15;
    bool scalar = type == FMA_SS || type == FMA_SD;
    bool dbl = type == FMA_PD || type == FMA_SD;

    if (g_cfg.fma == FMA_EXACT) {
        emu_desc_t desc;
        memset(&desc, 0, sizeof(desc));
        desc.kind = EMU_FMA;
        desc.opsz = scalar ? (dbl ? 8 : 4) : (y ? 32 : 16);
        desc.dst = (uint8_t)d;
        desc.src1 = (uint8_t)s1;
        desc.src2 = mem ? EMU_MEM : (uint8_t)s2;
        desc.fma_order = (uint8_t)order;
        desc.fma_op = (uint8_t)op;
        desc.fma_type = (uint8_t)type;
        slowpath_emit(c, in, &desc, mem ? o3 : opnd_create_null(), DR_REG_NULL);
        return true;
    }

    int MUL = scalar ? (dbl ? OP_vmulsd : OP_vmulss) : (dbl ? OP_vmulpd : OP_vmulps);
    int ADD = scalar ? (dbl ? OP_vaddsd : OP_vaddss) : (dbl ? OP_vaddpd : OP_vaddps);
    int SUB = scalar ? (dbl ? OP_vsubsd : OP_vsubss) : (dbl ? OP_vsubpd : OP_vsubps);
    int XOR = dbl ? OP_vxorpd : OP_vxorps;
    opnd_size_t esz = dbl ? OPSZ_8 : OPSZ_4;
    opnd_size_t vsz = y ? OPSZ_32 : OPSZ_16;

/* first-source / destination form of register i */
#define V(i) ((y && !scalar) ? Y(i) : X(i))
/* second-source (r/m position) form of register i */
#define W(i) (scalar ? XP((i), esz) : V(i))
    opnd_t M3 = mem ? o3 : W(s2); /* op3 in r/m position */
    opnd_t sign = scalar ? const_opnd(dbl ? CST_SIGN_SD : CST_SIGN_SS, OPSZ_16)
                         : const_opnd(dbl ? CST_SIGN_PD : CST_SIGN_PS, vsz);

    if (scalar && order == FMA_O231) {
        /* dst is the addend and must supply bits 127:esz of the result, so
         * it has to be the FIRST source of the final add/sub (VEX scalar
         * ops copy the upper bits from the first source). */
        int T = tmp_alloc(c);
        emit(c, I2(MUL, X(T), X(s1), M3));
        switch (op) {
        case FMA_MADD: emit(c, I2(ADD, X(d), X(d), W(T))); break;
        case FMA_NMADD: emit(c, I2(SUB, X(d), X(d), W(T))); break;
        default: {
            /* p - d = (-d) + p ;  -p - d = (-d) - p */
            int U = tmp_alloc(c);
            emit(c, I2(XOR, X(U), X(d), sign));
            emit(c, I2(op == FMA_MSUB ? ADD : SUB, X(d), X(U), W(T)));
            break;
        }
        }
        return true;
    }

    /* Addend as register index (or -1 for memory). */
    int addend = order == FMA_O132 ? s1 : (order == FMA_O213 ? s2 : d);
    opnd_t C2 = order == FMA_O132 ? W(s1) : (order == FMA_O213 ? M3 : W(d));
    bool addend_mem = order == FMA_O213 && mem;

    /* Product register.  A temp keeps the sequence restartable; when no temp
     * is free, forms whose destination is a multiplicand may multiply in
     * place (-inplace), saving a spill/restore pair. */
    bool inplace_ok = g_cfg.inplace && order != FMA_O231 && !addend_mem && addend != d;
    int T = tmp_try_free(c);
    if (T < 0)
        T = inplace_ok ? d : tmp_alloc(c);

    switch (order) {
    case FMA_O132: emit(c, I2(MUL, V(T), V(d), M3)); break;
    case FMA_O213: emit(c, I2(MUL, V(T), V(d), W(s1))); break;
    default: emit(c, I2(MUL, V(T), V(s1), M3)); break;
    }
    /* For scalar 132/213 the product register now carries dst's upper bits
     * (dst was the first source of the multiply), so it is a valid first
     * source for the final operation. */
    switch (op) {
    case FMA_MADD: emit(c, I2(ADD, V(d), V(T), C2)); break;
    case FMA_MSUB: emit(c, I2(SUB, V(d), V(T), C2)); break;
    case FMA_NMADD:
        if (!scalar && !addend_mem) {
            emit(c, I2(SUB, V(d), V(addend), W(T))); /* c - p */
        } else {
            emit(c, I2(XOR, V(T), V(T), sign));
            emit(c, I2(ADD, V(d), V(T), C2)); /* (-p) + c */
        }
        break;
    case FMA_NMSUB:
        emit(c, I2(XOR, V(T), V(T), sign));
        emit(c, I2(SUB, V(d), V(T), C2)); /* (-p) - c */
        break;
    case FMA_MADDSUB:
        /* VADDSUBPx subtracts in even elements and adds in odd ones, which
         * is exactly VFMADDSUB (SDM vol.2 ADDSUBPS / VFMADDSUB132PS). */
        emit(c, I2(dbl ? OP_vaddsubpd : OP_vaddsubps, V(d), V(T), C2));
        break;
    default: {
        /* VFMSUBADD = VADDSUB with a negated addend. */
        int U = tmp_alloc(c);
        emit(c, I1(dbl ? OP_vmovupd : OP_vmovups, V(U), sign));
        emit(c, I2(XOR, V(U), V(U), C2));
        emit(c, I2(dbl ? OP_vaddsubpd : OP_vaddsubps, V(d), V(T), V(U)));
        break;
    }
    }
#undef V
#undef W
    return true;
}

} /* namespace a2a */
