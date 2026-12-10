/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* C slow path: exact emulation of rarely executed or bulky instructions.
 *
 * The code-cache call site (slowpath_emit) stores the app register file into
 * a per-thread emu_area_t through the assembly thunk (thunk.S), which then
 * calls a2a_slow_dispatch(); the whole excursion runs on a private stack.  Memory source operands are
 * loaded INLINE in the code cache before the jump, so faults are raised at
 * the original instruction with a clean state; the C code never touches app
 * memory.
 *
 * Cost: ~35 stores + ~35 loads + pushfq/popfq around the C function, about
 * 120-150 cycles on Ivy Bridge before the emulation itself.
 */
#include "common.h"
#include "softfma.h"
#include <xmmintrin.h>

namespace a2a {

#define SLOW_STACK_SIZE (64 * 1024)

/* Descriptors are immutable and shared by all threads; interned so that
 * re-translation of a block (trace building, cache flushes) does not grow
 * memory. */
#define DESC_TABLE_SIZE 4096
static emu_desc_t *g_descs[DESC_TABLE_SIZE];
static void *g_desc_lock;

static const emu_desc_t *
desc_intern(const emu_desc_t *d)
{
    uint h = 2166136261u;
    const uint8_t *p = (const uint8_t *)d;
    for (size_t i = 0; i < sizeof(*d); i++)
        h = (h ^ p[i]) * 16777619u;
    const emu_desc_t *res = NULL;
    dr_mutex_lock(g_desc_lock);
    for (uint n = 0; n < DESC_TABLE_SIZE; n++) {
        uint i = (h + n) % DESC_TABLE_SIZE;
        if (g_descs[i] == NULL) {
            g_descs[i] = (emu_desc_t *)dr_global_alloc(sizeof(emu_desc_t));
            *g_descs[i] = *d;
            res = g_descs[i];
            break;
        }
        if (memcmp(g_descs[i], d, sizeof(*d)) == 0) {
            res = g_descs[i];
            break;
        }
    }
    dr_mutex_unlock(g_desc_lock);
    if (res == NULL)
        a2a_fatal("slow-path descriptor table overflow");
    return res;
}

void
slowpath_init(void)
{
    g_desc_lock = dr_mutex_create();
}

void
slowpath_exit(void)
{
    for (uint i = 0; i < DESC_TABLE_SIZE; i++) {
        if (g_descs[i] != NULL)
            dr_global_free(g_descs[i], sizeof(emu_desc_t));
    }
    dr_mutex_destroy(g_desc_lock);
}

void
slowpath_thread_init(void *drcontext, per_thread_t *pt)
{
    (void)drcontext;
    pt->area = (emu_area_t *)dr_raw_mem_alloc(
        sizeof(emu_area_t), DR_MEMPROT_READ | DR_MEMPROT_WRITE, NULL);
    memset(pt->area, 0, sizeof(emu_area_t));
    pt->stack_base = (byte *)dr_raw_mem_alloc(
        SLOW_STACK_SIZE, DR_MEMPROT_READ | DR_MEMPROT_WRITE, NULL);
    pt->area->stack_top = (uint64_t)(pt->stack_base + SLOW_STACK_SIZE - 64);
    pt->area->thunk = (uint64_t)&a2a_slow_thunk;
}

void
slowpath_thread_exit(void *drcontext, per_thread_t *pt)
{
    (void)drcontext;
    dr_raw_mem_free(pt->area, sizeof(emu_area_t));
    dr_raw_mem_free(pt->stack_base, SLOW_STACK_SIZE);
}

/* ------------------------------------------------------------------ */
/* Call-site generation                                                */
/* ------------------------------------------------------------------ */
void
slowpath_emit(bbctx *c, instr_t *orig, const emu_desc_t *d, opnd_t mem, reg_id_t gpr_dst)
{
    void *dc = c->dc;
    const emu_desc_t *desc = desc_intern(d);
    gpr_reserve_exact(c, DR_REG_RAX);
    reg_id_t A = gpr_reserve_any(c, orig);
#define AT(off, sz) opnd_create_base_disp(A, DR_REG_NULL, 0, (int)(off), (sz))
    emit_tls(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(A), tls_opnd(TLS_AREA, OPSZ_8)));
    emit(c, INSTR_CREATE_mov_st(dc, AT(offsetof(emu_area_t, gpr[0]), OPSZ_8),
                                opnd_create_reg(DR_REG_RAX)));
    if (!opnd_is_null(mem)) {
        uint n = opnd_size_in_bytes(opnd_get_size(mem));
        if (n <= 8) {
            reg_id_t r = n == 8 ? DR_REG_RAX : DR_REG_EAX;
            opnd_size_t sz = n == 8 ? OPSZ_8 : OPSZ_4;
            emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(r), mem));
            emit(c, INSTR_CREATE_mov_st(dc, AT(offsetof(emu_area_t, mem), sz),
                                        opnd_create_reg(r)));
        } else {
            int T = tmp_alloc(c);
            opnd_size_t sz = n == 32 ? OPSZ_32 : OPSZ_16;
            opnd_t tr = n == 32 ? Y(T) : X(T);
            emit(c, I1(OP_vmovups, tr, mem));
            emit(c, I1(OP_vmovups, AT(offsetof(emu_area_t, mem), sz), tr));
        }
    }
    emit(c, INSTR_CREATE_mov_imm(dc, opnd_create_reg(DR_REG_RAX),
                                 opnd_create_immed_int((ptr_int_t)desc, OPSZ_8)));
    emit(c, INSTR_CREATE_mov_st(dc, AT(offsetof(emu_area_t, desc), OPSZ_8),
                                opnd_create_reg(DR_REG_RAX)));
    /* Switch to the private stack and CALL the thunk through the pointer in
     * the area.  No instr_t operands are used: such operands do not survive
     * trace construction in DR 11.3. */
    emit(c, INSTR_CREATE_mov_st(dc, AT(offsetof(emu_area_t, gpr[4]), OPSZ_8),
                                opnd_create_reg(DR_REG_RSP)));
    emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(DR_REG_RSP),
                                AT(offsetof(emu_area_t, stack_top), OPSZ_8)));
    emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(DR_REG_RAX), opnd_create_reg(A)));
    emit(c, INSTR_CREATE_call_ind(
                dc, opnd_create_base_disp(DR_REG_RAX, DR_REG_NULL, 0,
                                          (int)offsetof(emu_area_t, thunk), OPSZ_8)));
    emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(DR_REG_RSP),
                                AT(offsetof(emu_area_t, gpr[4]), OPSZ_8)));
    gpr_unreserve(c, DR_REG_RAX);
    if (gpr_dst == DR_REG_RAX) {
        emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(DR_REG_RAX),
                                    AT(offsetof(emu_area_t, gpr[0]), OPSZ_8)));
    }
    gpr_unreserve(c, A);
#undef AT
}

/* ------------------------------------------------------------------ */
/* Emulation                                                           */
/* ------------------------------------------------------------------ */
static uint64_t
soft_pext(uint64_t v, uint64_t m)
{
    uint64_t r = 0;
    for (uint64_t bit = 1; m != 0; m &= m - 1, bit <<= 1) {
        if (v & (m & -m))
            r |= bit;
    }
    return r;
}

static uint64_t
soft_pdep(uint64_t v, uint64_t m)
{
    uint64_t r = 0;
    for (uint64_t bit = 1; m != 0; m &= m - 1, bit <<= 1) {
        if (v & bit)
            r |= m & -m;
    }
    return r;
}

static void
emu_bits(emu_area_t *a, const emu_desc_t *d)
{
    uint64_t v = a->gpr[d->src1];
    uint64_t m;
    if (d->src2 == EMU_MEM)
        memcpy(&m, a->mem, 8);
    else
        m = a->gpr[d->src2];
    if (d->opsz == 4) {
        v &= 0xffffffffu;
        m &= 0xffffffffu;
    }
    a->gpr[d->dst] = d->kind == EMU_PEXT ? soft_pext(v, m) : soft_pdep(v, m);
}

static void
emu_fma(emu_area_t *a, const emu_desc_t *d)
{
    const bool dbl = d->fma_type == FMA_PD || d->fma_type == FMA_SD;
    const bool scalar = d->fma_type == FMA_SS || d->fma_type == FMA_SD;
    const uint esz = dbl ? 8 : 4;
    const uint n = scalar ? 1 : d->opsz / esz;
    const unsigned mxcsr = _mm_getcsr();
    uint8_t *op1 = a->ymm[d->dst];
    const uint8_t *op2 = a->ymm[d->src1];
    const uint8_t *op3 = d->src2 == EMU_MEM ? a->mem : a->ymm[d->src2];
    const uint8_t *fa, *fb, *fc; /* formula a*b+c */
    switch (d->fma_order) {
    case FMA_O132: fa = op1, fb = op3, fc = op2; break;
    case FMA_O213: fa = op2, fb = op1, fc = op3; break;
    default: fa = op2, fb = op3, fc = op1; break;
    }
    uint8_t out[32];
    for (uint i = 0; i < n; i++) {
        int np = 0, na = 0;
        switch (d->fma_op) {
        case FMA_MADD: break;
        case FMA_MSUB: na = 1; break;
        case FMA_NMADD: np = 1; break;
        case FMA_NMSUB: np = 1, na = 1; break;
        case FMA_MADDSUB: na = (i & 1) == 0; break; /* even: subtract */
        default: na = (i & 1) != 0; break;          /* FMSUBADD: odd: subtract */
        }
        if (dbl) {
            uint64_t x, y, z, r;
            memcpy(&x, fa + i * 8, 8);
            memcpy(&y, fb + i * 8, 8);
            memcpy(&z, fc + i * 8, 8);
            r = a2a_soft_fma64(x, y, z, np, na, mxcsr);
            memcpy(out + i * 8, &r, 8);
        } else {
            uint32_t x, y, z, r;
            memcpy(&x, fa + i * 4, 4);
            memcpy(&y, fb + i * 4, 4);
            memcpy(&z, fc + i * 4, 4);
            r = a2a_soft_fma32(x, y, z, np, na, mxcsr);
            memcpy(out + i * 4, &r, 4);
        }
    }
    /* Scalar forms keep bits 127:esz of op1; every VEX form zeroes the bits
     * above the vector length (SDM vol.2 VFMADD132SS / VEX.128 semantics). */
    uint bytes = n * esz;
    memcpy(op1, out, bytes);
    uint keep = scalar ? 16 : bytes;
    memset(op1 + keep, 0, 32 - keep);
}

} /* namespace a2a */

extern "C" void
a2a_slow_dispatch(a2a::emu_area_t *area)
{
    const a2a::emu_desc_t *d = (const a2a::emu_desc_t *)area->desc;
    switch (d->kind) {
    case a2a::EMU_PDEP:
    case a2a::EMU_PEXT: a2a::emu_bits(area, d); break;
    case a2a::EMU_FMA: a2a::emu_fma(area, d); break;
    default: break;
    }
}
