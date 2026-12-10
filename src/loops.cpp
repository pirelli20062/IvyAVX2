/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Spill hoisting for single-block loops ("parking").
 *
 * When no SIMD register is provably dead, the temp allocator spills a
 * victim to TLS and restores it before the block ends.  In a loop that
 * spill/restore pair runs every iteration, and because the next iteration's
 * spill stores the value the previous restore loaded, the store-forwarding
 * latency (~5-6 cycles on Ivy Bridge) becomes a loop-carried dependency.
 * The axpy kernel ran 3.7x slower than an AVX1 build because of it.
 *
 * For a block that ends with "X ; jcc <block start>", where X is an
 * application instruction that writes all six arithmetic flags without
 * reading any (cmp/test/sub/add/and/or/xor...), a victim that no application
 * instruction of the block references can stay spilled for the whole loop:
 *
 *       vmovups gs:[slot], ymmV        ; parked once
 *       mov     gs:[loop_gpr], R
 *       mov     R32, LOOP_BUDGET
 *   L:  <loop body, ymmV used as scratch, other temps as before>
 *       sub     R32, 1                 ; flags are dead here: X overwrites them
 *       jz      EXPIRE
 *       X                              ; application instruction
 *       <restores of other temps>
 *       jcc     L                      ; same condition as the app branch
 *       jmp     OUT
 *   EXPIRE:                            ; budget used up before X
 *       <restores of other temps>, restore ymmV, R
 *       jmp     <pc of X>              ; application-level exit
 *   OUT:
 *       restore ymmV, R
 *       jcc     <block start>          ; original branch, falls through
 *
 * The internal back edge does not return to DynamoRIO, so at most
 * LOOP_BUDGET iterations run before a normal fragment exit, where pending
 * asynchronous signals are delivered (DynamoRIO delays them until the
 * interrupted fragment exits).  R is any GPR that nothing in the block
 * touches; its application value is kept in TLS.  Because the budget check
 * sits before X, the flags inside the loop body are always the ones the
 * application computed, and temps_restore_state() restores ymmV and R, so a
 * fault anywhere in the body reports exactly the native register context.
 */
#include "common.h"

namespace a2a {

#define LOOP_BUDGET 256

static bool
is_jcc(int op)
{
    return (op >= OP_jo && op <= OP_jnle) || (op >= OP_jo_short && op <= OP_jnle_short);
}

static int
simd_slot_of(instr_t *in, bool *is_spill)
{
    if (!instr_is_meta(in) || instr_get_opcode(in) != OP_vmovups)
        return -1;
    opnd_t d = instr_get_dst(in, 0), s = instr_get_src(in, 0);
    opnd_t m = opnd_is_reg(d) ? s : d;
    if (!opnd_is_far_base_disp(m) || opnd_get_segment(m) != g_tls_seg ||
        opnd_get_base(m) != DR_REG_NULL || opnd_get_index(m) != DR_REG_NULL)
        return -1;
    int lo = (int)(g_tls_offs + TLS_SIMD0 * sizeof(void *));
    int disp = opnd_get_disp(m);
    if (disp < lo || disp >= lo + A2A_NUM_SIMD_SLOTS * 32 || ((disp - lo) & 31) != 0)
        return -1;
    *is_spill = !opnd_is_reg(d);
    return (disp - lo) / 32;
}

static bool
writes_all_flags_reads_none(instr_t *in)
{
    uint f = instr_get_eflags(in, DR_QUERY_INCLUDE_ALL);
    return (f & EFLAGS_READ_6) == 0 && (f & EFLAGS_WRITE_6) == EFLAGS_WRITE_6;
}

bool
loop_shape_ok(bbctx *c, app_pc tag)
{
    if (!g_cfg.loop_park || c->complex_cf)
        return false;
    instr_t *last = instrlist_last(c->bb);
    if (last == NULL || !instr_is_app(last) || !is_jcc(instr_get_opcode(last)) ||
        !opnd_is_pc(instr_get_target(last)) || opnd_get_pc(instr_get_target(last)) != tag)
        return false;
    instr_t *X = instr_get_prev_app(last);
    return X != NULL && writes_all_flags_reads_none(X) && !instr_is_cti(X);
}

/* Loop invariants whose high half the body extracts: extract once, before
 * the loop label, into a temp pinned for the whole block (parked with the
 * other spills).  Up to 4 registers. */
void
loop_hoist_invariants(bbctx *c, app_pc tag, bool (*aware_reader)(instr_t *))
{
    (void)tag;
    if (!g_cfg.hoist || !c->is_loop)
        return;
    uint16_t app_use = 0, app_def = 0, aware_use = 0;
    int i = 0;
    for (instr_t *in = instrlist_first_app(c->bb); in != NULL; in = instr_get_next_app(in), i++) {
        app_use |= c->use[i];
        app_def |= c->def[i];
        int op = instr_get_opcode(in);
        /* logic ops become split operations when a source is a pair */
        if (aware_reader(in) || op == OP_vpand || op == OP_vpandn || op == OP_vpor ||
            op == OP_vpxor)
            aware_use |= c->use[i];
    }
    uint16_t inv = (uint16_t)(aware_use & ~app_def);
    if (inv == 0)
        return;
    instr_t *first = instrlist_first_app(c->bb);
    c->where = first;
    c->pc = instr_get_app_pc(first);
    c->idx = 0;
    c->simd_live = 0xffff;
    c->cur_use = 0;
    c->pinned = 0;
    int count = 0;
    /* at most 3: they occupy spill slots for the whole block (8 in total) */
    for (int r = 0; r < 16 && count < 3; r++) {
        if (!(inv & (1u << r)))
            continue;
        int t = tmp_alloc_block(c, app_use);
        if (t < 0)
            break;
        emit(c, instr_create_1dst_2src(c->dc, OP_vextractf128, X(t), Y(r),
                                       opnd_create_immed_int(1, OPSZ_1)));
        hold_set(c, t, r);
        count++;
    }
    if (count > 0) {
        c->prologue_end = INSTR_CREATE_label(c->dc);
        instrlist_meta_preinsert(c->bb, first, c->prologue_end);
    }
}

bool
loop_park(bbctx *c, app_pc tag)
{
    if (!loop_shape_ok(c, tag) || c->meta_cf)
        return false;
    instr_t *last = instrlist_last(c->bb);
    instr_t *X = instr_get_prev_app(last);

    uint16_t app_simd = 0;
    for (int i = 0; i < c->n; i++)
        app_simd |= c->use[i];

    instr_t *spill[A2A_NUM_SIMD_SLOTS], *restore[A2A_NUM_SIMD_SLOTS];
    int nsp[A2A_NUM_SIMD_SLOTS], nre[A2A_NUM_SIMD_SLOTS];
    memset(nsp, 0, sizeof(nsp));
    memset(nre, 0, sizeof(nre));
    uint16_t gpr_used = (uint16_t)(c->app_gpr_use | (1u << (DR_REG_RSP - DR_REG_RAX)));
    for (instr_t *in = instrlist_first(c->bb); in != NULL; in = instr_get_next(in)) {
        if (instr_is_label(in))
            continue;
        for (reg_id_t r = DR_REG_RAX; r <= DR_REG_R15; r++) {
            if (instr_uses_reg(in, r))
                gpr_used |= (uint16_t)(1u << (r - DR_REG_RAX));
        }
        bool sp;
        int s = simd_slot_of(in, &sp);
        if (s < 0)
            continue;
        if (sp) {
            spill[s] = in;
            nsp[s]++;
        } else {
            restore[s] = in;
            nre[s]++;
        }
    }
    reg_id_t R = DR_REG_NULL;
    for (int i = 15; i >= 0 && R == DR_REG_NULL; i--) {
        if ((gpr_used & (1u << i)) == 0)
            R = (reg_id_t)(DR_REG_RAX + i);
    }
    if (R == DR_REG_NULL)
        return false;

    /* tail = meta instructions between X and the final jump */
    auto in_tail = [&](instr_t *t) {
        for (instr_t *in = instr_get_next(X); in != NULL && in != last; in = instr_get_next(in)) {
            if (in == t)
                return true;
        }
        return false;
    };
    bool parked[A2A_NUM_SIMD_SLOTS];
    bool any = false;
    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        parked[s] = false;
        if (nsp[s] != 1 || nre[s] != 1)
            continue;
        int r = simd_idx(opnd_get_reg(instr_get_dst(restore[s], 0)));
        if (r < 0 || (app_simd & (1u << r)) != 0 || !in_tail(restore[s]))
            continue;
        parked[s] = true;
        any = true;
    }
    if (!any)
        return false;
    for (instr_t *in = instr_get_next(X); in != last; in = instr_get_next(in)) {
        if (instr_is_app(in) || (!instr_is_label(in) && instr_is_cti(in)))
            return false; /* unexpected shape */
    }

    void *dc = c->dc;
    /* Anchor: a fresh label at the very start.  instrlist_first() itself may
     * be one of the spills that are moved below. */
    instr_t *first = INSTR_CREATE_label(dc);
    instrlist_meta_preinsert(c->bb, instrlist_first(c->bb), first);
    app_pc x_pc = instr_get_app_pc(X);
    app_pc tail_pc = instr_get_app_pc(last);
    instr_t *loop_label = INSTR_CREATE_label(dc);
    instr_t *out_label = INSTR_CREATE_label(dc);
    instr_t *expire_label = INSTR_CREATE_label(dc);
    reg_id_t R32 = reg_resize_to_opsz(R, OPSZ_4);
    auto head = [&](instr_t *in) {
        instr_set_translation(in, tag);
        instrlist_meta_preinsert(c->bb, first, in);
    };
    auto put = [&](instr_t *where, instr_t *in, app_pc xl8) {
        instr_set_translation(in, xl8);
        instrlist_meta_preinsert(c->bb, where, in);
    };
    /* the rest of the tail (pair assembly, non-parked restores), cloned for
     * the EXPIRE path */
    instr_t *other[64];
    int nother = 0;
    for (instr_t *in = instr_get_next(X); in != last; in = instr_get_next(in)) {
        if (instr_is_label(in))
            continue;
        bool sp;
        int s = simd_slot_of(in, &sp);
        if (s >= 0 && !sp && parked[s])
            continue;
        if (nother == (int)(sizeof(other) / sizeof(other[0])))
            return false;
        other[nother++] = in;
    }
    auto parked_restores = [&](instr_t *where, app_pc xl8) {
        for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
            if (parked[s])
                put(where, instr_clone(dc, restore[s]), xl8);
        }
        put(where, INSTR_CREATE_mov_ld(dc, opnd_create_reg(R), tls_opnd(TLS_LOOP_GPR, OPSZ_8)),
            xl8);
    };

    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        if (!parked[s])
            continue;
        instrlist_remove(c->bb, spill[s]);
        head(spill[s]);
        instrlist_remove(c->bb, restore[s]);
    }
    head(INSTR_CREATE_mov_st(dc, tls_opnd(TLS_LOOP_GPR, OPSZ_8), opnd_create_reg(R)));
    head(INSTR_CREATE_mov_imm(dc, opnd_create_reg(R32),
                              opnd_create_immed_int(LOOP_BUDGET, OPSZ_4)));
    if (c->prologue_end != NULL && !c->perm_released)
        instrlist_meta_postinsert(c->bb, c->prologue_end, loop_label);
    else
        instrlist_meta_preinsert(c->bb, first, loop_label);

    /* budget check right before X */
    put(X, INSTR_CREATE_sub(dc, opnd_create_reg(R32), opnd_create_immed_int(1, OPSZ_1)), x_pc);
    put(X, INSTR_CREATE_jcc(dc, OP_jz, opnd_create_instr(expire_label)), x_pc);

    int op = instr_get_opcode(last);
    if (op >= OP_jo_short && op <= OP_jnle_short)
        op = op - OP_jo_short + OP_jo;
    put(last, INSTR_CREATE_jcc(dc, op, opnd_create_instr(loop_label)), tail_pc);
    put(last, INSTR_CREATE_jmp(dc, opnd_create_instr(out_label)), tail_pc);
    instrlist_meta_preinsert(c->bb, last, expire_label);
    for (int i = 0; i < nother; i++)
        put(last, instr_clone(dc, other[i]), x_pc);
    parked_restores(last, x_pc);
    instr_t *jmp = INSTR_CREATE_jmp(dc, opnd_create_pc(x_pc));
    instr_set_translation(jmp, x_pc);
    instrlist_preinsert(c->bb, last, jmp); /* application-level exit */
    instrlist_meta_preinsert(c->bb, last, out_label);
    parked_restores(last, tail_pc);
    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        if (parked[s])
            instr_destroy(dc, restore[s]);
    }
    return true;
}

} /* namespace a2a */
