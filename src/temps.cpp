/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* SIMD temporary registers.
 *
 * Preference order for a temp:
 *   1. a register already spilled in this block and not referenced by the
 *      current instruction (free: its app value is safe in TLS);
 *   2. a register that is dead after the current instruction;
 *   3. a "holder" (cached copy of some ymm high half, see hold_*) - evicted;
 *   4. a fresh spill of the register whose next use is the farthest away.
 *
 * Spills go to raw TLS slots addressed directly through the DR TLS segment
 * (`vmovups %ymmN -> %gs:offs`), so no GPR is needed.  A spilled register
 * stays spilled across consecutive rewritten instructions (-lazy_spill) and is
 * reloaded before the next app instruction that references it, before any
 * control transfer / syscall, and at the block end.
 *
 * Faults and asynchronous translations in between are handled by
 * temps_restore_state(): it re-decodes the fragment from its start up to the
 * interrupted pc, tracks our spill/restore instructions and patches the app
 * values back into the signal mcontext.
 */
#include "common.h"

namespace a2a {

static inline opnd_t
slot_opnd(int slot)
{
    return tls_opnd(TLS_SIMD0 + slot * 4, OPSZ_32);
}

void
temps_init(void)
{
}

void
temps_bb_begin(bbctx *c)
{
    for (int i = 0; i < A2A_NUM_SIMD_SLOTS; i++)
        c->slot_reg[i] = -1;
    c->spilled = 0;
    c->pinned = 0;
    c->cur_use = 0;
    for (int i = 0; i < 16; i++) {
        c->hold_src[i] = -1;
        c->pend[i] = -1;
        c->pend_owner[i] = -1;
    }
    c->pair_made = 0;
    c->perm = 0;
    c->prologue_end = NULL;
    c->perm_released = false;
}

/* ---- high-half cache ---- */
void
hold_set(bbctx *c, int temp, int src)
{
    if (!g_cfg.hi_cache || c->complex_cf)
        return;
    c->hold_src[temp] = (int8_t)src;
}

int
hold_find(bbctx *c, int src)
{
    if (c->pend[src] >= 0)
        return c->pend[src];
    for (int t = 0; t < 16; t++) {
        if (c->hold_src[t] == src)
            return t;
    }
    return -1;
}

void
hold_drop_temp(bbctx *c, int temp)
{
    c->hold_src[temp] = -1;
}

void
hold_drop_src(bbctx *c, int src)
{
    for (int t = 0; t < 16; t++) {
        if (c->hold_src[t] == src)
            c->hold_src[t] = -1;
    }
}

/* ---- lazily assembled ymm pairs ---- */
static uint16_t
pend_temps(bbctx *c)
{
    uint16_t m = 0;
    for (int t = 0; t < 16; t++) {
        if (c->pend_owner[t] >= 0)
            m |= (uint16_t)(1u << t);
    }
    return m;
}

void
pair_drop(bbctx *c, int d)
{
    int t = c->pend[d];
    if (t < 0)
        return;
    c->pend[d] = -1;
    c->pend_owner[t] = -1;
    hold_drop_temp(c, t);
}

/* Records that ymm d = (X(d), X(t)) and emits the marker that
 * temps_restore_state() uses to rebuild ymm d if the thread is interrupted
 * before the pair is assembled.  The marker is a multi-byte NOP
 * ("nopl A2A_PAIR_MARK + d*16 + t"): no execution port, no side effects. */
void
pair_set(bbctx *c, int d, int t)
{
    if (c->pend[d] >= 0 && c->pend[d] != t)
        pair_drop(c, d);
    hold_drop_src(c, d);
    if (c->pend_owner[t] >= 0 && c->pend_owner[t] != d)
        pair_drop(c, c->pend_owner[t]);
    c->pend[d] = (int8_t)t;
    c->pend_owner[t] = (int8_t)d;
    c->hold_src[t] = (int8_t)d;
    c->pair_made |= (uint16_t)(1u << d);
    instr_t *m = instr_create_0dst_1src(
        c->dc, OP_nop_modrm,
        opnd_create_base_disp(DR_REG_NULL, DR_REG_NULL, 0, A2A_PAIR_MARK + d * 16 + t, OPSZ_4));
    emit_tls(c, m);
}

static void
pair_materialize_at(bbctx *c, int d, instr_t *where, bool append)
{
    int t = c->pend[d];
    if (t < 0)
        return;
    instr_t *in = instr_create_1dst_3src(c->dc, OP_vinsertf128, Y(d), Y(d), X(t),
                                         opnd_create_immed_int(1, OPSZ_1));
    if (where != NULL)
        instr_set_translation(in, instr_get_app_pc(where));
    else
        instr_set_translation(in, c->pc);
    if (append)
        instrlist_meta_append(c->bb, in);
    else
        instrlist_meta_preinsert(c->bb, where, in);
    c->pend[d] = -1;
    c->pend_owner[t] = -1;
    /* t still equals the high half: keep it as cache, unless the current
     * instruction is about to redefine d */
    bool redefined = c->idx < c->n && (c->def[c->idx] & (1u << d)) != 0;
    c->hold_src[t] = redefined ? -1 : (int8_t)d;
}

void
pair_materialize(bbctx *c, int d)
{
    pair_materialize_at(c, d, c->where, false);
}

void
pairs_materialize_mask(bbctx *c, uint16_t mask)
{
    for (int d = 0; d < 16; d++) {
        if ((mask & (1u << d)) && c->pend[d] >= 0)
            pair_materialize(c, d);
    }
}

/* The register holding d's pending high half is about to be used by the
 * instruction: move the half to a free register (a move-eliminated VMOVAPS
 * on Ivy Bridge) instead of assembling d; assemble if nothing is free. */
void
pair_relocate_or_materialize(bbctx *c, int d, uint16_t avoid)
{
    int t = c->pend[d];
    uint16_t saved = c->cur_use;
    c->cur_use = (uint16_t)(c->cur_use | avoid | (1u << d));
    int t2 = tmp_cheap(c);
    c->cur_use = saved;
    if (t2 < 0) {
        pair_materialize(c, d);
        return;
    }
    c->pinned &= (uint16_t)~(1u << t2); /* only reserved by the pair */
    emit_tls(c, instr_create_1dst_1src(c->dc, OP_vmovaps, X(t2), X(t)));
    pair_set(c, d, t2); /* releases t, emits a new marker */
    c->pair_made &= (uint16_t)~(1u << d); /* not a result of this instruction */
}

void
finish_split(bbctx *c, int d, int lo, int hi)
{
    if (g_cfg.lazy_ymm && !c->complex_cf) {
        if (lo != d)
            emit(c, instr_create_1dst_1src(c->dc, OP_vmovaps, X(d), X(lo)));
        pair_set(c, d, hi);
        return;
    }
    emit(c, instr_create_1dst_3src(c->dc, OP_vinsertf128, Y(d), Y(lo), X(hi),
                                   opnd_create_immed_int(1, OPSZ_1)));
    hold_drop_src(c, d);
    hold_set(c, hi, d);
}

/* ---- spill / restore ---- */
static void
emit_restore(bbctx *c, int slot, instr_t *where, bool append)
{
    int r = c->slot_reg[slot];
    if (c->pend_owner[r] >= 0) /* r carries a pending high half: assemble first */
        pair_materialize_at(c, c->pend_owner[r], where, append);
    instr_t *in = instr_create_1dst_1src(c->dc, OP_vmovups, Y(r), slot_opnd(slot));
    if (where != NULL)
        instr_set_translation(in, instr_get_app_pc(where));
    if (append)
        instrlist_meta_append(c->bb, in);
    else
        instrlist_meta_preinsert(c->bb, where, in);
    c->slot_reg[slot] = -1;
    c->spilled &= (uint16_t)~(1u << r);
    c->perm &= (uint16_t)~(1u << r);
    hold_drop_temp(c, r);
    hold_drop_src(c, r); /* r gets its application value back */
}

void
temps_restore_all(bbctx *c, instr_t *where)
{
    for (int d = 0; d < 16; d++)
        pair_materialize_at(c, d, where, where == NULL);
    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        if (c->slot_reg[s] >= 0)
            emit_restore(c, s, where, where == NULL);
    }
}

static bool
ends_block(instr_t *in)
{
    return instr_is_cti(in) || instr_is_syscall(in) || instr_is_interrupt(in) ||
        instr_get_opcode(in) == OP_ud2 || instr_get_opcode(in) == OP_hlt;
}

void
temps_before_instr(bbctx *c, instr_t *in, bool rewritten)
{
    uint16_t use = c->use[c->idx], def = c->def[c->idx];
    c->pinned = 0;
    c->cur_use = use;
    c->pair_made = 0;
    /* Pairs: an instruction that is not rewritten by a pair-aware handler
     * sees the architectural registers, so every pair it touches is
     * assembled first - unless it simply overwrites the register (VEX write
     * that does not read it), in which case the pair is dropped.  A pending
     * high half that lives in a register the instruction touches is
     * assembled as well (its holder is about to change). */
    if (!rewritten) {
        uint16_t u2, d2, kill;
        simd_summarize(in, &u2, &d2, &kill);
        bool all = ends_block(in);
        for (int d = 0; d < 16; d++) {
            if (c->pend[d] < 0)
                continue;
            uint16_t bd = (uint16_t)(1u << d), bt = (uint16_t)(1u << c->pend[d]);
            if (all || (u2 & bt) || ((u2 & bd) && !(kill & bd)))
                pair_materialize(c, d);
            else if (kill & bd)
                pair_drop(c, d);
        }
    } else {
        /* the handler may use any register the instruction references */
        uint16_t u2, d2, kill;
        simd_summarize(in, &u2, &d2, &kill);
        for (int d = 0; d < 16; d++) {
            if (c->pend[d] < 0)
                continue;
            if (kill & (1u << d))
                pair_drop(c, d); /* pure destination: old value is dead */
            else if (use & (1u << c->pend[d]))
                pair_relocate_or_materialize(c, d, use);
        }
    }
    /* Registers written by this instruction invalidate cached high halves,
     * both as cache source and as cache holder. */
    for (int r = 0; r < 16; r++) {
        if (def & (1u << r)) {
            hold_drop_src(c, r);
            hold_drop_temp(c, r);
        }
    }
    bool all = ends_block(in) || c->complex_cf || !g_cfg.lazy_spill ||
        (!rewritten && g_optab[instr_get_opcode(in)].kind == K_UNSUPPORTED);
    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        int r = c->slot_reg[s];
        if (r >= 0 && (all || (use & (1u << r))))
            emit_restore(c, s, in, false);
    }
}

void
temps_bb_end(bbctx *c)
{
    /* Only reached with spills pending when the block does not end in a
     * control transfer (fall-through into the next block). */
    temps_restore_all(c, NULL);
}

void
tmp_pin(bbctx *c, int r)
{
    c->pinned |= (uint16_t)(1u << r);
}

static int
take(bbctx *c, int r)
{
    /* r is dead (or parked in TLS): a pair whose low half it holds is dead
     * too and needs no assembly */
    if (c->pend[r] >= 0)
        pair_drop(c, r);
    hold_drop_temp(c, r);
    /* r's contents are about to change: cached copies of its high half are
     * stale from now on (found by the loop fuzzer) */
    hold_drop_src(c, r);
    tmp_pin(c, r);
    return r;
}

/* Distance to the next application reference of ymm r in this block
 * (n+1 if none).  Temps that hold a pair's high half live on after the
 * current instruction, so the farthest-referenced free register is best. */
static int
next_use_dist(bbctx *c, int r)
{
    for (int j = c->idx + 1; j < c->n; j++) {
        if (c->use[j] & (1u << r))
            return j - c->idx;
    }
    return c->n + 1;
}

int
tmp_try_free(bbctx *c)
{
    uint16_t busy = (uint16_t)(c->pinned | c->cur_use | pend_temps(c) | c->perm);
    /* 1/2: spilled-and-free or dead, preferring non-holders and registers
     * the block does not reference again soon */
    for (int pass = 0; pass < 2; pass++) {
        int best = -1, best_dist = -1;
        for (int r = 15; r >= 0; r--) {
            uint16_t b = (uint16_t)(1u << r);
            if (busy & b)
                continue;
            bool is_free = (c->spilled & b) || !(c->simd_live & b);
            if (!is_free)
                continue;
            if (pass == 0 && c->hold_src[r] >= 0)
                continue;
            int dist = next_use_dist(c, r);
            if (dist > best_dist) {
                best_dist = dist;
                best = r;
            }
        }
        if (best >= 0)
            return take(c, best);
    }
    return -1;
}

/* Frees the high-half register of some pair by assembling it.  Pairs of
 * registers the current instruction reads are kept (they would only be
 * extracted again) unless `any` is set. */
int
tmp_cheap(bbctx *c)
{
    return c->is_loop ? tmp_alloc(c) : tmp_try_free(c);
}

bool
reg_read_later(bbctx *c, int r)
{
    return next_use_dist(c, r) <= c->n;
}

int
tmp_alloc_block(bbctx *c, uint16_t app_use)
{
    uint16_t busy = (uint16_t)(app_use | c->perm | c->pinned | pend_temps(c));
    int pick = -1;
    /* dead for the whole block: unreferenced and not live at the end */
    for (int r = 15; r >= 0 && pick < 0; r--) {
        uint16_t b = (uint16_t)(1u << r);
        if (!(busy & b) && !(c->live_after[c->n - 1] & b))
            pick = r;
    }
    if (pick < 0) {
        int slot = -1;
        for (int s = 0; s < A2A_NUM_SIMD_SLOTS && slot < 0; s++) {
            if (c->slot_reg[s] < 0)
                slot = s;
        }
        for (int r = 15; r >= 0 && pick < 0 && slot >= 0; r--) {
            if (!(busy & (1u << r)) && !(c->spilled & (1u << r)))
                pick = r;
        }
        if (pick < 0)
            return -1;
        instr_t *in = instr_create_1dst_1src(c->dc, OP_vmovups, slot_opnd(slot), Y(pick));
        emit_tls(c, in);
        c->slot_reg[slot] = (int8_t)pick;
        c->spilled |= (uint16_t)(1u << pick);
    }
    hold_drop_temp(c, pick);
    hold_drop_src(c, pick);
    c->perm |= (uint16_t)(1u << pick);
    return pick;
}

static int
evict_pair(bbctx *c, bool any)
{
    for (int d = 0; d < 16; d++) {
        int t = c->pend[d];
        if (t < 0 || (c->pinned & (1u << t)) || (c->cur_use & (1u << t)) ||
            (c->pinned & (1u << d)))
            continue;
        if (!any && (c->cur_use & (1u << d)))
            continue;
        pair_materialize(c, d);
        return take(c, t);
    }
    return -1;
}

int
tmp_alloc(bbctx *c)
{
    int r = tmp_try_free(c);
    if (r >= 0)
        return r;
    /* Outside loops, assembling a pair (1 uop) is cheaper than a spill (2
     * memory operations).  In a single-block loop the spill is hoisted out
     * of the loop by loop_park(), so spilling is preferred there. */
    if (!c->is_loop) {
        r = evict_pair(c, false);
        if (r >= 0)
            return r;
    }
    uint16_t busy = (uint16_t)(c->pinned | c->cur_use | pend_temps(c) | c->perm);
    /* 4: spill the register whose next reference is the farthest away */
    int best = -1, best_dist = -1;
    for (r = 15; r >= 0; r--) {
        if (busy & (1u << r))
            continue;
        int dist = c->n + 1;
        for (int j = c->idx + 1; j < c->n; j++) {
            if (c->use[j] & (1u << r)) {
                dist = j - c->idx;
                break;
            }
        }
        if (dist > best_dist) {
            best_dist = dist;
            best = r;
        }
    }
    int slot = -1;
    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        if (c->slot_reg[s] < 0) {
            slot = s;
            break;
        }
    }
    if (best < 0 || slot < 0) {
        r = evict_pair(c, true);
        if (r >= 0)
            return r;
        /* Hoisted high halves are only caches: give one back to the pool. */
        for (int t = 0; t < 16; t++) {
            uint16_t b = (uint16_t)(1u << t);
            if ((c->perm & b) && !(c->pinned & b) && !(c->cur_use & b)) {
                c->perm &= (uint16_t)~b;
                /* The loop body assumed t to be invariant: the extraction can
                 * no longer stay outside the loop (see loop_park). */
                c->perm_released = true;
                return take(c, t);
            }
        }
        char dis[128];
        instr_disassemble_to_buffer(c->dc, c->where, dis, sizeof(dis));
        int nslots = 0;
        for (int s2 = 0; s2 < A2A_NUM_SIMD_SLOTS; s2++)
            nslots += c->slot_reg[s2] >= 0;
        a2a_fatal("out of SIMD temporaries at " PFX " (%s): pinned=%04x use=%04x pend=%04x "
                  "perm=%04x spilled=%04x slots=%d best=%d",
                  c->pc, dis, c->pinned, c->cur_use, pend_temps(c), c->perm, c->spilled,
                  nslots, best);
    }
    if (c->pend[best] >= 0) /* never spill a half-assembled register */
        pair_materialize(c, best);
    instr_t *in = instr_create_1dst_1src(c->dc, OP_vmovups, slot_opnd(slot), Y(best));
    emit_tls(c, in);
    c->slot_reg[slot] = (int8_t)best;
    c->spilled |= (uint16_t)(1u << best);
    return take(c, best);
}

/* ------------------------------------------------------------------ */
/* State restoration                                                   */
/* ------------------------------------------------------------------ */
bool
temps_restore_state(void *drcontext, bool restore_memory, dr_restore_state_info_t *info)
{
    (void)restore_memory;
    if (info->fragment_info.cache_start_pc == NULL || !info->raw_mcontext_valid)
        return true;
    per_thread_t *pt = (per_thread_t *)drmgr_get_tls_field(drcontext, g_tls_idx);
    if (pt == NULL)
        return true;
    int8_t slot_reg[A2A_NUM_SIMD_SLOTS];
    for (int i = 0; i < A2A_NUM_SIMD_SLOTS; i++)
        slot_reg[i] = -1;

    byte *pc = info->fragment_info.cache_start_pc;
    byte *end = (byte *)info->raw_mcontext->pc;
    int lo = (int)(g_tls_offs + TLS_SIMD0 * sizeof(void *));
    int hi = lo + A2A_NUM_SIMD_SLOTS * 32;
    int fl_slot = (int)(g_tls_offs + TLS_FLAGS_SAVE * sizeof(void *));
    int gpr_slot = (int)(g_tls_offs + TLS_LOOP_GPR * sizeof(void *));
    bool flags_parked = false;
    reg_id_t gpr_parked = DR_REG_NULL;
    int gs_lo = (int)(g_tls_offs + TLS_GSPILL0 * sizeof(void *));
    int gs_hi = gs_lo + A2A_NUM_GPR_SLOTS * (int)sizeof(void *);
    reg_id_t gspill_reg[A2A_NUM_GPR_SLOTS];
    for (int k = 0; k < A2A_NUM_GPR_SLOTS; k++)
        gspill_reg[k] = DR_REG_NULL;
    int8_t pend[16];
    for (int i = 0; i < 16; i++)
        pend[i] = -1;
    instr_t in;
    instr_init(drcontext, &in);
    bool any = false;
    while (pc != NULL && pc < end) {
        instr_reset(drcontext, &in);
        pc = decode(drcontext, pc, &in);
        if (pc == NULL)
            break;
        int op = instr_get_opcode(&in);
        if (op == OP_nop_modrm) {
            opnd_t m = instr_get_src(&in, 0);
            int disp = opnd_is_base_disp(m) ? opnd_get_disp(m) : 0;
            if ((disp & 0xffff0000) == A2A_PAIR_MARK) {
                pend[(disp >> 4) & 15] = (int8_t)(disp & 15);
                any = true;
            }
            continue;
        }
        /* any write to a register ends its pair (assembly or redefinition) */
        for (int i = 0; i < instr_num_dsts(&in); i++) {
            opnd_t dst = instr_get_dst(&in, i);
            if (opnd_is_reg(dst)) {
                int r = simd_idx(opnd_get_reg(dst));
                if (r >= 0)
                    pend[r] = -1;
            }
        }
        if (op == OP_mov_st && opnd_is_far_base_disp(instr_get_dst(&in, 0)) &&
            opnd_get_segment(instr_get_dst(&in, 0)) == g_tls_seg &&
            opnd_get_disp(instr_get_dst(&in, 0)) == fl_slot) {
            flags_parked = true; /* aflags_reserve_if() saved the app flags */
            continue;
        }
        if ((op == OP_mov_st || op == OP_mov_ld) && instr_num_srcs(&in) == 1) {
            opnd_t d = instr_get_dst(&in, 0), sop = instr_get_src(&in, 0);
            opnd_t m = op == OP_mov_st ? d : sop;
            opnd_t r = op == OP_mov_st ? sop : d;
            if (opnd_is_far_base_disp(m) && opnd_get_segment(m) == g_tls_seg &&
                opnd_get_disp(m) == gpr_slot && opnd_is_reg(r)) {
                /* loops.cpp: counter register parked / restored */
                gpr_parked = op == OP_mov_st ? opnd_get_reg(r) : (reg_id_t)DR_REG_NULL;
                continue;
            }
            if (opnd_is_far_base_disp(m) && opnd_get_segment(m) == g_tls_seg &&
                opnd_get_base(m) == DR_REG_NULL && opnd_get_index(m) == DR_REG_NULL &&
                opnd_get_disp(m) >= gs_lo && opnd_get_disp(m) < gs_hi && opnd_is_reg(r) &&
                opnd_get_size(m) == OPSZ_8) {
                /* h_gpr.cpp: scratch GPR spilled / restored */
                int k = (opnd_get_disp(m) - gs_lo) / (int)sizeof(void *);
                gspill_reg[k] = op == OP_mov_st ? opnd_get_reg(r) : (reg_id_t)DR_REG_NULL;
                continue;
            }
        }
        if (op == OP_sahf) {
            flags_parked = false; /* aflags_unreserve() put them back */
            continue;
        }
        if (op != OP_vmovups)
            continue;
        opnd_t d = instr_get_dst(&in, 0), s = instr_get_src(&in, 0);
        opnd_t m = opnd_is_reg(d) ? s : d;
        opnd_t r = opnd_is_reg(d) ? d : s;
        if (!opnd_is_far_base_disp(m) || opnd_get_segment(m) != g_tls_seg ||
            opnd_get_base(m) != DR_REG_NULL || opnd_get_index(m) != DR_REG_NULL ||
            !opnd_is_reg(r))
            continue;
        int disp = opnd_get_disp(m);
        if (disp < lo || disp >= hi || ((disp - lo) & 31) != 0)
            continue;
        int slot = (disp - lo) / 32;
        if (opnd_is_reg(d))
            slot_reg[slot] = -1; /* restore */
        else
            slot_reg[slot] = (int8_t)simd_idx(opnd_get_reg(r)); /* spill */
        any = true;
    }
    instr_free(drcontext, &in);
    /* Pairs first: they read the current temp registers, which the spill
     * restoration below may overwrite with application values. */
    if ((info->mcontext->flags & DR_MC_MULTIMEDIA) != 0) {
        for (int d = 0; d < 16; d++) {
            if (pend[d] >= 0)
                memcpy((byte *)&info->mcontext->simd[d] + 16, &info->mcontext->simd[pend[d]], 16);
        }
    }
    if (gpr_parked != DR_REG_NULL) {
        reg_set_value(gpr_parked, info->mcontext,
                      *(reg_t *)(pt->tls_base + TLS_LOOP_GPR * sizeof(void *)));
    }
    for (int k = 0; k < A2A_NUM_GPR_SLOTS; k++) {
        if (gspill_reg[k] != DR_REG_NULL) {
            reg_set_value(gspill_reg[k], info->mcontext,
                          *(reg_t *)(pt->tls_base + (TLS_GSPILL0 + k) * sizeof(void *)));
        }
    }
    if (flags_parked) {
        /* image = (lahf << 8) | seto: AH = SF ZF 0 AF 0 PF 1 CF, AL = OF */
        uint16_t img = *(uint16_t *)(pt->tls_base + TLS_FLAGS_SAVE * sizeof(void *));
        uint ah = img >> 8;
        reg_t fl = info->mcontext->xflags & ~(reg_t)0x8d5;
        fl |= ah & 0xd5;
        if (img & 0xff)
            fl |= 0x800;
        info->mcontext->xflags = fl;
    }
    if (!any)
        return true;
    for (int s = 0; s < A2A_NUM_SIMD_SLOTS; s++) {
        int r = slot_reg[s];
        if (r < 0)
            continue;
        if ((info->mcontext->flags & DR_MC_MULTIMEDIA) == 0)
            continue;
        memcpy(&info->mcontext->simd[r], pt->tls_base + (TLS_SIMD0 * sizeof(void *)) + s * 32,
               32);
    }
    return true;
}

} /* namespace a2a */
