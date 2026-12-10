/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Liveness of ymm0-15 and of the six arithmetic flags.
 *
 * Inside the block a classic backward pass is used.  At the block end nothing
 * is known, so the successors are decoded (bounded look-ahead, see
 * -lookahead): a register/flag is dead if every explored path overwrites it
 * before reading it.  Everything undecided is treated as live.
 *
 * The same analysis covers the 16 GPRs (bit i = rax..r15 in DR order).
 *
 * -liveness abi additionally assumes the SysV AMD64 ABI at call/ret
 * boundaries (only xmm0-7 live at calls / indirect jumps, only xmm0-1 live at
 * ret, flags dead; GPRs: r11 dead at calls, only rax/rdx and the callee-saved
 * registers live at ret).  This is NOT safe for hand-written assembly with private
 * conventions or for -fipa-ra callers, hence it is opt-in.
 */
#include "common.h"

namespace a2a {

int
simd_idx(reg_id_t r)
{
    if (r >= DR_REG_XMM0 && r <= DR_REG_XMM15)
        return r - DR_REG_XMM0;
    if (r >= DR_REG_YMM0 && r <= DR_REG_YMM15)
        return r - DR_REG_YMM0;
    if (r >= DR_REG_ZMM0 && r <= DR_REG_ZMM15)
        return r - DR_REG_ZMM0;
    return -1;
}

static bool
touches_all_simd(int op)
{
    switch (op) {
    case OP_vzeroupper:
    case OP_vzeroall:
    case OP_xsave32:
    case OP_xsave64:
    case OP_xsaveopt32:
    case OP_xsaveopt64:
    case OP_xsavec32:
    case OP_xsavec64:
    case OP_xrstor32:
    case OP_xrstor64:
    case OP_fxsave32:
    case OP_fxsave64:
    case OP_fxrstor32:
    case OP_fxrstor64: return true;
    default: return false;
    }
}

static uint16_t
opnd_simd_mask(opnd_t o)
{
    uint16_t m = 0;
    if (opnd_is_reg(o)) {
        int i = simd_idx(opnd_get_reg(o));
        if (i >= 0)
            m |= (uint16_t)(1u << i);
    } else if (opnd_is_base_disp(o)) {
        int i = simd_idx(opnd_get_index(o)); /* VSIB */
        if (i >= 0)
            m |= (uint16_t)(1u << i);
    }
    return m;
}

void
simd_summarize(instr_t *in, uint16_t *use, uint16_t *def, uint16_t *kill)
{
    int op = instr_get_opcode(in);
    uint16_t reads = 0, writes = 0;
    if (touches_all_simd(op)) {
        *use = 0xffff;
        *def = 0xffff;
        *kill = 0;
        return;
    }
    for (int i = 0; i < instr_num_srcs(in); i++)
        reads |= opnd_simd_mask(instr_get_src(in, i));
    for (int i = 0; i < instr_num_dsts(in); i++) {
        opnd_t o = instr_get_dst(in, i);
        if (opnd_is_reg(o))
            writes |= opnd_simd_mask(o);
        else
            reads |= opnd_simd_mask(o);
    }
    *use = reads | writes;
    *def = writes;
    /* Only VEX-encoded writes clear bits 255:128 and therefore redefine the
     * whole ymm register (SDM vol.1 14.3).  Gathers merge into the old value.
     */
    bool merges = g_optab[op].kind == K_GATHER || g_optab[op].kind == K_MOVNTDQA;
    *kill = (g_op_is_vex[op] && !merges) ? (uint16_t)(writes & ~reads) : 0;
}

/* Reads/kills as seen by liveness.  VZEROUPPER keeps bits 127:0, so it
 * neither reads nor redefines a register in the sense that matters here
 * (a clobbered temp stays clobbered); VZEROALL redefines everything. */
static void
simd_live_summary(instr_t *in, uint16_t *reads, uint16_t *kills, uint16_t *use_out,
                  uint16_t *def_out)
{
    uint16_t use, def, kill;
    simd_summarize(in, &use, &def, &kill);
    int op = instr_get_opcode(in);
    if (op == OP_vzeroupper) {
        *reads = 0;
        *kills = 0;
    } else if (op == OP_vzeroall) {
        *reads = 0;
        *kills = 0xffff;
    } else {
        *reads = (uint16_t)(use & ~kill);
        *kills = kill;
    }
    if (use_out != NULL)
        *use_out = use;
    if (def_out != NULL)
        *def_out = def;
}

#define GPR_BIT(r) ((uint16_t)(1u << (reg_to_pointer_sized(r) - DR_REG_RAX)))
#define GPR_ALL ((uint16_t)0xffff)
/* rax rdx rbx rsp rbp r12-r15 */
#define GPR_LIVE_AT_RET ((uint16_t)(0x0001 | 0x0004 | 0x0008 | 0x0010 | 0x0020 | 0xf000))
#define GPR_LIVE_AT_CALL ((uint16_t)~0x0800) /* all but r11 */

static uint16_t
opnd_gpr_reads(opnd_t o)
{
    uint16_t m = 0;
    for (int i = 0; i < opnd_num_regs_used(o); i++) {
        reg_id_t r = opnd_get_reg_used(o, i);
        if (reg_is_gpr(r))
            m |= GPR_BIT(r);
    }
    return m;
}

/* reads: GPRs whose value is consumed; kills: GPRs fully overwritten
 * (64-bit writes and 32-bit writes, which zero-extend). */
static void
gpr_summarize(instr_t *in, uint16_t *reads, uint16_t *kills)
{
    uint16_t r = 0, k = 0;
    for (int i = 0; i < instr_num_srcs(in); i++)
        r |= opnd_gpr_reads(instr_get_src(in, i));
    for (int i = 0; i < instr_num_dsts(in); i++) {
        opnd_t o = instr_get_dst(in, i);
        if (opnd_is_reg(o)) {
            reg_id_t rr = opnd_get_reg(o);
            if (!reg_is_gpr(rr))
                continue;
            opnd_size_t sz = reg_get_size(rr);
            if (sz == OPSZ_8 || sz == OPSZ_4)
                k |= GPR_BIT(rr);
            else
                r |= GPR_BIT(rr); /* partial write keeps the other bits */
        } else {
            r |= opnd_gpr_reads(o); /* address registers */
        }
    }
    if (instr_is_syscall(in) || instr_is_interrupt(in) || instr_is_cti(in))
        k = 0; /* conservative: never treat a CTI's writes as kills */
    if (instr_is_syscall(in) || instr_is_interrupt(in))
        r = GPR_ALL;
    *reads = r;
    *kills = (uint16_t)(k & ~r);
}

void
flags_summarize(instr_t *in, uint *reads, uint *kills)
{
    uint f = instr_get_eflags(in, DR_QUERY_INCLUDE_ALL);
    *reads = f & EFLAGS_READ_6;
    uint w = EFLAGS_WRITE_TO_READ(f & EFLAGS_WRITE_6);
    switch (instr_get_opcode(in)) {
    /* A zero count leaves the flags untouched (SDM vol.2 SAL/SAR/SHL/SHR,
     * RCL/RCR/ROL/ROR, SHLD/SHRD), so these never kill. */
    case OP_shl:
    case OP_shr:
    case OP_sar:
    case OP_rol:
    case OP_ror:
    case OP_rcl:
    case OP_rcr:
    case OP_shld:
    case OP_shrd: w = 0; break;
    default: break;
    }
    if (instr_is_syscall(in) || instr_is_interrupt(in))
        *reads = FL_ALL;
    *kills = w & ~*reads;
}

/* ------------------------------------------------------------------ */
/* Look-ahead past the end of the block                                */
/* ------------------------------------------------------------------ */
#define LA_MAX_VISITED 24
struct la_t {
    uint16_t simd_live;
    uint16_t gpr_live;
    uint fl_live;
    int budget;
    /* Branch targets already explored, with the "decided" sets they were
     * entered with.  Re-entering with a superset cannot find new reads, so
     * loops terminate without consuming the budget. */
    int nvisited;
    app_pc vpc[LA_MAX_VISITED];
    uint16_t vsimd[LA_MAX_VISITED];
    uint16_t vgpr[LA_MAX_VISITED];
    uint vfl[LA_MAX_VISITED];
};

/* "done" sets: resources whose fate on the current path is decided. */
struct la_done_t {
    uint16_t s, g;
    uint f;
};

static bool
la_seen(la_t *la, app_pc pc, la_done_t d)
{
    for (int i = 0; i < la->nvisited; i++) {
        if (la->vpc[i] == pc && (la->vsimd[i] & ~d.s) == 0 && (la->vgpr[i] & ~d.g) == 0 &&
            (la->vfl[i] & ~d.f) == 0)
            return true;
    }
    if (la->nvisited < LA_MAX_VISITED) {
        la->vpc[la->nvisited] = pc;
        la->vsimd[la->nvisited] = d.s;
        la->vgpr[la->nvisited] = d.g;
        la->vfl[la->nvisited] = d.f;
        la->nvisited++;
    }
    return false;
}

static void
la_all_live(la_t *la, la_done_t d)
{
    la->simd_live |= (uint16_t)~d.s;
    la->gpr_live |= (uint16_t)~d.g;
    la->fl_live |= FL_ALL & ~d.f;
}

static void
la_at_ret(la_t *la, la_done_t d)
{
    la->simd_live |= (uint16_t)(0x0003 & ~d.s);
    la->gpr_live |= (uint16_t)(GPR_LIVE_AT_RET & ~d.g);
}

static void
la_at_call(la_t *la, la_done_t d)
{
    la->simd_live |= (uint16_t)(0x00ff & ~d.s);
    la->gpr_live |= (uint16_t)(GPR_LIVE_AT_CALL & ~d.g);
}

static void
la_scan(void *dc, app_pc pc, int depth, la_done_t d, la_t *la)
{
    instr_t in;
    if (la_seen(la, pc, d))
        return;
    instr_init(dc, &in);
    while (true) {
        if (d.s == 0xffff && d.g == 0xffff && (d.f & FL_ALL) == FL_ALL)
            break;
        if (la->budget-- <= 0 || pc == NULL) {
            la_all_live(la, d);
            break;
        }
        instr_reset(dc, &in);
        app_pc next = NULL;
        DR_TRY_EXCEPT(dc, { next = decode(dc, pc, &in); }, { next = NULL; });
        if (next == NULL) {
            la_all_live(la, d);
            break;
        }
        uint16_t sreads, skills, greads, gkills;
        uint fr, fk;
        simd_live_summary(&in, &sreads, &skills, NULL, NULL);
        gpr_summarize(&in, &greads, &gkills);
        flags_summarize(&in, &fr, &fk);
        la->simd_live |= (uint16_t)(sreads & ~d.s);
        d.s |= (uint16_t)(sreads | skills);
        la->gpr_live |= (uint16_t)(greads & ~d.g);
        d.g |= (uint16_t)(greads | gkills);
        la->fl_live |= fr & ~d.f;
        d.f |= fr | fk;

        if (instr_is_cti(&in)) {
            bool abi = g_cfg.live == LIVE_ABI;
            if (instr_is_ubr(&in) && opnd_is_pc(instr_get_target(&in))) {
                pc = opnd_get_pc(instr_get_target(&in));
                if (la_seen(la, pc, d))
                    break;
                continue;
            }
            if (instr_is_cbr(&in) && opnd_is_pc(instr_get_target(&in))) {
                if (depth >= 6) {
                    la_all_live(la, d);
                    break;
                }
                la_scan(dc, opnd_get_pc(instr_get_target(&in)), depth + 1, d, la);
                pc = next;
                continue;
            }
            if (instr_is_return(&in) && abi) {
                la_at_ret(la, d);
                break;
            }
            if (instr_is_call(&in) || instr_is_mbr(&in)) {
                if (abi) {
                    la_at_call(la, d);
                    break;
                }
                if (instr_is_call_direct(&in)) {
                    /* the return address push is not modelled: rsp is never
                     * a candidate anyway */
                    pc = opnd_get_pc(instr_get_target(&in));
                    continue;
                }
            }
            la_all_live(la, d);
            break;
        }
        if (instr_is_syscall(&in) || instr_is_interrupt(&in)) {
            la_all_live(la, d);
            break;
        }
        pc = next;
    }
    instr_free(dc, &in);
}

void
liveness_compute(bbctx *c)
{
    uint16_t live = 0xffff, glive = GPR_ALL;
    uint fl = FL_ALL;
    instr_t *last = instrlist_last_app(c->bb);

    if (c->complex_cf || g_cfg.live == LIVE_NONE || last == NULL) {
        for (int i = 0; i < c->n; i++) {
            c->live_after[i] = 0xffff;
            c->gpr_after[i] = GPR_ALL;
            c->fl_after[i] = FL_ALL;
        }
        /* use/def are still required by the temp allocator */
        int i = 0;
        for (instr_t *in = instrlist_first_app(c->bb); in != NULL;
             in = instr_get_next_app(in), i++) {
            uint16_t kill;
            simd_summarize(in, &c->use[i], &c->def[i], &kill);
        }
        return;
    }

    if (g_cfg.lookahead > 0) {
        /* The last instruction is summarized by the backward pass below; the
         * look-ahead starts from its successors. */
        la_t la;
        memset(&la, 0, sizeof(la));
        la.budget = g_cfg.lookahead;
        la_done_t d0 = { 0, 0, 0 };
        app_pc last_pc = instr_get_app_pc(last);
        app_pc fall = last_pc + instr_length(c->dc, last);
        bool abi = g_cfg.live == LIVE_ABI;
        if (!instr_is_cti(last)) {
            if (instr_is_syscall(last) || instr_is_interrupt(last))
                la_all_live(&la, d0);
            else
                la_scan(c->dc, fall, 0, d0, &la);
        } else if (instr_is_ubr(last) && opnd_is_pc(instr_get_target(last))) {
            la_scan(c->dc, opnd_get_pc(instr_get_target(last)), 0, d0, &la);
        } else if (instr_is_cbr(last) && opnd_is_pc(instr_get_target(last))) {
            la_scan(c->dc, opnd_get_pc(instr_get_target(last)), 1, d0, &la);
            la_scan(c->dc, fall, 1, d0, &la);
        } else if (instr_is_return(last) && abi) {
            la_at_ret(&la, d0);
        } else if ((instr_is_call(last) || instr_is_mbr(last)) && abi) {
            la_at_call(&la, d0);
        } else if (instr_is_call_direct(last)) {
            la_scan(c->dc, opnd_get_pc(instr_get_target(last)), 0, d0, &la);
        } else {
            la_all_live(&la, d0);
        }
        live = la.simd_live;
        glive = la.gpr_live;
        fl = la.fl_live;
    }

    /* Backward pass.  Walk the list tail-first using a small stack of
     * pointers gathered in order. */
    instr_t **v = (instr_t **)dr_thread_alloc(c->dc, sizeof(instr_t *) * c->n);
    int i = 0;
    for (instr_t *in = instrlist_first_app(c->bb); in != NULL;
         in = instr_get_next_app(in))
        v[i++] = in;
    for (i = c->n - 1; i >= 0; i--) {
        uint16_t reads, kills;
        uint fr, fk;
        uint16_t greads, gkills;
        c->live_after[i] = live;
        c->gpr_after[i] = glive;
        c->fl_after[i] = fl;
        simd_live_summary(v[i], &reads, &kills, &c->use[i], &c->def[i]);
        gpr_summarize(v[i], &greads, &gkills);
        flags_summarize(v[i], &fr, &fk);
        live = (uint16_t)((live & ~kills) | reads);
        glive = (uint16_t)((glive & ~gkills) | greads);
        fl = (fl & ~fk) | fr;
    }
    dr_thread_free(c->dc, v, sizeof(instr_t *) * c->n);
}

} /* namespace a2a */
