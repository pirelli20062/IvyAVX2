/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* AVX2 gathers (VPGATHERDD/DQ/QD/QQ, VGATHERDPS/DPD/QPS/QPD).
 *
 * The mask and index registers are copied to a TLS scratch area (read back
 * per element with scalar loads, which store forwarding serves); the result
 * is assembled in one or two xmm temporaries initialised from the destination
 * (masked-off elements keep their value) and written back at the end:
 *
 *     vmovups [G_MSK], mask ; vmovups [G_IDX], index
 *     vmovaps lo, dst.x ; vextractf128 hi, dst, 1      (ymm destinations)
 *     [save flags]                         TEST below clobbers them
 *     for each element i:
 *         test byte [G_MSK + i*ew + ew-1], 0x80 ; jz skip_i
 *         movsxd A, dword [G_IDX + 4*i]    (mov A, qword [G_IDX + 8*i])
 *         mov V, [base + A*scale + disp]   the only access to application memory
 *         vpinsrd/q lo|hi, lo|hi, V, lane
 *       skip_i:
 *     [restore flags]
 *     vinsertf128 dst, lo, hi, 1  /  vmovaps dst.x, lo   (zeroes unused parts)
 *     vxorps mask, mask, mask
 * (v2.3 built the result in memory and reloaded it with one 32-byte load
 * after eight small stores: a store-forwarding stall on every gather.)
 *
 * The application registers are not modified before the last element has
 * been loaded, so a fault (or a suspension) inside the sequence sees the
 * state before the gather and the gather restarts from scratch.  Architecturally
 * a fault would report the elements completed so far as done (cleared mask
 * bits); restarting instead loads them again, which is invisible unless a
 * signal handler inspects the mask register (documented in DESIGN.md).
 * Element loads keep their order, so the fault is reported for the first
 * faulting element, as on hardware. */
#include "common.h"

namespace a2a {

static opnd_t
tls_at(int slot, int byte_off, opnd_size_t sz)
{
    return opnd_create_far_base_disp(g_tls_seg, DR_REG_NULL, DR_REG_NULL, 0,
                                     (int)(g_tls_offs + slot * sizeof(void *)) + byte_off, sz);
}

static reg_id_t
as_ymm(reg_id_t r)
{
    return r >= DR_REG_XMM0 && r <= DR_REG_XMM15 ? (reg_id_t)(r - DR_REG_XMM0 + DR_REG_YMM0)
                                                 : r;
}

static reg_id_t
as_xmm(reg_id_t r)
{
    return r >= DR_REG_YMM0 && r <= DR_REG_YMM15 ? (reg_id_t)(r - DR_REG_YMM0 + DR_REG_XMM0)
                                                 : r;
}

bool
h_gather(bbctx *c, instr_t *in, const opinfo_t *oi)
{
    (void)oi;
    void *dc = c->dc;
    int op = instr_get_opcode(in);
    if (instr_num_dsts(in) != 2 || instr_num_srcs(in) < 2)
        return false;
    opnd_t dsto = instr_get_dst(in, 0), msko = instr_get_dst(in, 1);
    opnd_t mem = instr_get_src(in, 0);
    if (!opnd_is_reg(dsto) || !opnd_is_reg(msko) || !opnd_is_base_disp(mem))
        return false;
    reg_id_t dreg = opnd_get_reg(dsto), mreg = opnd_get_reg(msko);
    reg_id_t ireg = opnd_get_index(mem);
    reg_id_t base = opnd_get_base(mem);
    int scale = opnd_get_scale(mem);
    int disp = opnd_get_disp(mem);
    reg_id_t seg = opnd_get_segment(mem);
    if (scale == 0)
        scale = 1;

    bool idx_q = op == OP_vpgatherqd || op == OP_vpgatherqq || op == OP_vgatherqps ||
        op == OP_vgatherqpd;
    bool elt_q = op == OP_vpgatherdq || op == OP_vpgatherqq || op == OP_vgatherdpd ||
        op == OP_vgatherqpd;
    bool idx_ymm = ireg >= DR_REG_YMM0 && ireg <= DR_REG_YMM15;
    bool dst_ymm = dreg >= DR_REG_YMM0 && dreg <= DR_REG_YMM15;
    int ew = elt_q ? 8 : 4, iw = idx_q ? 8 : 4;
    /* elements = min(index vector, destination vector) / width */
    int ibytes = idx_ymm ? 32 : 16, dbytes = dst_ymm ? 32 : 16;
    int nelem = ibytes / iw < dbytes / ew ? ibytes / iw : dbytes / ew;
    int keep = nelem * ew; /* destination bytes that receive elements */

    emit_tls(c, INSTR_CREATE_vmovups(dc, tls_at(TLS_GATH_MSK, 0, OPSZ_32),
                                     opnd_create_reg(as_ymm(mreg))));
    emit_tls(c, INSTR_CREATE_vmovups(dc, tls_at(TLS_GATH_IDX, 0, OPSZ_32),
                                     opnd_create_reg(as_ymm(ireg))));

    /* result temporaries (xmm), initialised from the destination */
    int lo = tmp_alloc(c);
    tmp_pin(c, lo);
    int hi = -1;
    reg_id_t lox = (reg_id_t)(DR_REG_XMM0 + lo);
    if (keep == 32) {
        hi = tmp_alloc(c);
        tmp_pin(c, hi);
        emit(c, INSTR_CREATE_vmovaps(dc, opnd_create_reg(lox), opnd_create_reg(as_xmm(dreg))));
        emit(c, INSTR_CREATE_vextractf128(dc, opnd_create_reg((reg_id_t)(DR_REG_XMM0 + hi)),
                                          opnd_create_reg(as_ymm(dreg)),
                                          opnd_create_immed_int(1, OPSZ_1)));
    } else if (keep == 16) {
        emit(c, INSTR_CREATE_vmovaps(dc, opnd_create_reg(lox), opnd_create_reg(as_xmm(dreg))));
    } else {
        emit(c, INSTR_CREATE_vmovq(dc, opnd_create_reg(lox), opnd_create_reg(as_xmm(dreg))));
    }

    /* scratch: address A, value V; the base register must survive the
     * flag save (which owns rax) */
    reg_id_t A = gpr_reserve_any(c, in), V = gpr_reserve_any(c, in);
    reg_id_t B = base, Bsc = DR_REG_NULL;
    uint clobber = FL_ALL;
    bool fl_live = (c->fl_live & clobber) != 0;
    if (fl_live && base != DR_REG_NULL && reg_to_pointer_sized(base) == DR_REG_RAX) {
        Bsc = gpr_reserve_any(c, in);
        emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(Bsc), opnd_create_reg(DR_REG_RAX)));
        B = Bsc;
    }
    bool af = aflags_reserve_if(c, clobber);

    reg_id_t V_e = elt_q ? V : reg_resize_to_opsz(V, OPSZ_4);
    opnd_size_t esz = elt_q ? OPSZ_8 : OPSZ_4;
    for (int i = 0; i < nelem; i++) {
        instr_t *skip = INSTR_CREATE_label(dc);
        emit_tls(c, INSTR_CREATE_test(dc, tls_at(TLS_GATH_MSK, i * ew + ew - 1, OPSZ_1),
                                      opnd_create_immed_int((ptr_int_t)(int8_t)0x80, OPSZ_1)));
        emit_tls(c, INSTR_CREATE_jcc(dc, OP_jz, opnd_create_instr(skip)));
        if (idx_q)
            emit_tls(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(A),
                                            tls_at(TLS_GATH_IDX, i * 8, OPSZ_8)));
        else
            emit_tls(c, INSTR_CREATE_movsxd(dc, opnd_create_reg(A),
                                            tls_at(TLS_GATH_IDX, i * 4, OPSZ_4)));
        opnd_t src = seg != DR_REG_NULL
            ? opnd_create_far_base_disp(seg, B, A, scale, disp, esz)
            : opnd_create_base_disp(B, A, scale, disp, esz);
        emit(c, INSTR_CREATE_mov_ld(dc, opnd_create_reg(V_e), src));
        int per = 16 / ew, lane = i % per;
        reg_id_t t = (reg_id_t)(DR_REG_XMM0 + (i < per ? lo : hi));
        opnd_t ln = opnd_create_immed_int(lane, OPSZ_1);
        emit(c, elt_q ? INSTR_CREATE_vpinsrq(dc, opnd_create_reg(t), opnd_create_reg(t),
                                             opnd_create_reg(V_e), ln)
                      : INSTR_CREATE_vpinsrd(dc, opnd_create_reg(t), opnd_create_reg(t),
                                             opnd_create_reg(V_e), ln));
        emit_tls(c, skip);
    }
    c->meta_cf = true;

    aflags_unreserve(c, af);
    if (Bsc != DR_REG_NULL)
        gpr_unreserve(c, Bsc);
    gpr_unreserve(c, V);
    gpr_unreserve(c, A);

    /* results: unused elements and bits above the vector length become 0 */
    if (keep == 32)
        emit(c, INSTR_CREATE_vinsertf128(dc, opnd_create_reg(as_ymm(dreg)),
                                         opnd_create_reg((reg_id_t)(DR_REG_YMM0 + lo)),
                                         opnd_create_reg((reg_id_t)(DR_REG_XMM0 + hi)),
                                         opnd_create_immed_int(1, OPSZ_1)));
    else
        emit(c, INSTR_CREATE_vmovaps(dc, opnd_create_reg(as_xmm(dreg)), opnd_create_reg(lox)));
    reg_id_t mx = as_xmm(mreg);
    emit(c, INSTR_CREATE_vxorps(dc, opnd_create_reg(mx), opnd_create_reg(mx),
                                opnd_create_reg(mx)));
    return true;
}

} // namespace a2a
