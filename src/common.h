/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* avx2_to_avx1: DynamoRIO client translating AVX2/FMA3/BMI1/BMI2/MOVBE/LZCNT/ADX
 * code into AVX1-only sequences for Ivy Bridge class CPUs.
 *
 * Shared declarations for all translation units of the client.
 */
#ifndef A2A_COMMON_H
#define A2A_COMMON_H

#include "dr_api.h"
#include "drmgr.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace a2a {

/* ------------------------------------------------------------------ */
/* Configuration                                                       */
/* ------------------------------------------------------------------ */
enum fma_mode_t { FMA_FAST, FMA_EXACT };
enum cpuid_mode_t { CPUID_NATIVE, CPUID_SPOOF, CPUID_MASK };
enum live_mode_t { LIVE_NONE, LIVE_SCAN, LIVE_ABI };
enum unhandled_t { UNH_PASS, UNH_ABORT, UNH_UD2 };

struct config_t {
    fma_mode_t fma;
    cpuid_mode_t cpuid;
    live_mode_t live;
    unhandled_t unhandled;
    int lookahead;      /* max instructions decoded past the block end */
    bool stats;
    bool profile;
    bool trace_unhandled;
    bool verify;
    bool emul_markers;
    bool hi_cache;
    bool inplace;       /* allow non-restartable in-place sequences */
    bool lazy_spill;    /* keep SIMD temps spilled across consecutive rewrites */
    bool loop_park;     /* hoist spills out of single-block loops */
    bool lazy_ymm;      /* keep split results as (low, high) pairs */
    bool hoist;         /* hoist high halves of loop invariants */
    bool cpuid_libc_spoof; /* -cpuid_mode spoof also for ld.so/libc.so */
    bool hide_fsgsbase;    /* clear AT_HWCAP2 FSGSBASE for the app (Wine) */
    bool shx_sse;          /* SHLX/SHRX/SARX via xmm when flags/rcx are busy */
    bool vshl_mul;         /* VPSLLVD as a multiplication by 2^count */
};
extern config_t g_cfg;

/* ------------------------------------------------------------------ */
/* Opcode table                                                        */
/* ------------------------------------------------------------------ */
enum kind_t {
    K_NONE = 0,
    K_RENAME,   /* same operands, AVX1 opcode in p1 */
    K_SPLIT,    /* 256 -> 2x128, all ymm operands halved */
    K_SHIFT,    /* like K_SPLIT, but an xmm/m128 shift count is shared */
    K_MPSADBW,  /* K_SPLIT with per-lane immediate fields */
    K_PMOVX,    /* vpmovsx/zx ymm; p1 = source bytes per 128-bit half */
    K_MOVMSKB,
    K_MOVNTDQA,
    K_BCAST,    /* vpbroadcast{b,w,d,q}; p1 = element bytes */
    K_BCASTF,   /* vbroadcastss/sd from register; p1 = element bytes */
    K_PERMQ,    /* vpermq/vpermpd imm8 */
    K_PERMD,    /* vpermd/vpermps */
    K_VSHIFT,   /* variable shifts; p1 = element bytes, p2 = 128-bit shift opcode */
    K_GATHER,
    K_FMA,      /* p1 = FMA_PARAM(order, op, type) */
    K_BMI,      /* p1 = bmi_t */
    K_CPUID,
    K_UNSUPPORTED, /* known to be missing on Ivy Bridge and not translated */
    K_COUNT
};

enum cond_t {
    C_ALWAYS = 0, /* every form needs rewriting */
    C_YMM,        /* only forms with a 256-bit operand */
    C_REGSRC      /* only forms whose source is a register */
};

enum bmi_t {
    B_ANDN, B_BEXTR, B_BLSI, B_BLSMSK, B_BLSR, B_BZHI, B_PDEP, B_PEXT, B_MULX,
    B_RORX, B_SARX, B_SHLX, B_SHRX, B_TZCNT, B_LZCNT, B_MOVBE, B_ADCX, B_ADOX
};

/* FMA parameter packing. */
enum { FMA_O132 = 0, FMA_O213 = 1, FMA_O231 = 2 };
enum { FMA_MADD = 0, FMA_MSUB, FMA_NMADD, FMA_NMSUB, FMA_MADDSUB, FMA_MSUBADD };
enum { FMA_PS = 0, FMA_PD, FMA_SS, FMA_SD };
#define FMA_PARAM(order, op, type) (((order) << 8) | ((op) << 4) | (type))
#define FMA_ORDER(p) (((p) >> 8) & 0xf)
#define FMA_OP(p) (((p) >> 4) & 0xf)
#define FMA_TYPE(p) ((p)&0xf)

struct bbctx;
struct opinfo_t;
typedef bool (*handler_fn)(bbctx *c, instr_t *in, const opinfo_t *oi);

struct opinfo_t {
    uint8_t kind;
    uint8_t cond;
    int p1;
    int p2;
};

extern opinfo_t g_optab[OP_LAST + 1];
extern bool g_op_is_vex[OP_LAST + 1];
void optable_init(void);
/* True when this particular instruction form cannot run on Ivy Bridge. */
bool needs_rewrite(instr_t *in, const opinfo_t *oi);

/* ------------------------------------------------------------------ */
/* Per-thread data and raw TLS layout                                  */
/* ------------------------------------------------------------------ */
#define A2A_NUM_SIMD_SLOTS 8
#define A2A_NUM_GPR_SLOTS 8
enum {
    TLS_AREA = 0,     /* emu_area_t* for the slow path */
    TLS_CPUID_LEAF,   /* saved eax of cpuid */
    TLS_CPUID_SUB,    /* saved ecx of cpuid */
    TLS_PAD,
    TLS_GPR_SAVE,     /* GPR parked by in-place sequences (mulx) */
    TLS_FLAGS_SAVE,   /* LAHF/SETO image parked by in-place sequences */
    TLS_LOOP_GPR,     /* app value of the loop counter register (loops.cpp) */
    TLS_PAD3,
    TLS_SIMD0,        /* A2A_NUM_SIMD_SLOTS * 32 bytes of ymm spill space */
    TLS_GSPILL0 = TLS_SIMD0 + A2A_NUM_SIMD_SLOTS * 4, /* A2A_NUM_GPR_SLOTS GPR spills */
    TLS_GATH_DST = TLS_GSPILL0 + A2A_NUM_GPR_SLOTS, /* 32 bytes: gather destination being built */
    TLS_GATH_IDX = TLS_GATH_DST + 4, /* 32 bytes: gather index vector */
    TLS_GATH_MSK = TLS_GATH_IDX + 4, /* 32 bytes: gather mask */
    TLS_NUM_SLOTS = TLS_GATH_MSK + 4
};
extern reg_id_t g_tls_seg;
extern uint g_tls_offs;
extern int g_tls_idx; /* drmgr TLS field: per_thread_t* */

/* Register file handed to the C slow path (layout mirrored in thunk.S). */
struct emu_area_t {
    uint64_t gpr[16];       /* 0x000 rax,rcx,rdx,rbx,rsp,rbp,rsi,rdi,r8..r15 */
    uint64_t rflags;        /* 0x080 */
    uint64_t reserved;      /* 0x088 */
    uint64_t desc;          /* 0x090 const emu_desc_t* */
    uint64_t stack_top;     /* 0x098 private stack for the C code */
    uint64_t thunk;         /* 0x0a0 address of a2a_slow_thunk */
    uint64_t pad[11];       /* 0x0a8 .. 0x0ff */
    uint8_t ymm[16][32];    /* 0x100 */
    uint8_t mem[64];        /* 0x300 memory operand loaded inline */
};

struct per_thread_t {
    /* crash diagnostics: what this thread is translating right now */
    volatile app_pc diag_tag;
    volatile app_pc diag_pc;
    volatile const char *diag_stage;
    byte *tls_base;   /* address of our first raw TLS slot for this thread */
    emu_area_t *area;
    byte *stack_base;
};

static inline opnd_t
tls_opnd(int slot, opnd_size_t sz)
{
    return opnd_create_far_base_disp(g_tls_seg, DR_REG_NULL, DR_REG_NULL, 0,
                                     (int)(g_tls_offs + slot * sizeof(void *)), sz);
}

/* ------------------------------------------------------------------ */
/* Per-basic-block translation context                                 */
/* ------------------------------------------------------------------ */
#define FL_ALL EFLAGS_READ_6

struct bbctx {
    void *dc;
    instrlist_t *bb;
    instr_t *where; /* the app instruction currently being replaced */
    app_pc pc;      /* its translation */
    bool translating;
    bool for_trace;
    bool complex_cf; /* block has internal control flow: be conservative */
    bool is_loop;    /* single-block loop: spills will be parked (loops.cpp) */
    uint16_t app_gpr_use; /* GPRs referenced by the original application instructions */
    uint16_t perm;   /* temps pinned for the whole block (hoisted high halves) */
    instr_t *prologue_end; /* label after loop-invariant code, or NULL */
    bool perm_released;    /* a hoisted temp was reused: re-extract every iteration */

    /* liveness for the current instruction */
    uint16_t simd_live; /* ymm registers live after `where` */
    uint16_t gpr_live;  /* GPRs (rax=bit 0 .. r15=bit 15) live after `where` */
    uint16_t gpr_taken; /* GPRs handed out as scratch for `where` */
    uint8_t gspill_used;  /* TLS_GSPILL slots in use */
    int8_t gspill_of[16]; /* slot+1 holding the app value of a reserved GPR, or 0 */
    bool meta_cf;         /* handlers emitted internal branches (gather) */
    uint fl_live;       /* EFLAGS_READ_* bits live after `where` */

    /* SIMD temp allocator state */
    int8_t slot_reg[A2A_NUM_SIMD_SLOTS]; /* app register saved in slot, or -1 */
    uint16_t spilled;  /* registers whose app value sits in a slot */
    uint16_t pinned;   /* temps handed out for the current instruction */
    uint16_t cur_use;  /* registers referenced by the current instruction */
    int8_t hold_src[16]; /* hold_src[t] = r: xmm t currently equals ymm r's high half */
    /* Lazily assembled ymm registers ("pairs"): the low half of ymm d is
     * correct in the register, bits 255:128 live in xmm pend[d] only. */
    int8_t pend[16];       /* pend[d] = t, or -1 */
    int8_t pend_owner[16]; /* pend_owner[t] = d, or -1 */
    uint16_t pair_made;    /* registers given a new pair by the current handler */
    bool pair_hint;        /* the current result feeds pair-aware operations */

    /* per-instruction arrays (index = position among app instrs) */
    int n, idx;
    uint16_t *use, *def, *live_after, *gpr_after;
    uint *fl_after;
};

/* ---- liveness.cpp ---- */
void simd_summarize(instr_t *in, uint16_t *use, uint16_t *def, uint16_t *kill);
void flags_summarize(instr_t *in, uint *reads, uint *kills);
void liveness_compute(bbctx *c);
int simd_idx(reg_id_t r);

/* ---- temps.cpp ---- */
void temps_init(void);
void temps_bb_begin(bbctx *c);
/* Called before every app instruction (rewritten or not). */
void temps_before_instr(bbctx *c, instr_t *in, bool rewritten);
/* Restores every spilled register; `after_last` appends after the list tail. */
void temps_restore_all(bbctx *c, instr_t *where);
void temps_bb_end(bbctx *c);
int tmp_alloc(bbctx *c);
/* Returns -1 instead of creating a new spill. */
int tmp_try_free(bbctx *c);
/* A temp that costs nothing per execution: free, or (in loops) parked. */
int tmp_cheap(bbctx *c);
bool reg_read_later(bbctx *c, int r);
/* A register no application instruction of the block references, pinned
 * until the block ends (spilled if live); -1 if none. */
int tmp_alloc_block(bbctx *c, uint16_t app_use);
void tmp_pin(bbctx *c, int r);
void hold_set(bbctx *c, int temp, int src);
int hold_find(bbctx *c, int src);
void hold_drop_temp(bbctx *c, int temp);
void hold_drop_src(bbctx *c, int src);
/* pairs */
void pair_set(bbctx *c, int d, int t);
void pair_materialize(bbctx *c, int d);
void pair_drop(bbctx *c, int d);
void pairs_materialize_mask(bbctx *c, uint16_t mask);
void pair_relocate_or_materialize(bbctx *c, int d, uint16_t avoid);
/* Ends a split operation: low half already in X(lo), high half in X(hi). */
void finish_split(bbctx *c, int d, int lo, int hi);
#define A2A_PAIR_MARK 0x0a2a0000
bool temps_restore_state(void *drcontext, bool restore_memory,
                         dr_restore_state_info_t *info);

/* ---- loops.cpp ---- */
bool loop_park(bbctx *c, app_pc tag);
bool loop_shape_ok(bbctx *c, app_pc tag);
void loop_hoist_invariants(bbctx *c, app_pc tag, bool (*aware_reader)(instr_t *));

/* ---- emit helpers (client.cpp) ---- */
void emit(bbctx *c, instr_t *in);      /* app-derived operands; meta or app */
void emit_tls(bbctx *c, instr_t *in);  /* references our own TLS: always meta */
void a2a_fatal(const char *fmt, ...);
void diag_set(void *drcontext, app_pc tag, app_pc pc, const char *stage);

static inline opnd_t X(int i) { return opnd_create_reg((reg_id_t)(DR_REG_XMM0 + i)); }
static inline opnd_t Y(int i) { return opnd_create_reg((reg_id_t)(DR_REG_YMM0 + i)); }
static inline opnd_t XP(int i, opnd_size_t sz)
{
    return opnd_create_reg_partial((reg_id_t)(DR_REG_XMM0 + i), sz);
}
/* imm8 operand; DR wants the value sign-extended from 8 bits */
static inline opnd_t I8(int v) { return opnd_create_immed_int((ptr_int_t)(int8_t)v, OPSZ_1); }

#define I1(op, d, s) instr_create_1dst_1src(c->dc, (op), (d), (s))
#define I2(op, d, s1, s2) instr_create_1dst_2src(c->dc, (op), (d), (s1), (s2))
#define I3(op, d, s1, s2, s3) instr_create_1dst_3src(c->dc, (op), (d), (s1), (s2), (s3))

/* Memory operand `mem` displaced by `off` bytes and resized. */
opnd_t mem_part(opnd_t mem, int off, opnd_size_t sz);

/* ---- constants pool (client.cpp), reachable from the code cache ---- */
enum const_t {
    CST_SIGN_PS = 0, /* 8 x 0x80000000 */
    CST_SIGN_PD,     /* 4 x 0x8000000000000000 */
    CST_SIGN_SS,     /* 0x80000000 in element 0 only */
    CST_SIGN_SD,     /* 0x8000000000000000 in element 0 only */
    CST_FOUR_D,      /* 8 x int32 4 */
    CST_TWO_PS,      /* 8 x 2.0f */
    CST_ONE_PS,      /* 8 x 1.0f (0x3f800000) */
    CST_31_D,        /* 8 x int32 31 */
    /* scalar constants (value in the low bytes of the 32-byte entry) */
    CST_16, CST_32, CST_64, CST_31, CST_63, CST_127,
    CST_COUNT
};
opnd_t const_opnd(const_t k, opnd_size_t sz);
/* BZHI mask tables in the low 2 GB (absolute disp32 addressing), or NULL. */
extern byte *g_bzhi_tab64, *g_bzhi_tab32;

/* ---- handlers ---- */
bool h_rename(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_split(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_shift(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_pmovx(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_movmskb(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_movntdqa(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_bcast(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_bcastf(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_permq(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_permd(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_vshift(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_fma(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_bmi(bbctx *c, instr_t *in, const opinfo_t *oi);
bool h_cpuid(bbctx *c, instr_t *in, const opinfo_t *oi);
bool pair_store_candidate(bbctx *c, instr_t *in);
bool h_pair_store(bbctx *c, instr_t *in);
bool pair_load_candidate(bbctx *c, instr_t *in, bool (*aware_reader)(instr_t *));
bool h_pair_load(bbctx *c, instr_t *in);

/* ---- GPR scratch helpers (h_gpr.cpp) ---- */
reg_id_t gpr_reserve_any(bbctx *c, instr_t *orig, bool abcd_only = false);
bool gpr_reserve_dead(bbctx *c, instr_t *orig, reg_id_t *out);
void gpr_reserve_exact(bbctx *c, reg_id_t r);
void gpr_unreserve(bbctx *c, reg_id_t r);
bool aflags_reserve_if(bbctx *c, uint clobbered, bool rax_owned = false);
void aflags_unreserve(bbctx *c, bool reserved, bool rax_owned = false);
bool h_gather(bbctx *c, instr_t *in, const opinfo_t *oi);

/* ---- slow path (slowpath.cpp) ---- */
enum emu_kind_t { EMU_PDEP = 1, EMU_PEXT, EMU_FMA };
#define EMU_MEM 0xff
struct emu_desc_t {
    uint8_t kind;
    uint8_t opsz;   /* GPR operand bytes, or vector length in bytes */
    uint8_t dst;    /* register index */
    uint8_t src1;   /* VEX.vvvv register index */
    uint8_t src2;   /* r/m register index or EMU_MEM */
    uint8_t fma_order, fma_op, fma_type;
};
void slowpath_init(void);
void slowpath_exit(void);
void slowpath_thread_init(void *drcontext, per_thread_t *pt);
void slowpath_thread_exit(void *drcontext, per_thread_t *pt);
/* Emits the call sequence. `mem` is the memory source (or opnd_create_null()). */
void slowpath_emit(bbctx *c, instr_t *orig, const emu_desc_t *d, opnd_t mem,
                   reg_id_t gpr_dst);

} /* namespace a2a */

extern "C" {
void a2a_slow_thunk(void);
void a2a_slow_dispatch(a2a::emu_area_t *area);
}

#endif /* A2A_COMMON_H */
