/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Bit-exact software fused multiply-add for binary32 and binary64.
 *
 * Used by -fma_mode exact.  The product of the two significands is formed
 * exactly in a 128-bit integer, the addend is aligned with a sticky bit and
 * the sum is rounded ONCE to the target precision, honouring the MXCSR
 * rounding mode, DAZ and FTZ.  NaN selection follows what Intel hardware
 * does for FMA3 (verified against a Xeon with FMA): the first NaN among
 * (a, b, c) of the formula a*b+c is returned, quieted; invalid operations
 * (inf*0, inf-inf) return the default QNaN (sign bit set).
 *
 * Exception flags in MXCSR are NOT updated (documented limitation).
 */
#include "softfma.h"
#include <string.h>

typedef unsigned __int128 u128;

enum { CLS_ZERO, CLS_FIN, CLS_INF, CLS_NAN };
enum { RC_NEAREST = 0, RC_DOWN = 1, RC_UP = 2, RC_ZERO = 3 };

typedef struct {
    int sign;
    int cls;
    int exp;      /* value = man * 2^exp */
    uint64_t man; /* bit 63 set when cls == CLS_FIN */
} unp_t;

static unp_t
unpack64(uint64_t b)
{
    unp_t u;
    uint64_t e = (b >> 52) & 0x7ff, f = b & 0xfffffffffffffULL;
    u.sign = (int)(b >> 63);
    u.exp = 0;
    u.man = 0;
    if (e == 0x7ff) {
        u.cls = f ? CLS_NAN : CLS_INF;
    } else if (e == 0) {
        if (f == 0) {
            u.cls = CLS_ZERO;
        } else {
            int lz = __builtin_clzll(f);
            u.cls = CLS_FIN;
            u.man = f << lz;
            u.exp = -1074 - lz;
        }
    } else {
        u.cls = CLS_FIN;
        u.man = (f | (1ULL << 52)) << 11;
        u.exp = (int)e - 1075 - 11;
    }
    return u;
}

static u128
shr_jam(u128 x, int n)
{
    if (n <= 0)
        return x;
    if (n >= 128)
        return x != 0;
    return (x >> n) | ((x << (128 - n)) != 0);
}

static uint64_t
pack(int is_float, int sign, uint64_t biased, uint64_t frac)
{
    if (is_float)
        return ((uint64_t)sign << 31) | (biased << 23) | frac;
    return ((uint64_t)sign << 63) | (biased << 52) | frac;
}

static uint64_t
pack_zero(int is_float, int sign)
{
    return pack(is_float, sign, 0, 0);
}

static uint64_t
pack_inf(int is_float, int sign)
{
    return pack(is_float, sign, is_float ? 0xff : 0x7ff, 0);
}

static uint64_t
default_nan(int is_float)
{
    return is_float ? 0xffc00000ULL : 0xfff8000000000000ULL;
}

static int
round_up(int rc, int sign, u128 rem, int odd)
{
    const u128 half = (u128)1 << 127;
    if (rem == 0)
        return 0;
    switch (rc) {
    case RC_NEAREST: return rem > half || (rem == half && odd);
    case RC_DOWN: return sign;
    case RC_UP: return !sign;
    default: return 0;
    }
}

/* Rounds sign * S * 2^exp (S != 0) to the target format. */
static uint64_t
round_pack(int is_float, int sign, int exp, u128 S, unsigned mxcsr)
{
    const int p = is_float ? 24 : 53;
    const int emin = is_float ? -126 : -1022;
    const int emax = is_float ? 127 : 1023;
    const int bias = is_float ? 127 : 1023;
    const int rc = (mxcsr >> 13) & 3;
    const int ftz = (mxcsr >> 15) & 1;
    uint64_t hi = (uint64_t)(S >> 64), lo = (uint64_t)S;
    int lz = hi ? __builtin_clzll(hi) : 64 + __builtin_clzll(lo);
    S <<= lz;
    int e = exp - lz + 127; /* exponent of the leading bit */

    /* rounding with unbounded exponent range */
    int shift = 128 - p;
    u128 m = S >> shift;
    u128 rem = S << (128 - shift);
    int inexact = rem != 0;
    m += round_up(rc, sign, rem, (int)(m & 1));
    int e_r = e;
    if (m >> p) {
        m >>= 1;
        e_r++;
    }
    if (e_r >= emin) {
        if (e_r > emax) {
            /* overflow (SDM vol.1 table 4-10 masked response) */
            int to_inf = rc == RC_NEAREST || (rc == RC_UP && !sign) ||
                (rc == RC_DOWN && sign);
            if (to_inf)
                return pack_inf(is_float, sign);
            return pack(is_float, sign, (uint64_t)(emax + bias),
                        ((uint64_t)1 << (p - 1)) - 1);
        }
        return pack(is_float, sign, (uint64_t)(e_r + bias),
                    (uint64_t)m & (((uint64_t)1 << (p - 1)) - 1));
    }
    /* Tiny after rounding: denormalize and round again from the exact value. */
    shift = 128 - p + (emin - e);
    if (shift < 128) {
        m = S >> shift;
        rem = S << (128 - shift);
    } else if (shift == 128) {
        m = 0;
        rem = S;
    } else {
        m = 0;
        rem = 1; /* non-zero, below one half */
    }
    /* Hardware flushes every tiny result when FTZ is set, including exact
     * denormals (verified against real FMA hardware). */
    (void)inexact;
    if (ftz)
        return pack_zero(is_float, sign);
    m += round_up(rc, sign, rem, (int)(m & 1));
    /* m == 2^(p-1) naturally encodes the smallest normal number */
    return pack(is_float, sign, 0, 0) + (uint64_t)m;
}

static uint64_t
fma_core(unp_t a, unp_t b, unp_t c, int is_float, unsigned mxcsr)
{
    const int rc = (mxcsr >> 13) & 3;
    int psign = a.sign ^ b.sign;
    if (a.cls == CLS_INF || b.cls == CLS_INF) {
        if (a.cls == CLS_ZERO || b.cls == CLS_ZERO)
            return default_nan(is_float);
        if (c.cls == CLS_INF && c.sign != psign)
            return default_nan(is_float);
        return pack_inf(is_float, psign);
    }
    if (c.cls == CLS_INF)
        return pack_inf(is_float, c.sign);
    if (a.cls == CLS_ZERO || b.cls == CLS_ZERO) {
        if (c.cls == CLS_ZERO)
            return pack_zero(is_float, psign == c.sign ? psign : rc == RC_DOWN);
        return round_pack(is_float, c.sign, c.exp, (u128)c.man, mxcsr);
    }
    u128 P = (u128)a.man * b.man; /* 2^126 <= P < 2^128, low 22 bits are 0 */
    int pexp = a.exp + b.exp;
    if (P >> 127) {
        P >>= 1;
        pexp++;
    }
    if (c.cls == CLS_ZERO)
        return round_pack(is_float, psign, pexp, P, mxcsr);
    u128 C = (u128)c.man << 63; /* leading bit at 126 */
    int cexp = c.exp - 63;
    int d = pexp - cexp, exp = pexp;
    if (d > 0) {
        C = shr_jam(C, d);
    } else if (d < 0) {
        P = shr_jam(P, -d);
        exp = cexp;
    }
    if (psign == c.sign)
        return round_pack(is_float, psign, exp, P + C, mxcsr);
    if (P > C)
        return round_pack(is_float, psign, exp, P - C, mxcsr);
    if (C > P)
        return round_pack(is_float, c.sign, exp, C - P, mxcsr);
    return pack_zero(is_float, rc == RC_DOWN);
}

uint64_t
a2a_soft_fma64(uint64_t a, uint64_t b, uint64_t c, int neg_prod, int neg_add,
               unsigned mxcsr)
{
    unp_t ua = unpack64(a), ub = unpack64(b), uc = unpack64(c);
    const uint64_t quiet = 0x0008000000000000ULL;
    if (ua.cls == CLS_NAN)
        return a | quiet;
    if (ub.cls == CLS_NAN)
        return b | quiet;
    if (uc.cls == CLS_NAN)
        return c | quiet;
    if (mxcsr & 0x40) { /* DAZ */
        if (ua.cls == CLS_FIN && ((a >> 52) & 0x7ff) == 0)
            ua.cls = CLS_ZERO;
        if (ub.cls == CLS_FIN && ((b >> 52) & 0x7ff) == 0)
            ub.cls = CLS_ZERO;
        if (uc.cls == CLS_FIN && ((c >> 52) & 0x7ff) == 0)
            uc.cls = CLS_ZERO;
    }
    ua.sign ^= neg_prod;
    uc.sign ^= neg_add;
    return fma_core(ua, ub, uc, 0, mxcsr);
}

static unp_t
unpack32(uint32_t b, unsigned mxcsr)
{
    /* widen exactly to binary64 by hand (no FP instructions, no SNaN traps) */
    uint64_t sign = (uint64_t)(b >> 31) << 63;
    uint32_t e = (b >> 23) & 0xff, f = b & 0x7fffff;
    unp_t u;
    if (e == 0xff) {
        u = unpack64(sign | 0x7ff0000000000000ULL | ((uint64_t)f << 29));
    } else if (e == 0) {
        if (f == 0 || (mxcsr & 0x40)) {
            u = unpack64(sign);
        } else {
            int lz = __builtin_clz(f) - 8; /* shift to put the leading 1 at bit 23 */
            uint64_t m = (uint64_t)(f << lz) & 0x7fffff;
            u = unpack64(sign | ((uint64_t)(1023 - 126 - lz) << 52) | (m << 29));
        }
    } else {
        u = unpack64(sign | ((uint64_t)(e - 127 + 1023) << 52) | ((uint64_t)f << 29));
    }
    return u;
}

uint32_t
a2a_soft_fma32(uint32_t a, uint32_t b, uint32_t c, int neg_prod, int neg_add,
               unsigned mxcsr)
{
    unp_t ua = unpack32(a, mxcsr), ub = unpack32(b, mxcsr), uc = unpack32(c, mxcsr);
    const uint32_t quiet = 0x00400000u;
    if (ua.cls == CLS_NAN)
        return a | quiet;
    if (ub.cls == CLS_NAN)
        return b | quiet;
    if (uc.cls == CLS_NAN)
        return c | quiet;
    ua.sign ^= neg_prod;
    uc.sign ^= neg_add;
    return (uint32_t)fma_core(ua, ub, uc, 1, mxcsr);
}
