/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Software FMA used by the exact mode; see softfma.cpp. */
#ifndef A2A_SOFTFMA_H
#define A2A_SOFTFMA_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Computes (neg_prod ? -(a*b) : a*b) + (neg_add ? -c : c) with one rounding.
 * Operands and result are raw IEEE-754 bit patterns; `mxcsr` supplies the
 * rounding mode (bits 14:13), DAZ (bit 6) and FTZ (bit 15). */
uint64_t a2a_soft_fma64(uint64_t a, uint64_t b, uint64_t c, int neg_prod, int neg_add,
                        unsigned mxcsr);
uint32_t a2a_soft_fma32(uint32_t a, uint32_t b, uint32_t c, int neg_prod, int neg_add,
                        unsigned mxcsr);
#ifdef __cplusplus
}
#endif
#endif
