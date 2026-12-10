/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Prints the CPUID feature bits relevant to avx2_to_avx1; used to check the
 * -cpuid_mode policies.  Also verifies that CPUID leaves EFLAGS intact. */
#include <cpuid.h>
#include <stdio.h>

int
main(void)
{
    unsigned a, b, c, d, a71 = 0, b71 = 0, c71 = 0, d71 = 0;
    unsigned long fl_before, fl_after;
    __cpuid_count(1, 0, a, b, c, d);
    unsigned l1c = c;
    __asm__ volatile("stc\n pushfq\n pop %0\n cpuid\n pushfq\n pop %1"
                     : "=&r"(fl_before), "=&r"(fl_after), "=a"(a), "=b"(b), "=c"(c), "=d"(d)
                     : "a"(7), "c"(0)
                     : "cc");
    unsigned l7b = b, l7c = c;
    __cpuid_count(7, 1, a71, b71, c71, d71);
    __cpuid_count(0x80000001u, 0, a, b, c, d);
    printf("avx=%u fma=%u movbe=%u f16c=%u avx2=%u bmi1=%u bmi2=%u lzcnt=%u avx512f=%u "
           "sha=%u vaes=%u leaf7.1=%s flags_preserved=%s\n",
           (l1c >> 28) & 1, (l1c >> 12) & 1, (l1c >> 22) & 1, (l1c >> 29) & 1, (l7b >> 5) & 1,
           (l7b >> 3) & 1, (l7b >> 8) & 1, (c >> 5) & 1, (l7b >> 16) & 1, (l7b >> 29) & 1,
           (l7c >> 9) & 1, (a71 | b71 | c71 | d71) ? "nonzero" : "zero",
           ((fl_before ^ fl_after) & 0x8d5) == 0 && (fl_after & 1) ? "yes" : "NO");
    return 0;
}
