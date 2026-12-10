/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* glibc >= 2.38 redirects strtol/strtoull to __isoc23_* when compiling with
 * _GNU_SOURCE (always on for C++), which would make the client require
 * GLIBC_2.38.  Steam's container runtime (sniper, glibc 2.31) and older
 * distributions do not have it.  This file is compiled as plain C11 without
 * _GNU_SOURCE, so the calls below bind to the old symbols, and the client
 * provides the new names itself. */
#undef _GNU_SOURCE
#include <stdlib.h>

long
__isoc23_strtol(const char *s, char **end, int base)
{
    return strtol(s, end, base);
}

unsigned long
__isoc23_strtoul(const char *s, char **end, int base)
{
    return strtoul(s, end, base);
}

long long
__isoc23_strtoll(const char *s, char **end, int base)
{
    return strtoll(s, end, base);
}

unsigned long long
__isoc23_strtoull(const char *s, char **end, int base)
{
    return strtoull(s, end, base);
}
