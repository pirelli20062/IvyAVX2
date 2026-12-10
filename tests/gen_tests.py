#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
"""Generates the single-instruction test corpus for avx2_to_avx1.

Outputs (into the directory given as argv[1]):
  tests_gen.S     one function per instruction form (GNU as, Intel syntax)
  tests_tab.c     table {name, fn, flag mask, input kind, memory variant, ...}
  fmaref_gen.S    reference bodies for the FMA tests built from VMUL+VADD;
                  used to validate "-fma_mode fast" bit for bit
  fmaref_tab.c    table for the reference binary (same names, same order)

Every test function has the signature  void f(struct state *st)  and
  - loads ymm0-15, the GPRs (except rsp/r14/r15) and RFLAGS from *st,
  - executes exactly one instruction under test,
  - stores everything back.
r15 = st, r14 = &st->mem are reserved.  Each form is emitted twice:
  <name>     everything is live after the instruction (spill paths)
  <name>.D   ymm12-15, r10, r11 and the flags are overwritten right after it,
             so the translator sees them dead (free-temp / no-flag-fix paths)
"""
import sys

ALLF = 0x8D5
CF, PF, AF, ZF, SF, OF = 0x1, 0x4, 0x10, 0x40, 0x80, 0x800

tests = []      # (name, body_lines, mask, kind, memvar, fixreg, fixval, dead)
fmaref = []     # same tuple layout, reference bodies
names = set()

MEMV = {
    'm0': ('[r14]', 0),                    # plain base
    'mr': ('[rip+a2a_membuf]', 1),         # rip-relative global
    'mt': ('fs:[a2a_tlsbuf@tpoff]', 2),    # app TLS segment
    'mi': ('[r14+r13*2-32]', 0),           # base+index*scale+disp, r13 = 16
}
PTR = {1: 'byte ptr', 2: 'word ptr', 4: 'dword ptr', 8: 'qword ptr',
       16: 'xmmword ptr', 32: 'ymmword ptr'}


def mem(var, size):
    return '%s %s' % (PTR[size], MEMV[var][0])


def add(name, instr, mask=ALLF, kind='i', memvar=None, ref=None, dead_too=True, gidx=None):
    base = name
    k = 2
    while name in names:
        name = '%s~%d' % (base, k)
        k += 1
    names.add(name)
    mv = MEMV[memvar][1] if memvar else 0
    fixreg, fixval = (13, 16) if memvar == 'mi' else (-1, 0)
    if gidx is not None:
        fixreg, fixval = -2, gidx
    body = instr if isinstance(instr, list) else [instr]
    for dead in ([False, True] if dead_too else [False]):
        nm = name + ('.D' if dead else '')
        tests.append((nm, body, mask, kind, mv, fixreg, fixval, dead))
        if ref is not None:
            fmaref.append((nm, ref, mask, kind, mv, fixreg, fixval, dead))


def x(i):
    return 'xmm%d' % i


def y(i):
    return 'ymm%d' % i


RRR = [(0, 1, 2), (0, 0, 1), (0, 1, 0), (0, 0, 0), (5, 6, 7), (9, 3, 9), (2, 2, 2)]
RR = [(0, 1), (0, 0), (7, 8), (3, 3)]
MEMS = ['m0', 'mr', 'mt', 'mi']


def nm(op, *parts):
    return op + '_' + '_'.join(str(p) for p in parts)


# ---------------------------------------------------------------------------
# SIMD
# ---------------------------------------------------------------------------
BIN = '''vpaddb vpaddw vpaddd vpaddq vpaddsb vpaddsw vpaddusb vpaddusw
vpsubb vpsubw vpsubd vpsubq vpsubsb vpsubsw vpsubusb vpsubusw
vpacksswb vpackssdw vpackusdw vpackuswb vpavgb vpavgw
vpcmpeqb vpcmpeqw vpcmpeqd vpcmpeqq vpcmpgtb vpcmpgtw vpcmpgtd vpcmpgtq
vphaddw vphaddd vphaddsw vphsubw vphsubd vphsubsw vpmaddubsw vpmaddwd
vpmaxsb vpmaxsw vpmaxsd vpmaxub vpmaxuw vpmaxud vpminsb vpminsw vpminsd
vpminub vpminuw vpminud vpmuldq vpmuludq vpmulhrsw vpmulhuw vpmulhw vpmulld
vpmullw vpsadbw vpshufb vpsignb vpsignw vpsignd
vpunpckhbw vpunpckhwd vpunpckhdq vpunpckhqdq vpunpcklbw vpunpcklwd vpunpckldq
vpunpcklqdq vpand vpandn vpor vpxor'''.split()


def gen_simd():
    for op in BIN:
        for (d, a, b) in RRR:
            add(nm(op, 'y', d, a, b), '%s %s, %s, %s' % (op, y(d), y(a), y(b)))
        for mv in MEMS:
            add(nm(op, 'y', 0, 1, mv), '%s ymm0, ymm1, %s' % (op, mem(mv, 32)), memvar=mv)
        add(nm(op, 'y', 3, 3, 'm0'), '%s ymm3, ymm3, %s' % (op, mem('m0', 32)), memvar='m0')
    for op in ['vpabsb', 'vpabsw', 'vpabsd']:
        for (d, a) in RR:
            add(nm(op, 'y', d, a), '%s %s, %s' % (op, y(d), y(a)))
        for mv in MEMS:
            add(nm(op, 'y', 0, mv), '%s ymm0, %s' % (op, mem(mv, 32)), memvar=mv)
    for op in ['vpshufd', 'vpshufhw', 'vpshuflw']:
        for imm in [0x00, 0x1b, 0x4e, 0xd8, 0xff]:
            for (d, a) in RR[:3]:
                add(nm(op, 'y', d, a, imm), '%s %s, %s, %d' % (op, y(d), y(a), imm))
            add(nm(op, 'y', 0, 'm0', imm), '%s ymm0, %s, %d' % (op, mem('m0', 32), imm),
                memvar='m0')
    for op in ['vpsllw', 'vpslld', 'vpsllq', 'vpsrlw', 'vpsrld', 'vpsrlq', 'vpsraw',
               'vpsrad']:
        for imm in [0, 1, 7, 15, 16, 31, 32, 63, 64, 200]:
            for (d, a) in RR[:2]:
                add(nm(op, 'y', d, a, 'i', imm), '%s %s, %s, %d' % (op, y(d), y(a), imm))
        for (d, a, b) in RRR:
            add(nm(op, 'y', d, a, 'x', b), '%s %s, %s, %s' % (op, y(d), y(a), x(b)),
                kind='s')
        for mv in MEMS:
            add(nm(op, 'y', 0, 1, mv), '%s ymm0, ymm1, %s' % (op, mem(mv, 16)), kind='s',
                memvar=mv)
        add(nm(op, 'y', 4, 4, 'm0'), '%s ymm4, ymm4, %s' % (op, mem('m0', 16)), kind='s',
            memvar='m0')
    for op in ['vpslldq', 'vpsrldq']:
        for imm in [0, 3, 8, 15, 16, 40]:
            for (d, a) in RR[:2]:
                add(nm(op, 'y', d, a, imm), '%s %s, %s, %d' % (op, y(d), y(a), imm))
    for op, imms in [('vpalignr', [0, 3, 8, 15, 16, 20, 31, 40]),
                     ('vpblendw', [0x00, 0x5a, 0xa5, 0xff, 0x0f]),
                     ('vmpsadbw', [0x00, 0x3f, 0x15, 0x2a, 0x07, 0x38]),
                     ('vpblendd', [0x00, 0xaa, 0x55, 0xff, 0x3c]),
                     ('vperm2i128', [0x20, 0x31, 0x02, 0x13, 0x88, 0x08, 0x00, 0x33])]:
        for imm in imms:
            for (d, a, b) in RRR[:5]:
                add(nm(op, 'y', d, a, b, imm),
                    '%s %s, %s, %s, %d' % (op, y(d), y(a), y(b), imm))
            for mv in ['m0', 'mr']:
                add(nm(op, 'y', 0, 1, mv, imm),
                    '%s ymm0, ymm1, %s, %d' % (op, mem(mv, 32), imm), memvar=mv)
    for imm in [0x0, 0xa, 0x5, 0xf]:
        for (d, a, b) in RRR[:4]:
            add(nm('vpblendd', 'x', d, a, b, imm),
                'vpblendd %s, %s, %s, %d' % (x(d), x(a), x(b), imm))
        add(nm('vpblendd', 'x', 0, 1, 'm0', imm),
            'vpblendd xmm0, xmm1, %s, %d' % (mem('m0', 16), imm), memvar='m0')
    for (d, a, b, c) in [(0, 1, 2, 3), (0, 0, 1, 2), (0, 1, 0, 2), (0, 1, 2, 0),
                         (0, 0, 0, 0), (4, 5, 4, 5), (1, 2, 2, 2)]:
        add(nm('vpblendvb', 'y', d, a, b, c),
            'vpblendvb %s, %s, %s, %s' % (y(d), y(a), y(b), y(c)))
    for mv in MEMS:
        add(nm('vpblendvb', 'y', 0, 1, mv, 2),
            'vpblendvb ymm0, ymm1, %s, ymm2' % mem(mv, 32), memvar=mv)
    add('vpblendvb_y_0_0_m0_0', 'vpblendvb ymm0, ymm0, %s, ymm0' % mem('m0', 32),
        memvar='m0')
    for op, msz in [('vpmovsxbw', 16), ('vpmovsxbd', 8), ('vpmovsxbq', 4),
                    ('vpmovsxwd', 16), ('vpmovsxwq', 8), ('vpmovsxdq', 16),
                    ('vpmovzxbw', 16), ('vpmovzxbd', 8), ('vpmovzxbq', 4),
                    ('vpmovzxwd', 16), ('vpmovzxwq', 8), ('vpmovzxdq', 16)]:
        for (d, a) in RR:
            add(nm(op, 'y', d, a), '%s %s, %s' % (op, y(d), x(a)))
        for mv in MEMS:
            add(nm(op, 'y', 0, mv), '%s ymm0, %s' % (op, mem(mv, msz)), memvar=mv)
    for r, s in [('eax', 0), ('ebx', 5), ('r9d', 11), ('rcx', 2), ('r10d', 1)]:
        add(nm('vpmovmskb', r, s), 'vpmovmskb %s, %s' % (r, y(s)))
    add('vmovntdqa_y_0_m0', 'vmovntdqa ymm0, %s' % mem('m0', 32), memvar='m0')
    add('vmovntdqa_y_9_mi', 'vmovntdqa ymm9, %s' % mem('mi', 32), memvar='mi')
    for sfx, es in [('b', 1), ('w', 2), ('d', 4), ('q', 8)]:
        op = 'vpbroadcast' + sfx
        for reg, w in [(x, 'x'), (y, 'y')]:
            for (d, a) in RR:
                add(nm(op, w, d, a), '%s %s, %s' % (op, reg(d), x(a)))
            for mv in MEMS:
                add(nm(op, w, 0, mv), '%s %s, %s' % (op, reg(0), mem(mv, es)), memvar=mv)
    for (d, a) in RR:
        add(nm('vbroadcastss', 'x', d, a), 'vbroadcastss %s, %s' % (x(d), x(a)))
        add(nm('vbroadcastss', 'y', d, a), 'vbroadcastss %s, %s' % (y(d), x(a)))
        add(nm('vbroadcastsd', 'y', d, a), 'vbroadcastsd %s, %s' % (y(d), x(a)))
    for mv in MEMS:
        add(nm('vbroadcasti128', 0, mv), 'vbroadcasti128 ymm0, %s' % mem(mv, 16), memvar=mv)
    for imm in [0, 1]:
        for (d, a, b) in RRR[:5]:
            add(nm('vinserti128', d, a, b, imm),
                'vinserti128 %s, %s, %s, %d' % (y(d), y(a), x(b), imm))
        for mv in MEMS:
            add(nm('vinserti128', 0, 1, mv, imm),
                'vinserti128 ymm0, ymm1, %s, %d' % (mem(mv, 16), imm), memvar=mv)
        for (d, a) in RR:
            add(nm('vextracti128', d, a, imm),
                'vextracti128 %s, %s, %d' % (x(d), y(a), imm))
        for mv in MEMS:
            add(nm('vextracti128', mv, 1, imm),
                'vextracti128 %s, ymm1, %d' % (mem(mv, 16), imm), memvar=mv)
    for op in ['vpermq', 'vpermpd']:
        for imm in range(256):
            add(nm(op, 0, 1, imm), '%s ymm0, ymm1, %d' % (op, imm), dead_too=(imm % 16 == 0))
        for imm in [0x00, 0x44, 0xee, 0x4e, 0xd8, 0x1b, 0xe4, 0x93, 0x39, 0xb1, 0x27, 0x72]:
            add(nm(op, 3, 3, imm), '%s ymm3, ymm3, %d' % (op, imm))
            for mv in ['m0', 'mr', 'mt']:
                add(nm(op, 0, mv, imm), '%s ymm0, %s, %d' % (op, mem(mv, 32), imm),
                    memvar=mv)
    for op in ['vpermd', 'vpermps']:
        for (d, a, b) in RRR:
            add(nm(op, d, a, b), '%s %s, %s, %s' % (op, y(d), y(a), y(b)), kind='s')
        for mv in MEMS:
            add(nm(op, 0, 1, mv), '%s ymm0, ymm1, %s' % (op, mem(mv, 32)), kind='s',
                memvar=mv)
        add(nm(op, 1, 1, 'm0'), '%s ymm1, ymm1, %s' % (op, mem('m0', 32)), kind='s',
            memvar='m0')
    for op in ['vpsllvd', 'vpsrlvd', 'vpsravd', 'vpsllvq', 'vpsrlvq']:
        for reg, w, sz in [(x, 'x', 16), (y, 'y', 32)]:
            for (d, a, b) in RRR:
                add(nm(op, w, d, a, b), '%s %s, %s, %s' % (op, reg(d), reg(a), reg(b)),
                    kind='s')
            for mv in MEMS:
                add(nm(op, w, 0, 1, mv), '%s %s, %s, %s' % (op, reg(0), reg(1), mem(mv, sz)),
                    kind='s', memvar=mv)
            add(nm(op, w, 2, 2, 'm0'), '%s %s, %s, %s' % (op, reg(2), reg(2), mem('m0', sz)),
                kind='s', memvar='m0')
    for op in ['vpmaskmovd', 'vpmaskmovq']:
        for reg, w, sz in [(x, 'x', 16), (y, 'y', 32)]:
            for mv in MEMS:
                add(nm(op, w, 'ld', 0, 1, mv),
                    '%s %s, %s, %s' % (op, reg(0), reg(1), mem(mv, sz)), memvar=mv)
                add(nm(op, w, 'st', mv, 1, 2),
                    '%s %s, %s, %s' % (op, mem(mv, sz), reg(1), reg(2)), memvar=mv)
            add(nm(op, w, 'ld', 1, 1, 'm0'),
                '%s %s, %s, %s' % (op, reg(1), reg(1), mem('m0', sz)), memvar='m0')
    # Gathers: ymm1/xmm1 holds small indices (input kind g/G), base = r14.
    G = [('vpgatherdd', 'ymm0', 'ymm1', 4, 'ymm2', 'g'), ('vpgatherdd', 'xmm0', 'xmm1', 4, 'xmm2', 'g'),
         ('vgatherdps', 'ymm0', 'ymm1', 4, 'ymm2', 'g'), ('vgatherdps', 'xmm3', 'xmm1', 4, 'xmm2', 'g'),
         ('vpgatherdq', 'ymm0', 'xmm1', 8, 'ymm2', 'g'), ('vgatherdpd', 'ymm0', 'xmm1', 8, 'ymm2', 'g'),
         ('vpgatherdq', 'xmm0', 'xmm1', 8, 'xmm2', 'g'), ('vgatherdpd', 'xmm0', 'xmm1', 8, 'xmm2', 'g'),
         ('vpgatherqd', 'xmm0', 'ymm1', 4, 'xmm2', 'G'), ('vgatherqps', 'xmm0', 'ymm1', 4, 'xmm2', 'G'),
         ('vpgatherqd', 'xmm0', 'xmm1', 4, 'xmm2', 'G'), ('vgatherqps', 'xmm0', 'xmm1', 4, 'xmm2', 'G'),
         ('vpgatherqq', 'ymm0', 'ymm1', 8, 'ymm2', 'G'), ('vgatherqpd', 'ymm0', 'ymm1', 8, 'ymm2', 'G'),
         ('vpgatherqq', 'xmm0', 'xmm1', 8, 'xmm2', 'G'), ('vgatherqpd', 'xmm5', 'xmm1', 8, 'xmm2', 'G')]
    for op, d, i, sc, m, kind in G:
        add(nm(op, d, i, sc), '%s %s, [r14+%s*%d], %s' % (op, d, i, sc, m), kind=kind)
    # register combinations seen in real code (x86-simd-sort in numpy)
    for op, d, i, sc, m, kind in [('vpgatherqq', 11, 10, 8, 12, 'G'), ('vgatherqpd', 1, 15, 8, 0, 'G'),
                                  ('vpgatherqq', 15, 11, 8, 12, 'G'), ('vpgatherdd', 9, 14, 4, 13, 'g'),
                                  ('vgatherdps', 15, 0, 4, 14, 'g'), ('vpgatherqq', 6, 11, 8, 12, 'G')]:
        add(nm(op, 'y', d, i, m), '%s ymm%d, [r14+ymm%d*%d], ymm%d' % (op, d, i, sc, m),
            kind=kind, gidx=i)


# ---------------------------------------------------------------------------
# FMA
# ---------------------------------------------------------------------------
def fma_ref(order, op, typ, w, d, s1, s2):
    """VMUL+VADD body equivalent to what -fma_mode fast promises."""
    scalar = typ in ('ss', 'sd')
    dbl = typ in ('pd', 'sd')
    reg = (lambda i: 'xmm%d' % i) if (scalar or w == 'x') else (lambda i: 'ymm%d' % i)
    T, U = reg(15), reg(14)
    D, S1 = reg(d), reg(s1)
    S3 = s2 if isinstance(s2, str) else reg(s2)
    a, b, c = {132: (D, S3, S1), 213: (S1, D, S3), 231: (S1, S3, D)}[order]
    if a.find('ptr') >= 0:
        a, b = b, a
    mul, addi, sub = ('vmul' + typ, 'vadd' + typ, 'vsub' + typ)
    xor = 'vxorpd' if dbl else 'vxorps'
    sign = '[rip+a2a_sign_%s]' % ('pd' if dbl else 'ps')
    L = ['vmovdqu [rsp-48], ymm15', 'vmovdqu [rsp-96], ymm14']
    L.append('%s %s, %s, %s' % (mul, T, a, b))
    if op in ('fnmadd', 'fnmsub'):
        L.append('%s ymm15, ymm15, ymmword ptr %s' % (xor, sign))
    if op in ('fmadd', 'fnmadd'):
        L.append('%s %s, %s, %s' % (addi, T, T, c))
    elif op in ('fmsub', 'fnmsub'):
        L.append('%s %s, %s, %s' % (sub, T, T, c))
    elif op == 'fmaddsub':
        L.append('vaddsub%s %s, %s, %s' % (typ, T, T, c))
    else:
        mv = 'vmovupd' if dbl else 'vmovups'
        L.append('%s %s, %s' % (mv, U, c))
        L.append('%s ymm14, ymm14, ymmword ptr %s' % (xor, sign))
        L.append('vaddsub%s %s, %s, %s' % (typ, T, T, U))
    if scalar:
        L.append('vmov%s %s, %s, %s' % (typ, D, D, T))
    else:
        L.append('vmovaps %s, %s' % (D, T))
    L += ['vmovdqu ymm15, [rsp-48]', 'vmovdqu ymm14, [rsp-96]']
    return L


def gen_fma():
    for op in ['fmadd', 'fmsub', 'fnmadd', 'fnmsub', 'fmaddsub', 'fmsubadd']:
        types = ['ps', 'pd'] if op in ('fmaddsub', 'fmsubadd') else ['ps', 'pd', 'ss', 'sd']
        for order in [132, 213, 231]:
            for typ in types:
                scalar = typ in ('ss', 'sd')
                es = 8 if typ in ('pd', 'sd') else 4
                kind = 'd' if es == 8 else 'f'
                mn = 'v%s%d%s' % (op, order, typ)
                for w in (['x'] if scalar else ['x', 'y']):
                    reg = x if w == 'x' else y
                    msz = es if scalar else (16 if w == 'x' else 32)
                    for (d, a, b) in RRR:
                        add(nm(mn, w, d, a, b), '%s %s, %s, %s' % (mn, reg(d), reg(a), reg(b)),
                            kind=kind, ref=fma_ref(order, op, typ, w, d, a, b))
                    for mv in MEMS:
                        m = mem(mv, msz)
                        add(nm(mn, w, 0, 1, mv), '%s %s, %s, %s' % (mn, reg(0), reg(1), m),
                            kind=kind, memvar=mv, ref=fma_ref(order, op, typ, w, 0, 1, m))
                    m = mem('m0', msz)
                    add(nm(mn, w, 3, 3, 'm0'), '%s %s, %s, %s' % (mn, reg(3), reg(3), m),
                        kind=kind, memvar='m0', ref=fma_ref(order, op, typ, w, 3, 3, m))


# ---------------------------------------------------------------------------
# BMI1 / BMI2 / LZCNT / MOVBE / ADX
# ---------------------------------------------------------------------------
G64 = [('rax', 'rbx', 'rcx'), ('rcx', 'rax', 'rdx'), ('rdx', 'rcx', 'rax'),
       ('rsi', 'rsi', 'rdi'), ('r8', 'r9', 'rcx'), ('rcx', 'rcx', 'rcx'),
       ('rax', 'rax', 'rax'), ('rbx', 'rdi', 'r9'), ('rdi', 'rbx', 'rdi'),
       ('rcx', 'rbx', 'rsi'), ('rbx', 'rcx', 'r8'), ('r12', 'r13', 'rbp'),
       ('rdx', 'rdx', 'rcx'), ('rax', 'rcx', 'rax')]
R32 = {'rax': 'eax', 'rbx': 'ebx', 'rcx': 'ecx', 'rdx': 'edx', 'rsi': 'esi', 'rdi': 'edi',
       'rbp': 'ebp', 'r8': 'r8d', 'r9': 'r9d', 'r12': 'r12d', 'r13': 'r13d'}
R16 = {'rax': 'ax', 'rbx': 'bx', 'rcx': 'cx', 'rdx': 'dx', 'rsi': 'si', 'rdi': 'di',
       'rbp': 'bp', 'r8': 'r8w', 'r9': 'r9w', 'r12': 'r12w', 'r13': 'r13w'}


def sized(r, bits):
    return r if bits == 64 else (R32[r] if bits == 32 else R16[r])


def gen_bmi():
    for bits in (32, 64):
        sz = bits // 8
        w = str(bits)
        S = lambda r: sized(r, bits)
        for op, mask, memop in [('andn', SF | ZF | CF | OF, 3), ('bextr', ZF | CF | OF, 2),
                                ('bzhi', ZF | SF | CF | OF, 2), ('pdep', ALLF, 3),
                                ('pext', ALLF, 3), ('sarx', ALLF, 2), ('shlx', ALLF, 2),
                                ('shrx', ALLF, 2)]:
            kind = 'b' if op in ('bextr', 'bzhi', 'sarx', 'shlx', 'shrx') else 'r'
            for (d, a, b) in G64:
                add(nm(op, w, d, a, b), '%s %s, %s, %s' % (op, S(d), S(a), S(b)), mask=mask,
                    kind=kind)
            for mv in MEMS:
                for (d, o) in [('rax', 'rbx'), ('rcx', 'rcx'), ('rdx', 'rcx'), ('rsi', 'rsi')]:
                    if memop == 3:
                        ins = '%s %s, %s, %s' % (op, S(d), S(o), mem(mv, sz))
                    else:
                        ins = '%s %s, %s, %s' % (op, S(d), mem(mv, sz), S(o))
                    add(nm(op, w, d, o, mv), ins, mask=mask, kind=kind, memvar=mv)
        for op, mask in [('blsi', ZF | SF | CF | OF), ('blsmsk', ZF | SF | CF | OF),
                         ('blsr', ZF | SF | CF | OF)]:
            for (d, a) in [('rax', 'rbx'), ('rcx', 'rcx'), ('rax', 'rax'), ('r8', 'rdx'),
                           ('rbp', 'r12'), ('rdi', 'rdi')]:
                add(nm(op, w, d, a), '%s %s, %s' % (op, S(d), S(a)), mask=mask, kind='r')
            for mv in MEMS:
                add(nm(op, w, 'rax', mv), '%s %s, %s' % (op, S('rax'), mem(mv, sz)), mask=mask,
                    kind='r', memvar=mv)
        for (h, l, s) in [('rax', 'rbx', 'rcx'), ('rbx', 'rax', 'rcx'), ('rdx', 'rax', 'rcx'),
                          ('rax', 'rdx', 'rcx'), ('rcx', 'rsi', 'rax'), ('rcx', 'rsi', 'rdx'),
                          ('rax', 'rax', 'rbx'), ('rdx', 'rdx', 'rdx'), ('r8', 'r9', 'r12'),
                          ('rdx', 'rcx', 'rax'), ('rsi', 'rdi', 'rsi'), ('rax', 'rdx', 'rdx'),
                          ('rdx', 'rax', 'rax'), ('rbx', 'rbx', 'rax')]:
            add(nm('mulx', w, h, l, s), 'mulx %s, %s, %s' % (S(h), S(l), S(s)), kind='r')
        for mv in MEMS:
            for (h, l) in [('rax', 'rbx'), ('rdx', 'rax'), ('rcx', 'rdx'), ('r8', 'r8')]:
                add(nm('mulx', w, h, l, mv), 'mulx %s, %s, %s' % (S(h), S(l), mem(mv, sz)),
                    kind='r', memvar=mv)
        for imm in [0, 1, 5, 31, 32, 63, 17]:
            if imm >= bits:
                continue
            for (d, a) in [('rax', 'rbx'), ('rcx', 'rcx'), ('r9', 'rax')]:
                add(nm('rorx', w, d, a, imm), 'rorx %s, %s, %d' % (S(d), S(a), imm), kind='r')
            add(nm('rorx', w, 'rax', 'm0', imm), 'rorx %s, %s, %d' % (S('rax'), mem('m0', sz), imm),
                kind='r', memvar='m0')
        for op in ['adcx', 'adox']:
            for (d, a) in [('rax', 'rbx'), ('rbx', 'rax'), ('rax', 'rax'), ('rcx', 'rcx'),
                           ('r8', 'r9'), ('rdx', 'rsi')]:
                add(nm(op, w, d, a), '%s %s, %s' % (op, S(d), S(a)), kind='r')
            for mv in MEMS:
                for d in ['rax', 'rbx']:
                    add(nm(op, w, d, mv), '%s %s, %s' % (op, S(d), mem(mv, sz)), kind='r',
                        memvar=mv)
    for bits in (16, 32, 64):
        sz = bits // 8
        w = str(bits)
        S = lambda r: sized(r, bits)
        for op in ['tzcnt', 'lzcnt']:
            for (d, a) in [('rax', 'rbx'), ('rcx', 'rcx'), ('rax', 'rax'), ('r8', 'rdx'),
                           ('rbp', 'r12')]:
                add(nm(op, w, d, a), '%s %s, %s' % (op, S(d), S(a)), mask=CF | ZF, kind='z')
            for mv in MEMS:
                add(nm(op, w, 'rax', mv), '%s %s, %s' % (op, S('rax'), mem(mv, sz)),
                    mask=CF | ZF, kind='z', memvar=mv)
        for mv in MEMS:
            for r in ['rax', 'rbx', 'rsi', 'r9', 'rcx']:
                add(nm('movbe', w, 'ld', r, mv), 'movbe %s, %s' % (S(r), mem(mv, sz)), kind='r',
                    memvar=mv)
                add(nm('movbe', w, 'st', mv, r), 'movbe %s, %s' % (mem(mv, sz), S(r)), kind='r',
                    memvar=mv)


# ---------------------------------------------------------------------------
# Random multi-instruction blocks: exercise the temp allocator across
# instructions (lazy spills, high-half cache, liveness inside a block).
# ---------------------------------------------------------------------------
def gen_seq(count=400):
    import random
    rnd = random.Random(20240611)
    gp = ['rax', 'rbx', 'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9']
    binops = [o for o in BIN if o not in ('vpand', 'vpandn', 'vpor', 'vpxor')] + \
        ['vpand', 'vpandn', 'vpor', 'vpxor']

    def yr():
        return y(rnd.randrange(12))

    def one():
        k = rnd.randrange(23)
        if k == 22:
            k = 21
        if k < 7:
            src = mem('m0', 32) if rnd.randrange(5) == 0 else yr()
            return '%s %s, %s, %s' % (rnd.choice(binops), yr(), yr(), src)
        if k == 7:
            return '%s %s, %s, %d' % (rnd.choice(['vpslld', 'vpsrlq', 'vpsraw', 'vpshufd']),
                                      yr(), yr(), rnd.randrange(40))
        if k == 8:
            return '%s %s, %s, %d' % (rnd.choice(['vpermq', 'vpermpd']), yr(), yr(),
                                      rnd.randrange(256))
        if k == 9:
            return '%s %s, %s, %s' % (rnd.choice(['vpermd', 'vpermps']), yr(), yr(), yr())
        if k == 10:
            return '%s %s, %s, %s' % (rnd.choice(['vpsllvd', 'vpsrlvd', 'vpsravd', 'vpsllvq',
                                                  'vpsrlvq']), yr(), yr(), yr())
        if k == 11:
            return '%s %s, xmm%d' % (rnd.choice(['vpbroadcastb', 'vpbroadcastw', 'vpbroadcastd',
                                                 'vpbroadcastq']), yr(), rnd.randrange(12))
        if k == 12:
            return 'vpmovmskb %s, %s' % (R32[rnd.choice(gp)], yr())
        if k == 13:
            return 'vpblendvb %s, %s, %s, %s' % (yr(), yr(), yr(), yr())
        if k == 14:
            return '%s %s, xmm%d' % (rnd.choice(['vpmovzxbw', 'vpmovsxwd', 'vpmovzxdq',
                                                 'vpmovsxbq']), yr(), rnd.randrange(12))
        if k == 15:
            return 'vextracti128 xmm%d, %s, 1' % (rnd.randrange(12), yr())
        if k == 16:
            return 'vinserti128 %s, %s, xmm%d, %d' % (yr(), yr(), rnd.randrange(12),
                                                      rnd.randrange(2))
        if k == 21:
            return rnd.choice(['vmovdqu %s, %s' % (yr(), mem('m0', 32)),
                               'vmovdqu %s, %s' % (mem('m0', 32), yr()),
                               'vmovdqa %s, %s' % (yr(), mem('m0', 32)),
                               'vmovdqa %s, %s' % (mem('m0', 32), yr()),
                               'vinserti128 %s, %s, xmm%d, 1' % (yr(), yr(), rnd.randrange(12))])
        if k == 17:
            b = rnd.choice([32, 64])
            op = rnd.choice(['andn', 'bextr', 'bzhi', 'pdep', 'pext', 'sarx', 'shlx', 'shrx'])
            return '%s %s, %s, %s' % (op, sized(rnd.choice(gp), b), sized(rnd.choice(gp), b),
                                      sized(rnd.choice(gp), b))
        if k == 18:
            b = rnd.choice([32, 64])
            op = rnd.choice(['blsi', 'blsmsk', 'blsr', 'tzcnt', 'lzcnt'])
            return '%s %s, %s' % (op, sized(rnd.choice(gp), b), sized(rnd.choice(gp), b))
        if k == 19:
            b = rnd.choice([32, 64])
            return 'mulx %s, %s, %s' % (sized(rnd.choice(gp), b), sized(rnd.choice(gp), b),
                                        sized(rnd.choice(gp), b))
        if k == 20:
            b = rnd.choice([32, 64])
            return rnd.choice(['adcx', 'adox']) + ' %s, %s' % (sized(rnd.choice(gp), b),
                                                               sized(rnd.choice(gp), b))
        # ordinary AVX1/x86 instructions mixed in (must pass through untouched)
        return rnd.choice(['vaddps %s, %s, %s' % (yr(), yr(), yr()),
                           'vmovdqa %s, %s' % (yr(), yr()),
                           'add %s, %s' % (rnd.choice(gp), rnd.choice(gp)),
                           'vpaddd xmm%d, xmm%d, xmm%d' % (rnd.randrange(12), rnd.randrange(12),
                                                           rnd.randrange(12)),
                           'adc %s, 3' % rnd.choice(gp)])

    # gathers in the middle of a block (drx splits the block around them)
    add('seqg_0', ['vpermq ymm3, ymm4, 0x1b', 'vpgatherqq ymm0, [r14+ymm1*8], ymm2',
                   'vpermq ymm5, ymm0, 0x4e', 'vpaddq ymm6, ymm5, ymm3'], kind='G')
    add('seqg_1', ['vpaddd ymm3, ymm4, ymm5', 'vpermd ymm7, ymm3, ymm4',
                   'vgatherdps ymm0, [r14+ymm1*4], ymm2', 'vpsubd ymm8, ymm0, ymm7',
                   'vpgatherdd ymm9, [r14+ymm1*4], ymm8', 'vpermq ymm10, ymm9, 0x39'], kind='g')
    add('seqg_2', ['vpcmpeqd ymm2, ymm2, ymm2', 'vgatherqpd ymm0, [r14+ymm1*8], ymm2',
                   'vpermpd ymm3, ymm0, 0x1b', 'vpcmpeqd ymm12, ymm12, ymm12',
                   'vpgatherqq ymm11, [r14+ymm1*8], ymm12', 'vpermq ymm4, ymm11, 0xd8',
                   'vpmaskmovq ymmword ptr [r14], ymm4, ymm3'], kind='G')
    # lazy-ymm pairs: loads/stores of pairs, vinserti128 -> pair, a write to
    # the register that holds a pending high half (relocation)
    add('seqp_0', ['vmovdqu ymm1, %s' % mem('m0', 32), 'vpaddd ymm2, ymm1, ymm3',
                   'vpshufb ymm1, ymm2, ymm1', 'vmovdqu %s, ymm1' % mem('m0', 32)])
    add('seqp_1', ['vpsrlw xmm1, xmm0, 4', 'vinserti128 ymm0, ymm0, xmm1, 1',
                   'vpand ymm0, ymm0, ymm6', 'vpaddb ymm0, ymm0, ymm5',
                   'vpsignb ymm1, ymm0, ymm0', 'vpsignb ymm0, ymm7, ymm0',
                   'vpmaddubsw ymm0, ymm1, ymm0', 'vpmaddwd ymm0, ymm4, ymm0'])
    add('seqp_2', ['vpaddd ymm3, ymm4, ymm5'] + ['vpxor ymm%d, ymm%d, ymm%d' % (r, r, r)
                                                    for r in range(6, 16)] +
        ['vpsubd ymm0, ymm3, ymm1', 'vmovdqa %s, ymm3' % mem('m0', 32)])
    add('seqp_3', ['vmovdqa ymm2, %s' % mem('m0', 32), 'vpsadbw ymm0, ymm2, %s' % mem('m0', 32),
                   'vpaddd ymm1, ymm1, ymm0', 'vpavgb ymm0, ymm3, ymm2',
                   'vmovdqa %s, ymm0' % mem('m0', 32)])
    add('seqp_4', ['vinserti128 ymm2, ymm3, xmm4, 1', 'vpaddw ymm2, ymm2, ymm2',
                   'vextracti128 xmm5, ymm2, 1', 'vextracti128 xmm6, ymm2, 0',
                   'vpmovmskb eax, ymm2', 'vpermq ymm7, ymm2, 0x4e'])
    for i in range(count):
        raw_body = [one() for _ in range(rnd.randrange(3, 12))]
        body = []
        of_defined = True  # the harness supplies defined initial flags
        for line in raw_body:
            op = line.split()[0]
            # LZCNT/TZCNT leave OF undefined. A later ADOX would turn a
            # CPU-dependent flag into a GPR value, which the final CMP
            # cannot repair. Define flags before that consumer; retain
            # ordinary carry chains when their inputs are defined.
            if op == 'adox' and not of_defined:
                body.append('cmp r14, r14')
                of_defined = True
            body.append(line)
            if op in ('lzcnt', 'tzcnt'):
                of_defined = False
            elif op in ('andn', 'bextr', 'bzhi', 'blsi', 'blsmsk', 'blsr',
                        'add', 'adc', 'adox'):
                of_defined = True
        # lzcnt/tzcnt/bextr/andn leave some flags undefined: end every block
        # with an instruction defining all six so the final flags compare
        body.append('cmp %s, %s' % (rnd.choice(gp), rnd.choice(gp)))
        add('seq_%03d' % i, body, kind='s')


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
HEADER = r'''/* GENERATED by tests/gen_tests.py - do not edit. */
        .intel_syntax noprefix
        .text

/* struct state: ymm[16] @0, gpr[16] @512, rflags @640, mem[64] @672 */
.macro PROLOGUE
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        mov     r15, rdi
        lea     r14, [r15+672]
        vmovdqu ymm0, [r15+0*32]
        vmovdqu ymm1, [r15+1*32]
        vmovdqu ymm2, [r15+2*32]
        vmovdqu ymm3, [r15+3*32]
        vmovdqu ymm4, [r15+4*32]
        vmovdqu ymm5, [r15+5*32]
        vmovdqu ymm6, [r15+6*32]
        vmovdqu ymm7, [r15+7*32]
        vmovdqu ymm8, [r15+8*32]
        vmovdqu ymm9, [r15+9*32]
        vmovdqu ymm10, [r15+10*32]
        vmovdqu ymm11, [r15+11*32]
        vmovdqu ymm12, [r15+12*32]
        vmovdqu ymm13, [r15+13*32]
        vmovdqu ymm14, [r15+14*32]
        vmovdqu ymm15, [r15+15*32]
        push    qword ptr [r15+640]
        popfq
        mov     rax, [r15+512+0*8]
        mov     rcx, [r15+512+1*8]
        mov     rdx, [r15+512+2*8]
        mov     rbx, [r15+512+3*8]
        mov     rbp, [r15+512+5*8]
        mov     rsi, [r15+512+6*8]
        mov     rdi, [r15+512+7*8]
        mov     r8,  [r15+512+8*8]
        mov     r9,  [r15+512+9*8]
        mov     r10, [r15+512+10*8]
        mov     r11, [r15+512+11*8]
        mov     r12, [r15+512+12*8]
        mov     r13, [r15+512+13*8]
.endm

.macro EPILOGUE dead=0
.if \dead
        /* make ymm12-15, r10, r11 and the flags dead for the translator */
        vpxor   xmm12, xmm12, xmm12
        vpxor   xmm13, xmm13, xmm13
        vpxor   xmm14, xmm14, xmm14
        vpxor   xmm15, xmm15, xmm15
        mov     r10d, 0
        mov     r11d, 0
        cmp     al, al
.endif
        mov     [r15+512+0*8], rax
        mov     [r15+512+1*8], rcx
        mov     [r15+512+2*8], rdx
        mov     [r15+512+3*8], rbx
        mov     [r15+512+5*8], rbp
        mov     [r15+512+6*8], rsi
        mov     [r15+512+7*8], rdi
        mov     [r15+512+8*8], r8
        mov     [r15+512+9*8], r9
        mov     [r15+512+10*8], r10
        mov     [r15+512+11*8], r11
        mov     [r15+512+12*8], r12
        mov     [r15+512+13*8], r13
        pushfq
        pop     qword ptr [r15+640]
        vmovdqu [r15+0*32], ymm0
        vmovdqu [r15+1*32], ymm1
        vmovdqu [r15+2*32], ymm2
        vmovdqu [r15+3*32], ymm3
        vmovdqu [r15+4*32], ymm4
        vmovdqu [r15+5*32], ymm5
        vmovdqu [r15+6*32], ymm6
        vmovdqu [r15+7*32], ymm7
        vmovdqu [r15+8*32], ymm8
        vmovdqu [r15+9*32], ymm9
        vmovdqu [r15+10*32], ymm10
        vmovdqu [r15+11*32], ymm11
        vmovdqu [r15+12*32], ymm12
        vmovdqu [r15+13*32], ymm13
        vmovdqu [r15+14*32], ymm14
        vmovdqu [r15+15*32], ymm15
        vzeroupper
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
.endm
'''


def write(dirname, stem, items, extra_data=''):
    with open('%s/%s_gen.S' % (dirname, stem), 'w') as f:
        f.write(HEADER)
        for i, (name, body, mask, kind, mv, fr, fv, dead) in enumerate(items):
            f.write('        .p2align 4\n        .globl %s_fn_%d\n%s_fn_%d:\n        PROLOGUE\n' % (stem, i, stem, i))
            for line in body:
                f.write('        %s\n' % line)
            f.write('        EPILOGUE %d\n' % (1 if dead else 0))
        f.write(extra_data)
        f.write('        .section .note.GNU-stack,"",@progbits\n')
    with open('%s/%s_tab.c' % (dirname, stem), 'w') as f:
        f.write('/* GENERATED by tests/gen_tests.py - do not edit. */\n')
        f.write('#include "harness.h"\n')
        for i in range(len(items)):
            f.write('extern void %s_fn_%d(struct state *);\n' % (stem, i))
        f.write('const struct test_entry a2a_tests[] = {\n')
        for i, (name, body, mask, kind, mv, fr, fv, dead) in enumerate(items):
            f.write('    { "%s", %s_fn_%d, 0x%x, \'%s\', %d, %d, %d },\n'
                    % (name, stem, i, mask, kind, mv, fr, fv))
        f.write('};\nconst int a2a_num_tests = %d;\n' % len(items))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    gen_simd()
    gen_fma()
    gen_bmi()
    gen_seq()
    write(out, 'tests', tests)
    data = '''
        .section .rodata
        .p2align 5
        .globl a2a_sign_ps
a2a_sign_ps:
        .rept 8
        .long 0x80000000
        .endr
        .globl a2a_sign_pd
a2a_sign_pd:
        .rept 4
        .quad 0x8000000000000000
        .endr
'''
    write(out, 'fmaref', fmaref, data)
    print('%d tests, %d fma reference tests' % (len(tests), len(fmaref)))


if __name__ == '__main__':
    main()
