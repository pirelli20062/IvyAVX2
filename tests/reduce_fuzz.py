#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
"""Delta-debugging reducer for a failing fuzz loop.

  reduce_fuzz.py <fuzz_gen.S> <function index> "<drrun prefix incl. --> " [iters]

Extracts the loop body of fz_<index>, then repeatedly removes instructions
while the translated run still differs from the native run.  Prints the
minimal body.  Needs gcc and the fuzz_main.c driver next to this script.
"""
import os
import re
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def body_of(src, idx):
    lines = open(src).read().splitlines()
    start = lines.index('fz_%d_loop:' % idx) + 1
    body = []
    for line in lines[start:]:
        if line.strip() == 'add rsi, 32':
            break
        body.append(line.strip())
    head = open(src).read().split('        .p2align 4\n        .globl fz_0')[0]
    return head, body


def build(head, body, work):
    with open(os.path.join(work, 'g.S'), 'w') as f:
        f.write(head)
        f.write('        .globl fz_0\nfz_0:\n        LOAD_ALL\n        .p2align 4\nfz_0_loop:\n')
        for b in body:
            f.write('        %s\n' % b)
        f.write('        add rsi, 32\n        sub rdx, 1\n        jnz fz_0_loop\n        STORE_ALL\n')
        f.write('        .section .note.GNU-stack,"",@progbits\n')
    with open(os.path.join(work, 't.c'), 'w') as f:
        f.write('extern void fz_0(void *, const void *, long);\n'
                'void (*const fz_tab[])(void *, const void *, long) = { fz_0 };\n'
                'const int fz_count = 1;\n')
    exe = os.path.join(work, 'x')
    subprocess.run(['gcc', '-O2', os.path.join(HERE, 'fuzz_main.c'), os.path.join(work, 'g.S'),
                    os.path.join(work, 't.c'), '-o', exe], check=True)
    return exe


def fails(head, body, work, run):
    exe = build(head, body, work)
    a = subprocess.run([exe], stdout=subprocess.PIPE, text=True).stdout
    p = subprocess.run(shlex.split(run) + [exe], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    return p.returncode != 0 or a != p.stdout


def main():
    src, idx, run = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.environ['FZ_DATA_INDEX'] = str(idx)
    head, body = body_of(src, idx)
    work = tempfile.mkdtemp()
    if not fails(head, body, work, run):
        print('does not fail')
        return 1
    n = 2
    while len(body) >= 2:
        chunk = max(1, len(body) // n)
        reduced = False
        for i in range(0, len(body), chunk):
            cand = body[:i] + body[i + chunk:]
            if cand and fails(head, cand, work, run):
                body = cand
                n = max(n - 1, 2)
                reduced = True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(n * 2, len(body))
    print('\n'.join(body))
    return 0


if __name__ == '__main__':
    sys.exit(main())
