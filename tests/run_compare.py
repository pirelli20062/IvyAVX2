#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
"""Runs a harness binary twice (reference and under the translator) and
compares the per-vector hashes.

  run_compare.py --ref "<cmd prefix>" --run "<cmd prefix>" --bin t_main
                 [--ref-bin t_fmaref] [--filter S] [--exclude S] [--vectors N] [--canon]
                 [--mxcsr HEX] [--max-report N]

--ref is empty for native AVX2 hardware, or e.g. "sde64 -hsw --".
--run is e.g. "drrun -c libavx2_to_avx1.so -verify --".
Exit status 0 only if every (test, vector) hash matches.
"""
import argparse
import shlex
import subprocess
import sys


def run(prefix, binary, args):
    cmd = shlex.split(prefix) + [binary] + args
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p.returncode, p.stdout, p.stderr, cmd


def parse(out):
    d = {}
    order = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        key = (parts[0], int(parts[1]))
        d[key] = parts[2]
        order.append(key)
    return d, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='')
    ap.add_argument('--run', required=True)
    ap.add_argument('--bin', required=True)
    ap.add_argument('--ref-bin', default=None)
    ap.add_argument('--filter', default=None)
    ap.add_argument('--exclude', default=None)
    ap.add_argument('--vectors', type=int, default=24)
    ap.add_argument('--canon', action='store_true')
    ap.add_argument('--mxcsr', default=None)
    ap.add_argument('--max-report', type=int, default=5)
    a = ap.parse_args()

    args = ['--vectors', str(a.vectors)]
    if a.filter:
        args += ['--filter', a.filter]
    if a.exclude:
        args += ['--exclude', a.exclude]
    if a.canon:
        args += ['--canon']
    if a.mxcsr:
        args += ['--mxcsr', a.mxcsr]
    ref_bin = a.ref_bin or a.bin
    rc1, out1, err1, cmd1 = run(a.ref, ref_bin, args)
    rc2, out2, err2, cmd2 = run(a.run, a.bin, args)
    ref, order = parse(out1)
    got, _ = parse(out2)
    if rc1 != 0 or not ref:
        print('REFERENCE FAILED (rc=%d): %s\n%s' % (rc1, ' '.join(cmd1), err1[-2000:]))
        return 2
    bad = [k for k in order if k in got and got[k] != ref[k]]
    missing = [k for k in order if k not in got]
    if rc2 != 0:
        print('RUN FAILED (rc=%d): %s' % (rc2, ' '.join(cmd2)))
        print(err2[-3000:])
        last = out2.strip().splitlines()[-1:] or ['<no output>']
        print('last completed vector:', last[0])
    names = []
    for k in bad:
        if k[0] not in names:
            names.append(k[0])
    print('%d vectors, %d mismatches in %d tests, %d vectors missing'
          % (len(order), len(bad), len(names), len(missing)))
    for name in names[:a.max_report]:
        vec = [k[1] for k in bad if k[0] == name][0]
        print('--- %s vector %d' % (name, vec))
        dargs = ['--dump', name, str(vec)] + (['--canon'] if a.canon else []) + \
            (['--mxcsr', a.mxcsr] if a.mxcsr else [])
        _, o1, _, _ = run(a.ref, ref_bin, dargs)
        _, o2, e2, _ = run(a.run, a.bin, dargs)
        l1, l2 = o1.splitlines(), o2.splitlines()
        shown = False
        for i, line in enumerate(l1):
            other = l2[i] if i < len(l2) else '<missing>'
            if 'input' in line:
                section = 'in'
            if 'output' in line:
                section = 'out'
            if line != other:
                print('  expected:%s\n  got     :%s' % (line, other))
                shown = True
        if not shown:
            print('  (dump run did not reproduce; stderr: %s)' % e2[-300:])
    if len(names) > a.max_report:
        print('... and %d more tests: %s' % (len(names) - a.max_report,
                                             ' '.join(names[a.max_report:a.max_report + 40])))
    return 1 if (bad or missing or rc2 != 0) else 0


if __name__ == '__main__':
    sys.exit(main())
