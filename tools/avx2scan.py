#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
"""avx2scan - histogram of instructions an Ivy Bridge CPU cannot execute.

Scans the executable sections of an ELF file and (by default) of every
shared library it depends on (resolved with `ldd`) and counts instructions
that need AVX2, FMA3, BMI1, BMI2, LZCNT, MOVBE, ADX or something newer.

  avx2scan.py [--no-deps] [--top N] [--json] FILE...

Requires: pip install capstone
The scan is a linear sweep per section; data embedded in .text can produce a
few false positives, which is harmless for the purpose (deciding what the
translator must handle and what is hot in a given program).

Columns: count, mnemonic, ISA group, status in avx2_to_avx1
  1:1    opcode rename                split   256 -> 2x128
  seq    inline special sequence      slow    C slow path
  NONE   not translated (SIGILL on IVB)
"""
import argparse
import collections
import json
import os
import struct
import subprocess
import sys

try:
    import capstone
    from capstone import x86_const as X
except ImportError:
    sys.exit('avx2scan: the "capstone" Python module is required (pip install capstone)')

RENAME = {'vpand', 'vpandn', 'vpor', 'vpxor', 'vinserti128', 'vextracti128', 'vperm2i128',
          'vbroadcasti128', 'vpblendd', 'vpmaskmovd', 'vpmaskmovq'}
SEQ = {'vpmovmskb', 'vmovntdqa', 'vpbroadcastb', 'vpbroadcastw', 'vpbroadcastd',
       'vpbroadcastq', 'vbroadcastss', 'vbroadcastsd', 'vpermq', 'vpermpd', 'vpermd',
       'vpermps', 'vpsllvd', 'vpsrlvd', 'vpsravd', 'vpsllvq', 'vpsrlvq'}
SEQ_GPR = {'andn', 'bextr', 'blsi', 'blsmsk', 'blsr', 'bzhi', 'mulx', 'rorx', 'sarx', 'shlx',
           'shrx', 'tzcnt', 'lzcnt', 'movbe', 'adcx', 'adox'}
SLOW = {'pdep', 'pext'}
GROUP_NAMES = {
    X.X86_GRP_AVX2: 'AVX2', X.X86_GRP_FMA: 'FMA', X.X86_GRP_BMI: 'BMI1', X.X86_GRP_BMI2: 'BMI2',
    X.X86_GRP_ADX: 'ADX', X.X86_GRP_AVX512: 'AVX512', X.X86_GRP_SHA: 'SHA', X.X86_GRP_RTM: 'RTM',
    X.X86_GRP_FMA4: 'FMA4', X.X86_GRP_XOP: 'XOP', X.X86_GRP_TBM: 'TBM',
}
for _name in ('X86_GRP_BWI', 'X86_GRP_DQI', 'X86_GRP_VLX', 'X86_GRP_CDI', 'X86_GRP_ERI',
              'X86_GRP_PFI'):
    if hasattr(X, _name):
        GROUP_NAMES[getattr(X, _name)] = 'AVX512'
OTHER = {'lzcnt': 'LZCNT', 'tzcnt': 'BMI1', 'movbe': 'MOVBE', 'rdseed': 'RDSEED',
         'clflushopt': 'CLFLUSHOPT', 'clwb': 'CLWB', 'rdpid': 'RDPID'}


def status(mn, isa):
    if isa in ('AVX512', 'SHA', 'RTM', 'FMA4', 'XOP', 'TBM', 'RDSEED', 'CLFLUSHOPT', 'CLWB',
               'RDPID'):
        return 'NONE'
    if mn in RENAME:
        return '1:1'
    if mn in SEQ or mn in SEQ_GPR:
        return 'seq'
    if mn in SLOW:
        return 'slow'
    if 'gather' in mn:
        return 'seq'
    if isa == 'FMA':
        return 'seq'
    if isa == 'AVX2':
        return 'split'
    return 'NONE'


def exec_sections(path):
    """Yields (addr, bytes) of executable PROGBITS sections of a 64-bit ELF."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        raise ValueError('not a little-endian ELF64 file')
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum = struct.unpack_from('<HH', data, 0x3A)
    for i in range(shnum):
        off = shoff + i * shentsize
        _, typ, flags, addr, offset, size = struct.unpack_from('<IIQQQQ', data, off)
        if typ == 1 and (flags & 0x4) and size:  # SHT_PROGBITS, SHF_EXECINSTR
            yield addr, data[offset:offset + size]


def deps(path):
    try:
        out = subprocess.run(['ldd', path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True).stdout
    except OSError:
        return []
    res = []
    for line in out.splitlines():
        parts = line.split('=>')
        cand = parts[1].split()[0] if len(parts) == 2 and parts[1].split() else None
        if cand and os.path.isfile(cand):
            res.append(os.path.realpath(cand))
    return res


def scan(path):
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    md.detail = True
    md.skipdata = True
    hist = collections.Counter()
    total = 0
    for addr, code in exec_sections(path):
        for ins in md.disasm(code, addr):
            total += 1
            if ins.id == 0:
                continue
            mn = ins.mnemonic
            isa = None
            for g in ins.groups:
                if g in GROUP_NAMES:
                    isa = GROUP_NAMES[g]
                    if isa == 'AVX512':
                        break
            if isa is None:
                isa = OTHER.get(mn)
            if isa is None:
                continue
            if isa == 'AVX2' and mn in ('vbroadcastss', 'vbroadcastsd') and \
                    ins.operands[1].type != X.X86_OP_REG:
                continue
            hist[(mn, isa)] += 1
    return hist, total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--no-deps', action='store_true', help='do not follow DT_NEEDED via ldd')
    ap.add_argument('--top', type=int, default=0, help='show only the N most frequent')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()

    todo = []
    for f in a.files:
        f = os.path.realpath(f)
        if f not in todo:
            todo.append(f)
        if not a.no_deps:
            for d in deps(f):
                if d not in todo:
                    todo.append(d)
    result = {}
    grand = collections.Counter()
    for f in todo:
        try:
            hist, total = scan(f)
        except (OSError, ValueError, struct.error) as e:
            print('avx2scan: %s: %s' % (f, e), file=sys.stderr)
            continue
        result[f] = {'instructions': total,
                     'missing': {'%s' % k[0]: v for k, v in hist.items()}}
        grand.update(hist)
        if not a.json:
            print('%s: %d instructions, %d need rewriting, %d not translatable'
                  % (f, total, sum(hist.values()),
                     sum(v for k, v in hist.items() if status(*k) == 'NONE')))
    if a.json:
        json.dump(result, sys.stdout, indent=1)
        print()
        return 0
    print('\n%8s  %-16s %-8s %s' % ('count', 'mnemonic', 'ISA', 'status'))
    rows = sorted(grand.items(), key=lambda kv: -kv[1])
    for (mn, isa), n in (rows[:a.top] if a.top else rows):
        print('%8d  %-16s %-8s %s' % (n, mn, isa, status(mn, isa)))
    by = collections.Counter()
    for k, n in grand.items():
        by[status(*k)] += n
    print('\ntotals by status: ' + ', '.join('%s=%d' % kv for kv in sorted(by.items())))
    return 0


if __name__ == '__main__':
    sys.exit(main())
