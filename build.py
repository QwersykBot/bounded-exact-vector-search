#!/usr/bin/env python3
"""Build only authored source; no downloads. SPDX-License-Identifier: MIT"""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from platform_support import check_platform

ROOT = Path(__file__).resolve().parent
FLAGS = ['-std=c++20', '-O3', '-march=x86-64', '-mavx512f', '-mavx512bw',
         '-mavx512vnni', '-ffp-contract=off', '-fno-fast-math']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failure-test-only', action='store_true')
    args = parser.parse_args()
    check_platform()
    compiler = shlex.split(os.environ.get('CXX', 'c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        raise RuntimeError('A GCC-compatible C++20 compiler is required; set CXX if necessary.')
    (ROOT/'build').mkdir(exist_ok=True)
    if args.failure_test_only:
        command = compiler + FLAGS + ['tests/failed_build.cpp', '-o', 'build/test_failed_build']
    else:
        command = compiler + FLAGS + ['-fPIC', '-shared', 'exact_scan.cpp', '-o', 'build/_exact_scan.so']
    print(' '.join(shlex.quote(arg) for arg in command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError('Compiler cannot build the required C++20/AVX512-VNNI source:\n'+completed.stderr)
    print('Build succeeded.', flush=True)

if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
