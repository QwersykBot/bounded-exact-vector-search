"""Conservative Linux/x86 ISA gate. SPDX-License-Identifier: MIT"""
import os
import platform
import sys

_cached_affinity = None
_REQUIRED = frozenset({'avx512f', 'avx512bw', 'avx512_vnni'})

def _read_cpu_flags():
    flags = {}
    try:
        with open('/proc/cpuinfo', encoding='ascii') as stream:
            blocks = stream.read().split('\n\n')
    except OSError as exc:
        raise RuntimeError('Cannot verify required CPU/OS AVX512 support via /proc/cpuinfo.') from exc
    for block in blocks:
        fields = dict(line.split(':', 1) for line in block.splitlines() if ':' in line)
        fields = {k.strip(): v.strip() for k, v in fields.items()}
        if 'processor' in fields:
            flags[int(fields['processor'])] = frozenset(fields.get('flags', '').split())
    return flags

def check_platform():
    """Reject unsupported systems before any AVX512 native routine can execute."""
    global _cached_affinity
    if sys.platform != 'linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
        raise RuntimeError('This source candidate supports Linux x86-64 with AVX512-VNNI only.')
    affinity = frozenset(os.sched_getaffinity(0))
    if not affinity:
        raise RuntimeError('Cannot establish a supported CPU affinity.')
    if affinity == _cached_affinity:
        return
    flags = _read_cpu_flags()
    if any(not _REQUIRED.issubset(flags.get(cpu, ())) for cpu in affinity):
        raise RuntimeError('Every allowed CPU must expose OS-enabled AVX512F, AVX512BW and AVX512-VNNI; no fallback is provided.')
    _cached_affinity = affinity
