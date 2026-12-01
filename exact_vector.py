"""Owned, validated wrapper around the unchanged exact-search kernel.

This wrapper has not been performance-benchmarked. SPDX-License-Identifier: MIT
"""
import ctypes as ct
import operator
from pathlib import Path
import threading
import numpy as np
from platform_support import check_platform

_ROOT = Path(__file__).resolve().parent
_LIB = None
_F = ct.POINTER(ct.c_float)
_I = ct.POINTER(ct.c_int64)
_D = ct.POINTER(ct.c_double)

class _Stats(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ('scanned','pruned','reranked','quant_ns','search_ns')]

def _load_library():
    global _LIB
    check_platform()
    if _LIB is None:
        try:
            lib = ct.CDLL(str(_ROOT/'build/_exact_scan.so'))
        except OSError as exc:
            raise RuntimeError('Native runtime is unavailable; run python3 build.py in this source directory.') from exc
        lib.scan_environment.argtypes = []; lib.scan_environment.restype = ct.c_uint32
        lib.scan_rounding.argtypes = []; lib.scan_rounding.restype = ct.c_int
        lib.scan_long_double_digits.argtypes = []; lib.scan_long_double_digits.restype = ct.c_int
        lib.scan_error.argtypes = []; lib.scan_error.restype = ct.c_char_p
        lib.scan_build.argtypes = [_F,ct.c_size_t,ct.c_size_t]; lib.scan_build.restype = ct.c_void_p
        lib.scan_free.argtypes = [ct.c_void_p]; lib.scan_free.restype = None
        lib.scan_extra_bytes.argtypes = [ct.c_void_p]; lib.scan_extra_bytes.restype = ct.c_size_t
        lib.scan_search.argtypes = [ct.c_void_p,_F,ct.c_size_t,ct.c_size_t,_I,_D,ct.POINTER(_Stats)]
        lib.scan_search.restype = ct.c_int
        _LIB = lib
    return _LIB

def _check_arithmetic(lib):
    # These settings are thread-local and can change after import/construction.
    check_platform()
    mxcsr = int(lib.scan_environment())
    rounding = int(lib.scan_rounding())
    digits = int(lib.scan_long_double_digits())
    if mxcsr & 0xE040 or rounding != 0 or digits < 64:
        raise RuntimeError('Unsupported arithmetic environment: require round-to-nearest, FTZ/DAZ off, and >=64 long-double mantissa bits.')

def _matrix(value, name, dimension=None):
    if type(value) is not np.ndarray:
        raise TypeError(name+' must be a plain NumPy ndarray; convert explicitly with np.asarray if needed.')
    if value.dtype != np.dtype(np.float32) or not value.dtype.isnative:
        raise TypeError(name+' must have native-endian float32 dtype; no implicit conversion is performed.')
    if value.ndim != 2 or value.shape[0] == 0:
        raise ValueError(name+' must have shape (positive row count, dimension).')
    if not 1 <= value.shape[1] <= 4096:
        raise ValueError(name+' dimension must be between 1 and 4096.')
    if dimension is not None and value.shape[1] != dimension:
        raise ValueError('query dimension does not match the database.')
    return value

def _pointer(array):
    return array.ctypes.data_as(_F)

class ExactIndex:
    """Immutable owned database; deterministic squared-L2 top-k on float32 rows.

    Input and query rows must be finite and have L2 norm <=2. Query arrays are
    two-dimensional. Returned distances are canonical scalar float64 sums;
    equal distances are ordered by input row ID. close() is idempotent.
    """
    def __init__(self, database):
        self._lock = threading.RLock()
        self._handle = None
        self._database = None
        self._lib = None
        matrix = _matrix(database, 'database')
        self._n, self._d = map(int, matrix.shape)
        self._lib = _load_library()
        _check_arithmetic(self._lib)
        # Always make an independent C-contiguous snapshot, including C inputs.
        self._database = np.array(matrix, dtype=np.float32, order='C', copy=True)
        self._database.setflags(write=False)
        try:
            _check_arithmetic(self._lib)
            handle = self._lib.scan_build(_pointer(self._database), self._n, self._d)
            if not handle:
                detail = self._lib.scan_error().decode('utf-8', errors='replace')
                raise RuntimeError('Database build failed; require finite rows with norm <=2 and sufficient memory: '+detail)
            self._handle = handle
            extra = int(self._lib.scan_extra_bytes(handle))
            original = int(self._database.nbytes)
            self._storage = {
                'owned_float32_bytes': original,
                'compressed_codes_and_metadata_bytes': extra,
                'logical_index_bytes': original+extra,
                'constructor_copy_bytes': original,
                'constructor_copy_read_plus_write_bytes': 2*original,
                'known_bytes_including_caller_input_during_construction': 2*original+extra,
            }
        except BaseException:
            self.close()
            raise

    def _ensure_open(self):
        if self._handle is None:
            raise RuntimeError('ExactIndex is closed.')

    @property
    def closed(self):
        with self._lock:
            return self._handle is None

    @property
    def storage(self):
        """Logical byte counts, excluding headers/allocator overhead; not RSS."""
        with self._lock:
            self._ensure_open()
            return dict(self._storage)

    def search(self, queries, k=10):
        """Return (float64 distances, int64 row IDs, diagnostic counters)."""
        with self._lock:
            self._ensure_open()
            if isinstance(k, (bool, np.bool_)):
                raise TypeError('k must be an integer, not a boolean.')
            try:
                k = operator.index(k)
            except TypeError as exc:
                raise TypeError('k must be an integer.') from exc
            if not 1 <= k <= self._n:
                raise ValueError('k must be between 1 and the database row count.')
            matrix = _matrix(queries, 'queries', self._d)
            # A private per-call snapshot also prevents caller mutation during
            # native quantization/reranking from invalidating the query bound.
            query = np.array(matrix, dtype=np.float32, order='C', copy=True)
            ids = np.empty((len(query), k), dtype=np.int64)
            distances = np.empty((len(query), k), dtype=np.float64)
            counters = _Stats()
            _check_arithmetic(self._lib)
            rc = self._lib.scan_search(self._handle, _pointer(query), len(query), k,
                ids.ctypes.data_as(_I), distances.ctypes.data_as(_D), ct.byref(counters))
            if rc:
                detail = self._lib.scan_error().decode('utf-8', errors='replace')
                raise RuntimeError('Query failed; require finite rows with norm <=2 and sufficient memory: '+detail)
            return distances, ids, {name: int(getattr(counters, name)) for name, _ in counters._fields_}

    def close(self):
        lock = getattr(self, '_lock', None)
        if lock is None:
            return
        with lock:
            if self._handle is not None:
                self._lib.scan_free(self._handle)
                self._handle = None
            self._database = None

    def __enter__(self):
        with self._lock:
            self._ensure_open()
            return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
