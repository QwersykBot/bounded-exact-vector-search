# Exact vector search — source release candidate

A small Linux/x86-64 runtime for deterministic exact squared-L2 top-k on bounded float32 vectors. It scans int8 representations with conservative distance bounds and computes original-coordinate distances for every candidate that cannot be excluded. It uses no graph, approximate candidate list, probability bound or fixed rerank cutoff.

**This is an unbenchmarked usability revision of a measured research prototype.** Its ownership and validation changes have focused correctness tests. Historical online gains and batch losses are reported separately in [EVIDENCE.md](EVIDENCE.md); they are not performance promises for this wrapper. No publication or external adoption is implied by this candidate package.

## Requirements and build

Use Linux x86-64 with OS-enabled **AVX512F, AVX512BW and AVX512-VNNI on every CPU in the process affinity**, a GCC-compatible C++20 compiler, Python and NumPy. The verified environment was Python 3.12.14, NumPy 2.3.5 and GCC 14.2.0. There are no Faiss, USearch, package-manager, network, model or dataset dependencies for this runtime.

From the extracted source directory:

```bash
python3 build.py
python3 example.py
python3 -m unittest discover -s tests -v
```

The build command writes the authored runtime to `build/_exact_scan.so`. Set `CXX` if the compiler is named differently. Missing compiler/ISA support fails explicitly. No portable fallback or architecture dispatch project is included. The source archive contains **no compiled runtime**. Historical binaries inside the separate evidence ZIP are records only and are never used by the build or import path.

## Use

```python
import numpy as np
from exact_vector import ExactIndex

database = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
queries = np.array([[0.2, 0.1]], dtype=np.float32)

with ExactIndex(database) as index:
    distances, row_ids, counters = index.search(queries, k=2)
    print(row_ids)       # [[0, 1]]
    print(distances)     # scalar-float64 squared distances on stored float32 inputs
    print(index.storage)
```

Both arguments must be plain native-endian float32 NumPy arrays with shape `(rows, dimensions)`, positive row counts and dimensions from 1 through 4096. Queries must match the database dimension. Noncontiguous arrays are accepted and copied. Array subclasses, lists, implicit dtype conversions, one-dimensional queries and empty query batches are rejected. Convert intentionally with `np.asarray(..., dtype=np.float32)` when needed. The index does not normalize or otherwise change coordinate values.

Every row must be finite and have L2 norm at most 2. The native quantizer checks that domain. Zero rows are valid. `k` must be an integer from 1 through the database row count; booleans are rejected. Distances use the same scalar float64 sum of squared differences as the historical canonical reference. Equal distances are ordered by input row ID. See [SUPPORTED_DOMAIN.md](SUPPORTED_DOMAIN.md) for numerical assumptions and limits.

The index always owns a private contiguous float32 database copy. Mutating the caller's array after construction cannot invalidate stored bounds. Each search also makes a private query copy. Do not concurrently mutate an input while its copy is being made. Per-index search and close calls are serialized to keep a live handle from being freed during a native call. This is lifetime protection, not parallel search functionality.

Prefer the context manager. `close()` is idempotent and releases the native index and owned database; search, context entry and storage queries on a closed object raise `RuntimeError`. Destruction provides best-effort cleanup. The Python class is the supported API; the internal C symbols and ctypes handles are not a public interface.

## Copy and memory costs

For `N` rows of dimension `D`, the wrapper owns `4*N*D` original-coordinate bytes. The unchanged native index additionally stores `N*(64*ceil(D/64) + 24)` bytes of codes and metadata, excluding allocator/header overhead. The caller's array can be released after construction. If it is retained, it is additional memory outside the index.

The constructor's mandatory copy adds `4*N*D` bytes of owned allocation and at least that many bytes read plus that many written. During construction, the visible caller input, private original copy, codes and metadata coexist. `index.storage` reports these logical byte counts separately; they are not measured peak RSS and do not account for a larger base allocation behind a view.

At the historical full dataset sizes, the new private copy is **473,405,600 bytes for GloVe** and **296,960,000 bytes for NYTimes**. If the caller retains its inputs, the corresponding known totals with the finished index are at least **1,126,705,328** and **675,120,000 bytes**, before object/allocator/query overhead. A search adds a private `4*Q*D` query copy, output arrays, quantized queries and heaps. The historical zero-copy constructor times do **not** measure these safer-wrapper costs. No new large-data copy timing, memory experiment or speed benchmark was run.

## Evidence and validation

[EVIDENCE.md](EVIDENCE.md) distinguishes the original frozen four-cell experiment from the later PCA/Panorama comparison on disclosed reused queries. It preserves the GloVe batch loss and the below-2x GloVe online result. The immutable evidence ZIP includes the complete original/PCA reports, frozen protocols, results, provenance and caveats, with no raw data.

Nine focused tests cover the concrete wrapper risks and small deterministic canonical-output agreement. The failed-build C++ harness checks cleanup after invalid inputs and at three forced allocation-failure stages. These checks do not replace the analytic exclusion argument or constitute a general formal verification. [CHANGES.md](CHANGES.md) lists the exact revision scope; `release_record/` contains the kernel identity audit, actual test output and build provenance.

## License

The authored runtime, build/example/test code and new documentation are licensed under the [MIT License](LICENSE). The license does not relicense third-party software, datasets or material in the historical evidence. Their separate provenance and terms remain in the evidence record.
