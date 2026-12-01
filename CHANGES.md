# Changes from the historical research wrapper

This candidate adds usability and public-API correctness safeguards. It changes no quantization rule, residual radius, floating-rounding allowance, pruning inequality, cache-block size, canonical distance reduction, heap ordering or rerank selection.

## Runtime changes

- The database is always copied into private, C-contiguous float32 storage and made read-only through the wrapper. The caller never receives an alias to that storage.
- Query arrays are shape/type checked and copied per call. The previous reshape-and-coerce behavior is removed. `k` is checked before native allocation or search.
- Closed-handle checks precede native operations. Idempotent `close()`, context-manager cleanup and best-effort destruction release resources.
- A per-index reentrant lock prevents `close()` from freeing the native handle during search.
- Arithmetic settings are checked on the executing thread before construction and every search, rather than only at module import. ISA support is checked before native execution and when process affinity changes.
- Native construction uses `std::unique_ptr` and releases ownership only after all allocations/quantization succeed. Failed builds now release the index and its vectors through RAII.

The C++ delta is only the `<memory>` include and the `scan_build` ownership change. `canonical`, `quantize`, `int_dot`, `scan_search` and `scan_full` are checked byte-identical to their historical source bodies. The exact diff and function hashes are in `release_record/`.

## Build and evidence

The portable source command builds for an explicit x86-64 baseline plus the required AVX512F/BW/VNNI flags, rather than inheriting every feature from `-march=native`. It retains `-ffp-contract=off -fno-fast-math`. This build change and the safer wrapper are **not benchmarked**; identical algorithm source does not establish identical generated-code speed.

The original experiment and the separate PCA challenge remain historical evidence. Their bytes, frozen protocols and results were not edited. No large dataset, heldout query, tuning, additional algorithm or performance experiment was run for this candidate.

Constructor-copy traffic, extra coexistence with caller-owned input and per-query copy costs are explicit in README.md. Historical zero-copy construction figures must not be attributed to this wrapper. No new elapsed-time measurements are marketed as search speed.
