# Supported numerical domain and exclusions

The target is deterministic top-k under a fixed scalar float64 squared-L2 reduction on stored float32 coordinates, ordered by distance then row ID. Input and query rows must be finite, dimension 1 through 4096, and L2 norm at most 2. Zero rows and subnormal float32 coordinates are permitted. No automatic normalization or approximate substitute is used.

Runtime execution requires round-to-nearest, gradual underflow (FTZ and DAZ disabled), and at least 64 long-double mantissa bits. The C++ build disables fast-math and floating-point contraction. Arithmetic checks run in the calling thread immediately before construction/search; callers must not change arithmetic state during a native call. Linux/x86-64 AVX512F, AVX512BW and AVX512-VNNI support is required and checked. Unsupported hardware or environments fail explicitly.

For each row, the unchanged kernel stores signed integer coordinates in [-127,127], a float64 scale and an outward-padded reconstruction-error radius. Query quantization is bounded in the same way. The AVX512-VNNI integer dot is exact within the declared dimension limit. A conservative absolute rounding allowance covers reconstructed squared-distance arithmetic and the canonical reduction on the norm-bounded domain.

A row is excluded only when its conservatively bounded distance is strictly beyond the current heap cutoff. Every overlap and equality is retained. All surviving candidates are evaluated using original float32 coordinates with the canonical float64 reduction. There is no fixed rerank count and no probabilistic error event.

The full historical derivation, exact constants, edge controls and arithmetic flags are in `CORRECTNESS.md` inside `evidence/historical_experiment.zip`; the runtime preserves the relevant function bodies unchanged. The derivation is internal, not independently formally verified. Agreement on a small fixture or observed recall 1.0 does not itself prove a universal guarantee.

This package is a bounded release candidate, not an architecture-porting effort, an unbounded-input vector library or an established production deployment. It provides no GPU, approximate search, multithreaded query scheduler, float16/int8 input API, dynamic update or arbitrary norm/dimension support.
