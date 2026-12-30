"""
tpc: two-pass Cauchy-Schwarz search.

Exact top-k selection without scoring every candidate at full precision:

    pass 1  score every candidate with a low-bit copy
    bound   Cauchy-Schwarz limits how far each low-bit score can be from the native one
    pass 2  native scores only for the candidates the bound cannot decide

Words the code uses: the "screen" is pass 1 and a "screen score" its low-bit score; "native" is the pinned full-precision
scorer (tpc.arith); "turned axes" are the coordinates V^T x in a basis V fitted to data, usually a rotation (tpc.rotated).

    tpc.arith      the pinned native arithmetic and tie rule that "exact" refers to
    tpc.quantize   the low-bit copy and its error norms, rounded up
    tpc.bounds     certified score intervals
    tpc.select     exact top-k from intervals (seeded and interval strategies)
    tpc.linear     scores x . w: output heads, speculative verification, retrieval
    tpc.spec       greedy speculative verification on top of tpc.linear
    tpc.retrieval  embedding search on top of tpc.linear, and a synthetic corpus
    tpc.rotated    tpc.linear with its first pass in turned axes and unequal bits per group
    tpc.indexer    scores sum_h w_h relu(q_h . k): sparse-attention indexers
    tpc.head       the Triton GPU kernels for the greedy output head, and the vLLM plugin
    tpc.bench      correctness gates, work studies and timings: python -m tpc.bench.<name>
    tpc.e2e        end-to-end runs against a vLLM server: python -m tpc.e2e.run
"""
__version__ = "0.1.0"
