"""
tpc — two-pass Cauchy-Schwarz search.

Exact top-k selection without scoring every candidate at full precision:

    pass 1  score every candidate with a low-bit copy
    bound   Cauchy-Schwarz limits how far each low-bit score can be from the native one
    pass 2  native scores only for the candidates the bound cannot decide

    tpc.arith      the pinned native arithmetic and tie rule that "exact" refers to
    tpc.quantize   the low-bit copy and its error norms, rounded up
    tpc.bounds     certified score intervals
    tpc.select     exact top-k from intervals (seeded and interval strategies)
    tpc.linear     scores x . w: output heads, speculative verification, retrieval
    tpc.indexer    scores sum_h w_h relu(q_h . k): sparse-attention indexers
    tpc.head       the Triton GPU kernel for the greedy output head, and its vLLM plugin
"""
__version__ = "0.1.0"
