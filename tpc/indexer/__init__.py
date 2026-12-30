"""
Exact top-k for sparse-attention indexers: reference.py (native scorer, presets), certificates.py (bounds), search.py (the
two-pass search), turned.py (the same search with its first pass in fitted axes).
"""
from tpc.indexer.reference import DSA, PRESETS, QSA, QSA_BF16, Preset, native_keys, native_scores  # noqa: F401
from tpc.indexer.search import IndexerIndex, synthetic  # noqa: F401
