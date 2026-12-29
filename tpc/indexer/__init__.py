"""Exact top-k for sparse-attention indexers: reference.py (native scorer, presets), certificates.py (bounds), search.py."""
from tpc.indexer.reference import DSA, PRESETS, QSA, QSA_BF16, Preset, native_keys, native_scores  # noqa: F401
from tpc.indexer.search import IndexerIndex, synthetic  # noqa: F401
