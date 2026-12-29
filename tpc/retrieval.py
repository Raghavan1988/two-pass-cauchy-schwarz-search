"""
tpc/retrieval.py — PURPOSE
==========================
Exact maximum-inner-product search over stored embeddings: the same two passes, outside language models.

    index = build(corpus)                 corpus [N, d], FP32 or BF16
    index.search(queries, k)              the exact top-k of queries @ corpus.T, with counts of native scores needed
    index.reference(queries, k)           the full native scan it must equal

Here the scan can be most of the job, where an output head is a small part of a decode step. Whether it pays depends on the
data: when a query's best matches stand clear of the rest, almost every row is ruled out; when scores crowd together, most rows
must be re-scored. `synthetic()` has a knob for exactly that, and its results say nothing about any real corpus.

Screening compressed vectors and re-checking survivors is long-established in exact search (docs/PRIOR_ART.md).
"""
from __future__ import annotations

import torch

from tpc.linear import LinearIndex


def build(corpus: torch.Tensor, bits: int = 4, group: int = 64, bound_group: int | None = None) -> LinearIndex:
    return LinearIndex(corpus, bits=bits, group=group, bound_group=bound_group)


def synthetic(n: int, d: int, m: int, seed: int = 0, neighbours: int = 10, closeness: float = 0.8, device: str = "cpu"):
    """
    Unit vectors: a corpus of random directions, and m queries that each have `neighbours` planted matches at cosine about
    `closeness`. closeness = 0 leaves purely random data, where nothing stands out.
    """
    g = torch.Generator().manual_seed(seed)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)                                            # noqa: E731
    corpus = unit(torch.randn(n, d, generator=g))
    q = unit(torch.randn(m, d, generator=g))
    if closeness > 0 and neighbours > 0:
        rows = torch.randperm(n, generator=g)[: m * neighbours].reshape(m, neighbours)
        noise = unit(torch.randn(m, neighbours, d, generator=g))
        spread = torch.linspace(1.0, 0.75, neighbours)[None, :, None] * closeness           # matches at graded distances
        corpus[rows] = unit(spread * q[:, None, :] + (1 - spread**2).sqrt() * noise)
    return corpus.to(device), q.to(device)
