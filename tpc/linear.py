"""
Exact top-k of linear scores x . w over the rows of a matrix: the common engine of three applications.

    output head               w = the LM head, x = a hidden state, k = 1 (greedy) or more
    speculative verification  the same, with the draft token as an extra seed (tpc/spec.py)
    retrieval                 w = stored embeddings, x = a query embedding (tpc/retrieval.py)

This is the plain PyTorch reference: it runs on the CPU and the GPU and is built to be checked, not to be fast. Its first pass
is an FP32 matmul, so its wall time says nothing about memory traffic. The measured quantity is how many rows still need a
native score. The Triton kernel in tpc/head/kernel.py is the fast implementation of the k = 1 case.
"""
from __future__ import annotations

import torch

from tpc import select
from tpc.arith import Arith, ieee, native_dot, unchanged, version
from tpc.bounds import linear_intervals
from tpc.quantize import quantize


class LinearIndex:
    """w [N, K] with its low-bit copy: the exact top-k of x @ w.T for queries x [M, K]."""

    @ieee
    def __init__(self, w: torch.Tensor, bits: int = 4, group: int = 128, bound_group: int | None = None, arith: Arith | None = None):
        self.w, self._seen = w, version(w)                            # kept, not copied: see `unchanged`
        self.n, self.k = w.shape
        self.arith = arith or Arith.for_dtype(w.dtype)
        self.proxy = quantize(w, bits, group, bound_group)
        self.hat = self.proxy.dequant()

    @property
    def native_bytes(self) -> int:
        return self.w.numel() * self.w.element_size()

    @ieee
    def native(self, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Native scores [M, C], rounded and ready to compare."""
        unchanged(self.w, self._seen, "the weights")
        return self.arith.round(native_dot(x, self.w if ids is None else self.w[ids], self.arith))

    @ieee
    def reference(self, x: torch.Tensor, k: int = 1) -> torch.Tensor:
        """The full native scan: ids [M, k], best first."""
        return select.reference(lambda m, ids: self.native(x[m:m + 1], ids)[0], len(x), self.n, k, device=self.w.device)

    @ieee
    def bounds(self, x: torch.Tensor):
        """(lo, hi, guess, ok): lo <= native <= hi after rounding, for every row and candidate."""
        unchanged(self.w, self._seen, "the weights")
        lo, hi, guess, ok = linear_intervals(x, self.proxy, self.hat, self.arith)
        return self.arith.round(lo), self.arith.round(hi), guess, ok

    @ieee
    def search(self, x: torch.Tensor, k: int = 1, method: str = "seeded", batch: int | None = None, extra: torch.Tensor | None = None,
               leaders: bool = True, ordered: bool = True) -> select.Selection:
        """Exact top-k ids with work counts. method="seeded" uses `extra` and `leaders` (select.seeded); method="interval" uses
        `batch` and `ordered` (select.interval)."""
        lo, hi, guess, ok = self.bounds(x)
        native = lambda m, ids: self.native(x[m:m + 1], ids)[0]                                   # noqa: E731
        if method == "seeded":
            return select.seeded(lo, hi, guess, native, k, extra=extra, leaders=leaders, ok=ok)
        if method == "interval":
            return select.interval(lo, hi, native, k, batch=batch, ok=ok, ordered=ordered)
        raise ValueError(f"unknown method {method!r}: use 'seeded' or 'interval'")
