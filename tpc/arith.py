"""
The pinned native arithmetic. Every exactness claim in this package means "the same ids as this scorer with this tie rule",
never "the same as any other implementation of the same formula".

    native score   products that are exact in `acc`, added in a fixed pairwise tree, then rounded to `out`
    tie rule       higher score first, then lower id

The tree makes a score depend only on its own row. A full scan and a re-score of three survivors give the same bits, on the
CPU and on the GPU, at any batch size. A BLAS matmul does not promise that, and a top-k certificate needs it: the second pass
must reproduce the reference bit for bit.

    bf16 or fp16 inputs   acc = FP32 (products of two 11-bit significands are exact), out = the input dtype, as an LM head does
    fp32 inputs           acc = FP64 (products of two 24-bit significands are exact), out = FP32
"""
from __future__ import annotations

import functools

import math
from dataclasses import dataclass

import torch

SHORT = (torch.bfloat16, torch.float16)


def version(t: torch.Tensor | None):
    """The in-place edit counter of a tensor (None where torch keeps none: no tensor, or an inference tensor)."""
    try:
        return None if t is None else t._version
    except RuntimeError:
        return None


def unchanged(t: torch.Tensor | None, seen, what: str) -> None:
    """An index keeps the caller's native values next to a low-bit copy made once. If the values were edited in place since,
    the copy and its error norms describe other numbers and no bound holds: refuse instead of searching."""
    if seen is not None and version(t) != seen:
        raise RuntimeError(f"{what} changed in place after the index was built: its low-bit copy is stale. Build a new index")


def ieee(fn):
    """
    Runs fn with autocast off, on the CPU and on CUDA. Every bound in this package is derived for IEEE FP32 and FP64 arithmetic.
    Inside `torch.autocast` a matrix product of FP32 tensors runs in BF16 or FP16 and returns a value that is off by up to 2^-9 of
    itself, while the bound allows for an FP32 rounding: the interval then misses the native score and the search can drop the
    winner. The decorator is on every function that builds a low-bit copy, a bound or a native score, so a caller's autocast
    region cannot reach that arithmetic.
    """
    @functools.wraps(fn)
    def run(*args, **kw):
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            return fn(*args, **kw)
    return run


@dataclass(frozen=True)
class Arith:
    acc: torch.dtype
    out: torch.dtype

    @classmethod
    def for_dtype(cls, dtype: torch.dtype) -> "Arith":
        if dtype in SHORT:
            return cls(torch.float32, dtype)
        if dtype == torch.float32:
            return cls(torch.float64, torch.float32)
        raise ValueError(f"no native arithmetic defined for {dtype}; use bf16, fp16 or fp32")

    @property
    def unit(self) -> float:
        """Unit roundoff of `acc`."""
        return 2.0**-24 if self.acc == torch.float32 else 2.0**-53

    @property
    def huge(self) -> float:
        """Rows whose products could come near overflow in `acc` are not certified: they take the full native scan."""
        return 2.0**100 if self.acc == torch.float32 else 2.0**900

    @property
    def cmp(self) -> torch.dtype:
        """A dtype that holds every `out` value exactly, for comparisons."""
        return torch.float64 if self.out == torch.float64 else torch.float32

    def accepts(self, dtype: torch.dtype) -> bool:
        return dtype in SHORT if self.acc == torch.float32 else dtype in (*SHORT, torch.float32)

    def round(self, v: torch.Tensor) -> torch.Tensor:
        """
        acc or FP64 value -> `out` -> `cmp`. Every step rounds to nearest, so the map never reverses an order: a bound that
        encloses a score before rounding still encloses it after.
        """
        if self.out == torch.float64:
            return v.double()
        return v.float().to(self.out).to(self.cmp)

    def dot_error(self, k: int) -> float:
        """|native - real| <= dot_error(K) * ||x|| * ||w|| before rounding: a pairwise tree of depth ceil(log2 K)."""
        return (math.ceil(math.log2(max(k, 2))) + 1) * self.unit


@ieee
def tree_sum(v: torch.Tensor) -> torch.Tensor:
    """Sum over the last axis in a fixed pairwise tree. Padding with zeros is exact."""
    n = v.shape[-1]
    p = 1 << max(n - 1, 0).bit_length()
    if p != n:
        v = torch.nn.functional.pad(v, (0, p - n))
    while v.shape[-1] > 1:
        v = v[..., 0::2] + v[..., 1::2]
    return v[..., 0]


@ieee
def native_dot(x: torch.Tensor, w: torch.Tensor, arith: Arith, budget: int = 1 << 25) -> torch.Tensor:
    """x [M, K], w [R, K] -> [M, R] in `acc`, before rounding. `budget` caps the elements held at once."""
    if not (arith.accepts(x.dtype) and arith.accepts(w.dtype)):
        raise ValueError(f"{x.dtype} x {w.dtype} products are not exact in {arith.acc}")
    m, k = x.shape
    xa = x.to(arith.acc)
    out = torch.empty(m, len(w), dtype=arith.acc, device=w.device)
    step = max(1, budget // max(1, m * k))
    for i in range(0, len(w), step):
        out[:, i:i + step] = tree_sum(xa[:, None, :] * w[i:i + step].to(arith.acc)[None, :, :])
    return out


def rank(r: torch.Tensor, k: int) -> torch.Tensor:
    """
    Positions of the k best entries of r [C], best first: higher value, then lower position. Callers pass candidates in
    ascending id order, which makes this the tie rule. NaN ranks as -inf, so rows with undefined scores still get a fixed answer.
    """
    r = torch.where(torch.isnan(r), torch.full_like(r, float("-inf")), r)
    return torch.sort(r, descending=True, stable=True).indices[:k]


@ieee
def round_up32(v: torch.Tensor) -> torch.Tensor:
    """FP64 -> FP32, never below the input. Stored norms must not understate an error."""
    r = v.float()
    return torch.where(r.double() < v, torch.nextafter(r, torch.full_like(r, float("inf"))), r)
