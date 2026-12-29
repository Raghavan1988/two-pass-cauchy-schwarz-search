"""
tpc/bounds.py — PURPOSE
=======================
Certified intervals for linear scores. For a query x and a row w with low-bit copy w_hat, the native score f (tpc/arith.py)
and the screen score a = x . w_hat computed in FP32 satisfy

    |f - a| <=  sum_g ||x_g|| * ||w_g - w_hat_g||          Cauchy-Schwarz per group: what the copy lost
              + dot_error(K) * ||x|| * ||w||               the native tree sum against real arithmetic
              + 1.01 K u32  * ||x|| * ||w_hat||            the screen: an FP32 dot of K terms in ANY order (BLAS, FMA, blocked)
              + K * 2^-148                                 products that underflow

Every norm is rounded up, the sum is formed in FP64 and widened, and the two ends are moved outwards by one FP64 step. So
lo <= f <= hi holds for the numbers the machine computed, not only for the real-arithmetic formula.

The screen must run in IEEE FP32. TF32 drops bits the third term does not cover, so it is refused here.
"""
from __future__ import annotations

import torch

from tpc.arith import Arith
from tpc.quantize import UP, Proxy

SCREEN_UNIT = 2.0**-24


def outward(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inf = torch.full_like(hi, float("inf"))
    return torch.nextafter(lo, -inf), torch.nextafter(hi, inf)


def group_norms(x: torch.Tensor, bound_group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """||x_g|| per bound group [.., G] and ||x|| [..], in FP64, rounded up. x is FP32-representable, so its squares are exact."""
    x64 = x.double()
    g = x64.reshape(*x.shape[:-1], -1, bound_group).square().sum(-1)
    return g.sqrt() * UP, g.sum(-1).sqrt() * UP


def linear_intervals(x: torch.Tensor, proxy: Proxy, hat: torch.Tensor, arith: Arith):
    """
    x [M, K], hat = proxy.dequant(). Returns (lo, hi, guess, ok):
      lo, hi  FP64 [M, N]  enclose the native score of every row, before rounding to `out`
      guess   FP64 [M, N]  the screen score
      ok      bool [M]     False where the row cannot be certified (non-finite, or near overflow): use the full native scan
    """
    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("the screen needs IEEE FP32: set torch.backends.cuda.matmul.allow_tf32 = False")
    if not arith.accepts(x.dtype):
        raise ValueError(f"queries in {x.dtype} do not fit the native arithmetic {arith}")
    k = x.shape[1]
    a = (x.float() @ hat.t()).double()
    xg, xn = group_norms(x, proxy.bound_group)
    slack = arith.dot_error(k) * proxy.wnorm.double() + 1.01 * k * SCREEN_UNIT * proxy.hnorm.double()
    rho = (xg @ proxy.radius.double().t() + xn[:, None] * slack[None, :]) * (1 + 2.0**-30) + k * 2.0**-148
    lo, hi = outward(a - rho, a + rho)
    ok = torch.isfinite(lo).all(1) & torch.isfinite(hi).all(1) & (xn * proxy.wnorm.max().double() < arith.huge)
    return lo, hi, a, ok
