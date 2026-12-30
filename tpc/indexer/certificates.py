"""
tpc/indexer/certificates.py — PURPOSE
=====================================
Certified intervals for indexer scores  t = sum_h w_h relu(x_h),  x_h = q_h . k,  when only a low-bit copy k_hat is read.

With e = k - k_hat, the screen dot a_h (FP32) and  rho_h >= sum_g ||q_hg|| ||e_g|| + screen rounding,  every x_h lies in
[a_h - rho_h, a_h + rho_h]. Three bounds follow. All are safe; they differ in width and cost.

  independent    Each head at its own worst case. Positive weights take relu(a_h + rho_h) for the upper end and
                 relu(a_h - rho_h) for the lower; negative weights the other way round. Any number of heads, any signs.

  joint_subsets  The heads share ONE error vector e. For w >= 0,  sum_h w_h relu(x_h) = max over head subsets S of
                 sum_{h in S} w_h x_h, and  sum_{h in S} w_h (q_h . e) = q_S . e  with q_S = sum_{h in S} w_h q_h, so
                     upper = max_S (a_S + rho_S)      lower = max_S (a_S - rho_S)      rho_S = sum_g ||q_Sg|| ||e_g||
                 Since ||q_S|| <= sum_{h in S} ||w_h q_h||, this is never wider than `independent`. 2^H subsets: few heads only.

  joint_active   For many heads or signed weights. A head with a_h >= rho_h is surely active: its relu is the identity, so
                 the surely-active heads A move the score by exactly q_A . e and are bounded together through ||q_A||, where
                 opposite signs cancel. A head with a_h <= -rho_h is surely off and contributes nothing. The rest are bounded
                 one by one. ||q_Ag||^2 = 1_A' G_g 1_A with the Gram matrix G_g of the weighted heads: H^2 work per key.

These are the generic certificate ideas of exact top-k search applied to this score. Joint residual bounds across query
heads and activation-aware aggregation are reported in earlier work on certified indexing (docs/PRIOR_ART.md); nothing
here is claimed as new.

Everything is formed in FP64 from norms that were rounded up, then widened by far more than FP64 can round away, and moved
outwards by one step at the end (`finish`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from tpc.bounds import SCREEN_UNIT, group_norms, outward
from tpc.indexer.reference import native_error
from tpc.quantize import UP, Proxy

MAX_SUBSET_HEADS = 8
WIDEN = 2.0**-40


@dataclass
class Screen:
    a: torch.Tensor               # f64 [M, H, C]  screen dots q_h . k_hat, computed in FP32
    rho: torch.Tensor             # f64 [M, H, C]  |q_h . k - a| <= rho
    eps: torch.Tensor             # f64 [M, H, C]  the rounding part of rho
    w: torch.Tensor               # f64 [M, H]
    q: torch.Tensor               # f64 [M, H, d]
    qg: torch.Tensor              # f64 [M, H, G]  ||q_hg||, rounded up
    radius: torch.Tensor          # f64 [C, G]
    slack: torch.Tensor           # f64 [M, C]     rounding of the native score, before the gain
    gain: torch.Tensor | None     # f64 [C]
    bound_group: int
    _gram: torch.Tensor | None = None

    def take(self, m: int, c: torch.Tensor) -> "Screen":
        """Row m, candidates c: the tighter bounds are evaluated only where the cheap one left a candidate undecided."""
        return replace(self, a=self.a[m:m + 1, :, c], rho=self.rho[m:m + 1, :, c], eps=self.eps[m:m + 1, :, c], w=self.w[m:m + 1],
                       q=self.q[m:m + 1], qg=self.qg[m:m + 1], radius=self.radius[c], slack=self.slack[m:m + 1, c],
                       gain=None if self.gain is None else self.gain[c], _gram=None if self._gram is None else self._gram[m:m + 1])

    def guess(self) -> torch.Tensor:
        g = (self.w[..., None] * self.a.clamp_min(0)).sum(1)
        return g if self.gain is None else g * self.gain

    def gram(self) -> torch.Tensor:
        """[M, G, H, H]: inner products of the weighted heads within each bound group."""
        if self._gram is None:
            m, h, d = self.q.shape
            qw = (self.q * self.w[..., None]).reshape(m, h, d // self.bound_group, self.bound_group)
            self._gram = torch.einsum("mhgd,mjgd->mghj", qw, qw)
        return self._gram


def screen(q: torch.Tensor, w: torch.Tensor, proxy: Proxy, hat: torch.Tensor, gain: torch.Tensor | None = None) -> Screen:
    """q [M, H, d] and w [M, H] FP32-representable; hat = proxy.dequant()."""
    if q.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("the screen needs IEEE FP32: set torch.backends.cuda.matmul.allow_tf32 = False")
    m, h, d = q.shape
    a = (q.float().reshape(m * h, d) @ hat.t()).reshape(m, h, -1).double()
    qg, qn = group_norms(q, proxy.bound_group)
    radius = proxy.radius.double()
    # eps: the FP32 screen dot in any order, and its products that underflow. The joint bounds sum eps over heads, so the
    # underflow allowance has to be inside it (until 2026-12-29 it was added to rho only, which the joint bounds do not read).
    eps = 1.01 * d * SCREEN_UNIT * qn[..., None] * proxy.hnorm.double()[None, None, :] + d * 2.0**-148
    rho = (qg @ radius.t() + eps) * (1 + 2.0**-30)
    slack = native_error(d, h) * (w.double().abs() * qn).sum(1)[:, None] * proxy.wnorm.double()[None, :]
    return Screen(a, rho, eps, w.double(), q.double(), qg, radius, slack, None if gain is None else gain.double(), proxy.bound_group)


def independent(s: Screen) -> tuple[torch.Tensor, torch.Tensor]:
    lo_d, hi_d = (s.a - s.rho).clamp_min(0), (s.a + s.rho).clamp_min(0)
    wp, wn = s.w.clamp_min(0)[..., None], s.w.clamp_max(0)[..., None]
    return (wp * lo_d + wn * hi_d).sum(1), (wp * hi_d + wn * lo_d).sum(1)


def subsets(h: int, device) -> torch.Tensor:
    """[2^H, H] of 0/1: every subset of the heads, the empty one first."""
    return ((torch.arange(1 << h, device=device)[:, None] >> torch.arange(h, device=device)[None, :]) & 1).double()


def joint_subsets(s: Screen) -> tuple[torch.Tensor, torch.Tensor]:
    h = s.a.shape[1]
    if h > MAX_SUBSET_HEADS or bool((s.w < 0).any()):
        raise ValueError(f"joint_subsets needs at most {MAX_SUBSET_HEADS} heads and non-negative weights; use joint_active")
    sub = subsets(h, s.a.device)
    a_s = torch.einsum("sh,mhc->msc", sub, s.a * s.w[..., None])
    q_s = torch.einsum("sh,mhd->msd", sub, s.q * s.w[..., None])
    # q_S is summed in FP64: add what that sum can have lost before using its norm as a bound
    qsg = group_norms(q_s, s.bound_group)[0] + WIDEN * torch.einsum("sh,mhg->msg", sub, s.w[..., None] * s.qg)
    rho_s = qsg @ s.radius.t() + torch.einsum("sh,mhc->msc", sub, s.w[..., None] * s.eps)
    return (a_s - rho_s).amax(1), (a_s + rho_s).amax(1)


def joint_active(s: Screen) -> tuple[torch.Tensor, torch.Tensor]:
    act, unc = s.a >= s.rho, s.a.abs() < s.rho
    on = act.double()
    gram = s.gram()
    tri = torch.einsum("mhc,mgh->mgc", on, gram.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt() * UP)      # sum of norms: always valid
    quad = torch.einsum("mhc,mghj,mjc->mgc", on, gram, on)
    lost = max(WIDEN, on.shape[1] ** 2 * 2.0**-50)                    # H^2 terms of at most tri^2 each, summed in FP64
    norm = torch.minimum((quad.clamp_min(0) + lost * tri.square()).sqrt() * UP, tri)
    joint = torch.einsum("mgc,cg->mc", norm, s.radius) + (on * s.w.abs()[..., None] * s.eps).sum(1)
    r = s.a.clamp_min(0)
    wp, wn = s.w.clamp_min(0)[..., None], (-s.w).clamp_min(0)[..., None]
    grow = s.a + s.rho - r                                            # how far an uncertain head's relu can rise; it can fall by r
    base = (s.w[..., None] * r).sum(1)
    return base - joint - (unc * (wp * r + wn * grow)).sum(1), base + joint + (unc * (wp * grow + wn * r)).sum(1)


def finish(s: Screen, lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Add the rounding allowances and the gain. lo <= native score <= hi, before rounding to FP32."""
    mag = (s.w.abs()[..., None] * (s.a.abs() + s.rho)).sum(1)
    lo, hi = lo - WIDEN * mag - s.slack, hi + WIDEN * mag + s.slack
    if s.gain is not None:
        lo, hi = lo * s.gain, hi * s.gain
    return outward(lo, hi)


BOUNDS = {"independent": independent, "subsets": joint_subsets, "active": joint_active}


def pick(bound: str, s: Screen) -> str:
    """'joint' means the tightest joint bound these queries allow."""
    if bound != "joint":
        return bound
    return "subsets" if s.a.shape[1] <= MAX_SUBSET_HEADS and not bool((s.w < 0).any()) else "active"
