"""
Exact top-k of linear scores x . w with a first pass in turned axes, the coordinates V^T x in a basis V fitted to data (usually
a rotation, hence the module name), and its own number of bits for each group of turned dimensions.

Why turn: the bound of tpc/bounds.py is a sum over groups of ||x_g|| * ||error_g||. In the axes a model happens to use, a query
is spread over all groups alike, so every group needs the same precision. In axes fitted to the queries (their principal
directions) a few groups carry most of each query. Those get more bits, the rest get few or none, and the average drops.

The certificate does not assume that the matrix V is a rotation, orthogonal, or even invertible. For any K x K matrix V and
any vector u, in real arithmetic

    x . w  =  (V^T x) . u  +  x . (w - V u)

With z = V^T x, u_hat the low-bit copy of u, and z~ the FP32 numbers the screen really uses for z:

    x . w  =  z~ . u_hat                     the screen
            + z~ . (u - u_hat)               what the copy lost      |.| <= sum_g ||z~_g|| * ||u_g - u_hat_g||   (Cauchy-Schwarz per group)
            + (z - z~) . u                   turning x in floating point  |.| <= ||z - z~|| * ||u||
            + x . (w - V u)                  V u is not exactly w         |.| <= ||x|| * ||w - V u||

u is defined as the FP64 numbers stored at build time (the computed w V), so nothing is assumed about how well they were
computed: whatever V u misses of w is measured in the last term, with the rounding of that measurement added. A poor V, a
poor u or a poor bit plan makes the interval wider and the search slower. None of them can make the answer wrong.

On top come the terms of tpc/bounds.py: the native tree sum against real arithmetic, the FP32 screen dot in any order, and
underflow. Every norm is rounded up, the sum is widened and the ends are moved outwards, as there.

The native scorer and the second pass are untouched: survivors are scored with the original x and w by tpc/arith.py. So the
result is the same ids as the full native scan, like tpc/linear.py, whatever the axes.

    principal_axes(fit)            V from calibration queries: eigenvectors of their uncentred second moment, most energy first.
                                   `block` = N fits inside blocks of N neighbouring dimensions (block-diagonal V, cheaper to apply)
    plan_bits(...)                 bits per group for a given average, by expected share of the bound
    RotatedIndex(w, v, bits, group)   .search(x, k) like LinearIndex; .alive(x) for work studies

Nothing here may be fitted on the queries that are later searched in a study: fit on other ones.
"""
from __future__ import annotations

import torch

from tpc import select
from tpc.arith import Arith, ieee, native_dot, round_up32, unchanged, version
from tpc.bounds import SCREEN_UNIT, group_norms, outward
from tpc.quantize import UP, quantize

LEVELS = (0, 2, 3, 4, 5, 6, 7, 8)                                   # bits a group may get; 0 = not stored: its whole length is the error
U64 = 2.0**-53
MAX_K = 4096                                                        # 1.01 K u64 and the (1 + 2^-40) allowances below are sized for this


@ieee
def principal_axes(fit: torch.Tensor, block: int | None = None) -> torch.Tensor:
    """K x K in FP64; column j is the j-th new axis. Not centred: the bound depends on the length of x, not on its spread."""
    f = fit.double()
    k = f.shape[1]
    if block is None:
        return torch.linalg.eigh(f.T @ f)[1].flip(1)
    if k % block:
        raise ValueError(f"block = {block} does not divide K = {k}")
    v = torch.zeros(k, k, dtype=torch.float64, device=f.device)
    for i in range(0, k, block):
        part = f[:, i:i + block]
        v[i:i + block, i:i + block] = torch.linalg.eigh(part.T @ part)[1].flip(1)
    return v


def _error(bits: int) -> float:
    """Rough rounding error of tpc/quantize.py as a share of a group's length. Used only to hand out bits, never in a bound."""
    return 1.0 if bits == 0 else 0.65 if bits == 2 else 0.78 / (2 ** (bits - 1) - 1)


def allocate(weight: list[float], total: int, levels: tuple[int, ...] = LEVELS) -> list[int]:
    """Greedy: the next bits go to the group whose expected share of the bound falls most per bit spent. At most `total` bits."""
    level = [0] * len(weight)
    while True:
        best, gain = None, 0.0
        used = sum(levels[i] for i in level)
        for g, i in enumerate(level):
            if i + 1 < len(levels) and used + levels[i + 1] - levels[i] <= total:
                v = weight[g] * (_error(levels[i]) - _error(levels[i + 1])) / (levels[i + 1] - levels[i])
                if v > gain:
                    best, gain = g, v
        if best is None:
            return [levels[i] for i in level]
        level[best] += 1


@ieee
def plan_bits(fit: torch.Tensor, w: torch.Tensor, v: torch.Tensor | None, group: int, average: float, floor: int = 0,
              sample: int = 16384) -> list[int]:
    """
    Bits per group of turned dimensions with `average` bits per value. A group's weight is the mean length of the calibration
    queries in it times the RMS of the rows in it. `floor` > 0 gives every group at least that many bits.
    """
    k = w.shape[1]
    ng = k // group
    rows = w[torch.linspace(0, len(w) - 1, min(sample, len(w))).long()].double()
    f, u = (fit.double(), rows) if v is None else (fit.double() @ v.to(fit.device), rows @ v.to(rows.device))
    weight = (f.reshape(len(f), ng, group).norm(dim=2).mean(0).cpu() * u.reshape(len(u), ng, group).square().mean((0, 2)).sqrt().cpu()).tolist()
    return allocate(weight, int(round(average * ng)), tuple(b for b in LEVELS if b >= floor))


class RotatedIndex:
    @ieee
    def __init__(self, w: torch.Tensor, v: torch.Tensor | None = None, bits: int | list[int] = 4, group: int = 64, arith: Arith | None = None,
                 rows: int = 16384):
        self.w, self._seen = w, version(w)                            # kept, not copied: see tpc.arith.unchanged
        self.n, self.k = n, k = w.shape
        self.arith = arith or Arith.for_dtype(w.dtype)
        if k % group or k > MAX_K:
            raise ValueError(f"K = {k} must be a multiple of group = {group} and at most {MAX_K}")
        ng = k // group
        self.group, self.bits = group, [bits] * ng if isinstance(bits, int) else [int(b) for b in bits]
        if len(self.bits) != ng or any(b not in LEVELS for b in self.bits):
            raise ValueError(f"bits must name one of {LEVELS} for each of the {ng} groups")
        self.v = (torch.eye(k, dtype=torch.float64) if v is None else v.double()).to(w.device)
        if tuple(self.v.shape) != (k, k) or not bool(torch.isfinite(self.v).all()):
            raise ValueError("V must be a finite K x K matrix")
        self.absv = self.v.abs()
        hats, rads, un, hn, wn, rn = [], [], [], [], [], []
        for part in w.split(rows):                                    # keeps the FP64 temporaries small
            w64 = part.double()
            u = w64 @ self.v                                          # u is defined as these FP64 numbers; its quality is measured next
            res = (w64 - u @ self.v.T).abs()                          # computed w - V u ...
            res = res + 1.01 * (k + 1) * U64 * (w64.abs() + (u.abs() @ self.absv.T) * (1 + 2.0**-40))     # ... plus what computing it lost
            hat, rad = torch.zeros(len(part), k, device=w.device), torch.empty(len(part), ng, dtype=torch.float64, device=w.device)
            for b in sorted(set(self.bits)):                          # one call to the quantiser per number of bits
                gs = [g for g, x in enumerate(self.bits) if x == b]
                cols = torch.cat([torch.arange(g * group, (g + 1) * group) for g in gs]).to(w.device)
                idx = torch.tensor(gs, device=w.device)
                if b == 0:
                    rad[:, idx] = u[:, cols].reshape(len(part), len(gs), group).square().sum(-1).sqrt() * UP
                else:
                    p = quantize(u[:, cols].contiguous(), b, group, rows=rows)
                    hat[:, cols], rad[:, idx] = p.dequant(), p.radius.double()
            hats.append(hat)
            rads.append(round_up32(rad))
            un.append(round_up32(u.square().sum(-1).sqrt() * UP))
            hn.append(round_up32(hat.double().square().sum(-1).sqrt() * UP))
            wn.append(round_up32(w64.square().sum(-1).sqrt() * UP))
            rn.append(round_up32(res.square().sum(-1).sqrt() * UP))
        self.hat, self.radius = torch.cat(hats), torch.cat(rads)
        self.unorm, self.hnorm, self.wnorm, self.resid = torch.cat(un), torch.cat(hn), torch.cat(wn), torch.cat(rn)
        for name in ("radius", "unorm", "hnorm", "wnorm", "resid"):
            if not bool(torch.isfinite(getattr(self, name)).all()):
                raise ValueError("values that are NaN, infinite or too large cannot be certified")

    @property
    def native_bytes(self) -> int:
        return self.w.numel() * self.w.element_size()

    @property
    def row_bytes(self) -> int:
        """First-pass bytes per row in a packed layout: codes, an FP16 scale per stored group, a byte per radius, three FP32 slacks
        (12 bytes; tpc/quantize.py and tpc/indexer/turned.py count their per-row norms as one byte each)."""
        return sum(b * self.group // 8 + (2 if b else 0) + 1 for b in self.bits) + 12

    @property
    def rotation_bytes(self) -> int:
        """Read once per batch, not once per row."""
        return self.k * self.k * 8

    @ieee
    def native(self, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Native scores [M, C] in the original axes, rounded and ready to compare: the same scorer as tpc/linear.py."""
        unchanged(self.w, self._seen, "the weights")
        return self.arith.round(native_dot(x, self.w if ids is None else self.w[ids], self.arith))

    @ieee
    def reference(self, x: torch.Tensor, k: int = 1) -> torch.Tensor:
        return select.reference(lambda m, ids: self.native(x[m:m + 1], ids)[0], len(x), self.n, k, device=self.w.device)

    @ieee
    def turned(self, x: torch.Tensor):
        """z~ [M, K] in FP32, the query the screen uses, and an upper bound [M] on ||V^T x - z~||."""
        x64 = x.double()
        z64 = x64 @ self.v
        zt = z64.float()
        dz = (1.01 * self.k * U64 * (1 + 2.0**-40)) * (x64.abs() @ self.absv) + 2.0**-24 * (1 + 2.0**-22) * zt.double().abs() + 2.0**-149
        return zt, dz.square().sum(-1).sqrt() * UP

    @ieee
    def intervals(self, x: torch.Tensor):
        """(lo, hi, guess, ok) in FP64, before rounding to `out`: lo <= native <= hi for every certified row and candidate."""
        if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("the screen needs IEEE FP32: set torch.backends.cuda.matmul.allow_tf32 = False")
        if not self.arith.accepts(x.dtype):
            raise ValueError(f"queries in {x.dtype} do not fit the native arithmetic {self.arith}")
        unchanged(self.w, self._seen, "the weights")
        k = self.k
        zt, dz = self.turned(x)
        a = (zt @ self.hat.t()).double()
        zg, zn = group_norms(zt, self.group)
        _, xn = group_norms(x, self.group)
        per_x = self.arith.dot_error(k) * self.wnorm.double() + self.resid.double()
        rho = (zg @ self.radius.double().t() + xn[:, None] * per_x[None, :] + dz[:, None] * self.unorm.double()[None, :]
               + zn[:, None] * (1.01 * k * SCREEN_UNIT * self.hnorm.double())[None, :]) * (1 + 2.0**-30) + k * 2.0**-148
        lo, hi = outward(a - rho, a + rho)
        ok = torch.isfinite(lo).all(1) & torch.isfinite(hi).all(1) & (xn * self.wnorm.max().double() < self.arith.huge)
        return lo, hi, a, ok

    @ieee
    def bounds(self, x: torch.Tensor):
        lo, hi, guess, ok = self.intervals(x)
        return self.arith.round(lo), self.arith.round(hi), guess, ok

    @ieee
    def search(self, x: torch.Tensor, k: int = 1, method: str = "seeded", batch: int | None = None, ordered: bool = True) -> select.Selection:
        lo, hi, guess, ok = self.bounds(x)
        native = lambda m, ids: self.native(x[m:m + 1], ids)[0]                                   # noqa: E731
        if method == "seeded":
            return select.seeded(lo, hi, guess, native, k, ok=ok)
        if method == "interval":
            return select.interval(lo, hi, native, k, batch=batch, ok=ok, ordered=ordered)
        raise ValueError(f"unknown method {method!r}: use 'seeded' or 'interval'")

    @ieee
    def alive(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        For work studies of top-1: (mask [M, N] of the rows the seeded rule would score natively, certified [M]). The floor is
        the native score of the screen's leader, as in select.seeded with k = 1. An uncertified row keeps every candidate.
        """
        lo, hi, guess, ok = self.bounds(x)
        lead = guess.nan_to_num(nan=float("-inf")).argmax(1)
        floor = torch.stack([self.native(x[m:m + 1], lead[m:m + 1])[0, 0] for m in range(len(x))])
        mask = ~(hi < floor[:, None])
        mask[torch.arange(len(x), device=mask.device), lead] = True
        mask[~ok] = True
        return mask, ok
