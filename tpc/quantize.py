"""
The low-bit copy read by the first pass, and the numbers the bound needs about what the copy lost.

    codes    symmetric integers in [-top, top], top = 2^(bits-1) - 1
    scale    one FP16 scale per `group` values, best of a few clip ratios by squared error
    radius   ||w - w_hat||_2 per `bound_group` values, from the scales as stored, rounded up
    wnorm    ||w||_2 and hnorm = ||w_hat||_2 per row, rounded up: they size the floating-point slack

A poor copy makes the radius larger and the search slower. It cannot make the answer wrong, because the radius is measured
from the actual copy, not assumed.

Rows that cannot be certified are refused: NaN, infinity, or values too large for an FP16 scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from tpc.arith import ieee, round_up32

CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6)
UP = 1 + 2.0**-40                 # covers the FP64 rounding of a norm of up to a few thousand terms
TINY_SCALE = 2.0**-24             # the smallest FP16 number: a scale never rounds to zero, so all-zero groups stay exact


@dataclass
class Proxy:
    codes: torch.Tensor           # int8    [N, K]
    scale: torch.Tensor           # float16 [N, K // group]
    radius: torch.Tensor          # float32 [N, K // bound_group]
    wnorm: torch.Tensor           # float32 [N]
    hnorm: torch.Tensor           # float32 [N]
    bits: int
    group: int
    bound_group: int

    @ieee
    def dequant(self) -> torch.Tensor:
        """w_hat in FP32. Exact: an 11-bit scale times a code of at most 7 bits."""
        n, k = self.codes.shape
        return (self.codes.reshape(n, -1, self.group).float() * self.scale.float()[:, :, None]).reshape(n, k)

    @property
    def screen_bytes(self) -> int:
        """Bytes the first pass reads in a packed layout: codes at `bits` each, FP16 scales, one byte per radius, two norms."""
        n, k = self.codes.shape
        return n * k * self.bits // 8 + self.scale.numel() * 2 + self.radius.numel() + 2 * n


@ieee
def quantize(w: torch.Tensor, bits: int = 4, group: int = 128, bound_group: int | None = None, rows: int = 16384) -> Proxy:
    """w [N, K] -> its low-bit copy: `bits`-bit codes, one FP16 scale per `group` values, one error radius per `bound_group`
    values (default: the group). `rows` rows are converted at a time."""
    n, k = w.shape
    bound_group = bound_group or group
    if not 2 <= bits <= 8:
        raise ValueError(f"bits = {bits} must be between 2 and 8")
    if k % group or k % bound_group:
        raise ValueError(f"K = {k} must be a multiple of group = {group} and bound_group = {bound_group}")
    top = 2 ** (bits - 1) - 1
    qs, ss, rs, wn, hn = [], [], [], [], []
    for part in w.split(rows):                                        # keeps the FP64 temporaries small
        f = part.double().reshape(len(part), k // group, group)
        peak = f.abs().amax(-1, keepdim=True).clamp_min(1e-6)          # an all-zero group: any scale will do, its codes are 0
        best_q = best_s = best_e = None
        for clip in CLIPS:
            s = (peak * clip / top).to(torch.float16).double().clamp_min(TINY_SCALE)
            q = (f / s).round().clamp(-top, top)
            e = (q * s - f).square().sum(-1, keepdim=True)
            if best_q is None:
                best_q, best_s, best_e = q, s, e
            else:
                better = e < best_e
                best_q, best_s, best_e = torch.where(better, q, best_q), torch.where(better, s, best_s), torch.minimum(e, best_e)
        hat = (best_q * best_s).reshape(len(part), k)
        flat = f.reshape(len(part), k)
        qs.append(best_q.reshape(len(part), k).to(torch.int8))
        ss.append(best_s[..., 0].to(torch.float16))
        rs.append(round_up32((hat - flat).reshape(len(part), k // bound_group, bound_group).square().sum(-1).sqrt() * UP))
        wn.append(round_up32(flat.square().sum(-1).sqrt() * UP))
        hn.append(round_up32(hat.square().sum(-1).sqrt() * UP))
    p = Proxy(torch.cat(qs), torch.cat(ss), torch.cat(rs), torch.cat(wn), torch.cat(hn), bits, group, bound_group)
    if not (torch.isfinite(p.radius).all() and torch.isfinite(p.wnorm).all() and torch.isfinite(p.hnorm).all()):
        raise ValueError("values that are NaN, infinite or too large for an FP16 scale cannot be certified")
    return p
