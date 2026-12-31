"""
Greedy speculative decoding, verification step. A draft proposes n tokens; the target model runs once over them and accepts
draft token i only if it equals the target's own argmax at position i. The first rejected position is replaced by the
target's argmax, and one bonus token follows a fully accepted draft. So the target's output head is asked for n + 1 argmaxes
in one step, and only those matter: exactly the two-pass search at batch n + 1.

What the draft adds is a free seed. Scoring the draft token natively gives a floor before any leader is known:
    draft right (the usual case)   the floor is the true maximum, so the bound rules out the most it can
    draft wrong                    the floor is merely lower; more rows are re-scored and the answer is still exact
`leaders=False` uses the draft as the only seed, which is what a kernel that skips its leader search would do.

Measured on captured hidden states, the draft seed saves nothing: the first pass already finds the right leader, and a wrong
draft as the only seed leaves far more rows to re-score (docs/RESULTS.md, "Speculative decoding").

The rows of one step share a single sweep over the low-bit weights, so verifying n + 1 positions costs far less than n + 1
separate head calls. That is a property of the head kernel (tpc/head/kernel.py), measured by tpc/bench/spec.py.

Sampling-based verification (accepting by probability ratio) needs full distributions and is not covered.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from tpc.arith import ieee

from tpc.linear import LinearIndex
from tpc.select import Selection


@dataclass
class Verification:
    target: torch.Tensor          # int64 [M]  the target model's argmax at each position
    accept: torch.Tensor          # bool  [M]  the draft token equals it
    n_accepted: int               # length of the accepted prefix: positions after the first rejection are discarded
    stats: Selection | None = None


def accepted_prefix(target: torch.Tensor, draft: torch.Tensor) -> Verification:
    """target [M] from any exact head, draft [M] with -1 where no token was proposed (the bonus row)."""
    accept = (target == draft) & (draft >= 0)
    proposed = accept[draft >= 0]
    wrong = (~proposed).nonzero()
    return Verification(target, accept, int(wrong[0]) if len(wrong) else len(proposed))


@ieee
def verify(index: LinearIndex, x: torch.Tensor, draft: torch.Tensor, leaders: bool = True) -> Verification:
    """x [M, K]: the target's hidden states of one verification step, in order. Exact for every row, right or wrong draft."""
    sel = index.search(x, 1, method="seeded", extra=draft[:, None], leaders=leaders)
    out = accepted_prefix(sel.ids[:, 0], draft)
    out.stats = sel
    return out
