"""
Exact top-k from certified intervals. Both strategies return the ids the full native scan would return under the tie rule
(higher score, then lower id), and count how many native scores they needed.

    seeded     Score the k leaders of the first pass (the "screen") natively. The k-th of those scores is a floor no winner
               can be below. Rule out every candidate whose upper end is under the floor; score the rest natively. (The
               output head's method, for any k.)
    interval   tau_L = k-th largest lower end, tau_U = (k+1)-th largest upper end.
                 hi < tau_L   k others are surely better: out
                 lo > tau_U   at most k-1 others can reach it: in, without a native score
                 otherwise    undecided: score natively, closest to the boundary first if `batch` is set, and classify again
               (After Fagin, Lotem and Naor, PODS 2001: bounds can settle membership before scores are known.)

Both comparisons are strict, so a tie is never settled by a bound: tied candidates are scored and the lower id wins.

Inputs are per query row: lo, hi [M, N] already rounded like a native score (Arith.round), guess [M, N] to pick seeds, and
native(m, ids) -> the native scores of those ids for row m. Optional:
    tighten(m, ids) -> (lo, hi)   a costlier bound, applied only to candidates the first one left undecided
    valid [M, N]                  candidates a row may select; a row with fewer than k valid ones returns them all, -1 padded
    ok [M]                        False sends the row to the full native scan (counted in `fallback`)

A row is certified only if `ok` says so and every lo and hi of its valid candidates is a finite number: a bound that overflowed
or is NaN certifies nothing, and such a row takes the full native scan. Masked candidates are excluded by id, at every step
(seeds, survivors, accepted and rejected sets), never by a sentinel score that a valid candidate could tie.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from tpc.arith import ieee, rank


@dataclass
class Selection:
    ids: torch.Tensor             # int64 [M, k]  -1 pads rows with fewer than k valid candidates
    n_exact: torch.Tensor         # int64 [M]     native scores computed
    n_reject: torch.Tensor        # int64 [M]     valid candidates ruled out by a bound, without a native score
    n_accept: torch.Tensor        # int64 [M]     winners certified without a native score (interval only). Counted before the
                                  #               ordering of ordered=True, which then scores them: n_exact includes those reads
    n_tight: torch.Tensor         # int64 [M]     candidates the tighter bound was evaluated on
    fallback: torch.Tensor        # bool  [M]     row took the full native scan

    @classmethod
    def empty(cls, m: int, k: int, device) -> "Selection":
        z = lambda: torch.zeros(m, dtype=torch.int64, device=device)                             # noqa: E731
        return cls(torch.full((m, k), -1, dtype=torch.int64, device=device), z(), z(), z(), z(), torch.zeros(m, dtype=torch.bool, device=device))


def _rows(lo, hi, k, valid, ok):
    """Per row: (m, ids of valid candidates or None for all, k capped at their number, their number, certified?)."""
    m_rows, n = lo.shape
    for m in range(m_rows):
        ids = None if valid is None else valid[m].nonzero()[:, 0]
        nv = n if ids is None else len(ids)
        l, h = (lo[m], hi[m]) if ids is None else (lo[m][ids], hi[m][ids])
        finite = bool(torch.isfinite(l).all() and torch.isfinite(h).all())
        yield m, ids, min(k, nv), nv, finite and (True if ok is None else bool(ok[m]))


def _scan(out: Selection, m, ids, kk, nv, native, n, fallback, ordered=True):
    """The full native scan of one row."""
    ids = torch.arange(n, device=out.ids.device) if ids is None else ids
    win = ids[rank(native(m, ids), kk)]
    out.ids[m, :kk] = win if ordered else win.sort().values
    out.n_exact[m], out.fallback[m] = nv, fallback


@ieee
def reference(native, m_rows: int, n: int, k: int, valid=None, device=None) -> torch.Tensor:
    """Top-k of the full native scan: what every strategy must reproduce."""
    out = Selection.empty(m_rows, k, device)
    for m in range(m_rows):
        ids = None if valid is None else valid[m].nonzero()[:, 0]
        nv = n if ids is None else len(ids)
        if min(k, nv):
            _scan(out, m, ids, min(k, nv), nv, native, n, False)
    return out.ids


@ieee
def seeded(lo, hi, guess, native, k: int, extra=None, leaders: bool = True, tighten=None, valid=None, ok=None) -> Selection:
    """
    `extra` [M, s]: more seed ids per row (-1 = none), for example a draft token in speculative decoding.
    `leaders=False` seeds from `extra` alone wherever it names at least k candidates. The screen's leaders are then not used
    (this reference still computes them; a kernel would skip that search).
    """
    n, dev = lo.shape[1], lo.device
    out = Selection.empty(len(lo), k, dev)
    for m, ids, kk, nv, certified in _rows(lo, hi, k, valid, ok):
        if kk == 0:
            continue
        if kk == nv or not certified:
            _scan(out, m, ids, kk, nv, native, n, not certified)
            continue
        g, h = guess[m], hi[m]
        on = torch.ones(n, dtype=torch.bool, device=dev)              # the candidates this row may select
        if ids is not None:
            on[:] = False
            on[ids] = True
        pool = torch.arange(n, device=dev) if ids is None else ids
        seeds = pool[g[pool].nan_to_num(nan=float("-inf"), posinf=float("inf"), neginf=float("-inf")).topk(kk).indices]      # leaders among the valid ids only
        if extra is not None:
            e = extra[m][extra[m] >= 0]
            if bool((e >= n).any()):
                raise ValueError(f"extra seed id {int(e.max())} is outside the {n} candidates (use -1 for none)")
            e = (e if ids is None else e[torch.isin(e, ids)]).unique()
            seeds = e if not leaders and len(e) >= kk else torch.cat([seeds, e]).unique()
        seeds = seeds.unique()                                        # ascending, each id once
        seed_score = native(m, seeds)
        floor = seed_score.topk(kk).values[-1]
        alive = ~(h < floor) & on                                     # NaN compares false: out only on a true hi < floor
        alive[seeds] = True
        if tighten is not None:
            alive[seeds] = False
            cand = alive.nonzero()[:, 0]
            out.n_tight[m] = len(cand)
            if len(cand):
                alive[cand[tighten(m, cand)[1] < floor]] = False
            alive[seeds] = True
        cand = alive.nonzero()[:, 0]                                  # ascending ids, as rank() needs
        is_seed = torch.isin(cand, seeds)                             # the seeds have their native score already: one read each
        score = torch.empty(len(cand), dtype=seed_score.dtype, device=dev)
        score[is_seed] = seed_score
        if not bool(is_seed.all()):
            score[~is_seed] = native(m, cand[~is_seed])
        out.ids[m, :kk] = cand[rank(score, kk)]
        out.n_exact[m], out.n_reject[m] = len(cand), nv - len(cand)   # n_exact: native scores computed, each candidate once
    return out


@ieee
def interval(lo, hi, native, k: int, batch: int | None = None, tighten=None, valid=None, ok=None, ordered: bool = False) -> Selection:
    """
    ordered=False returns the winning set, ids ascending: certified winners need no native score.
    ordered=True returns best first, which costs a native score for every certified winner too (counted in n_exact).
    """
    if batch is not None and batch < 1:
        raise ValueError(f"batch = {batch}: the number of native scores per round must be at least 1 (None for no limit)")
    n, dev = lo.shape[1], lo.device
    out = Selection.empty(len(lo), k, dev)
    for m, ids, kk, nv, certified in _rows(lo, hi, k, valid, ok):
        if kk == 0:
            continue
        if kk == nv or not certified:
            _scan(out, m, ids, kk, nv, native, n, not certified, ordered)
            continue
        l, h = lo[m].clone(), hi[m].clone()
        off = torch.zeros(n, dtype=torch.bool, device=dev)            # masked candidates: excluded by id below, not by their score
        if ids is not None:
            off[:] = True
            off[ids] = False
            l[off], h[off] = float("-inf"), float("-inf")             # keeps them out of tau_L and tau_U (valid ends are finite)
        exact = torch.zeros(n, dtype=torch.bool, device=dev)
        tightened = tighten is None
        while True:
            tau_l, tau_u = l.topk(kk).values[-1], h.topk(kk + 1).values[-1]
            rej, acc = (h < tau_l) | off, (l > tau_u) & ~off
            und = ~(rej | acc | exact)
            cand = und.nonzero()[:, 0]
            if not len(cand):
                break
            if not tightened:
                tl, th = tighten(m, cand)                             # a non-finite tighter bound says nothing: keep the first one
                tl, th = torch.where(torch.isfinite(tl), tl, l[cand]), torch.where(torch.isfinite(th), th, h[cand])
                l[cand], h[cand] = torch.maximum(l[cand], tl), torch.minimum(h[cand], th)
                out.n_tight[m], tightened = len(cand), True
                continue
            if batch is not None and len(cand) > batch:
                far = ((l[cand] + h[cand]) / 2 - (tau_l + tau_u) / 2).abs()
                cand = cand[far.topk(batch, largest=False).indices]
            r = native(m, cand)
            l[cand], h[cand], exact[cand] = r, r, True
        win = acc.nonzero()[:, 0]
        edge = (~(rej | acc)).nonzero()[:, 0]                         # all scored natively by now, ids ascending
        out.n_accept[m] = int((acc & ~exact).sum())
        out.n_reject[m] = int((rej & ~exact & ~off).sum())            # valid candidates ruled out by a bound alone
        if ordered:
            todo = win[~exact[win]]
            if len(todo):
                l[todo] = native(m, todo)
                exact[todo] = True
        chosen = torch.cat([win, edge[rank(l[edge], kk - len(win))]]).sort().values
        out.ids[m, :kk] = chosen[rank(l[chosen], kk)] if ordered else chosen
        out.n_exact[m] = int(exact.sum())
    return out
