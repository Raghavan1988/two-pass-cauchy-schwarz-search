"""
Adversarial correctness test of the Triton output head (tpc/head/kernel.py). The claim under test is that pruning is lossless:

    head(x) == head(x, prune=False)        bit for bit, zero tolerance

`prune=False` rescores every block with the same arithmetic, so any difference is a bound or logic error. Every row is also
compared with cuBLAS (FP32 scores rounded to BF16, lowest index); a row that differs there is always re-run unpruned, so a
pruning error cannot hide. Differences that remain are rounding-order effects of a 16-bit head and are only counted.

Parts: real states at batch sizes 1-64; powers-of-two scalings (FP16 range); a token's own quantization error as input (makes
Cauchy-Schwarz tight); projected near-ties; random, sparse and heavy-tailed inputs; NaN and infinity; small synthetic heads
(duplicate rows, padding, other K); bound tightness against FP64; mutants the test should catch (a survivor is listed in
`mutants_survived` and does not change the verdict; no recorded run has one); determinism and CUDA graphs;
leaders at a BF16 rounding midpoint on heads that are exact in int4 (the seed and the rescore may round them differently).

    python -m tpc.bench.head_adversarial --cache <states.pt> [--out results/head_adversarial.jsonl]

It took 60 s on the 14,386 states of Qwen3-4B (headadv-20261228-205029-92a38d) and needs at least 1,505 states.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import json
import sys
import time

import torch

from tpc.bench.common import RESULTS, append, environment, gpu_lock, run_id

BF = torch.bfloat16


def ref_tokens(x, w32, ar):
    r = (x.float() @ w32.t()).to(BF)
    return torch.where(r == r.amax(1, keepdim=True), ar, len(ar)).amin(1)


EVERY_ROW = True                  # --sampled sets it to False: unpruned on some batches only, as the suite ran before 2026-12-30


def attack(st, name, head, w32, ar, xs, sizes, every):
    """Runs xs through the head in batches, pruned and unpruned. With --sampled the unpruned run is made on every `every`-th
    batch and on each batch with a cuBLAS difference only."""
    t = st.setdefault(name, {"rows": 0, "unpruned_rows": 0, "prune_errors": 0, "differs_from_cublas": 0, "invalid_ids": 0, "examples": []})
    n, i, b = len(ar), 0, 0
    while i < len(xs):
        x = xs[i:i + sizes[b % len(sizes)]]
        got = head(x).long().clone()
        nd = int((got != ref_tokens(x, w32, ar)).sum())
        t["invalid_ids"] += int(((got < 0) | (got >= n)).sum())
        if EVERY_ROW or nd or b % every == 0:
            full = head(x, prune=False).long().clone()
            wrong = (full != got).nonzero()[:, 0].tolist()
            t["prune_errors"] += len(wrong)
            t["unpruned_rows"] += len(x)
            t["examples"] += [{"row": i + j, "m": len(x), "pruned": int(got[j]), "unpruned": int(full[j])} for j in wrong[:2]][:max(0, 4 - len(t["examples"]))]
        t["rows"] += len(x)
        t["differs_from_cublas"] += nd
        i, b = i + len(x), b + 1
    return t


def near_ties(hs, w32):
    out = []
    for x in hs.float().split(256):
        i, j = (x @ w32.t()).topk(2).indices.unbind(1)
        d = w32[i] - w32[j]
        out.append((x - (x * d).sum(1, keepdim=True) / (d * d).sum(1, keepdim=True) * d).to(BF))
    return torch.cat(out)


def random_inputs(k, w32, gen):
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)                                 # noqa: E731
    n, rows, fam = len(w32), 1536, {}
    for sd in (1e-3, 1.0, 30.0, 1000.0):
        fam[f"gauss {sd:g}"] = r(rows, k) * sd
    fam["cauchy"] = (r(rows, k) / r(rows, k).abs().clamp_min(1e-3)) * 3
    for nz in (1, 2, 16):
        x = torch.zeros(rows, k, device="cuda")
        pos = torch.rand(rows, k, device="cuda", generator=gen).topk(nz).indices
        fam[f"sparse {nz}"] = x.scatter_(1, pos, r(rows, nz) * 50)
    fam["constant"] = torch.linspace(-200, 200, rows, device="cuda")[:, None].expand(rows, k).contiguous()
    tok = torch.randint(0, n, (rows,), device="cuda", generator=gen)
    tok[:32] = torch.arange(32, device="cuda")                                                   # first tokens ...
    tok[32:64] = n - 1 - torch.arange(32, device="cuda")                                         # ... and last ones
    fam["own row"] = w32[tok] * 256
    fam["minus own row"] = -w32[tok] * 256
    fam["zeros"] = torch.zeros(64, k, device="cuda")
    fam["minus zeros"] = -torch.zeros(64, k, device="cuda")
    return {name: x.to(BF) for name, x in fam.items()}


def non_finite(st, head, w32, ar, h):
    """A bad row must give a valid id and must not disturb the other rows of its batch."""
    t = st.setdefault("non-finite rows", {"batches": 0, "invalid_ids": 0, "other_rows_wrong": 0})
    n = len(ar)
    for bi, (val, whole) in enumerate([(v, wh) for v in (float("nan"), float("inf"), float("-inf")) for wh in (False, True)] * 4):
        for m in (1, 16, 33):
            x = h[bi * 64: bi * 64 + m].clone()
            row = min(3, m - 1)
            if whole:
                x[row] = val
            else:
                x[row, 17 + bi] = val
            got = head(x).long().clone()
            keep = torch.ones(m, dtype=torch.bool, device="cuda")
            keep[row] = False
            t["batches"] += 1
            t["invalid_ids"] += int(((got < 0) | (got >= n)).sum())
            t["other_rows_wrong"] += int((got[keep] != head(h[bi * 64: bi * 64 + m], prune=False).long()[keep]).sum())
    return t


def scaled_together(st, mod, gen):
    """
    Weights and queries at scales from 2^-120 to 2^99, with rows of another scale in the same tile, a zero row, a query along one
    row and values past the FP16 range of the first pass. Every row is run unpruned. A head whose largest row norm is below W_MIN
    must be refused; a row outside X_LO..X_HI must take the full scan (module docstring of tpc/head/kernel.py).
    """
    t = st.setdefault("weights and queries scaled together", {"heads": 0, "heads_refused": 0, "refused_in_range": 0, "rows": 0, "prune_errors": 0,
                                                              "differs_from_cublas": 0, "invalid_ids": 0, "full_scans": 0, "outside_not_scanned": 0})
    n, k = 1024, 256
    ar = torch.arange(n, device="cuda")
    for we in range(-120, 16, 4):
        w = torch.randn(n, k, device="cuda", generator=gen) * 2.0**we
        w[::7] *= 2.0**-20
        w[5] = 0
        w = w.to(BF)
        try:
            head = mod.TwoPassHead(w, max_m=16)
        except ValueError:
            t["heads_refused"] += 1
            t["refused_in_range"] += int(float(w.double().square().sum(1).sqrt().max()) >= 2 * mod.W_MIN)
            continue
        t["heads"] += 1
        w32 = w.float()
        for xe in range(-60, 100, 8):
            x = torch.randn(16, k, device="cuda", generator=gen) * 2.0**xe
            x[3] = w32[40] * 2.0**(xe - we)
            x[4, :8] *= 2.0**12
            x = x.to(BF)
            got = head(x).long().clone()
            scanned = head.cnt[:16].sum(1) == head.subs
            full = head(x, prune=False).long().clone()
            norm2 = x.double().square().sum(1)
            outside = (norm2 < mod.X_LO / 2) | (norm2 > mod.X_HI * 2)                # the kernel sums in FP32: leave the edges alone
            t["rows"] += 16
            t["prune_errors"] += int((got != full).sum())
            t["invalid_ids"] += int(((got < 0) | (got >= n)).sum())
            t["full_scans"] += int(scanned.sum())
            t["outside_not_scanned"] += int((outside & ~scanned).sum())
            ok = torch.isfinite(x.float() @ w32.t()).all(1)
            t["differs_from_cublas"] += int((got[ok] != ref_tokens(x[ok], w32, ar)).sum())
    return t


def synthetic(st, mod, gen):
    """Small heads: every row is checked unpruned. Duplicated rows force exact ties inside and across blocks, chunks and tiles."""
    t = st.setdefault("synthetic heads", {"heads": 0, "rows": 0, "prune_errors": 0, "differs_from_cublas": 0, "tie_rows": 0, "tie_wrong": 0,
                                          "invalid_ids": 0})
    for n, k, block_n, max_m in [(16, 128, 64, 1), (48, 256, 64, 16), (1040, 256, 64, 64), (1040, 256, 128, 16), (4112, 128, 64, 64),
                                 (4112, 3968, 64, 16), (8192, 2560, 128, 64)]:
        w = torch.randn(n, k, device="cuda", generator=gen) * 0.05
        pairs = [(a, b) for a, b in [(0, 1), (2, 15), (3, 16), (5, 63), (7, 64), (9, 511), (11, 512), (13, n - 1), (n - 17, n - 1)] if b < n]
        for a, b in pairs:
            w[b] = w[a]
        if n > 600:
            w[600] = 0.0                                                                         # a zero row
            w[601] *= 40                                                                         # a row with a huge norm
        w = w.to(BF)
        w32, ar = w.float(), torch.arange(n, device="cuda")
        head = mod.TwoPassHead(w, max_m=max_m, block_n=block_n)
        xs = torch.cat([torch.randn(768, k, device="cuda", generator=gen) * s for s in (0.01, 3.0, 300.0)]
                       + [w32[[a for a, _ in pairs]] * 64, w32[[a for a, _ in pairs]] * 64 + torch.randn(len(pairs), k, device="cuda", generator=gen) * 1e-3,
                          torch.zeros(4, k, device="cuda")]).to(BF)
        tie = torch.zeros(len(xs), dtype=torch.bool, device="cuda")
        tie[768 * 3: 768 * 3 + len(pairs)] = True
        one = [0, 0]
        for i in range(0, len(xs), max_m):
            x = xs[i:i + max_m]
            got, want = head(x).long().clone(), ref_tokens(x, w32, ar)
            full = head(x, prune=False).long().clone()
            one[0] += int((got != full).sum())
            one[1] += int((got != want).sum())
            t["invalid_ids"] += int(((got < 0) | (got >= n)).sum())
            t["tie_wrong"] += int((got != want)[tie[i:i + max_m]].sum())
        t["prune_errors"] += one[0]
        t["differs_from_cublas"] += one[1]
        t.setdefault("per_head", {})[f"N {n} K {k} tile {block_n} M {max_m}"] = one
        t["heads"] += 1
        t["rows"] += len(xs)
        t["tie_rows"] += len(pairs)
    return t


def int4_exact_pair(k, gen, dev):
    """
    A 64-token head whose weights are exact in int4, so its bound is far narrower than one BF16 step (on the real head it is dozens of
    steps wide, which hides rounding errors of the floor). Token 40 leads; token 3, in another block and at a lower index, is weaker
    by about half a BF16 step at the scores that at_midpoint() produces.
    """
    s = 2.0**-6
    sign = torch.where(torch.rand(k, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    q = torch.randint(3, 8, (k,), generator=gen, device=dev).float()
    q.view(-1, 128)[:, 0] = 7                                        # every group keeps a 7, so its scale is exactly s
    q[:4] = 7                                                        # at_midpoint() steers with these
    score = 0.8 * s * float(q.sum())                                 # E|x| = 0.8 for the normal inputs below
    step = 2.0 ** (torch.tensor(score).log2().floor().item() - 7)
    free = (torch.arange(k, device=dev) % 128 > 3).nonzero()[:, 0]
    pick = free[torch.randperm(len(free), generator=gen, device=dev)[:max(1, round(step / 2 / (0.8 * s)))]]
    weaker = q.clone()
    weaker[pick] -= 1
    w = torch.zeros(64, k, device=dev)
    w[40], w[3] = q * sign * s, weaker * sign * s
    assert torch.equal(w.to(BF).float(), w)
    return w.to(BF), sign


def at_midpoint(w_row, sign, rows, gen, ulps=3.0):
    """BF16 inputs whose exact score with w_row lies within `ulps` FP32 ulps of the midpoint between two BF16 numbers."""
    dev, w = w_row.device, w_row.double()
    x = (torch.randn(rows, len(w), generator=gen, device=dev).abs() * sign).to(BF)
    x[:, :4] = 0
    t = x.double() @ w
    e = torch.floor(torch.log2(t))
    step = 2.0 ** (e - 7)
    goal = (torch.floor(t / step) + 0.5) * step + (torch.rand(rows, generator=gen, device=dev).double() * 2 - 1) * ulps * 2.0 ** (e - 23)
    for j in range(4):                                               # each BF16 value removes all but 1/256 of what is left
        x[:, j] = ((goal - x.double() @ w) / w[j]).to(BF)
    return x


def seed_floor(st, mod, gen, mutate, rows=32768):
    """The floor comes from the seed's own rounding of the leader's score. It must never exclude a token the rescore would tie with it."""
    lost = 0
    for k in (256, 2560, 3968):
        w, sign = int4_exact_pair(k, gen, torch.device("cuda"))
        head, w32, ar = mod.TwoPassHead(w, max_m=64), w.float(), torch.arange(len(w), device="cuda")
        xs = at_midpoint(w32[40], sign, rows, gen)
        attack(st, "leader at a rounding midpoint, int4-exact head", head, w32, ar, xs, [64], every=1)
        if mutate:
            mh = copy.copy(head)
            mh.floor_slack = 0.0
            for x in xs.split(64):
                got = mh(x).clone()
                lost += int((got != mh(x, prune=False)).sum())
    if mutate:
        st.setdefault("mutants", {})["seed floor without its rounding allowance"] = {"leader at a rounding midpoint": lost}


ARITHMETIC = ("max_screen_rounding_over_allowance", "max_ub_shortfall_over_allowance", "max_ub_excess_over_allowance")


def tightness(st, name, mod, head, w32, q32, s_tok, xs, qr32=None):
    """
    FP64 check of the certificate itself: ub >= true score for every block, and how much of the bound real errors use. Then three
    checks of the kernel's arithmetic against FP64 on the true quantized weights, each as a fraction of what is allowed (< 1 passes):
      screen     the screen's best score per tile (no bound in it) against the ROUND allowance
      shortfall  how far ub falls below screen + bound. The unsafe side: only the ROUND allowance may be used, so a bound that the
                 kernel understates shows up here
      excess     how far ub lies above screen + bound. The safe side, but it costs rescoring: at most the ROUND allowance plus
                 what BOUND_UP adds on purpose (and TF32 rounding a norm up)
    One two-sided number, |ub - (screen + bound)|, cannot tell the safe side from the unsafe one: hence shortfall and excess.

    A head with a middle level (tpc/head/ladder.py: it has `mid`) is checked twice. With the level off, everything above is
    about its first pass. With the level on, the upper bounds it leaves are checked against FP64 again
    (`mid_certificate_violations`), and that it lowered bounds only (`mid_raised`). With `qr32`, the weights that level scores
    with (Q + R), its arithmetic is checked as the first pass's is: every bound it lowered against score + bound in FP64, as a
    fraction of its rounding allowances MID_S and MID_T (`mid_rounding_over_allowance`, < 1 passes).
    """
    h, n, g = head.h, head.n, head.g
    e8 = h.e[:n].double()
    t = {"rows": 0, "blocks_checked": 0, "certificate_violations": 0, "max_bound_used": 0.0, "p999_bound_used": 0.0,
         "min_margin_over_bound": 1e9, "max_screen_rounding_over_allowance": 0.0, "max_ub_shortfall_over_allowance": -1e9,
         "max_ub_excess_over_allowance": -1e9, "max_ub_excess_over_bound": -1e9}
    with_mid = bool(getattr(head, "mid", False))
    if with_mid:
        t.update(mid_blocks_lowered=0, mid_certificate_violations=0, mid_raised=0, mid_min_margin=1e9)
        if qr32 is not None:
            t["mid_rounding_over_allowance"] = 0.0
            e2 = head.m.e[:n].double()
            t_tok = head.m.t.double()
    up = getattr(mod, "BOUND_UP", 1.0)
    tiles, bn = head.tiles, head.block_n
    used = []
    for x in xs.split(16):
        m = len(x)
        if with_mid:
            head.mid = False
        head(x)
        ub_k, norm = head.ub[:m].double(), head.norm[:m].double()
        x64 = x.double()
        true = torch.cat([x64 @ w32[a:a + 32768].double().t() for a in range(0, n, 32768)], 1)
        sq = torch.cat([x64 @ q32[a:a + 32768].double().t() for a in range(0, n, 32768)], 1)
        bound = norm @ e8.t()
        blk = lambda v: v.reshape(m, n // mod.SUB, mod.SUB).amax(2)                             # noqa: E731
        margin = ub_k - blk(true)
        t["certificate_violations"] += int((margin < 0).sum())
        t["blocks_checked"] += margin.numel()
        t["min_margin_over_bound"] = min(t["min_margin_over_bound"], float((margin / blk(bound).clamp_min(1e-300)).min()))
        u = (true - sq).abs() / bound.clamp_min(1e-300)
        t["max_bound_used"] = max(t["max_bound_used"], float(u.max()))
        used.append(u.amax(1))
        xg = x64.reshape(m, g, mod.GROUP).norm(dim=2)
        allow = 0.005 * (xg @ s_tok.double().t())                                                # ROUND, per token
        tile = lambda v, fill: torch.nn.functional.pad(v, (0, tiles * bn - n), value=fill).reshape(m, tiles, bn).amax(2)   # noqa: E731
        rho = (head.top[:m].double() - tile(sq, float("-inf"))).abs() / tile(allow, 0.0).clamp_min(1e-300)
        t["max_screen_rounding_over_allowance"] = max(t["max_screen_rounding_over_allowance"], float(rho.max()))
        diff = ub_k - blk(sq + bound)
        t["max_ub_shortfall_over_allowance"] = max(t["max_ub_shortfall_over_allowance"], float((-diff / blk(allow).clamp_min(1e-300)).max()))
        over = blk(allow + (up * (1 + 2.0**-10) - 1) * bound)
        t["max_ub_excess_over_allowance"] = max(t["max_ub_excess_over_allowance"], float((diff / over.clamp_min(1e-300)).max()))
        t["max_ub_excess_over_bound"] = max(t["max_ub_excess_over_bound"], float((diff / blk(bound).clamp_min(1e-300)).max()))
        if with_mid:
            head.mid = True
            head(x)
            ub_m = head.ub[:m].double()
            t["mid_blocks_lowered"] += int((ub_m < ub_k).sum())
            t["mid_raised"] += int((ub_m > ub_k).sum())
            t["mid_certificate_violations"] += int((ub_m - blk(true) < 0).sum())
            t["mid_min_margin"] = min(t["mid_min_margin"], float((ub_m - blk(true)).min()))
            if qr32 is not None and bool((ub_m < ub_k).any()):
                sqr = torch.cat([x64 @ qr32[a:a + 32768].double().t() for a in range(0, n, 32768)], 1)
                bound2 = ((norm * head.m.ratio.double()) @ e2.t()) * up
                allow2 = xg @ (mod.MID_S * s_tok.double() + mod.MID_T * t_tok).t() + 1e-5 * bound2   # the allowances, and FP32 sums of the bound
                off = (ub_m - blk(sqr + bound2)).abs() / blk(allow2).clamp_min(1e-300)
                t["mid_rounding_over_allowance"] = max(t["mid_rounding_over_allowance"], float(off[ub_m < ub_k].max()))
        t["rows"] += m
    t["p999_bound_used"] = float(torch.quantile(torch.cat(used), 0.999))
    st[name] = t
    return t


def mutants(st, mod, head, w32, ar, sets, screen=None):
    """
    Each mutant is a bug the tests must catch. Counts are wrong tokens per input set. `screen` = (q32, s_tok, xs) also runs the
    FP64 screen check against the true quantized weights: a bug the bound happens to absorb still shows up there.
    """
    g, e, s = head.g, head.h.e, head.h.s
    cols = torch.arange(32, device="cuda") < g
    scaled = lambda f: torch.where(cols, (e.float() * f).floor().to(torch.uint8), e)        # noqa: E731
    swapped = s.clone()
    swapped[:, g // 2], swapped[:, g // 2 - 1] = s[:, g // 2 - 1], s[:, g // 2]
    slack0 = e.clone()
    slack0[:, g] = 0
    for name, change in [("error norms zero", {"e": scaled(0.0)}), ("error norms halved", {"e": scaled(0.5)}), ("error norms x0.9", {"e": scaled(0.9)}),
                         ("error norms x0.97", {"e": scaled(0.97)}), ("scales of two groups swapped", {"s": swapped}),
                         ("rounding and range column zero", {"e": slack0})]:
        mh = copy.copy(head)
        mh.h = dataclasses.replace(head.h, **change)
        row = st.setdefault("mutants", {}).setdefault(name, {})
        for label, xs in sets.items():
            row[label] = sum(int((mh(x).long() != ref_tokens(x, w32, ar)).sum()) for x in xs.split(32))
        if screen is not None:
            tm = tightness({}, "m", mod, mh, w32, *screen)
            row["screen error / allowance"] = round(max(tm[k_] for k_ in ARITHMETIC), 3)


def repeatable(st, head, h):
    x = h[:48]
    a, sa = head(x).clone(), head.score[:48].clone()
    same = all(torch.equal(head(x), a) and torch.equal(head.score[:48], sa) for _ in range(50))
    static, graph = x.clone(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        head(static)
    ok = True
    for r in range(5):
        i = (1000 * r + 7) % (len(h) - 48)                            # wraps on a short state set
        static.copy_(h[i:i + 48])
        graph.replay()
        replayed = head.out[:48].clone()
        ok &= torch.equal(replayed, head(h[i:i + 48]))
    st["repeatable"] = {"50 repeats identical": bool(same), "CUDA graph replay equals eager": bool(ok)}


def mutants_mid(st, mod, head, w32, ar, sets, screen):
    """Broken variants of the middle level of tpc/head/ladder.py: each must give a wrong token on some input set, or put the
    level's arithmetic outside its allowance in the FP64 check. `screen` = (q32, s_tok, xs, qr32)."""
    g, m = head.g, head.m
    cols = torch.arange(32, device="cuda") < g
    scaled = lambda f: torch.where(cols, (m.e.float() * f).floor().to(torch.uint8), m.e)        # noqa: E731
    swapped = m.t.clone()
    swapped[:, g // 2], swapped[:, g // 2 - 1] = m.t[:, g // 2 - 1], m.t[:, g // 2]
    shifted = torch.roll(m.r, 1, 0)
    for name, change in [("middle level: error norms zero", {"e": scaled(0.0)}), ("middle level: error norms halved", {"e": scaled(0.5)}),
                         ("middle level: scales of two groups swapped", {"t": swapped}), ("middle level: another token's residual", {"r": shifted}),
                         ("middle level: change of unit lost", {"ratio": m.ratio * 0.25})]:
        mh = copy.copy(head)
        mh.m = dataclasses.replace(m, **change)
        row = st.setdefault("mutants", {}).setdefault(name, {})
        for label, xs in sets.items():
            row[label] = sum(int((mh(x).long() != ref_tokens(x, w32, ar)).sum()) for x in xs.split(32))
        row["screen error / allowance"] = round(tightness({}, "m", mod, mh, w32, *screen[:3], qr32=screen[3])["mid_rounding_over_allowance"], 3)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="states file of tpc.bench.states; the suite needs at least 1,505 states")
    p.add_argument("--impl", default="tpc.head.kernel", help="module with TwoPassHead, unpack, SUB and GROUP: tpc.head.kernel, or tpc.head.ladder for the head with a middle level")
    p.add_argument("--out", default=str(RESULTS / "head_adversarial.jsonl"), help="the record file")
    p.add_argument("--skip-mutants", action="store_true")
    p.add_argument("--sampled", action="store_true", help="run unpruned on some batches only (faster; not the release suite)")
    p.add_argument("--exps", default="-100,-40,-24,-20,-17,-14,-8,4,7,8,9,10,12,16,24,60,100", help="powers of two to scale real states by")
    a = p.parse_args()
    from tpc.bench.states import load_states

    global EVERY_ROW
    EVERY_ROW = not a.sampled
    mod = importlib.import_module(a.impl)
    st, t0 = {}, time.time()
    with gpu_lock(), torch.inference_mode():
        h, w, src = load_states(a.cache)
        if len(h) < 1505:                                               # non_finite reads 24 windows of up to 33 states, 64 apart
            raise SystemExit(f"{len(h)} states: the suite needs at least 1,505 (capture more questions)")
        n, k = w.shape
        w32, ar = w.float(), torch.arange(n, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(0)
        head = mod.TwoPassHead(w, max_m=64)
        q32 = mod.unpack(head.h)
        s_tok = head.h.s.float().transpose(1, 2).reshape(-1, head.g)[:n]
        print(f"{a.impl}: {len(h)} real states from {src}; max |x| {float(h.float().abs().max()):.1f}, smallest non-zero |x| "
              f"{float(h.float().abs()[h != 0].min()):.2e}", flush=True)

        attack(st, "real states, batch sizes 1-64", head, w32, ar, h, list(range(1, 65)), every=25)
        sub = h[torch.randperm(len(h), device="cuda", generator=gen)[:1536]]
        for e in map(int, a.exps.split(",")):
            attack(st, f"scaled by 2^{e}", head, w32, ar, (sub.float() * 2.0**e).to(BF), [64, 16, 1], every=8)
        tok = torch.randperm(n, device="cuda", generator=gen)[:3072]
        err = (w32[tok] - q32[tok]) * 4096
        other = (w32[tok.flip(0)] - q32[tok.flip(0)]) * 4096
        for name, x in [("error vector +e", err), ("error vector -e", -err), ("error vector e_i - e_j", err - other),
                        ("error vector + real/64", err + h[torch.arange(3072, device=h.device) % len(h)].float() / 64)]:   # cycles a short state set
            attack(st, name, head, w32, ar, x.to(BF), [64, 16, 5], every=8)
        ties = near_ties(h[::9], w32)
        attack(st, "projected near-ties", head, w32, ar, ties, [64, 16, 3], every=8)
        for name, x in random_inputs(k, w32, gen).items():
            attack(st, f"random: {name}", head, w32, ar, x, [64, 16, 7], every=8)
        non_finite(st, head, w32, ar, h)
        tightness(st, "bound, real states", mod, head, w32, q32, s_tok, h[::53])
        tightness(st, "bound, error vectors", mod, head, w32, q32, s_tok, err[:512].to(BF))
        tightness(st, "bound, near-ties", mod, head, w32, q32, s_tok, ties[::12])
        if not a.skip_mutants:
            mutants(st, mod, head, w32, ar, {"real": h[::11], "error vectors": err[:1536].to(BF), "near-ties": ties[::4],
                                             "real x 2^20": (sub.float() * 2.0**20).to(BF), "real x 2^-26": (sub.float() * 2.0**-26).to(BF)},
                    screen=(q32, s_tok, h[::840]))
        if hasattr(head, "mid"):                                       # the middle level of tpc/head/ladder.py: its own tight inputs and mutants
            qr32 = mod.unpack_mid(head.h, head.m, dtype=torch.float32)
            err2, other2 = (w32[tok] - qr32[tok]) * 32768, (w32[tok.flip(0)] - qr32[tok.flip(0)]) * 32768
            mixed = err2 + h[torch.arange(3072, device=h.device) % len(h)].float() / 64
            for name, x in [("middle level: error vector +e", err2), ("middle level: error vector -e", -err2),
                            ("middle level: error vector e_i - e_j", err2 - other2), ("middle level: error vector + real/64", mixed)]:
                attack(st, name, head, w32, ar, x.to(BF), [64, 16, 5], every=8)
            tightness(st, "bound, middle-level error vectors", mod, head, w32, q32, s_tok, err2[:512].to(BF), qr32=qr32)
            tightness(st, "bound, middle level on real states", mod, head, w32, q32, s_tok, h[::211], qr32=qr32)
            if not a.skip_mutants:
                mutants_mid(st, mod, head, w32, ar, {"real": h[::11], "error vectors": err[:1536].to(BF), "middle-level error vectors": err2[:1536].to(BF),
                                                     "middle-level error + real/64": mixed[:1536].to(BF), "near-ties": ties[::4]},
                            screen=(q32, s_tok, h[::840], qr32))
            del qr32
        repeatable(st, head, h)
        del q32, head
        torch.cuda.empty_cache()
        # The hardest case for the bound: the input is a token's own quantization error and its 15 block-mates are zero rows,
        # so the block's upper bound is that token's alone (no help from a neighbour's larger bound).
        alone = tok[:384]
        w_iso = w.clone()
        mates = ((alone // mod.SUB)[:, None] * mod.SUB + torch.arange(mod.SUB, device="cuda")[None]).flatten()
        keep = torch.zeros(n, dtype=torch.bool, device="cuda")
        keep[alone] = True
        w_iso[mates[~keep[mates]]] = 0
        iso, w_iso32 = mod.TwoPassHead(w_iso, max_m=64), w_iso.float()
        x_iso = ((w_iso32[alone] - mod.unpack(iso.h)[alone]) * 4096).to(BF)
        torch.cuda.empty_cache()
        attack(st, "error vector, winner alone in its block", iso, w_iso32, ar, x_iso, [64, 16, 5], every=1)
        wins = sum(int((ref_tokens(x, w_iso32, ar) == alone[i * 64:(i + 1) * 64]).sum()) for i, x in enumerate(x_iso.split(64)))
        st["error vector, winner alone in its block"]["rows_where_that_token_wins"] = wins
        if not a.skip_mutants:
            mutants(st, mod, iso, w_iso32, ar, {"alone in block": x_iso})
        del iso, w_iso, w_iso32
        torch.cuda.empty_cache()
        synthetic(st, mod, gen)
        if hasattr(mod, "W_MIN"):
            scaled_together(st, mod, gen)
        seed_floor(st, mod, gen, not a.skip_mutants)

    fams = {k_: v for k_, v in st.items() if isinstance(v, dict) and "prune_errors" in v}
    rows, unpruned = sum(v["rows"] for v in fams.values()), sum(v.get("unpruned_rows", v["rows"]) for v in fams.values())
    errors, invalid = sum(v["prune_errors"] for v in fams.values()), sum(v["invalid_ids"] for v in fams.values()) + st["non-finite rows"]["invalid_ids"]
    viol = sum(v["certificate_violations"] + v.get("mid_certificate_violations", 0) + v.get("mid_raised", 0) for k_, v in st.items() if k_.startswith("bound,"))
    for v in st.get("mutants", {}).values():
        v["killed"] = any(c > 0 for k_, c in v.items() if k_ != "screen error / allowance") or v.get("screen error / allowance", 0) > 1
    survived = [m for m, v in st.get("mutants", {}).items() if not v["killed"]]
    for name, v in st.items():
        print(f"  {name}: {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'examples'})}")
    screen_ok = all(v[c] < 1 for k_, v in st.items() if k_.startswith("bound,") for c in ARITHMETIC) \
        and all(v.get("mid_rounding_over_allowance", 0) < 1 for k_, v in st.items() if k_.startswith("bound,"))
    domain = st.get("weights and queries scaled together", {})
    ok = not errors and not invalid and not viol and screen_ok and not st["non-finite rows"]["other_rows_wrong"] and not st["synthetic heads"]["tie_wrong"] \
        and all(st["repeatable"].values()) and not survived and not domain.get("outside_not_scanned") and not domain.get("refused_in_range") \
        and (a.sampled or unpruned == rows)                             # a mutant that survives, or a row not run unpruned, is not a pass
    summary = {"impl": a.impl, "exps": a.exps, "rows": rows, "rows_also_run_unpruned": unpruned, "prune_errors": errors, "invalid_ids": invalid,
               "certificate_violations": viol, "differs_from_cublas": sum(v["differs_from_cublas"] for v in fams.values()),
               "screen_rounding_within_allowance": screen_ok, "mutants_survived": survived,
               "every_row_unpruned": not a.sampled, "seconds": round(time.time() - t0, 1), "gate": "PASS" if ok else "FAIL"}
    print(json.dumps(summary))
    print("GATE", summary["gate"])
    append(a.out, {"run_id": run_id("headadv"), "kind": "head_adversarial", "states": src, **summary, **environment(), "parts": st})
    sys.exit(not ok)


if __name__ == "__main__":
    main()
