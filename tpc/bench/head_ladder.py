"""
Would a ladder of precisions between the 4-bit first pass and the BF16 rows pay? A study of work on captured hidden states,
and a timing of the stages of the kernel that exists. No new kernel.

The idea (an outside suggestion of 2027-01-01, and what LightHead ships for top-k sampling: INT5, three 1-bit residual planes,
then the native rows): after the 4-bit pass, give the tokens it could not rule out a 5-bit score, then 6 and 8 bits, each
level only for what the level before left, and read BF16 rows only for what is still open at the end. And where a level
already certifies the winner, skip the BF16 rows altogether.

`run` counts, with the certified bounds of the PyTorch reference (tpc/linear.py, tpc/bounds.py; groups of 128), per row and
for top-1 and top-k:

  now         tokens the 4-bit pass leaves for a native score, with the floor the kernel uses today: the native score of the
              k leaders of the 4-bit pass
  ladder      tokens still open after each further level. A level intersects its interval with those before it, and the
              floor is raised to the k-th largest lower end when that is higher (k tokens are at least that good)
  alone       tokens one first pass of that many bits would leave by itself: what a wider first pass buys without a ladder
  certified   rows a level settles with no native score at all: every token but k is strictly below the k-th largest lower
              end. A tie is never settled this way (the comparison is strict), so tied rows go on to BF16. For k = 1 that is
              the whole answer of a greedy head. For k > 1 it is the set only: its order and its logits still need BF16 rows
  bytes       what the levels after the first pass read, as a model: a level of b bits reads (b - bits of the level before)
              x K / 8 bytes per open token, as nested residual bits would, and a native row is 2 K bytes. Once per token, and
              once more per 16-token block with an open token in it, which is how the kernel reads. The first pass itself is
              the same in both designs and is left out
  gate        no level may rule out a token of the full native scan's top-k (tpc/linear.py: reference), on any row

Each level here is its own quantised copy at that width (tpc/quantize.py). Nested residual codes, which a kernel would store,
round a little differently; the counts are of the idea, not of a layout. The kernel's own bound is wider than the reference's
(ROUND, error norms in one byte, BOUND_UP), so it leaves more than `now` says: compare the levels with each other.

The rule written before the first run (2027-01-01): a ladder kernel is worth building only if, on captured rows, the tokens
left for BF16 at top-20 fall at least 10 times, or the bytes after the first pass at p99 fall at least 4 times for top-1.

`stages` times the kernel that exists, stage by stage, at several batch sizes: the launches of tpc/head/kernel.py are run up to
and including each stage, and a stage's time is the difference to the prefix before it. It answers where the time goes as the
batch grows: the first pass, or the per-row second pass. The gate of each batch size runs before it is timed.

    python -m tpc.bench.head_ladder run --caches cache/states_qwen3-4b.pt,cache/states_qwen3-4b_mgsm.pt [--rows 1024] [--ks 1,20] [--bits 4,5,6,8]
    python -m tpc.bench.head_ladder stages --cache cache/states_qwen3-4b.pt [--m 1,16,32,64,128] [--rounds 3] [--seconds 3]
    python -m tpc.bench.head_ladder report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from statistics import median

from tpc.bench.common import RESULTS, Monitor, append, drive, environment, gpu_lock, graph_of, order, run_id

OUT = RESULTS / "head_ladder.jsonl"
BLOCK = 16
STAGES = ("first pass", "seed", "second pass", "pick")


def kth(v, k: int):
    """The k-th largest value of every row."""
    return v.topk(k, dim=1).values[:, -1]


def blocks_of(alive):
    """Per row: 16-token blocks with at least one open token."""
    import torch

    m, n = alive.shape
    pad = -n % BLOCK
    return (torch.nn.functional.pad(alive, (0, pad)) if pad else alive).reshape(m, -1, BLOCK).any(-1).sum(1)


def levels(idx: dict, x, k: int) -> dict:
    """One batch of rows, one k. Returns per-row counts (int64 [M]) by name, `ok` [M] and `gate` (rows that lost a winner)."""
    import torch

    bits = list(idx)
    native = idx[bits[0]].native(x)                                    # [M, N]: the rounded native score of every token
    ref = torch.sort(native, dim=1, descending=True, stable=True).indices[:, :k]          # higher score, then lower id
    out, lost = {}, torch.zeros(len(x), dtype=torch.bool, device=x.device)
    ok = torch.ones(len(x), dtype=torch.bool, device=x.device)
    lo_run = hi_run = floor = alive = alive_free = None
    for b in bits:
        lo, hi, guess, good = idx[b].bounds(x)
        ok &= good
        seeds = guess.topk(k, dim=1).indices
        seeded = native.gather(1, seeds).min(1).values                # the k-th best native score among the leaders
        if alive is None:                                             # the first pass: its leaders give the floor, as in the kernel
            now = ~(hi < seeded[:, None])
            now.scatter_(1, seeds, True)
            out["now"], out["now_blocks"] = now.sum(1), blocks_of(now)
            lost |= ~now.gather(1, ref).all(1)
            lo_run, hi_run, floor, first = lo, hi, seeded, seeds
            alive = torch.ones_like(now)
            alive_free = torch.ones_like(now)
        else:
            lo_run, hi_run = torch.maximum(lo_run, lo), torch.minimum(hi_run, hi)
        floor = torch.maximum(floor, kth(lo_run, k))
        alive &= ~(hi_run < floor[:, None])
        alive.scatter_(1, first, True)
        out[f"ladder{b}"], out[f"ladder{b}_blocks"] = alive.sum(1), blocks_of(alive)
        only = ~(hi < torch.maximum(seeded, kth(lo, k))[:, None])
        only.scatter_(1, seeds, True)
        out[f"alone{b}"] = only.sum(1)
        alive_free &= ~(hi_run < kth(lo_run, k)[:, None])             # no native score anywhere: the floor is a lower end
        out[f"certified{b}"] = (alive_free.sum(1) == k).long()
        lost |= ~alive.gather(1, ref).all(1) | ~only.gather(1, ref).all(1) | ~alive_free.gather(1, ref).all(1)
    return {"counts": out, "ok": ok, "lost": lost}


def run(a) -> int:
    import torch

    from tpc.linear import LinearIndex

    torch.backends.cuda.matmul.allow_tf32 = False
    rid, t0, bad, recs = run_id("headladder"), time.time(), 0, []
    bits, ks = [int(b) for b in a.bits.split(",")], [int(k) for k in a.ks.split(",")]
    with gpu_lock(), torch.inference_mode():
        idx, w = None, None
        for path in a.caches.split(","):
            d = torch.load(path, map_location="cpu")
            if idx is None:
                w = d["w"].cuda()
                idx = {}
                for b in bits:
                    idx[b] = LinearIndex(w, bits=b, group=128)
                    idx[b].proxy.codes = None                         # only the dequantised copy and the norms are read below
            elif not torch.equal(d["w"], w.cpu()):
                raise SystemExit(f"{path} holds another head than {a.caches.split(',')[0]}")
            h = d["h"]
            x_all = h[:: max(1, len(h) // a.rows)][:a.rows].cuda()
            name, kdim = d["src"].split(" of ")[-1].split(",")[0].replace(".jsonl", ""), w.shape[1]
            for k in ks:
                parts, ok_rows, lost = {}, 0, 0
                for x in x_all.split(a.batch):
                    r = levels(idx, x, k)
                    ok_rows, lost = ok_rows + int(r["ok"].sum()), lost + int((r["lost"] & r["ok"]).sum())
                    for key, v in r["counts"].items():
                        parts.setdefault(key, []).append(v[r["ok"]].cpu())
                c = {key: torch.cat(v).double() for key, v in parts.items()}
                extra = sum((b - p) * kdim / 8 * c[f"ladder{p}"] for p, b in zip(bits, bits[1:]))
                extra_b = sum((b - p) * kdim / 8 * BLOCK * c[f"ladder{p}_blocks"] for p, b in zip(bits, bits[1:]))
                by = {"now": c["now"] * 2 * kdim, "ladder": extra + c[f"ladder{bits[-1]}"] * 2 * kdim,
                      "now_blocks": c["now_blocks"] * BLOCK * 2 * kdim, "ladder_blocks": extra_b + c[f"ladder{bits[-1]}_blocks"] * BLOCK * 2 * kdim}
                q = lambda v: {**{f"p{round(p * 100)}": float(torch.quantile(v, p)) for p in (0.5, 0.9, 0.99)}, "mean": float(v.mean()), "max": float(v.max())}   # noqa: E731
                rec = {"run_id": rid, "kind": "head_ladder", "data": "captured", "states": d["src"], "set": name, "rows": len(x_all), "certified_rows": ok_rows,
                       "n": len(w), "k": kdim, "top_k": k, "bits": bits, "group": 128, "lost_winners": lost,
                       "tokens": {key: q(v) for key, v in c.items() if not key.startswith("certified")},
                       "certified_share": {str(b): float(c[f"certified{b}"].mean()) for b in bits},
                       "bytes_after_first_pass": {key: q(v) for key, v in by.items()},
                       "search": "PyTorch reference bounds (tpc/bounds.py), one quantised copy per level", "seconds": round(time.time() - t0, 1), **environment()}
                bad += lost + (len(x_all) - ok_rows)
                append(a.out, rec)
                recs.append(rec)
            del d, h
    show(recs)
    print("GATE", "PASS" if not bad else "FAIL")
    return int(bool(bad))


def show(recs: list[dict]) -> None:
    r0 = recs[0]
    bits = r0["bits"]
    print(f"\n{r0['run_id']}  head {r0['n']} x {r0['k']}  captured states, {r0['search']}")
    for r in recs:
        t, by, last = r["tokens"], r["bytes_after_first_pass"], f"ladder{bits[-1]}"
        print(f"\n{r['set']}, top-{r['top_k']}: {r['rows']} rows, winners lost {r['lost_winners']}, rows without a certificate {r['rows'] - r['certified_rows']}")
        print(f"  {'tokens left for a native score':<44}{'mean':>10}{'p50':>9}{'p90':>9}{'p99':>9}{'max':>9}")
        for key, label in [("now", f"after {bits[0]} bits, today's floor")] + [(f"ladder{b}", f"ladder, after {b} bits") for b in bits] + \
                          [(f"alone{b}", f"a first pass of {b} bits alone") for b in bits]:
            v = t[key]
            print(f"  {label:<44}{v['mean']:>10.1f}{v['p50']:>9.0f}{v['p90']:>9.0f}{v['p99']:>9.0f}{v['max']:>9.0f}")
        print("  rows settled with no native score: " + ", ".join(f"{b} bits {100 * r['certified_share'][str(b)]:.1f}%" for b in bits))
        for unit, now, lad in (("per token", "now", "ladder"), ("per 16-token block", "now_blocks", "ladder_blocks")):
            print(f"  bytes after the first pass, {unit}: today mean {by[now]['mean'] / 1e3:.1f} kB, p99 {by[now]['p99'] / 1e3:.1f} kB; ladder mean "
                  f"{by[lad]['mean'] / 1e3:.1f} kB, p99 {by[lad]['p99'] / 1e3:.1f} kB: {by[now]['mean'] / by[lad]['mean']:.2f}x less at the mean, "
                  f"{by[now]['p99'] / by[lad]['p99']:.2f}x less at p99")
        fall = t["now"]["mean"] / max(t[last]["mean"], 1e-9)
        if r["top_k"] == 1:
            met = by["now_blocks"]["p99"] / by["ladder_blocks"]["p99"] >= 4
            print(f"  rule for top-1 (bytes at p99 fall 4x or more, read per block as the kernel reads): {'MET' if met else 'not met'}")
        else:
            print(f"  rule for top-{r['top_k']} (tokens left for BF16 fall 10x or more): {fall:.1f}x, {'MET' if fall >= 10 else 'not met'}")
    print("\nA model of work from the reference bounds, not a time. The first pass is the same in both designs and is not in the bytes.")


def upto(head, x, stage: int):
    """The launches of TwoPassHead.__call__ up to and including `stage` (0 first pass with its preparation, 1 seed, 2 second
    pass, 3 pick). Kept next to the kernel's own call: if that changes, this must follow."""
    from tpc.head import kernel as K

    prep, screen, seed, rescore, pick = K._kernels()
    m, k = x.shape
    h, g, sx = head.h, head.g, x.stride(0)
    prep[(m,)](x, h.e_unit, head.x16, head.sum, head.norm, sx, k, G=g, GROUP=K.GROUP, SLACK=head.slack, X_LO=K.X_LO, X_HI=K.X_HI)
    screen[(head.tiles, -(-m // 16))](head.x16, head.sum, head.norm, h.q, h.s, h.e, head.top, head.idx, head.ub, m, head.n, k, head.tiles, head.subs,
                                      G=g, BN=head.block_n, SUB=K.SUB, GROUP=K.GROUP, BOUND_UP=K.BOUND_UP, num_warps=head.num_warps)
    if stage >= 1:
        seed[(m,)](x, h.w, head.norm, h.e, head.top, head.idx, head.floor, head.seed, sx, head.tiles, head.n, K=k, G=g, BLOCK=K.SEED_BLOCK,
                   BK=head.seed_bk, FLOOR_SLACK=head.floor_slack)
    if stage >= 2:
        rescore[(m, head.chunks)](x, h.w, head.ub, head.floor, head.seed, head.best, head.tok, head.cnt, sx, head.subs, head.chunks, K=k,
                                  CHUNK=head.chunk, SUB=K.SUB, BK=head.rescore_bk)
    if stage >= 3:
        pick[(m,)](head.best, head.tok, head.out, head.score, head.chunks, head.n, BLOCK=1 << (head.chunks - 1).bit_length())
    return head.out[:m]


def stages(a) -> int:
    import torch

    from tpc.bench.head import BATCHES, batches
    from tpc.bench.states import load_states
    from tpc.head.kernel import TwoPassHead

    rid, ms = run_id("headstages"), [int(x) for x in a.m.split(",")]
    with gpu_lock(), torch.inference_mode():
        h, w, src = load_states(a.cache)
        head = TwoPassHead(w, max_m=max(ms))
        bf16 = lambda x: torch.nn.functional.linear(x, w).float().argmax(-1)                                    # noqa: E731
        common = {"run_id": rid, "kind": "head_stages", "data": "captured", "states": src, "n": w.shape[0], "k": w.shape[1], "seconds": a.seconds,
                  "screen_bytes": head.bytes_read, "native_bytes": w.numel() * 2, **environment()}
        warm = True
        for m in ms:
            xs = batches(h, m)
            errors, blocks = 0, []
            for x in xs:                                              # the gate of this batch size, before anything is timed
                full = head(x, prune=False).clone()
                errors += int((head(x) != full).sum()) + int((upto(head, x, 3) != full).sum())      # the copy of the launches is checked too
                blocks.append(float(head.cnt[:m].sum(1).float().mean()))
            if errors:
                print(f"GATE FAIL at M={m}: {errors} tokens differ from the kernel's own full scan. Nothing more is timed.", flush=True)
                return 1
            print(f"M={m:<3} GATE PASS: the {m * BATCHES} tokens of the timed batches equal the kernel's own full scan", flush=True)
            impls = {"bf16": bf16, **{f"upto{s}": (lambda x, s=s: upto(head, x, s)) for s in range(4)}}
            graphs = {i: graph_of(lambda j, f=f: f(xs[j]), BATCHES) for i, f in impls.items()}
            if warm:
                drive(graphs["bf16"], BATCHES, 5.0)
                warm = False
            for rnd in range(a.rounds):
                for impl in order(tuple(impls), rnd):
                    with Monitor() as mon:
                        drive(graphs[impl], BATCHES, 1.0)
                        calls, t0, t1 = drive(graphs[impl], BATCHES, a.seconds)
                    append(a.out, {**common, "m": m, "round": rnd, "impl": impl, "calls": calls, "us_per_call": (t1 - t0) / calls * 1e6,
                                   "rescored_blocks_mean": sum(blocks) / len(blocks), "prune_errors": errors, **mon.summary(t0, t1)})
            del graphs
    report(rid)
    return 0


def show_stages(rows: list[dict]) -> None:
    r0 = rows[0]
    print(f"\n{r0['run_id']}  {r0['gpu_name']} ({r0['platform']})  head {r0['n']} x {r0['k']}  {r0['states']}")
    print("time per call in microseconds (median over rounds). A stage is the difference between two prefixes of the kernel's launches.")
    print(f"{'M':>4} {'BF16 head':>10} {'two-pass':>9} | " + " ".join(f"{s:>12}" for s in STAGES) + f" | {'first pass share':>17} {'blocks re-scored per row':>25}")
    for m in dict.fromkeys(r["m"] for r in rows):
        t = {i: median(r["us_per_call"] for r in rows if r["m"] == m and r["impl"] == i) for i in dict.fromkeys(r["impl"] for r in rows)}
        part = [t["upto0"]] + [t[f"upto{s}"] - t[f"upto{s - 1}"] for s in (1, 2, 3)]
        blocks = next(r["rescored_blocks_mean"] for r in rows if r["m"] == m)
        print(f"{m:>4} {t['bf16']:>10.1f} {t['upto3']:>9.1f} | " + " ".join(f"{v:>12.1f}" for v in part) + f" | {100 * part[0] / t['upto3']:>16.1f}% {blocks:>25.1f}")
    ac = [r.get("ac_online_min") for r in rows]
    print("mains power in every window" if all(v == 1 for v in ac) else f"POWER SOURCE: ac_online_min over the windows {sorted(set(map(str, ac)))}: not evidence where 0")


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    if rows[0]["kind"] == "head_stages":
        return show_stages(rows)
    show(rows)
    print("GATE", "PASS" if not sum(r["lost_winners"] + r["rows"] - r["certified_rows"] for r in rows) else "FAIL")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "stages", "report"))
    p.add_argument("--caches", help="run: states files of tpc.bench.states, separated by commas")
    p.add_argument("--cache", help="stages: one states file")
    p.add_argument("--rows", type=int, default=1024, help="run: rows per states file, evenly spaced")
    p.add_argument("--batch", type=int, default=16, help="run: rows scored at a time")
    p.add_argument("--ks", default="1,20")
    p.add_argument("--bits", default="4,5,6,8", help="run: the levels, lowest first; the first is the first pass")
    p.add_argument("--m", default="1,16,32,64,128", help="stages: batch sizes")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--run", help="report: a run id (default: the latest)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run)
    if a.cmd == "run" and not a.caches or a.cmd == "stages" and not a.cache:
        raise SystemExit("run needs --caches, stages needs --cache")
    sys.exit({"run": run, "stages": stages}[a.cmd](a))


if __name__ == "__main__":
    main()
