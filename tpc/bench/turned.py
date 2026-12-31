"""
Does a first pass in turned axes (rotated axes fitted to data, tpc/rotated.py) that reads fewer groups make the top-1 kernel
faster, not only lighter? (tpc/head/turned.py)

Input: the states file of tpc.bench.embed_beir or tpc.bench.states: {"h": queries, "seq", "w": rows, "src"} in BF16. The axes are
fitted on the queries of the first half of `seq` only; the other queries are searched. With --fit corpus (or both) the same
kernel also runs with axes fitted to a fixed random sample of the rows, which is what published exact searches fit to (FEXIPRO
and others, docs/PRIOR_ART.md): the difference between the two is what fitting to queries is worth.
Names: "turned-3" stores 3 groups; a trailing "e" means the dimensions inside each group were mixed (--mix); "-corpus" means
the axes were fitted to the rows.

For each setting (how many groups of 128 turned dimensions the first pass stores, and whether the dimensions inside a group are
mixed), in this order:
  gate     the kernel's id equals the full rescore (`TwoPassHead(w)(x, prune=False)`) on every searched query, at batch 1 and 16.
           A setting whose gate fails is not timed
  work     16-row blocks re-scored per query, and the bytes the first pass reads
  time     CUDA-graph replays, in rotating order, against the plain BF16 matmul + argmax and against the 4-bit two-pass kernel in
           the original axes
  energy   GPU watts sampled during each timed window (tpc.bench.common.Monitor) times the time per call. The GPU alone

    python -m tpc.bench.turned run --cache <states.pt> [--rows 0] [--stored 2,3,4] [--m 1,16] [--block-n 256] [--rounds 3] [--seconds 3]
                                 [--fit queries|corpus|both] [--fit-rows 65536] [--mix both|yes|no]
    python -m tpc.bench.turned report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
from statistics import median

from tpc.bench.common import (RESULTS, built, print_builds, SAMPLING, Monitor, append, drive, each_input, environment, gpu_lock, graph_of, order, passes, print_tails,
                              run_id, tail)

OUT = RESULTS / "turned_bench.jsonl"


def run(a) -> int:
    import torch

    from tpc.head.kernel import GROUP, SUB, TwoPassHead, whole_blocks
    from tpc.head.turned import TurnedHead, axes

    torch.backends.cuda.matmul.allow_tf32 = False
    rid, ok = run_id("turned"), True
    ms = [int(m) for m in a.m.split(",")]
    with gpu_lock(), torch.inference_mode():
        d = torch.load(a.cache, map_location="cpu")
        h, seq = d["h"], d["seq"].long()
        cut = int(seq.unique().median())
        fit, x = h[seq <= cut].cuda(), h[seq > cut].to(torch.bfloat16).cuda()
        w = d["w"]
        available = len(w)
        w, real = whole_blocks(w.to(torch.bfloat16), a.block_n, a.rows)                  # every row, or the prefix that --rows asks for
        w, n = w.cuda().contiguous(), len(w)
        k = w.shape[1]
        g = k // GROUP
        common = {"run_id": rid, "kind": "turned_bench", "data": "captured", "states": d["src"], "fit_rows": len(fit), "searched": len(x), "n": n,
                  "rows_searched": real, "corpus_rows": available,
                  "k": k, "groups": g, "block_n": a.block_n, **environment()}
        print(f"{rid}: {n} rows x {k} BF16, {g} groups of {GROUP}; axes fitted on {len(fit)} queries, {len(x)} other queries searched. {d['src']}")
        plain, t_plain = built(lambda: TwoPassHead(w, max_m=max(ms), block_n=a.block_n))
        rows_bytes = n * k * 2                                         # the BF16 rows every implementation here keeps
        append(OUT, {**common, "record": "build", "impl": "two-pass", "fit_s": None, "build_s": t_plain, "extra_bytes": plain.bytes_read, "rows_bytes": rows_bytes})
        want = torch.cat([plain(x[i:i + max(ms)].contiguous(), prune=False).long().clone() for i in range(0, len(x), max(ms))])
        matmul = torch.cat([torch.nn.functional.linear(x[i:i + 64], w).float().argmax(-1) for i in range(0, len(x), 64)])
        print(f"reference: the full rescore. The BF16 matmul's argmax differs from it on {int((matmul != want).sum())} of {len(x)} queries (a number, not a gate)")
        heads = {"two-pass": (plain, g, None, None)}
        fits = {"queries": fit} if a.fit in ("queries", "both") else {}
        if a.fit in ("corpus", "both"):
            pick = torch.randperm(real, generator=torch.Generator().manual_seed(0))[:a.fit_rows].cuda()
            fits["corpus"] = w[pick].float()
            common["corpus_fit_rows"] = len(pick)
        for src, sample in fits.items():
            for even in {"both": (False, True), "yes": (True,), "no": (False,)}[a.mix]:
                v, t_fit = built(lambda: axes(sample, even=even).cuda())
                for stored in [int(s) for s in a.stored.split(",")]:
                    if stored <= g:
                        name = f"turned-{stored}{'e' if even else ''}{'' if src == 'queries' else '-corpus'}"
                        head, t_head = built(lambda: TurnedHead(w, v, stored, max_m=max(ms), block_n=a.block_n))
                        heads[name] = (head, stored, even, src)
                        append(OUT, {**common, "record": "build", "impl": name, "fit_s": t_fit, "build_s": t_head, "rows_bytes": rows_bytes,
                                     "extra_bytes": head.bytes_read + 2 * v.numel() * 4})          # the first-pass copy, the axes and their absolute values
        print(f"{'first pass':<19}{'stored':>7}{'mixed':>6}{'MB read':>9}{'ratio':>7}   " + "   ".join(f"batch {m}: gate, blocks mean / p95 / max" for m in ms))
        timed = []
        for name, (head, stored, even, src) in heads.items():
            rec = {**common, "record": "work", "impl": name, "stored": stored, "even": even, "fit": src, "bytes_read": head.bytes_read,
                   "bytes_ratio": head.bytes_read / plain.bytes_read, "blocks_per_row": n // SUB}
            cells, good = [], True
            for m in ms:
                wrong, blocks = 0, []
                for i in range(0, len(x) - m + 1, m):
                    q = x[i:i + m].contiguous()
                    wrong += int((head(q).long() != want[i:i + m]).sum())
                    blocks.append(head.cnt[:m].sum(1).float())
                b = torch.cat(blocks)
                rec.update({f"wrong_m{m}": wrong, f"blocks_mean_m{m}": float(b.mean()), f"blocks_p95_m{m}": float(b.quantile(0.95)),
                            f"blocks_max_m{m}": float(b.max()), f"queries_m{m}": len(b)})
                good &= wrong == 0
                cells.append(f"{'PASS' if wrong == 0 else 'FAIL':>5} {b.mean():9.1f} / {b.quantile(0.95):7.0f} / {b.max():7.0f}")
            rec["gate"] = "PASS" if good else "FAIL"
            append(OUT, rec)
            ok &= good
            if good:
                timed.append(name)
            print(f"{name:<19}{stored:>7}{'' if even is None else 'yes' if even else 'no':>6}{head.bytes_read / 1e6:>9.1f}{rec['bytes_ratio']:>7.2f}   " + "   ".join(cells), flush=True)
        fns = {"bf16": lambda q: torch.nn.functional.linear(q, w).float().argmax(-1), **{name: heads[name][0] for name in timed}}
        for m in ms:
            # every query, hard ones included, and a new shuffle every round: at batch 16 the order decides which queries share a call
            orders = [[x[b.to(x.device)].contiguous() for b in passes(len(x), m, 1000 * rnd + m)] for rnd in range(a.rounds)]
            for rnd, xs in enumerate(orders):
                graphs = {i: graph_of(lambda j, f=fns[i], xs=xs: f(xs[j]), len(xs)) for i in fns}
                for impl in order(tuple(fns), rnd):
                    with Monitor() as mon:
                        drive(graphs[impl], len(xs), 1.0)
                        calls, t0, t1 = drive(graphs[impl], len(xs), a.seconds)
                    append(OUT, {**common, "record": "kernel", "m": m, "round": rnd, "impl": impl, "us_per_call": (t1 - t0) / calls * 1e6,
                                 "batches": len(xs), "sampling": SAMPLING, "order_seed": 1000 * rnd + m, **mon.summary(t0, t1)})
                del graphs
            every = [q for xs in orders for q in xs]
            for impl, f in fns.items():                               # the spread over the batches of every order: each one timed alone
                append(OUT, {**common, "record": "tail", "m": m, "impl": impl, "batches": len(every), "orders": len(orders), "tail_iters": 1,
                             "sampling": SAMPLING, **tail(each_input(f, every, 1))})
    report(rid)
    print("GATE PASS" if ok else "GATE FAIL (a setting whose gate failed was not timed)")
    return int(not ok)


def report(rid: str | None) -> None:
    recs = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    rid = rid or (recs[-1]["run_id"] if recs else None)
    recs = [r for r in recs if r["run_id"] == rid]
    if not recs:
        print("no such run")
        return
    work = {r["impl"]: r for r in recs if r["record"] == "work"}
    kern = [r for r in recs if r["record"] == "kernel"]
    ac = [r["ac_online_min"] for r in kern if r.get("ac_online_min") is not None]
    print(f"\n{rid}  {recs[0]['gpu_name']}  {recs[0]['n']} rows x {recs[0]['k']}  captured: {recs[0]['states'][:70]}\nmedian of the rounds: microseconds per call, "
          f"GPU watts sampled in the timed window, and their product in millijoules per call (the GPU alone)"
          + ("\nON BATTERY in a timed window: the times are not evidence" if ac and min(ac) == 0 else ""))
    for m in sorted({r["m"] for r in kern}):
        t, p = {}, {}
        for r in kern:
            if r["m"] == m:
                t.setdefault(r["impl"], []).append(r["us_per_call"])
                if r.get("power_w_mean") is not None:
                    p.setdefault(r["impl"], []).append(r["power_w_mean"])
        t, p = {i: median(v) for i, v in t.items()}, {i: median(v) for i, v in p.items()}
        print(f"batch {m}: {'first pass':<19}{'us':>9}{'vs BF16 matmul':>16}{'vs two-pass, 4 bits':>21}{'watts':>8}{'mJ per call':>13}{'bytes read':>12}{'blocks re-scored':>18}")
        for i, v in t.items():
            wk = work.get(i, {})
            print(f"          {i:<19}{v:>9.1f}{t['bf16'] / v:>15.2f}x{t['two-pass'] / v:>20.2f}x"
                  + (f"{p[i]:>8.1f}{p[i] * v / 1e3:>13.2f}" if i in p else f"{'':>21}")
                  + (f"{wk['bytes_ratio']:>11.2f}x{wk[f'blocks_mean_m{m}']:>18.1f}" if wk else ""))
    print_tails(recs)
    if kern and not kern[0].get("sampling"):
        print("  timed on 20 random batches per size (a record made before 2026-12-30): at batch 1 that is 20 of the queries")
    one = {}
    for r in kern:
        if r["m"] == 1:
            one.setdefault(r["impl"], []).append(r["us_per_call"])
    if "bf16" in one:
        print_builds(recs, "the BF16 matmul", {i: median(one["bf16"]) - median(v) for i, v in one.items()})
    bad = [i for i, r in work.items() if r["gate"] != "PASS"]
    print("gate: every timed setting returned the id of the full rescore on every searched query" + (f"; NOT TIMED, gate failed: {bad}" if bad else ""))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--cache")
    p.add_argument("--rows", type=int, default=0, help="use the first this many rows (0 = all the kernel can hold)")
    p.add_argument("--stored", default="2,3,4")
    p.add_argument("--m", default="1,16")
    p.add_argument("--block-n", type=int, default=256)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--fit", default="queries", choices=("queries", "corpus", "both"), help="what the axes are fitted to")
    p.add_argument("--fit-rows", type=int, default=65536, help="rows sampled for a corpus fit")
    p.add_argument("--mix", default="both", choices=("both", "yes", "no"), help="mix the dimensions inside each group")
    p.add_argument("--run", "--run-id", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    if a.cmd == "run" and not a.cache:
        p.error("run needs --cache <states file>")
    raise SystemExit(run(a) if a.cmd == "run" else report(a.run))


if __name__ == "__main__":
    main()
