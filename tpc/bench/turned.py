"""
tpc/bench/turned.py — PURPOSE
=============================
Does a first pass in turned axes that reads fewer groups make the top-1 kernel FASTER, not only lighter? (tpc/head/turned.py)

Input: the states file of tpc.bench.embed_beir or tpc.bench.states: {"h": queries, "seq", "w": rows, "src"} in BF16. The axes are
fitted on the queries of the first half of `seq` only; the other queries are searched.

For each setting (how many groups of 128 turned dimensions the first pass stores, and whether the dimensions inside a group are
mixed), in this order:
  gate     the kernel's id equals the full rescore (`TwoPassHead(w)(x, prune=False)`) on every searched query, at batch 1 and 16.
           A setting whose gate fails is not timed
  work     16-row blocks re-scored per query, and the bytes the first pass reads
  time     CUDA-graph replays, in rotating order, against the plain BF16 matmul + argmax and against the 4-bit two-pass kernel in
           the original axes

    python -m tpc.bench.turned run --cache <states.pt> [--rows 0] [--stored 2,3,4] [--m 1,16] [--block-n 256] [--rounds 3] [--seconds 3]
    python -m tpc.bench.turned report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
from statistics import median

from tpc.bench.common import RESULTS, Monitor, append, drive, environment, gpu_lock, graph_of, order, run_id

OUT = RESULTS / "turned_bench.jsonl"


def run(a) -> int:
    import torch

    from tpc.head.kernel import GROUP, SEED_BLOCK, TwoPassHead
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
        n = min(len(w) if not a.rows else a.rows, SEED_BLOCK * a.block_n) // a.block_n * a.block_n
        w = w[:n].to(torch.bfloat16).cuda().contiguous()
        k = w.shape[1]
        g = k // GROUP
        common = {"run_id": rid, "kind": "turned_bench", "data": "captured", "states": d["src"], "fit_rows": len(fit), "searched": len(x), "n": n,
                  "k": k, "groups": g, "block_n": a.block_n, **environment()}
        print(f"{rid}: {n} rows x {k} BF16, {g} groups of {GROUP}; axes fitted on {len(fit)} queries, {len(x)} other queries searched. {d['src']}")
        plain = TwoPassHead(w, max_m=max(ms), block_n=a.block_n)
        want = torch.cat([plain(x[i:i + max(ms)].contiguous(), prune=False).long().clone() for i in range(0, len(x), max(ms))])
        matmul = torch.cat([torch.nn.functional.linear(x[i:i + 64], w).float().argmax(-1) for i in range(0, len(x), 64)])
        print(f"reference: the full rescore. The BF16 matmul's argmax differs from it on {int((matmul != want).sum())} of {len(x)} queries (a number, not a gate)")
        heads = {"two-pass": (plain, g, None)}
        for even in (False, True):
            v = axes(fit, even=even).cuda()
            for stored in [int(s) for s in a.stored.split(",")]:
                if stored <= g:
                    heads[f"turned-{stored}{'e' if even else ''}"] = (TurnedHead(w, v, stored, max_m=max(ms), block_n=a.block_n), stored, even)
        print(f"{'first pass':<12}{'stored':>7}{'mixed':>6}{'MB read':>9}{'ratio':>7}   " + "   ".join(f"batch {m}: gate, blocks mean / p95 / max" for m in ms))
        timed = []
        for name, (head, stored, even) in heads.items():
            rec = {**common, "record": "work", "impl": name, "stored": stored, "even": even, "bytes_read": head.bytes_read,
                   "bytes_ratio": head.bytes_read / plain.bytes_read, "blocks_per_row": n // 16}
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
            print(f"{name:<12}{stored:>7}{'' if even is None else 'yes' if even else 'no':>6}{head.bytes_read / 1e6:>9.1f}{rec['bytes_ratio']:>7.2f}   " + "   ".join(cells), flush=True)
        fns = {"bf16": lambda q: torch.nn.functional.linear(q, w).float().argmax(-1), **{name: heads[name][0] for name in timed}}
        for m in ms:
            gen = torch.Generator().manual_seed(m)
            xs = [x[torch.randperm(len(x), generator=gen)[:m].to(x.device)].contiguous() for _ in range(20)]
            graphs = {i: graph_of(lambda j, f=fns[i]: f(xs[j]), len(xs)) for i in fns}
            for rnd in range(a.rounds):
                for impl in order(tuple(fns), rnd):
                    with Monitor() as mon:
                        drive(graphs[impl], len(xs), 1.0)
                        calls, t0, t1 = drive(graphs[impl], len(xs), a.seconds)
                    append(OUT, {**common, "record": "kernel", "m": m, "round": rnd, "impl": impl, "us_per_call": (t1 - t0) / calls * 1e6,
                                 **mon.summary(t0, t1)})
            del graphs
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
    print(f"\n{rid}  {recs[0]['gpu_name']}  {recs[0]['n']} rows x {recs[0]['k']}  captured: {recs[0]['states'][:70]}\nmedian of the rounds, microseconds per call")
    for m in sorted({r["m"] for r in recs if r["record"] == "kernel"}):
        t = {}
        for r in recs:
            if r["record"] == "kernel" and r["m"] == m:
                t.setdefault(r["impl"], []).append(r["us_per_call"])
        t = {i: median(v) for i, v in t.items()}
        print(f"batch {m}: {'first pass':<12}{'us':>9}{'vs BF16 matmul':>16}{'vs two-pass, 4 bits':>21}{'bytes read':>12}{'blocks re-scored':>18}")
        for i, v in t.items():
            wk = work.get(i, {})
            print(f"          {i:<12}{v:>9.1f}{t['bf16'] / v:>15.2f}x{t['two-pass'] / v:>20.2f}x"
                  + (f"{wk['bytes_ratio']:>11.2f}x{wk[f'blocks_mean_m{m}']:>18.1f}" if wk else ""))
    bad = [i for i, r in work.items() if r["gate"] != "PASS"]
    print("gate: every timed setting returned the id of the full rescore on every searched query" + (f"; NOT TIMED, gate failed: {bad}" if bad else ""))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--cache")
    p.add_argument("--rows", type=int, default=0, help="use the first this many rows (0 = all the kernel can hold)")
    p.add_argument("--stored", default="2,3,4")
    p.add_argument("--m", default="1,16")
    p.add_argument("--block-n", type=int, default=256)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--run")
    a = p.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else report(a.run))


if __name__ == "__main__":
    main()
