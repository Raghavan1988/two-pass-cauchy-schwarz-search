"""
Exact nearest-neighbour search over embeddings by two passes.

  work study   Plain PyTorch, FP32 corpus, top-k for several k and both selection rules of tpc/select.py (seeded, interval):
               the share of the corpus that still needs a native score, and a traffic model (first-pass bytes + that share
               of the native bytes, relative to the full native scan). Gate: the same ids as the full native scan, every query.
  kernel time  Top-1 over the same corpus stored in BF16, with the Triton kernel written for output heads, against a BF16
               matmul + argmax. Gate: equal to the kernel's own full scan on every timed batch (`prune_errors` in the
               record), checked before it is timed. The kernel holds at most 4,096 x --block-n rows: 262,144 at the
               default of 64, 1,048,576 with --block-n 256. It needs d to be a multiple of 128.

By default the corpus is synthetic (tpc/retrieval.py): random unit vectors with planted neighbours at cosine `closeness`.
closeness = 0 is the worst case (nothing stands out). Real embeddings: --corpus and --queries, .npy or .pt, [N, d] and [M, d].

    python -m tpc.bench.retrieval run [--n 262144] [--d 384] [--m 32] [--bits 4,8] [--closeness 0,0.5,0.8] [--k 1,10,100]
    python -m tpc.bench.retrieval report [--run-id <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
from statistics import median

from tpc.bench.common import (RESULTS, SAMPLING, Monitor, append, drive, each_input, environment, gpu_lock, graph_of, order, passes, print_tails,
                              run_id, tail)

OUT = RESULTS / "retrieval_bench.jsonl"
KERNEL_ROWS = 262144


def load(path: str):
    import numpy as np
    import torch

    return torch.from_numpy(np.load(path)) if path.endswith(".npy") else torch.load(path)


def work(corpus, q, bits: int, ks: list[int]) -> tuple[list[dict], int]:
    import torch

    from tpc import retrieval

    idx = retrieval.build(corpus, bits=bits)
    native = corpus.shape[1] * corpus.element_size()
    first = idx.proxy.screen_bytes / idx.n
    out, bad = [], 0
    for k in ks:
        ref = torch.cat([idx.reference(c, k) for c in q.split(8)])
        for method in ("seeded", "interval"):
            sel = [idx.search(c, k, method=method, ordered=False) for c in q.split(8)]
            ids = torch.cat([s.ids for s in sel])
            share = torch.cat([s.n_exact for s in sel]).double() / idx.n
            exact = int((ids.sort(1).values == ref.sort(1).values).all(1).sum())
            bad += exact != len(q)
            out.append({"record": "work", "bits": bits, "k": k, "method": method, "exact_rows": exact, "rows": len(q),
                        "certified": float(torch.cat([s.n_accept for s in sel]).double().mean() / idx.n), "native_share": float(share.mean()),
                        "native_share_p95": float(share.quantile(0.95)), "fallback_rate": float(torch.cat([s.fallback for s in sel]).double().mean()),
                        "traffic_ratio": (first + float(share.mean()) * native) / native})
    return out, bad


def kernel(corpus, q, ms: list[int], rounds: int, seconds: float, block_n: int = 64) -> tuple[list[dict], int]:
    import torch

    from tpc.head.kernel import SEED_BLOCK, SUB, TwoPassHead, whole_blocks

    w, real = whole_blocks(corpus.to(torch.bfloat16), block_n, min(len(corpus), SEED_BLOCK * block_n))     # every row, up to what the kernel holds
    if real < len(corpus):
        print(f"kernel: the first {real} of {len(corpus)} rows (the most a kernel with block_n = {block_n} holds)", flush=True)
    x = q.to(torch.bfloat16)
    head = TwoPassHead(w, max_m=max(ms), block_n=block_n)
    fns = {"bf16": lambda v: torch.nn.functional.linear(v, w).float().argmax(-1), "two-pass": head}
    out, bad = [], 0
    for m in ms:
        # every query, hard ones included, in a new order every round: at batch 16 the order decides which queries share a call
        orders = [[x[b.to(x.device)].contiguous() for b in passes(len(x), m, 1000 * rnd + m)] for rnd in range(rounds)]
        xs = orders[0]
        errors, blocks = 0, []
        for v in xs:                                                    # the gate of this batch size, before anything is timed
            full = head(v, prune=False).clone()
            errors += int((head(v) != full).sum())
            blocks.append(float(head.cnt[:m].sum(1).float().mean()))    # head.cnt belongs to the pruned call just made
        bad, blocks = bad + errors, sum(blocks) / len(blocks)
        print(f"kernel, batch {m}: GATE {'FAIL' if errors else 'PASS'} ({errors} prune errors on {len(xs)} batches)", flush=True)
        if errors:
            continue                                                    # a setting whose gate fails is not timed
        for rnd, xs in enumerate(orders):
            graphs = {i: graph_of(lambda j, f=fns[i], xs=xs: f(xs[j]), len(xs)) for i in fns}
            for impl in order(tuple(fns), rnd):
                with Monitor() as mon:
                    drive(graphs[impl], len(xs), 1.0)
                    calls, t0, t1 = drive(graphs[impl], len(xs), seconds)
                out.append({"record": "kernel", "m": m, "round": rnd, "impl": impl, "prune_errors": errors, "us_per_call": (t1 - t0) / calls * 1e6,
                            "kernel_rows": len(w), "rescored_blocks_mean": blocks, "blocks_per_row": len(w) // SUB, "block_n": block_n,
                            "batches": len(xs), "sampling": SAMPLING, "order_seed": 1000 * rnd + m, "corpus_rows": len(corpus), "rows_searched": real,
                            **mon.summary(t0, t1)})
            del graphs
        every = [v for xs in orders for v in xs]
        for impl, f in fns.items():                                     # the spread over the batches of every order: each one timed alone
            out.append({"record": "tail", "m": m, "impl": impl, "batches": len(every), "orders": len(orders), "tail_iters": 1, "sampling": SAMPLING,
                        "kernel_rows": len(w), **tail(each_input(f, every, 1))})
    return out, bad


def run(a) -> int:
    import torch

    from tpc import retrieval

    rid = run_id("retrieval")
    common = {"run_id": rid, "kind": "retrieval_bench", **environment()}
    bad = 0
    with gpu_lock(), torch.inference_mode():
        if a.corpus:
            sets = [("captured", None, load(a.corpus).float().cuda(), load(a.queries).float().cuda())]
        else:
            sets = [("synthetic", c, *retrieval.synthetic(a.n, a.d, a.m, seed=a.seed, closeness=c, device="cuda")) for c in map(float, a.closeness.split(","))]
        for data, closeness, corpus, q in sets:
            tag = {**common, "data": data, "closeness": closeness, "n": len(corpus), "d": corpus.shape[1]}
            for bits in map(int, a.bits.split(",")):
                recs, b = work(corpus, q[:a.work_queries] if a.work_queries else q, bits, [int(k) for k in a.k.split(",")])
                bad += b
                for r in recs:
                    append(OUT, {**tag, **r})
            if corpus.shape[1] % 128 == 0 and not a.no_kernel:
                recs, b = kernel(corpus, q, [int(m) for m in a.kernel_m.split(",")], a.rounds, a.seconds, a.block_n)
                bad += b
                for r in recs:
                    append(OUT, {**tag, **r})
            elif not a.no_kernel:
                print(f"kernel part skipped: d = {corpus.shape[1]} is not a multiple of 128, the kernel's group size", flush=True)
    report(rid)
    print("GATE", "FAIL" if bad else "PASS")
    return int(bool(bad))


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    r0 = rows[0]
    print(f"\n{rid}  {r0['gpu_name']} ({r0['platform']})  corpus {r0['n']} x {r0['d']}  data: {r0['data'].upper()}")
    print(f"{'closeness':>9} {'bits':>4} {'top-k':>5} {'method':<9} {'exact':>7} {'certified':>9} {'native':>8} {'p95':>8} {'fallback':>8} {'traffic':>8}")
    for r in rows:
        if r["record"] == "work":
            print(f"{str(r['closeness']):>9} {r['bits']:>4} {r['k']:>5} {r['method']:<9} {r['exact_rows']:>3}/{r['rows']:<3} {r['certified']:>9.3%} "
                  f"{r['native_share']:>8.3%} {r['native_share_p95']:>8.3%} {r['fallback_rate']:>8.1%} {r['traffic_ratio']:>7.2f}x")
    ker = [r for r in rows if r["record"] == "kernel"]
    if ker:
        print(f"\ntop-1 with the Triton kernel, corpus in BF16, {ker[0]['kernel_rows']} rows")
        print(f"{'closeness':>9} {'M':>3} {'bf16 us':>9} {'two-pass us':>12} {'speed-up':>9} {'blocks re-scored':>17}")
        for c, m in dict.fromkeys((r["closeness"], r["m"]) for r in ker):
            sel = [r for r in ker if r["closeness"] == c and r["m"] == m]
            t = {i: median(r["us_per_call"] for r in sel if r["impl"] == i) for i in ("bf16", "two-pass")}
            print(f"{str(c):>9} {m:>3} {t['bf16']:>9.1f} {t['two-pass']:>12.1f} {t['bf16'] / t['two-pass']:>8.2f}x "
                  f"{sel[0]['rescored_blocks_mean']:>9.1f} of {sel[0]['blocks_per_row']}")
    if r0["data"] == "synthetic":
        print("SYNTHETIC corpus: planted neighbours at the given cosine. It is not evidence about any real embedding set.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--corpus")
    p.add_argument("--queries")
    p.add_argument("--n", type=int, default=KERNEL_ROWS)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--m", type=int, default=32)
    p.add_argument("--bits", default="4,8")
    p.add_argument("--closeness", default="0,0.5,0.8")
    p.add_argument("--k", default="1,10,100")
    p.add_argument("--kernel-m", default="1,16")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--no-kernel", action="store_true")
    p.add_argument("--block-n", type=int, default=64, help="rows per tile of the kernel's seed stage: it holds up to 4096 x this many rows")
    p.add_argument("--work-queries", type=int, default=0, help="work study on the first this many queries only (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id", "--run", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run_id)
    if bool(a.corpus) != bool(a.queries):
        p.error("--corpus and --queries go together")
    sys.exit(run(a))


if __name__ == "__main__":
    main()
