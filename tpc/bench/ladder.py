"""
Gate, work and time of the head with a middle level (tpc/head/ladder.py) on captured hidden states, next to the two-pass head
it extends (tpc/head/kernel.py) and the BF16 head.

  gate     on every row of every states file: ladder(x) == ladder(x, prune=False), the full scan of kernel.py's rescore, which
           is the pinned scorer of both heads. Batch sizes 1 to 16 are cycled. Also counted, and part of the gate: rows on which
           the ladder's token is not the two-pass head's (both promise the same full scan, so any such row is an error in one)
  work     16-token blocks per row: what the first pass leaves (= what the middle level reads), and what is left for BF16 rows
  time     as tpc/bench/head.py: 50 batches of real states per batch size in one CUDA graph, driven for --seconds, the
           implementations rotated over --rounds; then single calls for the tail. Only after the gate of that file has passed,
           and each timed batch is checked again first

    python -m tpc.bench.ladder run --caches cache/states_qwen3-4b.pt,cache/states_qwen3-4b_flores.pt [--m 1,8,16] [--rounds 3] [--seconds 5]
    python -m tpc.bench.ladder report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from statistics import median

from tpc.bench.common import RESULTS, Monitor, append, drive, each_call, environment, gpu_lock, graph_of, locked_clock, order, quantiles, run_id

OUT = RESULTS / "ladder_bench.jsonl"


def gate(ladder, plain, h) -> dict:
    import torch

    errors = other = invalid = i = 0
    m, left, native = 1, [], []
    while i < len(h):
        x = h[i:i + m].cuda()
        got = ladder(x).long().clone()
        native.append(ladder.cnt[:len(x)].sum(1).clone())
        left.append(ladder.cnt_mid[:len(x)].sum(1).clone())
        errors += int((got != ladder(x, prune=False).long()).sum())
        other += int((got != plain(x).long()).sum())
        invalid += int(((got < 0) | (got >= ladder.n)).sum())
        i, m = i + len(x), m % 16 + 1
    left, native = torch.cat(left).float(), torch.cat(native).float()
    q = lambda v: [float(v.mean())] + torch.quantile(v[:: max(1, len(v) // 50000)], torch.tensor([0.5, 0.9, 0.99], device=v.device)).tolist() + [float(v.max())]   # noqa: E731
    scans = int((native == ladder.subs).sum())
    return {"rows": len(h), "prune_errors": errors, "differs_from_two_pass": other, "invalid_ids": invalid,
            "first_pass_leaves": dict(zip(("mean", "p50", "p90", "p99", "max"), q(left))),
            "native_blocks": dict(zip(("mean", "p50", "p90", "p99", "max"), q(native))), "whole_scans": scans, "blocks_per_row": ladder.subs,
            "gate": "PASS" if not (errors or other or invalid) else "FAIL"}


def run(a) -> int:
    import torch

    from tpc.bench.head import BATCHES, batches
    from tpc.head.kernel import TwoPassHead
    from tpc.head.ladder import LadderHead

    rid, ms, ok = run_id("ladder"), [int(x) for x in a.m.split(",")], True
    with gpu_lock(), locked_clock(a.clock), torch.inference_mode():
        w = ladder = plain = None
        for path in a.caches.split(","):
            d = torch.load(path, map_location="cpu")
            if w is None:
                w = d["w"].cuda()
                t0 = time.time()
                ladder, plain = LadderHead(w, max_m=max(16, *ms)), TwoPassHead(w, max_m=max(16, *ms))
                fns = {"bf16": lambda x: torch.nn.functional.linear(x, w).float().argmax(-1), "two-pass": plain, "ladder": ladder}
                build_s = time.time() - t0
            elif not torch.equal(d["w"], w.cpu()):
                raise SystemExit(f"{path} holds another head than {a.caches.split(',')[0]}")
            h, src = d["h"].cuda(), d["src"]
            name = src.split(" of ")[-1].split(",")[0].replace(".jsonl", "")
            common = {"run_id": rid, "kind": "ladder_bench", "data": "captured", "states": src, "set": name, "n": w.shape[0], "k": w.shape[1],
                      "screen_bytes": plain.bytes_read, "mid_bytes": ladder.mid_bytes, "native_bytes": w.numel() * 2, "clock_locked_mhz": a.clock,
                      **environment()}
            g = gate(ladder, plain, h[:a.rows] if a.rows else h)
            append(a.out, {**common, "record": "gate", "build_s": round(build_s, 1), **g})
            print(f"{name}: {g['rows']} rows, {g['prune_errors']} differ from the full scan, {g['differs_from_two_pass']} from the two-pass head; blocks per row "
                  f"after the first pass {g['first_pass_leaves']['mean']:.1f}, left for BF16 rows {g['native_blocks']['mean']:.1f}   GATE {g['gate']}", flush=True)
            if g["gate"] != "PASS":
                ok = False
                print(f"{name}: the gate failed, nothing is timed on this file", flush=True)
                continue
            for m in ms:
                xs = batches(h, m)
                bad = sum(int((ladder(x).clone() != ladder(x, prune=False)).sum()) + int((plain(x).clone() != plain(x, prune=False)).sum()) for x in xs)
                if bad:
                    ok = False
                    print(f"{name} M={m}: GATE FAIL on the timed batches ({bad} tokens). Not timed.", flush=True)
                    continue
                graphs = {i: graph_of(lambda j, f=f: f(xs[j]), BATCHES) for i, f in fns.items()}
                drive(graphs["bf16"], BATCHES, 3.0)
                for rnd in range(a.rounds):
                    for impl in order(tuple(fns), rnd):
                        with Monitor() as mon:
                            drive(graphs[impl], BATCHES, 1.0)
                            calls, t0, t1 = drive(graphs[impl], BATCHES, a.seconds)
                        append(a.out, {**common, "record": "window", "m": m, "round": rnd, "impl": impl, "calls": calls,
                                       "us_per_call": (t1 - t0) / calls * 1e6, **mon.summary(t0, t1)})
                del graphs
                for impl, f in fns.items():
                    q = quantiles(each_call(lambda j, f=f: f(xs[j]), BATCHES, a.call_iters))
                    append(a.out, {**common, "record": "per_call", "m": m, "impl": impl, **{f"call_us_{k}": v for k, v in q.items()}})
            del d, h
    report(rid)
    print("GATE", "PASS" if ok else "FAIL")
    return int(not ok)


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    r0 = rows[0]
    print(f"\n{rid}  {r0['gpu_name']} ({r0['platform']})  head {r0['n']} x {r0['k']}  captured states ({r0['git_sha']})")
    print(f"first pass reads {r0['screen_bytes'] / 1e6:.0f} MB per step; the middle level stores {r0['mid_bytes'] / 1e6:.0f} MB more; the BF16 head is {r0['native_bytes'] / 1e6:.0f} MB")
    print(f"{'set':<14}{'rows':>8}{'gate':>6}  blocks of 16 tokens per row: {'after the first pass (mean / p50 / p99)':>42}{'left for BF16 rows (mean / p50 / p99)':>42}")
    for r in rows:
        if r["record"] == "gate":
            cell = lambda v: f"{v['mean']:.1f} / {v['p50']:.0f} / {v['p99']:.0f}"                                  # noqa: E731
            print(f"{r['set']:<14}{r['rows']:>8}{r['gate']:>6}{'':>30}{cell(r['first_pass_leaves']):>42}{cell(r['native_blocks']):>42}")
    timed = [r for r in rows if r["record"] == "window"]
    if timed:
        print(f"\n{'set':<14}{'M':>4} {'impl':<10}{'us/call':>10}{'range over rounds':>22}{'vs bf16':>9}{'vs two-pass':>13}   per call p50 / p95 / p99 (us)")
    for name in dict.fromkeys(r["set"] for r in timed):
        for m in dict.fromkeys(r["m"] for r in timed if r["set"] == name):
            win = {}
            for r in timed:
                if r["set"] == name and r["m"] == m:
                    win.setdefault(r["impl"], []).append(r["us_per_call"])
            per = {r["impl"]: r for r in rows if r["record"] == "per_call" and r["set"] == name and r["m"] == m}
            for impl, v in win.items():
                c = per.get(impl)
                tail = f"{c['call_us_p50']:8.1f} / {c['call_us_p95']:8.1f} / {c['call_us_p99']:8.1f}" if c else ""
                print(f"{name:<14}{m:>4} {impl:<10}{median(v):>10.1f}{f'[{min(v):.1f}, {max(v):.1f}]':>22}{median(win['bf16']) / median(v):>8.2f}x"
                      f"{median(win['two-pass']) / median(v):>12.2f}x   {tail}")
    ac = {r.get("ac_online_min") for r in timed}
    if timed:
        print("mains power in every timed window" if ac == {1} else f"POWER SOURCE: ac_online_min over the windows {sorted(map(str, ac))}: not evidence where 0")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--caches", help="states files of tpc.bench.states, separated by commas")
    p.add_argument("--rows", type=int, default=0, help="gate on the first rows of each file only (0: all)")
    p.add_argument("--m", default="1,8,16")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--call-iters", type=int, default=20)
    p.add_argument("--clock", type=int, help="pin the graphics clock at this many MHz (passwordless sudo nvidia-smi)")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--run", help="report: a run id (default: the latest)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run)
    if not a.caches:
        raise SystemExit("run needs --caches")
    sys.exit(run(a))


if __name__ == "__main__":
    main()
