"""
Greedy speculative verification with an exact head, on real hidden states.

  step time    A verification step asks the target's head for n + 1 argmaxes at consecutive positions of one sequence
               (n draft tokens and one bonus token). Timed: the BF16 head and the Triton two-pass head on such windows.
               The kernel does not use the draft token (the seed study found no gain from it): this is what the head as it
               stands gives a verification step. Gate: on every timed window the kernel's tokens equal its own full scan
               (`prune_errors` in the record), checked before the window is timed.
  seed study   Plain PyTorch, counts not time. The floor is the exact score of one known candidate; every vocabulary row
               whose upper bound lies below it is ruled out. Counted: how many of the N rows still need a native score when
               the floor comes from the first pass's leader (the head as it is), from a right draft token alone (no leader
               search), or from a wrong draft token alone (the runner-up, or a random token).
               Gate: every variant returns the same targets as the full native scan.

    python -m tpc.bench.spec run --cache cache/states_qwen3-4b.pt [--drafts 1,3,5,7] [--rounds 3] [--seconds 3] [--rows 256]
    python -m tpc.bench.spec report [--run-id <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
from statistics import median

from tpc.bench.common import RESULTS, Monitor, append, drive, environment, gpu_lock, graph_of, locked_clock, order, run_id

OUT = RESULTS / "spec_bench.jsonl"
WINDOWS = 50


def windows(h, seq, m: int):
    """WINDOWS runs of m consecutive positions, each inside one sequence. Fixed seed."""
    import torch

    g = torch.Generator().manual_seed(m)
    starts = (seq[: len(seq) - m + 1] == seq[m - 1:]).nonzero()[:, 0]
    pick = starts[torch.randperm(len(starts), generator=g)[:WINDOWS]]
    return [h[int(i):int(i) + m].contiguous() for i in pick]


def seed_study(w, h, rows: int) -> tuple[list[dict], int]:
    import torch

    from tpc.linear import LinearIndex

    idx = LinearIndex(w)
    x = h[:: max(1, len(h) // rows)][:rows]
    top2 = torch.cat([idx.reference(c, 2) for c in x.split(16)])
    truth, second = top2[:, 0], top2[:, 1]
    rnd = torch.randint(0, idx.n, truth.shape, device=truth.device, generator=torch.Generator(device=truth.device).manual_seed(0))
    variants = {"screen leader (the head as it is)": (None, True), "right draft + screen leader": (truth, True), "right draft alone": (truth, False),
                "wrong draft alone: the runner-up": (second, False), "wrong draft alone: a random token": (rnd, False)}
    out, bad = [], 0
    for name, (draft, leaders) in variants.items():
        n_exact, wrong = [], 0
        for i in range(0, len(x), 16):
            sel = idx.search(x[i:i + 16], 1, method="seeded", extra=None if draft is None else draft[i:i + 16, None], leaders=leaders)
            wrong += int((sel.ids[:, 0] != truth[i:i + 16]).sum())
            n_exact.append(sel.n_exact)
        e = torch.cat(n_exact).double()
        bad += wrong
        out.append({"variant": name, "rows": len(x), "wrong_targets": wrong, "native_rows_mean": float(e.mean()), "native_rows_p50": float(e.quantile(0.5)),
                    "native_rows_p95": float(e.quantile(0.95)), "native_rows_max": float(e.max()), "n": idx.n})
    return out, bad


def run(a) -> int:
    import torch

    from tpc.bench.head import build

    rid = run_id("spec")
    d = torch.load(a.cache)
    with gpu_lock(), locked_clock(a.clock), torch.inference_mode():
        h, w, seq, src = d["h"].cuda(), d["w"].cuda(), d["seq"], d["src"]
        common = {"run_id": rid, "kind": "spec_bench", "states": src, "n": w.shape[0], "k": w.shape[1], "clock_locked_mhz": a.clock, **environment()}
        drafts = [int(x) for x in a.drafts.split(",")]
        head, fns = build(w, 64, 32, max(drafts) + 1, False)
        bad = 0
        for n in drafts:
            xs = windows(h, seq, n + 1)
            errors = sum(int((head(x).long() != head(x, prune=False).long()).sum()) for x in xs)
            bad += errors
            print(f"drafts {n}: GATE {'FAIL' if errors else 'PASS'} ({errors} kernel prune errors on {len(xs)} windows)", flush=True)
            if errors:
                continue                                                # a setting whose gate fails is not timed
            graphs = {i: graph_of(lambda j, f=fns[i]: f(xs[j]), len(xs)) for i in fns}
            for rnd in range(a.rounds):
                for impl in order(tuple(fns), rnd):
                    with Monitor() as mon:
                        drive(graphs[impl], len(xs), 1.0)
                        calls, t0, t1 = drive(graphs[impl], len(xs), a.seconds)
                    append(OUT, {**common, "record": "step", "drafts": n, "rows": n + 1, "round": rnd, "impl": impl, "prune_errors": errors,
                                 "us_per_step": (t1 - t0) / calls * 1e6, **mon.summary(t0, t1)})
            del graphs
        study, wrong = seed_study(w, h, a.rows)
        for rec in study:
            append(OUT, {**common, "record": "seed", **rec})
    report(rid)
    print("GATE", "FAIL" if bad or wrong else "PASS", f"(kernel prune errors {bad}, wrong targets in the seed study {wrong})")
    return int(bool(bad or wrong))


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    r0 = rows[0]
    print(f"\n{rid}  {r0['gpu_name']} ({r0['platform']})  head {r0['n']} x {r0['k']}  {r0['states']}")
    print("verification step = head over n drafts + 1 bonus position, consecutive positions of one sequence")
    print(f"{'drafts':>6} {'rows':>4} {'bf16 us':>9} {'two-pass us':>12} {'speed-up':>9} {'saved us':>9}")
    for n in dict.fromkeys(r["drafts"] for r in rows if r["record"] == "step"):
        t = {i: median(r["us_per_step"] for r in rows if r["record"] == "step" and r["drafts"] == n and r["impl"] == i) for i in ("bf16", "two-pass")}
        print(f"{n:>6} {n + 1:>4} {t['bf16']:>9.1f} {t['two-pass']:>12.1f} {t['bf16'] / t['two-pass']:>8.2f}x {t['bf16'] - t['two-pass']:>9.1f}")
    print(f"\nvocabulary rows that need a native score, of {r0['n']} (plain PyTorch two-pass search, top-1)")
    print(f"{'where the floor comes from':<36} {'mean':>9} {'p50':>7} {'p95':>8} {'max':>8} {'wrong targets':>14}")
    for r in rows:
        if r["record"] == "seed":
            print(f"{r['variant']:<36} {r['native_rows_mean']:>9.1f} {r['native_rows_p50']:>7.0f} {r['native_rows_p95']:>8.0f} {r['native_rows_max']:>8.0f} "
                  f"{r['wrong_targets']:>8}/{r['rows']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--cache")
    p.add_argument("--drafts", default="1,3,5,7")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--rows", type=int, default=256, help="states in the seed study")
    p.add_argument("--clock", type=int)
    p.add_argument("--run-id", "--run", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run_id)
    if not a.cache:
        p.error("run needs --cache <states file of tpc.bench.states>")
    sys.exit(run(a))


if __name__ == "__main__":
    main()
