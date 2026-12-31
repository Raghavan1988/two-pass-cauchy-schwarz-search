"""
GPU energy per unit of work, from runs that are already recorded. No GPU, no new record: every number printed here is
arithmetic on fields of results/e2e.jsonl (and the copies under results/cloud/), so it can be recomputed by hand.

    energy of a run          power_w_mean * wall_s      the mean of the GPU power samples (10 Hz) in the request window, times
                                                         the length of that window
    joules per output token  energy / output_tokens
    joules per correct answer  energy / correct

What it is not: the wall socket. It is the GPU alone as NVML reports it (no CPU, memory, fans, power supply losses), and NVML's
power reading is itself only good to a few percent. tpc.bench.power_check compares it with the GPU's energy counter.
Only timed runs count: valid, not a verify run, on mains for every sample. Kernel benchmarks print their own energy column
(tpc.bench.turned report, tpc.bench.faiss_cmp report).

    python -m tpc.bench.energy report [--series <id>] [--files results/e2e.jsonl,...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from tpc.bench.common import RESULTS


def load(files: list[Path]) -> tuple[dict, dict]:
    """Timed, valid runs on mains per series, and every record per series (the verify runs are what the gates refer to)."""
    series, every = {}, {}
    for f in files:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "e2e" and r.get("series"):
                every.setdefault(r["series"], []).append(r)
            if r.get("kind") != "e2e" or r.get("verify") or not r.get("valid") or r.get("ac_online_min") == 0:
                continue
            if r.get("power_w_mean") is None or not r.get("output_tokens") or not r.get("series"):
                continue
            series.setdefault(r["series"], []).append(r)
    return series, every


def report(a) -> None:
    files = [Path(f) for f in a.files.split(",")] if a.files else [RESULTS / "e2e.jsonl", *sorted((RESULTS / "cloud").glob("*/e2e.jsonl"))]
    from tpc.e2e.run import PINNED, latest_gates, series_gate

    files = [f for f in files if f.exists()]
    series, every = load(files)
    gates = {}
    for f in files:                                                  # the gate records lie next to each record file
        gates.update(latest_gates(f.with_name("e2e_replay.jsonl")))
    for sid, recs in series.items():
        if a.series and sid != a.series:
            continue
        arms = {}
        for r in recs:
            e = r["power_w_mean"] * r["wall_s"]
            arms.setdefault(r["arm"], []).append((e / r["output_tokens"], e / r["correct"] if r.get("correct") else None, r["power_w_mean"], r["tokens_per_s"]))
        if "stock" not in arms or (len(arms) < 2 and not a.series):
            continue
        verdict, said = series_gate(every[sid], gates)
        if verdict == "FAIL":                                        # a failed gate yields no number
            print(f"\n{sid}: {said}. No energy figures are printed for it.")
            continue
        r0 = recs[0]
        spec = "draft model" if "speculative" in (r0.get("serve_args") or "") else "no draft model"
        print(f"\n{sid}  {r0['gpu_name']} ({r0['platform']})  {r0['model']}, {spec}  {r0.get('trace') or 'trace not recorded'}, {r0['requests']} requests, "
              f"concurrency {r0['concurrency']}")
        if any(arm in PINNED for arm in arms):
            print(said)
        print(f"{'head':<17}{'runs':>5}{'GPU watts':>11}{'tokens/s':>10}{'J per token':>13}{'range':>19}{'vs stock':>10}{'J per correct answer':>22}{'range':>17}{'vs stock':>10}")
        base = arms["stock"]
        bt, bc = median(v[0] for v in base), median(v[1] for v in base) if all(v[1] for v in base) else None
        for arm, v in arms.items():
            jt, jc = [x[0] for x in v], [x[1] for x in v if x[1]]
            line = (f"{arm:<17}{len(v):>5}{median(x[2] for x in v):>11.1f}{median(x[3] for x in v):>10.1f}{median(jt):>13.4f}"
                    f"{f'{min(jt):.4f} to {max(jt):.4f}':>19}{100 * (median(jt) / bt - 1):>+9.1f}%")
            if jc and bc:
                line += f"{median(jc):>22.2f}{f'{min(jc):.2f} to {max(jc):.2f}':>17}{100 * (median(jc) / bc - 1):>+9.1f}%"
            print(line)
    print("\nenergy = mean sampled GPU power x length of the request window; the GPU alone, as NVML reports it. Medians over the timed runs of a series.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("report",))
    p.add_argument("--series")
    p.add_argument("--files", help="comma-separated record files (default: results/e2e.jsonl and results/cloud/*/e2e.jsonl)")
    report(p.parse_args())


if __name__ == "__main__":
    main()
