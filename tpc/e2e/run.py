"""
tpc/e2e/run.py — PURPOSE
========================
End-to-end latency of vLLM 0.35.0 with and without the two-pass output head, on the fixed request trace.

  stock      vllm serve <model>                    the head vLLM ships: a full matmul over the vocabulary, then argmax
  two-pass   the same command with TPC_HEAD=1      tpc/head/plugin/ swaps in the Triton head for plain greedy batches

Each arm gets a fresh server. Arms alternate and the order flips every round, so drift hits both alike. Per request the
client records TTFT and TPOT (tpc/e2e/client.py); inside the server a timer plugin records every decode step on the GPU's
clock. The head only shortens the decode step, so expect TPOT to move and TTFT (mostly prompt processing) to stay.

Checks made before any timing is read, and stored in the record:
  no request failed;   the two-pass server used the kernel (its stats file counts kernel steps and fallbacks).
--verify adds one more server with TPC_HEAD_VERIFY=1: vLLM's own head runs next to the kernel on every step and different
tokens are counted. That run is for correctness only and is never timed.

    python -m tpc.e2e.run run --model Qwen/Qwen3-4B [--requests 64] [--concurrency 8] [--rounds 2] [--max-tokens 256] [--verify]
    python -m tpc.e2e.run report [--series <id>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import median

from tpc.bench.common import REPO, RESULTS, Monitor, append, environment, gpu_lock, locked_clock, quantiles, run_id

OUT = RESULTS / "e2e.jsonl"
TRACE = REPO / "traces" / "gsm8k_200.jsonl"
ARMS = ("stock", "two-pass")


def decode_steps(path: Path, batch: int) -> list[float]:
    """Step periods (ms) of pure decode steps at the full batch that follow another one."""
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    ok = [r["n"] == batch and r["tokens"] == batch for r in rows]
    return [r["period_ms"] for i, r in enumerate(rows) if i and ok[i] and ok[i - 1] and not r["after_flush"] and r["period_ms"] is not None]


def one(a, arm: str, series: str, rnd: int, items: list[dict], verify: bool = False) -> dict:
    from tpc.e2e import client, server

    rid = run_id(f"e2e-{arm}" + ("-verify" if verify else ""))
    raw = RESULTS / "raw" / rid
    raw.mkdir(parents=True)
    stats, steps = raw / "head_stats.json", raw / "steps.jsonl"
    head = arm == "two-pass"
    with server.serving(a.model, a.port, raw / "server.log", head, stats, verify, steps, tuple(a.serve_args.split()) if a.serve_args else (),
                        a.max_model_len, a.gpu_memory) as (url, startup_s):
        client.warm_up(url, items, min(len(items), a.concurrency))
        with Monitor() as mon:
            t0 = time.perf_counter()
            recs, wall = client.replay(url, items, a.concurrency, a.mode, a.max_tokens)
            t1 = time.perf_counter()
        time.sleep(1.0)
    with open(raw / "requests.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    good = [r for r in recs if not r["error"] and r["ttft_ms"] is not None]
    st = json.loads(stats.read_text()) if stats.exists() else {}
    period = decode_steps(steps, a.concurrency)
    tokens = sum(r["completion_tokens"] or 0 for r in recs)
    why = [w for bad, w in ((len(good) != len(recs), f"{len(recs) - len(good)} requests failed"),
                            (head and not st.get("two_pass_steps"), "the two-pass server never used the kernel")) if bad]
    rec = {"run_id": rid, "series": series, "kind": "e2e", "arm": arm, "verify": verify, "round": rnd, "valid": not why, "why_invalid": why,
           "model": a.model, "requests": len(recs), "concurrency": a.concurrency, "mode": a.mode, "max_tokens": a.max_tokens, "serve_args": a.serve_args,
           "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(), "startup_s": round(startup_s, 1), "wall_s": wall, "output_tokens": tokens,
           "tokens_per_s": tokens / wall, "clock_locked_mhz": a.clock,
           **{f"ttft_ms_{k}": v for k, v in quantiles([r["ttft_ms"] for r in good]).items()},
           **{f"tpot_ms_{k}": v for k, v in quantiles([r["tpot_ms"] for r in good if r["tpot_ms"] is not None]).items()},
           "decode_steps": len(period), "step_ms_median": median(period) if period else None,
           "step_ms_p95": quantiles(period)["p95"] if period else None,
           "two_pass_steps": st.get("two_pass_steps"), "fallback_steps": st.get("fallback_steps"), "verify_mismatches": st.get("verify_mismatches"),
           "answers": {r["id"]: r["text_sha256"] for r in recs}, **mon.summary(t0, t1), **environment()}
    append(OUT, rec)
    step = f"{rec['step_ms_median']:.3f}" if period else "n/a"
    print(f"{rid} {'valid' if not why else 'INVALID: ' + '; '.join(why)}  TTFT p50 {rec.get('ttft_ms_p50', 0):.1f} ms  TPOT p50 {rec.get('tpot_ms_p50', 0):.3f} ms  "
          f"step {step} ms  {rec['tokens_per_s']:.0f} tok/s  kernel steps {rec['two_pass_steps']} fallbacks {rec['fallback_steps']}"
          + (f"  verify mismatches {rec['verify_mismatches']}" if verify else ""), flush=True)
    return rec


def run(a) -> int:
    series = run_id("e2e")
    items = [json.loads(x) for x in TRACE.read_text().splitlines()][:a.requests]
    ok = True
    with gpu_lock(), locked_clock(a.clock):
        for rnd in range(a.rounds):
            for arm in (ARMS if rnd % 2 == 0 else ARMS[::-1]):
                ok &= one(a, arm, series, rnd, items)["valid"]
        if a.verify:
            v = one(a, "two-pass", series, -1, items, verify=True)
            ok &= v["valid"] and v["verify_mismatches"] == 0
    report(series)
    return int(not ok)


def report(series: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    series = series or rows[-1]["series"]
    rows = [r for r in rows if r["series"] == series]
    if not rows:
        raise SystemExit(f"no records for {series}")
    r0 = rows[0]
    print(f"\n{series}  {r0['gpu_name']} ({r0['platform']})  {r0['model']}  vLLM {r0['vllm']}  {r0['requests']} requests, {r0['mode']} loop, "
          f"concurrency {r0['concurrency']}, up to {r0['max_tokens'] or 'trace'} tokens")
    timed = [r for r in rows if not r["verify"]]
    print(f"{'arm':<9} {'runs':>4} {'TTFT p50':>9} {'TTFT p95':>9} {'TPOT p50':>9} {'TPOT p95':>9} {'step ms':>8} {'tok/s':>7}   kernel steps / fallbacks")
    mid = {}
    for arm in ARMS:
        sel = [r for r in timed if r["arm"] == arm and r["valid"]]
        if not sel:
            continue
        m = {k: median(r[k] for r in sel if r.get(k) is not None) if any(r.get(k) is not None for r in sel) else None
             for k in ("ttft_ms_p50", "ttft_ms_p95", "tpot_ms_p50", "tpot_ms_p95", "step_ms_median", "tokens_per_s")}
        mid[arm] = m
        step = f"{m['step_ms_median']:8.3f}" if m["step_ms_median"] is not None else f"{'n/a':>8}"
        used = f"{sum(r['two_pass_steps'] or 0 for r in sel)} / {sum(r['fallback_steps'] or 0 for r in sel)}" if arm == "two-pass" else ""
        print(f"{arm:<9} {len(sel):>4} {m['ttft_ms_p50']:>9.1f} {m['ttft_ms_p95']:>9.1f} {m['tpot_ms_p50']:>9.3f} {m['tpot_ms_p95']:>9.3f} {step} "
              f"{m['tokens_per_s']:>7.0f}   {used}")
    if len(mid) == 2:
        s, t = mid["stock"], mid["two-pass"]
        spans = {}
        for k, label in (("tpot_ms_p50", "TPOT p50"), ("tpot_ms_p95", "TPOT p95"), ("ttft_ms_p50", "TTFT p50"), ("step_ms_median", "decode step"),
                         ("tokens_per_s", "tokens/s")):
            v = {arm: [r[k] for r in timed if r["arm"] == arm and r["valid"] and r.get(k) is not None] for arm in ARMS}
            if not v["stock"] or not v["two-pass"]:
                continue
            apart = max(v["two-pass"]) < min(v["stock"]) or min(v["two-pass"]) > max(v["stock"])
            spans[label] = f"{(t[k] / s[k] - 1) * 100:+.1f}%" + ("" if apart else " (runs overlap: not a measured difference)")
        print("two-pass against stock: " + ", ".join(f"{k} {v}" for k, v in spans.items()))
        if min(len([r for r in timed if r["arm"] == arm and r["valid"]]) for arm in ARMS) < 2:
            print("  ONE run per arm: the run-to-run spread is unknown, so treat these changes as indications only")
        same = lambda x, y: sum(x["answers"][i] == y["answers"].get(i) for i in x["answers"])           # noqa: E731
        pairs = {"stock against two-pass": [(x, y) for x in timed for y in timed if x["arm"] == "stock" and y["arm"] == "two-pass"],
                 "stock against stock": [(x, y) for x in timed for y in timed if x["arm"] == y["arm"] == "stock" and x["round"] < y["round"]],
                 "two-pass against two-pass": [(x, y) for x in timed for y in timed if x["arm"] == y["arm"] == "two-pass" and x["round"] < y["round"]]}
        print("answers with identical text: " + "; ".join(f"{k} {sum(same(x, y) for x, y in v)} of {sum(len(x['answers']) for x, _ in v)}"
                                                           for k, v in pairs.items() if v))
        print("  (batches form differently from run to run, so texts differ between two runs of the SAME arm too: the verify count is the evidence)")
    for r in rows:
        if r["verify"]:
            print(f"verify run: {r['two_pass_steps']} kernel steps, {r['verify_mismatches']} tokens differ from vLLM's own head")
        if not r["valid"]:
            print(f"INVALID {r['run_id']}: {'; '.join(r['why_invalid'])}")
    clocks = [r["clock_mhz_mean"] for r in timed if r.get("clock_mhz_mean") is not None]
    if clocks:
        print(f"graphics clock {min(clocks):.0f} to {max(clocks):.0f} MHz ({'locked at ' + str(r0['clock_locked_mhz']) if r0.get('clock_locked_mhz') else 'not locked'})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--mode", choices=("closed", "open"), default="closed")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory", type=float, default=0.85)
    p.add_argument("--serve-args", default="", help="extra arguments for `vllm serve`, in one string")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--clock", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--series")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.series)
    sys.exit(run(a))


if __name__ == "__main__":
    main()
