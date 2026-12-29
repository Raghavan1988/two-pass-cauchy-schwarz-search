"""
tpc/e2e/run.py — PURPOSE
========================
End-to-end latency and answer accuracy of vLLM 0.35.0 with different output heads, on a fixed request trace.

  stock         vllm serve <model>                 the head vLLM ships: a full BF16 matmul over the vocabulary, then its sampler
  two-pass      the same with TPC_HEAD=1           tpc/head/plugin/ swaps in the Triton two-pass head for plain greedy batches
  marlin-int4   the same with TPC_HEAD=marlin-int4 COMPARISON ARM, NOT EXACT: vLLM's Marlin INT4 GEMM over a round-to-nearest
                                                   4-bit copy of the head, through the same plugin short cut. It may pick
                                                   another token, which is why its answers are scored
  bf16-direct   the same with TPC_HEAD=bf16        CONTROL: the plain BF16 matmul and argmax through the same short cut, to
                                                   separate what a kernel saves from what skipping vLLM's sampler saves

Each run gets a fresh server. The order of the arms rotates from round to round, so drift hits all alike. Per request the
client records TTFT and TPOT (tpc/e2e/client.py); inside the server a timer plugin records every decode step on the GPU's
clock. A head only shortens the decode step, so expect TPOT to move and TTFT (mostly prompt processing) to stay.

Checks made before any timing is read, and stored in the record:
  no request failed;   a plugin arm really used its head: the plugin's counters are read after the warm-up and after the
  measured requests (each time after one closing request that makes the plugin write them), and the difference is the
  measured window. `head_rows` is the number of tokens the arm's head produced in that window, next to `output_tokens`.
--verify-arms adds one more server per named arm with TPC_HEAD_VERIFY=1: vLLM's own head runs next to the arm's head on
every step and different tokens are counted, over the measured requests only (warm-up is subtracted). Those runs are for
correctness and accuracy and are never timed. For two-pass any different token fails the run. For marlin-int4 the count is
the result. The answers of a verify run come from the arm's own head.

When the trace has reference answers, every run is also scored (tpc/e2e/score.py).

    python -m tpc.e2e.run run --model Qwen/Qwen3-4B [--trace traces/gsm8k_200.jsonl] [--requests 64] [--concurrency 8] [--rounds 2]
                              [--max-tokens 256] [--arms stock,two-pass] [--verify | --verify-arms two-pass,marlin-int4]
    python -m tpc.e2e.run report [--series <id>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from statistics import median

from tpc.bench.common import REPO, RESULTS, Monitor, append, environment, gpu_lock, locked_clock, order, quantiles, run_id
from tpc.e2e import score

OUT = RESULTS / "e2e.jsonl"
TRACE = REPO / "traces" / "gsm8k_200.jsonl"
HEAD = {"stock": None, "two-pass": "1", "marlin-int4": "marlin-int4", "bf16-direct": "bf16"}       # arm -> TPC_HEAD
ARMS = tuple(HEAD)
SAME_TOKEN = ("two-pass", "bf16-direct")                 # arms that must give vLLM's token: a verify mismatch fails the run
METRICS = (("tpot_ms_p50", "TPOT p50"), ("tpot_ms_p95", "TPOT p95"), ("ttft_ms_p50", "TTFT p50"), ("step_ms_median", "decode step"),
           ("tokens_per_s", "tokens/s"))


def decode_steps(path: Path, batch: int) -> list[float]:
    """Step periods (ms) of pure decode steps at the full batch that follow another one."""
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    ok = [r["n"] == batch and r["tokens"] == batch for r in rows]
    return [r["period_ms"] for i, r in enumerate(rows) if i and ok[i] and ok[i - 1] and not r["after_flush"] and r["period_ms"] is not None]


def _early_stops(r: dict) -> int:
    """
    Requests that produced their end token before the token limit. vLLM runs one more step for such a request before the stop is
    noticed, and discards it. A request whose end token is its last allowed token gets no such step.
    """
    at_limit = r.get("stops_at_limit")
    if at_limit is None:                                              # records written before the field existed
        raw = RESULTS / "raw" / r["run_id"] / "requests.jsonl"
        rows = [json.loads(x) for x in raw.read_text().splitlines()] if raw.exists() else []
        at_limit = sum(q["finish_reason"] == "stop" and q["completion_tokens"] >= (r["max_tokens"] or 1 << 30) for q in rows)
    return r["requests"] - (r.get("length_stops") or 0) - at_limit


def _complete(r: dict, rows_key: str) -> bool:
    """True when the head handled one row for every generated token and one for every discarded step, and nothing else."""
    return r[rows_key] == r["output_tokens"] + _early_stops(r)


def _covered(r: dict, rows_key: str) -> str:
    early = _early_stops(r)
    if _complete(r, rows_key):
        return f"all {r['output_tokens']} generated tokens, plus one discarded step for each of the {early} requests that stopped before the token limit"
    return f"the run generated {r['output_tokens']} tokens and {early} requests stopped before the token limit: NOT the expected count"


def _stats(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def one(a, arm: str, series: str, rnd: int, items: list[dict], trace: Path, verify: bool = False) -> dict:
    from tpc.e2e import client, server

    rid = run_id(f"e2e-{arm}" + ("-verify" if verify else ""))
    raw = RESULTS / "raw" / rid
    raw.mkdir(parents=True)
    stats, steps, log = raw / "head_stats.json", raw / "steps.jsonl", raw / "server.log"
    head = HEAD[arm]
    with server.serving(a.model, a.port, log, head, stats, verify, steps, tuple(a.serve_args.split()) if a.serve_args else (),
                        a.max_model_len, a.gpu_memory) as (url, startup_s):
        client.warm_up(url, items, min(len(items), a.concurrency))
        client.close_out(url)                                        # the plugin writes its counters: all of it so far is warm-up
        warm = _stats(stats)
        with Monitor() as mon:
            t0 = time.perf_counter()
            recs, wall = client.replay(url, items, a.concurrency, a.mode, a.max_tokens)
            t1 = time.perf_counter()
        client.close_out(url)                                        # and again: the counters now cover every measured step
        time.sleep(1.0)
    gold = {it["id"]: it["gold"] for it in items if it.get("gold") is not None}
    for r in recs:
        if r["id"] in gold:
            r["answer"], r["correct"] = score.answer(r["text"]), score.correct(r["text"], gold[r["id"]])
    with open(raw / "requests.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    good = [r for r in recs if not r["error"] and r["ttft_ms"] is not None]
    scored = [r for r in recs if "correct" in r]
    limit = {i["id"]: a.max_tokens or i.get("max_tokens") or 1 << 30 for i in items}       # the token limit each request ran under
    st = _stats(stats)
    window = {k: st[k] - (warm.get(k) or 0) if st.get(k) is not None else None
              for k in ("two_pass_steps", "two_pass_rows", "fallback_steps", "verify_rows", "verify_mismatches")}
    if window["fallback_steps"]:
        window["fallback_steps"] -= 1                                # the closing request itself
    period = decode_steps(steps, a.concurrency)
    tokens = sum(r["completion_tokens"] or 0 for r in recs)
    kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log.read_text(errors="replace"))
    why = [w for bad, w in ((len(good) != len(recs), f"{len(recs) - len(good)} requests failed"),
                            (bool(head) and not window["two_pass_rows"], f"the {arm} server never used its head")) if bad]
    rec = {"run_id": rid, "series": series, "kind": "e2e", "arm": arm, "head": st.get("head") or ("stock" if not head else arm), "verify": verify,
           "round": rnd, "valid": not why, "why_invalid": why, "model": a.model, "requests": len(recs), "concurrency": a.concurrency, "mode": a.mode,
           "max_tokens": a.max_tokens, "serve_args": a.serve_args, "trace": trace.name, "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
           "startup_s": round(startup_s, 1), "wall_s": wall, "output_tokens": tokens, "tokens_per_s": tokens / wall, "clock_locked_mhz": a.clock,
           "kv_cache_tokens": int(kv.group(1).replace(",", "")) if kv else None,
           **{f"ttft_ms_{k}": v for k, v in quantiles([r["ttft_ms"] for r in good]).items()},
           **{f"tpot_ms_{k}": v for k, v in quantiles([r["tpot_ms"] for r in good if r["tpot_ms"] is not None]).items()},
           "decode_steps": len(period), "step_ms_median": median(period) if period else None,
           "step_ms_p95": quantiles(period)["p95"] if period else None,
           "two_pass_steps": window["two_pass_steps"], "fallback_steps": window["fallback_steps"], "head_rows": window["two_pass_rows"],
           "head_rows_warmup": warm.get("two_pass_rows"), "verify_rows": window["verify_rows"] if verify else None,
           "verify_mismatches": window["verify_mismatches"] if verify else None,
           "scored": len(scored), "correct": sum(r["correct"] for r in scored), "no_answer": sum(r["answer"] is None for r in scored),
           "length_stops": sum(r["finish_reason"] == "length" for r in recs),
           "stops_at_limit": sum(r["finish_reason"] == "stop" and r["completion_tokens"] >= limit.get(r["id"], 1 << 30) for r in recs), "wrong_ids": [r["id"] for r in scored if not r["correct"]],
           "answers": {r["id"]: r["text_sha256"] for r in recs}, **mon.summary(t0, t1), **environment()}
    append(OUT, rec)
    step = f"{rec['step_ms_median']:.3f}" if period else "n/a"
    acc = f"  correct {rec['correct']}/{rec['scored']}" if scored else ""
    print(f"{rid} {'valid' if not why else 'INVALID: ' + '; '.join(why)}  TTFT p50 {rec.get('ttft_ms_p50', 0):.1f} ms  TPOT p50 {rec.get('tpot_ms_p50', 0):.3f} ms  "
          f"step {step} ms  {rec['tokens_per_s']:.0f} tok/s  KV {rec['kv_cache_tokens']}  head rows {rec['head_rows']} of {tokens} tokens, "
          f"fallbacks {rec['fallback_steps']}{acc}"
          + (f"  verify: {rec['verify_mismatches']} of {rec['verify_rows']} compared tokens differ" if verify else ""), flush=True)
    return rec


def run(a) -> int:
    trace = Path(a.trace)
    arms = [x for x in a.arms.split(",") if x]
    checks = [x for x in a.verify_arms.split(",") if x] if a.verify_arms else (["two-pass"] if a.verify else [])
    unknown = [x for x in arms + checks if x not in HEAD] + [x for x in checks if x == "stock"]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}: timed arms are {list(HEAD)}, verify arms are those except stock")
    series = run_id("e2e")
    items = [json.loads(x) for x in trace.read_text().splitlines()][:a.requests]
    ok = True
    with gpu_lock(), locked_clock(a.clock):
        for rnd in range(a.rounds):
            for arm in order(arms, rnd):
                ok &= one(a, arm, series, rnd, items, trace)["valid"]
        for arm in checks:
            v = one(a, arm, series, -1, items, trace, verify=True)
            ok &= v["valid"] and (arm not in SAME_TOKEN or v["verify_mismatches"] == 0)
    report(series)
    return int(not ok)


def _compare(timed: list[dict], mid: dict, base: str, arm: str) -> str:
    out = []
    for k, label in METRICS:
        v = {x: [r[k] for r in timed if r["arm"] == x and r["valid"] and r.get(k) is not None] for x in (base, arm)}
        if not v[base] or not v[arm]:
            continue
        apart = max(v[arm]) < min(v[base]) or min(v[arm]) > max(v[base])
        out.append(f"{label} {(mid[arm][k] / mid[base][k] - 1) * 100:+.1f}%" + ("" if apart else " (runs overlap: not a measured difference)"))
    return f"{arm} against {base}: " + ", ".join(out)


def replay(a) -> int:
    """
    Explains the tokens of a verify run on which the two-pass head and vLLM's own head disagreed. The plugin saves every such step
    (`mismatches.pt` next to the run's counters). Each case is scored again on the CPU, over the whole vocabulary, with the pinned
    native scorer of tpc/arith.py (exact products, fixed tree sum, one rounding, lower id on a tie) and in FP64.

    GATE PASS means the two-pass head returned the pinned scorer's token in every case. The disagreement is then one of arithmetic:
    vLLM's matmul adds in another order and rounds a score the other way. GATE FAIL means a candidate was ruled out wrongly.
    """
    import torch

    from tpc.arith import Arith, native_dot, rank

    path = RESULTS / "raw" / a.run / "mismatches.pt"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: the run had no mismatch, or it was not a two-pass verify run")
    cases = torch.load(path, map_location="cpu")
    d = torch.load(a.cache, map_location="cpu")
    w, ar, rid, same = d["w"], Arith.for_dtype(d["w"].dtype), run_id("e2ereplay"), 0
    out = RESULTS / "e2e_replay.jsonl"
    for n, c in enumerate(cases):
        x = c["x"][c["row"]][None]
        acc = native_dot(x, w, ar)[0]                                  # exact products, fixed tree sum: before the rounding
        score = ar.round(acc).float()                                  # the pinned native score
        pick = int(rank(score, 1)[0])
        exact = torch.cat([w[i:i + 16384].double() @ x[0].double() for i in range(0, len(w), 16384)])
        ours, ref = c["ours"], c["ref"]
        same += pick == ours
        rec = {"run_id": rid, "kind": "e2e_mismatch_replay", "source_run": a.run, "case": n, "batch": c["m"], "row": c["row"],
               "two_pass_token": ours, "vllm_token": ref, "pinned_token": pick, "fp64_token": int(exact.argmax()),
               "two_pass_equals_pinned": pick == ours, "tied_at_the_top": (score == score.max()).nonzero()[:, 0].tolist(),
               "pinned_score": {"two_pass": float(score[ours]), "vllm": float(score[ref])},
               "before_rounding": {"two_pass": float(acc[ours]), "vllm": float(acc[ref])},
               "fp64_score": {"two_pass": float(exact[ours]), "vllm": float(exact[ref])},
               "vllm_logits": {"two_pass": c["ref_logits"][1], "vllm": c["ref_logits"][0]}, "weights": d["src"], **environment()}
        append(out, rec)
        print(f"case {n}: two-pass {ours}, vLLM {ref}, pinned scorer {pick}, FP64 {rec['fp64_token']} | before rounding {acc[ours]:.6f} against "
              f"{acc[ref]:.6f} | pinned {score[ours]:g} against {score[ref]:g} | vLLM's logits {c['ref_logits'][1]:g} against {c['ref_logits'][0]:g}")
    ok = same == len(cases)
    print(f"{rid}: {'GATE PASS' if ok else 'GATE FAIL'}: the two-pass head equals the pinned native scorer in {same} of {len(cases)} cases of {a.run}")
    return int(not ok)


def report(series: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    series = series or rows[-1]["series"]
    rows = [r for r in rows if r["series"] == series]
    if not rows:
        raise SystemExit(f"no records for {series}")
    r0 = rows[0]
    print(f"\n{series}  {r0['gpu_name']} ({r0['platform']})  {r0['model']}  vLLM {r0['vllm']}  {r0['requests']} requests of "
          f"{r0.get('trace', TRACE.name)}, {r0['mode']} loop, concurrency {r0['concurrency']}, up to {r0['max_tokens'] or 'trace'} tokens")
    timed = [r for r in rows if not r["verify"]]
    arms = [x for x in ARMS if any(r["arm"] == x and r["valid"] for r in timed)]
    print(f"{'arm':<12} {'runs':>4} {'TTFT p50':>9} {'TTFT p95':>9} {'TPOT p50':>9} {'TPOT p95':>9} {'step ms':>8} {'tok/s':>7} {'KV tokens':>10}   tokens from the arm's head")
    mid = {}
    for arm in arms:
        sel = [r for r in timed if r["arm"] == arm and r["valid"]]
        m = {k: median(r[k] for r in sel if r.get(k) is not None) if any(r.get(k) is not None for r in sel) else None
             for k in ("ttft_ms_p50", "ttft_ms_p95", "tpot_ms_p50", "tpot_ms_p95", "step_ms_median", "tokens_per_s")}
        mid[arm] = m
        step = f"{m['step_ms_median']:8.3f}" if m["step_ms_median"] is not None else f"{'n/a':>8}"
        kv = sorted({r["kv_cache_tokens"] for r in sel if r.get("kv_cache_tokens")})
        if arm == "stock":
            used = ""
        elif all(r.get("head_rows") is not None for r in sel):
            full = all(_complete(r, "head_rows") for r in sel)
            used = (f"{'every token' if full else 'NOT every token'} ({sum(r['head_rows'] for r in sel)} head rows, "
                    f"{sum(r['output_tokens'] for r in sel)} tokens), {sum(r['fallback_steps'] or 0 for r in sel)} steps fell back")
        else:                                                         # records made before the counters were final
            used = f"at least {sum(r['two_pass_steps'] or 0 for r in sel)} steps, {sum(r['fallback_steps'] or 0 for r in sel)} fell back"
        print(f"{arm:<12} {len(sel):>4} {m['ttft_ms_p50']:>9.1f} {m['ttft_ms_p95']:>9.1f} {m['tpot_ms_p50']:>9.3f} {m['tpot_ms_p95']:>9.3f} {step} "
              f"{m['tokens_per_s']:>7.0f} {'/'.join(map(str, kv)) or 'n/a':>10}   {used}")
    for base, arm in [("stock", x) for x in arms if x != "stock"] + [("marlin-int4", "two-pass"), ("bf16-direct", "two-pass")]:
        if base in mid and arm in mid:
            print(_compare(timed, mid, base, arm))
    if arms and min(len([r for r in timed if r["arm"] == arm and r["valid"]]) for arm in arms) < 2:
        print("  ONE run per arm: the run-to-run spread is unknown, so treat these changes as indications only")
    if "marlin-int4" in arms:
        print("  marlin-int4 is an approximate head and may pick another token. bf16-direct is a control, not a product.")
    same = lambda x, y: sum(x["answers"][i] == y["answers"].get(i) for i in x["answers"])               # noqa: E731
    pairs = {f"stock against {arm}": [(x, y) for x in timed for y in timed if x["arm"] == "stock" and y["arm"] == arm and x["round"] == y["round"]]
             for arm in arms if arm != "stock"}
    pairs.update({f"{arm} against {arm}": [(x, y) for x in timed for y in timed if x["arm"] == y["arm"] == arm and x["round"] < y["round"]] for arm in arms})
    if any(pairs.values()):
        print("answers with identical text: " + "; ".join(f"{k} {sum(same(x, y) for x, y in v)} of {sum(len(x['answers']) for x, _ in v)}"
                                                           for k, v in pairs.items() if v))
        print("  (batches form differently from run to run, so texts differ between two runs of the SAME arm too)")
    graded = [r for r in rows if r.get("scored") and r["valid"]]
    if graded:
        ref = next((r for r in graded if r["arm"] == "stock"), graded[0])
        print(f"answers scored against the reference number ({ref['scored']} questions; a text without a final 'Answer:' counts as wrong)")
        print(f"{'run':<26} {'correct':>12} {'share':>7} {'no answer':>10} {'cut at limit':>13}   against {ref['arm']} round {ref['round']}: only it wrong / only this run wrong (sign test p)")
        for r in graded:
            name = r["arm"] + (" verify" if r["verify"] else f" round {r['round']}")
            f = "" if r is ref else "{} / {} (p = {:.2f})".format(*score.flips(ref["wrong_ids"], r["wrong_ids"]))
            print(f"{name:<26} {r['correct']:>5} of {r['scored']:<4} {100 * r['correct'] / r['scored']:>6.1f}% {r['no_answer']:>10} {r['length_stops']:>13}   {f}")
    for r in rows:
        if r["verify"]:
            if r.get("verify_rows") is None:                         # records made before the counters were complete
                print(f"verify run ({r['arm']}): at least {r['two_pass_steps']} steps checked, {r['verify_mismatches']} different tokens found "
                      "(a periodic snapshot: the last steps of the run may be missing)")
                continue
            share = f" ({100 * r['verify_mismatches'] / r['verify_rows']:.4f}%)" if r["verify_rows"] else ""
            print(f"verify run ({r['arm']}): {r['verify_mismatches']} of {r['verify_rows']} compared tokens differ from vLLM's own head{share}")
            print(f"  compared: {_covered(r, 'verify_rows')}")
        if not r["valid"]:
            print(f"INVALID {r['run_id']}: {'; '.join(r['why_invalid'])}")
    clocks = [r["clock_mhz_mean"] for r in timed if r.get("clock_mhz_mean") is not None]
    if clocks:
        print(f"graphics clock {min(clocks):.0f} to {max(clocks):.0f} MHz ({'locked at ' + str(r0['clock_locked_mhz']) if r0.get('clock_locked_mhz') else 'not locked'})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "report", "replay"))
    p.add_argument("--run", help="replay: the id of a two-pass verify run with mismatches")
    p.add_argument("--cache", help="replay: captured states file that holds the same head weights")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--trace", default=str(TRACE))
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
    p.add_argument("--arms", default="stock,two-pass", help=f"timed arms, comma separated, from {','.join(HEAD)}")
    p.add_argument("--verify", action="store_true", help="the same as --verify-arms two-pass")
    p.add_argument("--verify-arms", default="", help="arms that get one extra, untimed run with vLLM's own head alongside")
    p.add_argument("--series")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.series)
    if a.cmd == "replay":
        if not (a.run and a.cache):
            raise SystemExit("replay needs --run <verify run id> and --cache <states file with the head weights>")
        sys.exit(replay(a))
    sys.exit(run(a))


if __name__ == "__main__":
    main()
