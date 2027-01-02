"""
End-to-end latency and answer accuracy of vLLM 0.35.0 with different output heads, on a fixed request trace.

  stock         vllm serve <model>                 the head vLLM ships: a full BF16 matmul over the vocabulary, then its sampler
  two-pass      the same with TPC_HEAD=1           tpc/head/plugin/ swaps in the Triton two-pass head for plain greedy batches
  ladder        the same with TPC_HEAD=ladder       the two-pass head with a middle level (tpc/head/ladder.py): the same token,
                                                   fewer BF16 rows on text where the first pass leaves many blocks. Gated as two-pass
  two-pass-target  the same with TPC_HEAD=two-pass-target, for runs with a draft model (--serve-args '--speculative-config ...'):
                                                   the two-pass head on the target model only; the draft model keeps vLLM's
                                                   head. `two-pass` replaces both, so the pair separates the two effects
  two-pass-draft   the other half, TPC_HEAD=two-pass-draft: the two-pass head on the draft model only, vLLM's own head on the target
  marlin-int4-draft  the approximate Marlin INT4 head on the draft model only: is an exact head needed where every token is checked anyway?
  marlin-int4   the same with TPC_HEAD=marlin-int4 comparison arm, not exact: vLLM's Marlin INT4 GEMM over a round-to-nearest
                                                   4-bit copy of the head, through the same plugin shortcut. It may pick
                                                   another token, which is why its answers are scored
  marlin-int4-gptq  the same kernel over a calibrated 4-bit copy (GPTQ on captured hidden states, tpc/bench/int4_gptq.py):
                                                   the fair INT4 baseline. Still approximate. Needs --int4 or
                                                   cache/head_int4_gptq_<model>.pt
  marlin-int4-gptq-mixed  the same again over a second calibrated copy, by default cache/head_int4_gptq_mixed_<model>.pt
                                                   (--int4-mixed): one calibrated on states of several kinds of text, next to
                                                   one calibrated on GSM8K alone. The pair shows what the calibration data does
  bf16-direct   the same with TPC_HEAD=bf16        control: the plain BF16 matmul and argmax through the same shortcut, to
                                                   separate what a kernel saves from what skipping vLLM's sampler saves

Each run gets a fresh server. The order of the arms rotates from round to round, so drift hits all alike. Per request the
client records TTFT and TPOT (tpc/e2e/client.py); inside the server a timer plugin (tpc/head/step_timer/) times every decode
step with CUDA events, on the GPU and not on the host. A head only shortens the decode step, so expect TPOT to move and TTFT
(mostly prompt processing) to stay.

Checks made before any timing is read, and stored in the record:
  no request failed;   a plugin arm really used its head: the plugin's counters are read after the warm-up and after the
  measured requests (each time after one closing request that makes the plugin write them), and the difference is the
  measured window. `head_rows` is the number of tokens the arm's head produced in that window, next to `output_tokens`.
--verify-arms adds one more server per named arm with TPC_HEAD_VERIFY=1: vLLM's own head runs next to the arm's head on
every step and different tokens are counted, over the measured requests only (warm-up is subtracted). Those runs are for
correctness and accuracy and are never timed. The answers of a verify run come from the arm's own head. Three checks follow:

  Check A, a number, never pass or fail: how many compared tokens differ from vLLM's own head. It is printed and recorded for
      every verify arm. It cannot be demanded to be zero: vLLM's matmul adds the same products in another order, and a score
      next to a rounding midpoint can round the other way (docs/METHOD.md, "The serving gate").
  Check C, the gate, for the arms of the two-pass kernel (two-pass, two-pass-target): on every row of every step the token is
      compared with the same kernel's without pruning (prune=False: every block re-scored with the arithmetic of the second
      pass), on the same state, weights and batch, for the target's head and for a draft model's head. That full scan is the
      kernel's pinned scorer. GATE PASS only if no row differs, every row the head produced was compared, and the plugin's
      acceptance rule agreed with vLLM's in every step with draft tokens. GATE NOT RUN, which ends the command with an error,
      if rows are missing.
  Check B, a number since 2026-12-31: every token that differed in Check A is scored again on the CPU with the tree of
      tpc/arith.py (exact products, fixed tree sum, one rounding, lower id on a tie), and the cases in which the head did not
      return the tree's token are counted. The tree and the kernel's full scan add the same products in different orders and
      can round a score at a midpoint differently, so this count is not always zero (docs/METHOD.md, "The serving gate"). It
      needs the head weights (--cache, by default cache/states_<model>.pt); without them it is reported as not made.
      Verify records made before Check C existed (no kernel_verify_rows) keep the rule of their time: Check B decides them.
      The marlin-int4 arms are approximate and bf16-direct is vLLM's own arithmetic: for those the count of Check A is the result.

The gate runs on the CPU after the last server has stopped and the GPU lock and clock are released, so it cannot touch a timed
run. Timed runs never compute a second head and never save cases: all of that sits behind TPC_HEAD_VERIFY=1 in the plugin.

When the trace has reference answers, every run is also scored (tpc/e2e/score.py) with the metric its items name: a number
(right or wrong), a short answer (exact match and token F1) or a translation (chrF). Items with a `lang` field are also
counted per language. --skip leaves out the first requests of a trace, for example those whose hidden states a calibrated
head was fitted on.

    python -m tpc.e2e.run run --model Qwen/Qwen3-4B [--trace traces/gsm8k_200.jsonl] [--requests 64] [--concurrency 8] [--rounds 2]
                              [--max-tokens 256] [--arms stock,two-pass] [--verify | --verify-arms two-pass,marlin-int4]
                              [--cache cache/states_qwen3-4b.pt]
    python -m tpc.e2e.run run --model Qwen/Qwen3-4B --trace traces/gsm8k_heldout.jsonl --arms stock,two-pass,marlin-int4,bf16-direct --verify
    python -m tpc.e2e.run run --model Qwen/Qwen3-4B --arms stock,two-pass-target,two-pass --verify-arms two-pass \
        --serve-args '--speculative-config {"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3}'   # with a draft model
    python -m tpc.e2e.run replay --run <verify run id> [--cache <states file>]     # the gate again, on a recorded verify run (CPU)
    python -m tpc.e2e.run report [--series <id>]

how-to-repro.md lists the exact command behind every recorded series.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import median

from tpc.bench.common import REPO, RESULTS, Monitor, append, environment, gpu_lock, locked_clock, order, quantiles, run_id
from tpc.e2e import score

OUT = RESULTS / "e2e.jsonl"
TRACE = REPO / "traces" / "gsm8k_200.jsonl"
HEAD = {"stock": None, "two-pass": "1", "ladder": "ladder", "two-pass-target": "two-pass-target", "two-pass-draft": "two-pass-draft", "marlin-int4-draft": "marlin-int4-draft", "marlin-int4": "marlin-int4", "marlin-int4-gptq": "marlin-int4-gptq", "marlin-int4-gptq-mixed": "marlin-int4-gptq", "bf16-direct": "bf16"}   # arm -> TPC_HEAD
ARMS = tuple(HEAD)
DRAFT_ONLY = ("two-pass-draft", "marlin-int4-draft")                       # arms that change the draft model's head and leave the target's
PINNED = ("two-pass", "two-pass-target", "ladder")                                   # arms of the two-pass kernel: the gate applies to them
GATES = RESULTS / "e2e_replay.jsonl"
METRICS = (("tpot_ms_p50", "TPOT p50"), ("tpot_ms_p95", "TPOT p95"), ("ttft_ms_p50", "TTFT p50"), ("step_ms_median", "decode step"),
           ("tokens_per_s", "tokens/s"))


def revision(model: str | None) -> str | None:
    """The commit of a Hugging Face model as the local cache holds it (refs/main). None for a local path or a cache laid out otherwise."""
    if not model:
        return None
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    ref = hub / ("models--" + model.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.is_file() else None


def draft_of(serve_args: str | None) -> str | None:
    """The draft model named in --speculative-config, if the server was started with one."""
    found = re.search(r'"model"\s*:\s*"([^"]+)"', serve_args or "")
    return found.group(1) if found else None


def decode_steps(path: Path, batch: int, window: tuple[float, float] | None = None) -> list[float]:
    """Step periods (ms) of pure decode steps at the full batch that follow another one. `window`: only steps submitted between
    these two readings of time.monotonic(), the clock of the step timer: the measured requests, without the warm-up."""
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    if window is not None:
        rows = [r for r in rows if window[0] <= r["t"] <= window[1]]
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
    if r.get("spec_steps"):                                           # a draft model: the head scores every verification position
        if r[rows_key] < r["output_tokens"]:                          # every generated token has a position, so fewer rows than tokens is a fault
            return f"{r[rows_key]} verification positions for {r['output_tokens']} generated tokens: NOT the expected count"
        return (f"all {r[rows_key]} verification positions of the run, for {r['output_tokens']} generated tokens. With a draft model the "
                "positions of rejected draft tokens are scored and compared too, so there are more positions than tokens")
    if _complete(r, rows_key):
        return f"all {r['output_tokens']} generated tokens, plus one discarded step for each of the {early} requests that stopped before the token limit"
    return f"the run generated {r['output_tokens']} tokens and {early} requests stopped before the token limit: NOT the expected count"


def _stats(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def one(a, arm: str, series: str, rnd: int, items: list[dict], trace: Path, verify: bool = False, series_gate: str | None = None) -> dict:
    from tpc.e2e import client, server

    rid = run_id(f"e2e-{arm}" + ("-verify" if verify else ""))
    raw = RESULTS / "raw" / rid
    raw.mkdir(parents=True)
    stats, steps, log = raw / "head_stats.json", raw / "steps.jsonl", raw / "server.log"
    head = HEAD[arm]
    short = a.model.split("/")[-1].lower()
    int4 = {"marlin-int4-gptq": a.int4 or REPO / "cache" / f"head_int4_gptq_{short}.pt",
            "marlin-int4-gptq-mixed": a.int4_mixed or REPO / "cache" / f"head_int4_gptq_mixed_{short}.pt"}.get(arm)
    if int4 and not Path(int4).exists():
        raise SystemExit(f"the {arm} arm needs {int4}: build it with python -m tpc.bench.int4_gptq")
    with server.serving(a.model, a.port, log, head, stats, verify, steps, tuple(a.serve_args.split()) if a.serve_args else (),
                        a.max_model_len, a.gpu_memory, int4) as (url, startup_s):
        client.warm_up(url, items, min(len(items), a.concurrency))
        client.close_out(url)                                        # the plugin writes its counters: all of it so far is warm-up
        warm = _stats(stats)
        with Monitor() as mon:
            t0, m0 = time.perf_counter(), time.monotonic()
            recs, wall = client.replay(url, items, a.concurrency, a.mode, a.max_tokens)
            t1, m1 = time.perf_counter(), time.monotonic()
        client.close_out(url)                                        # and again: the counters now cover every measured step
        time.sleep(1.0)
    gold = {it["id"]: it for it in items if it.get("gold") is not None}
    metrics = sorted({it.get("metric", "number") for it in gold.values()})
    for r in recs:
        if r["id"] in gold:
            it = gold[r["id"]]
            r["metric"], r["lang"] = it.get("metric", "number"), it.get("lang")
            if r["metric"] == "number":
                r["answer"] = score.answer(r["text"])
            r["score"], r["correct"] = score.grade(r["metric"], r["text"], it["gold"])
    with open(raw / "requests.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    good = [r for r in recs if not r["error"] and r["ttft_ms"] is not None]
    scored = [r for r in recs if "score" in r]
    by_lang = {}
    for lang in sorted({r["lang"] for r in scored if r.get("lang")}):
        sel = [r for r in scored if r["lang"] == lang]
        by_lang[lang] = {"scored": len(sel), "correct": sum(bool(r["correct"]) for r in sel), "score_mean": sum(r["score"] for r in sel) / len(sel)}
        if sel[0]["metric"] == "chrf":
            by_lang[lang]["corpus_chrf"] = score.corpus_chrf([r["text"] for r in sel], [gold[r["id"]]["gold"] for r in sel])
    limit = {i["id"]: a.max_tokens or i.get("max_tokens") or 1 << 30 for i in items}       # the token limit each request ran under
    st = _stats(stats)
    window = {k: st[k] - (warm.get(k) or 0) if st.get(k) is not None else None
              for k in ("two_pass_steps", "two_pass_rows", "fallback_steps", "verify_rows", "verify_mismatches", "spec_steps", "spec_rows",
                        "spec_struct_mismatches", "draft_verify_rows", "draft_verify_mismatches", "kernel_verify_rows",
                        "kernel_verify_mismatches", "draft_kernel_mismatches", "spec_request_steps", "spec_accepted_drafts")}
    if window["fallback_steps"]:
        window["fallback_steps"] -= 1                                # the closing request itself
    period = decode_steps(steps, a.concurrency, (m0, m1))
    tokens = sum(r["completion_tokens"] or 0 for r in recs)
    kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log.read_text(errors="replace"))
    power = mon.summary(t0, t1)
    why = [w for bad, w in ((len(good) != len(recs), f"{len(recs) - len(good)} requests failed"),
                            (not verify and bool(power.get("on_battery_samples")),          # a verify run is not timed: battery does not matter
                             f"on battery for {power.get('on_battery_samples')} of {power['monitor_samples']} samples: the timing is not evidence"),
                            (bool(head) and arm not in DRAFT_ONLY and not window["two_pass_rows"], f"the {arm} server never used its head"),
                            (arm in DRAFT_ONLY and not st.get("draft_head"), f"the {arm} server has no head of its own on its draft model")) if bad]
    ttft, tpot = [r["ttft_ms"] for r in good], [r["tpot_ms"] for r in good if r["tpot_ms"] is not None]     # empty when every request failed
    rec = {"run_id": rid, "series": series, "kind": "e2e", "arm": arm, "head": st.get("head") or ("stock" if not head else arm), "verify": verify,
           "round": rnd, "valid": not why, "why_invalid": why, "model": a.model, "model_revision": revision(a.model),
           "draft_model": draft_of(a.serve_args), "draft_revision": revision(draft_of(a.serve_args)), "requests": len(recs), "concurrency": a.concurrency, "mode": a.mode,
           "max_tokens": a.max_tokens, "serve_args": a.serve_args, "max_model_len": a.max_model_len, "gpu_memory": a.gpu_memory, "trace": trace.name, "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
           "startup_s": round(startup_s, 1), "wall_s": wall, "output_tokens": tokens, "tokens_per_s": tokens / wall, "clock_locked_mhz": a.clock,
           "kv_cache_tokens": int(kv.group(1).replace(",", "")) if kv else None,
           **({f"ttft_ms_{k}": v for k, v in quantiles(ttft).items()} if ttft else {}),
           **({f"tpot_ms_{k}": v for k, v in quantiles(tpot).items()} if tpot else {}),
           "decode_steps": len(period), "step_ms_median": median(period) if period else None,
           "step_ms_p95": quantiles(period)["p95"] if period else None,
           "two_pass_steps": window["two_pass_steps"], "fallback_steps": window["fallback_steps"], "head_rows": window["two_pass_rows"],
           "head_rows_warmup": warm.get("two_pass_rows"), "verify_rows": window["verify_rows"] if verify else None,
           "verify_mismatches": window["verify_mismatches"] if verify else None,
           "spec_steps": window["spec_steps"], "spec_rows": window["spec_rows"], "spec_struct_mismatches": window["spec_struct_mismatches"],
           "draft_head": st.get("draft_head"), "draft_traced_calls": st.get("draft_traced_calls"), "draft_fallback_calls": st.get("draft_fallback_calls"),
           "draft_verify_rows": window["draft_verify_rows"], "draft_verify_mismatches": window["draft_verify_mismatches"],
           "kernel_verify_rows": window["kernel_verify_rows"] if verify else None,
           "kernel_verify_mismatches": window["kernel_verify_mismatches"] if verify else None,
           "draft_kernel_mismatches": window["draft_kernel_mismatches"] if verify else None,
           "spec_request_steps": window["spec_request_steps"], "spec_accepted_drafts": window["spec_accepted_drafts"],
           "weights_fingerprint": st.get("weights_fingerprint"), "step_window": "measured requests only",
           "series_gate": series_gate,                                # verdict of this series' gate when the timed run started (None: no gate)
           "scored": len(scored), "correct": sum(bool(r["correct"]) for r in scored),
           "no_answer": sum(r["answer"] is None if r["metric"] == "number" else not r["text"].strip() for r in scored),
           "metric": "+".join(metrics) or None, "score_mean": sum(r["score"] for r in scored) / len(scored) if scored else None,
           "scores": {r["id"]: round(r["score"], 4) for r in scored} if metrics not in ([], ["number"]) else None,
           "by_lang": by_lang or None, "skip": a.skip, "int4": Path(int4).name if int4 else None,
           "length_stops": sum(r["finish_reason"] == "length" for r in recs),
           "stops_at_limit": sum(r["finish_reason"] == "stop" and r["completion_tokens"] >= limit.get(r["id"], 1 << 30) for r in recs), "wrong_ids": [r["id"] for r in scored if r["correct"] is False],
           "answers": {r["id"]: r["text_sha256"] for r in recs}, **power, **environment()}
    append(OUT, rec)
    step = f"{rec['step_ms_median']:.3f}" if period else "n/a"
    acc = (f"  correct {rec['correct']}/{rec['scored']}" if metrics != ["chrf"] else "") + (f"  mean score {rec['score_mean']:.4f}" if metrics not in ([], ["number"]) else "") if scored else ""
    print(f"{rid} {'valid' if not why else 'INVALID: ' + '; '.join(why)}  TTFT p50 {rec.get('ttft_ms_p50', 0):.1f} ms  TPOT p50 {rec.get('tpot_ms_p50', 0):.3f} ms  "
          f"step {step} ms  {rec['tokens_per_s']:.0f} tok/s  KV {rec['kv_cache_tokens']}  head rows {rec['head_rows']} of {tokens} tokens, "
          f"fallbacks {rec['fallback_steps']}{acc}"
          + (f"  verify: {rec['verify_mismatches']} of {rec['verify_rows']} compared tokens differ" if verify else "")
          + (f"  pruned against the full kernel: {rec['kernel_verify_mismatches']} of {rec['kernel_verify_rows']} rows differ"
             if verify and rec["kernel_verify_rows"] is not None else "")
          + (f"  draft steps {rec['spec_steps']}, rows {rec['spec_rows']}, draft head {rec['draft_head']}" if rec["spec_steps"] else "")
          + (f", draft tokens that differ {rec['draft_verify_mismatches']} of {rec['draft_verify_rows']}, acceptance-rule mismatches "
             f"{rec['spec_struct_mismatches']}" if verify and rec["spec_steps"] else ""), flush=True)
    return rec


def run(a) -> int:
    trace = Path(a.trace)
    arms = [x for x in a.arms.split(",") if x]
    checks = [x for x in a.verify_arms.split(",") if x] if a.verify_arms else (["two-pass"] if a.verify else [])
    unknown = [x for x in arms + checks if x not in HEAD] + [x for x in checks if x == "stock"]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}: timed arms are {list(HEAD)}, verify arms are those except stock")
    series = run_id("e2e")
    items = [json.loads(x) for x in trace.read_text().splitlines()][a.skip:][:a.requests]
    if not items:
        raise SystemExit(f"no requests: {trace} has fewer than {a.skip + 1} lines")
    ok, checked, verdict = True, [], None
    if checks:                                                       # gate before speed: the verify runs and their gate come first
        with gpu_lock():
            for arm in checks:
                v = one(a, arm, series, -1, items, trace, verify=True)
                ok &= v["valid"]
                checked.append(v)
        for v in checked:                                            # on the CPU, between the verify servers and the timed ones
            if v["arm"] in PINNED:
                verdict = "PASS" if gate(v, a.cache)["gate"] == "PASS" and verdict in (None, "PASS") else "FAIL"
        ok &= verdict in (None, "PASS")
        if not ok:
            report(series)
            print("The verify runs or their gate did not pass: no timed run was started.", flush=True)
            return 1
    with gpu_lock(), locked_clock(a.clock):
        for rnd in range(a.rounds):
            for arm in order(arms, rnd):
                ok &= one(a, arm, series, rnd, items, trace, series_gate=verdict)["valid"]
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


def default_cache(model: str) -> Path:
    return REPO / "cache" / f"states_{model.split('/')[-1].lower()}.pt"


def _weights(cache, model: str):
    """The head weights for the replay and what they come from, or (None, why not). A states file of another model is refused."""
    import torch

    path = Path(cache) if cache else default_cache(model)
    if not path.exists():
        return None, f"no head weights: {path} does not exist (capture it with tpc.bench.states, or pass --cache)"
    d = torch.load(path, map_location="cpu")
    src = str(d.get("src", ""))
    if src.split(",")[0].strip() != model:
        return None, f"no head weights: {path} holds the head of '{src.split(',')[0].strip()}', the run served '{model}'"
    return (d["w"], src), ""


def replay_case(c: dict, w) -> dict:
    """One differing token, scored again over the whole vocabulary with the pinned native scorer and, for information, in FP64."""
    import torch

    from tpc.arith import Arith, native_dot, rank

    ar = Arith.for_dtype(w.dtype)
    x = c["x"][c["row"]][None]
    acc = native_dot(x, w, ar)[0]                                      # exact products, fixed tree sum: before the rounding
    score = ar.round(acc).float()                                      # the pinned native score: one rounding to the native type
    pick = int(rank(score, 1)[0])                                      # the tie rule: lower id
    exact = torch.cat([w[i:i + 16384].double() @ x[0].double() for i in range(0, len(w), 16384)])
    ours, ref = c["ours"], c["ref"]
    logits = c.get("ref_logits") or (None, None)
    return {"batch": c["m"], "row": c["row"], "two_pass_token": ours, "vllm_token": ref, "pinned_token": pick, "fp64_token": int(exact.argmax()),
            "two_pass_equals_pinned": pick == ours, "tied_at_the_top": (score == score.max()).nonzero()[:, 0].tolist(),
            "pinned_score": {"two_pass": float(score[ours]), "vllm": float(score[ref])},
            "before_rounding": {"two_pass": float(acc[ours]), "vllm": float(acc[ref])},
            "fp64_score": {"two_pass": float(exact[ours]), "vllm": float(exact[ref])},
            "vllm_logits": {"two_pass": logits[1], "vllm": logits[0]}}


def gate(r: dict, cache=None, raw: Path | None = None, out: Path | None = None) -> dict:
    """
    The gate of one verify run of an arm in PINNED. `r` is the run's record. Returns and appends one `e2e_verify_gate` record.
    For a run with the full-kernel comparison (`kernel_verify_rows`), Check C decides (`decided_by`: "full kernel"):

      PASS      pruning changed the kernel's token in no row, for the target's head and a draft model's, and the acceptance
                rule agreed with vLLM's. The tree replay of the tokens that differ from vLLM's head is carried along as counts
                (`cases_replayed`, `equal_pinned`, `tree_differ`).
      FAIL      a row in which pruning changed the token, or a step in which the acceptance rule was not vLLM's.
      NOT RUN   the run is not a valid verify run, or not every row the head produced was compared. Not a pass.

    For a record made before that comparison existed, the rule of its time (`decided_by`: "tree replay"):

      PASS      every token that differed from vLLM's own head was saved, and in each one the arm's head returned the tree
                scorer's token. A run without any differing token passes with nothing to replay.
      FAIL      a saved case in which the head did not return that token, or more differing tokens than saved cases.
      NOT RUN   incomplete counters, or the head weights are missing. Not a pass.

    The plugin's counters and its saved cases both cover the server's whole life, warm-up included, so the cases are compared with
    the total count and all of them are replayed. Check A (`differ` of `compared`, the measured window) is carried along as a number.
    """
    import torch

    raw = raw or RESULTS / "raw" / r["run_id"]
    out = out or GATES
    rid = run_id("e2egate")
    g = {"run_id": rid, "kind": "e2e_verify_gate", "source_run": r["run_id"], "arm": r["arm"], "model": r["model"],
         "compared": r.get("verify_rows"), "differ": r.get("verify_mismatches"), "differ_whole_run": None, "cases_saved": 0, "cases_replayed": 0,
         "equal_pinned": 0, "tree_differ": None, "covered": False, "gate": "NOT RUN", "why": "", "weights": None, "decided_by": None}

    def done(verdict: str, why: str) -> dict:
        g.update(gate=verdict, why=why)
        append(out, {**g, **environment()})
        share = f" ({100 * g['differ'] / g['compared']:.4f}%)" if g["compared"] else ""
        print(f"{rid}: check A (a number, not a gate): {g['differ']} of {g['compared']} compared tokens differ from vLLM's own head{share}")
        print(f"{rid}: the gate ({g['decided_by'] or 'not decided'}): GATE {verdict}: {why} [{r['arm']}, {r['run_id']}]", flush=True)
        return g

    if r["arm"] not in PINNED:
        return done("NOT RUN", f"{r['arm']} does not promise the pinned scorer's token: its count against vLLM's head is the result")
    if not r.get("verify") or not r.get("valid", True) or r.get("verify_rows") is None or r.get("verify_mismatches") is None:
        return done("NOT RUN", "not a valid verify run with complete counters")
    if not r["verify_rows"] or r["verify_rows"] != r.get("head_rows"):
        return done("NOT RUN", f"{r['verify_rows']} rows were compared and the head produced {r.get('head_rows')}: every head row must be "
                               "compared, and there must be at least one")
    if not (raw / "head_stats.json").exists():
        return done("NOT RUN", f"the plugin's counters of the run are missing ({raw / 'head_stats.json'})")
    whole = _stats(raw / "head_stats.json")
    g.update(kernel_compared=r.get("kernel_verify_rows"), kernel_differ=r.get("kernel_verify_mismatches"),
             draft_kernel_differ=r.get("draft_kernel_mismatches"), weights_fingerprint=whole.get("weights_fingerprint"))
    kernel = "the full-kernel comparison was not recorded for this run (a record made before that comparison existed)"
    by_kernel = r.get("kernel_verify_rows") is not None            # Check C decides; without it, the tree replay as before
    g["decided_by"] = "full kernel" if by_kernel else "tree replay"
    if by_kernel:                      # pruned against unpruned, same state, weights and batch: every row
        bad = max(whole.get("kernel_verify_mismatches") or 0, r["kernel_verify_mismatches"] or 0) + max(whole.get("draft_kernel_mismatches") or 0, r.get("draft_kernel_mismatches") or 0)
        if r["kernel_verify_rows"] != r["verify_rows"]:
            return done("NOT RUN", f"{r['kernel_verify_rows']} rows were compared with the full kernel, {r['verify_rows']} with vLLM's head")
        if bad:
            return done("FAIL", f"pruning changed the kernel's token in {bad} rows (target and draft heads, whole run): "
                                f"{raw / 'kernel_mismatches.pt'} holds the target head's cases")
        kernel = f"pruning changed the kernel's token in 0 of {r['kernel_verify_rows']} rows"
    g.update(spec_rows=r.get("spec_rows"), spec_struct_mismatches=whole.get("spec_struct_mismatches", r.get("spec_struct_mismatches")),
             draft_differ=r.get("draft_verify_mismatches"), draft_compared=r.get("draft_verify_rows"))
    if g["spec_struct_mismatches"]:
        return done("FAIL", f"in {g['spec_struct_mismatches']} steps with draft tokens vLLM's rejection sampler did not accept what its own "
                            "argmaxes imply under the greedy rule: the plugin's acceptance rule is not vLLM's")
    total = whole.get("verify_mismatches")
    total = r["verify_mismatches"] if total is None else max(total, r["verify_mismatches"])
    path = raw / "mismatches.pt"
    cases = torch.load(path, map_location="cpu") if path.exists() else []
    g.update(differ_whole_run=total, cases_saved=len(cases), covered=len(cases) >= total)
    if total == 0 and not cases:
        return done("PASS", f"no token differs from vLLM's own head, so there is nothing to replay; {kernel}")
    w, why = _weights(cache, r["model"])
    if w is None and by_kernel:
        return done("PASS", f"{kernel}; {total} tokens differ from vLLM's own head and the tree replay of them was not made: {why}")
    if w is None:
        return done("FAIL" if not g["covered"] else "NOT RUN",
                    (f"NOT FULLY COVERED: {total} tokens differ and {len(cases)} cases were saved; and " if not g["covered"] else "") + why)
    g["weights"] = w[1]
    if g["weights_fingerprint"]:
        from tpc.head.kernel import fingerprint

        mine = fingerprint(w[0])
        if mine != g["weights_fingerprint"] and by_kernel:
            return done("PASS", f"{kernel}; {total} tokens differ from vLLM's own head and the tree replay of them was not made: the head "
                                f"weights at hand ({mine}) are not the ones the server scored with ({g['weights_fingerprint']})")
        if mine != g["weights_fingerprint"]:
            return done("FAIL", f"the head weights of the replay ({mine}) are not the ones the server scored with ({g['weights_fingerprint']})")
    for n, c in enumerate(cases):
        rec = replay_case(c, w[0])
        g["cases_replayed"] += 1
        g["equal_pinned"] += rec["two_pass_equals_pinned"]
        append(out, {"run_id": rid, "kind": "e2e_mismatch_replay", "source_run": r["run_id"], "case": n, **rec, "weights": w[1], **environment()})
        b, s, lg = rec["before_rounding"], rec["pinned_score"], rec["vllm_logits"]
        print(f"case {n}: {r['arm']} {rec['two_pass_token']}, vLLM {rec['vllm_token']}, pinned scorer {rec['pinned_token']}, FP64 {rec['fp64_token']} | "
              f"before rounding {b['two_pass']:.6f} against {b['vllm']:.6f} | pinned {s['two_pass']:g} against {s['vllm']:g} | "
              f"vLLM's logits {lg['two_pass']} against {lg['vllm']}")
    g["tree_differ"] = len(cases) - g["equal_pinned"]
    said = f"the head equals the pinned native scorer in {g['equal_pinned']} of {len(cases)} replayed cases"
    if by_kernel:
        part = "" if g["covered"] else f" (only {len(cases)} of the {total} differing tokens were saved)"
        return done("PASS", f"{kernel}; check B, a number: {total} tokens differ from vLLM's own head, and the head returned the tree "
                            f"scorer's token in {g['equal_pinned']} of {len(cases)} replayed cases{part}")
    if not g["covered"]:
        return done("FAIL", f"NOT FULLY COVERED: {total} tokens differ and only {len(cases)} cases were saved; {said}")
    return done("PASS" if g["equal_pinned"] == len(cases) else "FAIL", f"{said}; all {total} differing tokens were saved; {kernel}")


def replay(a) -> int:
    """The gate again for a recorded verify run: nothing is served, the saved cases are scored on the CPU."""
    rows = [r for r in map(json.loads, OUT.read_text().splitlines()) if r.get("run_id") == a.run]
    if not rows:
        raise SystemExit(f"no record of run {a.run} in {OUT}")
    return int(gate(rows[-1], a.cache)["gate"] != "PASS")


def latest_gates(path: Path | None = None) -> dict:
    """Per verify run: the latest verdict; a NOT RUN never hides a PASS or FAIL."""
    path, gates = path or GATES, {}
    for g in (map(json.loads, path.read_text().splitlines()) if path.exists() else ()):
        if g.get("kind") == "e2e_verify_gate" and (g["gate"] != "NOT RUN" or gates.get(g["source_run"], g)["gate"] == "NOT RUN"):
            gates[g["source_run"]] = g
    return gates


def series_gate(rows: list[dict], gates: dict) -> tuple[str, str]:
    """
    What the gates say about the timed runs of one series. A series is gated by its own verify runs of the arms in PINNED:
      PASS   each of them has a passing gate            FAIL   one of them failed: its timings are not shown as a comparison
      NONE   the series has no such verify run, or its gate was not run: the timings are measurements of a head that this
             series did not check. Another series may have checked the same head; the report cannot know that.
    """
    runs = [r for r in rows if r.get("verify") and r["arm"] in PINNED]
    got = [gates[r["run_id"]] for r in runs if r["run_id"] in gates]
    if any(g["gate"] == "FAIL" for g in got):
        return "FAIL", "GATE FAIL in this series (" + ", ".join(g["run_id"] for g in got if g["gate"] == "FAIL") + ")"
    if runs and len(got) == len(runs) and all(g["gate"] == "PASS" for g in got):
        return "PASS", "gated in this series: GATE PASS (" + ", ".join(g["run_id"] for g in got) + ")"
    return "NONE", "NO PASSING GATE IN THIS SERIES: its timings are measurements, and a speed claim needs a gated series of the same head"


def report(series: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    series = series or rows[-1]["series"]
    rows = [r for r in rows if r["series"] == series]
    if not rows:
        raise SystemExit(f"no records for {series}")
    r0 = rows[0]
    skipped = f" after the first {r0['skip']}" if r0.get("skip") else ""
    print(f"\n{series}  {r0['gpu_name']} ({r0['platform']})  {r0['model']}  vLLM {r0['vllm']}  {r0['requests']} requests of "
          f"{r0.get('trace', TRACE.name)}{skipped}, {r0['mode']} loop, concurrency {r0['concurrency']}, up to {r0['max_tokens'] or 'trace'} tokens")
    timed = [r for r in rows if not r["verify"]]
    arms = [x for x in ARMS if any(r["arm"] == x and r["valid"] for r in timed)]
    gates = latest_gates()
    verdict, said = series_gate(rows, gates)
    if any(x in PINNED for x in arms) or verdict != "NONE":
        print(said)
    print(f"{'arm':<22} {'runs':>4} {'TTFT p50':>9} {'TTFT p95':>9} {'TPOT p50':>9} {'TPOT p95':>9} {'step ms':>8} {'tok/s':>7} {'KV tokens':>10}   tokens from the arm's head")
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
        elif arm in DRAFT_ONLY:
            used = "the draft model's head only; the target's tokens come from vLLM's own head"
            steps = sum(r.get("spec_request_steps") or 0 for r in sel)
            if steps:
                used += f"; {sum(r.get('spec_accepted_drafts') or 0 for r in sel) / steps:.2f} draft tokens accepted per verification"
        elif all(r.get("head_rows") is not None for r in sel):
            n_rows, n_tokens, fell = sum(r["head_rows"] for r in sel), sum(r["output_tokens"] for r in sel), sum(r["fallback_steps"] or 0 for r in sel)
            if any(r.get("spec_steps") for r in sel) and all(r["head_rows"] >= r["output_tokens"] for r in sel):
                # a draft model: rejected positions are scored too, so rows exceed tokens. Fewer rows than tokens falls through to the warning
                used = f"{n_rows} head rows for {n_tokens} tokens (with a draft model rejected positions are scored too), {fell} steps fell back"
                steps = sum(r.get("spec_request_steps") or 0 for r in sel)
                if steps:
                    used += f"; {sum(r.get('spec_accepted_drafts') or 0 for r in sel) / steps:.2f} draft tokens accepted per verification"
            else:
                full = all(_complete(r, "head_rows") for r in sel)
                used = f"{'every token' if full else 'NOT every token'} ({n_rows} head rows, {n_tokens} tokens), {fell} steps fell back"
        else:                                                         # records made before the counters were final
            used = f"at least {sum(r['two_pass_steps'] or 0 for r in sel)} steps, {sum(r['fallback_steps'] or 0 for r in sel)} fell back"
        print(f"{arm:<22} {len(sel):>4} {m['ttft_ms_p50']:>9.1f} {m['ttft_ms_p95']:>9.1f} {m['tpot_ms_p50']:>9.3f} {m['tpot_ms_p95']:>9.3f} {step} "
              f"{m['tokens_per_s']:>7.0f} {'/'.join(map(str, kv)) or 'n/a':>10}   {used}")
    for base, arm in [("stock", x) for x in arms if x != "stock"] + [("marlin-int4", "two-pass"), ("bf16-direct", "two-pass"), ("two-pass", "ladder")]:
        if base in mid and arm in mid:
            if verdict == "FAIL" and arm in PINNED:                    # a failed gate yields no speed number
                print(f"{arm} against {base}: not compared, the gate of this series failed")
                continue
            print(_compare(timed, mid, base, arm))
    if arms and min(len([r for r in timed if r["arm"] == arm and r["valid"]]) for arm in arms) < 2:
        print("  ONE run per arm: the run-to-run spread is unknown, so treat these changes as indications only")
    if any(x.startswith("marlin-int4") for x in arms):
        print("  The marlin-int4 arms are approximate heads and may pick another token.")
    if "bf16-direct" in arms:
        print("  bf16-direct is a control: vLLM's own arithmetic through the plugin's path.")
    same = lambda x, y: sum(x["answers"][i] == y["answers"].get(i) for i in x["answers"])               # noqa: E731
    pairs = {f"stock against {arm}": [(x, y) for x in timed for y in timed if x["arm"] == "stock" and y["arm"] == arm and x["round"] == y["round"]]
             for arm in arms if arm != "stock"}
    pairs.update({f"{arm} against {arm}": [(x, y) for x in timed for y in timed if x["arm"] == y["arm"] == arm and x["round"] < y["round"]] for arm in arms})
    if any(pairs.values()):
        print("answers with identical text: " + "; ".join(f"{k} {sum(same(x, y) for x, y in v)} of {sum(len(x['answers']) for x, _ in v)}"
                                                           for k, v in pairs.items() if v))
        print("  (batches form differently from run to run, so texts differ between two runs of the same arm too)")
    graded = [r for r in rows if r.get("scored") and r["valid"]]
    if graded:
        ref = next((r for r in graded if r["arm"] == "stock"), graded[0])
        metric = ref.get("metric") or "number"
        if metric == "number":
            print(f"answers scored against the reference number ({ref['scored']} questions; a text without a final 'Answer:' counts as wrong)")
        else:
            print(f"answers scored against the reference ({ref['scored']} requests, metric {metric}: "
                  + ("token F1 as the score, exact match as correct)" if metric == "qa" else "sentence chrF, 0 to 100; no right or wrong)"))
        print(f"{'run':<33} {'correct':>12} {'share':>7} {'mean score':>11} {'no answer':>10} {'cut at limit':>13}   against {ref['arm']} round {ref['round']}: "
              + ("only it wrong / only this run wrong (sign test p)" if metric != "chrf" else "requests that score lower / higher in this run (sign test p)"))
        for r in graded:
            name = r["arm"] + (" verify" if r["verify"] else f" round {r['round']}")
            f = "" if r is ref else "{} / {} (p = {:.2f})".format(*(score.flips(ref["wrong_ids"], r["wrong_ids"]) if metric != "chrf" else score.moves(ref["scores"], r["scores"])))
            mean_ = f"{r['score_mean']:>11.4f}" if r.get("score_mean") is not None else f"{'':>11}"
            right = f"{r['correct']:>5} of {r['scored']:<4} {100 * r['correct'] / r['scored']:>6.1f}%" if metric != "chrf" else f"{'':>5}    {r['scored']:<4} {'':>7}"
            print(f"{name:<33} {right} {mean_} {r['no_answer']:>10} {r['length_stops']:>13}   {f}")
        langs = sorted({k for r in graded for k in (r.get("by_lang") or {})})
        if langs:
            per = lambda r, k: (r.get("by_lang") or {}).get(k)                                                   # noqa: E731
            cell = lambda d: f"{'':>7}" if d is None else f"{d['corpus_chrf']:>7.2f}" if metric == "chrf" else f"{d['correct']:>7}"   # noqa: E731
            print(f"per language: {'corpus chrF' if metric == 'chrf' else 'correct'}, of " + ", ".join(f"{k} {per(ref, k)['scored']}" for k in langs if per(ref, k)))
            print(f"{'run':<33} " + " ".join(f"{k:>7}" for k in langs))
            for r in graded:
                name = r["arm"] + (" verify" if r["verify"] else f" round {r['round']}")
                print(f"{name:<33} " + " ".join(cell(per(r, k)) for k in langs))
    for r in rows:
        if r["verify"]:
            if r.get("verify_rows") is None:                         # records made before the counters were complete
                print(f"verify run ({r['arm']}): at least {r['two_pass_steps']} steps checked, {r['verify_mismatches']} different tokens found "
                      "(a periodic snapshot: the last steps of the run may be missing)")
                continue
            share = f" ({100 * r['verify_mismatches'] / r['verify_rows']:.4f}%)" if r["verify_rows"] else ""
            print(f"verify run ({r['arm']}): {r['verify_mismatches']} of {r['verify_rows']} compared tokens differ from vLLM's own head{share}")
            print(f"  compared: {_covered(r, 'verify_rows')}")
            if r.get("kernel_verify_rows") is not None:
                print(f"  pruned against the full kernel (same state, weights and batch): {r['kernel_verify_mismatches']} of "
                      f"{r['kernel_verify_rows']} rows differ" + (f"; the draft model's head: {r['draft_kernel_mismatches']} rows differ"
                                                                  if r.get("draft_kernel_mismatches") is not None else ""))
            g = gates.get(r["run_id"])
            if g:
                print(f"  the gate ({g['run_id']}, decided by the {g.get('decided_by') or 'tree replay'}): GATE {g['gate']}: {g['why']}")
            elif r["arm"] in PINNED:
                print(f"  the gate: not run for this record (python -m tpc.e2e.run replay --run {r['run_id']})")
            else:
                print(f"  {r['arm']} is not gated on the pinned scorer: the count above is its result")
        if not r["valid"]:
            print(f"INVALID {r['run_id']}: {'; '.join(r['why_invalid'])}")
    clocks = [r["clock_mhz_mean"] for r in timed if r.get("clock_mhz_mean") is not None]
    if clocks:
        print(f"graphics clock {min(clocks):.0f} to {max(clocks):.0f} MHz ({'locked at ' + str(r0['clock_locked_mhz']) if r0.get('clock_locked_mhz') else 'not locked'})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report", "replay"))
    p.add_argument("--run", help="replay: the id of a recorded verify run")
    p.add_argument("--cache", help="states file with the served model's head weights, for the gate (default: cache/states_<model>.pt)")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--trace", default=str(TRACE))
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--mode", choices=("closed", "open"), default="closed",
                   help="closed: --concurrency requests in flight at all times; open: each request sent at its arrival_s of the trace")
    p.add_argument("--rounds", type=int, default=2, help="timed runs per arm; the order of the arms rotates")
    p.add_argument("--max-tokens", type=int, default=256, help="token limit per request; 0 uses the limit stored with each trace item")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory", type=float, default=0.85)
    p.add_argument("--serve-args", default="", help="extra arguments for `vllm serve`, in one string")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--clock", type=int, help="pin the graphics clock at this many MHz for all arms (passwordless sudo nvidia-smi); released when the run ends")
    p.add_argument("--arms", default="stock,two-pass", help=f"timed arms, comma separated, from {','.join(HEAD)}")
    p.add_argument("--verify", action="store_true", help="the same as --verify-arms two-pass")
    p.add_argument("--verify-arms", default="", help="arms that get one extra, untimed run with vLLM's own head alongside")
    p.add_argument("--int4", help="the calibrated 4-bit copy for the marlin-int4-gptq arm (default: cache/head_int4_gptq_<model>.pt)")
    p.add_argument("--int4-mixed", help="the calibrated 4-bit copy for the marlin-int4-gptq-mixed arm (default: cache/head_int4_gptq_mixed_<model>.pt)")
    p.add_argument("--skip", type=int, default=0, help="leave out the first requests of the trace (those a calibrated head was fitted on)")
    p.add_argument("--series", help="report: the id of a recorded series (default: the latest)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.series)
    if a.cmd == "replay":
        if not a.run:
            raise SystemExit("replay needs --run <verify run id> (and --cache <states file> unless cache/states_<model>.pt exists)")
        sys.exit(replay(a))
    sys.exit(run(a))


if __name__ == "__main__":
    main()
