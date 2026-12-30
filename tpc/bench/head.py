"""
Latency of the output head on real hidden states: the two-pass Triton head against the head a server runs today.

  bf16          BF16 matmul, logits to FP32, argmax: the stock head
  two-pass      tpc/head/kernel.py: the same token as its own full scan. Every batch that is timed is checked for that first
                (`prune_errors`, and a GATE line per batch size); tpc/bench/head_check.py is the gate over all states
  marlin-fp8    vLLM's Marlin FP8 GEMM + argmax      not guaranteed to give the same token; needs vLLM
  marlin-int4   vLLM's Marlin int4 GEMM + argmax     not guaranteed to give the same token; needs vLLM

Method: 50 different batches of real states per batch size, because the two-pass head's work depends on the data. Two numbers:
  us_per_call   the mean cost per call, from one CUDA graph of all 50 calls driven for --seconds, implementations interleaved
                and rotated over --rounds so drift in clock or temperature hits them alike
  per call      p50 / p95 / p99 / max of single calls, one graph per batch: the tail a mean hides
Clock, temperature and power are sampled at 10 Hz and stored with every record. By default the clock is left alone, as in
serving: under a power cap each implementation then settles at its own frequency. --clock MHZ pins it for all of them
(660 MHz, in the example below, is a clock the development laptop holds under its power cap: choose one your GPU holds).

    python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt [--m 1,4,8,16] [--rounds 3] [--seconds 5] [--clock 660]
    python -m tpc.bench.head run --synthetic 32768x1024               a random head: plumbing only, not evidence
    python -m tpc.bench.head report [--run-id <id>]                    (CPU only)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from statistics import mean, median

from tpc.bench.common import RESULTS, Monitor, append, drive, each_call, environment, gpu_lock, graph_of, locked_clock, order, quantiles, run_id

OUT = RESULTS / "head_bench.jsonl"
BATCHES = 50


def build(w, block_n: int, chunk: int, max_m: int, marlin: bool):
    """impl name -> function(x) returning token ids."""
    import torch

    from tpc.head.kernel import TwoPassHead

    head = TwoPassHead(w, max_m=max_m, block_n=block_n, chunk=chunk)
    fns = {"bf16": lambda x: torch.nn.functional.linear(x, w).float().argmax(-1), "two-pass": head}
    if marlin:
        try:
            from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import apply_fp8_marlin_linear, prepare_fp8_layer_for_marlin
            from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
            from vllm.scalar_type import scalar_types

            n, k = w.shape
            s = w.float().abs().max() / 448.0                         # 448: the largest finite FP8 (E4M3) value
            layer = torch.nn.Module()
            layer.output_size_per_partition, layer.input_size_per_partition, layer.orig_dtype, layer.logical_widths = n, k, torch.bfloat16, [n]
            layer.weight = torch.nn.Parameter((w.float() / s).to(torch.float8_e4m3fn).t().contiguous(), requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(s[None].float(), requires_grad=False)
            prepare_fp8_layer_for_marlin(layer, size_k_first=True)
            _, q4, s4 = marlin_quantize(w.t().contiguous(), scalar_types.uint4b8, 128)
            zp, ws = torch.empty(0, dtype=torch.int, device="cuda"), torch.zeros(n * 4, dtype=torch.int, device="cuda")
            fns["marlin-fp8"] = lambda x: apply_fp8_marlin_linear(x, layer.weight, layer.weight_scale, None, n, k, None).float().argmax(-1)
            fns["marlin-int4"] = lambda x: apply_gptq_marlin_linear(x, q4, s4, zp, ws, scalar_types.uint4b8, n, k).float().argmax(-1)
        except Exception as e:                                        # vLLM missing, or its internals moved: the exact pair still runs
            print(f"Marlin baselines skipped: {type(e).__name__}: {str(e)[:120]}", flush=True)
    return head, fns


def batches(h, m: int):
    """BATCHES random row-sets of real hidden states, fixed seed, the same for every implementation."""
    import torch

    g = torch.Generator().manual_seed(m)
    return [h[torch.randperm(len(h), generator=g)[:m].cuda()].contiguous() for _ in range(BATCHES)]


def run(a) -> int:
    import torch

    from tpc.bench.states import load_states
    from tpc.head.kernel import SUB

    rid = run_id("headbench")
    ms = [int(x) for x in a.m.split(",")]
    with gpu_lock(), locked_clock(a.clock), torch.inference_mode():
        if a.cache:
            h, w, src = load_states(a.cache)
        else:
            from tpc.bench.head_check import synthetic

            h, w, src = synthetic(*map(int, (a.synthetic or "32768x1024").split("x")))
        head, fns = build(w, a.block_n, a.chunk, max(ms), not a.no_marlin)
        impls = tuple(fns)
        common = {"run_id": rid, "kind": "head_bench", "states": src, "real_states": bool(a.cache), "n": w.shape[0], "k": w.shape[1],
                  "block_n": a.block_n, "chunk": a.chunk, "seconds": a.seconds, "preroll_s": a.preroll, "clock_locked_mhz": a.clock,
                  "screen_bytes": head.bytes_read, "native_bytes": w.numel() * 2, **environment()}
        warm = True
        for m in ms:
            xs = batches(h, m)
            errors, blocks = 0, []
            for x in xs:                                                # the gate of this batch size, before anything is timed
                full = head(x, prune=False).clone()
                errors += int((head(x) != full).sum())
                blocks.append(float(head.cnt[:m].sum(1).float().mean()))    # head.cnt belongs to the pruned call just made
            blocks = mean(blocks)
            if errors:
                print(f"GATE FAIL at M={m}: {errors} of {m * BATCHES} tokens differ from the kernel's own full scan. Nothing more is timed.", flush=True)
                return 1
            print(f"M={m:<2} GATE PASS: the {m * BATCHES} tokens of the timed batches equal the kernel's own full scan", flush=True)
            truth = [fns["bf16"](x).clone() for x in xs]
            same = {i: sum(int((fns[i](x) == t).sum()) for x, t in zip(xs, truth)) for i in impls}
            graphs = {i: graph_of(lambda j, f=fns[i]: f(xs[j]), BATCHES) for i in impls}
            if warm:
                drive(graphs["bf16"], BATCHES, a.warmup)
                warm = False
            for rnd in range(a.rounds):
                for pos, impl in enumerate(order(impls, rnd)):
                    with Monitor() as mon:
                        drive(graphs[impl], BATCHES, a.preroll)
                        calls, t0, t1 = drive(graphs[impl], BATCHES, a.seconds)
                    rec = {**common, "record": "window", "m": m, "round": rnd, "position": pos, "impl": impl, "calls": calls,
                           "prune_errors": errors, "us_per_call": (t1 - t0) / calls * 1e6, **mon.summary(t0, t1)}
                    append(OUT, rec)
                    print(f"M={m:<2} r{rnd} {impl:<12} {rec['us_per_call']:8.1f} us  {rec.get('clock_mhz_mean', 0):6.0f} MHz "
                          f"{rec.get('temp_c_max', 0)} C {rec.get('power_w_mean', 0):6.1f} W", flush=True)
            del graphs
            for impl in impls:
                q = quantiles(each_call(lambda j, f=fns[impl]: f(xs[j]), BATCHES, a.call_iters))
                append(OUT, {**common, "record": "per_call", "m": m, "impl": impl, "same_token_as_bf16": same[impl], "tokens": m * BATCHES,
                             "rescored_blocks_mean": blocks if impl == "two-pass" else None, "blocks_per_row": w.shape[0] // SUB,
                             **{f"call_us_{k}": v for k, v in q.items()}})
                print(f"M={m:<2} per call {impl:<12} p50 {q['p50']:7.1f}  p95 {q['p95']:7.1f}  p99 {q['p99']:7.1f}  max {q['max']:7.1f} us   "
                      f"same token as bf16 {same[impl]}/{m * BATCHES}", flush=True)
    report(rid)
    print("GATE PASS: every timed batch gave the tokens of the kernel's own full scan")
    return 0


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    r0 = rows[0]
    print(f"\n{rid}  {r0['gpu_name']} ({r0['platform']})  head {r0['n']} x {r0['k']}  {r0['states']}")
    print(f"first pass reads {r0['screen_bytes'] / 1e9:.3f} GB, the BF16 head {r0['native_bytes'] / 1e9:.3f} GB")
    print(f"{'M':>2} {'impl':<12} {'us/call':>9} {'range over rounds':>21} {'vs bf16':>9} {'saved':>9}   per call p50 / p95 / p99 (us)   same token")
    for m in dict.fromkeys(r["m"] for r in rows):
        win = {}
        for r in rows:
            if r["m"] == m and r["record"] == "window":
                win.setdefault(r["impl"], []).append(r["us_per_call"])
        per = {r["impl"]: r for r in rows if r["m"] == m and r["record"] == "per_call"}
        base = median(win["bf16"])
        for impl, v in win.items():
            c = per.get(impl, {})
            tail = f"{c['call_us_p50']:7.1f} / {c['call_us_p95']:7.1f} / {c['call_us_p99']:7.1f}" if c else ""
            agree = f"{c['same_token_as_bf16']}/{c['tokens']}" if c else ""
            print(f"{m:>2} {impl:<12} {median(v):9.1f} {f'[{min(v):.1f}, {max(v):.1f}]':>21} {base / median(v):8.2f}x {base - median(v):8.1f}   {tail}   {agree}")
    clocks = [r["clock_mhz_mean"] for r in rows if r.get("clock_mhz_mean") is not None]
    temps = [r["temp_c_max"] for r in rows if r.get("temp_c_max") is not None]
    if clocks:
        how = f"locked at {r0['clock_locked_mhz']} MHz" if r0.get("clock_locked_mhz") else "not locked"
        print(f"graphics clock {min(clocks):.0f} to {max(clocks):.0f} MHz ({how}), highest temperature {max(temps)} C")
    if not r0.get("real_states", True):
        print("SYNTHETIC head and states: this checks the plumbing and says nothing about a real model.")
    print("us/call is the median over rounds. marlin-fp8 and marlin-int4 are approximate heads: they may pick another token.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--cache")
    p.add_argument("--synthetic", help="NxK random head instead of captured states")
    p.add_argument("--clock", type=int, help="pin the graphics clock at this many MHz (passwordless sudo nvidia-smi)")
    p.add_argument("--run-id", "--run", help="report: a run id (default: the latest run)")
    p.add_argument("--m", default="1,4,8,16")
    p.add_argument("--block-n", type=int, default=64)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--preroll", type=float, default=1.0)
    p.add_argument("--warmup", type=float, default=10.0)
    p.add_argument("--call-iters", type=int, default=20, help="timed replays of each single-call graph")
    p.add_argument("--no-marlin", action="store_true")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run_id)
    t0 = time.time()
    code = run(a)
    print(f"{time.time() - t0:.0f} s")
    sys.exit(code)


if __name__ == "__main__":
    main()
