"""
The retrieval kernels against FAISS's exact GPU search, on one GPU in one run. Two things are measured:

  1. Whose answer? The reference of this run is the kernel's own full rescore, TwoPassHead(w)(x, prune=False), on a BF16 copy of
     the embeddings: BF16 products summed in FP32, the score rounded to BF16, the lower id on a tie. The records and the output
     call it "the pinned scorer". It is the same contract as the tree of tpc/arith.py with another order of summation, so the two
     can differ where a score lies at a BF16 rounding midpoint (docs/METHOD.md, "Four questions, four comparisons"); the tree
     is not run here. FAISS's flat index scans the embeddings as they were stored, in FP32.
     These are different answers. This run counts, per query, how often the reference's id is not the true nearest passage:
       truth, stored     FP64 scan of the embeddings as the states file stores them, lowest id on an exact tie
       truth, BF16 copy  FP64 scan of the BF16 copies (isolates the rounding of the score from the rounding of the data)
     A states file of tpc.bench.embed_beir is already BF16: there the two scans are the same, and FAISS is given those BF16
     values widened to FP32. `stored_dtype` in the record says which case a run was.
     An id can differ from the truth's without being worse: a corpus with duplicate passages has exact ties, and FAISS does not
     promise the lowest id. So the count that matters is "below the best": the returned passage's true score (FP64, stored
     embeddings) is lower than the best one by more than 1e-12 of it. Where that happens the loss is reported. Numbers, not a gate.
  2. Is it faster than FAISS's exact GPU search (GpuIndexFlatIP with FP32 and with FP16 storage)? Every implementation is timed
     as a blocking call, host memory in and host memory out, because FAISS cannot be replayed inside a CUDA graph:
       FAISS                 index.search(queries, 1) on numpy arrays
       this package, torch   copy the queries into a GPU buffer, replay a CUDA graph captured once per batch size, copy ids back
     Rounds rotate the order. The CUDA-graph times of tpc.bench.turned exclude the copies and are lower.

The gate: the two-pass kernel (tpc/head/kernel.py) and the turned kernels (tpc/head/turned.py: the first pass in rotated axes
fitted to data) return the id of that full rescore on every searched query through this same blocking path. A kernel whose gate
fails is not timed. `turned-2e` stores the leading 2 groups of 128 fitted axes, with the dimensions inside each group mixed
(the `e`); `-corpus` marks axes fitted to passages instead of queries. FAISS runs in its own process and environment: see
tpc/bench/faiss_child.py for the command that builds it.

<states.pt> is {"h": query embeddings [Q, d], "seq": a number per query (queries at or below the median of its distinct values
only fit the axes, the others are searched), "w": passage embeddings [N, d], "src": a description}. tpc.bench.embed_beir
writes one as <out>/states.pt, tpc.bench.embeddings with --states.

    python -m tpc.bench.faiss_cmp run --cache <states.pt> [--rows 0] [--block-n 256] [--stored 2,3] [--fit queries|corpus] [--m 1,16]
                                      [--rounds 3] [--seconds 3] [--faiss-python .venv-faiss/bin/python] [--tmp cache/faiss_tmp]
    python -m tpc.bench.faiss_cmp report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from statistics import median

from tpc.bench.common import RESULTS, SAMPLING, Monitor, append, built, environment, gpu_lock, graph_of, order, passes, print_builds, print_tails, run_id, tail

OUT = RESULTS / "faiss_bench.jsonl"
FAISS = ("faiss-fp32", "faiss-fp16")


def truth(xq, rows, chunk: int = 32768):
    """FP64 scan: (id, score) of the highest inner product per query, the lowest id on an exact tie. `rows` may stay on the CPU."""
    import torch

    xq = xq.double().cuda()
    best = torch.full((len(xq),), -float("inf"), dtype=torch.float64, device="cuda")
    arg = torch.zeros(len(xq), dtype=torch.int64, device="cuda")
    for i in range(0, len(rows), chunk):
        s = xq @ rows[i:i + chunk].cuda().double().T
        v = s.max(1).values
        j = torch.where(s == v[:, None], torch.arange(s.shape[1], device="cuda"), s.shape[1]).min(1).values
        up = v > best
        best[up], arg[up] = v[up], j[up] + i
    return arg, best


def run(a) -> int:
    import numpy as np
    import torch

    from tpc.head.kernel import GROUP, TwoPassHead, whole_blocks
    from tpc.head.turned import TurnedHead, axes

    torch.backends.cuda.matmul.allow_tf32 = False
    rid, ms, tmp = run_id("faiss"), [int(m) for m in a.m.split(",")], Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    with gpu_lock(), torch.inference_mode():
        d = torch.load(a.cache, map_location="cpu")
        h, seq = d["h"], d["seq"].long()
        cut = int(seq.unique().median())                              # queries at or below the median only fit the axes
        wp, n = whole_blocks(d["w"].to(torch.bfloat16), a.block_n, a.rows)                # every row, or the prefix that --rows asks for
        w0, x0, fit = d["w"][:n], h[seq > cut], h[seq <= cut].cuda()                         # FAISS and the true scores: the real rows
        k = w0.shape[1]
        w, xc = wp.cuda().contiguous(), x0.to(torch.bfloat16).contiguous()                   # the kernel: filled up to whole blocks of 16
        x = xc.cuda()
        common = {"run_id": rid, "kind": "faiss_bench", "data": "captured", "states": d["src"], "stored_dtype": str(w0.dtype).replace("torch.", ""),
                  "fit_rows": len(fit), "searched": len(x), "n": n, "corpus_rows": len(d["w"]), "k": k, "block_n": a.block_n, "timing": "blocking call, host memory in and out", "turned_fit": a.fit, **environment()}
        print(f"{rid}: {n} rows x {k}, stored as {common['stored_dtype']}; {len(x)} queries searched. {d['src']}")

        # ---- whose answer ----
        plain, t_plain = built(lambda: TwoPassHead(w, max_m=max(ms), block_n=a.block_n))
        rows_bytes = n * k * 2                                         # the BF16 rows the kernels keep; FAISS keeps its own FP32 or FP16 rows instead
        builds = [{"impl": "two-pass", "fit_s": None, "build_s": t_plain, "extra_bytes": plain.bytes_read}]
        want = torch.cat([plain(x[i:i + max(ms)].contiguous(), prune=False).long().clone() for i in range(0, len(x), max(ms))])
        t_stored, s_stored = truth(x0, w0)
        t_copy, _ = truth(xc, w)
        def below(found):
            """Per query: how far the true score of the returned passage is below the best one, as a share of it (0 = it is a best one)."""
            got = (x0.double().cuda() * w0[found.cpu()].double().cuda()).sum(1)
            gap = (s_stored - got) / s_stored.abs()
            return torch.where(gap > 1e-12, gap, torch.zeros_like(gap))

        loss = below(want)
        ids = {**common, "record": "ids", "queries": len(x),
               "pinned_not_truth_stored": int((want != t_stored).sum()), "pinned_not_truth_copy": int((want != t_copy).sum()),
               "truth_copy_not_truth_stored": int((t_copy != t_stored).sum()), "pinned_below_best": int((loss > 0).sum()),
               "truth_copy_below_best": int((below(t_copy) > 0).sum()),
               "score_loss_mean": float(loss[loss > 0].mean()) if (loss > 0).any() else 0.0, "score_loss_max": float(loss.max())}
        print(f"whose answer, {len(x)} queries. The pinned scorer (BF16 copy, score rounded to BF16, lower id on a tie) returns a passage whose true score is")
        print(f"  below the best one on {ids['pinned_below_best']} queries, by {100 * ids['score_loss_mean']:.3f}% on average and {100 * ids['score_loss_max']:.3f}% at most "
              f"(its id differs from the true nearest of the stored embeddings on {ids['pinned_not_truth_stored']}, of the BF16 copies on {ids['pinned_not_truth_copy']})")
        print(f"  the BF16 copy of the data alone: the true nearest of the copies scores below the best stored one on {ids['truth_copy_below_best']} queries")

        # ---- FAISS, in its own process ----
        stored = w0.numpy() if w0.dtype in (torch.float16, torch.float32) else w0.float().numpy()
        np.save(tmp / "corpus.npy", stored)
        np.save(tmp / "queries.npy", x0.float().numpy())
        picks = {}
        for m in ms:
            for rnd in range(a.rounds):                                 # every query, hard ones included, in a new order every round
                picks[f"m{m}r{rnd}"] = passes(len(x), m, 1000 * rnd + m).numpy()
        np.savez(tmp / "batches.npz", **picks)
        child = subprocess.Popen([a.faiss_python, str(Path(__file__).with_name("faiss_child.py")), str(tmp / "corpus.npy"), str(tmp / "queries.npy"),
                                  str(tmp / "batches.npz")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

        def ask(cmd: dict) -> dict:
            child.stdin.write(json.dumps(cmd) + "\n")
            child.stdin.flush()
            line = child.stdout.readline()
            if not line:
                raise RuntimeError(f"the FAISS process ended (exit code {child.poll()})")
            return json.loads(line)

        try:
            line = child.stdout.readline()
            if not line:
                raise RuntimeError(f"the FAISS process did not start (exit code {child.poll()}): is {a.faiss_python} the environment with faiss-gpu?")
            ready = json.loads(line)
            common.update({"faiss": ready["faiss"], "faiss_numpy": ready["numpy"]})
            for name, s in (ready.get("build_s") or {}).items():       # FAISS's rows are its index: nothing on top of them
                builds.append({"impl": name, "fit_s": None, "build_s": s, "extra_bytes": 0, "rows_bytes": n * k * (2 if name == "faiss-fp16" else 4)})
            fid = ask({"do": "ids", "m": max(ms)})
            for name in FAISS:
                f = torch.tensor(fid[name], device="cuda")
                ids.update({f"{name}_not_truth_stored": int((f != t_stored).sum()), f"{name}_not_pinned": int((f != want).sum()),
                            f"{name}_below_best": int((below(f) > 0).sum())})
                print(f"  FAISS {ready['faiss']} {name}: below the best on {ids[f'{name}_below_best']} queries (id differs from the true nearest on "
                      f"{ids[f'{name}_not_truth_stored']}, from the pinned scorer on {ids[f'{name}_not_pinned']})")
            ids.update({"faiss": ready["faiss"], "faiss_numpy": ready["numpy"]})

            # ---- this package's kernels, through the blocking path ----
            heads = {"bf16": lambda q: torch.nn.functional.linear(q, w).float().argmax(-1), "two-pass": plain}
            sample = fit if a.fit == "queries" else w[torch.randperm(n, generator=torch.Generator().manual_seed(0))[:a.fit_rows].cuda()].float()
            v, t_fit = built(lambda: axes(sample, even=True).cuda())
            for s in [int(s) for s in a.stored.split(",") if s]:
                if s <= k // GROUP:
                    name = f"turned-{s}e{'' if a.fit == 'queries' else '-corpus'}"
                    heads[name], t_head = built(lambda: TurnedHead(w, v, s, max_m=max(ms), block_n=a.block_n))
                    builds.append({"impl": name, "fit_s": t_fit, "build_s": t_head, "extra_bytes": heads[name].bytes_read + 2 * v.numel() * 4})
            for b in builds:
                append(OUT, {**common, "record": "build", "rows_bytes": rows_bytes, **b})
            go, ok, timed = {}, True, list(FAISS)
            for name, fn in heads.items():
                bad = 0
                for m in ms:
                    buf, hold = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda"), {}
                    g = graph_of(lambda _, fn=fn, buf=buf, hold=hold: hold.__setitem__("out", fn(buf)), 1)

                    def call(q, buf=buf, g=g, hold=hold):
                        buf.copy_(q)
                        g.replay()
                        return hold["out"].cpu()

                    go[name, m] = call
                    bad += sum(int((call(xc[i:i + m]).long() != want[i:i + m].cpu()).sum()) for i in range(0, len(xc) - m + 1, m))
                ids[f"{name}_not_pinned"] = bad
                if name == "bf16":
                    print(f"  BF16 matmul + argmax: differs from the pinned scorer on {bad} query results over the batch sizes {ms} (a number, not a gate)")
                    timed.append(name)
                else:
                    print(f"  gate {name}: {'PASS' if bad == 0 else 'FAIL'} ({bad} wrong ids through the blocking path, batch sizes {ms})")
                    ok &= bad == 0
                    if bad == 0:
                        timed.append(name)
            ids["gate"] = "PASS" if ok else "FAIL"
            append(OUT, ids)

            # ---- time and power ----
            with Monitor() as mon:
                for m in ms:
                    spread = {}
                    for rnd in range(a.rounds):
                        qs = [xc[torch.from_numpy(b)].contiguous() for b in picks[f"m{m}r{rnd}"]]
                        for impl in order(tuple(timed), rnd):
                            if impl in FAISS:
                                r = ask({"do": "time", "impl": impl, "m": m, "round": rnd, "warm": 1.0, "seconds": a.seconds})
                                calls, t0, t1, each = r["calls"], r["t0"], r["t1"], r["each_us"]
                            else:
                                for seconds in (1.0, a.seconds):
                                    calls, t0, each = 0, time.monotonic(), []
                                    while time.monotonic() - t0 < seconds:
                                        for q in qs:                  # whole passes only: every query weighs the same
                                            c0 = time.perf_counter()
                                            go[impl, m](q)
                                            each.append((time.perf_counter() - c0) * 1e6)
                                        calls += len(qs)
                                    t1 = time.monotonic()
                            append(OUT, {**common, "record": "kernel", "m": m, "round": rnd, "impl": impl, "us_per_call": (t1 - t0) / calls * 1e6,
                                         "batches": len(qs), "sampling": SAMPLING, "order_seed": 1000 * rnd + m, **mon.summary(t0, t1)})
                            spread.setdefault(impl, []).extend(each)
                    for impl, each in spread.items():                 # the spread over the batches of every round's order, host clock
                        append(OUT, {**common, "record": "tail", "m": m, "impl": impl, "batches": len(qs), "orders": a.rounds, "sampling": SAMPLING,
                                     "tail_iters": len(each) // len(qs), **tail(each)})
        finally:
            try:
                child.stdin.write(json.dumps({"do": "quit"}) + "\n")
                child.stdin.flush()
                child.wait(timeout=30)
            except Exception:
                child.kill()
    report(rid)
    print("GATE PASS" if ok else "GATE FAIL (a kernel whose gate failed was not timed)")
    return int(not ok)


def report(rid: str | None) -> None:
    recs = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    rid = rid or (recs[-1]["run_id"] if recs else None)
    recs = [r for r in recs if r["run_id"] == rid]
    if not recs:
        print("no such run")
        return
    ids, kern = next(r for r in recs if r["record"] == "ids"), [r for r in recs if r["record"] == "kernel"]
    q = ids["queries"]
    ac = [r["ac_online_min"] for r in kern if r.get("ac_online_min") is not None]
    print(f"\n{rid}  {ids['gpu_name']}  {ids['n']} rows x {ids['k']}, stored as {ids['stored_dtype']}  FAISS {ids['faiss']}  captured: {ids['states'][:60]}")
    if "pinned_below_best" in ids:
        print(f"whose answer ({q} queries): the returned passage scores below the true best of the stored embeddings: pinned scorer {ids['pinned_below_best']} "
              f"(by {100 * ids['score_loss_mean']:.3f}% mean, {100 * ids['score_loss_max']:.3f}% max), FAISS FP32 {ids['faiss-fp32_below_best']}, "
              f"FAISS FP16 {ids['faiss-fp16_below_best']}")
    else:
        print(f"whose answer ({q} queries): id differs from the true nearest of the stored embeddings (exact ties included): pinned scorer "
              f"{ids['pinned_not_truth_stored']}, FAISS FP32 {ids['faiss-fp32_not_truth_stored']}, FAISS FP16 {ids['faiss-fp16_not_truth_stored']}")
    print("blocking calls, host memory in and out: median of the rounds in microseconds per call, GPU watts sampled in the timed window, "
          "their product in millijoules per call (the GPU alone)" + ("\nON BATTERY in a timed window: the times are not evidence" if ac and min(ac) == 0 else ""))
    for m in sorted({r["m"] for r in kern}):
        t, p = {}, {}
        for r in kern:
            if r["m"] == m:
                t.setdefault(r["impl"], []).append(r["us_per_call"])
                if r.get("power_w_mean") is not None:
                    p.setdefault(r["impl"], []).append(r["power_w_mean"])
        t, p = {i: median(v) for i, v in t.items()}, {i: median(v) for i, v in p.items()}
        base = min(t[f] for f in FAISS)
        print(f"batch {m}: {'implementation':<14}{'us':>9}{'vs the faster FAISS':>21}{'watts':>8}{'mJ per call':>13}")
        for i, v in t.items():
            print(f"          {i:<14}{v:>9.1f}{base / v:>20.2f}x" + (f"{p[i]:>8.1f}{p[i] * v / 1e3:>13.2f}" if i in p else ""))
    print_tails(recs)
    if kern and not kern[0].get("sampling"):
        print("  timed on 20 random batches per size (a record made before 2026-12-30): at batch 1 that is 20 of the queries")
    one = {}
    for r in kern:
        if r["m"] == 1:
            one.setdefault(r["impl"], []).append(r["us_per_call"])
    if one:
        base = min(median(one[f]) for f in FAISS)
        print_builds(recs, "the faster FAISS", {i: base - median(v) for i, v in one.items() if i not in FAISS})
    print(f"gate: {ids['gate']} (the two-pass and turned kernels against the kernel's full rescore, through the blocking path)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--cache", help="states file: query embeddings h, passage embeddings w (tpc.bench.embed_beir writes one)")
    p.add_argument("--rows", type=int, default=0, help="use the first this many rows (0 = all the kernel can hold)")
    p.add_argument("--stored", default="2,3", help="turned kernels to time: leading groups of 128 fitted axes each one stores, comma separated")
    p.add_argument("--fit", default="queries", choices=("queries", "corpus"), help="what the turned kernels' axes are fitted to")
    p.add_argument("--fit-rows", type=int, default=65536, help="rows sampled for a corpus fit")
    p.add_argument("--m", default="1,16", help="batch sizes, comma separated")
    p.add_argument("--block-n", type=int, default=256, help="rows per tile of the kernel's seed stage: it holds up to 4096 x this many rows")
    p.add_argument("--rounds", type=int, default=3, help="timed rounds per batch size; the order of the implementations rotates")
    p.add_argument("--seconds", type=float, default=3.0, help="length of each timed window")
    p.add_argument("--faiss-python", default=".venv-faiss/bin/python", help="Python of the environment that has faiss-gpu (see tpc/bench/faiss_child.py)")
    p.add_argument("--tmp", default="cache/faiss_tmp", help="where the corpus and queries are written for the FAISS process (cache/ is git-ignored)")
    p.add_argument("--run", "--run-id", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    if a.cmd == "run" and not a.cache:
        p.error("run needs --cache <states.pt>")
    if a.cmd == "run" and not shutil.which(a.faiss_python):
        p.error(f"{a.faiss_python} not found: build the FAISS environment first (the command is in tpc/bench/faiss_child.py)")
    raise SystemExit(run(a) if a.cmd == "run" else report(a.run))


if __name__ == "__main__":
    main()
