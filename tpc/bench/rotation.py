"""
Work study of the certified search in turned axes (rotated axes fitted to the queries, tpc/rotated.py), on captured data. It
counts rows and models bytes and measures no time. There is no kernel for unequal bit widths; tpc/head/turned.py
(tpc/bench/turned.py) is the kernel for the special case of 4 bits in the leading groups and none in the rest.

Unlike the probes `rotate` and `cascade` of tpc/bench/head_bits.py (FP32, best possible floor, no rounding terms), every row
here is searched with the full certificate and compared with the full native scan:

  gate          the top-1 id of every test row equals the native scan's (pinned scorer of tpc/arith.py, lower id on a tie)
  native        rows that still need a native score, per query: mean, p50, p95, max; and fallbacks
  bytes, step   for a batch of 1, 8 or 16 queries served together: the first pass and the rotation matrix are read once, plus
                the native rows of every candidate that any query of the batch left. Queries are shuffled first, so
                neighbours come from different requests. This is the number to compare for a served batch

The input is a states-style file: `h` queries, `w` rows, `seq` (queries with seq at or below the median fit the axes and the
bit plan; only the others are searched), `src`. For an output head that is the file of tpc/bench/states.py; for retrieval,
question embeddings as `h` and passage embeddings as `w`: the states.pt of tpc/bench/embed_beir.py, or the --states file of
tpc/bench/embeddings.py.

    python -m tpc.bench.rotation run --cache cache/emb_beir_nq/states.pt [--rows 1024] [--groups 32,64] [--avg 2,2.5,3] [--device cpu]
                                     [--blocks 128]                       # in brackets: the defaults; --blocks has none
    python -m tpc.bench.rotation report [--run <id>]

Two runs are recorded: one made on Modal (TPC_RESULTS=results/cloud/modal-retrieval-l40s-20261229-125416 re-prints it) and
one on a laptop GPU (results/rotation.jsonl).
"""
from __future__ import annotations

import argparse
import json
import sys

from tpc.bench.common import RESULTS, append, environment, quantiles, run_id

OUT = RESULTS / "rotation.jsonl"
BATCH = (1, 8, 16)


def study(idx, x, want, perm, native_row: int, turns: bool, chunk: int = 64) -> dict:
    """Counts for one index over the test queries x. `want` is the native top-1 of every query."""
    import torch

    left, masks, bad, fall = [], [], 0, 0
    for i in range(0, len(x), chunk):
        part = x[i:i + chunk]
        sel = idx.search(part, 1)
        bad += int((sel.ids[:, 0].to(want.device) != want[i:i + chunk]).sum())
        fall += int(sel.fallback.sum())
        left.append(sel.n_exact.cpu())
        masks.append(idx.alive(part)[0].cpu())
    left = torch.cat(left).double()
    mask = torch.cat(masks)[perm]
    union = {m: sum(int(mask[i:i + m].any(0).sum()) for i in range(0, len(mask) - m + 1, m)) / max(1, len(mask) // m) for m in BATCH}
    first = idx.n * idx.row_bytes + (idx.rotation_bytes if turns else 0)
    return {"rows": len(x), "wrong": bad, "fallbacks": fall, "native_mean": float(left.mean()),
            **{f"native_{p}": v for p, v in quantiles(left.tolist()).items()}, "native_max": float(left.max()),
            "row_bytes": idx.row_bytes, "first_pass_bytes": first,
            **{f"union_batch{m}": union[m] for m in BATCH}, **{f"bytes_step_batch{m}": first + union[m] * native_row for m in BATCH}}


def run(a) -> int:
    import torch

    from tpc.rotated import RotatedIndex, plan_bits, principal_axes

    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    rid, dev, ok = run_id("rotation"), a.device, True
    with torch.inference_mode():
        d = torch.load(a.cache, map_location="cpu")
        h, seq, src = d["h"], d["seq"].long(), d["src"]
        cut = int(seq.unique().median())
        fit, rest = h[seq <= cut].to(dev), h[seq > cut]
        x = rest[torch.linspace(0, len(rest) - 1, min(a.rows, len(rest))).long()].to(dev)
        w = d["w"].to(dev)
        n, k = w.shape
        native_row = k * w.element_size()
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
        base = RotatedIndex(w, None, 4, group=a.reference_group)
        want = torch.cat([base.reference(x[i:i + 64], 1)[:, 0] for i in range(0, len(x), 64)])
        common = {"run_id": rid, "kind": "rotation", "data": "captured", "states": src, "fit_rows": len(fit), "n": n, "k": k,
                  "native_dtype": str(w.dtype), "certified": True}
        print(f"{rid}: {n} rows x {k}, {w.dtype}; axes and bits fitted on {len(fit)} queries, searched with {len(x)} other queries. {src}")
        print(f"{'axes':<10}{'group':>6} {'plan':<30}{'bits':>5} {'gate':>5} {'native mean':>12}{'p50':>7}{'p95':>8}{'max':>8}{'fallb':>6}  "
              f"bytes of one step and ratio to the reference, batch {', '.join(map(str, BATCH))}")
        ref = {}

        def show(axes, group, plan, bits, idx):
            nonlocal ok
            r = study(idx, x, want, perm, native_row, axes != "original")
            if not ref:                                               # the first index shown is the reference
                ref.update({m: r[f"bytes_step_batch{m}"] for m in BATCH})
            rec = {**common, "axes": axes, "group": group, "plan": plan, "bits": bits, "bits_mean": sum(bits) / len(bits), **r,
                   **{f"reference_bytes_step_batch{m}": ref[m] for m in BATCH}, "gate": "PASS" if r["wrong"] == 0 else "FAIL", **environment()}
            append(OUT, rec)
            ok &= r["wrong"] == 0
            ratio = "  ".join(f"{r[f'bytes_step_batch{m}'] / 1e6:7.1f} MB {r[f'bytes_step_batch{m}'] / ref[m]:.2f}x" for m in BATCH)
            print(f"{axes:<10}{group:>6} {plan:<30}{rec['bits_mean']:>5.2f} {rec['gate']:>5} {r['native_mean']:>12.1f}{r['native_p50']:>7.0f}"
                  f"{r['native_p95']:>8.0f}{r['native_max']:>8.0f}{r['fallbacks']:>6}  {ratio}", flush=True)

        show("original", a.reference_group, "4 bits everywhere (reference)", [4] * (k // a.reference_group), base)
        del base
        for group in [int(g) for g in a.groups.split(",")]:
            ng = k // group
            for b in (4, 3):
                if (b, group) != (4, a.reference_group):
                    show("original", group, f"{b} bits everywhere", [b] * ng, RotatedIndex(w, None, b, group=group))
            for axes, v in [("turned", principal_axes(fit))] + [(f"block{b}", principal_axes(fit, block=int(b))) for b in a.blocks.split(",") if b]:
                plans = [("3 bits everywhere", [3] * ng)]
                for avg in map(float, a.avg.split(",")):
                    plans.append((f"{avg:g} bits on average", plan_bits(fit, w, v, group, avg)))
                    plans.append((f"{avg:g} bits, at least 2 each", plan_bits(fit, w, v, group, avg, floor=2)))
                for plan, bits in plans:
                    show(axes, group, plan, bits, RotatedIndex(w, v, bits, group=group))
    print("GATE PASS" if ok else "GATE FAIL", "(certified search, compared with the full native scan; bytes are a model, not a time)")
    return int(not ok)


def report(rid: str | None) -> None:
    if not OUT.exists():
        raise SystemExit(f"{OUT} does not exist. For a cloud run: TPC_RESULTS=results/cloud/<run> python -m tpc.bench.rotation report")
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    for r in rows:
        print(f"{r['axes']:<10}{r['group']:>6} {r['plan']:<30}{r['bits_mean']:>5.2f} {r['gate']:>5} native mean {r['native_mean']:>9.1f} p95 {r['native_p95']:>7.0f}  "
              + "  ".join(f"batch {m}: {r[f'bytes_step_batch{m}'] / r[f'reference_bytes_step_batch{m}']:.2f}x" for m in BATCH))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--cache")
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--groups", default="32,64")
    p.add_argument("--reference-group", type=int, default=128)
    p.add_argument("--avg", default="2,2.5,3")
    p.add_argument("--blocks", default="", help="also fit inside blocks of this many neighbouring dimensions, comma separated")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--run", "--run-id", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run)
    if not a.cache:
        raise SystemExit("run needs --cache <states-style file>")
    sys.exit(run(a))


if __name__ == "__main__":
    main()
