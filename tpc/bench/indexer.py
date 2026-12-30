"""
How much native scoring a sparse-attention indexer can skip while still selecting exactly the native top-k.

For every setting it builds a low-bit copy of the index keys, runs four two-pass configurations and compares each with
the full native scan (the gate: identical id sets, every row):

    independent+rescore    per-head bound; the k keys that lead the first pass are scored natively and set the floor; every
                           key the bound cannot put under the floor is re-scored
    joint+certified        joint bound on every key; winners certified without a native score
    joint-on-undecided     per-head bound first, the joint bound only on keys that one left undecided
    joint+rescore          as the first, with the joint bound applied to the keys the per-head bound could not rule out

Reported per setting: share of keys ruled out, share certified as winners, share that still needs a native score (mean and
p95 over queries), fallback rate, and a traffic model
    bytes read = first-pass bytes per key + native share * native bytes per key,     relative to the native scan.
A two-pass indexer only pays when that ratio is clearly under 1. With FP8 native keys the first pass must use fewer than
8 bits to have any chance.

There is no indexer kernel: this is plain PyTorch, so it measures avoidable work, not latency. It runs on a CPU as well
(--device cpu).
By default the tensors are synthetic (tpc/indexer/search.py), which shows how the answer depends on the data and nothing
about a real model. --capture reads tensors recorded from a model instead: one file written by tpc/bench/indexer_capture.py,
or any file of this layout:
    {"q": [M, H, d], "w": [M, H], "keys": [N, d] native values, "topk": int,
     optional "gain": [N], "valid": [M, N] bool, "native_bytes_per_dim": float, "name": str}
No run with --capture is on record: the recorded study on captured tensors is tpc.bench.indexer_turned.

    python -m tpc.bench.indexer run [--presets qsa,qsa-bf16,dsa] [--n 32768] [--m 16] [--bits 4,6,8] [--structure 0,0.5,0.8]
    python -m tpc.bench.indexer run --capture cache/qsa/<name>/cap_<tokens>_<document>_L<layer>.pt
    python -m tpc.bench.indexer report [--run-id <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from tpc.bench.common import RESULTS, append, environment, run_id

OUT = RESULTS / "indexer_bench.jsonl"
CONFIGS = {
    "independent+rescore": dict(method="seeded", bound="independent"),
    "joint+certified": dict(method="interval", bound="joint"),
    "joint-on-undecided": dict(method="interval", bound="joint", joint_on="undecided"),
    "joint+rescore": dict(method="seeded", bound="joint", joint_on="undecided"),
}


def study(idx, q, w, k: int, native_bytes: float, valid=None, rows: int = 4) -> list[dict]:
    """One record per configuration."""
    import torch

    from tpc.indexer.search import as_set

    ref = as_set(idx.reference(q, w, k, valid=valid))
    nv = torch.full((len(q),), idx.n, device=q.device) if valid is None else valid.sum(1)
    nv = nv.clamp_min(1).double()
    lo, hi, _ = idx.bounds(q[:rows], w[:rows], "independent")
    spread = idx.native(q[:rows], w[:rows]).double().std(1, keepdim=True).clamp_min(1e-300)
    width = float(((hi.double() - lo.double()) / spread).median())
    out = []
    for name, kw in CONFIGS.items():
        t0 = time.perf_counter()
        sel = idx.search(q, w, k, valid=valid, rows=rows, **kw)
        dt = time.perf_counter() - t0
        share = sel.n_exact.double() / nv
        first = idx.proxy.screen_bytes / idx.n
        out.append({"config": name, "exact_rows": int((sel.ids == ref).all(1).sum()), "rows": len(q), "k": k,
                    "rejected": float((sel.n_reject.double() / nv).mean()), "certified": float((sel.n_accept.double() / nv).mean()),
                    "native_share": float(share.mean()), "native_share_p50": float(share.quantile(0.5)), "native_share_p95": float(share.quantile(0.95)),
                    "joint_evaluated": float((sel.n_tight.double() / nv).mean()), "fallback_rate": float(sel.fallback.double().mean()),
                    "first_pass_bytes_per_key": first, "native_bytes_per_key": native_bytes,
                    "traffic_ratio": (first + float(share.mean()) * native_bytes) / native_bytes,
                    "interval_width_over_score_std": width, "prototype_seconds": round(dt, 3)})
    return out


def run(a) -> int:
    import torch

    from tpc.indexer import PRESETS, IndexerIndex, synthetic
    from tpc.indexer.reference import KEY_BYTES, native_keys

    rid = run_id("indexer")
    dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
    common = {"run_id": rid, "kind": "indexer_bench", "device": dev, **environment()}
    bad = 0
    with torch.inference_mode():
        if a.capture:
            c = torch.load(a.capture)
            q, w, keys = c["q"].float().to(dev), c["w"].float().to(dev), c["keys"].float().to(dev)
            gain = c["gain"].float().to(dev) if c.get("gain") is not None else None
            valid = c["valid"].to(dev) if c.get("valid") is not None else None
            per_dim = float(c.get("native_bytes_per_dim", 2.0))       # 2 bytes per dimension (BF16 keys) when the file does not say
            settings = [(c.get("name", a.capture), None, (q, w, keys, gain, valid, int(c["topk"]), per_dim))]
        else:
            settings = [(p, s, None) for p in a.presets.split(",") for s in map(float, a.structure.split(","))]
        for name, structure, cap in settings:
            if cap is None:
                preset = PRESETS[name]
                raw, q, w = synthetic(preset, a.n, a.m, seed=a.seed, structure=structure, device=dev)
                keys, gain = native_keys(raw, preset.key_format)
                valid, k, per_dim = None, min(preset.topk, a.n // 2), KEY_BYTES[preset.key_format]
            else:
                q, w, keys, gain, valid, k, per_dim = cap
            for bits in map(int, a.bits.split(",")):
                idx = IndexerIndex(keys, gain, bits=bits, group=a.group)
                for rec in study(idx, q, w, k, per_dim * idx.d, valid, a.rows):
                    rec = {**common, "data": "captured" if cap else "synthetic", "preset": name, "structure": structure, "n": idx.n, "heads": q.shape[1],
                           "dim": idx.d, "bits": bits, "group": a.group, "seed": a.seed, **rec}
                    append(OUT, rec)
                    bad += rec["exact_rows"] != rec["rows"]
                    print(f"{name:<9} structure {structure} bits {bits} {rec['config']:<20} exact {rec['exact_rows']}/{rec['rows']}  "
                          f"native share {rec['native_share']:.1%}  traffic x{rec['traffic_ratio']:.2f}", flush=True)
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
    print(f"\n{rid}  {r0.get('gpu_name', 'no GPU')} ({r0['platform']}), {r0['device']}  data: {r0['data'].upper()}")
    print(f"{'setting':<34} {'bits':>4} {'configuration':<20} {'exact':>7} {'ruled out':>9} {'certified':>9} {'native':>7} {'p95':>7} {'joint on':>8} {'fallback':>8} {'traffic':>8}")
    for r in rows:
        what = f"{r['preset']} H{r['heads']} top-{r['k']} of {r['n']}" + (f" s={r['structure']}" if r["structure"] is not None else "")
        print(f"{what:<34} {r['bits']:>4} {r['config']:<20} {r['exact_rows']:>3}/{r['rows']:<3} {r['rejected']:>9.1%} {r['certified']:>9.1%} "
              f"{r['native_share']:>7.1%} {r['native_share_p95']:>7.1%} {r['joint_evaluated']:>8.1%} {r['fallback_rate']:>8.1%} {r['traffic_ratio']:>7.2f}x")
    print("native = share of keys that still need a native score. traffic = bytes read relative to the native scan (below 1 is a saving).")
    if r0["data"] == "synthetic":
        print("SYNTHETIC tensors: this shows how pruning depends on the data. It is not evidence about any real model.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--presets", default="qsa,qsa-bf16,dsa", help="synthetic shapes from tpc/indexer/reference.py, comma separated")
    p.add_argument("--capture", help="one capture file of tpc.bench.indexer_capture, instead of synthetic tensors")
    p.add_argument("--n", type=int, default=32768, help="synthetic keys per index")
    p.add_argument("--m", type=int, default=16, help="synthetic query rows")
    p.add_argument("--bits", default="4,6,8", help="bit widths of the first pass, comma separated")
    p.add_argument("--structure", default="0,0.5,0.8", help="weight of the shared topic direction in the synthetic tensors (0 = independent random directions)")
    p.add_argument("--group", type=int, default=32, help="dimensions per scale and per error radius of the low-bit copy")
    p.add_argument("--rows", type=int, default=4, help="query rows per first-pass batch (bounds memory)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", help="cuda, or cpu (also used when no GPU is found)")
    p.add_argument("--run-id", "--run", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run_id)
    sys.exit(run(a))


if __name__ == "__main__":
    main()
