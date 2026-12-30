"""
Work study on captured indexer tensors (tpc/bench/indexer_capture.py): does a two-pass indexer skip native scores on the rows a
real model scores, and does a first pass in turned axes (rotated axes fitted to sample queries or keys) with unequal bits per
group (tpc/indexer/turned.py) read fewer bytes than the plain low-bit first pass (tpc/indexer/search.py)? Three readings, in
this order:

  1. plain      the plain first pass at a few bit widths and group sizes: share of the visible keys that still need a native
                score, and modelled bytes against a native scan
  2. spectrum   how much of the length of queries and keys lies in their strongest directions: this is what turned axes can use
  3. turned     the first pass in other axes (stored dimensions reordered, or principal directions of queries or keys) with
                bits allocated per group, at several average widths; the same counts and bytes

Every search is compared with the full native scan of the same row (the gate: identical id sets, every row). The native scorer is
the FP64 reference of tpc/indexer/reference.py, not the model's own FP32 sum: `capture` records say on how many rows the two
select different blocks, and whether those differences lie inside the rounding of the model's own scores.

Axes and bit plans are fitted on the first document of the capture (its `q_fit` queries and its keys, per layer) and every other
document is searched. With `--fit same` they are also fitted on the searched document's own `q_fit` and keys, which a server
could only do by refitting per request: read it as an upper bound. A row's bytes are

    visible keys x first-pass bytes per key  +  bytes read once per query (the matrix)  +  keys scored natively x native bytes

against  visible keys x native bytes  for the scan. There is no indexer kernel: this counts work and models bytes, not time.

    python -m tpc.bench.indexer_turned run --captures cache/qsa/<name> [--rows 96] [--plain 4:32,6:32,6:32:16] [--axes identity,sorted,queries,keys,product]
            [--groups 16,32] [--avg 3,4,5,6] [--floors 0,3] [--fit other,same] [--configs joint+rescore] [--device cuda]
    python -m tpc.bench.indexer_turned report [--run <id>] [--by-layer]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import defaultdict

from tpc.bench.common import RESULTS, append, environment, quantiles, run_id
from tpc.bench.indexer import CONFIGS

OUT = RESULTS / "indexer_turned.jsonl"
TOPS = (8, 16, 32, 64)
NEAR = 1e-5                                                           # relative: inside the rounding of an FP32 sum of 4 x 128 products


def spectrum(x) -> dict:
    """Share of the summed squared length of the rows x [R, d] in their strongest 8, 16, 32, 64 principal directions, and how
    many directions hold 90% and 99% of it."""
    import torch

    x = x.double().reshape(-1, x.shape[-1])
    ev = torch.linalg.eigvalsh(x.T @ x).flip(0).clamp_min(0)
    cum = ev.cumsum(0) / ev.sum()
    return {**{f"top{t}": float(cum[t - 1]) for t in TOPS if t <= len(ev)}, "dims_for_90": int((cum < 0.9).sum()) + 1, "dims_for_99": int((cum < 0.99).sum()) + 1,
            "participation": float(ev.sum() ** 2 / ev.square().sum())}


def inside(x, basis, top: int) -> float:
    """Share of the squared length of the rows x that lies in the first `top` columns of `basis`."""
    x = x.double().reshape(-1, x.shape[-1])
    return float((x @ basis[:, :top].to(x.device)).square().sum() / x.square().sum())


def against_model(c, ref, dev) -> dict:
    """The native scan's top-k against the blocks the model chose: rows that differ, and rows that differ by more than rounding."""
    import torch

    blocks, scores, k = c["model_blocks"].to(dev), c["model_scores"].to(dev), int(c["topk"])
    differ = beyond = compared = 0
    for m in range(len(ref)):
        mine, theirs = set(ref[m][ref[m] >= 0].tolist()), set(blocks[m][blocks[m] >= 0].tolist())
        if len(theirs) < k:
            continue                                                  # the query saw fewer than k blocks: nothing to choose
        compared += 1
        if mine != theirs:
            differ += 1
            cut = float(scores[m, list(theirs)].min())
            swapped = torch.tensor(sorted(mine ^ theirs), device=dev)
            beyond += bool(((scores[m, swapped] - cut).abs() > NEAR * max(abs(cut), 1e-30)).any())
    return {"rows_compared_with_the_model": compared, "rows_native_set_differs_from_the_model": differ, "rows_differing_beyond_fp32_rounding": beyond}


def one(idx, q, w, k, valid, ref, native_bytes: float, cfg: str, rows: int) -> dict:
    from tpc.indexer.search import as_set

    t0 = time.perf_counter()
    sel = idx.search(q, w, k, valid=valid, rows=rows, **CONFIGS[cfg])
    dt = time.perf_counter() - t0
    nv = valid.sum(1).clamp_min(1).double()
    need = sel.n_exact.double()
    traffic = (nv * idx.row_bytes + idx.extra_bytes + need * native_bytes) / (nv * native_bytes)
    exact = int((as_set(sel.ids) == ref).all(1).sum())
    return {"config": cfg, "rows": len(q), "exact_rows": exact, "fallbacks": int(sel.fallback.sum()), "row_bytes": float(idx.row_bytes),
            "extra_bytes": int(idx.extra_bytes), "native_bytes_per_key": native_bytes, "visible": [int(x) for x in nv.tolist()],
            "native": [int(x) for x in need.tolist()], **{f"native_share_{p}": v for p, v in quantiles((need / nv).tolist(), (0.5, 0.95)).items() if p != "n"},
            **{f"traffic_{p}": v for p, v in quantiles(traffic.tolist(), (0.5, 0.95)).items() if p != "n"},
            "traffic_total": float((nv * idx.row_bytes + idx.extra_bytes + need * native_bytes).sum() / (nv * native_bytes).sum()),
            "prototype_seconds": round(dt, 2), "gate": "PASS" if exact == len(q) else "FAIL"}


def run(a) -> int:
    import torch

    from tpc.indexer import IndexerIndex
    from tpc.indexer.search import as_set
    from tpc.indexer.turned import TurnedIndexerIndex, fit_axes, plan
    from tpc.rotated import principal_axes

    torch.backends.cuda.matmul.allow_tf32 = False
    root = pathlib.Path(a.captures)
    index = json.loads((root / "captures.json").read_text())
    files = index["files"]
    bad_capture = [f["file"] for f in files if not f["gate"]["pass"]]
    if bad_capture:
        raise SystemExit(f"the capture gate failed for {bad_capture[:3]}: these tensors are not evidence")
    docs = list(dict.fromkeys(f["doc"] for f in files))
    layers = sorted({f["layer"] for f in files})
    if a.layers:
        layers = [x for x in layers if x in {int(v) for v in a.layers.split(",")}]
    fit_doc, tests = docs[0], (docs[1:] or docs[:1])
    by = {(f["doc"], f["layer"]): f for f in files}
    rid, dev = run_id("indexerturned"), a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
    common = {"run_id": rid, "kind": "indexer_turned", "data": index.get("data", "captured"), "model": index["model"], "captures": root.name,
              "fit_doc": fit_doc, "device": dev, **environment()}
    plains = [(lambda v: (v[0], v[1], v[2] if len(v) > 2 else v[1]))([int(y) for y in x.split(":")]) for x in a.plain.split(",") if x]
    turned = [(ax, int(g), float(avg), int(fl)) for ax in a.axes.split(",") if ax for g in a.groups.split(",") for avg in a.avg.split(",")
              for fl in a.floors.split(",") if float(avg) >= int(fl)]
    cfgs = a.configs.split(",")
    print(f"{rid}: {index['model']} ({common['data']}), layers {layers}; axes and bits from document {fit_doc}, searched: {tests}"
          + ("  [the same document: only one was captured]" if tests == [fit_doc] else ""), flush=True)
    bad = 0
    with torch.inference_mode():
        for layer in layers:
            fitc = torch.load(root / by[(fit_doc, layer)]["file"])
            qf, kf = fitc["q_fit"].float().to(dev), fitc["keys"].float().to(dev)
            for doc in tests:
                c = fitc if doc == fit_doc else torch.load(root / by[(doc, layer)]["file"])
                take = torch.linspace(0, len(c["q"]) - 1, min(a.rows, len(c["q"]))).long()
                q, w, valid = c["q"][take].float().to(dev), c["w"][take].float().to(dev), c["valid"][take].to(dev)
                keys, k, per_dim = c["keys"].float().to(dev), int(c["topk"]), float(c.get("native_bytes_per_dim", 2.0))
                native_bytes = per_dim * keys.shape[1]
                here = {**common, "layer": layer, "doc": doc, "tokens": by[(doc, layer)]["tokens"], "n": len(keys), "heads": q.shape[1], "dim": keys.shape[1], "k": k}
                base = IndexerIndex(keys, None, bits=4, group=32)
                ref = as_set(base.reference(q, w, k, valid=valid))
                sub = {key: c[key][take] for key in ("model_blocks", "model_scores")}
                append(OUT, {**here, "record": "capture", "rows": len(q), "capture_gate": by[(doc, layer)]["gate"], **against_model({**sub, "topk": k}, ref, dev)})
                own_q, own_k = c["q_fit"].float().to(dev), keys
                vq, vk = principal_axes(qf.reshape(-1, qf.shape[-1])), principal_axes(kf)
                rot = fitc["q"].shape[-1] // 2                        # the leading half of the dimensions carries the rotary position here
                append(OUT, {**here, "record": "spectrum", "fit_queries": spectrum(qf), "fit_keys": spectrum(kf), "queries": spectrum(own_q), "keys": spectrum(own_k),
                             "test_queries_inside_fit_query_top32": inside(own_q, vq, 32), "test_keys_inside_fit_key_top32": inside(own_k, vk, 32),
                             "test_queries_inside_fit_key_top32": inside(own_q, vk, 32), "test_keys_inside_fit_query_top32": inside(own_k, vq, 32),
                             "query_share_in_leading_half_of_dims": float(own_q[..., :rot].double().square().sum() / own_q.double().square().sum()),
                             "key_share_in_leading_half_of_dims": float(own_k[..., :rot].double().square().sum() / own_k.double().square().sum())})

                def show(family, axes, group, bits, avg, fit, idx, floor=None, bound_group=None):
                    nonlocal bad
                    for cfg in cfgs:
                        r = one(idx, q, w, k, valid, ref, native_bytes, cfg, a.screen_rows)
                        append(OUT, {**here, "record": "work", "family": family, "axes": axes, "group": group, "bound_group": bound_group or group, "bits": bits,
                                     "bits_mean": sum(bits) / len(bits), "avg": avg, "floor": floor, "fit": fit, **r})
                        bad += r["gate"] != "PASS"
                        if not a.verbose:
                            continue
                        print(f"L{layer:<3}{doc[:8]:<9}{family:<7}{axes:<9}g{group:<3} {str(avg or ''):<4}{fit or '':<6}{cfg:<16} exact {r['exact_rows']}/{r['rows']}  "
                              f"native p50 {r['native_share_p50']:6.1%} p95 {r['native_share_p95']:6.1%}  row {r['row_bytes']:5.1f} B  traffic {r['traffic_total']:.3f}x  "
                              f"bits {bits if family == 'turned' else bits[0]}  {r['prototype_seconds']:.0f} s", flush=True)

                for b, g, bg in plains:
                    show("plain", "stored", g, [b] * (keys.shape[1] // g), None, None,
                         base if (b, g, bg) == (4, 32, 32) else IndexerIndex(keys, None, bits=b, group=g, bound_group=bg), bound_group=bg)
                for fit in a.fit.split(","):
                    fq, fk = (qf, kf) if fit == "other" else (own_q, own_k)
                    if fit == "same" and doc == fit_doc:
                        continue                                      # already the same document
                    for axes, g, avg, floor in turned:
                        v = fit_axes(axes, fq, fk, g)
                        v = None if v is None else v.float().double()                 # FP32 entries: the certificate holds for any matrix, and FP32 halves its bytes
                        bits = plan(fq, fk, v, g, avg, floor)
                        show("turned", axes, g, bits, avg, "same" if (fit == "same" or doc == fit_doc) else "other", TurnedIndexerIndex(keys, v, bits, g), floor)
                print(f"layer {layer}, document {doc}: done ({len(q)} rows, {len(keys)} blocks)", flush=True)
                del base
    report(rid)
    print("GATE", "FAIL" if bad else "PASS", "(every search compared with the full native scan of the same row; bytes are a model, not a time)")
    return int(bool(bad))


def octave(v: int) -> int:
    return 1 << max(v, 1).bit_length() - 1


def report(rid: str | None, by_layer: bool = False) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    r0 = rows[0]
    work = [r for r in rows if r["record"] == "work"]
    docs = list(dict.fromkeys(r["doc"] for r in work))
    print(f"\n{rid}  {r0['model']}  data: {r0['data'].upper()}  layers {sorted({r['layer'] for r in work})}  axes and bits from {r0['fit_doc']}, searched {docs}")
    cap = [r for r in rows if r["record"] == "capture"]
    passed = sum(bool(r["capture_gate"]["pass"]) for r in cap)
    print(f"capture: {sum(r['rows'] for r in cap)} rows in {len(cap)} files, capture gate PASS in {passed} of {len(cap)}. Against the blocks the model chose "
          f"({sum(r['rows_compared_with_the_model'] for r in cap)} rows): the FP64 native scan selects a different set on "
          f"{sum(r['rows_native_set_differs_from_the_model'] for r in cap)} rows, on {sum(r['rows_differing_beyond_fp32_rounding'] for r in cap)} by more than "
          f"FP32 rounding of the model's own scores.")
    spec = [r for r in rows if r["record"] == "spectrum"]
    if spec:
        mean = lambda f: sum(f(r) for r in spec) / len(spec)                                      # noqa: E731
        dim = spec[0]["dim"]
        tops = [t for t in TOPS if all(f"top{t}" in r[name] for r in spec for name in ("queries", "keys"))]
        print(f"\nspectrum (mean over layers and documents; {dim} directions, so an even spread would put "
              f"{', '.join(f'{t / dim:.0%}' for t in tops)} in the top {', '.join(map(str, tops))})")
        for name in ("queries", "keys"):
            print(f"  {name:<8} " + "  ".join(f"top {t}: {mean(lambda r: r[name][f'top{t}']):5.1%}" for t in tops)
                  + f"   90% in {mean(lambda r: r[name]['dims_for_90']):.0f} directions, 99% in {mean(lambda r: r[name]['dims_for_99']):.0f}")
        print(f"  from the fit document's top 32 directions: {mean(lambda r: r['test_queries_inside_fit_query_top32']):.1%} of the searched document's query length "
              f"(query axes), {mean(lambda r: r['test_keys_inside_fit_key_top32']):.1%} of its key length (key axes); "
              f"keys in query axes {mean(lambda r: r['test_keys_inside_fit_query_top32']):.1%}, queries in key axes {mean(lambda r: r['test_queries_inside_fit_key_top32']):.1%}")
        print(f"  share of the length in the leading half of the stored dimensions: queries {mean(lambda r: r['query_share_in_leading_half_of_dims']):.1%}, "
              f"keys {mean(lambda r: r['key_share_in_leading_half_of_dims']):.1%}")
    groups = defaultdict(list)
    for r in work:
        groups[(r["family"], r["axes"], r["group"], r["avg"] if r["family"] == "turned" else r["bits"][0], r["fit"], r["config"],
                r.get("floor") if r["family"] == "turned" else r.get("bound_group", r["group"]))].append(r)

    def total(rs, docs_=None, lo=0, hi=1 << 60):
        num = den = n = 0
        share = []
        for r in rs:
            if docs_ and r["doc"] not in docs_:
                continue
            for v, e in zip(r["visible"], r["native"]):
                if lo <= v < hi:
                    num += v * r["row_bytes"] + r["extra_bytes"] + e * r["native_bytes_per_key"]
                    den += v * r["native_bytes_per_key"]
                    share.append(e / v)
                    n += 1
        return (num / den if den else float("nan")), share, n

    def label(key) -> str:
        family, axes, group, level, _, _, extra = key
        if family == "plain":
            return f"plain {level} bits, groups of {group}" + (f", error radius per {extra}" if extra != group else "")
        return f"{axes}, groups of {group}, {level:g} bits" + (f", at least {extra}" if extra else "")

    octs = sorted({octave(v) for r in work for v in r["visible"]})
    print(f"\n{'first pass':<44}{'fit':<7}{'configuration':<17}{'exact':>11}{'bits':>6}{'row B':>7}{'native p50':>11}{'p95':>7}{'bytes':>8}   bytes by visible blocks "
          + " ".join(f"{o // 1024}K+" if o >= 1024 else f"{o}+" for o in octs))
    for key, rs in groups.items():
        t, share, n = total(rs)
        q = quantiles(share, (0.5, 0.95))
        fit, cfg, name = key[4], key[5], label(key)
        print(f"{name:<44}{fit or '':<7}{cfg:<17}{sum(r['exact_rows'] for r in rs):>5}/{sum(r['rows'] for r in rs):<5}{sum(r['bits_mean'] for r in rs) / len(rs):>6.2f}"
              f"{sum(r['row_bytes'] for r in rs) / len(rs):>7.1f}{q['p50']:>11.1%}{q['p95']:>7.1%}{t:>7.3f}x   "
              + " ".join(f"{total(rs, None, o, 2 * o)[0]:5.3f}" for o in octs))
        if by_layer:
            for layer in sorted({r["layer"] for r in rs}):
                tl, sl, _ = total([r for r in rs if r["layer"] == layer])
                print(f"    layer {layer:<3} native p50 {quantiles(sl, (0.5,))['p50']:6.1%}  bytes {tl:.3f}x")
    print("native = share of the visible keys that still need a native score. bytes = modelled bytes read against a native scan (below 1 is a saving).")

    # best plain against best turned: chosen on the first searched document, read on the others (on the same one if there is only one)
    choose, read = docs[:1], (docs[1:] or docs[:1])
    for fit in sorted({k[4] for k in groups if k[0] == "turned"}, key=str):
        best = {}
        for fam in ("plain", "turned"):
            cands = [(total(rs, choose)[0], k) for k, rs in groups.items() if k[0] == fam and (fam == "plain" or k[4] == fit)]
            if cands:
                best[fam] = min(cands, key=lambda x: x[0])[1]
        if len(best) == 2:
            tp, tt = total(groups[best["plain"]], read)[0], total(groups[best["turned"]], read)[0]
            print(f"\nbest plain against best turned (fit: {fit} document), chosen on {choose}, read on {read}"
                  + ("  [chosen and read on the same rows: only one searched document]" if choose == read else "") + ":")
            for fam, t in (("plain", tp), ("turned", tt)):
                rs = [r for r in groups[best[fam]] if r["doc"] in read]
                sh = quantiles([e / v for r in rs for v, e in zip(r["visible"], r["native"])], (0.5, 0.95))
                print(f"  {fam:<7}{label(best[fam])}, {best[fam][5]}: {t:.3f}x of a native scan; {sum(r['row_bytes'] for r in rs) / len(rs):.0f} bytes per key in the "
                      f"first pass; keys that still need a native score p50 {sh['p50']:.1%}, p95 {sh['p95']:.1%}")
            print(f"  turned / plain = {tt / tp:.3f}   (0.8 or less was set as a win before the run, 1.0 or more as a loss)")
    if r0["data"] != "captured":
        print("RANDOM MODEL: this exercises the code. It is not evidence about any real model.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--captures", help="directory with captures.json and the capture files")
    p.add_argument("--rows", type=int, default=96, help="test rows per file, evenly taken")
    p.add_argument("--layers", default="", help="only these layers, comma separated")
    p.add_argument("--plain", default="4:32,5:32,6:32,7:32,8:32,4:16,5:16,6:16,6:64,6:32:16,6:64:16", help="plain first passes as bits:group[:g], comma separated; g = dimensions per error radius of the bound (default: the group)")
    p.add_argument("--axes", default="identity,sorted,queries,keys,product", help="axes of the turned first pass (fit_axes in tpc/indexer/turned.py), comma separated")
    p.add_argument("--groups", default="16,32", help="dimensions per group of the turned first pass, comma separated")
    p.add_argument("--avg", default="3,4,5,6", help="average bits per stored value of a bit plan, comma separated")
    p.add_argument("--floors", default="0,3", help="the fewest bits a group may get in a bit plan; 0 lets a group go unstored")
    p.add_argument("--verbose", action="store_true", help="one line per setting, layer and document")
    p.add_argument("--fit", default="other", help="other, same, or other,same")
    p.add_argument("--configs", default="joint+rescore", help=f"search configurations, comma separated, from {','.join(CONFIGS)}")
    p.add_argument("--screen-rows", type=int, default=4, help="query rows per first-pass batch (bounds memory)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--run", "--run-id", help="report: a run id (default: the latest run)")
    p.add_argument("--by-layer", action="store_true", help="report: one more line per layer under every setting")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run, a.by_layer)
    if not a.captures:
        raise SystemExit("run needs --captures <directory>")
    sys.exit(run(a))


if __name__ == "__main__":
    main()
