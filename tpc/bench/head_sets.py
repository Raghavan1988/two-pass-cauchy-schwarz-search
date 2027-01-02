"""
The output head on hidden states from several kinds of text: does the two-pass head hold up away from English word problems,
and how often does a 4-bit head pick another token there? Counts on captured states, per states file and per language. No
server and no timing (for kernel time on a set: tpc.bench.head run --cache <its states file>).

Per set, and per language where the trace ids name one (tpc/bench/states.py stores them; an id reads <set>-<lang>-<number>):

  gate        the two-pass head (tpc/head/kernel.py) against its own full scan (prune=False) on every row. Batch sizes 1 to 16
              are cycled, as in tpc/bench/head_check.py
  work        16-token blocks the second pass re-scores per row: mean, p50, p90, p99, the largest, and rows that were scanned whole
  4-bit heads rows on which a 4-bit copy of the head picks another token than the kernel's full scan:
                rtn          round to nearest, the layout of vLLM's Marlin INT4 head (tpc/bench/int4_gptq.py: scales, nearest)
                name=file    calibrated copies made by tpc/bench/int4_gptq.py, as many as --int4 names
              These are float products of the copies, not the Marlin kernel: a count of what the copy changes, as in
              int4_gptq's own check. vLLM's verify runs (tpc/e2e/run.py --verify-arms) count the kernel itself
  torch head  rows on which PyTorch's BF16 head (F.linear, argmax) differs from the full scan: what another order of the same
              sums changes. It is the floor under the counts above

The 4-bit counts are made on the held-out half of each set: the rows of questions above the median question number. A copy
calibrated on a mix (int4_gptq with several files) was fitted on the other half of every file, so these rows are new to every
head. A copy calibrated on one set has seen none of the other sets at all.

The rule written before the first run (2027-01-01): "a 4-bit head changes more tokens away from its calibration data" is
supported for a set only if its rate there is at least twice its rate on the first set named (--caches starts with the GSM8K
capture, which the existing calibrated copy was fitted on). Anything less is reported as no difference.

    python -m tpc.bench.head_sets run --caches cache/states_qwen3-4b.pt,cache/states_qwen3-4b_mgsm.pt,... \
        --int4 gsm8k=cache/head_int4_gptq_qwen3-4b.pt,mixed=cache/head_int4_gptq_mixed_qwen3-4b.pt
    python -m tpc.bench.head_sets report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from tpc.bench.common import RESULTS, append, environment, gpu_lock, run_id

OUT = RESULTS / "head_sets.jsonl"


def languages(d: dict) -> list[str]:
    """Per row: the language its question's trace id names, or "" when the file stores no ids (captures made before 2027-01-01)."""
    ids = d.get("ids")
    if not ids:
        return [""] * len(d["seq"])
    lang = [i.split("-")[1] if i.count("-") >= 2 else "" for i in ids]
    return [lang[s] for s in d["seq"].tolist()]


def two_pass(head, h, n: int):
    """Per row on the GPU: the pruned token, the token of the full scan, and the blocks the pruned call re-scored."""
    import torch

    got, full, blocks, i, m = [], [], [], 0, 1
    while i < len(h):
        x = h[i:i + m].cuda()
        got.append(head(x).long().clone())
        blocks.append(head.cnt[:len(x)].sum(1).clone())
        full.append(head(x, prune=False).long().clone())
        i, m = i + len(x), m % 16 + 1
    return torch.cat(got), torch.cat(full), torch.cat(blocks)


def argmax_of(h, mat, rows: int = 256):
    """argmax of h @ mat.T in FP32, in pieces."""
    import torch

    return torch.cat([(h[i:i + rows].cuda().float() @ mat.T).argmax(1) for i in range(0, len(h), rows)])


def tally(name: str, lang: str, sel, held, got, full, blocks, torch_head, int4: dict, subs: int) -> dict:
    import torch

    b = blocks[sel].float()
    q = torch.quantile(b[:: max(1, len(b) // 50000)], torch.tensor([0.5, 0.9, 0.99], device=b.device)).tolist()
    both = sel & held
    return {"set": name, "lang": lang or "all", "rows": int(sel.sum()), "prune_errors": int((got[sel] != full[sel]).sum()),
            "invalid_ids": int(((got[sel] < 0) | (got[sel] >= subs * 16)).sum()), "rescored_blocks_mean": float(b.mean()), "rescored_blocks_p50": q[0],
            "rescored_blocks_p90": q[1], "rescored_blocks_p99": q[2], "rescored_blocks_max": float(b.max()), "blocks_per_row": subs,
            "full_scans": int((b == subs).sum()), "torch_head_differs": int((torch_head[sel] != full[sel]).sum()),
            "heldout_rows": int(both.sum()), "int4_differs": {k: int((v[both] != full[both]).sum()) for k, v in int4.items()}}


def run(a) -> int:
    import torch

    from tpc.bench.int4_gptq import GROUP, nearest, scales
    from tpc.head.kernel import SUB, TwoPassHead

    rid, t0, recs, w, head = run_id("headsets"), time.time(), [], None, None
    copies = dict(x.split("=", 1) for x in a.int4.split(",") if x)
    with gpu_lock(), torch.inference_mode():
        for path in a.caches.split(","):
            d = torch.load(path, map_location="cpu")
            if w is None:
                w = d["w"].cuda()
                head = TwoPassHead(w, block_n=a.block_n)
                s = scales(w)
                rep = s.float().repeat_interleave(GROUP, 1)
                q4 = {"rtn": nearest(w, s).to(torch.int8)}
                for name, file in copies.items():
                    c = torch.load(file, map_location="cpu")
                    if not torch.equal(c["s"].to(s.dtype), s.cpu()):
                        raise SystemExit(f"{file} was made for another head: its scales are not those of {path}")
                    q4[name] = c["q"].cuda()
                    copies[name] = {"file": file, "calibrated_on": c.get("src"), "fit_rows": c.get("fit_rows"), "made_by": c.get("run_id")}
            elif not torch.equal(d["w"], w.cpu()):
                raise SystemExit(f"{path} holds another head than {a.caches.split(',')[0]}")
            h, seq, lang = d["h"], d["seq"].long(), languages(d)
            name = d["src"].split(" of ")[-1].split(",")[0].replace(".jsonl", "")
            got, full, blocks = two_pass(head, h, len(w))
            torch_head = torch.cat([torch.nn.functional.linear(h[i:i + 256].cuda(), w).float().argmax(-1) for i in range(0, len(h), 256)])
            int4 = {}
            for k, q in q4.items():
                hat = q.float() * rep
                int4[k] = argmax_of(h, hat)
                del hat
            held = (seq > int(seq.unique().median())).cuda()
            every = torch.ones(len(h), dtype=torch.bool, device="cuda")
            groups = [("", every)] + [(g, torch.tensor([x == g for x in lang], device="cuda")) for g in sorted(set(lang)) if g and len(set(lang)) > 1]
            for g, sel in groups:
                rec = {"run_id": rid, "kind": "head_sets", "data": "captured", "states": d["src"], "n": len(w), "k": w.shape[1], "block_n": a.block_n,
                       "questions": int(seq[sel.cpu()].unique().numel()), **tally(name, g, sel, held, got, full, blocks, torch_head, int4, len(w) // SUB),
                       "int4_copies": {"rtn": "round to nearest", **copies}, "int4_check": "float products of the copies, not the Marlin kernel",
                       "seconds": round(time.time() - t0, 1), **environment()}
                append(a.out, rec)
                recs.append(rec)
            del d, h
    bad = sum(r["prune_errors"] + r["invalid_ids"] for r in recs if r["lang"] == "all")
    show(recs)
    print("GATE", "PASS" if not bad else "FAIL")
    return int(bool(bad))


def show(recs: list[dict]) -> None:
    r0 = recs[0]
    heads = list(r0["int4_differs"])
    print(f"\n{r0['run_id']}  head {r0['n']} x {r0['k']}  captured states ({r0['git_sha']})")
    print("two-pass head against its own full scan, and the blocks of 16 tokens it re-scores per row")
    print(f"{'set':<14}{'lang':<5}{'rows':>8}{'differ':>8}{'mean':>8}{'p50':>6}{'p90':>6}{'p99':>7}{'max':>7}{'whole scans':>12}{'torch head differs':>20}")
    for r in recs:
        print(f"{r['set']:<14}{r['lang']:<5}{r['rows']:>8}{r['prune_errors']:>8}{r['rescored_blocks_mean']:>8.1f}{r['rescored_blocks_p50']:>6.0f}"
              f"{r['rescored_blocks_p90']:>6.0f}{r['rescored_blocks_p99']:>7.0f}{r['rescored_blocks_max']:>7.0f}{r['full_scans']:>12}{r['torch_head_differs']:>20}")
    base = next(r for r in recs if r["lang"] == "all")
    print(f"\n4-bit copies: rows of the held-out half on which the copy picks another token than the full scan ({r0['int4_check']})")
    print(f"the last columns give each rate as a multiple of the rate on {base['set']}; the rule set before the run asks for 2x or more")
    print(f"{'set':<14}{'lang':<5}{'rows':>8}" + "".join(f"{k:>16}" for k in heads) + "   " + "".join(f"{k + ' x':>10}" for k in heads))
    for r in recs:
        rate = lambda x, k: x["int4_differs"][k] / max(1, x["heldout_rows"])                                     # noqa: E731
        cells = "".join(f"{r['int4_differs'][k]:>8} {100 * rate(r, k):>6.2f}%" for k in heads)
        ratio = "".join(f"{rate(r, k) / rate(base, k):>10.2f}" if rate(base, k) else f"{'n/a':>10}" for k in heads)
        print(f"{r['set']:<14}{r['lang']:<5}{r['heldout_rows']:>8}{cells}   {ratio}")
    for k, v in r0["int4_copies"].items():
        if isinstance(v, dict):
            print(f"  {k}: {v['file']}, calibrated on {v['fit_rows']} states of: {v['calibrated_on']} ({v['made_by']})")


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    show(rows)
    print("GATE", "PASS" if not sum(r["prune_errors"] + r["invalid_ids"] for r in rows if r["lang"] == "all") else "FAIL")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--caches", help="states files of tpc.bench.states, separated by commas; the first is the set the rates are compared with")
    p.add_argument("--int4", default="", help="calibrated 4-bit copies as name=file, separated by commas (files of tpc.bench.int4_gptq)")
    p.add_argument("--block-n", type=int, default=64)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--run", help="report: a run id (default: the latest)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run)
    if not a.caches:
        raise SystemExit("run needs --caches")
    sys.exit(run(a))


if __name__ == "__main__":
    main()
