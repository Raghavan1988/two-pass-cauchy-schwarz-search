"""
Builds a calibrated 4-bit copy of an output head, as the fair baseline for the approximate Marlin INT4 arm of tpc/e2e/run.py.

The plain arm (`marlin-int4`) rounds every weight to the nearest of 16 levels. A calibrated copy also rounds, but after each
column it pushes the rounding error onto the columns not yet rounded, weighted by how the hidden states actually use them, so
that the scores x @ W.T change as little as possible (GPTQ: Frantar et al., arXiv 2210.17323). Many published 4-bit checkpoints
are made this way. It is still approximate: the head it gives can pick another token.

  layout      the same as the plain arm, so the same Marlin kernel reads it: signed 4 bits, groups of 128 input dimensions,
              one scale per group and token, scales taken from the original weights exactly as vLLM's marlin_quantize does
  calibration hidden states of the captured file whose question number is at or below the median (the same split as
              tpc/bench/head_bits.py). Nothing from the held-out traces is used
  check       on the states of the other questions: how often each 4-bit copy picks the BF16 head's token, and the mean
              squared change of the scores. This is a float check of the copies, not the Marlin kernel

    python -m tpc.bench.int4_gptq --cache cache/states_qwen3-4b.pt --out cache/head_int4_gptq_qwen3-4b.pt
    python -m tpc.bench.int4_gptq --cache cache/states_qwen3-4b.pt,cache/states_qwen3-4b_mgsm.pt,... --out cache/head_int4_gptq_mixed_qwen3-4b.pt

Several states files, separated by commas, give a copy calibrated on a mix: the first half of the questions of every file.
Every file counts the same, however many states it holds, so that one long capture does not decide the mix. The check is
then made on the other half of each file, and the record has the counts per file (`by_set`).

The output goes to cache/ (git-ignored). TPC_HEAD=marlin-int4-gptq with TPC_HEAD_INT4=<that file> serves it.
"""
from __future__ import annotations

import argparse

from tpc.bench.common import RESULTS, append, environment, run_id

OUT = RESULTS / "int4_gptq.jsonl"
GROUP, QMIN, QMAX = 128, -8, 7


def scales(w):
    """One scale per (token, group of 128 dimensions): vLLM's rule, in the weights' own type as vLLM computes it."""
    import torch

    n, k = w.shape
    g = w.reshape(n, k // GROUP, GROUP)
    return torch.maximum((g.amax(-1) / QMAX).abs(), (g.amin(-1) / QMIN).abs())


def nearest(w, s):
    """Round to nearest: the plain arm. Returns the integer levels [N, K]."""
    return (w.float() / s.float().repeat_interleave(GROUP, 1)).round().clamp(QMIN, QMAX)


def second_moment(x, device):
    """2 / R times x.T @ x in FP64 [K, K], added up in pieces so that many states fit beside the head."""
    import torch

    h = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=device)
    for part in x.split(8192):
        part = part.to(device).double()
        h += part.T @ part
    return h * (2.0 / len(x))


def gptq(w, s, x, damp: float = 0.01):
    """Integer levels [N, K] after error feedback along the K input dimensions. x: calibration hidden states [R, K], or a list
    of such sets, each of which then counts the same."""
    import torch

    n, k = w.shape
    sets = x if isinstance(x, (list, tuple)) else [x]
    h = sum(second_moment(v, w.device) for v in sets) / len(sets)
    dead = h.diagonal() == 0
    h[dead, dead] = 1.0
    h.diagonal().add_(damp * h.diagonal().mean())
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True).float()
    work, sc, q = w.float().clone(), s.float(), torch.empty(n, k, device=w.device)
    work[:, dead] = 0
    for i1 in range(0, k, GROUP):
        i2 = i1 + GROUP
        blk, err, sg = work[:, i1:i2].clone(), torch.empty(n, GROUP, device=w.device), sc[:, i1 // GROUP]
        for j in range(GROUP):
            lvl = (blk[:, j] / sg).round().clamp(QMIN, QMAX)
            q[:, i1 + j] = lvl
            e = (blk[:, j] - lvl * sg) / u[i1 + j, i1 + j]
            blk[:, j:] -= e[:, None] * u[i1 + j, i1 + j:i2][None, :]
            err[:, j] = e
        work[:, i2:] -= err @ u[i1:i2, i2:]
    return q


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="states file of tpc.bench.states: captured hidden states and the head weights; several, separated by commas, for a mix")
    p.add_argument("--out", required=True, help="where the 4-bit copy is written, for example cache/head_int4_gptq_qwen3-4b.pt")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    w, fits, tests, srcs = None, [], [], []
    for path in a.cache.split(","):
        d = torch.load(path, map_location="cpu")
        if w is not None and not torch.equal(d["w"], w):
            raise SystemExit(f"{path} holds another head than {a.cache.split(',')[0]}")
        w, seq = d["w"], d["seq"].long()
        cut = int(seq.unique().median())
        fits.append(d["h"][seq <= cut])
        tests.append(d["h"][seq > cut])
        srcs.append(d["src"])
        del d
    w = w.to(a.device)
    s = scales(w)
    if not bool(torch.isfinite(s).all() and (s > 0).all()):
        raise SystemExit("a group of weights has no usable scale")
    with torch.inference_mode():
        rtn, cal = nearest(w, s), gptq(w, s, fits)
        rep, wf = s.float().repeat_interleave(GROUP, 1), w.float()
        rid, rec, by_set = run_id("int4gptq"), {}, [{"states": src, "fit_rows": len(f), "test_rows": len(t)} for src, f, t in zip(srcs, fits, tests)]
        for name, q in (("round_to_nearest", rtn), ("gptq", cal)):
            hat, same, sq = q * rep, 0, 0.0
            for test, one in zip(tests, by_set):
                same_set, sq_set = 0, 0.0
                for i in range(0, len(test), 256):                    # in pieces: a full score matrix does not fit beside the copies
                    x = test[i:i + 256].to(a.device).float()
                    ref, got = x @ wf.T, x @ hat.T
                    same_set += int((got.argmax(1) == ref.argmax(1)).sum())
                    sq_set += float((got - ref).double().square().sum())
                one[name] = {"same_token": same_set, "score_mse": sq_set / (len(test) * w.shape[0])}
                same, sq = same + same_set, sq + sq_set
            n_test = sum(map(len, tests))
            rec[name] = {"same_token": same, "score_mse": sq / (n_test * w.shape[0]), "weight_mse": float((hat - wf).square().mean())}
            del hat
    n_fit, n_test = sum(map(len, fits)), sum(map(len, tests))
    torch.save({"q": cal.to(torch.int8).cpu(), "s": s.cpu(), "src": "; ".join(srcs), "fit_rows": n_fit, "run_id": rid}, a.out)
    append(OUT, {"run_id": rid, "kind": "int4_gptq", "data": "captured", "states": "; ".join(srcs), "n": w.shape[0], "k": w.shape[1], "group": GROUP,
                 "fit_rows": n_fit, "test_rows": n_test, "sets": len(srcs), "set_weighting": "every states file counts the same",
                 "by_set": by_set if len(srcs) > 1 else None, "out": str(a.out), **rec, **environment()})
    print(f"{rid}: head {w.shape[0]} x {w.shape[1]}, calibrated on {n_fit} states of {len(srcs)} file(s), checked on {n_test} states of other questions "
          "(float check, not Marlin)")
    for name, r in rec.items():
        print(f"  {name:<17} same token as the BF16 head: {r['same_token']} of {n_test} ({100 * r['same_token'] / n_test:.2f}%)   "
              f"mean squared score change {r['score_mse']:.5f}   mean squared weight change {r['weight_mse']:.3e}")
    if len(srcs) > 1:
        for one in by_set:
            print(f"    {one['states'][:70]:<70} " + "   ".join(f"{name} {one[name]['same_token']} of {one['test_rows']}" for name in rec))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
