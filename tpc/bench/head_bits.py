"""
How few bits can the first pass of the output head use? A study of work, not of time.

An approximate INT4 head reads 4 bits per weight and cannot go lower without changing more tokens. A certified first pass
only has to rule candidates out, so it may use 2 or 3 bits and still return the BF16 token, provided the wider bound leaves
few tokens to score natively. This module counts those tokens on captured hidden states, for several bit widths and group
sizes, with the plain PyTorch search (tpc/linear.py). There is no kernel for anything but INT4 with groups of 128, so the
output is tokens scored natively and a model of bytes read. It is not a latency.

  gate     the search returns the token of the full native scan on every row, for every setting
  bytes    first-pass bytes per token in a packed layout (tpc/quantize.py: screen_bytes)
           + tokens scored natively x 2 bytes per weight; a second figure charges a whole 16-token block per such token,
           as the Triton kernel re-scores blocks

`dims` asks a second question the same way: can the first pass skip dimensions instead? The head is rotated onto its principal
axes (x . w is unchanged by a rotation), the first d' rotated dimensions are scored, and the rest is bounded by Cauchy-Schwarz
over groups of 128. It is a feasibility probe in FP32 with the best floor a search could have, without rounding terms, so it
flatters the idea: if even this leaves most tokens, a certified version cannot work.

`energy` (signal energy, not joules: for those see tpc/bench/energy.py) measures the premise of a tighter bound: Cauchy-Schwarz charges the full length of the hidden state x, but if a few
fixed directions carry most of that length, the rounding error along them can be stored per token and added exactly, and only
the rest of x needs a bound. The directions are fitted on the states of the first half of the questions and the share of
length left over is measured on the states of the other half. CPU is enough.

`rotate` tests the idea that follows from it. A rotation changes no dot product, so the head and x may both be turned onto the
principal directions of the hidden states, where x is lopsided: long in the first groups of directions, short in the rest.
Each group then gets its own number of bits (0, or 2 to 8), more where x is long, and the usual Cauchy-Schwarz bound is taken
group by group in the turned axes. The bound holds for every x; only its tightness depends on x looking like the fitted
states. The directions and the bit allocation come from the first half of the questions, the count from the other half.
Like `dims` it is a feasibility probe in FP32 with the best floor a search could have and no rounding terms: a count of
tokens left and a model of bytes, not a certified search and not a time. The turn costs one K x K product per row and step.
The certified version of this probe is tpc/rotated.py (work study: tpc/bench/rotation.py), and tpc/head/turned.py is a kernel
for one case of it (tpc/bench/turned.py).

`cascade` adds a middle level for the rows where the coarse pass leaves many tokens: the tokens it leaves are scored with a
4-bit copy in the same turned axes, and only what that leaves is read at full precision. It reports the tokens at each
level, the share of rows with a long tail, and modelled bytes for one step: the rotation matrix, the coarse copy (read once
for the whole batch), the 4-bit rows of every token that any row of the batch left (the rows of a batch are drawn from
different requests), and the native rows. The reference is the present head: 4 bits in the original axes, groups of 128.
Same caveats as `rotate`.

    python -m tpc.bench.head_bits run --cache cache/states_qwen3-4b.pt [--rows 1024] [--bits 2,3,4] [--groups 32,64,128]
    python -m tpc.bench.head_bits rotate --cache cache/states_qwen3-4b.pt [--rows 1024] [--groups 32,64,128] [--avg 2,2.5,3,3.5] [--device cpu]
                                         [--bases original,turned]            # also: random (a rotation that knows nothing about
                                                                              # the data), blockN, blockrandN
    python -m tpc.bench.head_bits cascade --cache cache/states_qwen3-4b.pt [--rows 1024] [--groups 32,64,128] [--avg 2,2.5,3,3.5] [--device cpu]
    python -m tpc.bench.head_bits turn --cache cache/states_qwen3-4b.pt --bases turned,block256,block128,block64   # GPU: time of the rotation alone
    python -m tpc.bench.head_bits energy --cache cache/states_qwen3-4b.pt [--ranks 1,2,4,8,16,32,64,128,256,512]
    python -m tpc.bench.head_bits dims --cache cache/states_qwen3-4b.pt [--rows 1024] [--keep 0.25,0.5,0.75]
    python -m tpc.bench.head_bits report [--run <id>]                       # re-prints a `run` record; the other sub-commands print as they go

Values in brackets are the defaults.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from tpc.bench.common import RESULTS, append, environment, gpu_lock, quantiles, run_id

OUT = RESULTS / "head_bits.jsonl"
BLOCK = 16


def run(a) -> int:
    import torch

    from tpc.bench.states import load_states
    from tpc.linear import LinearIndex

    torch.backends.cuda.matmul.allow_tf32 = False
    rid, ok = run_id("headbits"), True
    with gpu_lock(), torch.inference_mode():
        h, w, src = load_states(a.cache)
        x = h[torch.linspace(0, len(h) - 1, min(a.rows, len(h))).long().to(h.device)]
        n, k = w.shape
        ref = None
        print(f"{rid}: head {n} x {k}, {len(x)} of {len(h)} states, evenly spaced. {src}", flush=True)
        for bits in [int(b) for b in a.bits.split(",")]:
            for group in [int(g) for g in a.groups.split(",")]:
                index = LinearIndex(w, bits=bits, group=group)
                if ref is None:                                       # the native scan does not depend on the low-bit copy
                    ref = torch.cat([index.reference(x[i:i + 64], 1)[:, 0] for i in range(0, len(x), 64)])
                ids, exact, fall = [], [], 0
                for i in range(0, len(x), 64):
                    s = index.search(x[i:i + 64], 1)
                    ids.append(s.ids[:, 0])
                    exact.append(s.n_exact)
                    fall += int(s.fallback.sum())
                ids, exact = torch.cat(ids), torch.cat(exact).double()
                wrong = int((ids != ref).sum())
                per_token = index.proxy.screen_bytes / n
                mean = float(exact.mean())
                rec = {"run_id": rid, "kind": "head_bits", "data": "captured", "states": src, "rows": len(x), "n": n, "k": k, "bits": bits,
                       "group": group, "gate": "PASS" if wrong == 0 else "FAIL", "wrong_tokens": wrong, "fallback_rows": fall,
                       "native_tokens_mean": mean, **{f"native_tokens_{q}": v for q, v in quantiles(exact.tolist()).items()},
                       "native_tokens_max": float(exact.max()), "first_pass_bytes_per_token": per_token, "native_bytes_per_token": 2 * k,
                       "bytes_read": index.proxy.screen_bytes + mean * 2 * k, "bytes_read_blocks": index.proxy.screen_bytes + mean * BLOCK * 2 * k,
                       "bf16_bytes": n * k * 2, **environment()}
                append(OUT, rec)
                ok &= wrong == 0
                print(f"bits {bits} group {group:3d}  first pass {per_token:6.0f} B/token  native tokens mean {mean:9.1f}  "
                      f"p50 {rec['native_tokens_p50']:7.0f}  p95 {rec['native_tokens_p95']:8.0f}  max {rec['native_tokens_max']:7.0f}  "
                      f"fallbacks {fall}  {rec['gate']}", flush=True)
                del index
                torch.cuda.empty_cache()
    print("GATE PASS" if ok else "GATE FAIL", flush=True)
    report(rid)
    return int(not ok)


def dims(a) -> int:
    import torch

    from tpc.bench.states import load_states

    torch.backends.cuda.matmul.allow_tf32 = False
    rid, group, ok = run_id("headdims"), 128, True
    with gpu_lock(), torch.inference_mode():
        h, w, src = load_states(a.cache)
        x = h[torch.linspace(0, len(h) - 1, min(a.rows, len(h))).long().to(h.device)].float()
        n, k = w.shape
        gram = torch.zeros(k, k, dtype=torch.float64, device=w.device)
        for i in range(0, n, 16384):
            c = w[i:i + 16384].double()
            gram += c.T @ c
        val, vec = torch.linalg.eigh(gram)                            # ascending
        val, vec = val.flip(0), vec.flip(1).float()
        wr = torch.cat([w[i:i + 16384].float() @ vec for i in range(0, n, 16384)])
        xr = x @ vec
        print(f"{rid}: head {n} x {k} rotated onto its principal axes, {len(x)} of {len(h)} states. {src}", flush=True)
        for share in [float(v) for v in a.keep.split(",")]:
            d = int(round(share * k / group)) * group
            wg = wr[:, d:].reshape(n, -1, group).norm(dim=2)           # [N, G] tail norms per group
            left, missing = [], 0
            for i in range(0, len(x), 64):
                q = xr[i:i + 64]
                full = q @ wr.T
                part = q[:, :d] @ wr[:, :d].T
                hi = part + q[:, d:].reshape(len(q), -1, group).norm(dim=2) @ wg.T
                floor = full.gather(1, part.argmax(1, keepdim=True))                 # the exact score of the first pass's leader
                alive = hi >= floor
                left.append(alive.sum(1))
                missing += int((~alive.gather(1, full.argmax(1, keepdim=True))).sum())
            left = torch.cat(left).double()
            rec = {"run_id": rid, "kind": "head_dims", "data": "captured", "states": src, "rows": len(x), "n": n, "k": k, "dims_scored": d,
                   "share_scored": d / k, "group": group, "energy_skipped": float(val[d:].sum() / val.sum()), "gate": "PASS" if missing == 0 else "FAIL",
                   "winner_ruled_out": missing, "tokens_left_mean": float(left.mean()),
                   **{f"tokens_left_{q}": v for q, v in quantiles(left.tolist()).items()}, "tokens_left_min": float(left.min()), **environment()}
            append(OUT, rec)
            ok &= missing == 0
            print(f"scored {d:5d} of {k} dimensions ({100 * rec['energy_skipped']:.1f}% of the head's energy skipped): tokens left mean "
                  f"{rec['tokens_left_mean']:9.1f}  p50 {rec['tokens_left_p50']:7.0f}  min {rec['tokens_left_min']:7.0f}  of {n}  {rec['gate']}", flush=True)
    print("GATE PASS" if ok else "GATE FAIL", "(feasibility probe: FP32, best possible floor, no rounding terms)", flush=True)
    return int(not ok)


def energy(a) -> int:
    import torch

    torch.set_num_threads(8)
    rid = run_id("headenergy")
    d = torch.load(a.cache, map_location="cpu")
    h, seq, src = d["h"].double(), d["seq"].long(), d["src"]
    cut = int(seq.unique().median())
    fit, test = h[seq <= cut], h[seq > cut]
    val, vec = torch.linalg.eigh(fit.T @ fit)                         # ascending: directions of the hidden states themselves, not centred
    vec = vec.flip(1)
    norm = test.norm(dim=1)
    mean_dir = torch.nn.functional.normalize(fit.mean(0), dim=0)
    cos = torch.nn.functional.normalize(test, dim=1) @ mean_dir
    print(f"{rid}: {len(fit)} states to fit, {len(test)} states to test (other questions), width {h.shape[1]}. {src}", flush=True)
    print(f"cosine of a test state with the mean fitted state: mean {float(cos.mean()):.3f}, p5 {float(cos.quantile(0.05)):.3f}", flush=True)
    for r in [int(v) for v in a.ranks.split(",")]:
        v = vec[:, :r]
        left = (test - (test @ v) @ v.T).norm(dim=1) / norm            # share of the length of x outside the r directions
        top = fit.pow(2).mean(0).topk(r).indices                      # the plain alternative: the r coordinates with most energy
        keep = torch.ones(h.shape[1], dtype=torch.bool)
        keep[top] = False
        axes = test[:, keep].norm(dim=1) / norm
        rec = {"run_id": rid, "kind": "head_energy", "data": "captured", "states": src, "fit_rows": len(fit), "test_rows": len(test), "k": h.shape[1],
               "rank": r, "length_left_mean": float(left.mean()), **{f"length_left_{q}": x for q, x in quantiles(left.tolist()).items()},
               "length_left_max": float(left.max()), "length_left_axes_mean": float(axes.mean()), "cos_to_mean_state": float(cos.mean()), **environment()}
        append(OUT, rec)
        print(f"{r:4d} directions: length of x left outside them  mean {rec['length_left_mean']:.3f}  p50 {rec['length_left_p50']:.3f}  "
              f"p95 {rec['length_left_p95']:.3f}  max {rec['length_left_max']:.3f}   (with the {r} largest coordinates instead: {rec['length_left_axes_mean']:.3f})", flush=True)
    return 0


BATCH = (1, 8, 16)                                                  # batch sizes of the byte model in `cascade`
# LEVELS, _error and allocate are those of tpc/rotated.py, repeated here so that this module loads without torch
LEVELS = (0, 2, 3, 4, 5, 6, 7, 8)                                   # bits a group may get; 0 = not stored, its whole length is the error


def _error(bits: int) -> float:
    """Rough rounding error of the quantiser in tpc/quantize.py, as a share of the group's length. Used only to hand out bits."""
    return 1.0 if bits == 0 else 0.65 if bits == 2 else 0.78 / (2 ** (bits - 1) - 1)


def allocate(weight: list[float], total: int, levels: tuple[int, ...] = LEVELS) -> list[int]:
    """Greedy: the next bits go to the group whose expected share of the bound falls most per bit spent. Starts at levels[0]."""
    level = [0] * len(weight)
    while True:
        best, gain = None, 0.0
        used = sum(levels[i] for i in level)
        for g, i in enumerate(level):
            if i + 1 < len(levels) and used + levels[i + 1] - levels[i] <= total:
                v = weight[g] * (_error(levels[i]) - _error(levels[i + 1])) / (levels[i + 1] - levels[i])
                if v > gain:
                    best, gain = g, v
        if best is None:
            return [levels[i] for i in level]
        level[best] += 1


def _basis(name: str, fit, k: int):
    """
    K x K matrix whose columns are the new axes, or None for the original axes. `fit` holds the calibration states in FP64.
        turned      principal directions of the hidden states (eigenvectors of the uncentred second moment), most energy first
        random      a rotation that knows nothing about the data
        blockN      the same fit inside each block of N neighbouring dimensions: a block-diagonal matrix, N times cheaper to apply.
                    Inside a block the directions are sorted by energy, so a group smaller than N sees unequal energies
        blockrandN  a random rotation inside each block (control)
    """
    import torch

    if name == "original":
        return None
    gen = torch.Generator().manual_seed(0)
    if name == "turned":
        return torch.linalg.eigh(fit.T @ fit)[1].flip(1).float()
    if name == "random":
        return torch.linalg.qr(torch.randn(k, k, dtype=torch.float64, generator=gen))[0].float()
    if name.startswith("block"):
        rand = name.startswith("blockrand")
        b = int(name[9 if rand else 5:])
        if k % b:
            raise ValueError(f"block size {b} does not divide K = {k}")
        out = torch.zeros(k, k, dtype=torch.float64)
        for i in range(0, k, b):
            part = fit[:, i:i + b]
            out[i:i + b, i:i + b] = (torch.linalg.qr(torch.randn(b, b, dtype=torch.float64, generator=gen))[0] if rand
                                     else torch.linalg.eigh(part.T @ part)[1].flip(1))
        return out.float()
    raise ValueError(f"unknown basis {name!r}")


def _pack(mat, bits: list[int], group: int):
    """Low-bit copy of `mat` with its own number of bits per group: (dequantised copy, error length per token and group, bytes per token)."""
    import torch

    from tpc.quantize import quantize

    n, ng = mat.shape[0], len(bits)
    hat, rad = torch.empty_like(mat), torch.empty(n, ng, device=mat.device)
    g0 = 0
    while g0 < ng:                                                    # one call to the quantiser per run of equal bits
        g1 = g0
        while g1 < ng and bits[g1] == bits[g0]:
            g1 += 1
        cols = slice(g0 * group, g1 * group)
        if bits[g0] == 0:
            hat[:, cols] = 0
            rad[:, g0:g1] = mat[:, cols].reshape(n, -1, group).norm(dim=2) * (1 + 2.0**-20)
        else:
            pr = quantize(mat[:, cols].contiguous(), bits[g0], group)
            hat[:, cols], rad[:, g0:g1] = pr.dequant(), pr.radius
        g0 = g1
    return hat, rad, sum(b * group // 8 + (2 if b else 0) + 1 for b in bits) + 2


def cascade(a) -> int:
    import torch

    torch.set_num_threads(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    rid, dev, ok = run_id("headcascade"), a.device, True
    with torch.inference_mode():
        d = torch.load(a.cache, map_location="cpu")
        h, seq, src = d["h"], d["seq"].long(), d["src"]
        cut = int(seq.unique().median())
        fit, rest = h[seq <= cut].double(), h[seq > cut]
        x = rest[torch.linspace(0, len(rest) - 1, min(a.rows, len(rest))).long()].float().to(dev)
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0)).to(dev)]  # neighbours come from different requests, as in a served batch
        w = d["w"].float().to(dev)
        n, k = w.shape
        full = x @ w.T
        winner = full.argmax(1, keepdim=True)
        fitted = fit.float().to(dev)
        del d
        # The reference: what the present head does. A 4-bit pass in the original axes, groups of 128, then the native rows.
        hat, rad, ref_token = _pack(w, [4] * (k // 128), 128)
        xg, ref_left = x.reshape(len(x), k // 128, 128).norm(dim=2), []
        for i in range(0, len(x), 128):
            guess = x[i:i + 128] @ hat.T
            ref_left.append((guess + xg[i:i + 128] @ rad.T >= full[i:i + 128].gather(1, guess.argmax(1, keepdim=True))).sum(1))
        ref_left = float(torch.cat(ref_left).double().mean())
        del hat, rad
        ref = {m: n * ref_token + m * ref_left * BLOCK * 2 * k for m in BATCH}
        print(f"reference: 4 bits in the original axes, groups of 128, leaves {ref_left:.1f} tokens; one step reads "
              + ", ".join(f"{v / 1e6:.1f} MB at batch {m}" for m, v in ref.items()), flush=True)
        print(f"{rid}: head {n} x {k}; fitted on {len(fit)} states, counted on {len(x)} states of other questions. {src}", flush=True)
        for basis, group in [(b, int(g)) for b in a.bases if b != "original" for g in a.groups.split(",")]:
            vec = _basis(basis, fit, k).to(dev)
            mat, q, f = w @ vec, x @ vec, fitted @ vec
            turn = int((vec != 0).sum()) * 2                              # the rotation matrix in BF16, read once per step
            ng = k // group
            qg = q.reshape(len(q), ng, group).norm(dim=2)
            hat4, rad4, bytes4 = _pack(mat, [4] * ng, group)
            hi4 = torch.cat([q[i:i + 128] @ hat4.T + qg[i:i + 128] @ rad4.T for i in range(0, len(q), 128)])
            lead4 = torch.cat([(q[i:i + 128] @ hat4.T).argmax(1, keepdim=True) for i in range(0, len(q), 128)])
            floor4 = full.gather(1, lead4)
            del hat4, rad4
            weight = (f.reshape(len(f), ng, group).norm(dim=2).mean(0) * mat.reshape(n, ng, group).pow(2).mean((0, 2)).sqrt()).tolist()
            plans = [("3 bits everywhere", [3] * ng)]
            for v in a.avg.split(","):
                total = int(round(float(v) * ng))
                plans += [(f"{float(v):g} bits on average", allocate(weight, total)),
                          (f"{float(v):g} bits, at least 2 each", allocate(weight, total, LEVELS[1:]))]
            for name, bits in plans:
                hat, rad, per_token = _pack(mat, bits, group)
                one, two, missing, union = [], [], 0, {m: [] for m in BATCH if m > 1}
                for i in range(0, len(q), 128):
                    guess = q[i:i + 128] @ hat.T
                    floor = full[i:i + 128].gather(1, guess.argmax(1, keepdim=True))         # true score of the coarse pass's leader
                    alive = guess + qg[i:i + 128] @ rad.T >= floor
                    best = torch.maximum(floor, floor4[i:i + 128])                           # the 4-bit level may know a better leader
                    last = alive & (hi4[i:i + 128] >= best)
                    one.append(alive.sum(1))
                    for m in union:                                                          # tokens the 4-bit level must read for a whole batch
                        if len(alive) % m == 0:
                            union[m].append(alive.reshape(-1, m, n).any(1).sum(1))
                    two.append(last.sum(1))
                    missing += int((~last.gather(1, winner[i:i + 128])).sum())
                one, two = torch.cat(one).double(), torch.cat(two).double()
                m1, m2 = float(one.mean()), float(two.mean())
                per_batch = {1: m1, **{m: float(torch.cat(v).double().mean()) for m, v in union.items() if v}}
                step = {m: turn + n * per_token + u * bytes4 + m * m2 * BLOCK * 2 * k for m, u in per_batch.items()}
                rec = {"run_id": rid, "kind": "head_cascade", "data": "captured", "states": src, "fit_rows": len(fit), "rows": len(x), "n": n, "k": k,
                       "basis": basis, "group": group, "plan": name, "bits": bits, "bits_mean": sum(bits) / ng,
                       "gate": "PASS" if missing == 0 else "FAIL", "winner_ruled_out": missing, "coarse_left_mean": m1,
                       **{f"coarse_left_{p}": v for p, v in quantiles(one.tolist()).items()}, "coarse_left_max": float(one.max()),
                       "rows_over_1000": float((one > 1000).double().mean()), "rows_over_half": float((one > n / 2).double().mean()),
                       "final_left_mean": m2, **{f"final_left_{p}": v for p, v in quantiles(two.tolist()).items()}, "final_left_max": float(two.max()),
                       "coarse_bytes_per_token": per_token, "int4_bytes_per_token": bytes4,
                       "bytes_read": n * per_token + m1 * bytes4 + m2 * BLOCK * 2 * k, "bytes_read_worst": n * per_token + float(one.max()) * bytes4,
                       **{f"coarse_left_batch{m}_mean": u for m, u in per_batch.items()}, **{f"step_bytes_batch{m}": v for m, v in step.items()},
                       **{f"reference_step_bytes_batch{m}": ref[m] for m in step}, "reference": "4 bits, original axes, group 128",
                       "reference_left_mean": ref_left, "rotation_bytes": turn, "rotation_macs": turn // 2, "bytes_read_with_rotation": turn + n * per_token + m1 * bytes4 + m2 * BLOCK * 2 * k,
                       "int4_only_bytes": n * bytes4, **environment()}
                append(OUT, rec)
                ok &= missing == 0
                print(f"{basis:9s} group {group:3d} {name:26s} {rec['bits_mean']:.2f} bits {per_token:5d} B/token  after coarse: p50 {rec['coarse_left_p50']:6.0f} "
                      f"mean {m1:8.1f}  rows over 1000: {100 * rec['rows_over_1000']:4.1f}%  after 4-bit: mean {m2:6.1f}  "
                      f"one step reads, against the reference: "
                      + "  ".join(f"batch {m}: {v / 1e6:6.1f} MB = {v / ref[m]:.2f}x" for m, v in step.items()) + f"  {rec['gate']}", flush=True)
                del hat, rad
    print("GATE PASS" if ok else "GATE FAIL", "(feasibility probe: FP32, best possible floor, no rounding terms)", flush=True)
    return int(not ok)


def rotate(a) -> int:
    import torch

    torch.set_num_threads(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    rid, dev, ok = run_id("headrotate"), a.device, True
    with torch.inference_mode():
        d = torch.load(a.cache, map_location="cpu")
        h, seq, src = d["h"], d["seq"].long(), d["src"]
        cut = int(seq.unique().median())
        fit, rest = h[seq <= cut].double(), h[seq > cut]
        x = rest[torch.linspace(0, len(rest) - 1, min(a.rows, len(rest))).long()].float().to(dev)
        w = d["w"].float().to(dev)
        n, k = w.shape
        full = x @ w.T                                                                  # the scores to match (FP32)
        winner = full.argmax(1, keepdim=True)
        fitted = fit.float().to(dev)
        del d
        print(f"{rid}: head {n} x {k}; directions and bits fitted on {len(fit)} states, counted on {len(x)} states of other questions. {src}", flush=True)
        for group in [int(g) for g in a.groups.split(",")]:
            ng = k // group
            for basis in a.bases:
                vec = _basis(basis, fit, k)
                mat, q, f = (w, x, fitted) if vec is None else (w @ vec.to(dev), x @ vec.to(dev), fitted @ vec.to(dev))
                weight = (f.reshape(len(f), ng, group).norm(dim=2).mean(0) * mat.reshape(n, ng, group).pow(2).mean((0, 2)).sqrt()).tolist()
                plans = [("4 bits everywhere", [4] * ng), ("3 bits everywhere", [3] * ng)]
                if basis != "original" and "rand" not in basis:
                    plans += [(f"{float(v):g} bits on average", allocate(weight, int(round(float(v) * ng)))) for v in a.avg.split(",")]
                for name, bits in plans:
                    hat, rad, per_token = _pack(mat, bits, group)
                    qg = q.reshape(len(q), ng, group).norm(dim=2)
                    left, missing = [], 0
                    for i in range(0, len(q), 128):
                        guess = q[i:i + 128] @ hat.T
                        floor = full[i:i + 128].gather(1, guess.argmax(1, keepdim=True))  # the true score of the first pass's leader
                        alive = guess + qg[i:i + 128] @ rad.T >= floor
                        left.append(alive.sum(1))
                        missing += int((~alive.gather(1, winner[i:i + 128])).sum())
                    left = torch.cat(left).double()
                    mean = float(left.mean())
                    rec = {"run_id": rid, "kind": "head_rotate", "data": "captured", "states": src, "fit_rows": len(fit), "rows": len(x), "n": n,
                           "k": k, "basis": basis, "group": group, "plan": name, "bits": bits, "bits_mean": sum(bits) / ng,
                           "gate": "PASS" if missing == 0 else "FAIL", "winner_ruled_out": missing, "tokens_left_mean": mean,
                           **{f"tokens_left_{p}": v for p, v in quantiles(left.tolist()).items()}, "tokens_left_max": float(left.max()),
                           "first_pass_bytes_per_token": per_token, "bytes_read": n * per_token + mean * 2 * k,
                           "bytes_read_blocks": n * per_token + mean * BLOCK * 2 * k, **environment()}
                    append(OUT, rec)
                    ok &= missing == 0
                    print(f"group {group:3d} {basis:9s} {name:20s} {rec['bits_mean']:.2f} bits  {per_token:5d} B/token  tokens left mean {mean:9.1f}  "
                          f"p50 {rec['tokens_left_p50']:7.0f}  p95 {rec['tokens_left_p95']:8.0f}  max {rec['tokens_left_max']:7.0f}  "
                          f"read {rec['bytes_read_blocks'] / 1e6:7.1f} MB  {rec['gate']}  bits {''.join(str(b) for b in bits) if ng <= 20 else ''}", flush=True)
                    del hat, rad
    print("GATE PASS" if ok else "GATE FAIL", "(feasibility probe: FP32, best possible floor, no rounding terms)", flush=True)
    return int(not ok)


def turn(a) -> int:
    """
    The one timed part of this module: what applying the rotation to a batch of hidden states costs on the GPU, for a dense
    matrix and for block-diagonal ones. It times the rotation alone, as PyTorch runs it (one matmul, or one batched matmul over
    the blocks), in BF16 and in FP32. The gate checks in FP64 that the rotation leaves the scores of a sample alone.
    """
    import torch

    from tpc.bench.common import Monitor, gpu_lock, graph_of, locked_clock, order, replay_us

    rid, calls = run_id("headturn"), 64
    with gpu_lock(), locked_clock(a.clock), torch.inference_mode():
        d = torch.load(a.cache, map_location="cpu")
        h, seq, src = d["h"], d["seq"].long(), d["src"]
        cut = int(seq.unique().median())
        fit, rest = h[seq <= cut].double(), h[seq > cut]
        k = h.shape[1]
        sample_x, sample_w = rest[:64].double(), d["w"][:4096].double()
        truth = sample_x @ sample_w.T
        fns, worst = {}, 0.0
        for basis in [b for b in a.bases if b != "original"]:         # the original axes need no rotation: nothing to time
            vec = _basis(basis, fit, k)
            err = float(((sample_x @ vec.double()) @ (sample_w @ vec.double()).T - truth).abs().max() / truth.abs().max())
            worst = max(worst, err)
            for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
                if basis.startswith("block"):
                    b = int(basis.removeprefix("blockrand").removeprefix("block"))
                    blocks = torch.stack([vec[i:i + b, i:i + b] for i in range(0, k, b)]).to("cuda", dtype)       # [K / b, b, b]
                    fns[f"{basis} {name}"] = lambda x, blocks=blocks, b=b, dtype=dtype: torch.bmm(x.to(dtype).view(len(x), -1, b).transpose(0, 1), blocks)
                else:
                    v = vec.to("cuda", dtype)
                    fns[f"{basis} {name}"] = lambda x, v=v, dtype=dtype: x.to(dtype) @ v
        gate = worst <= 1e-5                                        # FP32 eigenvectors are orthogonal to about 1e-7
        print(f"{rid}: rotation of {k} dimensions, {src}\n{'GATE PASS' if gate else 'GATE FAIL'}: the rotations change a score by at most "
              f"{worst:.1e} of the largest score (FP64, 64 states x 4096 tokens)", flush=True)
        if not gate:
            return 1
        common = {"run_id": rid, "kind": "head_turn_time", "data": "captured", "states": src, "k": k, "gate": "PASS", "score_change_max": worst,
                  "calls_per_replay": calls, "clock_locked_mhz": a.clock, **environment()}
        impls = tuple(fns)
        for m in [int(v) for v in a.m.split(",")]:
            xs = [rest[i * m:(i + 1) * m].to("cuda") for i in range(8)]                                             # BF16, as the model hands them over
            graphs = {i: graph_of(lambda j, f=fns[i]: f(xs[j % 8]), calls) for i in impls}
            for g in graphs.values():
                replay_us(g, calls, 50)
            got = {i: [] for i in impls}
            for rnd in range(a.rounds):
                for pos, impl in enumerate(order(impls, rnd)):
                    with Monitor() as mon:
                        replay_us(graphs[impl], calls, 200)
                        t0 = time.monotonic()
                        us = replay_us(graphs[impl], calls, 2000)
                        t1 = time.monotonic()
                    q = quantiles(us)
                    got[impl].append(q["p50"])
                    append(OUT, {**common, "m": m, "round": rnd, "position": pos, "impl": impl, **{f"us_per_call_{key}": v for key, v in q.items()},
                                 **mon.summary(t0, t1)})
            for impl in impls:
                print(f"M={m:<2} {impl:<16} {sorted(got[impl])[len(got[impl]) // 2]:7.2f} us per call (median of {a.rounds} rounds, "
                      f"range {min(got[impl]):.2f} to {max(got[impl]):.2f})", flush=True)
            del graphs
    return 0


def report(rid: str | None) -> None:
    rows = [json.loads(x) for x in OUT.read_text().splitlines() if '"kind": "head_bits"' in x]
    rid = rid or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == rid]
    if not rows:
        raise SystemExit(f"no records for {rid}")
    r0 = rows[0]
    base = next((r for r in rows if r["bits"] == 4 and r["group"] == 128), None)
    print(f"\n{rid}  head {r0['n']} x {r0['k']}  {r0['rows']} captured states  {r0['states']}")
    print("tokens scored natively per row, and modelled bytes read per row (first pass + native re-scores)")
    print(f"{'bits':>4} {'group':>5} {'gate':>5} {'mean':>9} {'p50':>7} {'p95':>8} {'p99':>8} {'max':>7} {'MB':>7} {'MB, 16-token blocks':>20} {'vs INT4 g128':>13}")
    for r in rows:
        rel = f"{r['bytes_read_blocks'] / base['bytes_read_blocks']:.2f}x" if base else "n/a"
        print(f"{r['bits']:>4} {r['group']:>5} {r['gate']:>5} {r['native_tokens_mean']:>9.1f} {r['native_tokens_p50']:>7.0f} {r['native_tokens_p95']:>8.0f} "
              f"{r['native_tokens_p99']:>8.0f} {r['native_tokens_max']:>7.0f} {r['bytes_read'] / 1e6:>7.1f} {r['bytes_read_blocks'] / 1e6:>20.1f} {rel:>13}")
    print(f"the BF16 head reads {r0['bf16_bytes'] / 1e6:.0f} MB per row. Bytes are a model of a packed layout, not a measured time: only INT4 with "
          "groups of 128 has a kernel.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "dims", "energy", "rotate", "cascade", "turn", "report"))
    p.add_argument("--cache")
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--bits", default="2,3,4")
    p.add_argument("--groups", default="32,64,128")
    p.add_argument("--keep", default="0.25,0.5,0.75", help="dims: shares of the rotated dimensions the first pass scores")
    p.add_argument("--avg", default="2,2.5,3,3.5", help="rotate, cascade: average bits per weight to hand out")
    p.add_argument("--device", default="cpu", help="rotate, cascade: cpu, or cuda when no other GPU job runs")
    p.add_argument("--m", default="1,8,16", help="turn: batch sizes")
    p.add_argument("--rounds", type=int, default=4, help="turn: timed rounds per implementation, in a rotating order")
    p.add_argument("--clock", type=int, default=None, help="turn: pin the graphics clock at this many MHz")
    p.add_argument("--bases", default="original,turned", type=lambda v: v.split(","),
                   help="rotate, cascade, turn: original, turned (fitted), random, blockN (fitted inside blocks of N dimensions), blockrandN")
    p.add_argument("--ranks", default="1,2,4,8,16,32,64,128,256,512", help="energy: numbers of directions handled exactly")
    p.add_argument("--run", "--run-id", help="report: a run id (default: the latest `run` record)")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.run)
    if not a.cache:
        p.error(f"{a.cmd} needs --cache")
    sys.exit({"dims": dims, "energy": energy, "rotate": rotate, "cascade": cascade, "turn": turn, "run": run}[a.cmd](a))


if __name__ == "__main__":
    main()
