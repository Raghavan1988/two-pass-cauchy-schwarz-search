"""
Correctness gate of the Triton output head (tpc/head/kernel.py) on real hidden states, or on a synthetic head when no
states are given (the cloud smoke test).

  gate      head(x) == head(x, prune=False) on every row, and every id is valid. `prune=False` rescores every block with the
            same arithmetic, so any difference is a bound or logic error.
  counted   differences from two other scorers of the same formula, which add in another order and can round a near-tie the
            other way: FP32 cuBLAS scores rounded to BF16 with the lowest id on ties, and PyTorch's own BF16 head + argmax.
            A sample of rows is also compared with the tree-sum scorer of tpc/linear.py.
Batch sizes 1 to 16 are cycled so every launch shape is exercised.

    python -m tpc.bench.head_check --cache cache/states_qwen3-4b.pt [--out results/head_check.jsonl]
    python -m tpc.bench.head_check --synthetic 32768x1024
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

from tpc.bench.common import RESULTS, append, environment, gpu_lock, run_id


def synthetic(n: int, k: int, rows: int = 4096, seed: int = 0):
    """A random head with a few dominant rows per query, so that pruning has something to do. Not evidence of real pruning."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.03).to(torch.bfloat16)
    pick = torch.randint(0, n, (rows,), device="cuda", generator=g)
    h = (w[pick].float() * 40 + torch.randn(rows, k, device="cuda", generator=g)).to(torch.bfloat16)
    return h, w, f"synthetic head {n}x{k}, seed {seed}"


def check(h, w, block_n: int = 64, tree_rows: int = 64) -> dict:
    from tpc.head.kernel import SUB, TwoPassHead
    from tpc.linear import LinearIndex

    n = len(w)
    w32, ar = w.float(), torch.arange(n, device="cuda")
    head = TwoPassHead(w, block_n=block_n)
    i, m, prune_errors, invalid, vs_cublas, vs_head, blocks = 0, 1, 0, 0, 0, 0, []
    while i < len(h):
        x = h[i:i + m]
        got = head(x).long().clone()
        blocks.append(head.cnt[:len(x)].sum(1).clone())
        full = head(x, prune=False).long().clone()
        prune_errors += int((got != full).sum())
        invalid += int(((got < 0) | (got >= n)).sum())
        r = (x.float() @ w32.t()).to(torch.bfloat16)
        vs_cublas += int((torch.where(r == r.amax(1, keepdim=True), ar, n).amin(1) != got).sum())
        vs_head += int((torch.nn.functional.linear(x, w).float().argmax(-1) != got).sum())
        i, m = i + len(x), m % 16 + 1
    b = torch.cat(blocks).float()
    q = torch.quantile(b[:: max(1, len(b) // 50000)], torch.tensor([0.5, 0.9, 0.99], device="cuda")).tolist()
    sample = h[:: max(1, len(h) // tree_rows)][:tree_rows]
    idx = LinearIndex(w)
    vs_tree = int((idx.reference(sample, 1)[:, 0] != torch.cat([head(x).long().clone() for x in sample.split(16)])).sum())
    two = idx.search(sample, 1)
    return {"rows": len(h), "n": n, "k": w.shape[1], "block_n": block_n, "prune_errors": prune_errors, "invalid_ids": invalid,
            "differs_from_cublas_bf16": vs_cublas, "differs_from_torch_bf16_head": vs_head, "tree_rows": len(sample),
            "differs_from_tree_reference": vs_tree, "torch_two_pass_equals_tree_reference": bool(torch.equal(two.ids, idx.reference(sample, 1))),
            "rescored_blocks_mean": float(b.mean()), "rescored_blocks_p50": q[0], "rescored_blocks_p90": q[1], "rescored_blocks_p99": q[2],
            "rescored_blocks_max": float(b.max()), "blocks_per_row": n // SUB, "rescored_share": float(b.mean()) / (n // SUB),
            "screen_bytes": head.bytes_read, "native_bytes": w.numel() * 2,
            "gate": "PASS" if not prune_errors and not invalid else "FAIL"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache")
    p.add_argument("--synthetic", help="NxK, for example 32768x1024")
    p.add_argument("--block-n", type=int, default=64)
    p.add_argument("--out", default=str(RESULTS / "head_check.jsonl"))
    a = p.parse_args()
    from tpc.bench.states import load_states

    t0 = time.time()
    with gpu_lock(), torch.inference_mode():
        if a.cache:
            h, w, src = load_states(a.cache)
        else:
            h, w, src = synthetic(*map(int, (a.synthetic or "32768x1024").split("x")))
        res = check(h, w, a.block_n)
    rec = {"run_id": run_id("headcheck"), "kind": "head_check", "states": src, "real_states": bool(a.cache), **res,
           "seconds": round(time.time() - t0, 1), **environment()}
    append(a.out, rec)
    print(f"{rec['run_id']}: {res['rows']} rows from {src}")
    print(f"  prune errors {res['prune_errors']}, invalid ids {res['invalid_ids']}")
    print(f"  other scorers of the same formula: cuBLAS FP32->BF16 {res['differs_from_cublas_bf16']} rows differ, torch BF16 head "
          f"{res['differs_from_torch_bf16_head']}, tree-sum reference {res['differs_from_tree_reference']} of {res['tree_rows']}")
    print(f"  rescored 16-token blocks per row: mean {res['rescored_blocks_mean']:.1f} of {res['blocks_per_row']} "
          f"({res['rescored_share']:.3%}), p50/p90/p99/max {res['rescored_blocks_p50']:.0f}/{res['rescored_blocks_p90']:.0f}/"
          f"{res['rescored_blocks_p99']:.0f}/{res['rescored_blocks_max']:.0f}")
    print(f"  first pass reads {res['screen_bytes'] / 1e9:.3f} GB instead of {res['native_bytes'] / 1e9:.3f} GB")
    print("GATE", res["gate"])
    sys.exit(res["gate"] != "PASS")


if __name__ == "__main__":
    main()
