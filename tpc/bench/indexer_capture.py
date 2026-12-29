"""
tpc/bench/indexer_capture.py — PURPOSE
======================================
Captures the tensors a learned sparse-attention indexer really scores, from a Qwen model with QSA layers run on a long
document, in the format `python -m tpc.bench.indexer run --capture <file>` reads.

The model's own selection routine (transformers, `Qwen4ExpTextQSAIndexer._select_tokens`) loops over query tokens in Python and
pools every visible block again for each of them. That is fine for a test and hopeless at 100,000 tokens. `fast_select` below
computes the same selection for one causal sequence in one batch of matrix products:

    block key   mean of the raw keys of `compress_ratio` neighbouring tokens (in FP32, back to the model dtype), k_layernorm,
                rotary position of the block's first token: the model's own modules and function are called
    score       sum over heads of relu(q_h . key) in FP32
    selection   the `indexer_budget / compress_ratio` best complete blocks the query can see, plus the open block at the end

It replaces the routine while the model runs, so later layers see the hidden states the selection produces, and it stores for
a sample of query positions: the query heads, the block keys, which blocks each query can see, and the blocks the model chose.
`check` runs both routines on a small model and compares them: read its GATE line before trusting a capture. Among blocks
whose scores are equal (many score exactly 0 after the relu) the order of torch.topk is not defined, so the comparison is on
the selected scores, and on the selected blocks wherever the score at the cut is not tied.

One file per indexed layer and document: {"q" [M, H, d], "w" ones [M, H], "keys" [N, d], "valid" [M, N], "topk",
"model_blocks" [M, topk] (-1 pads), "positions" [M], "native_bytes_per_dim", "name"}, in the model's dtype. Captured tensors
go to cache/ or a cloud volume and are never committed or uploaded from this machine.

    python -m tpc.bench.indexer_capture check [--model trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration]
    python -m tpc.bench.indexer_capture run --model <id> --out <dir> --tokens 32768 [--docs 2] [--rows 64] [--chunk 512]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time


def indexers(model) -> list:
    return [m for m in model.modules() if hasattr(m, "index_qk_proj") and hasattr(m, "_select_tokens")]


def block_keys(ix, raw_keys, full_cos, full_sin, blocks: int):
    """Keys of the first `blocks` complete blocks of one sequence: [blocks, d], as the model builds them."""
    import torch

    rope = sys.modules[type(ix).__module__].apply_rotary_pos_emb
    r, d = ix.compress_ratio, ix.index_head_dim
    pooled = raw_keys[: blocks * r].view(blocks, r, d).float().mean(dim=1).to(raw_keys.dtype)
    pooled = ix.k_layernorm(pooled)
    starts = torch.arange(blocks, device=raw_keys.device) * r
    return rope(pooled.unsqueeze(1), cos=full_cos.index_select(0, starts), sin=full_sin.index_select(0, starts)).squeeze(1)


def fast_select(ix, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, store=None, rows=256):
    """The selection mask [1, 1, S, kv] of `_select_tokens`, or None when the input is not one causal sequence."""
    import torch

    b, s, _ = hidden_states.shape
    kv = attention_mask.shape[-1]
    visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    if b != 1 or visible.shape[1] != 1:
        return None
    count = visible[0, 0].sum(-1)                                                 # tokens each query can see
    pos = torch.arange(kv - s, kv, device=count.device) if store is None else None
    seen = count - 1                                                              # causal: query at position p sees 0..p
    edge = torch.arange(kv, device=count.device)[None, :] <= seen[:, None]
    if not bool((visible[0, 0] == edge).all()):
        return None                                                               # padding or a non-causal mask: use the model's routine
    r, top = ix.compress_ratio, ix.block_topk
    nb = count // r                                                               # complete blocks per query
    total = int(nb.max())
    mask = torch.zeros(s, kv, dtype=torch.bool, device=hidden_states.device)
    tail = torch.arange(kv, device=count.device)[None, :]
    mask |= (tail >= (nb * r)[:, None]) & (tail < count[:, None])                 # the open block is always read
    chosen = torch.full((s, top), -1, dtype=torch.int64, device=hidden_states.device)
    keys = None
    if total > 0:
        keys = block_keys(ix, raw_keys[0], full_cos[0], full_sin[0], total)
        kf = keys.float()
        for i in range(0, s, rows):
            qs = q[0, i:i + rows].float()                                         # [S', H, d]
            score = torch.relu(torch.einsum("shd,nd->shn", qs, kf)).sum(1) / math.sqrt(ix.index_head_dim)
            off = torch.arange(total, device=score.device)[None, :] >= nb[i:i + rows, None]
            score = score.masked_fill(off, float("-inf"))
            k = min(top, total)
            ids = score.topk(k, dim=1).indices
            ok = ids < nb[i:i + rows, None]
            chosen[i:i + rows, :k] = torch.where(ok, ids, torch.full_like(ids, -1))
            tok = (ids[:, :, None] * r + torch.arange(r, device=ids.device)).reshape(len(ids), -1)
            tok = torch.where(ok.repeat_interleave(r, dim=1), tok, torch.full_like(tok, kv))
            pad = torch.zeros(len(ids), kv + 1, dtype=torch.bool, device=mask.device).scatter_(1, tok, True)
            mask[i:i + rows] |= pad[:, :kv]
    if store is not None:
        store(ix, q[0], keys, nb, chosen, kv - s)
    return mask[None, None]


class Capture:
    """Replaces `_select_tokens` of every indexer of `model` by `fast_select` and keeps the sampled rows."""

    def __init__(self, model, positions=None, compare: bool = False):
        self.model, self.positions, self.compare = model, positions, compare
        self.rows: dict[int, dict] = {}
        self.fallbacks = self.calls = self.mask_differs = self.score_differs = self.rows_compared = 0
        self.old = {}
        for ix in indexers(model):
            self.old[ix] = ix._select_tokens
            ix._select_tokens = self.wrap(ix)

    def wrap(self, ix):
        old = self.old[ix]

        def select(hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kw):
            self.calls += 1
            mask = fast_select(ix, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, store=self.keep)
            if mask is None:
                self.fallbacks += 1
                return old(hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kw)
            if self.compare:
                self.check(ix, mask, old(hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kw), q, raw_keys, full_cos, full_sin)
            return mask
        return select

    def check(self, ix, mine, theirs, q, raw_keys, full_cos, full_sin):
        """Rows whose masks differ, and of those the rows whose SELECTED SCORES differ (a real difference, not a tie)."""
        import torch

        differ = (mine != theirs)[0, 0].any(-1)
        self.rows_compared += len(differ)
        self.mask_differs += int(differ.sum())
        if not bool(differ.any()):
            return
        r = ix.compress_ratio
        kv = mine.shape[-1]
        keys = block_keys(ix, raw_keys[0], full_cos[0], full_sin[0], kv // r).float()
        for i in differ.nonzero().flatten().tolist():
            score = torch.relu(q[0, i].float() @ keys.T).sum(0)
            a, b = (m[0, 0, i, : (kv // r) * r].view(-1, r).all(-1) for m in (mine, theirs))
            if not torch.equal(score[a].sort().values, score[b].sort().values) or bool((mine != theirs)[0, 0, i, (kv // r) * r:].any()):
                self.score_differs += 1

    def keep(self, ix, q, keys, nb, chosen, start: int):
        import torch

        if self.positions is None or keys is None:
            return
        want = [p - start for p in self.positions if start <= p < start + len(q)]
        slot = self.rows.setdefault(id(ix), {"ix": ix, "q": [], "nb": [], "chosen": [], "pos": [], "keys": None})
        if want:
            w = torch.tensor(want, device=q.device)
            slot["q"].append(q[w].cpu())
            slot["nb"].append(nb[w].cpu())
            slot["chosen"].append(chosen[w].cpu())
            slot["pos"].append(w.cpu() + start)
        slot["keys"] = keys.cpu()                                                 # the last call holds every block

    def files(self, name: str) -> list[dict]:
        import torch

        out = []
        for layer, slot in enumerate(self.rows.values()):
            if not slot["q"]:
                continue
            q, nb, keys = torch.cat(slot["q"]), torch.cat(slot["nb"]), slot["keys"]
            ix = slot["ix"]
            out.append({"q": q, "w": torch.ones(q.shape[:2]), "keys": keys, "valid": torch.arange(len(keys))[None, :] < nb[:, None],
                        "topk": ix.block_topk, "model_blocks": torch.cat(slot["chosen"]), "positions": torch.cat(slot["pos"]),
                        "native_bytes_per_dim": float(keys.element_size()), "layer": getattr(ix, "layer_idx", layer),
                        "name": f"{name} L{getattr(ix, 'layer_idx', layer)}"})
        return out

    def close(self) -> None:
        for ix, old in self.old.items():
            ix._select_tokens = old


def forward(model, ids, chunk: int):
    """One causal pass over ids [1, T] in pieces of `chunk` tokens, with the model's cache."""
    import torch

    cache = None
    with torch.inference_mode():
        for i in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, i:i + chunk], past_key_values=cache, use_cache=True)
            cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            del out


def load(name: str, device: str, dtype):
    import transformers

    for cls in ("AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModel"):
        if not hasattr(transformers, cls):
            continue
        try:
            model = getattr(transformers, cls).from_pretrained(name, dtype=dtype, device_map=device)
            print(f"loaded {name} as {type(model).__name__} via {cls}", flush=True)
            return model.eval()
        except Exception as e:                                                    # noqa: BLE001
            print(f"{cls}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    raise SystemExit(f"no class of transformers {transformers.__version__} loads {name}")


def check(a) -> int:
    """Gate: `fast_select` against the model's own routine, on a small model, with and without the cache."""
    import torch

    model = load(a.model, a.device, torch.float32)
    ix = indexers(model)
    if not ix:
        raise SystemExit("this model has no QSA indexer")
    print(f"{len(ix)} indexers: {ix[0].index_n_heads} heads x {ix[0].index_head_dim}, blocks of {ix[0].compress_ratio}, top {ix[0].block_topk} blocks")
    cap = Capture(model, compare=True)
    g = torch.Generator().manual_seed(0)
    vocab = model.config.get_text_config().vocab_size if hasattr(model.config, "get_text_config") else model.config.vocab_size
    for tokens, chunk in ((96, 96), (160, 32), (203, 7), (257, 1)):
        forward(model, torch.randint(3, min(vocab, 1000), (1, tokens), generator=g).to(a.device), chunk)
    cap.close()
    ok = cap.score_differs == 0 and cap.fallbacks == 0 and cap.rows_compared > 0
    print(f"{cap.calls} calls, {cap.rows_compared} query rows compared, {cap.fallbacks} fallbacks; masks differ on {cap.mask_differs} rows, "
          f"of which {cap.score_differs} select different scores (the others differ only among tied blocks)")
    print("GATE PASS" if ok else "GATE FAIL")
    return int(not ok)


def documents(n: int, tok, tokens: int) -> list[tuple[str, list[int]]]:
    """The first `n` LongBench v2 contexts with at least `tokens` tokens, one per domain first: (name, ids of context cut + question)."""
    from huggingface_hub import hf_hub_download

    rows = json.load(open(hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")))
    out, seen = [], set()
    for again in (False, True):
        for r in rows:
            if len(out) == n or r["_id"] in {x[0] for x in out} or (not again and r["domain"] in seen) or len(r["context"]) < 3 * tokens:
                continue
            ask = tok(f"\n\nQuestion: {r['question']}\nA. {r['choice_A']}\nB. {r['choice_B']}\nC. {r['choice_C']}\nD. {r['choice_D']}\nAnswer:",
                      add_special_tokens=False)["input_ids"]
            ctx = tok(r["context"][: 12 * tokens], add_special_tokens=False)["input_ids"]
            if len(ctx) + len(ask) < tokens:
                continue
            seen.add(r["domain"])
            out.append((r["_id"], ctx[: tokens - len(ask)] + ask, r["domain"]))
    return out


def run(a) -> int:
    import torch
    from transformers import AutoTokenizer

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model, trust_remote_code=True)
    model = load(a.model, a.device, torch.bfloat16)
    ix = indexers(model)
    top, r = ix[0].block_topk, ix[0].compress_ratio
    print(f"{len(ix)} indexers: {ix[0].index_n_heads} heads x {ix[0].index_head_dim}, blocks of {r}, top {top} blocks", flush=True)
    low = min(a.tokens // 2, 4 * top * r)                                         # sample queries that see at least 4 x top blocks
    positions = sorted({int(p) for p in torch.linspace(low, a.tokens - 1, a.rows).tolist()})
    done = []
    for name, ids, domain in documents(a.docs, tok, a.tokens):
        t0 = time.time()
        cap = Capture(model, positions)
        forward(model, torch.tensor([ids], device=a.device), a.chunk)
        cap.close()
        for f in cap.files(f"{a.model} {name} ({domain}) {a.tokens} tokens"):
            path = out / f"cap_{a.tokens}_{name}_L{f['layer']}.pt"
            torch.save(f, path)
            done.append({"file": str(path), "doc": name, "domain": domain, "layer": f["layer"], "tokens": a.tokens, "rows": len(f["q"]),
                         "blocks": len(f["keys"]), "dtype": str(f["keys"].dtype)})
        print(f"{name} ({domain}): {a.tokens} tokens in {time.time() - t0:.0f} s, {cap.calls} indexer calls, {cap.fallbacks} fallbacks", flush=True)
        if cap.fallbacks:
            raise SystemExit("the fast selection fell back: the capture is not from one causal sequence")
        torch.cuda.empty_cache()
    (out / f"captures_{a.tokens}.json").write_text(json.dumps(done, indent=1))
    print(f"{len(done)} capture files in {out}")
    return int(not done)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("check", "run"))
    p.add_argument("--model", default="trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration")
    p.add_argument("--tokenizer")
    p.add_argument("--out")
    p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--docs", type=int, default=2)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    sys.exit(check(a) if a.cmd == "check" else run(a))


if __name__ == "__main__":
    main()
