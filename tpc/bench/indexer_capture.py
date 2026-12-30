"""
Records the tensors a learned sparse-attention indexer really scores, from a Qwen4 model with QSA layers (Qwen's sparse
attention: an indexer chooses the blocks of past tokens that attention reads) run on a long document, in the format
`python -m tpc.bench.indexer run --capture <file>` and `python -m tpc.bench.indexer_turned` read.

The model is only observed: nothing it computes is replaced. Each indexer (transformers >= 5.26, `Qwen4MoeTextQSAIndexer`) pools
the keys of `compress_ratio` neighbouring tokens into one block key, scores every complete block a query can see as

    sum over heads of relu(q_h . key) / sqrt(d)        in FP32

and keeps the `indexer_budget / compress_ratio` best blocks. A forward hook on every indexer keeps, for a sample of query
positions of one causal sequence:

    q             the query heads [H, d], recomputed from the hook's inputs with the model's own modules (projection, norm, rotary)
    keys          the block keys [N, d], read from the model's cache after the pass: a completed block's key is never rewritten
    model_blocks  the blocks the model chose, from the token indices its indexer returned
    model_scores  the model's own FP32 scores of that query, seen by wrapping `select_compression_indices` of the model's module
    q_fit         a larger sample of query heads at other positions, for fitting axes; never the positions of `q`

The gate, on every sampled row, printed as `GATE PASS` or `GATE FAIL` and stored in every file:
    1. the chosen blocks are a top-k set of the model's own scores among the complete blocks the query can see (so the returned
       indices and the visibility rule were read correctly; a query that sees fewer than k blocks must have chosen all of them);
    2. relu(q . keys) summed over heads reproduces the model's own scores to FP32 rounding (so `q` and `keys` are the tensors
       that were scored). The largest difference is reported; the limit is 1e-4 of the query's largest score.
A capture whose gate fails is not evidence about the model.

One file per indexed layer and document: {"q" [M, H, d], "w" ones [M, H], "keys" [N, d], "valid" [M, N], "topk", "model_blocks"
[M, topk] (-1 pads), "model_scores" [M, N] FP32 (-inf where the query cannot see the block), "positions" [M], "q_fit" [F, H, d],
"fit_positions" [F], "score_divisor", "native_bytes_per_dim", "layer", "name", "gate"}, in the model's dtype. Write captures under
cache/ (git-ignored) or to a cloud volume: they are large and not part of the repository.

Needs transformers >= 5.26 and accelerate. requirements.lock pins transformers 5.25.1 for vLLM 0.35.0, so the capture runs in an
environment of its own (cloud/modal_jobs.py builds the same pins into an image of its own):

    uv venv --python 3.12 .venv-qsa
    uv pip install --python .venv-qsa/bin/python torch==2.14.0 transformers==5.27.1 accelerate==1.16.0 pytest

`--model tiny` and `--model mid` build random models of the same class without a download: `tiny` for the gate of this script on
a CPU, `mid` (real layer sizes, few experts) to measure speed on a small GPU. Qwen/Qwen4-35B-A3B itself needs a large GPU: the
recorded capture peaked at 109.8 GiB on an H200 (results/cloud/modal-qsa-h200-20261229-195337/capture.log).

    .venv-qsa/bin/python -m tpc.bench.indexer_capture check                                   # the gate on a tiny random model, CPU
    .venv-qsa/bin/python -m tpc.bench.indexer_capture run --model Qwen/Qwen4-35B-A3B --out <dir> --tokens 131072 --docs 2 --device cuda
    .venv-qsa/bin/python -m tpc.bench.indexer_capture docs --model Qwen/Qwen4-35B-A3B --out <dir>   # only the tokenizer and the documents: no model

Documents: contexts of LongBench v2 (public, Apache-2.0), cut to `--tokens` with the question at the end, as plain text. The pass
is a prefill in pieces of `--chunk` tokens, so the sampled queries are tokens of the document and, last, of the question.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

SCORE_TOL = 1e-4


def indexers(model) -> list:
    return [m for m in model.modules() if all(hasattr(m, x) for x in ("index_qk_proj", "q_layernorm", "k_layernorm", "token_budget", "compress_ratio"))]


def queries(ix, hidden_states, position_embeddings):
    """The query heads [B, S, H, d] exactly as `Qwen4MoeTextQSAIndexer.forward` forms them."""
    rope = sys.modules[type(ix).__module__].apply_rotary_pos_emb
    cos, sin = position_embeddings
    b, s, _ = hidden_states.shape
    q = ix.index_qk_proj(hidden_states)[..., : ix.index_n_heads * ix.index_head_dim]
    return rope(ix.q_layernorm(q.reshape(b, s, -1, ix.index_head_dim)), cos=cos, sin=sin, unsqueeze_dim=2)


class Capture:
    """Hooks every indexer of `model`; keeps the sampled rows and counts what the gate needs."""

    def __init__(self, model, positions, fit_positions=()):
        self.positions, self.fit_positions = sorted(set(positions)), sorted(set(fit_positions) - set(positions))
        self.slots: dict[int, dict] = {}
        self.calls = self.unsupported = self.rows = self.bad_choice = self.bad_score = self.set_differs = 0
        self.score_diff = 0.0
        self.seen = None
        self.handles = [ix.register_forward_hook(self.hook, with_kwargs=True) for ix in indexers(model)]
        self.mod = sys.modules[type(indexers(model)[0]).__module__]
        self.orig = self.mod.select_compression_indices

        def spy(scores, *args, **kw):
            self.seen = scores                                                    # the model's FP32 scores [B, S, N], before masking
            return self.orig(scores, *args, **kw)
        self.mod.select_compression_indices = spy

    def hook(self, ix, args, kw, out) -> None:
        import torch

        self.calls += 1
        hs, mask, cache, pe = (kw.get(x) for x in ("hidden_states", "attention_mask", "cache", "position_embeddings"))
        scores, self.seen = self.seen, None
        if hs is None or mask is None or cache is None or pe is None or scores is None or hs.shape[0] != 1:
            self.unsupported += 1
            return
        s = hs.shape[1]
        counts = torch.atleast_2d(mask)[0, -(s + 1):]                             # tokens seen before each query, then after the last
        if int(counts[0]) < 0 or not bool((counts.diff() == 1).all()):
            self.unsupported += 1                                                 # padding, packing or a static cache: not one plain sequence
            return
        start, r, d = int(counts[0]), ix.compress_ratio, ix.index_head_dim
        top = ix.token_budget // r
        slot = self.slots.setdefault(id(ix), {"ix": ix, "q": [], "nb": [], "chosen": [], "pos": [], "scores": [], "q_fit": [], "fit_pos": []})
        slot["cache"], slot["total"] = cache, start + s
        want = [p for p in self.positions if start <= p < start + s]
        fit = [p for p in self.fit_positions if start <= p < start + s]
        if not want and not fit:
            return
        q = queries(ix, hs, pe)[0]                                                # [S, H, d]
        if fit:
            slot["q_fit"].append(q[torch.tensor(fit, device=q.device) - start].cpu())
            slot["fit_pos"] += fit
        keys = cache.layers[ix.layer_idx].compressed_states["indexer"][0]         # every block completed so far, and spare capacity
        for p in want:
            i, nb = p - start, (p + 1) // r                                       # the query at position p sees tokens 0..p
            idx = out[0, i, : ix.token_budget].long()
            blocks = torch.unique(idx[idx >= 0] // r)
            theirs = scores[0, i, :nb].float()
            mine = torch.relu(q[i].float() @ keys[:nb].float().T).sum(0) / math.sqrt(d)
            chosen = torch.zeros(nb, dtype=torch.bool, device=theirs.device)
            ok = len(blocks) == min(top, nb) and (nb == 0 or int(blocks.max()) < nb)
            if ok and nb:
                chosen[blocks] = True
                ok = bool(chosen.all()) or float(theirs[chosen].min()) >= float(theirs[~chosen].max())
            self.bad_choice += not ok
            if nb:
                diff = float((mine - theirs).abs().max())
                rel = diff / max(float(theirs.abs().max()), 1e-30)
                self.score_diff = max(self.score_diff, rel)
                self.bad_score += not rel <= SCORE_TOL
                if ok and nb > top:
                    self.set_differs += not bool(chosen[mine.topk(top).indices].all())
            self.rows += 1
            pad = torch.full((top,), -1, dtype=torch.int64)
            pad[: len(blocks)] = blocks.cpu()
            slot["q"].append(q[i].cpu())
            slot["nb"].append(nb)
            slot["chosen"].append(pad)
            slot["pos"].append(p)
            slot["scores"].append(theirs.cpu())

    def gate(self) -> dict:
        ok = self.rows > 0 and not (self.unsupported or self.bad_choice or self.bad_score)
        return {"pass": bool(ok), "rows": self.rows, "indexer_calls": self.calls, "unsupported_calls": self.unsupported,
                "rows_choice_not_a_top_k_of_the_model_scores": self.bad_choice, "rows_scores_not_reproduced": self.bad_score,
                "max_relative_score_difference": self.score_diff, "score_tolerance": SCORE_TOL,
                "rows_where_top_k_of_recomputed_scores_differs": self.set_differs}

    def files(self, name: str) -> list[dict]:
        import torch

        out = []
        for slot in self.slots.values():
            if not slot["q"]:
                continue
            ix = slot["ix"]
            r, top = ix.compress_ratio, ix.token_budget // ix.compress_ratio
            n = slot["total"] // r
            keys = slot["cache"].layers[ix.layer_idx].compressed_states["indexer"][0, :n].cpu().clone()
            nb = torch.tensor(slot["nb"])
            scores = torch.full((len(nb), n), float("-inf"))
            for i, row in enumerate(slot["scores"]):
                scores[i, : len(row)] = row
            q = torch.stack(slot["q"])
            out.append({"q": q, "w": torch.ones(q.shape[:2]), "keys": keys, "valid": torch.arange(n)[None, :] < nb[:, None], "topk": top,
                        "model_blocks": torch.stack(slot["chosen"]), "model_scores": scores, "positions": torch.tensor(slot["pos"]),
                        "q_fit": torch.cat(slot["q_fit"]) if slot["q_fit"] else q[:0], "fit_positions": torch.tensor(slot["fit_pos"], dtype=torch.int64),
                        "score_divisor": math.sqrt(ix.index_head_dim), "native_bytes_per_dim": float(keys.element_size()),
                        "layer": int(ix.layer_idx), "name": f"{name} L{int(ix.layer_idx)}", "gate": self.gate()})
        return out

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.mod.select_compression_indices = self.orig
        for slot in self.slots.values():
            slot.pop("cache", None)


def forward(model, ids, chunk: int, progress: int = 0) -> None:
    """One causal pass over ids [1, T] in pieces of `chunk` tokens, with the model's cache."""
    import torch

    cache, t0 = None, time.time()
    with torch.inference_mode():
        for n, i in enumerate(range(0, ids.shape[1], chunk)):
            out = model(input_ids=ids[:, i:i + chunk], cache=cache, use_cache=True)
            cache = out["cache"]
            del out
            if progress and (n + 1) % progress == 0:
                print(f"  {i + chunk} tokens, {(i + chunk) / (time.time() - t0):.0f} tokens/s", flush=True)


RANDOM = {
    "tiny": dict(hidden_size=64, num_hidden_layers=8, num_attention_heads=4, head_dim=32, num_key_value_heads=2, vocab_size=1024, num_experts=8,
                 num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32, linear_key_head_dim=16, linear_value_head_dim=16,
                 linear_num_key_heads=4, linear_num_value_heads=4, hc_lowrank=8, ngram_vocab_size_base=2000, split_ngram_parts=4, heads_per_ngram=2,
                 ple_embed_dim=64, indexer_head_dim=16, indexer_budget=32, max_position_embeddings=1 << 16),
    "mid": dict(hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, head_dim=256, num_key_value_heads=2, vocab_size=8192, num_experts=16,
                num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512, linear_key_head_dim=128, linear_value_head_dim=128,
                linear_num_key_heads=16, linear_num_value_heads=32, hc_lowrank=256, ngram_vocab_size_base=20000, split_ngram_parts=128, heads_per_ngram=8,
                ple_embed_dim=2048, indexer_head_dim=128, indexer_budget=2048, max_position_embeddings=1 << 20),
}


def random_model(size: str, device: str, dtype):
    """A randomly initialised model of the class of Qwen4-35B-A3B. Its numbers mean nothing: it exercises the code and its speed."""
    import torch
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    t = dict(RANDOM[size])
    layers = t["num_hidden_layers"]
    t.update(layer_types=[("indexed_attention" if i % 4 == 3 else "linear_attention") for i in range(layers)], full_attention_interval=4, hc_count=4,
             indexer_n_heads=4, indexer_kv_heads=1, indexer_compress_ratio=4, make_ngram_vocab_size_divisible_by=8, ngram_size=3, ple_layer_ids=[2],
             partial_rotary_factor=0.25, bos_token_id=1, eos_token_id=2, dtype=str(dtype).replace("torch.", ""),
             rope_parameters={"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"})
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=t["hidden_size"])
    torch.manual_seed(0)
    return Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(text_config=t, vision_config=vision)).to(dtype).to(device).eval()


def load(name: str, device: str, dtype):
    """The model with the class its configuration names. A class that leaves weights uninitialised is refused."""
    import transformers

    if name in RANDOM:
        return random_model(name, device, dtype)
    cfg = transformers.AutoConfig.from_pretrained(name)
    cls = getattr(transformers, (cfg.architectures or ["AutoModelForMultimodalLM"])[0])
    # use_kernels=False: plain PyTorch operations, no compiled kernels fetched from the Hub. On a GPU the library asks for them, and
    # with the Hub switched off that request fails after the weights are loaded (results/cloud/modal-qsa-h200-20261229-195029/capture.log)
    model, info = cls.from_pretrained(name, dtype=dtype, device_map=device, output_loading_info=True, use_kernels=False)
    print(f"loaded {name} as {type(model).__name__} with transformers {transformers.__version__}: {len(info['missing_keys'])} missing, "
          f"{len(info['unexpected_keys'])} unexpected, {len(info['mismatched_keys'])} mismatched keys", flush=True)
    for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info[kind]:
            print(f"  {kind}: {[str(k) for k in list(info[kind])[:8]]}", flush=True)
    core = [k for k in info["missing_keys"] if "index" in k or ".layers." in k]
    if core or info["mismatched_keys"]:
        raise SystemExit(f"weights of the layers or the indexers were left uninitialised: {core[:5]} {list(info['mismatched_keys'])[:5]}")
    return model.eval()


def describe(model) -> tuple[int, int]:
    ix = indexers(model)
    if not ix:
        raise SystemExit("this model has no QSA indexer")
    top, r = ix[0].token_budget // ix[0].compress_ratio, ix[0].compress_ratio
    print(f"{len(ix)} indexers (layers {[int(x.layer_idx) for x in ix]}): {ix[0].index_n_heads} heads x {ix[0].index_head_dim}, blocks of {r}, "
          f"top {top} blocks; keys in {next(ix[0].parameters()).dtype}", flush=True)
    return top, r


def sample(tokens: int, top: int, r: int, rows: int, fit_rows: int, small: int = 0) -> tuple[list[int], list[int]]:
    """Test positions spread evenly in the logarithm of the context from 4 x top blocks up, `small` more below; fit positions evenly."""
    import torch

    low = min(tokens // 2, 4 * top * r)
    test = {int(round(x)) for x in torch.logspace(math.log2(low), math.log2(tokens - 1), rows, base=2.0).tolist()}
    test |= {int(x) for x in torch.linspace(r - 1, low - 1, small).tolist()} if small else set()
    fit = {int(x) for x in torch.linspace(min(low, top * r), tokens - 2, fit_rows).tolist()} if fit_rows else set()
    return sorted(test), sorted(fit - test)


def check(a) -> int:
    """Gate of this script on a random model: pieces of several sizes, rows that see fewer blocks than the budget included."""
    import torch

    model = load(a.model, a.device, torch.float32 if a.device == "cpu" else torch.bfloat16)
    top, r = describe(model)
    g = torch.Generator().manual_seed(0)
    total = {"rows": 0, "bad": 0}
    for tokens, chunk in ((384, 384), (640, 96), (811, 7), (300, 1)):
        test, fit = sample(tokens, top, r, 48, 64, small=24)
        cap = Capture(model, test, fit)
        forward(model, torch.randint(3, 1000, (1, tokens), generator=g).to(a.device), chunk)
        files, gate = cap.files("check"), cap.gate()
        cap.close()
        short = sum(int((f["valid"].sum(1) < top).sum()) for f in files)
        print(f"{tokens} tokens in pieces of {chunk}: {gate['rows']} rows ({short} see fewer than {top} blocks), {gate['indexer_calls']} calls, "
              f"{gate['unsupported_calls']} unsupported, choice wrong on {gate['rows_choice_not_a_top_k_of_the_model_scores']}, scores not reproduced on "
              f"{gate['rows_scores_not_reproduced']} (largest relative difference {gate['max_relative_score_difference']:.1e}), "
              f"{len(files)} files, {sum(len(f['q_fit']) for f in files)} fit rows")
        total["rows"] += gate["rows"]
        total["bad"] += not gate["pass"] or not files or not short
    ok = total["rows"] > 0 and not total["bad"]
    print("GATE PASS" if ok else "GATE FAIL")
    return int(not ok)


def documents(n: int, tok, tokens: int) -> list[tuple[str, list[int], str]]:
    """The first `n` LongBench v2 contexts with at least `tokens` tokens, one per domain first: (name, ids of context cut + question, domain)."""
    from huggingface_hub import hf_hub_download

    rows = json.load(open(hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")))
    out, seen = [], set()
    for again in (False, True):
        for r in rows:
            # the last test is a cheap filter before tokenizing: under 3 characters per token wanted is taken to be too short
            if len(out) == n or r["_id"] in {x[0] for x in out} or (not again and r["domain"] in seen) or len(r["context"]) < 3 * tokens:
                continue
            ask = tok(f"\n\nQuestion: {r['question']}\nA. {r['choice_A']}\nB. {r['choice_B']}\nC. {r['choice_C']}\nD. {r['choice_D']}\nAnswer:",
                      add_special_tokens=False)["input_ids"]
            ctx = tok(r["context"][: 12 * tokens], add_special_tokens=False)["input_ids"]     # no more than 12 characters per token wanted
            if len(ctx) + len(ask) < tokens:
                continue
            seen.add(r["domain"])
            out.append((r["_id"], ctx[: tokens - len(ask)] + ask, r["domain"]))
    return out


def tokenizer(name: str):
    """The model's tokenizer without running code from its repository: the plain copy in `tokenizer-compat/` if there is one."""
    from transformers import AutoTokenizer

    for kw in ({"subfolder": "tokenizer-compat"}, {}):
        try:
            return AutoTokenizer.from_pretrained(name, **kw)
        except Exception as e:                                                    # noqa: BLE001
            print(f"tokenizer {name} {kw}: {type(e).__name__}: {str(e)[:160]}", flush=True)
    raise SystemExit(f"no tokenizer for {name} loads without remote code: pass --tokenizer")


SMOKE = (("The capital of France is", "Paris"), ("Two plus two equals", "four"), ("The opposite of hot is", "cold"))


def smoke(model, tok, device: str) -> list:
    """The model's next tokens after three plain sentences. A wrongly loaded model shows here, before any long pass is paid for:
    if none of the expected words is among the five likeliest tokens of its sentence, the run stops."""
    import torch

    out = []
    for text, want in SMOKE:
        ids = tok(text, return_tensors="pt")["input_ids"].to(device)
        with torch.inference_mode():
            nxt = [tok.decode([t]) for t in model(input_ids=ids)["logits"][0, -1].float().topk(5).indices.tolist()]
        out.append({"text": text, "expected": want, "top5": nxt, "found": any(want.lower() in t.lower() for t in nxt)})
        print(f"next tokens after {text!r}: {nxt}", flush=True)
    if not any(x["found"] for x in out):
        raise SystemExit("none of the expected next words appeared: the weights are probably not loaded as the model expects")
    return out


def run(a) -> int:
    import torch

    t_start = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rand = a.model in RANDOM
    tok = None
    if not rand:
        tok = tokenizer(a.tokenizer or a.model)
        docs = documents(a.docs, tok, a.tokens)
        print(f"{len(docs)} documents of {a.tokens} tokens: {[(d[0], d[2]) for d in docs]}", flush=True)
        if a.cmd == "docs":
            return int(len(docs) < a.docs)
    else:
        g = torch.Generator().manual_seed(0)
        docs = [(f"random{i}", torch.randint(3, 1000, (a.tokens,), generator=g).tolist(), "random tokens") for i in range(a.docs)]
    t0 = time.time()
    model = load(a.model, a.device, torch.bfloat16)
    print(f"model ready in {time.time() - t0:.0f} s", flush=True)
    top, r = describe(model)
    sane = smoke(model, tok, a.device) if tok is not None else None
    done, bad, rate = [], 0, None
    plan = [("gate", docs[0][0], docs[0][1][: a.gate_tokens], docs[0][2])] if a.gate_tokens else []
    plan += [("capture", *d) for d in docs]
    for kind, name, ids, domain in plan:
        left = a.budget_min * 60 - (time.time() - t_start)
        if rate and len(ids) / rate > left:
            keep = 1 << int(math.log2(max(left * rate, 1)))
            if keep < 16384:
                print(f"{name}: skipped, {left:.0f} s of the budget left at {rate:.0f} tokens/s", flush=True)
                continue
            print(f"{name}: cut from {len(ids)} to {keep} tokens to stay inside the budget", flush=True)
            ids = ids[:keep]
        small = 32 if kind == "gate" else 0
        test, fit = sample(len(ids), top, r, a.rows if kind == "capture" else 32, a.fit_rows if kind == "capture" else 0, small=small)
        t0 = time.time()
        cap = Capture(model, test, fit)
        forward(model, torch.tensor([ids], device=a.device), a.chunk, progress=max(1, 16384 // a.chunk))
        files, gate = cap.files(f"{a.model} {name} ({domain}) {len(ids)} tokens"), cap.gate()
        cap.close()
        rate = len(ids) / (time.time() - t0)
        print(f"{kind} {name} ({domain}): {len(ids)} tokens in {time.time() - t0:.0f} s ({rate:.0f} tokens/s), {gate['rows']} rows, "
              f"{gate['unsupported_calls']} unsupported calls, choice wrong on {gate['rows_choice_not_a_top_k_of_the_model_scores']}, scores not "
              f"reproduced on {gate['rows_scores_not_reproduced']} (largest relative difference {gate['max_relative_score_difference']:.1e}), top-k of "
              f"recomputed scores differs on {gate['rows_where_top_k_of_recomputed_scores_differs']}; GPU memory peak "
              f"{torch.cuda.max_memory_allocated() / 2**30 if a.device != 'cpu' else 0:.1f} GiB", flush=True)
        bad += not gate["pass"]
        if kind == "gate":
            print("GATE", "PASS" if gate["pass"] else "FAIL", "(short pass)", flush=True)
            if not gate["pass"]:
                break
            continue
        for f in files:
            path = out / f"cap_{len(ids)}_{name}_L{f['layer']}.pt"
            torch.save(f, path)
            done.append({"file": path.name, "doc": name, "domain": domain, "layer": f["layer"], "tokens": len(ids), "rows": len(f["q"]),
                         "fit_rows": len(f["q_fit"]), "blocks": len(f["keys"]), "dtype": str(f["keys"].dtype), "gate": gate})
        (out / "captures.json").write_text(json.dumps({"model": a.model, "data": "random model" if rand else "captured", "next_token_check": sane, "files": done}, indent=1))
        del cap, files
        if a.device != "cpu":
            torch.cuda.empty_cache()
    print(f"{len(done)} capture files in {out}; {time.time() - t_start:.0f} s in all")
    print("GATE", "FAIL" if bad or not done else "PASS")
    return int(bool(bad) or not done)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("check", "run", "docs"))
    p.add_argument("--model", default="tiny", help="tiny or mid (random models, no download), or a Hugging Face repo id such as Qwen/Qwen4-35B-A3B")
    p.add_argument("--tokenizer", help="tokenizer to use when the model's own does not load without remote code")
    p.add_argument("--out", help="directory for the capture files and captures.json (run, docs)")
    p.add_argument("--tokens", type=int, default=131072, help="tokens per document")
    p.add_argument("--docs", type=int, default=2, help="number of documents")
    p.add_argument("--rows", type=int, default=96, help="test rows per layer and document")
    p.add_argument("--fit-rows", type=int, default=2048, help="query positions per document kept for fitting axes (never the test positions)")
    p.add_argument("--chunk", type=int, default=512, help="tokens per forward call of the prefill")
    p.add_argument("--gate-tokens", type=int, default=4096, help="a short first pass with rows that see fewer blocks than the budget; 0 to skip")
    p.add_argument("--budget-min", type=float, default=1e9, help="documents are cut or skipped so that the run ends inside this many minutes")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.cmd != "check" and not a.out:
        p.error(f"{a.cmd} needs --out <directory>")
    if a.cmd == "docs" and a.model in RANDOM:
        p.error("docs needs a model with a tokenizer (--model <repo id>): the random models use random tokens")
    sys.exit(check(a) if a.cmd == "check" else run(a))


if __name__ == "__main__":
    main()
