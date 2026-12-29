"""
tpc/bench/embeddings.py — PURPOSE
=================================
Embeds a public set of (question, passage) pairs with a sentence-embedding model, so the retrieval studies can run on real
embeddings and real queries instead of the synthetic corpus of tpc/retrieval.py.

  corpus        every distinct passage, as unit vectors [N, d] in FP32
  queries       `--queries` questions drawn at random (seed 0); the passage that answers each one is in the corpus (`answer`)
  fit_queries   `--fit` OTHER questions, for anything that is fitted to query statistics (a rotation, a bit budget).
                Nothing may be fitted on `queries`.

The pairs file is JSON lines with "query" and "answer". For sentence-transformers/natural-questions (pair/train parquet):

    uv run --no-project --with pyarrow python -c "import pyarrow.parquet as pq, json; d = pq.read_table('<parquet>').to_pydict(); \
        k = list(d); open('cache/nq_pairs.jsonl', 'w').writelines(json.dumps({'query': q, 'answer': a}) + '\n' for q, a in zip(d[k[0]], d[k[1]]))"
    python -m tpc.bench.embeddings --pairs cache/nq_pairs.jsonl --out cache/emb_nq_minilm.pt

Pooling is the model's own: the mean over tokens, then length 1 (sentence-transformers/all-MiniLM-L6-v2). The output goes to
cache/, which is git-ignored and never uploaded.
"""
from __future__ import annotations

import argparse
import json
import random


def embed(texts: list[str], model: str, batch: int, max_len: int, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok, net = AutoTokenizer.from_pretrained(model), AutoModel.from_pretrained(model).to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))    # similar lengths together: less padding
    out = torch.empty(len(texts), net.config.hidden_size)
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            ids = order[i:i + batch]
            t = tok([texts[j] for j in ids], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            h = net(**t).last_hidden_state
            mask = t["attention_mask"][..., None].to(h.dtype)
            out[ids] = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=-1).float().cpu()
    return out


def main() -> None:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--queries", type=int, default=2048)
    p.add_argument("--fit", type=int, default=8192)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    pairs = [json.loads(x) for x in open(a.pairs)]
    passages = sorted({r["answer"] for r in pairs})
    at = {t: i for i, t in enumerate(passages)}
    rng = random.Random(0)
    pick = rng.sample(range(len(pairs)), a.queries + a.fit)
    test, fit = pick[:a.queries], pick[a.queries:]
    corpus = embed(passages, a.model, a.batch, a.max_len, a.device)
    q = embed([pairs[i]["query"] for i in test + fit], a.model, a.batch, a.max_len, a.device)
    torch.save({"corpus": corpus, "queries": q[:a.queries], "fit_queries": q[a.queries:], "answer": torch.tensor([at[pairs[i]["answer"]] for i in test]),
                "src": f"{a.model} on {a.pairs}: {len(passages)} passages, {a.queries} test and {a.fit} fit questions, max {a.max_len} tokens"}, a.out)
    hit = (q[:a.queries] @ corpus.T).argmax(1) == torch.tensor([at[pairs[i]["answer"]] for i in test])
    print(f"{a.out}: corpus {tuple(corpus.shape)}, queries {a.queries}, fit queries {a.fit}; the nearest passage is the labelled answer for "
          f"{int(hit.sum())} of {a.queries} test questions")


if __name__ == "__main__":
    main()
