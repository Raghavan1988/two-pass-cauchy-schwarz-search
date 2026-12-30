"""
Embeds a public set of (question, passage) pairs with a sentence-embedding model, so the retrieval studies can run on real
embeddings and real queries instead of the synthetic corpus of tpc/retrieval.py.

  corpus        every distinct passage, as unit vectors [N, d] in FP32
  queries       `--queries` questions drawn at random (seed 0); the passage that answers each one is in the corpus (`answer`)
  fit_queries   `--fit` other questions, for anything that is fitted to query statistics (a rotation, a bit budget).
                Nothing may be fitted on `queries`.

--states also writes the same embeddings in the layout the kernel studies read (tpc.bench.rotation, turned, faiss_cmp,
head_bits): {"h": the fit questions and then the test questions, "seq": 0 for a fit question and 1 for a test question,
"w": corpus, "src"}. --split also writes the corpus and the test questions as two files, for tpc.bench.retrieval.

The pairs file is JSON lines with "query" and "answer". For sentence-transformers/natural-questions (its pair/train parquet):

    uv run --no-project --with pyarrow python - <the parquet file> > cache/nq_pairs.jsonl <<'PY'
    import json, sys, pyarrow.parquet as pq
    d = pq.read_table(sys.argv[1]).to_pydict()
    query, answer = list(d)[:2]
    for q, a in zip(d[query], d[answer]):
        print(json.dumps({"query": q, "answer": a}))
    PY
    python -m tpc.bench.embeddings --pairs cache/nq_pairs.jsonl --out cache/emb_nq_minilm.pt --states cache/states_emb_nq_minilm.pt --split cache/emb_nq

Pooling is the model's own (sentence-transformers/all-MiniLM-L6-v2): the mean over tokens, normalised to unit length. Write the
output under cache/, which is git-ignored.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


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


def as_states(d: dict) -> dict:
    """The states-style layout of a saved file: fit questions first (seq 0), then the test questions (seq 1)."""
    import torch

    fit, test = d["fit_queries"], d["queries"]
    return {"h": torch.cat([fit, test]), "w": d["corpus"], "seq": torch.cat([torch.zeros(len(fit)), torch.ones(len(test))]).long(),
            "src": "RETRIEVAL, not an output head: h = question embeddings, w = passage embeddings. " + d["src"]}


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", required=True, help="JSON lines with \"query\" and \"answer\"")
    p.add_argument("--out", required=True, help="the file to write: corpus, queries, fit_queries, answer, src")
    p.add_argument("--states", help="also write a states-style file here, for the kernel studies")
    p.add_argument("--split", help="also write <this>_corpus.pt and <this>_queries.pt, for tpc.bench.retrieval")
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
    d = {"corpus": corpus, "queries": q[:a.queries], "fit_queries": q[a.queries:], "answer": torch.tensor([at[pairs[i]["answer"]] for i in test]),
         "src": f"{a.model} on {Path(a.pairs).name}: {len(passages)} passages, {a.queries} test and {a.fit} fit questions, max {a.max_len} tokens"}
    torch.save(d, a.out)
    if a.states:
        torch.save(as_states(d), a.states)
    if a.split:
        torch.save(d["corpus"], a.split + "_corpus.pt")
        torch.save(d["queries"], a.split + "_queries.pt")
    hit = (q[:a.queries] @ corpus.T).argmax(1) == torch.tensor([at[pairs[i]["answer"]] for i in test])
    print(f"{a.out}: corpus {tuple(corpus.shape)}, queries {a.queries}, fit queries {a.fit}; the nearest passage is the labelled answer for "
          f"{int(hit.sum())} of {a.queries} test questions")


if __name__ == "__main__":
    main()
