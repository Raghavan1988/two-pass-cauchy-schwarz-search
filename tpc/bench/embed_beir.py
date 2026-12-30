"""
Embeds a public retrieval set in the BEIR layout on the Hugging Face hub (corpus and queries as parquet, labels in test.tsv)
with a sentence-embedding model, for the retrieval studies at a larger scale than tpc/bench/embeddings.py. Needs pyarrow,
which is not in requirements.lock: uv pip install --python .venv/bin/python pyarrow (cloud/modal_jobs.py does the same in its
image).

  corpus        `--rows` passages: every passage a test question is labelled with, filled up with others drawn at random (seed 0)
  queries       the labelled test questions, shuffled (seed 0), split in two: the first `--test` are searched, the rest only fit
                (a rotation, a bit plan). Nothing may be fitted on the searched ones.

Written to the directory --out:
  corpus.pt   [N, d] FP32 unit vectors      queries.pt  [test, d] FP32      (the input of tpc.bench.retrieval)
  states.pt   {"h": fit + test queries, "seq": 0 for fit and 1 for test, "w": corpus, "src"} in BF16, the input of
              tpc.bench.rotation, turned and faiss_cmp. Note the BF16: those studies search the embeddings as rounded to BF16
  meta.json   counts, and for how many test questions the nearest passage is a labelled one

The model runs in half precision; pooling is the mean over tokens, normalised to unit length. Write the output under cache/,
which is git-ignored.

    python -m tpc.bench.embed_beir --out cache/emb_beir_nq --rows 1048576
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random


def fetch(repo: str, name: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, name, repo_type="dataset")


def rows(repo: str, name: str):
    """Rows of a parquet file as dicts with "_id", "title" and "text". Needs pyarrow, which is not in requirements.lock."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(fetch(repo, name)).iter_batches(batch_size=65536):
        yield from batch.to_pylist()


def embed(texts: list[str], model: str, batch: int, max_len: int, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok, net = AutoTokenizer.from_pretrained(model), AutoModel.from_pretrained(model).to(device).half().eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))    # similar lengths together: less padding
    out = torch.empty(len(texts), net.config.hidden_size)
    with torch.inference_mode():
        for n, i in enumerate(range(0, len(order), batch)):
            ids = order[i:i + batch]
            t = tok([texts[j] for j in ids], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            h = net(**t).last_hidden_state.float()
            mask = t["attention_mask"][..., None].float()
            out[ids] = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=-1).cpu()
            if n % 200 == 0:
                print(f"embedded {i + len(ids)} of {len(texts)}", flush=True)
    return out


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="BeIR/nq")
    p.add_argument("--qrels", default="BeIR/nq-qrels")
    p.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--rows", type=int, default=1048576)
    p.add_argument("--test", type=int, default=1024)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gold: dict[str, set[str]] = {}
    for row in open(fetch(a.qrels, "test.tsv")).readlines()[1:]:
        qid, pid, score = row.rstrip("\n").split("\t")
        if int(score) > 0:
            gold.setdefault(qid, set()).add(pid)
    queries = {r["_id"]: r["text"] for r in rows(a.data, "queries/queries-00000-of-00001.parquet") if r["_id"] in gold}
    need = set().union(*(gold[q] for q in queries))
    kept, others = {}, []
    for r in rows(a.data, "corpus/corpus-00000-of-00001.parquet"):
        text = (r.get("title", "") + ". " if r.get("title") else "") + r["text"]
        if r["_id"] in need:
            kept[r["_id"]] = text
        else:
            others.append((r["_id"], text))
    rng = random.Random(0)
    fill = rng.sample(others, max(0, min(len(others), a.rows - len(kept))))
    ids = sorted(kept) + [i for i, _ in fill]
    texts = [kept[i] for i in sorted(kept)] + [t for _, t in fill]
    seen = len(others) + len(kept)
    del others
    at = {pid: n for n, pid in enumerate(ids)}
    qids = sorted(queries)
    rng.shuffle(qids)
    test, fit = qids[:a.test], qids[a.test:]
    print(f"{a.data}: {seen} passages on the hub, {len(texts)} kept ({len(kept)} of them labelled); {len(test)} test and {len(fit)} fit questions", flush=True)
    corpus = embed(texts, a.model, a.batch, a.max_len, a.device)
    q = embed([queries[i] for i in test + fit], a.model, a.batch, a.max_len, a.device)
    qt, qf = q[:len(test)], q[len(test):]
    top = torch.cat([(c.to(a.device) @ corpus.to(a.device).T).argmax(1).cpu() for c in qt.split(64)])
    hit = sum(int(top[n]) in {at[p] for p in gold[i] if p in at} for n, i in enumerate(test))
    src = f"{a.model} (half precision) on {a.data}: {len(texts)} passages, {len(test)} test and {len(fit)} fit questions, max {a.max_len} tokens"
    torch.save(corpus, out / "corpus.pt")
    torch.save(qt, out / "queries.pt")
    torch.save({"h": torch.cat([qf, qt]).to(torch.bfloat16), "seq": torch.cat([torch.zeros(len(qf)), torch.ones(len(qt))]).long(),
                "w": corpus.to(torch.bfloat16), "src": src}, out / "states.pt")
    meta = {"src": src, "data": a.data, "model": a.model, "passages_on_hub": seen, "n": len(texts), "d": corpus.shape[1], "labelled_passages": len(kept),
            "test": len(test), "fit": len(fit), "nearest_is_labelled": hit}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
