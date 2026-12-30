"""
Writes traces/gsm8k_heldout.jsonl: every question of the GSM8K test split that is not in gsm8k_200.jsonl, in the same request
format. gsm8k_200.jsonl is the trace all development and tuning used; the held-out file is for results that must not depend
on prompts seen during development (answer accuracy, a fresh latency series).

Before writing, the script rebuilds the 200 known requests from the dataset and refuses to continue unless their messages and
reference answers equal the fixed trace: that proves the prompt template and the answer parsing are the same. With --dev-out
it also writes the 200-request trace itself (a sorted sample of 200 rows with seed 0, arrival times from a second generator
with seed 0), which is byte for byte traces/gsm8k_200.jsonl.

Both committed files can be rebuilt without touching them. pyarrow is not in requirements.lock, hence the throw-away
environment; the revision is the one the files were checked against on 2026-12-30:

    hf download openai/gsm8k main/test-00000-of-00001.parquet --repo-type dataset --local-dir <dir> \
        --revision 740312add88f781978c0658806c59bc2815b9866
    uv run --no-project --with pyarrow python traces/build_heldout.py --parquet <dir>/main/test-00000-of-00001.parquet \
        --out /tmp/gsm8k_heldout.jsonl --dev-out /tmp/gsm8k_200.jsonl
    cmp /tmp/gsm8k_heldout.jsonl traces/gsm8k_heldout.jsonl && cmp /tmp/gsm8k_200.jsonl traces/gsm8k_200.jsonl

Source: openai/gsm8k, `main` config, test split, MIT licence.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following math problem step by step. Write the final answer as a single number on the last line, in the form "
          "'Answer: <number>'.\n\n")


def request(i: int, question: str, answer: str, arrival_s: float) -> dict:
    return {"id": f"gsm8k-{i:04d}", "messages": [{"role": "user", "content": PROMPT + question}],
            "gold": answer.split("####")[-1].strip().replace(",", ""), "arrival_s": round(arrival_s, 6), "max_tokens": 512, "ignore_eos": False}


def main() -> None:
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parquet", required=True, help="main/test-00000-of-00001.parquet of openai/gsm8k")
    p.add_argument("--out", default=str(HERE / "gsm8k_heldout.jsonl"))
    p.add_argument("--dev-out", help="also write the 200-request development trace here, to compare with gsm8k_200.jsonl")
    a = p.parse_args()
    t = pq.read_table(a.parquet).to_pydict()
    if a.dev_out:
        rng, clock, dev = random.Random(0), 0.0, []
        for i in sorted(random.Random(0).sample(range(len(t["question"])), 200)):
            clock += rng.expovariate(1.5)
            dev.append(request(i, t["question"][i], t["answer"][i], clock))
        Path(a.dev_out).write_text("".join(json.dumps(r) + "\n" for r in dev))      # ASCII escapes, as the committed file has them
    known = {r["id"]: r for r in map(json.loads, (HERE / "gsm8k_200.jsonl").read_text().splitlines())}
    rng, clock, out, checked = random.Random(1), 0.0, [], 0
    for i, (q, ans) in enumerate(zip(t["question"], t["answer"])):
        r = request(i, q, ans, 0.0)
        if r["id"] in known:
            if r["messages"] != known[r["id"]]["messages"] or r["gold"] != known[r["id"]]["gold"]:
                raise SystemExit(f"{r['id']}: rebuilt request differs from gsm8k_200.jsonl; the template or the answer parsing changed")
            checked += 1
            continue
        clock += rng.expovariate(1.5)
        r["arrival_s"] = round(clock, 6)
        out.append(r)
    if checked != len(known):
        raise SystemExit(f"only {checked} of {len(known)} known requests were found in the dataset")
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(t['question'])} test questions: {checked} match gsm8k_200.jsonl exactly, {len(out)} written to {a.out}")


if __name__ == "__main__":
    main()
