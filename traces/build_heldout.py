"""
traces/build_heldout.py — PURPOSE
=================================
Writes traces/gsm8k_heldout.jsonl: every question of the GSM8K test split that is NOT in gsm8k_200.jsonl, in the same request
format. gsm8k_200.jsonl is the trace all earlier runs and all tuning used; the held-out file is for results that must not
depend on prompts seen during development (answer accuracy, a fresh latency series).

Before writing, the script rebuilds the 200 known requests from the dataset and refuses to continue unless their messages and
reference answers equal the fixed trace: that proves the prompt template and the answer parsing are the same.

Needs pyarrow, which is not in requirements.lock; run it in a throw-away environment:

    uv run --no-project --with pyarrow python traces/build_heldout.py --parquet <path to gsm8k main/test-00000-of-00001.parquet>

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

    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True)
    p.add_argument("--out", default=str(HERE / "gsm8k_heldout.jsonl"))
    a = p.parse_args()
    t = pq.read_table(a.parquet).to_pydict()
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
