"""
traces/build_svamp.py — PURPOSE
===============================
Writes traces/svamp_1000.jsonl: all 1,000 problems of SVAMP (700 train + 300 test) in the request format of the GSM8K traces,
with the same instruction. SVAMP was never used while this repository was developed, so it serves as a second, independent
set for answer accuracy.

    python traces/build_svamp.py --train <path to train.json> --test <path to test.json>

Source: ChilleD/SVAMP on the Hugging Face Hub (Patel et al., NAACL 2021), MIT licence. Each problem is a short story (`Body`)
and a question; the reference answer is one number.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following math problem step by step. Write the final answer as a single number on the last line, in the form "
          "'Answer: <number>'.\n\n")


def gold(v) -> str:
    f = float(v)
    return str(int(f)) if f == int(f) else repr(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--out", default=str(HERE / "svamp_1000.jsonl"))
    a = p.parse_args()
    rows = json.load(open(a.test)) + json.load(open(a.train))
    if len({r["ID"] for r in rows}) != len(rows):
        raise SystemExit("problem ids are not unique")
    rng, clock, out = random.Random(2), 0.0, []
    for r in rows:
        clock += rng.expovariate(1.5)
        body = r["Body"].strip()
        text = body + ("" if body.endswith((".", "?", "!")) else ".") + " " + r["Question"].strip()
        out.append({"id": f"svamp-{r['ID']}", "messages": [{"role": "user", "content": PROMPT + text}], "gold": gold(r["Answer"]),
                    "arrival_s": round(clock, 6), "max_tokens": 512, "ignore_eos": False})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} problems written to {a.out}")


if __name__ == "__main__":
    main()
