"""
Writes traces/svamp_1000.jsonl: all 1,000 problems of SVAMP (its 300 test problems, then its 700 train problems) in the request
format of the GSM8K traces, with the same instruction. SVAMP was never used while this repository was developed, so it serves
as a second, independent set for answer accuracy.

The committed file can be rebuilt without touching it (the revision is the one it was checked against on 2026-12-30):

    hf download ChilleD/SVAMP train.json test.json --repo-type dataset --local-dir <dir> --revision 5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef
    python traces/build_svamp.py --train <dir>/train.json --test <dir>/test.json --out /tmp/svamp_1000.jsonl
    cmp /tmp/svamp_1000.jsonl traces/svamp_1000.jsonl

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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="train.json of ChilleD/SVAMP")
    p.add_argument("--test", required=True, help="test.json of ChilleD/SVAMP")
    p.add_argument("--out", default=str(HERE / "svamp_1000.jsonl"))
    a = p.parse_args()
    rows = json.loads(Path(a.test).read_text()) + json.loads(Path(a.train).read_text())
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
