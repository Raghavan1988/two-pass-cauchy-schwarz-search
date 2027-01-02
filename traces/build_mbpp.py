"""
Writes traces/mbpp_257.jsonl: the 257 test problems of the sanitized MBPP set in the request format of the GSM8K traces. The
model writes Python, so the output head scores code. It was never used while this repository was developed.

The requests carry no reference answer. Scoring them would mean running code a model wrote, which this repository does not do:
the trace is for captured hidden states (tpc/bench/states.py --trace) and the token counts made on them
(tpc/bench/head_sets.py), not for an accuracy comparison.

The committed file can be rebuilt without touching it. pyarrow is not in requirements.lock, hence the throw-away environment;
the revision is the one the file was built from on 2027-01-01:

    hf download google-research-datasets/mbpp --repo-type dataset --local-dir <dir> --revision 4bb6404fdc6c
    uv run --no-project --with pyarrow python traces/build_mbpp.py --dir <dir> --out /tmp/mbpp_257.jsonl
    cmp /tmp/mbpp_257.jsonl traces/mbpp_257.jsonl

Source: google-research-datasets/mbpp on the Hugging Face Hub (Austin et al., "Program Synthesis with Large Language Models",
2021), CC BY 4.0.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = "{task}\n\nYour code should pass this test:\n{test}\n\nReply with the code in one Python code block."


def main() -> None:
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="a download of google-research-datasets/mbpp: sanitized/test-00000-of-00001.parquet")
    p.add_argument("--out", default=str(HERE / "mbpp_257.jsonl"))
    a = p.parse_args()
    rows = pq.read_table(Path(a.dir) / "sanitized" / "test-00000-of-00001.parquet").to_pylist()
    rng, clock, out = random.Random(6), 0.0, []
    for r in rows:
        clock += rng.expovariate(1.5)
        out.append({"id": f"mbpp-py-{int(r['task_id']):04d}", "lang": "py",
                    "messages": [{"role": "user", "content": PROMPT.format(task=r["prompt"].strip(), test=r["test_list"][0].strip())}],
                    "arrival_s": round(clock, 6), "max_tokens": 512, "ignore_eos": False})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} requests written to {a.out}")


if __name__ == "__main__":
    main()
