"""
Writes traces/mgsm_2750.jsonl: the 250 test problems of MGSM in each of its 11 languages (Bengali, German, English, Spanish,
French, Japanese, Russian, Swahili, Telugu, Thai, Chinese) in the request format of the GSM8K traces. MGSM is 250 problems of
the GSM8K test split, translated by people, so the language of the problem is the only thing that changes from one language to
the next. It was never used while this repository was developed.

The instruction is the one of the GSM8K traces plus one sentence that asks for the steps in the problem's language: the output
head scores the text a model writes, so a set that is to test other languages has to make the model write in them. The final
line keeps the form 'Answer: <number>', which is what tpc/e2e/score.py reads. The English problems are in the file as a control
under the same instruction. They are GSM8K test problems: some are in traces/gsm8k_200.jsonl, which the calibrated 4-bit head
was fitted on (tpc/bench/int4_gptq.py).

Order: problem 0 in all languages, then problem 1, and so on, so that any prefix of the file is balanced over languages.

The committed file can be rebuilt without touching it. pyarrow is not in requirements.lock, hence the throw-away environment;
the revision is the one the file was built from on 2027-01-01:

    hf download juletxara/mgsm --repo-type dataset --local-dir <dir> --revision b2f13d426afe
    uv run --no-project --with pyarrow python traces/build_mgsm.py --dir <dir> --out /tmp/mgsm_2750.jsonl
    cmp /tmp/mgsm_2750.jsonl traces/mgsm_2750.jsonl

Source: juletxara/mgsm on the Hugging Face Hub (Shi et al., "Language Models are Multilingual Chain-of-Thought Reasoners",
ICLR 2023), CC BY-SA 4.0.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
PROMPT = ("Solve the following math problem step by step. Explain your steps in the same language as the problem. Write the final "
          "answer as a single number on the last line, in the form 'Answer: <number>'.\n\n")


def main() -> None:
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="a download of juletxara/mgsm: one folder per language with test-00000-of-00001.parquet")
    p.add_argument("--out", default=str(HERE / "mgsm_2750.jsonl"))
    a = p.parse_args()
    rows = {lang: pq.read_table(Path(a.dir) / lang / "test-00000-of-00001.parquet").to_pylist() for lang in LANGS}
    n = len(rows["en"])
    for lang in LANGS:
        if len(rows[lang]) != n or any(r["answer_number"] != e["answer_number"] for r, e in zip(rows[lang], rows["en"])):
            raise SystemExit(f"{lang}: not the same {n} problems with the same answers as the English set")
    rng, clock, out = random.Random(3), 0.0, []
    for i in range(n):
        for lang in LANGS:
            clock += rng.expovariate(1.5)
            r = rows[lang][i]
            out.append({"id": f"mgsm-{lang}-{i:03d}", "lang": lang, "messages": [{"role": "user", "content": PROMPT + r["question"].strip()}],
                        "gold": str(int(r["answer_number"])), "arrival_s": round(clock, 6), "max_tokens": 512, "ignore_eos": False})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} requests ({n} problems in {len(LANGS)} languages) written to {a.out}")


if __name__ == "__main__":
    main()
