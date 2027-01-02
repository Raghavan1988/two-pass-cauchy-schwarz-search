"""
Writes traces/xquad_3570.jsonl: the 1,190 questions of XQuAD in Arabic, Hindi and Vietnamese in the request format of the GSM8K
traces. XQuAD is 240 paragraphs and 1,190 questions of SQuAD v1.1, translated by people, so the three languages ask the same
questions about the same passages. It was never used while this repository was developed.

The model is asked for a short phrase copied from the passage, in the passage's language: the output head then scores text in
Arabic and Devanagari script and in Vietnamese. The answer is scored by exact match and token F1 after SQuAD's normalisation
without its English articles (tpc/e2e/score.py, metric "qa"). These three languages separate words with spaces, which token F1
needs; Thai and Chinese do not, and MGSM already covers them.

Order: question 0 in all languages, then question 1, and so on, so that any prefix of the file is balanced over languages.

The committed file can be rebuilt without touching it. pyarrow is not in requirements.lock, hence the throw-away environment;
the revision is the one the file was built from on 2027-01-01:

    hf download google/xquad --repo-type dataset --local-dir <dir> --revision 51adfef1c128
    uv run --no-project --with pyarrow python traces/build_xquad.py --dir <dir> --out /tmp/xquad_3570.jsonl
    cmp /tmp/xquad_3570.jsonl traces/xquad_3570.jsonl

Source: google/xquad on the Hugging Face Hub (Artetxe, Ruder and Yogatama, "On the Cross-lingual Transferability of Monolingual
Representations", ACL 2020), CC BY-SA 4.0.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ("ar", "hi", "vi")
PROMPT = ("Answer the question with a short phrase copied from the passage, in the language of the passage. Reply with the answer "
          "only.\n\nPassage: {context}\n\nQuestion: {question}")


def main() -> None:
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="a download of google/xquad: one folder xquad.<language> with validation-00000-of-00001.parquet")
    p.add_argument("--out", default=str(HERE / "xquad_3570.jsonl"))
    a = p.parse_args()
    rows = {lang: pq.read_table(Path(a.dir) / f"xquad.{lang}" / "validation-00000-of-00001.parquet").to_pylist() for lang in LANGS}
    n = len(rows[LANGS[0]])
    for lang in LANGS:
        if len(rows[lang]) != n or any(r["id"] != e["id"] for r, e in zip(rows[lang], rows[LANGS[0]])):
            raise SystemExit(f"{lang}: not the same {n} questions in the same order as {LANGS[0]}")
    rng, clock, out = random.Random(4), 0.0, []
    for i in range(n):
        for lang in LANGS:
            clock += rng.expovariate(1.5)
            r = rows[lang][i]
            gold = [t.strip() for t in r["answers"]["text"]]
            out.append({"id": f"xquad-{lang}-{i:04d}", "lang": lang, "metric": "qa",
                        "messages": [{"role": "user", "content": PROMPT.format(context=r["context"].strip(), question=r["question"].strip())}],
                        "gold": gold[0] if len(gold) == 1 else gold, "arrival_s": round(clock, 6), "max_tokens": 64, "ignore_eos": False})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} requests ({n} questions in {len(LANGS)} languages) written to {a.out}")


if __name__ == "__main__":
    main()
