"""
Writes traces/flores_4048.jsonl: the 1,012 English sentences of the FLORES-200 devtest split, each to be translated into Hindi,
Arabic, Chinese and German, in the request format of the GSM8K traces. The model writes text in Devanagari, Arabic and Chinese
script and in German, which is what the output head then scores. It was never used while this repository was developed.

A translation is scored with chrF against the one reference of FLORES (tpc/e2e/score.py, metric "chrf"): a continuous score of
character n-grams, which works without a word segmenter for Chinese and shows small damage that an exact-match score would hide.

Order: sentence 0 into all four languages, then sentence 1, and so on, so that any prefix of the file is balanced.

The committed file can be rebuilt without touching it. pyarrow is not in requirements.lock, hence the throw-away environment.
The official copies of FLORES on the Hugging Face Hub need an approval, so the file was built from an open copy of the same
data; the revision is the one used on 2027-01-01:

    hf download crystina-z/flores200 --repo-type dataset --local-dir <dir> --revision 7ee5f5b049dd
    uv run --no-project --with pyarrow python traces/build_flores.py --dir <dir> --out /tmp/flores_4048.jsonl
    cmp /tmp/flores_4048.jsonl traces/flores_4048.jsonl

Source: FLORES-200 (NLLB Team, "No Language Left Behind", 2022; Goyal et al., TACL 2022), CC BY-SA 4.0, as copied in
crystina-z/flores200 on the Hugging Face Hub.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = (("hi", "hin_Deva", "Hindi"), ("ar", "arb_Arab", "Arabic"), ("zh", "zho_Hans", "Chinese (Simplified)"), ("de", "deu_Latn", "German"))
PROMPT = "Translate the following English sentence into {name}. Reply with the translation only.\n\n{text}"


def main() -> None:
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="a download of crystina-z/flores200: all/devtest-*.parquet")
    p.add_argument("--out", default=str(HERE / "flores_4048.jsonl"))
    a = p.parse_args()
    files = sorted((Path(a.dir) / "all").glob("devtest-*.parquet"))
    if len(files) != 1:
        raise SystemExit(f"expected one all/devtest-*.parquet in {a.dir}, found {len(files)}")
    rows = pq.read_table(files[0], columns=["id", "sentence_eng_Latn"] + [f"sentence_{c}" for _, c, _ in TARGETS]).to_pylist()
    rng, clock, out = random.Random(5), 0.0, []
    for i, r in enumerate(rows):
        for lang, code, name in TARGETS:
            clock += rng.expovariate(1.5)
            out.append({"id": f"flores-{lang}-{i:04d}", "lang": lang, "metric": "chrf",
                        "messages": [{"role": "user", "content": PROMPT.format(name=name, text=r["sentence_eng_Latn"].strip())}],
                        "gold": r[f"sentence_{code}"].strip(), "arrival_s": round(clock, 6), "max_tokens": 256, "ignore_eos": False})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} requests ({len(rows)} sentences into {len(TARGETS)} languages) written to {a.out}")


if __name__ == "__main__":
    main()
