"""
Scores a model's answer against the reference of the trace, and compares two runs on the same requests. Imported by
tpc/e2e/run.py. A trace item names its metric in `metric`; without one it is "number".

  number   a word problem (GSM8K, SVAMP, MGSM): right or wrong, see below
  qa       a short answer copied from a passage (XQuAD): exact match and token F1 after SQuAD's normalisation (lower case,
           punctuation removed, spaces collapsed) without its English articles, so that it fits any language that separates
           words with spaces. The score is the F1, `correct` the exact match
  chrf     a translation (FLORES): sentence chrF of sacrebleu against the one reference, 0 to 100. There is no right or wrong

The requests ask for a last line of the form 'Answer: <number>'. The scored answer is the first number after the last
'Answer' or 'answer' in the text. A text without one has no answer and counts as wrong: nothing is guessed from other numbers.

  answer(text)            the number as a float, or None
  correct(text, gold)     True when the answer equals the reference number
  flips(wrong_a, wrong_b) questions only A got wrong, questions only B got wrong, and an exact two-sided sign test on them
  grade(metric, text, gold)   (score, correct or None) for any metric
  moves(scores_a, scores_b)   requests that score lower in B, requests that score higher in B, and the same sign test
"""
from __future__ import annotations

import math
import re
import unicodedata

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def answer(text: str) -> float | None:
    at = max(text.rfind("Answer"), text.rfind("answer"))
    if at < 0:
        return None
    m = NUMBER.search(text[at:].replace("$", "").replace("\u2212", "-"))
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def correct(text: str, gold: str) -> bool:
    a = answer(text)
    try:
        g = float(str(gold).replace(",", ""))
    except ValueError:
        return False
    return a is not None and math.isclose(a, g, rel_tol=1e-6, abs_tol=1e-6)


def sign_test(only_a: int, only_b: int) -> float:
    """Exact two-sided p-value that a fair coin gives a split at least this uneven (McNemar's exact test)."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def flips(wrong_a, wrong_b) -> tuple[int, int, float]:
    a, b = set(wrong_a), set(wrong_b)
    only_a, only_b = len(a - b), len(b - a)
    return only_a, only_b, sign_test(only_a, only_b)


def _words(text: str) -> list[str]:
    kept = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in unicodedata.normalize("NFKC", text).lower())
    return kept.split()


def qa(text: str, gold) -> tuple[float, bool]:
    """(token F1, exact match) against the reference, or against the best of several references."""
    best, exact, got = 0.0, False, _words(text)
    for g in (gold if isinstance(gold, (list, tuple)) else [gold]):
        ref = _words(str(g))
        exact |= got == ref
        left, same = list(ref), 0
        for t in got:
            if t in left:
                left.remove(t)
                same += 1
        if same:
            best = max(best, 2 * same / (len(got) + len(ref)))
    return (1.0 if exact else best), exact


_CHRF = None


def chrf(text: str, gold: str) -> float:
    """Sentence chrF (character n-grams up to 6, beta 2: sacrebleu's default), 0 to 100."""
    global _CHRF
    if _CHRF is None:
        from sacrebleu.metrics import CHRF

        _CHRF = CHRF()
    return float(_CHRF.sentence_score(text.strip(), [gold]).score)


def corpus_chrf(texts: list[str], golds: list[str]) -> float:
    """chrF over a whole set of translations: the figure a translation paper reports."""
    chrf("", "")
    return float(_CHRF.corpus_score([t.strip() for t in texts], [golds]).score)


def grade(metric: str, text: str, gold) -> tuple[float, bool | None]:
    """(score, correct). `correct` is None for a metric without right and wrong."""
    if metric == "number":
        ok = correct(text, gold)
        return float(ok), ok
    if metric == "qa":
        return qa(text, gold)
    if metric == "chrf":
        return chrf(text, gold), None
    raise ValueError(f"unknown metric {metric!r}: number, qa or chrf")


def moves(a: dict, b: dict, eps: float = 1e-9) -> tuple[int, int, float]:
    """a, b: request id -> score. Requests of both that score lower in b, that score higher in b, and the sign test on the two counts."""
    down = sum(b[i] < a[i] - eps for i in a if i in b)
    up = sum(b[i] > a[i] + eps for i in a if i in b)
    return down, up, sign_test(down, up)
