"""
Scores a model's answer to a word problem (GSM8K, SVAMP) against the reference number of the trace, and compares two runs on
the same questions. Imported by tpc/e2e/run.py.

The requests ask for a last line of the form 'Answer: <number>'. The scored answer is the first number after the last
'Answer' or 'answer' in the text. A text without one has no answer and counts as wrong: nothing is guessed from other numbers.

  answer(text)            the number as a float, or None
  correct(text, gold)     True when the answer equals the reference number
  flips(wrong_a, wrong_b) questions only A got wrong, questions only B got wrong, and an exact two-sided sign test on them
"""
from __future__ import annotations

import math
import re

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
