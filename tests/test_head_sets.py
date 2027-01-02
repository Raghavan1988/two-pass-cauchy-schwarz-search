"""The studies of 2027-01-01: scoring of the new traces, the ladder counts (tpc/bench/head_ladder.py) and the per-language tally."""
import json
from pathlib import Path

import pytest
import torch

from tpc.bench import head_ladder, head_sets
from tpc.e2e import score
from tpc.linear import LinearIndex

TRACES = Path(__file__).resolve().parents[1] / "traces"


def test_qa_score():
    assert score.qa("308", "308") == (1.0, True)
    assert score.qa(" «308» ", "308") == (1.0, True)                      # punctuation and spaces are not part of an answer
    f1, exact = score.qa("308 points", "308")
    assert not exact and f1 == pytest.approx(2 / 3)
    assert score.qa("", "308") == (0.0, False)
    assert score.qa("b", ["a", "b"]) == (1.0, True)                       # the best of several references
    assert score.grade("qa", "पैंथर्स  डिफ़ेंस।", "पैंथर्स डिफ़ेंस") == (1.0, True)


def test_chrf_score_and_moves():
    same, none = score.grade("chrf", "guten Morgen", "guten Morgen"), score.grade("chrf", "", "guten Morgen")
    assert same[0] == pytest.approx(100.0) and same[1] is None and none == (0.0, None)
    assert 0 < score.chrf("guten Tag", "guten Morgen") < 100
    assert score.moves({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 0.5, "b": 2.0, "c": 4.0, "d": 9.0})[:2] == (1, 1)
    assert score.grade("number", "Answer: 18", "18") == (1.0, True)
    with pytest.raises(ValueError):
        score.grade("bleu", "a", "a")


@pytest.mark.parametrize("name, n, langs, metric", [("mgsm_2750", 2750, 11, None), ("xquad_3570", 3570, 3, "qa"), ("flores_4048", 4048, 4, "chrf"),
                                                    ("mbpp_257", 257, 1, None)])
def test_new_traces(name, n, langs, metric):
    rows = [json.loads(x) for x in (TRACES / f"{name}.jsonl").read_text().splitlines()]
    assert len(rows) == n and len({r["id"] for r in rows}) == n
    assert len({r["lang"] for r in rows}) == langs and {r.get("metric") for r in rows} == {metric}
    assert {r["lang"] for r in rows[:langs]} == {r["lang"] for r in rows}         # any prefix is balanced over languages
    assert all(r["id"].split("-")[1] == r["lang"] for r in rows)                 # head_sets reads the language from the id
    if name != "mbpp_257":
        assert all(r["gold"] for r in rows)


def test_languages_of_a_capture():
    d = {"seq": torch.tensor([0, 0, 1, 2]), "ids": ["mgsm-bn-000", "mgsm-de-000", "gsm8k-0003"]}
    assert head_sets.languages(d) == ["bn", "bn", "de", ""]
    assert head_sets.languages({"seq": torch.tensor([0, 1])}) == ["", ""]     # a capture made before ids were stored


@pytest.mark.parametrize("k", [1, 5])
def test_ladder_never_loses_a_winner(k):
    g = torch.Generator().manual_seed(k)
    w = (torch.randn(512, 256, generator=g) * 0.05).to(torch.bfloat16)
    x = (w[torch.randint(0, 512, (24,), generator=g)].float() * 6 + torch.randn(24, 256, generator=g)).to(torch.bfloat16)
    x[3] = x[2]                                                          # two equal rows, and below a head row stored twice: ties
    w[7] = w[6]
    idx = {b: LinearIndex(w, bits=b, group=128) for b in (4, 5, 6, 8)}
    r = head_ladder.levels(idx, x, k)
    c = r["counts"]
    assert bool(r["ok"].all()) and not bool(r["lost"].any())
    assert bool((c["ladder4"] <= c["now"]).all()) and bool((c["ladder8"] <= c["ladder6"]).all()) and bool((c["ladder6"] <= c["ladder5"]).all())
    assert bool((c["ladder8"] >= k).all()) and bool((c["ladder8_blocks"] >= 1).all())
    ref = idx[4].reference(x, k)
    for m in range(len(x)):                                              # a certified row names exactly the reference's set
        if c["certified8"][m]:
            lo, hi, _, _ = idx[8].bounds(x[m:m + 1])
            assert set((~(hi[0] < lo[0].topk(k).values[-1])).nonzero()[:, 0].tolist()) >= set(ref[m].tolist())


def test_blocks_of():
    alive = torch.zeros(2, 40, dtype=torch.bool)
    alive[0, [0, 1, 17]] = True
    alive[1, 39] = True
    assert head_ladder.blocks_of(alive).tolist() == [2, 1]
