"""Scoring of answers, the comparison of two runs, the rotation of the run order, and the head switch of the vLLM plugin."""
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from tpc.bench.common import order
from tpc.e2e import run, score, server

CASES = [("... so 18.\nAnswer: 18", "18", True), ("**Answer: $70,000**", "70000", True), ("Answer: 18.00 dollars", "18", True),
         ("The answer is 5. Answer: \\boxed{-3}", "-3", True), ("Answer: 12\nWait.\nAnswer: 13", "13", True), ("Answer: 25%", "25", True),
         ("Final answer: 1,234.5 km", "1234.5", True), ("Answer: 19", "18", False), ("Answer: 12\nWait.\nAnswer: 13", "12", False)]


@pytest.mark.parametrize("text,gold,want", CASES)
def test_answer_is_the_number_after_the_last_answer(text, gold, want):
    assert score.correct(text, gold) is want


def test_a_text_without_a_final_answer_is_wrong_not_guessed():
    assert score.answer("the total is 42 apples") is None
    assert not score.correct("the total is 42 apples", "42")
    assert not score.correct("Answer: none", "0")


def test_flips_and_the_sign_test():
    assert score.flips({1, 2, 3}, {3, 4})[:2] == (2, 1)
    assert score.sign_test(0, 0) == 1.0 and score.sign_test(3, 3) == 1.0
    assert score.sign_test(0, 5) == pytest.approx(2 / 32)
    assert score.sign_test(5, 0) == score.sign_test(0, 5)


@pytest.mark.parametrize("impls", [("a", "b"), ("a", "b", "c"), ("a", "b", "c", "d")])
def test_order_puts_every_implementation_in_every_position_equally_often(impls):
    rounds = [order(impls, r) for r in range(2 * len(impls))]
    assert all(sorted(o) == sorted(impls) for o in rounds)
    for pos in range(len(impls)):
        assert set(Counter(o[pos] for o in rounds).values()) == {2}


def test_every_arm_maps_to_a_head_mode_the_plugin_knows():
    spec = importlib.util.spec_from_file_location("tpc_head_plugin", Path(server.PLUGIN) / "tpc_head_plugin.py")
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    assert run.HEAD["stock"] is None
    assert {v for v in run.HEAD.values() if v} <= set(plugin.MODES)
    assert plugin.MODES[run.HEAD["two-pass"]] == "two-pass"


def test_server_environment_sets_the_head_mode():
    assert "TPC_HEAD" not in server.environment(None)
    assert server.environment(True)["TPC_HEAD"] == "1"
    assert server.environment("marlin-int4")["TPC_HEAD"] == "marlin-int4"


def test_plugin_refuses_an_unknown_head_mode(monkeypatch):
    spec = importlib.util.spec_from_file_location("tpc_head_plugin_x", Path(server.PLUGIN) / "tpc_head_plugin.py")
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    monkeypatch.setenv("TPC_HEAD", "marlin-int5")
    with pytest.raises(RuntimeError, match="not one of"):
        plugin.register()
    monkeypatch.setenv("TPC_HEAD", "0")
    assert plugin.register() is None


def test_row_count_rule_of_a_complete_run():
    """One row per generated token, plus one discarded step per request that stopped before its token limit."""
    from tpc.e2e.run import _complete, _early_stops

    r = {"run_id": "none", "requests": 10, "length_stops": 2, "stops_at_limit": 1, "max_tokens": 512, "output_tokens": 1000, "head_rows": 1007}
    assert _early_stops(r) == 7 and _complete(r, "head_rows")
    assert not _complete({**r, "head_rows": 1008}, "head_rows")
    assert _early_stops({**r, "stops_at_limit": None}) == 8          # an old record without its raw files: nothing known to subtract


def test_replay_never_falls_through_to_a_serving_run(monkeypatch):
    import pytest

    from tpc.e2e import run as e2e_run

    monkeypatch.setattr(e2e_run, "run", lambda a: (_ for _ in ()).throw(AssertionError("replay started a serving run")))
    monkeypatch.setattr("sys.argv", ["run", "replay"])
    with pytest.raises(SystemExit) as stop:
        e2e_run.main()
    assert "replay needs" in str(stop.value)
