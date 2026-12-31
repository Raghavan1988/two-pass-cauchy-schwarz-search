"""CPU checks around the end-to-end runs: answer scoring and the comparison of two runs, the run order, the plugin's head modes
and its acceptance rule, the verify gate on made-up run files, the power-source reading, the suite's step order, the Modal
image's pins, the calibrated INT4 copy and the format of the SVAMP trace."""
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


def test_draft_only_arms_leave_the_target_head_alone_and_are_never_gated():
    from tpc.e2e import run

    assert set(run.DRAFT_ONLY) == {"two-pass-draft", "marlin-int4-draft"} and not set(run.DRAFT_ONLY) & set(run.PINNED)
    assert run.draft_of('--speculative-config {"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3}') == "Qwen/Qwen3-0.6B"
    assert run.draft_of(None) is None and run.revision(None) is None and run.revision("no/such-model-here") is None


def test_model_revision_is_read_from_the_local_cache(tmp_path, monkeypatch):
    from tpc.e2e import run

    ref = tmp_path / "hub" / "models--a--b" / "refs"
    ref.mkdir(parents=True)
    (ref / "main").write_text("0123abc\n")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert run.revision("a/b") == "0123abc"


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


def test_report_wording_with_a_draft_model():
    """With draft tokens the head scores rejected positions too. The report says so instead of calling the row count a failed check."""
    from tpc.e2e.run import _covered

    r = {"run_id": "none", "requests": 10, "length_stops": 2, "stops_at_limit": 1, "max_tokens": 512, "output_tokens": 1000, "verify_rows": 1007}
    assert "plus one discarded step" in _covered(r, "verify_rows")
    assert "NOT the expected count" in _covered({**r, "verify_rows": 1100}, "verify_rows")
    said = _covered({**r, "verify_rows": 1100, "spec_steps": 40}, "verify_rows")
    assert "all 1100 verification positions" in said and "NOT" not in said
    assert "NOT the expected count" in _covered({**r, "verify_rows": 990, "spec_steps": 40}, "verify_rows")    # fewer positions than tokens


def test_replay_never_falls_through_to_a_serving_run(monkeypatch):
    import pytest

    from tpc.e2e import run as e2e_run

    monkeypatch.setattr(e2e_run, "run", lambda a: (_ for _ in ()).throw(AssertionError("replay started a serving run")))
    monkeypatch.setattr("sys.argv", ["run", "replay"])
    with pytest.raises(SystemExit) as stop:
        e2e_run.main()
    assert "replay needs" in str(stop.value)


def _verify_run(tmp_path, cases, differ, model="m/Tiny", arm="two-pass", weights=True):
    """A small head, a states file for it, and the files a verify run leaves behind. `cases` lists (ours, vllm) per saved token:
    0 is the pinned winner of the row, 1 its runner-up."""
    import json

    import torch

    from tpc.arith import Arith, native_dot, rank

    g = torch.Generator().manual_seed(0)
    w = torch.randn(300, 64, generator=g).to(torch.bfloat16)
    x = torch.randn(4, 64, generator=g).to(torch.bfloat16)
    ar = Arith.for_dtype(w.dtype)
    order = [rank(ar.round(native_dot(x[i][None], w, ar)[0]).float(), 2).tolist() for i in range(4)]     # pinned winner and runner-up per row
    raw = tmp_path / "raw"
    raw.mkdir()
    saved = [{"m": 4, "row": i, "x": x, "ours": order[i][pick[0]], "ref": order[i][pick[1]], "ref_logits": (1.0, 1.0)} for i, pick in enumerate(cases)]
    if saved:
        torch.save(saved, raw / "mismatches.pt")
    from tpc.head.kernel import fingerprint

    (raw / "head_stats.json").write_text(json.dumps({"verify_mismatches": differ, "kernel_verify_mismatches": 0, "weights_fingerprint": fingerprint(w)}))
    cache = tmp_path / "states.pt"
    if weights:
        torch.save({"w": w, "src": f"{model}, test"}, cache)
    rec = {"run_id": "e2e-two-pass-verify-test", "arm": arm, "model": "m/Tiny", "verify": True, "valid": True, "verify_rows": 1000,
           "head_rows": 1000, "verify_mismatches": differ, "kernel_verify_rows": 1000, "kernel_verify_mismatches": 0}
    return rec, cache, raw, tmp_path / "gates.jsonl"


def test_gate_is_not_run_without_comparisons_or_counters(tmp_path, capsys):
    """A record that says "valid verify run" with zero compared rows and an empty raw directory once passed (audit of 2026-12-30)."""
    r = {"run_id": "x", "arm": "two-pass", "model": "m", "verify": True, "valid": True, "output_tokens": 100, "head_rows": 100,
         "verify_rows": 0, "verify_mismatches": 0}
    assert run.gate(r, raw=tmp_path, out=tmp_path / "g.jsonl")["gate"] == "NOT RUN"
    rec, cache, raw, out = _verify_run(tmp_path, [], differ=0)
    assert run.gate({**rec, "verify_rows": 999}, cache, raw, out)["gate"] == "NOT RUN"            # one head row was not compared
    (raw / "head_stats.json").unlink()
    assert run.gate(rec, cache, raw, out)["gate"] == "NOT RUN"                                    # the plugin's counters are gone
    assert "GATE PASS" not in capsys.readouterr().out


def test_gate_fails_when_pruning_changed_the_kernels_token(tmp_path, capsys):
    rec, cache, raw, out = _verify_run(tmp_path, [], differ=0)
    g = run.gate({**rec, "kernel_verify_mismatches": 1}, cache, raw, out)
    assert g["gate"] == "FAIL" and "pruning changed" in g["why"]
    assert run.gate({**rec, "draft_kernel_mismatches": 2}, cache, raw, out)["gate"] == "FAIL"     # the draft model's head counts too
    assert run.gate({**rec, "kernel_verify_rows": 900}, cache, raw, out)["gate"] == "NOT RUN"     # not every row went through the full kernel
    assert run.gate(rec, cache, raw, out)["gate"] == "PASS"
    assert "0 of 1000 rows" in capsys.readouterr().out


def test_gate_fails_on_head_weights_that_are_not_the_served_ones(tmp_path, capsys):
    import torch

    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1)], differ=1)
    d = torch.load(cache)
    d["w"][7, 3] += 0.5                                              # same model name, other numbers
    torch.save(d, cache)
    g = run.gate(rec, cache, raw, out)                                # the tree replay is refused, and the full kernel's verdict stands
    assert g["gate"] == "PASS" and g["tree_differ"] is None and "not the ones the server scored with" in g["why"]
    g = run.gate(_before_check_c(rec), cache, raw, out)               # a record of before: the replay decided, so no verdict from other weights
    assert g["gate"] == "FAIL" and "not the ones the server scored with" in g["why"]


def test_series_gate_and_the_report_after_a_failed_gate(tmp_path, monkeypatch, capsys):
    import json

    base = {"series": "s", "kind": "e2e", "valid": True, "gpu_name": "g", "platform": "p", "model": "m", "vllm": "0", "requests": 1, "mode": "closed",
            "concurrency": 1, "max_tokens": 8, "ttft_ms_p50": 1.0, "ttft_ms_p95": 1.0, "tpot_ms_p95": 1.0, "step_ms_median": 1.0, "tokens_per_s": 1.0,
            "kv_cache_tokens": 1, "answers": {}, "head_rows": None, "two_pass_steps": 1, "fallback_steps": 0, "clock_locked_mhz": None}
    rows = [{**base, "run_id": "a", "arm": "stock", "verify": False, "round": 0, "tpot_ms_p50": 2.0},
            {**base, "run_id": "b", "arm": "two-pass", "verify": False, "round": 0, "tpot_ms_p50": 1.0},
            {**base, "run_id": "v", "arm": "two-pass", "verify": True, "round": -1, "tpot_ms_p50": 1.0, "verify_rows": None, "verify_mismatches": 0}]
    gate = lambda verdict: {"v": {"run_id": "g1", "kind": "e2e_verify_gate", "source_run": "v", "gate": verdict, "why": ""}}     # noqa: E731
    assert run.series_gate(rows, gate("PASS"))[0] == "PASS" and run.series_gate(rows, gate("FAIL"))[0] == "FAIL"
    assert run.series_gate(rows, {})[0] == "NONE" and run.series_gate(rows[:2], gate("PASS"))[0] == "NONE"      # no verify run: not gated
    out, gates = tmp_path / "e2e.jsonl", tmp_path / "gates.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(run, "OUT", out)
    monkeypatch.setattr(run, "GATES", gates)
    for verdict, shown in (("FAIL", False), ("PASS", True)):
        gates.write_text(json.dumps(gate(verdict)["v"]) + "\n")
        run.report("s")
        said = capsys.readouterr().out
        assert ("TPOT p50 -50.0%" in said) is shown and (("not compared, the gate of this series failed" in said) is not shown)
    gates.write_text("")
    run.report("s")
    assert "NO PASSING GATE IN THIS SERIES" in capsys.readouterr().out


def test_step_statistic_keeps_the_measured_window_only(tmp_path):
    import json

    p = tmp_path / "steps.jsonl"
    p.write_text("".join(json.dumps({"n": 8, "tokens": 8, "t": float(t), "period_ms": 10.0 + t, "after_flush": False}) + "\n" for t in range(10)))
    assert len(run.decode_steps(p, 8)) == 9 and run.decode_steps(p, 8, (4.0, 7.0)) == [15.0, 16.0, 17.0]


def _before_check_c(rec):
    """The record as a verify run made before the full-kernel comparison existed left it: the tree replay decides such a run."""
    return {k: v for k, v in rec.items() if k not in ("kernel_verify_rows", "kernel_verify_mismatches", "draft_kernel_mismatches")}


def test_the_full_kernel_comparison_decides_and_the_tree_replay_is_a_count(tmp_path, capsys):
    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1), (1, 0)], differ=2)        # second case: ours is not the tree scorer's token
    g = run.gate(rec, cache, raw, out)
    assert g["gate"] == "PASS" and g["decided_by"] == "full kernel" and g["equal_pinned"] == 1 and g["tree_differ"] == 1
    said = capsys.readouterr().out
    assert "pruning changed the kernel's token in 0 of" in said and "1 of 2 replayed cases" in said
    for missing in ({"weights": False}, {"model": "m/Other"}):                       # no weights for the replay: the count is not made, the verdict stands
        sub = tmp_path / next(iter(missing))
        sub.mkdir()
        rec, cache, raw, out = _verify_run(sub, [(0, 1)], differ=1, **missing)
        g = run.gate(rec, cache, raw, out)
        assert g["gate"] == "PASS" and g["tree_differ"] is None
        assert "the tree replay of them was not made" in capsys.readouterr().out


def test_gate_passes_when_every_differing_token_is_the_pinned_scorers(tmp_path, capsys):
    import json

    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1), (0, 1)], differ=2)        # ours is the pinned winner, vLLM took the runner-up
    g = run.gate(rec, cache, raw, out)
    assert g["gate"] == "PASS" and g["equal_pinned"] == g["cases_replayed"] == 2 and g["covered"]
    said = capsys.readouterr().out
    assert "2 of 1000 compared tokens differ" in said and "GATE PASS" in said        # check A is still reported as a number
    kinds = [json.loads(x)["kind"] for x in out.read_text().splitlines()]
    assert kinds == ["e2e_mismatch_replay", "e2e_mismatch_replay", "e2e_verify_gate"]


def test_gate_fails_when_a_differing_token_is_not_the_pinned_scorers(tmp_path, capsys):
    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1), (1, 0)], differ=2)        # second case: ours is the runner-up
    g = run.gate(_before_check_c(rec), cache, raw, out)
    assert g["gate"] == "FAIL" and g["equal_pinned"] == 1 and g["decided_by"] == "tree replay"
    assert "GATE FAIL" in capsys.readouterr().out


def test_gate_fails_when_more_tokens_differ_than_cases_were_saved(tmp_path, capsys):
    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1), (0, 1)], differ=3)        # both saved cases are fine, one was not saved
    g = run.gate(_before_check_c(rec), cache, raw, out)
    assert g["gate"] == "FAIL" and not g["covered"] and g["equal_pinned"] == 2
    said = capsys.readouterr().out
    assert "NOT FULLY COVERED" in said and "GATE PASS" not in said


def test_gate_without_head_weights_is_not_a_pass(tmp_path, capsys):
    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1)], differ=1, weights=False)
    assert run.gate(_before_check_c(rec), cache, raw, out)["gate"] == "NOT RUN"
    said = capsys.readouterr().out
    assert "GATE NOT RUN" in said and "does not exist" in said and "GATE PASS" not in said


def test_gate_refuses_the_head_weights_of_another_model(tmp_path, capsys):
    rec, cache, raw, out = _verify_run(tmp_path, [(0, 1)], differ=1, model="m/Other")
    assert run.gate(_before_check_c(rec), cache, raw, out)["gate"] == "NOT RUN"
    assert "GATE PASS" not in capsys.readouterr().out


def test_gate_passes_a_run_without_any_differing_token_and_needs_no_weights(tmp_path):
    rec, cache, raw, out = _verify_run(tmp_path, [], differ=0, weights=False)
    assert run.gate(rec, cache, raw, out)["gate"] == "PASS"


def test_approximate_arms_are_never_gated_on_the_pinned_scorer(tmp_path, capsys):
    assert "marlin-int4" not in run.PINNED and "two-pass" in run.PINNED
    rec, cache, raw, out = _verify_run(tmp_path, [], differ=4646, arm="marlin-int4")
    assert run.gate(rec, cache, raw, out)["gate"] == "NOT RUN"
    said = capsys.readouterr().out
    assert "GATE PASS" not in said and "GATE FAIL" not in said


def test_power_source_is_read_from_the_mains_supply(tmp_path):
    from tpc.bench.common import Monitor, ac_online

    assert ac_online(tmp_path / "none") is None                      # a machine without the directory: unknown, not "on mains"
    for name, kind, online in (("AC0", "Mains", "0"), ("BAT0", "Battery", None)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "type").write_text(kind + "\n")
        if online is not None:
            (tmp_path / name / "online").write_text(online + "\n")
    assert ac_online(tmp_path) == 0
    (tmp_path / "AC0" / "online").write_text("1\n")
    assert ac_online(tmp_path) == 1
    mon = Monitor()
    mon.rows = [{"t": 1.0, "ac_online": 1}, {"t": 2.0, "ac_online": 0}, {"t": 3.0, "ac_online": 1}]
    assert mon.summary()["ac_online_min"] == 0 and mon.summary()["on_battery_samples"] == 1
    assert mon.summary(2.5, 4.0)["ac_online_min"] == 1


def test_suite_holds_back_every_step_that_rests_on_a_failed_gate():
    from tpc.bench.suite import NEEDS, blocked, steps

    names = [n for n, _ in steps("smoke", "Qwen/Qwen3-0.6B", True)]
    assert set(NEEDS) <= set(names) and all(set(v) <= set(names) for v in NEEDS.values())
    assert all(names.index(need) < names.index(n) for n, v in NEEDS.items() for need in v)      # a gate always comes before what rests on it

    def outcome(failing):
        bad, ran = {}, []
        for n in names:
            if blocked(n, bad):
                bad[n] = "did not run"
            elif n in failing:
                bad[n] = "failed"
            else:
                ran.append(n)
        return ran

    assert outcome(set()) == names
    ran = outcome({"head_adversarial"})                               # the case of suite-20261228-211429-389620
    assert not {"head_bench", "spec", "e2e"} & set(ran) and {"head_check", "head_bench_synthetic", "indexer", "retrieval"} <= set(ran)
    assert outcome({"tests"}) == []                                   # nothing is measured on code whose tests fail
    assert "retrieval" not in outcome({"head_check_synthetic"}) and "head_bench_synthetic" not in outcome({"head_check_synthetic"})


def test_modal_image_installs_the_lock_file_and_checks_it():
    import ast
    from importlib import metadata

    if not (Path(run.REPO) / "cloud" / "modal_app.py").exists():
        pytest.skip("cloud/ is not part of this checkout (the Modal image carries tpc/, tests/ and traces/ only)")
    src = (Path(run.REPO) / "cloud" / "modal_app.py").read_text()
    assert ".uv_pip_install(*locked())" in src and 'f"{REMOTE}/requirements.lock"' in src and "PINS" not in src      # no hand-written pin list
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("locked", "differences")
            or isinstance(n, ast.Assign) and n.targets[0].id in ("ROOT", "REMOTE", "OURS")
            or isinstance(n, ast.Import) and n.names[0].name == "pathlib"]
    ns = {"__file__": str(Path(run.REPO) / "cloud" / "modal_app.py")}
    exec(compile(ast.Module(keep, []), "modal_app", "exec"), ns)      # the two helpers without importing modal
    pins = ns["locked"]()
    lock = [x for x in (Path(run.REPO) / "requirements.lock").read_text().splitlines() if x and not x.startswith("#")]
    assert len(pins) == len(lock) - 1 and not any(p.startswith("modal==") for p in pins)
    assert {"torch==2.14.0", "vllm==0.35.0", "triton==3.8.0"} <= set(pins)
    assert ns["differences"]([f"pytest=={metadata.version('pytest')}"]) == []
    assert ns["differences"](["pytest==0.0.1", "no-such-package-tpc==1"])[1].endswith("installed missing")


def test_gptq_keeps_the_layout_and_changes_the_scores_less_than_rounding():
    import torch

    from tpc.bench.int4_gptq import GROUP, QMAX, QMIN, gptq, nearest, scales

    g = torch.Generator().manual_seed(4)
    mix = torch.randn(2 * GROUP, 2 * GROUP, generator=g) * torch.linspace(3, 0.05, 2 * GROUP)       # hidden states with a few strong directions
    x = (torch.randn(1500, 2 * GROUP, generator=g) @ mix).to(torch.bfloat16)
    fit, test = x[:1000], x[1000:].float()
    w = torch.randn(200, 2 * GROUP, generator=g).to(torch.bfloat16)
    s = scales(w)
    assert s.shape == (200, 2) and s.dtype == torch.bfloat16
    rtn, cal = nearest(w, s), gptq(w, s, fit)
    for q in (rtn, cal):
        assert q.shape == w.shape and bool((q == q.round()).all()) and int(q.min()) >= QMIN and int(q.max()) <= QMAX
    rep, ref = s.float().repeat_interleave(GROUP, 1), test @ w.float().T
    err = lambda q: float((test @ (q * rep).T - ref).square().mean())                              # noqa: E731
    assert err(cal) < 0.5 * err(rtn)                                 # on states it was not fitted on


def test_svamp_trace_has_the_request_format_of_the_gsm8k_traces():
    import json

    rows = [json.loads(x) for x in (Path(run.REPO) / "traces" / "svamp_1000.jsonl").read_text().splitlines()]
    ref = json.loads((Path(run.REPO) / "traces" / "gsm8k_heldout.jsonl").read_text().splitlines()[0])
    assert len(rows) == 1000 == len({r["id"] for r in rows}) and all(set(r) == set(ref) for r in rows)
    assert all(r["messages"][0]["content"].startswith(ref["messages"][0]["content"][:60]) and float(r["gold"]) >= 0 for r in rows)
    assert score.correct("so 3 + 4.\nAnswer: 7", rows[0]["gold"]) is (float(rows[0]["gold"]) == 7)


def _plugin():
    spec = importlib.util.spec_from_file_location("tpc_head_plugin_accept", Path(server.PLUGIN) / "tpc_head_plugin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _greedy_rule(tokens, cu, drafts, width):
    """vLLM 0.35.0's greedy verification, one request at a time (rejection_sampler_utils._rejection_kernel, read 2026-12-29)."""
    out, num = [[0] * width for _ in cu[:-1]], []
    for r, (a, b) in enumerate(zip(cu[:-1], cu[1:])):
        n = 0
        for i in range(b - a - 1):                                    # the draft tokens of this request
            out[r][i] = tokens[a + i]
            if tokens[a + i] != drafts[a + i + 1] or drafts[a + i + 1] < 0:
                break
            n += 1
        else:
            out[r][b - a - 1] = tokens[b - 1]                         # all accepted: the extra token
        num.append(n + 1)
    return out, num


def test_accept_is_vllms_greedy_rule_on_random_batches():
    import torch

    accept, g = _plugin().accept, torch.Generator().manual_seed(0)
    for _ in range(300):
        reqs, width = int(torch.randint(1, 9, (1,), generator=g)), int(torch.randint(1, 6, (1,), generator=g)) + 1
        rows = torch.randint(1, width + 1, (reqs,), generator=g)      # 0 to width-1 draft tokens and one more row
        cu = torch.cat([torch.zeros(1, dtype=torch.long), rows.cumsum(0)]).to(torch.int32)
        n = int(cu[-1])
        tokens = torch.randint(0, 3, (n,), generator=g)               # few values, so that draft tokens are often right
        drafts = torch.randint(-1, 3, (n,), generator=g).to(torch.int32)      # -1: a placeholder, never accepted
        sampled, num = accept(tokens, cu, drafts, width)
        want, want_num = _greedy_rule(tokens.tolist(), cu.tolist(), drafts.tolist(), width)
        assert num.tolist() == want_num
        for r, k in enumerate(want_num):
            assert sampled[r, :k].tolist() == want[r][:k]


def test_accept_keeps_all_drafts_then_adds_one_and_stops_at_the_first_wrong_one():
    import torch

    accept = _plugin().accept
    cu = torch.tensor([0, 4, 8, 9], dtype=torch.int32)                # 3 drafts, 3 drafts, none
    drafts = torch.tensor([9, 5, 6, 7, 9, 5, 6, 7, 9], dtype=torch.int32)      # row 0 of a request holds its last sampled token
    tokens = torch.tensor([5, 6, 7, 8, 5, 1, 7, 8, 3])
    sampled, num = accept(tokens, cu, drafts, 4)
    assert num.tolist() == [4, 2, 1]
    assert sampled[0].tolist() == [5, 6, 7, 8] and sampled[1, :2].tolist() == [5, 1] and sampled[2, 0].item() == 3


def test_gate_fails_when_the_acceptance_rule_disagrees_with_vllm(tmp_path, capsys):
    r = {"run_id": "x", "arm": "two-pass", "model": "m", "verify": True, "valid": True, "verify_rows": 10, "head_rows": 10, "verify_mismatches": 0,
         "spec_rows": 10, "spec_struct_mismatches": 1}
    (tmp_path / "head_stats.json").write_text("{}")
    g = run.gate(r, raw=tmp_path, out=tmp_path / "g.jsonl")
    assert g["gate"] == "FAIL" and "acceptance rule" in g["why"]
