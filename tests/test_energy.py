"""The energy arithmetic and the reports that print it: no GPU, records written by the tests themselves."""
import json
from types import SimpleNamespace

import pytest

from tpc.bench import energy, faiss_cmp, power_check, turned


def write(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def e2e(arm, watts, wall, tokens, correct, **kw):
    return {"kind": "e2e", "series": "s1", "arm": arm, "verify": False, "valid": True, "ac_online_min": 1, "power_w_mean": watts, "wall_s": wall,
            "output_tokens": tokens, "tokens_per_s": tokens / wall, "correct": correct, "gpu_name": "gpu", "platform": "local", "model": "m",
            "requests": 8, "concurrency": 2, "trace": "t.jsonl", "serve_args": "", **kw}


def test_energy_is_watts_times_seconds_per_token_and_per_correct_answer(tmp_path, capsys):
    f = write(tmp_path / "e2e.jsonl", [e2e("stock", 100.0, 10.0, 1000, 50), e2e("two-pass", 100.0, 9.0, 1000, 50)])
    energy.report(SimpleNamespace(files=str(f), series=None))
    out = capsys.readouterr().out
    stock, two = (next(line for line in out.splitlines() if line.startswith(a)) for a in ("stock", "two-pass"))
    assert "1.0000" in stock and "20.00" in stock                       # 100 W * 10 s = 1000 J: 1 J per token, 20 J per correct answer
    assert "0.9000" in two and "18.00" in two and "-10.0%" in two


def test_energy_leaves_out_verify_runs_invalid_runs_and_runs_on_battery(tmp_path):
    recs = [e2e("stock", 100.0, 10.0, 1000, 50), e2e("two-pass", 100.0, 9.0, 1000, 50, verify=True), e2e("two-pass", 100.0, 9.0, 1000, 50, valid=False),
            e2e("two-pass", 100.0, 9.0, 1000, 50, ac_online_min=0), e2e("two-pass", None, 9.0, 1000, 50)]
    series, _ = energy.load([write(tmp_path / "e2e.jsonl", recs)])
    assert [r["arm"] for r in series["s1"]] == ["stock"]


def window(state, name, reads, sampled, counter):
    return {"run_id": "p1", "gpu_name": "gpu", "driver": "d", "window_s": 20.0, "state": state, "window": name, "counter_reads": reads,
            "sampled_w": sampled, "counter_w": counter}


@pytest.mark.parametrize("counter, verdict", [(100.5, 0), (103.0, 1)])
def test_meter_verdict_uses_only_the_windows_where_the_counter_was_read_twice(tmp_path, monkeypatch, capsys, counter, verdict):
    recs = [window("load", "two reads", 2, 100.0, counter), window("load", "counter at 10 Hz", 200, 100.0, 150.0), window("idle", "two reads", 2, 5.0, 9.0)]
    monkeypatch.setattr(power_check, "OUT", write(tmp_path / "p.jsonl", recs))
    assert power_check.report("p1") == verdict                         # the inflated 10 Hz window and the idle window do not decide it
    assert "reading it changes it" in capsys.readouterr().out


def kernel(impl, us, watts=None, **kw):
    r = {"run_id": "r1", "record": "kernel", "m": 1, "round": 0, "impl": impl, "us_per_call": us, "ac_online_min": 1, **kw}
    return {**r, "power_w_mean": watts} if watts is not None else r


def test_turned_report_prints_energy_and_still_reads_records_without_power(tmp_path, monkeypatch, capsys):
    head = {"run_id": "r1", "gpu_name": "gpu", "n": 16, "k": 256, "states": "s"}
    work = {**head, "record": "work", "impl": "two-pass", "bytes_ratio": 1.0, "blocks_mean_m1": 3.0, "gate": "PASS"}
    monkeypatch.setattr(turned, "OUT", write(tmp_path / "t.jsonl", [work, {**head, **kernel("bf16", 1000.0, 200.0)}, {**head, **kernel("two-pass", 250.0)}]))
    turned.report("r1")
    out = capsys.readouterr().out
    assert "200.00" in next(line for line in out.splitlines() if line.strip().startswith("bf16"))     # 1000 us * 200 W = 200 mJ
    assert "4.00x" in next(line for line in out.splitlines() if line.strip().startswith("two-pass"))


def test_faiss_report_compares_with_the_faster_faiss_and_says_when_a_run_was_on_battery(tmp_path, monkeypatch, capsys):
    ids = {"run_id": "r1", "record": "ids", "gpu_name": "gpu", "n": 16, "k": 256, "stored_dtype": "float32", "faiss": "1", "states": "s", "queries": 10,
           "pinned_below_best": 2, "score_loss_mean": 0.001, "score_loss_max": 0.002, "faiss-fp32_below_best": 0, "faiss-fp16_below_best": 0, "gate": "PASS"}
    recs = [ids, kernel("faiss-fp32", 400.0, 100.0), kernel("faiss-fp16", 200.0, 100.0), kernel("two-pass", 50.0, 100.0, ac_online_min=0)]
    monkeypatch.setattr(faiss_cmp, "OUT", write(tmp_path / "f.jsonl", recs))
    faiss_cmp.report("r1")
    out = capsys.readouterr().out
    assert "4.00x" in next(line for line in out.splitlines() if line.strip().startswith("two-pass"))  # against the 200 us of FP16 storage, not the 400 us of FP32
    assert "ON BATTERY" in out and "pinned scorer 2" in out
