"""CPU checks of the work study on captured indexer tensors (tpc/bench/indexer_turned.py), on a made-up capture directory."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from tpc.bench import indexer_turned as study
from tpc.indexer import native_keys, synthetic
from tpc.indexer.reference import Preset

SMALL = Preset("qsa-bf16-small", heads=4, dim=64, topk=16, key_format="bf16", signed=False, unit="block")


def capture(root, docs=("docA", "docB", "docC"), layers=(3, 7), n=400, m=10, gate=True):
    """A directory like the one tpc/bench/indexer_capture.py writes, from synthetic tensors scored as the model scores them."""
    files = []
    for di, doc in enumerate(docs):
        for layer in layers:
            raw, q, w = synthetic(SMALL, n, m + 60, seed=10 * di + layer, structure=0.6, topics=8)
            keys = native_keys(raw, "bf16")[0].to(torch.bfloat16)
            q = q.to(torch.bfloat16)
            nb = torch.linspace(64, n, m).long()
            valid = torch.arange(n)[None, :] < nb[:, None]
            scores = (torch.relu(torch.einsum("mhd,nd->mhn", q[:m].float(), keys.float())).sum(1) / math.sqrt(64)).masked_fill(~valid, float("-inf"))
            name = f"cap_{doc}_L{layer}.pt"
            torch.save({"q": q[:m], "w": torch.ones(m, 4), "keys": keys, "valid": valid, "topk": 16, "model_blocks": scores.topk(16, dim=1).indices,
                        "model_scores": scores, "positions": nb * 4 - 1, "q_fit": q[m:], "fit_positions": torch.arange(60), "score_divisor": 8.0,
                        "native_bytes_per_dim": 2.0, "layer": layer, "name": name}, root / name)
            files.append({"file": name, "doc": doc, "domain": "made up", "layer": layer, "tokens": n * 4, "rows": m, "fit_rows": 60, "blocks": n,
                          "dtype": "torch.bfloat16", "gate": {"pass": gate}})
    (root / "captures.json").write_text(json.dumps({"model": "made-up", "data": "random model", "files": files}))


def args(root, **kw):
    base = dict(captures=str(root), rows=96, layers="", plain="4:32,6:32,6:32:16", axes="identity,sorted,queries,keys,product", groups="16", avg="3,5",
                floors="0,3", fit="other,same", configs="joint+rescore,joint+certified", screen_rows=4, device="cpu", verbose=True)
    return SimpleNamespace(**{**base, **kw})


def test_the_study_records_every_reading_and_passes_its_gate(tmp_path, monkeypatch, capsys):
    capture(tmp_path)
    out = tmp_path / "indexer_turned.jsonl"
    monkeypatch.setattr(study, "OUT", out)
    assert study.run(args(tmp_path)) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    work = [r for r in rows if r["record"] == "work"]
    assert {r["record"] for r in rows} == {"capture", "spectrum", "work"}
    assert {r["doc"] for r in work} == {"docB", "docC"} and all(r["fit_doc"] == "docA" for r in rows)      # the fit document is never searched
    assert all(r["gate"] == "PASS" and r["exact_rows"] == r["rows"] == 10 for r in work)
    assert {r["family"] for r in work} == {"plain", "turned"} and {r["fit"] for r in work if r["family"] == "turned"} == {"other", "same"}
    assert {r["bound_group"] for r in work if r["family"] == "plain"} == {16, 32}
    for r in work:
        assert len(r["visible"]) == len(r["native"]) == 10 and all(0 <= e <= v for v, e in zip(r["visible"], r["native"]))
        bytes_ = sum(v * r["row_bytes"] + r["extra_bytes"] + e * 128 for v, e in zip(r["visible"], r["native"]))
        assert r["traffic_total"] == pytest.approx(bytes_ / sum(v * 128 for v in r["visible"]))
        if r["family"] == "turned":
            assert r["extra_bytes"] == {"identity": 0, "sorted": 2 * 64}.get(r["axes"], 4 * 64 * 64)
            assert sum(r["bits"]) <= r["avg"] * len(r["bits"]) and all(b >= r["floor"] for b in r["bits"])
    cap = [r for r in rows if r["record"] == "capture"]
    assert len(cap) == 4 and all(r["rows_differing_beyond_fp32_rounding"] == 0 for r in cap)
    text = capsys.readouterr().out
    assert "GATE PASS" in text and "RANDOM MODEL" in text and "best plain against best turned (fit: other document), chosen on ['docB'], read on ['docC']" in text
    assert "turned / plain =" in text and "spectrum" in text


def test_one_document_is_searched_with_its_own_fit_and_says_so(tmp_path, monkeypatch, capsys):
    capture(tmp_path, docs=("only",), layers=(3,))
    monkeypatch.setattr(study, "OUT", tmp_path / "out.jsonl")
    assert study.run(args(tmp_path, axes="queries", avg="4", floors="0", fit="other", configs="joint+rescore", plain="4:32", verbose=False)) == 0
    text = capsys.readouterr().out
    assert "only one was captured" in text and "chosen and read on the same rows" in text
    work = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines() if '"work"' in x]
    assert {r["fit"] for r in work if r["family"] == "turned"} == {"same"}


def test_a_capture_whose_gate_failed_is_refused(tmp_path, monkeypatch):
    capture(tmp_path, docs=("a", "b"), layers=(3,), gate=False)
    monkeypatch.setattr(study, "OUT", tmp_path / "out.jsonl")
    with pytest.raises(SystemExit, match="capture gate failed"):
        study.run(args(tmp_path))
    assert not (tmp_path / "out.jsonl").exists()


def test_spectrum_and_the_comparison_with_the_model():
    g = torch.Generator().manual_seed(0)
    flat = study.spectrum(torch.randn(20000, 128, generator=g))
    assert flat["top32"] == pytest.approx(0.25, abs=0.03) and flat["dims_for_90"] > 100
    one = torch.randn(500, 1, generator=g) * torch.randn(1, 128, generator=g)
    assert study.spectrum(one)["top8"] == pytest.approx(1.0) and study.spectrum(one)["dims_for_99"] == 1
    basis = torch.eye(128, dtype=torch.float64)
    x = torch.zeros(4, 128)
    x[:, :32] = 1.0
    x[:, 100] = 2.0
    assert study.inside(x, basis, 32) == pytest.approx(32 / 36)
    scores = torch.tensor([[5.0, 4.0, 3.0, 3.0 + 1e-7, 1.0], [5.0, 4.0, 3.0, 2.0, 1.0], [5.0, 4.0, float("-inf"), float("-inf"), float("-inf")]])
    model = torch.tensor([[0, 1, 3], [0, 1, 2], [0, 1, -1]])
    mine = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 1, -1]])                   # row 0 differs inside rounding, row 1 by a real margin, row 2 saw 2 blocks
    got = study.against_model({"model_blocks": model, "model_scores": scores, "topk": 3}, mine, "cpu")
    assert got == {"rows_compared_with_the_model": 2, "rows_native_set_differs_from_the_model": 2, "rows_differing_beyond_fp32_rounding": 1}


def test_octaves():
    assert [study.octave(v) for v in (1, 2, 3, 2047, 2048, 4095, 32767)] == [1, 2, 2, 1024, 2048, 2048, 16384]
