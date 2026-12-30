"""The capture of indexer tensors (tpc/bench/indexer_capture.py) on a tiny random model of the same class as Qwen4-35B-A3B. Needs
transformers >= 5.26, which the locked environment does not have: there these tests are skipped. Run them in an environment of
their own (the full pin list is QSA_PINS in cloud/modal_jobs.py):

    uv venv --python 3.12 .venv-qsa
    uv pip install --python .venv-qsa/bin/python torch==2.14.0 transformers==5.27.1 accelerate==1.16.0 pytest
    .venv-qsa/bin/python -m pytest -q tests/test_indexer_capture.py
"""
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeConfig"):
    pytest.skip("this transformers has no Qwen4Moe model: run in the capture environment", allow_module_level=True)

from tpc.bench import indexer_capture as ic  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return ic.load("tiny", "cpu", torch.float32)


def passes(model, tokens=500, chunk=96, seed=0):
    top, r = ic.describe(model)
    test, fit = ic.sample(tokens, top, r, 24, 32, small=12)
    cap = ic.Capture(model, test, fit)
    try:
        ic.forward(model, torch.randint(3, 1000, (1, tokens), generator=torch.Generator().manual_seed(seed)), chunk)
        return cap.gate(), cap.files("t"), (test, fit)
    finally:
        cap.close()


def test_the_script_gate_passes_on_a_random_model():
    assert ic.check(SimpleNamespace(model="tiny", device="cpu")) == 0


def test_files_hold_what_the_study_reads(model):
    gate, files, (test, fit) = passes(model)
    assert gate["pass"] and gate["rows"] == len(test) * len(files) and len(files) == 2
    for f in files:
        m, n = f["valid"].shape
        assert f["q"].shape == (m, 4, 16) and f["keys"].shape == (n, 16) and n == 500 // 4 and f["topk"] == 8
        assert f["positions"].tolist() == test and not set(f["fit_positions"].tolist()) & set(test)
        assert f["valid"].sum(1).tolist() == [(p + 1) // 4 for p in test]                       # a query at position p sees (p + 1) // 4 blocks
        assert torch.isinf(f["model_scores"][~f["valid"]]).all() and torch.isfinite(f["model_scores"][f["valid"]]).all()
        for i in range(m):                                            # the chosen blocks are a top-k of the stored scores, inside what the row sees
            chosen = f["model_blocks"][i][f["model_blocks"][i] >= 0]
            assert len(chosen) == min(8, int(f["valid"][i].sum())) and f["valid"][i, chosen].all()
            rest = f["valid"][i].clone()
            rest[chosen] = False
            assert not rest.any() or f["model_scores"][i, chosen].min() >= f["model_scores"][i, rest].max()


def test_the_model_is_left_as_it_was(model):
    mod = __import__("sys").modules[type(ic.indexers(model)[0]).__module__]
    before = mod.select_compression_indices
    ids = torch.randint(3, 1000, (1, 200), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        plain = model(input_ids=ids)["logits"]
    passes(model)
    assert mod.select_compression_indices is before and not any(ix._forward_hooks for ix in ic.indexers(model))
    with torch.inference_mode():
        assert torch.equal(model(input_ids=ids)["logits"], plain)


def test_the_gate_catches_queries_that_are_not_the_ones_scored(model, monkeypatch):
    real = ic.queries
    monkeypatch.setattr(ic, "queries", lambda ix, hs, pe: real(ix, hs, pe).flip(-1))            # the right numbers in the wrong dimensions
    gate, _, _ = passes(model)
    assert not gate["pass"] and gate["rows_scores_not_reproduced"] > 0


def test_the_gate_catches_indices_that_belong_to_another_query(model, monkeypatch):
    real = ic.Capture.hook
    monkeypatch.setattr(ic.Capture, "hook", lambda self, ix, args, kw, out: real(self, ix, args, kw, out.roll(1, dims=1)))
    gate, _, _ = passes(model)
    assert not gate["pass"] and gate["rows_choice_not_a_top_k_of_the_model_scores"] > 0
