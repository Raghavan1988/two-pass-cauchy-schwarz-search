"""CPU-only checks of exact embedding search (tpc/retrieval.py)."""
import pytest
import torch

from tpc import retrieval


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("method", ["seeded", "interval"])
def test_search_equals_the_full_scan(dtype, method):
    corpus, q = retrieval.synthetic(2000, 128, 6, seed=1)
    idx = retrieval.build(corpus.to(dtype))
    for k in (1, 10, 50):
        sel = idx.search(q.to(dtype), k, method=method, ordered=True)
        assert torch.equal(sel.ids, idx.reference(q.to(dtype), k)) and not sel.fallback.any()


def test_planted_neighbours_are_found_and_agree_with_brute_force():
    corpus, q = retrieval.synthetic(2000, 128, 6, seed=2, neighbours=10, closeness=0.8)
    idx = retrieval.build(corpus)
    sel = idx.search(q, 10)
    brute = (q.double() @ corpus.double().t()).topk(10)
    assert torch.equal(sel.ids.sort(1).values, brute.indices.sort(1).values)
    got = torch.gather(q.double() @ corpus.double().t(), 1, sel.ids)
    assert torch.allclose(got, brute.values, rtol=0, atol=1e-6)


def test_fp32_corpora_use_fp64_native_arithmetic():
    corpus, q = retrieval.synthetic(500, 64, 3, seed=3)
    idx = retrieval.build(corpus)
    assert idx.arith.acc == torch.float64 and idx.arith.out == torch.float32
    assert idx.native(q).dtype == torch.float32


def test_planted_neighbours_need_fewer_native_scores_than_random_data():
    work = {}
    for closeness in (0.0, 0.8):
        corpus, q = retrieval.synthetic(4000, 128, 8, seed=4, closeness=closeness)
        idx = retrieval.build(corpus, bits=8)
        sel = idx.search(q, 10)
        assert torch.equal(sel.ids, idx.reference(q, 10))
        work[closeness] = int(sel.n_exact.sum())
    assert work[0.8] < work[0.0]
