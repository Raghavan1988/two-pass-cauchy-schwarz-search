"""Checks that need a CUDA GPU (skipped without one): the Triton head, and that CPU and GPU give the same bits and ids."""
import pytest
import torch

pytestmark = pytest.mark.gpu


def synthetic_head(n=8192, k=512, rows=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.03).to(torch.bfloat16)
    pick = torch.randint(0, n, (rows,), generator=g)
    h = (w[pick].float() * 20 + torch.randn(rows, k, generator=g)).to(torch.bfloat16)
    return w, h


def test_triton_head_equals_its_own_full_scan_at_every_batch_size():
    from tpc.head.kernel import TwoPassHead

    w, h = synthetic_head()
    w, h = w.cuda(), h.cuda()
    head = TwoPassHead(w)
    truth = torch.nn.functional.linear(h, w).float().argmax(-1)
    i = 0
    for m in list(range(1, 17)):
        x = h[i:i + m] if i + m <= len(h) else h[:m]
        got = head(x).long().clone()
        assert torch.equal(got, head(x, prune=False).long())
        assert ((got >= 0) & (got < len(w))).all()
        assert torch.equal(got, truth[i:i + m] if i + m <= len(h) else truth[:m])      # clear winners: every scorer agrees
        i += m
    assert head.bytes_read < w.numel() * 2 / 3


def test_triton_head_keeps_the_lower_id_on_exact_ties():
    from tpc.head.kernel import TwoPassHead

    w, h = synthetic_head(n=4096, k=256)
    best = int(torch.nn.functional.linear(h[:1], w).float().argmax(-1))
    w[[7, 1000, 4095]] = w[best].clone()
    head = TwoPassHead(w.cuda())
    assert int(head(h[:1].cuda())[0]) == min(best, 7)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_linear_scores_and_ids_are_identical_on_cpu_and_gpu(dtype):
    from tpc.linear import LinearIndex

    w, h = synthetic_head(n=2048, k=256, rows=8)
    w, h = w.to(dtype), h.to(dtype)
    cpu, gpu = LinearIndex(w), LinearIndex(w.cuda())
    assert torch.equal(cpu.native(h), gpu.native(h.cuda()).cpu())
    for method in ("seeded", "interval"):
        a, b = cpu.search(h, 5, method=method), gpu.search(h.cuda(), 5, method=method)
        assert torch.equal(a.ids, b.ids.cpu()) and torch.equal(a.ids, cpu.reference(h, 5))


def test_indexer_scores_and_ids_are_identical_on_cpu_and_gpu():
    from tpc.indexer import DSA, QSA, IndexerIndex, synthetic

    for preset in (QSA, DSA):
        raw, q, w = synthetic(preset, 2048, 3, seed=1, structure=0.5)
        cpu, gpu = IndexerIndex.from_raw(raw, preset), IndexerIndex.from_raw(raw.cuda(), preset)
        assert torch.equal(cpu.native(q, w), gpu.native(q.cuda(), w.cuda()).cpu())
        k = min(preset.topk, 256)
        ref = cpu.reference(q, w, k).sort(1).values
        for kw in (dict(method="seeded", bound="independent"), dict(method="interval", bound="joint"),
                   dict(method="interval", bound="joint", joint_on="undecided")):
            assert torch.equal(gpu.search(q.cuda(), w.cuda(), k, **kw).ids.cpu(), ref)


def test_tf32_is_refused_for_the_screen():
    from tpc.linear import LinearIndex

    w, h = synthetic_head(n=512, k=128, rows=2)
    idx = LinearIndex(w.cuda())
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError, match="IEEE FP32"):
            idx.search(h.cuda(), 1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
