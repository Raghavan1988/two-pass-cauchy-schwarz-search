"""
Where the bounds hold, and what happens outside. Two inputs once returned a wrong winner (found in an outside review of
2026-12-30); both are kept here as they were reported, with their neighbours:

  autocast      inside torch.autocast a matrix product of FP32 tensors runs in BF16, so the first pass of the PyTorch reference was
                off by far more than the FP32 rounding its bound allows for. All four searches dropped the winner.
  tiny weights  the Triton head computed row norms in FP32, where the square of a weight below 2^-75 is zero. With a stored norm
                of zero the bound lost its last term and the kernel pruned every block.

Also here: the smaller guards on the public functions (ids of extra seeds, the batch of the interval rule, the sign of indexer
gains, weights edited after an index was built, native scores counted once).
"""
import pytest

torch = pytest.importorskip("torch")

from tpc import select  # noqa: E402
from tpc.head.kernel import GROUP, W_MIN, fingerprint, pack  # noqa: E402
from tpc.indexer.search import IndexerIndex  # noqa: E402
from tpc.indexer.turned import TurnedIndexerIndex  # noqa: E402
from tpc.linear import LinearIndex  # noqa: E402
from tpc.rotated import RotatedIndex  # noqa: E402

BF = torch.bfloat16
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
X = torch.tensor([[0.9982, 1.0038]])                                  # the reported case: scores 7.00787 and 7.02660 in FP32,
W = torch.diag(torch.tensor([7 * (1 + 3 / 1024), 7.0]))               # 7.03125 and 7.0 if the product runs in BF16
INDEXES = {
    "linear": (lambda w: LinearIndex(w, group=2), lambda x: (x,)),
    "rotated": (lambda w: RotatedIndex(w, None, group=2), lambda x: (x,)),
    "indexer": (lambda w: IndexerIndex(w, group=2), lambda x: (x[:, None, :], torch.ones(len(x), 1, device=x.device))),
    "turned indexer": (lambda w: TurnedIndexerIndex(w, group=2), lambda x: (x[:, None, :], torch.ones(len(x), 1, device=x.device))),
}


@pytest.fixture(autouse=True)
def ieee_matmul():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", INDEXES)
@pytest.mark.parametrize("build_inside,search_inside", [(False, True), (True, True), (True, False)])
def test_autocast_cannot_reach_the_first_pass(dev, name, build_inside, search_inside):
    make, args = INDEXES[name]
    x, w = X.to(dev), W.to(dev)
    with torch.autocast(dev, dtype=BF, enabled=build_inside):
        index = make(w)
    with torch.autocast(dev, dtype=BF, enabled=search_inside):
        a = args(x)
        assert index.reference(*a, 1).flatten().tolist() == [1]
        for method in ("seeded", "interval"):
            assert index.search(*a, 1, method=method).ids.flatten().tolist() == [1], (name, method)


@pytest.mark.parametrize("dev", DEVICES)
def test_intervals_enclose_the_native_score_inside_autocast(dev):
    g = torch.Generator().manual_seed(1)
    w = torch.randn(96, 64, generator=g).to(dev)
    x = (torch.randn(24, 64, generator=g) * 3).to(dev)
    index = LinearIndex(w, group=16)
    want = index.reference(x, 4)
    with torch.autocast(dev, dtype=BF):
        lo, hi, _, ok = index.bounds(x)
        native = index.native(x)
        assert native.dtype == index.native(x[:1]).dtype and bool(ok.all())
        assert bool((lo <= native).all()) and bool((native <= hi).all())
        for method in ("seeded", "interval"):
            assert torch.equal(index.search(x, 4, method=method).ids, want)


# ------------------------------------------------------------------------------------------------ the Triton head: packing (CPU)

def norms64(w):
    return w.double().square().sum(1).sqrt()


def test_row_norms_of_tiny_weights_are_not_stored_as_zero():
    w = torch.full((64, 128), 2.0**-76, dtype=BF)                     # every FP32 square of these is zero
    w[16] *= 2
    w[40] = 0.25                                                      # one ordinary row: the head is inside the supported range
    h = pack(w)
    stored = h.e[:64, 1].double() * h.e_unit[1].double()              # column G = 1: the row norms as the kernel reads them
    assert bool((stored >= norms64(w)).all()) and bool((h.e[:64, 1] > 0).all())


def test_a_head_of_tiny_weights_only_is_refused():
    w = torch.full((64, 128), 2.0**-76, dtype=BF)                     # the reported case
    w[16] *= 2
    with pytest.raises(ValueError, match="largest row norm"):
        pack(w)
    assert float(norms64(w).max()) < W_MIN


@pytest.mark.parametrize("exponent", [-120, -90, -70, -45, -20, 0, 10])
def test_every_stored_norm_covers_its_fp64_value_at_any_scale(exponent):
    g = torch.Generator().manual_seed(exponent + 200)
    w = torch.randn(80, 2 * GROUP, generator=g) * 2.0**exponent
    w[::7] *= 2.0**-20                                                # other scales in the same tile
    w[5] = 0
    w[9] = 0.5                                                        # keeps the head inside the supported range
    w = w.to(BF)
    h = pack(w)
    n, k = w.shape
    stored = h.e[:n].double() * h.e_unit.double()
    assert bool((stored[:, k // GROUP] >= norms64(w)).all())
    word = h.q.to(torch.int32).transpose(1, 2).reshape(-1, k // GROUP, 1, 32)[:n] & 0xFFFF
    q = torch.cat([(word >> (4 * p)) & 15 for p in range(4)], 2).double().reshape(n, k // GROUP, GROUP) - 8
    err = (q * h.s.double().transpose(1, 2).reshape(-1, k // GROUP, 1)[:n] - w.double().reshape(n, k // GROUP, GROUP)).square().sum(-1).sqrt()
    assert bool((stored[:, : k // GROUP] >= err).all())


def test_fingerprint_names_the_numbers_not_the_name():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(300, 128, generator=g).to(BF)
    other = w.clone()
    other[299, 127] = -other[299, 127]
    assert fingerprint(w) == fingerprint(w.clone()) != fingerprint(other)
    assert fingerprint(w).startswith("300x128:bfloat16:")


# ------------------------------------------------------------------------------------------------ the Triton head: kernels (GPU)

def both(head, x):
    got = head(x).clone()
    blocks, scans = head.cnt[: len(x)].sum(1).clone(), head.full_scans(len(x))
    return got, head(x, prune=False).clone(), blocks, scans


@pytest.mark.gpu
@pytest.mark.parametrize("x_exponent", [60, 20, 0, -10, -30])
def test_tiny_rows_next_to_an_ordinary_one_keep_the_winner(x_exponent):
    from tpc.head.kernel import TwoPassHead

    w = torch.full((64, 128), 2.0**-76, device="cuda", dtype=BF)
    w[16] *= 2                                                        # the winner: twice the score of every other tiny row
    w[40] = -1.0                                                      # an ordinary row that loses
    x = torch.full((1, 128), 2.0**x_exponent, device="cuda", dtype=BF)
    got, full, blocks, _ = both(TwoPassHead(w), x)
    assert int(got[0]) == int(full[0]) == 16 and int(blocks[0]) >= 1


@pytest.mark.gpu
def test_pruned_equals_unpruned_when_weights_and_queries_are_scaled_together():
    from tpc.head.kernel import TwoPassHead

    g = torch.Generator(device="cuda").manual_seed(0)
    rows = wrong = refused = 0
    for we in range(-120, 16, 8):
        w = torch.randn(256, 256, device="cuda", generator=g) * 2.0**we
        w[::7] *= 2.0**-20
        w[5] = 0
        w = w.to(BF)
        try:
            head = TwoPassHead(w, max_m=16)
        except ValueError:
            refused += 1                                              # outside the supported range: refused, not served
            continue
        for xe in range(-60, 100, 16):
            x = torch.randn(16, 256, device="cuda", generator=g) * 2.0**xe
            x[3] = w[40].float() * 2.0**(xe - we)                      # a query along one row
            x[4, :8] *= 2.0**12                                       # a few values past the FP16 range of the first pass
            got, full, _, _ = both(head, x.to(BF))
            wrong, rows = wrong + int((got != full).sum()), rows + 16
    assert wrong == 0 and rows >= 1000 and refused >= 1


@pytest.mark.gpu
def test_rows_outside_the_range_take_the_full_scan_and_are_counted():
    from tpc.head.kernel import TwoPassHead

    g = torch.Generator(device="cuda").manual_seed(2)
    w = (torch.randn(1024, 256, device="cuda", generator=g) * 0.05).to(BF)
    head = TwoPassHead(w, max_m=4)
    x = torch.randn(4, 256, device="cuda", generator=g)
    x[1] = 0                                                          # ||x||^2 below X_LO
    x[2] *= 2.0**55                                                   # ||x||^2 above X_HI
    got, full, blocks, scans = both(head, x.to(BF))
    assert torch.equal(got, full) and scans == 2
    assert blocks.tolist()[1] == blocks.tolist()[2] == head.subs and blocks.tolist()[0] < head.subs


@pytest.mark.gpu
def test_the_set_of_rescored_blocks_is_never_empty():
    from tpc.head.kernel import TwoPassHead

    g = torch.Generator(device="cuda").manual_seed(4)
    w = (torch.randn(1024, 256, device="cuda", generator=g) * 0.05).to(BF)
    head = TwoPassHead(w, max_m=8)
    x = (torch.randn(8, 256, device="cuda", generator=g) * 3).to(BF)
    head.h.e.zero_()                                                  # a broken head: no error norms, so bounds far too small
    got = head(x).long().clone()
    assert bool((head.cnt[:8].sum(1) >= 1).all()) and bool(torch.isfinite(head.score[:8]).all())
    exact = (x.float() @ w.float().t()).gather(1, got[:, None])[:, 0]
    assert bool(((head.score[:8] - exact).abs() <= exact.abs() * 2.0**-7 + 1e-6).all())      # the score of a real row, not a made-up id


# ------------------------------------------------------------------------------------------------ guards on the public functions

def test_extra_seed_ids_outside_the_candidates_are_refused():
    index = LinearIndex(torch.eye(4), group=2)
    x = torch.ones(1, 4)
    with pytest.raises(ValueError, match="outside the 4 candidates"):
        index.search(x, 1, extra=torch.tensor([[4]]))
    assert index.search(x, 1, extra=torch.tensor([[-1]])).ids.tolist() == index.reference(x, 1).tolist()


def test_interval_rule_refuses_a_batch_below_one():
    index = LinearIndex(torch.eye(4), group=2)
    for batch in (0, -3):
        with pytest.raises(ValueError, match="at least 1"):
            index.search(torch.ones(1, 4), 1, method="interval", batch=batch)


def test_indexer_gains_must_not_be_negative():
    keys = torch.eye(4)
    for bad in (torch.tensor([1.0, -0.5, 1.0, 1.0]), torch.tensor([1.0, float("nan"), 1.0, 1.0])):
        with pytest.raises(ValueError, match="gain must be >= 0"):
            IndexerIndex(keys, gain=bad, group=2)
    IndexerIndex(keys, gain=torch.tensor([1.0, 0.0, 2.0, 1.0]), group=2)


def test_weights_edited_after_the_build_are_refused():
    w = torch.diag(torch.tensor([2.0, 1.0]))
    x = torch.ones(1, 2)
    for make, args in INDEXES.values():
        w2 = w.clone()
        index = make(w2)
        assert index.search(*args(x), 1).ids.flatten().tolist() == [0]
        w2[1, 1] = 5.0                                               # the low-bit copy still describes the old row
        with pytest.raises(RuntimeError, match="stale"):
            index.search(*args(x), 1)
        assert make(w2).search(*args(x), 1).ids.flatten().tolist() == [1]


@pytest.mark.parametrize("leaders", [True, False])
def test_seeded_rule_reads_each_native_score_once(leaders):
    g = torch.Generator().manual_seed(5)
    score = torch.randn(3, 200, generator=g)
    lo, hi = score - 0.4, score + 0.4
    seen = []

    def native(m, ids):
        seen.append((m, ids.tolist()))
        return score[m][ids]

    extra = torch.tensor([[7, 9, -1], [0, 1, 2], [199, 198, 197]])
    out = select.seeded(lo, hi, score + 0.1, native, 3, extra=extra, leaders=leaders)
    assert torch.equal(out.ids, score.topk(3).indices)
    for m in range(3):
        ids = [i for row, part in seen if row == m for i in part]
        assert len(ids) == len(set(ids)) == int(out.n_exact[m])       # n_exact is the number of native scores computed


# ------------------------------------------------------------------------------------------------ what the retrieval benchmarks time

@pytest.mark.parametrize("n,m", [(1024, 1), (1024, 16), (1000, 16), (7, 4), (16, 64)])
def test_a_timed_pass_holds_every_query(n, m):
    from tpc.bench.common import passes

    b = passes(n, m, seed=m)
    assert b.shape == (-(-n // m), m) and set(b.flatten().tolist()) == set(range(n))
    assert torch.equal(b, passes(n, m, seed=m)) and int(b.flatten().bincount(minlength=n).max()) <= -(-b.numel() // n)


def test_the_corpus_is_filled_to_whole_blocks_never_cut():
    from tpc.head.kernel import SEED_BLOCK, whole_blocks

    w = torch.arange(75 * 4, dtype=torch.float32).reshape(75, 4)
    full, real = whole_blocks(w)
    assert real == 75 and len(full) == 80 and torch.equal(full[:75], w) and bool((full[75:] == w[74]).all())      # copies of the last row
    same, real = whole_blocks(w[:64])
    assert real == 64 and len(same) == 64
    part, real = whole_blocks(w, rows=40)                             # a prefix only when it is asked for
    assert real == 40 and len(part) == 48 and bool((part[40:] == w[39]).all())
    with pytest.raises(ValueError, match="do not fit"):
        whole_blocks(torch.zeros(SEED_BLOCK * 16 + 1, 1), block_n=16)


@pytest.mark.gpu
def test_a_copy_of_the_last_row_never_wins():
    from tpc.head.kernel import TwoPassHead, whole_blocks

    g = torch.Generator().manual_seed(6)
    w = torch.randn(75, 128, generator=g).to(BF)
    full, real = whole_blocks(w)
    head = TwoPassHead(full.cuda(), max_m=8)
    x = torch.cat([w[70:75].float() * 4, torch.randn(3, 128, generator=g)]).to(BF).cuda()        # five queries along the last rows
    got = head(x).long().clone()
    assert int(got.max()) < real and got[:5].tolist() == [70, 71, 72, 73, 74]
    assert torch.equal(got, head(x, prune=False).long())


def test_every_round_times_every_query_in_an_order_of_its_own():
    from tpc.bench.common import passes

    a, b = passes(1024, 16, 16), passes(1024, 16, 1016)
    assert not torch.equal(a, b)
    assert torch.equal(a.flatten().sort().values, b.flatten().sort().values)
