"""CPU checks of the core: pinned arithmetic, the low-bit copy, the certified intervals and exact top-k from them."""
import copy
from fractions import Fraction

import pytest
import torch

from tpc import select
from tpc.arith import Arith, native_dot, rank, round_up32, tree_sum
from tpc.bounds import linear_intervals
from tpc.linear import LinearIndex
from tpc.quantize import quantize

BF = torch.bfloat16


def gen(seed):
    return torch.Generator().manual_seed(seed)


def head(n=208, k=512, seed=0, dtype=BF):
    w = torch.randn(n, k, generator=gen(seed)) * 0.03
    w[3] = 0
    w[5, 7] = 1.0                                   # an outlier that dominates its group
    w[11], w[40] = w[9], w[9]                       # exact ties, on both sides of id 9's block
    return w.to(dtype)


def queries(w, seed=1, rows=48):
    """Random rows, each row's own quantization error (makes Cauchy-Schwarz tight), near-ties, zeros."""
    g, k = gen(seed), w.shape[1]
    w32 = w.float()
    err = w32 - quantize(w).dequant()
    x = torch.randn(rows, k, generator=g) * 3
    top2 = (x @ w32.t()).topk(2).indices
    d = w32[top2[:, 0]] - w32[top2[:, 1]]
    tie = x - (x * d).sum(1, keepdim=True) / (d * d).sum(1, keepdim=True).clamp_min(1e-30) * d
    return torch.cat([x, err[:16] * 4096, -err[:16] * 4096, tie, w32[9:10] * 64, w32[:8] * 64, torch.zeros(2, k)]).to(w.dtype)


# ----------------------------------------------------------------------------------------------------------- arithmetic
def test_tree_sum_gives_a_row_the_same_bits_alone_and_in_any_batch():
    w, x = head(), queries(head())
    a = Arith.for_dtype(BF)
    full = native_dot(x, w, a)
    for ids in ([0], [5, 3, 200], list(range(17, 90))):
        assert torch.equal(native_dot(x, w[ids], a), full[:, ids])
    assert torch.equal(native_dot(x[7:8], w, a, budget=1 << 12), full[7:8])          # another chunking


@pytest.mark.parametrize("n", [0, 1, 2, 3, 127, 128, 129])
def test_tree_sum_is_a_sum(n):
    v = torch.randn(5, n, generator=gen(n), dtype=torch.float64)
    assert torch.allclose(tree_sum(v), v.sum(-1), atol=1e-12)


def test_native_error_is_within_its_stated_bound():
    w, a = head(n=48, k=128)[:24], Arith.for_dtype(BF)
    x = queries(head(n=48, k=128), rows=4)[:8]
    f = native_dot(x, w, a).double()
    for i in range(len(x)):
        for j in range(len(w)):
            exact = sum(Fraction(float(p)) * Fraction(float(q)) for p, q in zip(x[i].float(), w[j].float()))
            allowed = a.dot_error(128) * float(x[i].double().norm()) * float(w[j].double().norm())
            assert abs(Fraction(float(f[i, j])) - exact) <= Fraction(allowed) + Fraction(1, 10**300)


def test_rank_breaks_ties_by_lower_position_and_puts_nan_last():
    r = torch.tensor([1.0, 2.0, 2.0, float("nan"), 2.0, 0.5])
    assert rank(r, 4).tolist() == [1, 2, 4, 0]
    assert rank(r, 6).tolist()[-1] == 3


def test_rounding_never_reverses_an_order():
    a = Arith.for_dtype(BF)
    v = torch.randn(4096, generator=gen(2), dtype=torch.float64).sort().values * 37
    assert (a.round(v).diff() >= 0).all()
    assert (round_up32(v).double() >= v).all()


def test_products_that_are_not_exact_are_refused():
    with pytest.raises(ValueError):
        native_dot(torch.zeros(1, 8), torch.zeros(2, 8), Arith(torch.float32, torch.float32))
    with pytest.raises(ValueError):
        Arith.for_dtype(torch.float64)


# ------------------------------------------------------------------------------------------------------- the low-bit copy
@pytest.mark.parametrize("bits,group,bound_group", [(4, 128, 128), (4, 128, 32), (6, 64, 128), (8, 128, 512)])
def test_stored_norms_never_understate_what_the_copy_lost(bits, group, bound_group):
    w = head()
    p = quantize(w, bits, group, bound_group)
    err = (p.dequant().double() - w.double()).reshape(len(w), -1, bound_group).norm(dim=-1)
    assert (p.radius.double() >= err).all()
    assert (p.wnorm.double() >= w.double().norm(dim=1)).all() and (p.hnorm.double() >= p.dequant().double().norm(dim=1)).all()
    assert p.codes.abs().max() <= 2 ** (bits - 1) - 1
    assert (p.dequant()[3] == 0).all() and p.radius[3].max() == 0


def test_more_bits_lose_less():
    w = head()
    e = [float(quantize(w, b).radius.double().norm() / w.double().norm()) for b in (4, 6, 8)]
    assert e[0] < 0.12 and e[0] > 3 * e[1] > 9 * e[2]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 1e6])
def test_values_that_cannot_be_certified_are_refused(bad):
    w = torch.randn(64, 256, generator=gen(4)) * 0.05
    w[5, 130] = bad
    with pytest.raises(ValueError, match="certified"):
        quantize(w.to(BF))


def test_shapes_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        quantize(torch.zeros(16, 100, dtype=BF))
    with pytest.raises(ValueError):
        quantize(torch.zeros(16, 128, dtype=BF), bits=9)


# ------------------------------------------------------------------------------------------------------------ the bound
@pytest.mark.parametrize("dtype,bits", [(BF, 4), (BF, 8), (torch.float16, 4), (torch.float32, 4), (torch.float32, 8)])
def test_interval_encloses_the_native_score(dtype, bits):
    w = head(dtype=dtype)
    idx = LinearIndex(w, bits=bits)
    x = queries(w)
    lo, hi, _, ok = linear_intervals(x, idx.proxy, idx.hat, idx.arith)
    f = native_dot(x, w, idx.arith).double()
    assert ok.all() and (lo <= f).all() and (f <= hi).all()
    rlo, rhi, _, _ = idx.bounds(x)
    r = idx.native(x)
    assert (rlo <= r).all() and (r <= rhi).all()


@pytest.mark.parametrize("scale", [2.0**-100, 2.0**-30, 2.0**-17, 1e-3, 300.0, 2.0**12, 2.0**20, 2.0**100])
def test_interval_holds_or_the_row_is_flagged_at_extreme_scales(scale):
    w = head()
    idx = LinearIndex(w)
    x = (queries(w).float() * scale).to(BF)
    lo, hi, _, ok = linear_intervals(x, idx.proxy, idx.hat, idx.arith)
    f = native_dot(x, w, idx.arith).double()
    good = torch.isfinite(f).all(1)
    assert ((lo <= f) & (f <= hi))[ok & good].all()
    assert not (ok & ~good).any()                   # a row whose native scores overflow is never called certified


def test_the_bound_is_tight_on_a_rows_own_error_vector():
    """Cauchy-Schwarz is an equality when x is parallel to w - w_hat: the bound has no hidden slack to lean on."""
    w = head(n=64, k=128)
    idx = LinearIndex(w, bound_group=128)
    e = (w.float() - idx.hat)[10]
    x = (e * 4096).to(BF)[None]
    lo, hi, a, _ = linear_intervals(x, idx.proxy, idx.hat, idx.arith)
    f = native_dot(x, w, idx.arith).double()
    used = float((f - a)[0, 10].abs() / ((hi - lo)[0, 10] / 2))
    assert 0.9 < used <= 1.0


# ------------------------------------------------------------------------------------------------------------ selection
@pytest.mark.parametrize("dtype", [BF, torch.float32])
@pytest.mark.parametrize("k", [1, 2, 7, 64, 207, 208, 500])
def test_both_strategies_return_the_native_top_k(dtype, k):
    w = head(dtype=dtype)
    idx = LinearIndex(w)
    x = queries(w)
    ref = idx.reference(x, k)
    assert torch.equal(idx.search(x, k, "seeded").ids, ref)
    assert torch.equal(idx.search(x, k, "interval", ordered=True).ids, ref)
    assert torch.equal(idx.search(x, k, "interval", batch=16, ordered=True).ids, ref)
    kk = min(k, 208)
    unordered = idx.search(x, k, "interval", ordered=False).ids
    assert torch.equal(unordered[:, :kk], ref[:, :kk].sort(1).values)
    assert (ref[:, kk:] == -1).all() and (unordered[:, kk:] == -1).all()      # k above N: every row, then padding


def test_ties_go_to_the_lower_id():
    w = head()
    idx = LinearIndex(w)
    x = (w.float()[9:10] * 64).to(BF)
    assert idx.reference(x, 3).tolist() == [[9, 11, 40]]
    for method in ("seeded", "interval"):
        assert idx.search(x, 1, method).ids.tolist() == [[9]]
        assert idx.search(x, 2, method, ordered=True).ids.tolist() == [[9, 11]]


def test_all_rows_equal_and_a_single_row():
    w = torch.full((32, 128), 0.25, dtype=BF)
    idx = LinearIndex(w)
    x = torch.ones(3, 128, dtype=BF)
    for k in (1, 5, 32):
        assert torch.equal(idx.search(x, k).ids, torch.arange(k).expand(3, k))
        assert torch.equal(idx.search(x, k, "interval").ids, torch.arange(k).expand(3, k))
    one = LinearIndex(w[:1])
    assert one.search(x, 1).ids.tolist() == [[0]] * 3 and one.search(x, 4, "interval").ids.tolist() == [[0, -1, -1, -1]] * 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_queries_fall_back_and_do_not_disturb_other_rows(bad):
    w = head()
    idx = LinearIndex(w)
    x = queries(w)[:6].clone()
    clean = idx.search(x, 3).ids.clone()
    x[2, 17] = bad
    for method in ("seeded", "interval"):
        s = idx.search(x, 3, method, ordered=True)
        assert s.fallback.tolist() == [False, False, True, False, False, False]
        assert torch.equal(s.ids, idx.reference(x, 3))
        assert torch.equal(s.ids[[0, 1, 3, 4, 5]], clean[[0, 1, 3, 4, 5]])
        assert ((s.ids >= 0) & (s.ids < idx.n)).all()


def test_valid_masks_limit_the_candidates():
    w = head()
    idx = LinearIndex(w)
    x = queries(w)[:12]
    valid = torch.rand(12, idx.n, generator=gen(7)) < 0.4
    valid[0] = False
    valid[1] = False
    valid[1, [2, 9, 11, 40, 77]] = True             # fewer valid candidates than k, three of them tied
    lo, hi, guess, ok = idx.bounds(x)
    native = lambda m, ids: idx.native(x[m:m + 1], ids)[0]                                    # noqa: E731
    ref = select.reference(native, 12, idx.n, 8, valid=valid)
    assert (ref[0] == -1).all() and (ref[1, 5:] == -1).all() and sorted(ref[1, :5].tolist()) == [2, 9, 11, 40, 77]
    assert torch.equal(select.seeded(lo, hi, guess, native, 8, valid=valid, ok=ok).ids, ref)
    assert torch.equal(select.interval(lo, hi, native, 8, valid=valid, ok=ok, ordered=True).ids, ref)


def test_counts_add_up_and_winner_certification_skips_native_scores():
    """Well separated rows: the interval strategy certifies winners without scoring them; the seeded one scores every winner."""
    g = gen(8)
    w = (torch.randn(512, 256, generator=g) * 0.01)
    w[:8] = torch.randn(8, 256, generator=g) * 0.3 + 0.5
    w = w.to(BF)
    idx = LinearIndex(w, bits=8)
    x = torch.ones(4, 256, dtype=BF)
    s, i = idx.search(x, 8, "seeded"), idx.search(x, 8, "interval", ordered=False)
    assert torch.equal(i.ids, s.ids.sort(1).values)
    assert (s.n_exact + s.n_reject == idx.n).all() and (i.n_exact + i.n_reject + i.n_accept == idx.n).all()
    assert (i.n_accept > 0).all() and (i.n_exact < s.n_exact).all()


def test_an_extra_seed_never_changes_the_answer():
    w = head()
    idx = LinearIndex(w)
    x = queries(w)[:20]
    ref = idx.reference(x, 1)
    for extra in (ref, (ref + 17) % idx.n, torch.full_like(ref, -1)):
        assert torch.equal(idx.search(x, 1, extra=extra).ids, ref)


# -------------------------------------------------------------------------------------- mutants the tests above must catch
def test_a_bound_without_error_norms_does_lose_winners():
    w = head()
    idx = LinearIndex(w)
    x = queries(w)
    broken = copy.copy(idx)
    broken.proxy = copy.copy(idx.proxy)
    broken.proxy.radius = torch.zeros_like(idx.proxy.radius)
    assert not torch.equal(broken.search(x, 1).ids, idx.reference(x, 1))
