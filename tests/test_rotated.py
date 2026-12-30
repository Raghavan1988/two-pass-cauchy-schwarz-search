"""CPU checks of the search in turned axes: the interval encloses the native score for any matrix V, and the search is exact."""
import pytest
import torch

from tpc.arith import Arith, native_dot
from tpc.linear import LinearIndex
from tpc.rotated import LEVELS, RotatedIndex, allocate, plan_bits, principal_axes

BF = torch.bfloat16


def gen(seed):
    return torch.Generator().manual_seed(seed)


def data(n=300, k=256, m=40, seed=0, dtype=torch.float32):
    """Rows and queries that share a few strong directions, plus the awkward rows: zeros, an outlier, exact ties."""
    g = gen(seed)
    mix = torch.randn(k, k, generator=g) * torch.linspace(2.0, 0.02, k)
    w = (torch.randn(n, k, generator=g) @ mix) * 0.05
    w[3] = 0
    w[5, 7] = 3.0
    w[11], w[40] = w[9], w[9]
    fit = torch.randn(200, k, generator=g) @ mix
    x = torch.randn(m, k, generator=g) @ mix
    x[1] = 0
    x[2] = w[9] * 4                                                  # points at the tied rows
    return w.to(dtype), x.to(dtype), fit.to(dtype)


def matrices(fit, k, seed=5):
    g = gen(seed)
    skew = torch.randn(k, k, generator=g, dtype=torch.float64)                       # not orthogonal at all
    ill = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))[0] * torch.logspace(0, -9, k, dtype=torch.float64)
    return {"none": None, "principal": principal_axes(fit), "block": principal_axes(fit, block=64), "skew": skew, "ill-conditioned": ill,
            "single precision": principal_axes(fit).float().double(), "singular": torch.zeros(k, k, dtype=torch.float64)}


PLANS = {"4 everywhere": 4, "2 everywhere": 2, "mixed": [8, 5, 3, 0], "nothing stored": 0}


def enclosed(idx, x):
    lo, hi, _, ok = idx.bounds(x)
    f = idx.native(x)
    assert ok.any()
    return bool(((lo[ok] <= f[ok]) & (f[ok] <= hi[ok])).all())


@pytest.mark.parametrize("dtype", [torch.float32, BF])
@pytest.mark.parametrize("name", ["none", "principal", "block", "skew", "ill-conditioned", "single precision", "singular"])
@pytest.mark.parametrize("plan", list(PLANS))
def test_interval_encloses_the_native_score_for_any_matrix(dtype, name, plan):
    w, x, fit = data(dtype=dtype)
    idx = RotatedIndex(w, matrices(fit, w.shape[1])[name], PLANS[plan], group=64)
    assert enclosed(idx, x)


@pytest.mark.parametrize("scale", [2.0**-60, 2.0**-20, 2.0**20, 2.0**60])
def test_interval_holds_or_the_row_is_flagged_at_extreme_scales(scale):
    w, x, fit = data()
    idx = RotatedIndex(w, principal_axes(fit), [6, 4, 2, 0], group=64)
    xs = x * scale
    lo, hi, _, ok = idx.bounds(xs)
    f = idx.native(xs)
    assert ((lo[ok] <= f[ok]) & (f[ok] <= hi[ok])).all()
    sel = idx.search(xs, 3)
    assert torch.equal(sel.ids, idx.reference(xs, 3))


def test_interval_holds_on_the_error_vectors_themselves():
    """Queries built from what the copy lost, turned back to the original axes: the case that makes Cauchy-Schwarz tight."""
    w, x, fit = data()
    v = principal_axes(fit)
    idx = RotatedIndex(w, v, [5, 3, 2, 0], group=64)
    err = (w.double() @ v - idx.hat.double())[:32]                   # u - u_hat
    hard = (err @ torch.linalg.inv(v)).float()                       # x with V^T x = err
    assert enclosed(idx, hard) and enclosed(idx, -hard)
    lo, hi, _, _ = idx.bounds(hard)
    f = idx.native(hard)
    own = torch.arange(32)
    width, used = (hi - lo)[own, own], (f - lo)[own, own]
    assert (used > 0.3 * width).all()                                # the bound is not slack by orders of magnitude on its hard case


@pytest.mark.parametrize("dtype", [torch.float32, BF])
@pytest.mark.parametrize("name", ["principal", "block", "skew", "singular"])
@pytest.mark.parametrize("method", ["seeded", "interval"])
@pytest.mark.parametrize("k", [1, 5, 300, 400])
def test_search_returns_the_native_top_k(dtype, name, method, k):
    w, x, fit = data(dtype=dtype)
    idx = RotatedIndex(w, matrices(fit, w.shape[1])[name], [6, 4, 3, 0], group=64)
    sel = idx.search(x, k, method=method)
    want = idx.reference(x, k)
    assert torch.equal(sel.ids, want)
    assert torch.equal(want, LinearIndex(w).reference(x, k))         # and the reference is the one of the plain index: same scorer


def test_ties_go_to_the_lower_id():
    w, x, fit = data()
    idx = RotatedIndex(w, principal_axes(fit), [6, 4, 3, 2], group=64)
    assert idx.search(x[2:3], 3).ids.tolist() == [[9, 11, 40]]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 3e38])
def test_queries_that_cannot_be_certified_fall_back(bad):
    w, x, fit = data()
    idx = RotatedIndex(w, principal_axes(fit), [6, 4, 3, 0], group=64)
    x = x.clone()
    x[4, 10] = bad
    sel = idx.search(x, 2)
    assert bool(sel.fallback[4]) and int(sel.n_exact[4]) == idx.n and not bool(sel.fallback[0])
    assert torch.equal(sel.ids, idx.reference(x, 2))


def test_each_term_of_the_bound_is_needed():
    """Remove one term and some native score leaves its interval. A bound nobody can break by removing terms would test nothing."""
    w, x, fit = data()
    v = principal_axes(fit)
    idx = RotatedIndex(w, v, [5, 3, 2, 0], group=64)
    hard = ((w.double() @ v - idx.hat.double())[:32] @ torch.linalg.inv(v)).float()
    full = idx.radius.clone()
    idx.radius = torch.zeros_like(full)                              # without what the copy lost
    assert not enclosed(idx, hard)
    idx.radius = full
    singular = RotatedIndex(w, matrices(fit, w.shape[1])["singular"], 0, group=64)   # V = 0: everything rests on the residual term
    assert enclosed(singular, x)
    singular.resid = torch.zeros_like(singular.resid)
    assert not enclosed(singular, x)


def test_a_search_without_the_error_norms_does_lose_winners():
    w, x, fit = data(n=2000, m=200, seed=3)
    idx = RotatedIndex(w, principal_axes(fit), 2, group=64)
    assert torch.equal(idx.search(x, 1).ids, idx.reference(x, 1))
    idx.radius = torch.zeros_like(idx.radius)
    assert not torch.equal(idx.search(x, 1).ids, idx.reference(x, 1))


def test_turned_axes_with_unequal_bits_leave_fewer_rows_than_equal_bits_at_the_same_size():
    w, x, fit = data(n=4000, m=64, seed=7)
    v = principal_axes(fit)
    bits = plan_bits(fit, w, v, 64, 3.0)
    assert sum(bits) <= 3 * len(bits) and len(set(bits)) > 1
    turned, plain = RotatedIndex(w, v, bits, group=64), RotatedIndex(w, None, 3, group=64)
    assert turned.row_bytes <= plain.row_bytes
    a, b = turned.search(x, 1), plain.search(x, 1)
    assert torch.equal(a.ids, b.ids) and a.n_exact.float().mean() < b.n_exact.float().mean()


def test_alive_matches_what_the_seeded_search_scores():
    w, x, fit = data(n=1000, m=30, seed=9)
    idx = RotatedIndex(w, principal_axes(fit), [5, 3, 2, 0], group=64)
    mask, ok = idx.alive(x)
    sel = idx.search(x, 1)
    assert torch.equal(mask.sum(1)[ok], sel.n_exact[ok])
    best = idx.reference(x, 1)[:, 0]
    assert mask[torch.arange(len(x)), best].all()                    # the winner is never ruled out


def test_allocation_respects_the_budget_and_the_levels():
    bits = allocate([5.0, 3.0, 1.0, 0.1], 12)
    assert sum(bits) <= 12 and all(b in LEVELS for b in bits) and bits == sorted(bits, reverse=True)
    assert min(allocate([5.0, 3.0, 1.0, 0.1], 12, tuple(b for b in LEVELS if b >= 2))) >= 2


def test_shapes_and_values_that_do_not_fit_are_refused():
    w, x, fit = data()
    with pytest.raises(ValueError):
        RotatedIndex(w, None, [4, 4, 4], group=64)                   # three bit widths for four groups
    with pytest.raises(ValueError):
        RotatedIndex(w, None, 1, group=64)
    with pytest.raises(ValueError):
        RotatedIndex(w, torch.full((256, 256), float("nan"), dtype=torch.float64), 4, group=64)
    with pytest.raises(ValueError):
        RotatedIndex(w, None, 4, group=100)


def test_native_scores_do_not_depend_on_the_axes():
    w, x, fit = data()
    a, b = RotatedIndex(w, principal_axes(fit), 4, group=64), LinearIndex(w)
    assert torch.equal(a.native(x), b.native(x))
    assert torch.equal(a.native(x), Arith.for_dtype(w.dtype).round(native_dot(x, w, Arith.for_dtype(w.dtype))))
