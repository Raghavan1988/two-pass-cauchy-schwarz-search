"""CPU checks of the indexer search with its first pass in turned axes (tpc/indexer/turned.py): the interval encloses the native
score for ANY matrix V and any bit plan, under all three bounds, and the search returns the native top-k."""
import pytest
import torch

from tpc.indexer import IndexerIndex, native_keys, synthetic
from tpc.indexer import certificates as cert
from tpc.indexer.reference import Preset
from tpc.indexer.search import as_set
from tpc.indexer.turned import AXES, TurnedIndexerIndex, fit_axes, plan

QSA_S = Preset("qsa-bf16-small", heads=4, dim=64, topk=32, key_format="bf16", signed=False, unit="block")
SIGNED = Preset("signed-small", heads=12, dim=64, topk=48, key_format="bf16", signed=True, unit="token")
CONFIGS = {
    "independent+rescore": dict(method="seeded", bound="independent"),
    "joint+certified": dict(method="interval", bound="joint"),
    "joint-on-undecided": dict(method="interval", bound="joint", joint_on="undecided"),
    "joint+rescore": dict(method="seeded", bound="joint", joint_on="undecided"),
}
PLANS = {"4 everywhere": 4, "2 everywhere": 2, "mixed": [8, 5, 3, 0], "nothing stored": 0}
G = 16


def data(preset=QSA_S, n=500, m=6, seed=0):
    """Keys, test queries, head weights, and OTHER queries to fit on; a few awkward keys: zeros, an outlier, exact copies."""
    raw, q, w = synthetic(preset, n, m + 40, seed=seed, structure=0.6, topics=8)
    keys = native_keys(raw, preset.key_format)[0]
    keys[3] = 0
    keys[5, 7] = 30.0
    keys[11], keys[40] = keys[9].clone(), keys[9].clone()
    q = q.to(torch.bfloat16).float()
    return keys, q[:m], w[:m], q[m:]


def matrices(fit, keys, seed=5):
    g = torch.Generator().manual_seed(seed)
    d = keys.shape[1]
    skew = torch.randn(d, d, generator=g, dtype=torch.float64)                       # not orthogonal at all
    ill = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))[0] * torch.logspace(0, -9, d, dtype=torch.float64)
    out = {kind: fit_axes(kind, fit, keys, G) for kind in AXES}
    return {**out, "skew": skew, "ill-conditioned": ill, "single precision": out["queries"].float().double(),
            "singular": torch.zeros(d, d, dtype=torch.float64), "scaled by 300": out["queries"] * 300}


def enclosed(idx, q, w, bound):
    lo, hi, ok = idx.bounds(q, w, bound)
    f = idx.native(q, w)
    assert ok.any()
    return bool(((lo[ok] <= f[ok]) & (f[ok] <= hi[ok])).all())


def same(sel, ref):
    return torch.equal(as_set(sel.ids), as_set(ref))


# ---------------------------------------------------------------------------------------------------- the interval

@pytest.mark.parametrize("name", [*AXES, "skew", "ill-conditioned", "single precision", "singular", "scaled by 300"])
@pytest.mark.parametrize("bits", list(PLANS))
@pytest.mark.parametrize("bound", ["independent", "subsets", "active"])
def test_interval_encloses_the_native_score_for_any_matrix(name, bits, bound):
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, matrices(fit, keys)[name], PLANS[bits], G)
    assert enclosed(idx, q, w, bound)


@pytest.mark.parametrize("name", ["identity", "queries", "skew", "singular"])
@pytest.mark.parametrize("bits", list(PLANS))
@pytest.mark.parametrize("bound", ["independent", "active"])
def test_interval_holds_for_many_heads_with_signed_weights(name, bits, bound):
    keys, q, w, fit = data(SIGNED)
    assert (w < 0).any()
    idx = TurnedIndexerIndex(keys, matrices(fit, keys)[name], PLANS[bits], G)
    assert enclosed(idx, q, w, bound)
    with pytest.raises(ValueError):
        idx.bounds(q, w, "subsets")


@pytest.mark.parametrize("name", ["queries", "skew"])
@pytest.mark.parametrize("kind", ["subsets", "active"])
def test_joint_bounds_are_never_wider_than_the_per_head_bound(name, kind):
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, matrices(fit, keys)[name], [6, 4, 2, 0], G)
    s = idx.screen(q, w)
    lo, hi = cert.independent(s)
    jl, jh = cert.BOUNDS[kind](s)
    tol = 1e-9 * (1 + hi.abs())
    assert (jl >= lo - tol).all() and (jh <= hi + tol).all()
    if name == "queries":                                             # with V far from a rotation no head is surely active: equal, not tighter
        assert (jh - jl < 0.999 * (hi - lo)).any()


def test_interval_holds_on_the_error_vectors_and_in_the_groups_that_are_not_stored():
    """The cases that make Cauchy-Schwarz tight: heads that point along what the copy lost, and heads that live entirely in
    turned dimensions the first pass does not read."""
    keys, q, w, fit = data()
    v = fit_axes("queries", fit, keys, G)
    idx = TurnedIndexerIndex(keys, v, [5, 3, 0, 0], G)
    err = (keys.double() @ v - idx.rot.hat.double())[:24]             # u - u_hat
    along = (err @ torch.linalg.inv(v)).float().reshape(6, 4, -1)     # q with V^T q = err, a different key's error per head
    unread = torch.zeros(24, keys.shape[1], dtype=torch.float64)
    unread[:, 2 * G:] = torch.randn(24, 2 * G, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    hidden = (unread @ torch.linalg.inv(v)).float().reshape(6, 4, -1)
    for hard in (along, -along, hidden, 50 * hidden):
        for bound in ("independent", "subsets", "active"):
            assert enclosed(idx, hard, w, bound)
    lo, hi, _ = idx.bounds(along, w, "subsets")
    f = idx.native(along, w)
    own = torch.arange(6) * 4                                         # the key whose error head 0 of each row points along
    width, used = (hi - lo)[torch.arange(6), own], (f - lo)[torch.arange(6), own]
    assert (used > 0.1 * width).all()                                 # not slack by orders of magnitude on its hard case


@pytest.mark.parametrize("scale", [2.0**-60, 2.0**-20, 2.0**20, 2.0**60])
def test_interval_holds_or_the_row_is_flagged_at_extreme_query_scales(scale):
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, fit_axes("queries", fit, keys, G), [6, 4, 2, 0], G)
    qs = q * scale
    for bound in ("independent", "subsets", "active"):
        lo, hi, ok = idx.bounds(qs, w, bound)
        f = idx.native(qs, w)
        assert ((lo[ok] <= f[ok]) & (f[ok] <= hi[ok])).all()
    assert same(idx.search(qs, w, 7), idx.reference(qs, w, 7))


@pytest.mark.parametrize("scale", [2.0**-30, 2.0**8])
def test_interval_holds_for_small_and_large_keys(scale):
    keys, q, w, fit = data()
    keys = keys * scale
    idx = TurnedIndexerIndex(keys, fit_axes("keys", fit, keys, G), [6, 4, 2, 0], G)
    for bound in ("independent", "subsets", "active"):
        assert enclosed(idx, q, w, bound)


def test_more_bits_give_narrower_intervals():
    keys, q, w, fit = data()
    v = fit_axes("queries", fit, keys, G)
    width = []
    for bits in (0, 2, 4, 6, 8):
        lo, hi, _ = TurnedIndexerIndex(keys, v, bits, G).bounds(q, w, "subsets")
        width.append(float((hi.double() - lo.double()).mean()))
    assert all(a > b for a, b in zip(width, width[1:]))


# ---------------------------------------------------------------------------------------------------- the search

@pytest.mark.parametrize("name", ["identity", "sorted", "queries", "keys", "skew", "singular"])
@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("k", [1, 5, 32, 500, 600])
def test_search_returns_the_native_top_k(name, config, k):
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, matrices(fit, keys)[name], [6, 4, 3, 0], G)
    want = idx.reference(q, w, k)
    assert same(idx.search(q, w, k, **CONFIGS[config]), want)
    assert torch.equal(want, IndexerIndex(keys, bits=4).reference(q, w, k))          # the same native scorer as the plain index


@pytest.mark.parametrize("config", list(CONFIGS))
def test_signed_heads_select_the_native_top_k(config):
    keys, q, w, fit = data(SIGNED)
    idx = TurnedIndexerIndex(keys, fit_axes("queries", fit, keys, G), [6, 4, 3, 0], G)
    assert same(idx.search(q, w, 48, **CONFIGS[config]), idx.reference(q, w, 48))


@pytest.mark.parametrize("config", list(CONFIGS))
def test_ties_go_to_the_lower_id(config):
    keys, q, w, fit = data()
    q = q.clone()
    q[0] = keys[9] * 0.5                                              # every head points at the three exact copies 9, 11, 40
    idx = TurnedIndexerIndex(keys, fit_axes("queries", fit, keys, G), [6, 4, 3, 2], G)
    for k in (1, 2, 3, 5):
        sel = idx.search(q, w, k, ordered=True, **CONFIGS[config])
        assert torch.equal(sel.ids, idx.reference(q, w, k))
        assert sel.ids[0, :min(k, 3)].tolist() == [9, 11, 40][:min(k, 3)]


@pytest.mark.parametrize("config", list(CONFIGS))
def test_masks_and_short_prefixes(config):
    keys, q, w, fit = data(m=7)
    idx = TurnedIndexerIndex(keys, fit_axes("queries", fit, keys, G), [6, 4, 2, 0], G)
    lengths = [0, 1, 3, 32, 33, 250, 500]                             # how many past keys each row may see
    valid = torch.arange(500)[None, :] < torch.tensor(lengths)[:, None]
    valid[5, ::3] = False
    sel = idx.search(q, w, 32, valid=valid, **CONFIGS[config])
    assert same(sel, idx.reference(q, w, 32, valid=valid))
    for m in range(7):
        chosen = sel.ids[m][sel.ids[m] >= 0]
        assert valid[m, chosen].all() and len(chosen) == min(32, int(valid[m].sum()))


@pytest.mark.parametrize("config", list(CONFIGS))
def test_queries_that_cannot_be_certified_fall_back_and_stay_exact(config):
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, fit_axes("queries", fit, keys, G), [6, 4, 3, 0], G)
    q = q.clone()
    q[1, 2, 5] = float("nan")
    q[3, 0, 0] = float("inf")
    q[4] = 3e38
    sel = idx.search(q, w, 32, **CONFIGS[config])
    assert sel.fallback.tolist() == [False, True, False, True, True, False]
    assert same(sel, idx.reference(q, w, 32))
    assert (sel.n_exact[sel.fallback] == idx.n).all()


def test_all_equal_and_zero_keys():
    g = torch.Generator().manual_seed(5)
    q, w = torch.randn(3, 4, 64, generator=g), torch.ones(3, 4)
    v = torch.linalg.qr(torch.randn(64, 64, generator=g, dtype=torch.float64))[0]
    for keys in (torch.randn(1, 64, generator=g).expand(40, 64).contiguous(), torch.zeros(40, 64)):
        idx = TurnedIndexerIndex(keys, v, [6, 4, 0, 0], G)
        assert idx.search(q, w, 7, ordered=True).ids.tolist() == [list(range(7))] * 3


def test_keys_that_cannot_be_certified_are_refused_when_the_index_is_built():
    keys, q, w, fit = data()
    v = fit_axes("queries", fit, keys, G)
    for bad in (float("inf"), float("nan")):
        k = keys.clone()
        k[3, 5] = bad
        with pytest.raises(ValueError):
            TurnedIndexerIndex(k, v, 4, G)


# ---------------------------------------------------------------------------------------------------- the tests of the tests

def test_without_the_radius_of_the_groups_that_are_not_stored_the_interval_fails():
    keys, q, w, fit = data()
    v = fit_axes("queries", fit, keys, G)
    idx = TurnedIndexerIndex(keys, v, [5, 3, 0, 0], G)
    unread = torch.zeros(24, 64, dtype=torch.float64)
    unread[:, 2 * G:] = torch.randn(24, 2 * G, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    hidden = (unread @ torch.linalg.inv(v)).float().reshape(6, 4, -1)
    assert enclosed(idx, hidden, w, "subsets")
    idx.radius[:, 2:] = 0
    assert not enclosed(idx, hidden, w, "subsets") and not enclosed(idx, hidden, w, "independent")


def test_without_the_radius_of_a_stored_group_the_answer_goes_wrong():
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, fit_axes("queries", fit, keys, G), [3, 2, 2, 2], G)
    ref = idx.reference(q, w, 32)
    idx.radius.zero_()
    assert any(not same(idx.search(q, w, 32, **c), ref) for c in CONFIGS.values())


def test_without_the_residual_a_matrix_that_is_not_a_rotation_breaks_the_interval():
    keys, q, w, fit = data()
    idx = TurnedIndexerIndex(keys, matrices(fit, keys)["singular"], 8, G)            # V = 0: u = 0 and the whole key is the residual
    assert enclosed(idx, q, w, "subsets")
    idx.resid.zero_()
    assert not enclosed(idx, q, w, "subsets")


# ---------------------------------------------------------------------------------------------------- fitting and accounting

def test_axes_and_plans():
    keys, q, w, fit = data()
    assert fit_axes("identity", fit, keys, G) is None
    for kind in AXES[1:]:
        v = fit_axes(kind, fit, keys, G)
        assert tuple(v.shape) == (64, 64) and torch.isfinite(v).all()
        assert torch.allclose(v.T @ v, torch.eye(64, dtype=torch.float64), atol=1e-9)
        bits = plan(fit, keys, v, G, 2.5)
        assert len(bits) == 4 and sum(bits) <= 10 and all(b == 0 or 2 <= b <= 8 for b in bits)
    assert sorted(fit_axes("sorted", fit, keys, G).argmax(0).tolist()) == list(range(64))
    with pytest.raises(ValueError):
        fit_axes("random", fit, keys, G)


def test_bytes_are_counted_like_the_plain_copy():
    keys, q, w, fit = data()
    plain = IndexerIndex(keys, bits=4, group=G)
    assert plain.row_bytes == 64 * 4 // 8 + 4 * 2 + 4 + 2 and plain.extra_bytes == 0
    same_layout = TurnedIndexerIndex(keys, None, 4, G)
    assert same_layout.row_bytes == plain.row_bytes + 2 and same_layout.extra_bytes == 0          # two more norms per key
    assert TurnedIndexerIndex(keys, None, [8, 4, 0, 0], G).row_bytes == (16 + 2 + 1) + (8 + 2 + 1) + 1 + 1 + 4
    v = fit_axes("queries", fit, keys, G)
    assert TurnedIndexerIndex(keys, v, 4, G).extra_bytes == 8 * 64 * 64
    assert TurnedIndexerIndex(keys, v.float().double(), 4, G).extra_bytes == 4 * 64 * 64
    assert TurnedIndexerIndex(keys, fit_axes("sorted", fit, keys, G), 4, G).extra_bytes == 2 * 64
