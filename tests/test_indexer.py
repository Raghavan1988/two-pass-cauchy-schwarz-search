"""CPU-only checks of the sparse-attention indexer: native scorer, the three bounds, exact selection (tpc/indexer/)."""
from fractions import Fraction

import pytest
import torch

from tpc.indexer import IndexerIndex, native_keys, native_scores, synthetic
from tpc.indexer import certificates as cert
from tpc.indexer.reference import Preset
from tpc.indexer.search import as_set

# Small versions of the presets in tpc/indexer/reference.py. QSA: the Qwen-like shape (one key per block of tokens, a few
# unsigned heads). DSA: the DeepSeek-like shape (one key per token, many signed heads).
QSA_S = Preset("qsa-small", heads=4, dim=64, topk=32, key_format="fp8", signed=False, unit="block")
BF16_S = Preset("qsa-bf16-small", heads=4, dim=64, topk=32, key_format="bf16", signed=False, unit="block")
DSA_S = Preset("dsa-small", heads=12, dim=64, topk=48, key_format="fp8_scaled", signed=True, unit="token")
PRESETS = {p.name: p for p in (QSA_S, BF16_S, DSA_S)}
CONFIGS = {                                                           # the four configurations of a pruning study
    "independent+rescore": dict(method="seeded", bound="independent"),
    "joint+certified": dict(method="interval", bound="joint"),
    "joint-on-undecided": dict(method="interval", bound="joint", joint_on="undecided"),
    "joint+rescore": dict(method="seeded", bound="joint", joint_on="undecided"),
}


def make(preset, n=600, m=5, seed=0, structure=0.5, bits=4, **kw):
    raw, q, w = synthetic(preset, n, m, seed=seed, structure=structure, topics=8)
    return IndexerIndex.from_raw(raw, preset, bits=bits, **kw), q, w


def same(sel, ref):
    """A selection (any order) against the reference (best first)."""
    return torch.equal(as_set(sel.ids), as_set(ref))


# ---------------------------------------------------------------------------------------------------- native scorer

def test_native_score_matches_exact_arithmetic():
    g = torch.Generator().manual_seed(1)
    q, w = torch.randn(2, 3, 16, generator=g), torch.tensor([[1.0, -0.5, 2.0], [0.25, 1.5, -1.0]])
    keys, gain = torch.randn(9, 16, generator=g), torch.tensor([1.0, 2.0, 0.5, 4.0, 1.0, 0.25, 8.0, 1.0, 2.0])
    got = native_scores(q, w, keys, gain)
    for m in range(2):
        for i in range(9):
            exact = Fraction(0)
            for h in range(3):
                dot = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(q[m, h], keys[i]))
                exact += Fraction(float(w[m, h])) * max(dot, 0)
            exact *= Fraction(float(gain[i]))
            assert abs(Fraction(float(got[m, i])) - exact) <= abs(exact) * Fraction(1, 2**23) + Fraction(1, 2**120)


def test_a_score_has_the_same_bits_however_it_is_reached():
    idx, q, w = make(DSA_S, n=300)
    full = idx.native(q, w)
    ids = torch.tensor([0, 7, 8, 131, 299])
    assert torch.equal(idx.native(q, w, ids), full[:, ids])
    assert torch.equal(native_scores(q, w, idx.keys, idx.gain, budget=1 << 12), full)             # other chunking
    assert torch.equal(idx.native(q[2:3], w[2:3]), full[2:3])                                     # other batch


def test_relu_and_signed_weights_are_applied_per_head():
    q = torch.zeros(1, 2, 32)
    q[0, 0, 0], q[0, 1, 1] = 1.0, 1.0
    keys = torch.zeros(3, 32)
    keys[0, 0], keys[1, 1], keys[2, 0], keys[2, 1] = 2.0, 3.0, -5.0, 4.0
    assert native_scores(q, torch.tensor([[1.0, -1.0]]), keys).tolist() == [[2.0, -3.0, -4.0]]


@pytest.mark.parametrize("fmt", ["bf16", "fp8", "fp8_scaled"])
def test_native_key_formats(fmt):
    raw = torch.randn(50, 64, generator=torch.Generator().manual_seed(2)) * torch.logspace(-3, 3, 50)[:, None]
    keys, gain = native_keys(raw, fmt)
    assert keys.dtype == torch.float32 and torch.isfinite(keys).all()
    if fmt == "bf16":
        assert gain is None and torch.equal(keys, keys.to(torch.bfloat16).float())
    else:
        assert torch.equal(keys, keys.to(torch.float8_e4m3fn).float()) and keys.abs().max() <= 448
    if fmt == "fp8_scaled":
        assert torch.equal(torch.log2(gain), torch.log2(gain).round())                            # powers of two
        assert ((keys * gain[:, None] - raw).abs() <= raw.abs().amax(1, keepdim=True) / 8).all()
    with pytest.raises(ValueError):
        native_keys(raw, "int3")


# ---------------------------------------------------------------------------------------------------- bounds

@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("bound", ["independent", "subsets", "active", "joint"])
@pytest.mark.parametrize("preset", list(PRESETS))
def test_interval_encloses_the_native_score(preset, bound, bits):
    p = PRESETS[preset]
    if bound == "subsets" and (p.signed or p.heads > cert.MAX_SUBSET_HEADS):
        pytest.skip("the subset bound needs few heads and non-negative weights")
    for structure in (0.0, 0.7):
        idx, q, w = make(p, structure=structure, bits=bits)
        lo, hi, ok = idx.bounds(q, w, bound)
        r = idx.native(q, w)
        assert ok.all() and (lo <= r).all() and (r <= hi).all()


@pytest.mark.parametrize("group,bound_group", [(64, 64), (32, 32), (16, 8), (64, 16)])
def test_interval_holds_for_other_groupings(group, bound_group):
    idx, q, w = make(DSA_S, group=group, bound_group=bound_group)
    lo, hi, ok = idx.bounds(q, w, "active")
    r = idx.native(q, w)
    assert ok.all() and (lo <= r).all() and (r <= hi).all()


@pytest.mark.parametrize("preset,kind", [("qsa-small", "subsets"), ("qsa-small", "active"), ("qsa-bf16-small", "subsets"), ("dsa-small", "active")])
def test_joint_bounds_are_never_wider_than_the_per_head_bound(preset, kind):
    idx, q, w = make(PRESETS[preset], structure=0.3)
    s = cert.screen(q, w, idx.proxy, idx.hat, idx.gain)
    il, ih = cert.independent(s)
    jl, jh = cert.BOUNDS[kind](s)
    tol = 1e-9 * (ih - il).abs().max()
    assert (jh <= ih + tol).all() and (jl >= il - tol).all()
    assert (jh - jl).mean() < 0.95 * (ih - il).mean()                 # and tighter where it matters


def test_the_subset_bound_refuses_signed_weights_and_many_heads():
    idx, q, w = make(DSA_S)
    s = cert.screen(q, w, idx.proxy, idx.hat, idx.gain)
    with pytest.raises(ValueError, match="joint_active"):
        cert.joint_subsets(s)
    assert cert.pick("joint", s) == "active"
    idx, q, w = make(QSA_S)
    assert cert.pick("joint", cert.screen(q, w, idx.proxy, idx.hat, idx.gain)) == "subsets"
    w[0, 1] = -1.0
    assert cert.pick("joint", cert.screen(q, w, idx.proxy, idx.hat, idx.gain)) == "active"


def test_more_bits_give_narrower_intervals():
    widths = []
    for bits in (4, 6, 8):
        idx, q, w = make(QSA_S, bits=bits)
        lo, hi, _ = idx.bounds(q, w, "joint")
        widths.append(float((hi.double() - lo.double()).mean()))
    assert widths[0] > 2 * widths[1] > 4 * widths[2]


# ---------------------------------------------------------------------------------------------------- exact selection

@pytest.mark.parametrize("k", [1, 5, 32, 599, 600, 607])
@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_configuration_selects_the_native_top_k(preset, config, k):
    idx, q, w = make(PRESETS[preset])
    sel = idx.search(q, w, k, **CONFIGS[config])
    ref = idx.reference(q, w, k)
    assert same(sel, ref) and not sel.fallback.any()
    assert (sel.ids[:, min(k, idx.n):] == -1).all() and (sel.ids[:, :min(k, idx.n)] >= 0).all()


@pytest.mark.parametrize("bits", [5, 8])
@pytest.mark.parametrize("structure", [0.0, 0.9])
def test_selection_is_exact_at_other_precisions_and_data(bits, structure):
    for p in PRESETS.values():
        idx, q, w = make(p, bits=bits, structure=structure, seed=3)
        for c in CONFIGS.values():
            assert same(idx.search(q, w, p.topk, **c), idx.reference(q, w, p.topk))


def test_ordered_output_is_best_first():
    idx, q, w = make(QSA_S)
    for c in CONFIGS.values():
        assert torch.equal(idx.search(q, w, 32, ordered=True, **c).ids, idx.reference(q, w, 32))


def test_boundary_first_batches_change_nothing_but_the_work():
    idx, q, w = make(BF16_S, bits=6)
    ref = idx.reference(q, w, 32)
    whole = idx.search(q, w, 32, method="interval", bound="joint")
    stepped = idx.search(q, w, 32, method="interval", bound="joint", batch=8)
    assert same(whole, ref) and same(stepped, ref)
    assert (stepped.n_exact <= whole.n_exact).all()


@pytest.mark.parametrize("config", list(CONFIGS))
def test_ties_go_to_the_lower_id(config):
    idx, q, w = make(QSA_S, n=200)
    best = int(idx.reference(q[:1], w[:1], 1)[0, 0])
    keys = idx.keys.clone()
    keys[[11, 150, 199]] = keys[best].clone()                              # four exact copies of row 0's best key
    tied = IndexerIndex(keys, idx.gain, bits=4)
    copies = sorted({best, 11, 150, 199})
    for k in (1, 2, 3, 4, 6):
        sel = tied.search(q, w, k, ordered=True, **CONFIGS[config])
        assert torch.equal(sel.ids, tied.reference(q, w, k))
        assert sel.ids[0, :min(k, 4)].tolist() == copies[:min(k, 4)]


@pytest.mark.parametrize("config", list(CONFIGS))
def test_all_equal_zero_and_extreme_keys(config):
    g = torch.Generator().manual_seed(5)
    q, w = torch.randn(3, 4, 64, generator=g), torch.ones(3, 4)
    same_key = torch.randn(1, 64, generator=g).expand(40, 64).contiguous()
    for keys in (same_key, torch.zeros(40, 64)):
        idx = IndexerIndex(keys, bits=4)
        assert idx.search(q, w, 7, ordered=True, **CONFIGS[config]).ids.tolist() == [list(range(7))] * 3
    keys = torch.randn(300, 64, generator=g)
    keys[::7] = 0
    keys[3::11] *= 2.0**10
    keys[5::13] *= 2.0**-20
    idx = IndexerIndex(keys.to(torch.bfloat16).float(), bits=4)
    for k in (1, 10, 64):
        assert same(idx.search(q, w, k, **CONFIGS[config]), idx.reference(q, w, k))


@pytest.mark.parametrize("config", list(CONFIGS))
def test_masks_and_short_prefixes(config):
    idx, q, w = make(DSA_S, n=400, m=7)
    lengths = [0, 1, 3, 48, 49, 250, 400]                              # how many past keys each row may see
    valid = torch.arange(400)[None, :] < torch.tensor(lengths)[:, None]
    valid[5, ::3] = False                                             # and a ragged mask
    sel = idx.search(q, w, 48, valid=valid, **CONFIGS[config])
    assert same(sel, idx.reference(q, w, 48, valid=valid))
    for m in range(7):
        chosen = sel.ids[m][sel.ids[m] >= 0]
        assert valid[m, chosen].all() and len(chosen) == min(48, int(valid[m].sum()))


@pytest.mark.parametrize("config", list(CONFIGS))
def test_queries_that_cannot_be_certified_fall_back_and_stay_exact(config):
    idx, q, w = make(BF16_S, m=6)
    q[1, 2, 5] = float("nan")
    q[3, 0, 0] = float("inf")
    q[4] = 3e38                                                       # the FP32 screen overflows; the FP64 scorer does not
    sel = idx.search(q, w, 32, **CONFIGS[config])
    assert sel.fallback.tolist() == [False, True, False, True, True, False]
    assert same(sel, idx.reference(q, w, 32))
    assert (sel.n_exact[sel.fallback] == idx.n).all()                 # a fallback is a full scan, and is counted


def test_keys_too_large_to_certify_are_refused_when_the_index_is_built():
    keys = torch.randn(20, 64, generator=torch.Generator().manual_seed(6))
    for bad in (2.0**20, float("inf"), float("nan")):
        k = keys.clone()
        k[3, 5] = bad
        with pytest.raises(ValueError, match="cannot be certified"):
            IndexerIndex(k)


def test_counts_add_up():
    idx, q, w = make(QSA_S, bits=6)
    a = idx.search(q, w, 32, method="interval", bound="joint")
    assert (a.n_exact + a.n_reject + a.n_accept == idx.n).all()
    b = idx.search(q, w, 32, method="seeded", bound="independent")
    assert (b.n_exact + b.n_reject == idx.n).all() and not b.n_accept.any()
    c = idx.search(q, w, 32, method="interval", bound="joint", joint_on="undecided")
    assert (c.n_tight <= idx.n).all() and c.n_tight.sum() > 0
    assert (c.n_exact + c.n_reject + c.n_accept == idx.n).all()


def test_winners_can_be_certified_without_a_native_score():
    raw, q, w = synthetic(QSA_S, 600, 5, seed=0, structure=0.9, topics=8)
    idx = IndexerIndex.from_raw(raw, QSA_S, bits=8)
    sel = idx.search(q, w, 16, method="interval", bound="joint")
    assert same(sel, idx.reference(q, w, 16)) and sel.n_accept.sum() > 0


def test_without_the_error_norms_the_answer_goes_wrong():
    """The test of the tests: a certificate that claims no error must be caught by the comparisons above."""
    idx, q, w = make(QSA_S, structure=0.0)
    ref = idx.reference(q, w, 32)
    idx.proxy.radius.zero_()
    assert any(not same(idx.search(q, w, 32, **c), ref) for c in CONFIGS.values())


def test_unknown_options_are_refused():
    idx, q, w = make(QSA_S, n=100)
    with pytest.raises(ValueError):
        idx.search(q, w, 4, method="approximate")
    with pytest.raises(ValueError):
        idx.search(q, w, 4, joint_on="some")


@pytest.mark.parametrize("method", ["seeded", "interval"])
def test_a_bound_that_overflows_in_fp32_never_lets_a_masked_key_win(method):
    """A bound that is finite in FP64 and infinite once rounded to FP32. Key 0 is masked and must not be returned."""
    idx = IndexerIndex(torch.ones(3, 128), bits=4)
    q, w = torch.full((1, 1, 128), 1e10), torch.full((1, 1), -1e30)
    valid = torch.tensor([[False, True, True]])
    want = idx.reference(q, w, 1, valid=valid)
    sel = idx.search(q, w, 1, method=method, valid=valid)
    assert want.tolist() == [[1]] and sel.ids.tolist() == [[1]]
    assert sel.fallback.tolist() == [True] and sel.n_reject.tolist() == [0]      # not certified: a counted full scan of the valid keys
    assert sel.n_exact.tolist() == [2]


@pytest.mark.parametrize("method", ["seeded", "interval"])
def test_selection_excludes_masked_ids_by_id_not_by_score(method):
    """Directly on tpc/select.py: a non-finite interval end on a valid candidate means a fallback, and the counts never go negative."""
    from tpc import select

    score = torch.tensor([[5.0, 1.0, 4.0, 3.0, 2.0, 0.5]])
    valid = torch.tensor([[False, True, True, True, True, True]])                # the best candidate is masked
    native = lambda m, ids: score[m, ids]                                         # noqa: E731
    for lo, hi, fall in ((score - 0.6, score + 0.6, False), (torch.full_like(score, float("-inf")), score + 0.6, True),
                         (score - 0.6, torch.full_like(score, float("nan")), True)):
        args = (lo, hi, score, native, 2) if method == "seeded" else (lo, hi, native, 2)
        sel = getattr(select, method)(*args, valid=valid)
        assert sorted(sel.ids[0].tolist()) == [2, 3] and sel.fallback.tolist() == [fall]
        assert int(sel.n_reject) >= 0 and int(sel.n_exact) + int(sel.n_reject) + int(sel.n_accept) <= 5
    lo, hi = score - 0.1, score + 0.1                                             # tight ends: masked id 0 is never counted as ruled out
    sel = select.interval(lo, hi, native, 2, valid=valid)
    assert sel.ids.tolist() == [[2, 3]] and int(sel.n_reject) == 3 and int(sel.n_accept) == 2
