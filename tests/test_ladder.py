"""The middle level of tpc/head/ladder.py. CPU: the residual code, its error norms and the bound, in FP64. The kernel itself is
checked on a GPU at the end (marked gpu), by tpc/bench/ladder.py and by tpc/bench/head_adversarial.py --impl tpc.head.ladder."""
import pytest
import torch

from tpc.head.kernel import GROUP, SUB, pack, slack, unpack
from tpc.head.ladder import MID_S, MID_T, mid_reference, pack_mid, unpack_mid


def weights(n=208, k=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.03).to(torch.bfloat16)
    w[3] = 0
    w[5, 7] = 1.0                       # an outlier that dominates its group: the int4 copy clips, the residual cannot hold it
    w[9] = w[8]                         # a row stored twice: an exact tie
    w[11, :GROUP] = 2.0**-30            # a group of tiny values
    return w


@pytest.fixture(scope="module")
def both():
    h = pack(weights())
    return h, pack_mid(h)


def inputs(h, scale, seed=2):
    n, k = h.w.shape
    gen = torch.Generator().manual_seed(seed)
    err = (h.w.float() - unpack(h))[torch.randperm(n, generator=gen)[:64]]
    x = torch.cat([torch.randn(192, k, generator=gen) * 3, err * 4096, -err * 4096, h.w.float()[:32] * 64, torch.zeros(2, k)])
    return (x * scale).to(torch.bfloat16)


def test_the_residual_makes_the_copy_much_closer(both):
    h, mid = both
    w = h.w.double()
    first, second = (unpack(h).double() - w).norm(), (unpack_mid(h, mid) - w).norm()
    # 16 more levels would give 16x if the int4 copy had clipped nothing. It clips the tails of every group to lower its own
    # error, and a clipped weight's residual is outside what 4 bits hold at the fine step: about 7x on these weights
    assert second < first / 4
    usual = torch.ones(len(w), dtype=torch.bool)
    usual[5] = False
    assert (unpack_mid(h, mid) - w)[usual].norm() < (unpack(h).double() - w)[usual].norm() / 6
    assert (unpack_mid(h, mid)[3] == 0).all()


def test_stored_norms_never_understate_the_error_or_the_rounding_allowances(both):
    h, mid = both
    n, k = h.w.shape
    g = k // GROUP
    true = (unpack_mid(h, mid) - h.w.double()).reshape(n, g, GROUP).norm(dim=-1)
    stored = mid.e.double() * mid.e_unit.double()
    s = h.s.double().transpose(1, 2).reshape(-1, g)[:n]
    assert (stored[:, :g] >= true + MID_S * s + MID_T * mid.t.double()).all()
    assert (stored[:, g] >= h.w.double().norm(dim=1)).all()
    assert (mid.ratio[: g + 1].double() * h.e_unit[: g + 1].double() >= mid.e_unit[: g + 1].double()).all()      # the change of unit rounds up
    assert (mid.ratio[g + 1:] == 0).all()


@pytest.mark.parametrize("scale", [2.0**-100, 2.0**-30, 2.0**-17, 1e-3, 1.0, 300.0, 2.0**12, 2.0**20, 2.0**100])
def test_the_middle_bound_encloses_the_native_score(both, scale):
    h, mid = both
    x = inputs(h, scale)
    score, bound = mid_reference(h, mid, x)
    exact = x.double() @ h.w.double().t()
    assert ((exact - score).abs() <= bound).all()
    block_ub = (score + bound).reshape(len(x), -1, SUB).amax(-1)       # what the kernel stores per block: never under a score in it
    assert (block_ub >= exact.reshape(len(x), -1, SUB).amax(-1)).all()


def test_the_middle_bound_is_much_narrower_than_the_first(both):
    h, mid = both
    n, k = h.w.shape
    g = k // GROUP
    x = inputs(h, 1.0)[:192]
    norms = torch.zeros(len(x), 32, dtype=torch.float64)
    x16 = x.float().to(torch.float16).double()
    norms[:, :g] = x16.reshape(len(x), g, GROUP).norm(dim=-1) * 1.0001
    norms[:, g] = x.double().norm(dim=-1) * slack(k) + (x.double() - x16).norm(dim=-1) * 1.0001
    first = norms @ (h.e.double() * h.e_unit.double())[:n].t()
    second = mid_reference(h, mid, x)[1]
    usual = torch.ones(n, dtype=torch.bool)
    usual[5] = False
    assert (second[:, usual] < first[:, usual] / 4).all()


def test_a_middle_bound_without_error_norms_is_caught(both):
    """The mutant the enclosure test must catch: with the error norms of the residual removed, some score is outside its bound."""
    h, mid = both
    n, k = h.w.shape
    broken = pack_mid(h)
    broken.e[:, : k // GROUP] = 0
    x = inputs(h, 1.0)
    score, bound = mid_reference(h, broken, x)
    assert not ((x.double() @ h.w.double().t() - score).abs() <= bound).all()


def test_heads_that_are_exact_in_int4_have_a_zero_residual():
    gen = torch.Generator().manual_seed(1)
    s = torch.tensor(2.0**-6)
    w = (torch.randint(-7, 8, (64, 256), generator=gen).float() * s).to(torch.bfloat16)
    h = pack(w)
    mid = pack_mid(h)
    assert torch.equal(unpack_mid(h, mid).float(), w.float())


@pytest.mark.gpu
@pytest.mark.parametrize("flat", [False, True])
def test_ladder_head_equals_the_full_scan_and_the_two_pass_head(flat):
    from tpc.head.kernel import TwoPassHead
    from tpc.head.ladder import LadderHead

    g = torch.Generator().manual_seed(0)
    w = (torch.randn(8192, 512, generator=g) * 0.03).to(torch.bfloat16)
    pick = torch.randint(0, 8192, (96,), generator=g)
    # flat: inputs with no clear winner, so that the first pass leaves many blocks and the middle level has work to do
    h = (w[pick].float() * (2 if flat else 20) + torch.randn(96, 512, generator=g)).to(torch.bfloat16)
    w[[7, 1000]] = w[int(pick[0])].clone()                             # exact ties
    w, h = w.cuda(), h.cuda()
    ladder, plain = LadderHead(w), TwoPassHead(w)
    i, mid_blocks, native, native_plain = 0, 0, 0, 0
    for m in list(range(1, 17)):
        x = h[i:i + m] if i + m <= len(h) else h[:m]
        got = ladder(x).long().clone()
        native += int(ladder.cnt[:m].sum())
        mid_blocks += int(ladder.cnt_mid[:m].sum())
        assert torch.equal(got, ladder(x, prune=False).long())
        assert torch.equal(got, plain(x).long())
        native_plain += int(plain.cnt[:m].sum())
        i += m
    assert mid_blocks == native_plain                                  # the middle level reads exactly what the first pass left
    assert native <= native_plain
    if flat:
        assert native < native_plain / 2
    ladder.mid = False
    assert torch.equal(ladder(h[:16]).long(), plain(h[:16]).long()) and int(ladder.cnt[:16].sum()) == int(plain.cnt[:16].sum())
