"""The turned kernel (tpc/head/turned.py): its packed bound encloses the native score (CPU), and the kernel equals the full rescore (GPU)."""
import pytest
import torch

from tpc.head.kernel import BOUND_UP, GROUP, slack
from tpc.head.turned import axes, pack_turned, query_columns, turn


def codes(h, n: int, stored: int, k: int) -> torch.Tensor:
    """The 4-bit copy Q in FP64 [N, K]: stored groups from the packed words and scales, zero in the unread groups."""
    word = h.q.to(torch.int32).transpose(1, 2).reshape(-1, stored, 1, 32)[:n] & 0xFFFF
    s = h.s.double().transpose(1, 2).reshape(-1, stored, 1)[:n]
    u = torch.cat([(word >> (4 * p)) & 15 for p in range(4)], 2)
    q = torch.zeros(n, k, dtype=torch.float64)
    q[:, :stored * GROUP] = ((u - 8).double().reshape(n, stored, GROUP) * s).reshape(n, -1)
    return q


def data(n=256, k=384, m=24, seed=0, spread=1.0):
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64, generator=g))[0]
    power = torch.logspace(0, -3 * spread, k, dtype=torch.float64)                 # a few directions carry most of the energy
    make = lambda r: ((torch.randn(r, k, dtype=torch.float64, generator=g) * power) @ basis.T).to(torch.bfloat16)      # noqa: E731
    return make(n).contiguous(), make(m), make(200)


def gap(w, v, stored, x, drop=None):
    """max over queries and rows of |native - screen| - bound, with the screen in FP64 (so its own rounding is left out). <= 0 is sound."""
    n, k = w.shape
    g = k // GROUP
    h = pack_turned(w, v, stored, block_n=16)
    e = h.e[:n].double().clone()
    if drop is not None:
        e[:, drop] = 0                                                # a mutant: this term of the bound is removed
    z, dz = turn(x, v, v.abs())
    cols, z16 = query_columns(x, z, dz, h.e_unit, g, slack(k))
    screen = z16.double() @ codes(h, n, stored, k).T
    bound = cols.double() @ e.T                                       # the kernel multiplies this by BOUND_UP for its TF32 dot only
    worst = float("-inf")
    for native in (x.double() @ w.double().T, (x.float() @ w.float().T).double()):
        worst = max(worst, float(((native - screen).abs() - bound).max()))
    return worst, BOUND_UP


VS = {"fitted": lambda fit, k: axes(fit, even=False), "fitted and evened": lambda fit, k: axes(fit, even=True),
      "identity": lambda fit, k: torch.eye(k), "zeros": lambda fit, k: torch.zeros(k, k),
      "not a rotation": lambda fit, k: torch.randn(k, k, generator=torch.Generator().manual_seed(3)) * 0.2,
      "large": lambda fit, k: axes(fit) * 300.0}


@pytest.mark.parametrize("name", list(VS))
@pytest.mark.parametrize("stored", [1, 2, 3])
def test_bound_encloses_the_native_score_for_any_matrix(name, stored):
    w, x, fit = data()
    v = VS[name](fit, w.shape[1])
    for scale in (1.0, 2.0**-30, 2.0**20):
        worst, _ = gap(w, v, stored, (x.float() * scale).to(torch.bfloat16))
        assert worst <= 0, (name, stored, scale, worst)


def test_bound_encloses_for_queries_along_the_rounding_error_and_in_the_unread_groups():
    w, x, fit = data(seed=1)
    k = w.shape[1]
    v = axes(fit)
    h = pack_turned(w, v, 1, block_n=16)
    u = w.double() @ v.double()
    lost = (u - codes(h, len(w), 1, k)) @ torch.linalg.pinv(v.double())           # x with V^T x close to u - Q: the worst direction
    tail = torch.zeros(8, k, dtype=torch.float64)
    tail[:, GROUP:] = torch.randn(8, k - GROUP, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    for q in (lost[:32], tail @ torch.linalg.pinv(v.double()), torch.zeros(2, k, dtype=torch.float64)):
        worst, _ = gap(w, v, 1, q.to(torch.bfloat16))
        assert worst <= 0, worst


def aimed(w, v, stored, where):
    """Queries for which Cauchy-Schwarz is tight: V^T x points along what the copy lost of a row, in the stored or in the unread groups."""
    k = w.shape[1]
    h = pack_turned(w, v, stored, block_n=16)
    lost = (w.double() @ v.double() - codes(h, len(w), stored, k))[:32].clone()
    if where == "stored":
        lost[:, stored * GROUP:] = 0
    else:
        lost[:, :stored * GROUP] = 0
    return (lost / lost.norm(dim=1, keepdim=True) * 8 @ v.double().T).to(torch.bfloat16)      # V is orthogonal up to rounding: V^T x = lost


@pytest.mark.parametrize("where,columns", [("unread", [1, 2]), ("stored", [0])])
def test_a_bound_without_one_of_its_terms_is_caught(where, columns):
    w, _, fit = data(seed=4, spread=0.3)
    v = axes(fit, even=False)
    x = aimed(w, v, 1, where)
    assert gap(w, v, 1, x)[0] <= 0
    assert gap(w, v, 1, x, drop=columns)[0] > 0, where


def test_a_bound_without_the_residual_is_caught_when_the_matrix_is_useless():
    w, x, fit = data(seed=4, spread=0.3)
    k = w.shape[1]
    v = torch.zeros(k, k)                                             # u = 0: the residual column carries the whole score
    assert gap(w, v, 1, x)[0] <= 0
    assert gap(w, v, 1, x, drop=[k // GROUP + 2])[0] > 0


def test_pack_refuses_what_it_cannot_certify():
    w, _, fit = data()
    k = w.shape[1]
    with pytest.raises(ValueError):
        pack_turned(w, torch.full((k, k), float("nan")), 1)
    with pytest.raises(ValueError):
        pack_turned(w, torch.eye(k), 0)
    with pytest.raises(ValueError):
        pack_turned(w, torch.eye(k).double(), 1)
    with pytest.raises(ValueError):
        pack_turned(w.float(), torch.eye(k), 1)


def test_reads_less_with_fewer_stored_groups():
    w, _, fit = data()
    v = axes(fit)
    sizes = [sum(t.numel() * t.element_size() for t in (h.q, h.s, h.e)) for h in (pack_turned(w, v, s, block_n=16) for s in (1, 2, 3))]
    assert sizes[0] < sizes[1] < sizes[2]
    assert sizes[1] - sizes[0] == len(w) * (GROUP // 2 + 2)                      # 4 bits per value and an FP16 scale per group


# ---- the kernel itself ----

def heads(w, v, stored, max_m=17):
    from tpc.head.kernel import TwoPassHead
    from tpc.head.turned import TurnedHead

    torch.backends.cuda.matmul.allow_tf32 = False
    return TurnedHead(w, v.cuda(), stored, max_m=max_m, block_n=16), TwoPassHead(w, max_m=max_m, block_n=16)


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(VS))
def test_kernel_returns_the_token_of_the_full_rescore_for_any_matrix(name):
    w, x, fit = data(n=4096, m=64, seed=5)
    w, x = w.cuda(), x.cuda()
    for stored in (1, 2, 3):
        turned, plain = heads(w, VS[name](fit, w.shape[1]), stored)
        for m in (1, 2, 7, 16, 17):
            for scale in (1.0, 2.0**-30, 2.0**20):
                q = (x[:m].float() * scale).to(torch.bfloat16).contiguous()
                want = plain(q, prune=False).clone()
                assert torch.equal(turned(q), want), (name, stored, m, scale)
                assert torch.equal(turned(q, prune=False), want)


@pytest.mark.gpu
def test_kernel_ties_go_to_the_lowest_id_and_duplicates_do_not_confuse_it():
    w, x, fit = data(n=4096, m=32, seed=6)
    w[1000:1016] = w[40:56]                                           # sixteen exact duplicates of earlier rows
    w, x = w.cuda().contiguous(), x.cuda()
    aimed = torch.cat([x, w[1000:1016].clone(), w[40:56].clone()])[:64].contiguous()      # queries whose best rows are the duplicated ones
    turned, plain = heads(w, axes(fit), 1, max_m=64)
    for q in (x.contiguous(), aimed, w[1000:1016].contiguous()):
        want = plain(q, prune=False).clone()
        got = turned(q)
        assert torch.equal(got, want)
    assert bool((turned(w[1000:1016].contiguous()) < 1000).all())    # the lower id of each duplicated pair


@pytest.mark.gpu
def test_kernel_prunes_on_data_with_a_few_strong_directions_and_not_with_a_useless_matrix():
    w, x, fit = data(n=65536, m=16, seed=7)
    w, x = w.cuda(), x.cuda().contiguous()
    good, _ = heads(w, axes(fit), 2)
    good(x)
    few = float(good.cnt[:16].sum(1).float().mean())
    useless, plain = heads(w, torch.zeros(w.shape[1], w.shape[1]), 2)
    assert torch.equal(useless(x), plain(x, prune=False))
    blocks = len(w) // 16
    assert few < 0.5 * blocks <= float(useless.cnt[:16].sum(1).float().mean())      # a matrix of zeros rules nothing out


@pytest.mark.gpu
def test_kernel_without_its_error_columns_returns_wrong_tokens():
    w, x, fit = data(n=4096, m=64, seed=8, spread=0.2)
    w, x = w.cuda(), x.cuda().contiguous()
    turned, plain = heads(w, axes(fit), 1, max_m=64)
    want = plain(x, prune=False).clone()
    assert torch.equal(turned(x), want)
    turned.h.e.zero_()                                                # the mutant: no error bound at all
    assert not torch.equal(turned(x), want)
