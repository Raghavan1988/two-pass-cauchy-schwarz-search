"""CPU-only checks of greedy speculative verification (tpc/spec.py)."""
import torch

from tpc.linear import LinearIndex
from tpc.spec import accepted_prefix, verify


def setup(n=3000, k=256, m=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16)
    x = (w[torch.randint(0, n, (m,), generator=g)].float() * 30 + torch.randn(m, k, generator=g)).to(torch.bfloat16)
    idx = LinearIndex(w)
    return idx, x, idx.reference(x, 1)[:, 0]


def test_accepted_prefix_stops_at_the_first_wrong_token():
    t = torch.tensor([5, 6, 7, 8, 9])
    assert accepted_prefix(t, torch.tensor([5, 6, 7, 8, -1])).n_accepted == 4            # all right: the bonus row follows
    assert accepted_prefix(t, torch.tensor([5, 6, 0, 8, -1])).n_accepted == 2
    assert accepted_prefix(t, torch.tensor([1, 6, 7, 8, -1])).n_accepted == 0
    v = accepted_prefix(t, torch.tensor([5, 6, 0, 8, -1]))
    assert v.accept.tolist() == [True, True, False, True, False]                           # a row with no draft is never accepted
    assert accepted_prefix(t[:0], t[:0]).n_accepted == 0


def test_targets_are_exact_whatever_the_draft_says():
    idx, x, truth = setup()
    wrong = (truth + 1) % idx.n
    none = torch.full_like(truth, -1)
    mixed = torch.where(torch.arange(len(truth)) % 3 == 1, wrong, truth)
    mixed[-1] = -1
    for draft in (truth, wrong, none, mixed):
        for leaders in (True, False):
            v = verify(idx, x, draft, leaders=leaders)
            assert torch.equal(v.target, truth) and not v.stats.fallback.any()
            assert torch.equal(v.accept, (draft == truth) & (draft >= 0))
    assert verify(idx, x, truth).n_accepted == len(truth)
    assert verify(idx, x, mixed).n_accepted == 1
    assert verify(idx, x, wrong).n_accepted == 0


def test_a_draft_token_outside_the_vocabulary_is_ignored_not_trusted():
    idx, x, truth = setup(m=4)
    v = verify(idx, x, torch.tensor([-1, -1, -1, -1]), leaders=False)
    assert torch.equal(v.target, truth)


def test_a_right_draft_alone_prunes_like_the_leaders_and_a_wrong_one_costs_more():
    idx, x, truth = setup(m=12)
    with_leaders = verify(idx, x, truth).stats.n_exact
    draft_only = verify(idx, x, truth, leaders=False).stats.n_exact
    wrong_only = verify(idx, x, (truth + 1) % idx.n, leaders=False).stats.n_exact
    assert (draft_only <= with_leaders).all()                         # the true maximum is the best floor there is
    assert wrong_only.sum() > draft_only.sum()
