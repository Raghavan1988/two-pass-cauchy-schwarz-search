"""The bit allocation and the mixed-width copy behind the `rotate` and `cascade` probes of tpc.bench.head_bits."""
import torch

from tpc.bench.head_bits import LEVELS, _pack, allocate


def test_allocation_keeps_the_budget_and_favours_heavy_groups():
    weight = [10, 3, 2, 1.5, 1, 1, 0.8, 0.6, 0.5, 0.4]
    for total in (20, 25, 30, 40):
        bits = allocate(weight, total)
        assert sum(bits) <= total and set(bits) <= set(LEVELS)
        assert bits == sorted(bits, reverse=True)                 # weights fall, so the bits must not rise
    assert allocate(weight, 80) == [8] * 10                       # enough for the widest level everywhere
    assert allocate(weight, 1) == [0] * 10                        # not enough for the narrowest level


def test_allocation_with_a_minimum_and_with_fixed_widths():
    weight = [10, 3, 2, 1.5, 1, 1, 0.8, 0.6, 0.5, 0.4]
    floor = allocate(weight, 25, LEVELS[1:])
    assert min(floor) == 2 and sum(floor) >= 20
    assert set(allocate(weight, 25, (0, 2, 4, 8))) <= {0, 2, 4, 8}


def test_mixed_width_copy_encloses_the_score():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(64, 32, generator=g)
    bits, group = [4, 2, 0, 8], 8
    hat, rad, per_token = _pack(w, bits, group)
    assert hat.shape == w.shape and rad.shape == (64, 4)
    assert (hat[:, 16:24] == 0).all()                             # a group with 0 bits is not stored
    assert per_token == (4 + 2 + 1) + (2 + 2 + 1) + (0 + 0 + 1) + (8 + 2 + 1) + 2
    x = torch.randn(200, 32, generator=g).double()
    err = (x @ (w.double() - hat.double()).T).abs()
    bound = x.reshape(200, 4, group).norm(dim=2) @ rad.double().T
    assert (err <= bound).all()
    hat4, rad4, _ = _pack(w, [4] * 4, group)
    assert (rad4[:, 2] < rad[:, 2]).all() and (rad[:, 3] < rad4[:, 3]).all()   # 0 bits is looser than 4, 8 bits tighter
