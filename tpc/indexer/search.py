"""
Exact top-k of indexer scores by two passes, in plain PyTorch. The four configurations a pruning study compares:

    native                                           reference(): score every key natively
    method="seeded",   bound="independent"           per-head bound, native re-score of everything not ruled out
    method="interval", bound="joint"                 joint bound on every key, winners certified without a native score
    method="interval", bound="joint", joint_on="undecided"
                                                     per-head bound first, the joint bound only where that left a key undecided

`ordered=False` (the default here) returns the selected set with ids ascending, which is what attention consumes. An equal
set does not by itself make downstream attention bit-identical: the consumer must also not depend on the order.

`synthetic()` makes test tensors. They exercise the code and show how pruning depends on the data. They are not evidence of
pruning on a real model: that needs queries and keys captured from one.
"""
from __future__ import annotations

import torch

from tpc.arith import ieee, unchanged, version

from tpc import select
from tpc.indexer import certificates as cert
from tpc.indexer.reference import ARITH, KEY_BYTES, Preset, native_keys, native_scores
from tpc.quantize import quantize


def as_set(ids: torch.Tensor) -> torch.Tensor:
    """Each row's ids ascending, the -1 padding last."""
    big = torch.iinfo(torch.int64).max
    out = ids.masked_fill(ids < 0, big).sort(1).values
    return out.masked_fill(out == big, -1)


class IndexerIndex:
    @ieee
    def __init__(self, keys: torch.Tensor, gain: torch.Tensor | None = None, bits: int = 4, group: int = 32, bound_group: int | None = None):
        """keys [N, d]: the values the native key cache holds (FP32-representable). gain [N] >= 0 or None."""
        if gain is not None and not bool((gain >= 0).all()):          # also catches NaN: the bounds multiply interval ends by it
            raise ValueError("gain must be >= 0 for every key (the bounds of tpc/indexer/certificates.py assume it)")
        self.keys, self.gain = keys, gain
        self._seen = (version(keys), version(gain))
        self.n, self.d = keys.shape
        self.proxy = quantize(keys, bits, group, bound_group)
        self.hat = self.proxy.dequant()

    def fresh(self) -> None:
        unchanged(self.keys, self._seen[0], "the keys")
        unchanged(self.gain, self._seen[1], "the gains")

    @classmethod
    def from_raw(cls, raw: torch.Tensor, preset: Preset, **kw) -> "IndexerIndex":
        return cls(*native_keys(raw, preset.key_format), **kw)

    @ieee
    def native(self, q, w, ids=None) -> torch.Tensor:
        """Native scores [M, C] of the given keys (all keys when ids is None)."""
        self.fresh()
        gain = self.gain if self.gain is None or ids is None else self.gain[ids]
        return native_scores(q, w, self.keys if ids is None else self.keys[ids], gain)

    @ieee
    def reference(self, q, w, k: int, valid=None) -> torch.Tensor:
        """The full native scan: ids [M, k], best first, -1 padded."""
        return select.reference(lambda m, ids: self.native(q[m:m + 1], w[m:m + 1], ids)[0], len(q), self.n, k, valid=valid, device=self.keys.device)

    @ieee
    def screen(self, q, w) -> cert.Screen:
        """The first pass and what the certificates need from it. A subclass with another first pass overrides this."""
        self.fresh()
        return cert.screen(q, w, self.proxy, self.hat, self.gain)

    @property
    def row_bytes(self) -> float:
        """First-pass bytes per key in a packed layout."""
        return self.proxy.screen_bytes / self.n

    extra_bytes = 0                                                   # first-pass bytes read once per query, not once per key

    @ieee
    def bounds(self, q, w, bound: str = "joint"):
        """(lo, hi, ok) for every key, rounded like a native score."""
        s = self.screen(q, w)
        lo, hi = cert.independent(s)
        kind = cert.pick(bound, s)
        if kind != "independent":
            jl, jh = cert.BOUNDS[kind](s)
            lo, hi = torch.maximum(lo, jl), torch.minimum(hi, jh)
        lo, hi = cert.finish(s, lo, hi)
        lo, hi = ARITH.round(lo), ARITH.round(hi)                     # the rounding to FP32 can overflow: check after it
        return lo, hi, torch.isfinite(lo).all(1) & torch.isfinite(hi).all(1)

    @ieee
    def search(self, q, w, k: int, method: str = "interval", bound: str = "joint", joint_on: str = "all", batch: int | None = None,
               valid=None, ordered: bool = False, rows: int = 4) -> select.Selection:
        """q [M, H, d], w [M, H]. `rows` query rows are screened at a time to bound memory."""
        if method not in ("seeded", "interval") or joint_on not in ("all", "undecided"):
            raise ValueError(f"unknown method {method!r} or joint_on {joint_on!r}")
        parts = []
        for i in range(0, len(q), rows):
            qc, wc = q[i:i + rows], w[i:i + rows]
            s = self.screen(qc, wc)
            kind, tighten = cert.pick(bound, s), None
            lo, hi = cert.independent(s)
            if kind != "independent" and joint_on == "all":
                jl, jh = cert.BOUNDS[kind](s)
                lo, hi = torch.maximum(lo, jl), torch.minimum(hi, jh)
            elif kind != "independent":
                def tighten(m, c, s=s, kind=kind):
                    sub = s.take(m, c)
                    tl, th = cert.finish(sub, *cert.BOUNDS[kind](sub))
                    return ARITH.round(tl)[0], ARITH.round(th)[0]
            lo, hi = cert.finish(s, lo, hi)
            lo, hi = ARITH.round(lo), ARITH.round(hi)
            ok = torch.isfinite(lo).all(1) & torch.isfinite(hi).all(1)    # after the rounding to FP32, which can overflow
            native = lambda m, ids, qc=qc, wc=wc: self.native(qc[m:m + 1], wc[m:m + 1], ids)[0]            # noqa: E731
            v = None if valid is None else valid[i:i + rows]
            if method == "seeded":
                part = select.seeded(lo, hi, s.guess(), native, k, tighten=tighten, valid=v, ok=ok)
                if not ordered:
                    part.ids = as_set(part.ids)
                parts.append(part)
            else:
                parts.append(select.interval(lo, hi, native, k, batch=batch, tighten=tighten, valid=v, ok=ok, ordered=ordered))
        return select.Selection(*(torch.cat([getattr(p, f) for p in parts]) for f in ("ids", "n_exact", "n_reject", "n_accept", "n_tight", "fallback")))

    def bytes_per_key(self, key_format: str) -> tuple[float, float]:
        """(native bytes, first-pass bytes) per key in a packed layout."""
        return self.d * KEY_BYTES[key_format], self.row_bytes


def synthetic(preset: Preset, n: int, m: int, seed: int = 0, structure: float = 0.0, topics: int = 64, device: str = "cpu"):
    """
    Raw keys [n, d], queries [m, H, d] and head weights [m, H] with unit RMS, as after a normalisation layer.

    structure = 0   keys and queries are independent random directions: the k-th score sits in the dense middle of the
                    distribution, the hardest case for any bound.
    structure > 0   each key mixes one of `topics` shared directions with noise and each query looks for one topic, so
                    on-topic keys stand out. Topic sizes are uneven (a power law), so the k-th key is not always at a gap.
    Head weights are ones, or signed normal draws for presets whose weights can be negative.
    """
    g = torch.Generator().manual_seed(seed)
    d, h = preset.dim, preset.heads
    unit = lambda v: v / v.square().mean(-1, keepdim=True).sqrt()                                # noqa: E731
    topic = unit(torch.randn(topics, d, generator=g))
    share = 1.0 / torch.arange(1, topics + 1).float()
    mix, rest = structure, (1 - structure**2) ** 0.5
    keys = unit(mix * topic[torch.multinomial(share, n, replacement=True, generator=g)] + rest * torch.randn(n, d, generator=g))
    want = topic[torch.multinomial(share, m, replacement=True, generator=g)]
    q = unit(mix * want[:, None, :] + rest * torch.randn(m, h, d, generator=g))
    w = torch.randn(m, h, generator=g) * h**-0.5 if preset.signed else torch.ones(m, h)
    if preset.key_format.startswith("fp8"):
        q = q.to(torch.float8_e4m3fn).float()                         # FP8 paths quantize the query too
    return keys.to(device), q.to(device), w.to(device)
