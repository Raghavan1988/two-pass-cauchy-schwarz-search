"""
Exact top-k of indexer scores  t = sum_h w_h relu(q_h . k)  with the first pass in turned axes and its own number of bits for
each group of turned dimensions: tpc/rotated.py's first pass under the certificates of tpc/indexer/certificates.py.

For any d x d matrix V and the stored FP64 numbers u (the computed k V), each head's dot product is, in real arithmetic,

    q_h . k  =  z~_h . u_hat  +  z~_h . (u - u_hat)  +  (z_h - z~_h) . u  +  q_h . (k - V u)          z_h = V^T q_h

with z~_h the FP32 numbers the first pass uses for z_h and u_hat the low-bit copy of u. So with the computed screen dot a_h

    |q_h . k - a_h|  <=  sum_g ||z~_hg|| ||u_g - u_hat_g||  +  eps_h
    eps_h  =  1.01 d 2^-24 ||z~_h|| ||u_hat||  +  ||z_h - z~_h|| ||u||  +  ||q_h|| ||k - V u||  +  d 2^-148

which is the form tpc/indexer/certificates.py expects: a radius per group and a per-head remainder. The joint bounds carry over
because turning is linear: for a set S of heads with weights w_h >= 0,

    sum_{h in S} w_h (q_h . k)  =  sum_S w_h (z~_h . u_hat)  +  (sum_S w_h z~_h) . (u - u_hat)  +  sum_S w_h [(z_h - z~_h) . u + q_h . (k - V u)]

The middle term is bounded per group through the norm of the summed turned query, as before; the last by sum_S w_h times the
second and third part of eps_h (triangle inequality); the first is within sum_S w_h times the first and fourth part of eps_h
of sum_S w_h a_h.
So `Screen` is filled with the turned queries, the turned radii and eps_h, and `independent`, `joint_subsets`, `joint_active` and
`finish` run unchanged. As in tpc/rotated.py, nothing is assumed about V: it only decides how wide the interval is. A group
with 0 bits is not stored and its whole length is its radius.

The native scorer and the second pass are those of tpc/indexer: survivors are scored with the original q and keys. Keys with a
gain (the DeepSeek-like format) are not supported here.

    TurnedIndexerIndex(keys, v, bits, group)     .search / .bounds / .reference as IndexerIndex; v = None is the identity.
                                                 .extra_bytes: the matrix, read once per query: 4 d^2 if its entries are FP32
                                                 numbers, 8 d^2 otherwise, 2 d for a reordering, 0 for the identity
    fit_axes(kind, q_fit, keys, group)           V from other queries and keys than the ones searched
    plan(q_fit, keys, v, group, average)         bits per group for an average number of bits per value

PyTorch reference: it counts work and models bytes. It supports no claim about time.
"""
from __future__ import annotations

import torch

from tpc.arith import ieee, version

from tpc.bounds import SCREEN_UNIT, group_norms
from tpc.indexer import certificates as cert
from tpc.indexer.reference import ARITH, native_error
from tpc.indexer.search import IndexerIndex
from tpc.rotated import RotatedIndex, plan_bits, principal_axes

AXES = ("identity", "sorted", "queries", "keys", "product")


@ieee
def fit_axes(kind: str, q_fit: torch.Tensor, keys: torch.Tensor, group: int) -> torch.Tensor | None:
    """
    V [d, d] in FP64 from fit queries [F, H, d] and fit keys [N, d]; None for the identity.
      sorted    no turning: the stored dimensions reordered by RMS of the queries times RMS of the keys, strongest first
      queries   principal directions of the queries' uncentred second moment (all heads pooled), strongest first
      keys      the same of the keys
      product   directions that are strong in both queries and keys. The direct choice, the eigenvectors of Sq^1/2 Sk Sq^1/2
                mapped back through Sq^-1/2, is not orthogonal, so an orthogonal stand-in is used: the eigenvectors of
                Sq + Sk after each is scaled to unit trace
    `group` is not used by any kind so far.
    """
    if kind not in AXES:
        raise ValueError(f"unknown axes {kind!r}: one of {AXES}")
    if kind == "identity":
        return None
    f, k = q_fit.double().reshape(-1, q_fit.shape[-1]), keys.double()
    if kind == "sorted":
        order = (f.square().mean(0).sqrt() * k.square().mean(0).sqrt()).argsort(descending=True)
        return torch.eye(f.shape[1], dtype=torch.float64, device=f.device)[:, order]
    if kind == "queries":
        return principal_axes(f)
    if kind == "keys":
        return principal_axes(k)
    sq, sk = f.T @ f, k.T @ k
    return torch.linalg.eigh(sq / sq.trace() + sk / sk.trace())[1].flip(1)


@ieee
def plan(q_fit: torch.Tensor, keys: torch.Tensor, v: torch.Tensor | None, group: int, average: float, floor: int = 0) -> list[int]:
    """Bits per group, by the mean length of the fit queries in the group times the RMS of the fit keys in it (tpc/rotated.py)."""
    return plan_bits(q_fit.reshape(-1, q_fit.shape[-1]), keys, v, group, average, floor)


class TurnedIndexerIndex(IndexerIndex):
    @ieee
    def __init__(self, keys: torch.Tensor, v: torch.Tensor | None = None, bits: int | list[int] = 4, group: int = 16):
        """keys [N, d]: the values the native key cache holds (FP32-representable). v: any finite d x d matrix, or None."""
        # no super().__init__(): the parent would build the plain low-bit copy of the keys, which the turned copy replaces
        self.keys, self.gain = keys, None
        self._seen = (version(keys), None)
        self.n, self.d = keys.shape
        self.rot = RotatedIndex(keys, v, bits, group, arith=ARITH)
        self.group, self.bits = group, self.rot.bits
        if v is None:
            self.extra_bytes = 0                                      # first-pass bytes read once per query, not once per key
        elif bool(((v == 0) | (v == 1)).all()) and bool((v.sum(0) == 1).all()) and bool((v.sum(1) == 1).all()):
            self.extra_bytes = 2 * self.d                             # a reordering: one index per dimension
        else:
            self.extra_bytes = self.d * self.d * (4 if bool((v.float().double() == v.double()).all()) else 8)
        self.radius = self.rot.radius.double()
        self.hnorm, self.unorm = self.rot.hnorm.double(), self.rot.unorm.double()
        self.wnorm, self.resid = self.rot.wnorm.double(), self.rot.resid.double()

    @ieee
    def screen(self, q: torch.Tensor, w: torch.Tensor) -> cert.Screen:
        if q.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("the screen needs IEEE FP32: set torch.backends.cuda.matmul.allow_tf32 = False")
        self.fresh()
        m, h, d = q.shape
        zt, dz = self.rot.turned(q.reshape(m * h, d))                 # z~ in FP32 and a bound on ||V^T q - z~||, per head
        a = (zt @ self.rot.hat.t()).reshape(m, h, -1).double()
        zt = zt.reshape(m, h, d)
        zg, zn = group_norms(zt, self.group)
        _, qn = group_norms(q, self.group)
        eps = (1.01 * d * SCREEN_UNIT * zn[..., None] * self.hnorm[None, None, :] + dz.reshape(m, h)[..., None] * self.unorm[None, None, :]
               + qn[..., None] * self.resid[None, None, :]) * (1 + 2.0**-30) + d * 2.0**-148
        rho = (zg @ self.radius.t() + eps) * (1 + 2.0**-30)
        slack = native_error(d, h) * (w.double().abs() * qn).sum(1)[:, None] * self.wnorm[None, :]
        return cert.Screen(a, rho, eps, w.double(), zt.double(), zg, self.radius, slack, None, self.group)

    @property
    def row_bytes(self) -> float:
        """Packed layout, counted as tpc/quantize.py counts the plain copy: codes, an FP16 scale per stored group, a byte per
        radius (every group, stored or not), and a byte for each of the four norms a key carries here (two in the plain copy)."""
        return float(sum(b * self.group // 8 + (2 if b else 0) + 1 for b in self.bits) + 4)
