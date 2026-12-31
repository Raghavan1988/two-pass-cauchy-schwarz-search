"""
The two-pass top-1 kernel of tpc/head/kernel.py with its first pass in turned axes, where it reads only the leading groups.

Why: in the axes fitted to the queries (tpc/rotated.py) a few groups of dimensions carry most of each query. The first pass
then stores 4 bits for the first `stored` groups of 128 turned dimensions and nothing for the rest, so it reads
stored / G of the bytes of the plain 4-bit first pass. What the unread groups could add is bounded, per row, like everything else.

The second pass and the native scorer are those of tpc/head/kernel.py, untouched: survivors are scored with the original x and
w, in the rescore kernel's arithmetic. So the result is the same token as `TwoPassHead(w)(x, prune=False)`, whatever V is.

The bound (derivation with every term in docs/METHOD.md, "The turned kernel"). V is any finite K x K FP32 matrix; it need not
be a rotation. u = w V is defined as the FP64 numbers computed at build time, Q is the 4-bit copy of u in the stored groups and
zero elsewhere, z = V^T x in real arithmetic, z~ what FP32 computes for it, z16 its FP16 copy. In real arithmetic

    x . w  =  z16 . Q  +  z16 . (u - Q)  +  (z - z16) . u  +  x . (w - V u)

    screen - z16 . Q        rounding inside the screen: ROUND * scale_g * ||z16_g|| per stored group   (as in kernel.py: same code)
                            and the sum of the group terms: within SLACK * ||z16|| * ||Q||
    z16 . (u - Q)           <= sum over stored groups ||z16_g|| * ||u_g - Q_g||  +  sum over unread groups ||z16_g|| * ||u_g||
    (z - z16) . u           <= (||z - z~|| + ||z~ - z16||) * ||u||
                               ||z - z~|| <= || 1.01 K 2^-24 (|x| |V|) + K 2^-149 ||      FP32 matrix product, any order of summation
    x . (w - V u)           <= ||x|| * ||w - V u||, the residual measured at build time with the rounding of measuring it
    native - x . w          <= SLACK * ||x|| * ||w||                                          the FP32 sum of the exact score

The kernel's bound is a dot product of 32 numbers per query with 32 uint8 numbers per row (kernel.py). Columns here:
    0 .. G-1   ||z16_g||                         x   ||u_g - Q_g|| + ROUND * scale_g (stored)   or   ||u_g|| (unread)
    G          SLACK ||x||                       x   ||w||            (the seed kernel reads this pair for its floor, as before)
    G+1        ||z - z~|| + ||z~ - z16|| + SLACK ||z16||     x   ||u|| + ||u - Q||   (at least ||u|| and at least ||Q||)
    G+2        ||x||                             x   ||w - V u||
Every norm is rounded up, the uint8 values are rounded up, and BOUND_UP covers the TF32 dot, as in kernel.py.

A poor V (not orthogonal, badly fitted, even all zeros) makes the bound wide and the search slow. It cannot make it wrong.

    axes(fit, even=...)      V from calibration queries: their principal directions, most energy first. `even` then mixes the
                             dimensions inside each group of 128 with a fixed random rotation, so that one scale per group fits
    TurnedHead(w, v, stored) the kernel; call it like TwoPassHead

Limits: those of kernel.py, and K / 128 + 3 <= 32. Needs torch.backends.cuda.matmul.allow_tf32 = False (the turn is FP32).
ROUND, SLACK, BOUND_UP and the factors below are part of the proof: a smaller value needs a new derivation and a passing gate.
"""
from __future__ import annotations

from tpc.head.kernel import BOUND_UP, GROUP, ROUND, SEED_BLOCK, SUB, W_MIN, X_HI, X_LO, Head, _kernels, slack

EXTRA = 3                          # columns after the G groups: ||w||, ||u|| + ||u - Q||, ||w - V u||
U64 = 2.0**-53
TURN = 1.01 * 2.0**-24             # FP32 dot of K terms, any order: K * TURN * sum |x_i v_i| (K <= 4096, so 1 / (1 - K u) < 1.01)


def axes(fit, even: bool = True, seed: int = 0):
    """K x K in FP32; column j is the j-th new axis. Fitted to `fit` only: never to the queries that are searched later."""
    import torch

    from tpc.rotated import principal_axes

    v = principal_axes(fit)
    if even:
        k = v.shape[1]
        g = torch.Generator().manual_seed(seed)
        mix = torch.zeros(k, k, dtype=torch.float64)
        for i in range(0, k - k % GROUP, GROUP):
            mix[i:i + GROUP, i:i + GROUP] = torch.linalg.qr(torch.randn(GROUP, GROUP, dtype=torch.float64, generator=g))[0]
        for i in range(k - k % GROUP, k):
            mix[i, i] = 1.0
        v = v @ mix.to(v.device)
    return v.float().contiguous()


def pack_turned(w, v, stored: int, block_n: int = 64, rows: int = 8192) -> Head:
    """The first-pass data: 4-bit codes of u = w V for the first `stored` groups, and the error columns of the bound above."""
    import torch

    if w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_contiguous():
        raise ValueError(f"weights must be a contiguous (row-major) BF16 matrix [N, K]; got {tuple(w.shape)} {w.dtype}")
    n, k = w.shape
    g = k // GROUP
    if k % GROUP or g + EXTRA > 32:
        raise ValueError(f"K = {k} must be a multiple of {GROUP} with at most {32 - EXTRA} groups")
    if n % SUB or block_n % SUB:
        raise ValueError(f"N = {n} and block_n = {block_n} must be multiples of {SUB}")
    if not 1 <= stored <= g:
        raise ValueError(f"stored = {stored} must be between 1 and {g}")
    if tuple(v.shape) != (k, k) or v.dtype != torch.float32 or not bool(torch.isfinite(v).all()):
        raise ValueError("V must be a finite K x K FP32 matrix")
    v64 = v.double().to(w.device)
    absv = v64.abs()
    qs, ss, es = [], [], []
    for part in w.split(rows):                                        # keeps the FP64 temporaries small
        w64 = part.double()
        u = w64 @ v64                                                 # u is defined as these FP64 numbers; its quality is measured next
        res = (w64 - u @ v64.T).abs()                                 # computed w - V u ...
        res = res + 1.01 * (k + 1) * U64 * (w64.abs() + (u.abs() @ absv.T) * (1 + 2.0**-40))      # ... plus what computing it lost
        f = u[:, :stored * GROUP].reshape(-1, stored, GROUP)
        peak = f.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        best_q, best_s, best_e = None, None, None
        for clip in (1.0, 0.9, 0.8, 0.7, 0.6):
            s = (peak * clip / 7).to(torch.float16).double()          # the scale as the screen will read it
            q = (f / s).round().clamp(-7, 7)
            e = (q * s - f).square().sum(-1, keepdim=True)
            if best_q is None:
                best_q, best_s, best_e = q, s, e
            else:
                better = e < best_e
                best_q, best_s, best_e = torch.where(better, q, best_q), torch.where(better, s, best_s), torch.minimum(e, best_e)
        word = (best_q + 8).to(torch.int32).reshape(-1, stored, 4, 32)
        word = word[:, :, 0] | word[:, :, 1] << 4 | word[:, :, 2] << 8 | word[:, :, 3] << 12
        qs.append(torch.where(word > 32767, word - 65536, word).to(torch.int16).reshape(-1, stored, 32))
        ss.append(best_s[..., 0].to(torch.float16))
        err = best_e[..., 0].sqrt()                                   # ||u_g - Q_g||, stored groups
        tail = u[:, stored * GROUP:].reshape(len(part), g - stored, GROUP).square().sum(-1).sqrt()      # ||u_g||, unread groups: Q_g = 0
        miss = (err.square().sum(-1) + tail.square().sum(-1)).sqrt()  # ||u - Q||
        es.append(torch.cat([err * 1.0001 + ROUND * best_s[..., 0], tail * 1.0001, w64.square().sum(-1, keepdim=True).sqrt() * 1.01,
                             ((u.square().sum(-1).sqrt() + miss) * 1.01)[:, None], res.square().sum(-1, keepdim=True).sqrt() * 1.0001], 1))
    e = torch.cat(es)
    if not torch.isfinite(e).all() or not all(torch.isfinite(s.float()).all() for s in ss):
        raise ValueError("values that are NaN, infinite or too large for an FP16 scale cannot be certified")
    if float(e[:, g].max()) < W_MIN * 1.01:                           # column g is ||w|| * 1.01, as in kernel.py
        raise ValueError(f"the largest row norm of these weights is below {W_MIN:g}: outside the range the bound is derived for")
    unit = (e.amax(0) / 255).clamp_min(1e-30).float()                 # FP32, as the kernel reads it
    e8 = (e / unit.double()).ceil().clamp(0, 255).to(torch.uint8)     # rounded up; the largest value of a column is 255 or 256 -> 255 ...
    if bool(((e8.double() * unit.double()) < e * (1 - 2.0**-20)).any()):   # ... so check that no value lost anything to the clamp
        unit = unit * (1 + 2.0**-18)
        e8 = (e / unit.double()).ceil().clamp(0, 255).to(torch.uint8)
        if bool(((e8.double() * unit.double()) < e * (1 - 2.0**-20)).any()):
            raise ValueError("an error column does not fit its uint8 scale")
    cols, pad = 32 - e8.shape[1], -n % block_n                        # pad to 32 columns, and to whole tiles
    F = torch.nn.functional.pad
    q = F(torch.cat(qs), (0, 0, 0, 0, 0, pad)).reshape(-1, block_n, stored, 32).transpose(1, 2).contiguous()
    sc = F(torch.cat(ss), (0, 0, 0, pad)).reshape(-1, block_n, stored).transpose(1, 2).contiguous()
    return Head(w, q, sc, F(e8, (0, cols, 0, pad)), F(unit, (0, cols)))


def turn(x, v, absv):
    """z~ = x V in FP32 [M, K], and an upper bound [M] on ||V^T x - z~|| (FP32 product of K terms, in any order, with underflow)."""
    import torch

    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("the turn needs IEEE FP32: set torch.backends.cuda.matmul.allow_tf32 = False")
    with torch.autocast(x.device.type, enabled=False):                # under autocast the product would run in BF16 or FP16
        xf, k = x.float(), x.shape[1]
        z = xf @ v.float()
        dz = (xf.abs() @ absv.float()) * (k * TURN * 1.001) + k * 2.0**-149   # 1.001: the FP32 sum of |x| |V| is itself up to K u short
        return z.contiguous(), dz.square().sum(-1).add(1.0e-30).sqrt() * 1.001


def query_columns(x, z, dz, unit, g: int, slack_k: float):
    """The 32 query-side numbers of the bound, in PyTorch, as `turned_prep` computes them (tests and CPU checks only)."""
    import torch

    f = z.float()
    c = f.clamp(-65504.0, 65504.0).to(torch.float16).float()
    xn = (x.float().square().sum(-1) + 1.0e-30).sqrt()
    out = torch.zeros(len(x), 32, device=x.device)
    out[:, :g] = c.reshape(len(x), g, GROUP).square().sum(-1).sqrt() * 1.0001 * unit[:g]
    out[:, g] = xn * slack_k * unit[g]
    out[:, g + 1] = ((dz + ((f - c).square().sum(-1) + 1.0e-30).sqrt()) * 1.001 + (c.square().sum(-1) + 1.0e-30).sqrt() * slack_k) * unit[g + 1]
    out[:, g + 2] = xn * 1.001 * unit[g + 2]
    return out, c


_T = None


def _turned():
    global _T
    if _T is not None:
        return _T
    import triton
    import triton.language as tl

    @triton.jit
    def turned_prep(x_ptr, z_ptr, dz_ptr, unit_ptr, x16_ptr, sum_ptr, norm_ptr, sx, K, G: tl.constexpr, GS: tl.constexpr,
                    GROUP: tl.constexpr, SLACK: tl.constexpr, X_LO: tl.constexpr, X_HI: tl.constexpr):
        # one program per row: the FP16 copy of the turned query, its sum per stored group, and the 32 query-side numbers of
        # the bound (module docstring). 1e-30 inside the roots: squares below 1e-38 underflow, so a sum of them can read as zero
        m = tl.program_id(0)
        total = 0.0
        lost = 0.0
        ztotal = 0.0
        for g in range(G):
            offs = g * GROUP + tl.arange(0, GROUP)
            x = tl.load(x_ptr + m * sx + offs).to(tl.float32)
            total += tl.sum(x * x, axis=0)
            f = tl.load(z_ptr + m * K + offs)
            z16 = tl.clamp(f, -65504.0, 65504.0).to(tl.float16)
            tl.store(x16_ptr + m * K + offs, z16)
            c = z16.to(tl.float32)
            d = f - c
            lost += tl.sum(d * d, axis=0)
            cc = tl.sum(c * c, axis=0)
            ztotal += cc
            tl.store(norm_ptr + m * 32 + g, tl.sqrt(cc) * 1.0001 * tl.load(unit_ptr + g))
        for g in range(GS):                                               # the screen reads these groups only
            offs = g * GROUP + tl.arange(0, GROUP)
            tl.store(sum_ptr + m * GS + g, tl.sum(tl.load(x16_ptr + m * K + offs).to(tl.float32), axis=0))
        xn = tl.sqrt(total + 1.0e-30)
        tl.store(norm_ptr + m * 32 + G, xn * SLACK * tl.load(unit_ptr + G))
        tl.store(norm_ptr + m * 32 + G + 1, ((tl.load(dz_ptr + m) + tl.sqrt(lost + 1.0e-30)) * 1.001 + tl.sqrt(ztotal + 1.0e-30) * SLACK)
                 * tl.load(unit_ptr + G + 1))
        tl.store(norm_ptr + m * 32 + G + 2, xn * 1.001 * tl.load(unit_ptr + G + 2))
        for g in range(G + 3, 32):
            tl.store(norm_ptr + m * 32 + g, 0.0)
        # outside the supported range of kernel.py (too small, too large, NaN) the first column becomes infinite: every token
        # has a nonzero code there, so every block of the row is rescored
        inside = (total >= X_LO) & (total <= X_HI)
        tl.store(norm_ptr + m * 32, tl.where(inside, tl.load(norm_ptr + m * 32), float("inf")))

    _T = turned_prep
    return _T


class TurnedHead:
    """
    Reusable buffers, the turn in PyTorch, and five launches: this module's prep, then kernel.py's screen, seed, rescore and pick.
    Held like TwoPassHead (see its docstring): the weights and the axes must not change after construction, the returned buffers
    are overwritten by the next call, and one head serves one CUDA stream at a time.
    """

    def __init__(self, w, v, stored: int, max_m: int = 16, block_n: int = 64, chunk: int = 32, num_warps: int = 4):
        import torch

        self.h = pack_turned(w, v, stored, block_n)
        self.v = v.float().to(w.device).contiguous()
        self.absv = self.v.abs()
        self.n, self.k = w.shape
        self.g, self.stored = self.k // GROUP, stored
        self.slack, self.floor_slack = slack(self.k), 1.0
        self.block_n, self.chunk, self.num_warps, self.max_m = block_n, chunk, num_warps, max_m
        self.tiles, self.subs = -(-self.n // block_n), self.n // SUB
        self.chunks = -(-self.subs // chunk)
        if self.tiles > SEED_BLOCK:
            raise ValueError("too many tiles for the seed kernel")
        self.seed_bk = next(b for b in (512, 256, 128) if self.k % b == 0)
        self.rescore_bk = next(b for b in (256, 128) if self.k % b == 0)
        f = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=w.device)        # noqa: E731
        self.x16, self.sum, self.norm = f(max_m, self.k, t=torch.float16), f(max_m, stored), f(max_m, 32)
        self.top, self.idx = f(max_m, self.tiles), f(max_m, self.tiles, t=torch.int32)
        self.ub, self.floor = f(max_m, self.subs), f(max_m)
        self.best, self.tok, self.cnt = f(max_m, self.chunks), f(max_m, self.chunks, t=torch.int32), f(max_m, self.chunks, t=torch.int32)
        self.out, self.score, self.seed = f(max_m, t=torch.int32), f(max_m), f(max_m, t=torch.int32)

    @property
    def bytes_read(self) -> int:
        """First-pass codes, scales and bound columns per call (rescoring comes on top). The K x K turn is read once per batch."""
        return sum(t.numel() * t.element_size() for t in (self.h.q, self.h.s, self.h.e))

    def __call__(self, x, prune: bool = True):
        """x: bf16 [M, K]. Returns int32 [M] ids (a view of an internal buffer). prune=False rescores every block: the reference."""
        import torch

        m, k = x.shape
        if k != self.k or m > self.max_m or x.stride(1) != 1 or x.dtype != torch.bfloat16:
            raise ValueError(f"x {tuple(x.shape)} {x.dtype} does not fit this head (bf16, K {self.k}, max M {self.max_m})")
        if m == 0:
            return self.out[:0]
        _, screen, seed, rescore, pick = _kernels()
        h, g, sx = self.h, self.g, x.stride(0)
        z, dz = turn(x, self.v, self.absv)
        _turned()[(m,)](x, z, dz, h.e_unit, self.x16, self.sum, self.norm, sx, k, G=g, GS=self.stored, GROUP=GROUP, SLACK=self.slack,
                         X_LO=X_LO, X_HI=X_HI)
        screen[(self.tiles, -(-m // 16))](self.x16, self.sum, self.norm, h.q, h.s, h.e, self.top, self.idx, self.ub, m, self.n, k,
                                         self.tiles, self.subs, G=self.stored, BN=self.block_n, SUB=SUB, GROUP=GROUP, BOUND_UP=BOUND_UP,
                                         num_warps=self.num_warps)
        seed[(m,)](x, h.w, self.norm, h.e, self.top, self.idx, self.floor, self.seed, sx, self.tiles, self.n, K=k, G=g, BLOCK=SEED_BLOCK,
                   BK=self.seed_bk, FLOOR_SLACK=self.floor_slack)
        if not prune:
            self.floor[:m] = float("-inf")
        rescore[(m, self.chunks)](x, h.w, self.ub, self.floor, self.seed, self.best, self.tok, self.cnt, sx, self.subs, self.chunks, K=k,
                                 CHUNK=self.chunk, SUB=SUB, BK=self.rescore_bk)
        block = 1 << (self.chunks - 1).bit_length()
        pick[(m,)](self.best, self.tok, self.out, self.score, self.chunks, self.n, BLOCK=block)
        return self.out[:m]
