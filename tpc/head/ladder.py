"""
The two-pass head of tpc/head/kernel.py with a middle level: four more bits per weight, read only for the blocks the first
pass could not rule out. Same answer as that kernel, by the same argument: a block is skipped only on a certified `ub < floor`.

    screen   as in kernel.py, and it keeps its score of every token
    seed     as in kernel.py
    mid      for every 16-token block with ub >= floor: the kept screen score plus x . R_i, where R is a 4-bit code of what
             the int4 copy lost (W - Q), with its own FP16 scale per 128 weights. That score is within a much smaller bound
             of the native one, so most such blocks now fall under the floor. The block's upper bound is replaced by the
             smaller of the two
    rescore  as in kernel.py, on the upper bounds the middle level left
    pick     as in kernel.py

Why: on text where many tokens score close to the best one (translation, some languages) the first pass leaves hundreds or
thousands of blocks per row, and the BF16 rows of those blocks become most of the time (headstages-20270101-193220-dad99d).
A block costs the middle level 16 x (K / 2 + 2 G + 32) bytes plus 64 for the kept scores, against 16 x 2 K bytes of BF16 rows:
about a quarter. The first pass is unchanged apart from one store, and so is the answer on rows where it already leaves little.

Native scorer: the same as kernel.py's. `head(x, prune=False)` skips the middle level and rescores every block with the rescore
kernel, and that full scan is what "exact" is measured against. `mid=False` makes the head behave as kernel.py's.

The middle bound, term by term (docs/METHOD.md, section 10, has the derivation; tests/test_ladder.py and
tpc/bench/head_adversarial.py --impl tpc.head.ladder attack it). For token i, with x16 the FP16 copy of x, Q the int4 copy
and R the residual code:

    |x . W_i - mid_i| <= sum_g (||W_ig - Q_ig - R_ig|| + MID_S * s_ig + MID_T * t_ig) * ||x16_g||
                        + (SLACK * ||x|| + ||x - x16||) * ||W_i||                                  then times BOUND_UP

  quantization   W - Q - R, measured in FP64 from the codes and scales as stored, rounded up into one byte.
  MID_S          everything the kept screen score can be off by, in units of s_ig * ||x16_g||: the screen's own rounding
                 (ROUND = 0.005, kernel.py) and the G additions that put the residual terms on top of it. Each addition is off
                 by at most u = 2^-24 of its partial sum, and the screen's share of a partial sum is at most
                 sum_g 7 sqrt(128) s_ig ||x16_g||: 31 * 79.2 u = 1.5e-4. MID_S = 0.0055.
  MID_T          rounding of the residual terms, in units of t_ig * ||x16_g||. Products of an FP16 value and a code of at most
                 8 are exact in FP32. Their sum over 128 dimensions, in any order, is off by at most 127 u * sum|x c|
                 <= 127 * 8 sqrt(128) u = 6.9e-4. The product with t and the G additions add (1 + 31) * 8 sqrt(128) u = 1.7e-4.
                 MID_T = 0.002.
  last column    as in kernel.py: x is read in FP16, and the rescore adds K products in FP32.
  BOUND_UP       the middle bound is a plain FP32 dot of 32 non-negative terms with one more product per term for the change of
                 unit: about 70 roundings of 2^-24 each. kernel.py's factor of 1.003 is kept, though 1.00001 would do.
Rows outside the supported range (kernel.py: X_LO, X_HI) have an infinite bound in both levels and are scanned whole. A NaN
never lowers a bound: the smaller of the two is taken with `new < old`, which is false for a NaN.

The residual code: c = round((W - Q) / t) in [-8, 7], t the best of a few FP16 scales per group by squared error (s / 16,
which just holds the residual of a weight the int4 copy did not clip, and fractions of the largest residual of the group). Where the
int4 copy clipped an outlier the residual is outside that range and the error stays large: the bound is then wide for that
token, never wrong, because the error norm is measured from the stored codes.

Extra memory: N x K / 2 bytes of residual codes, N x (2 G + 32) bytes of scales and error norms, and 4 bytes per token and
row of the batch for the kept scores. MID_S, MID_T and BOUND_UP are part of the proof, like ROUND and SLACK.

`pack_mid()` is pure PyTorch and runs on the CPU (tests/test_ladder.py), and so does `mid_reference()`.
"""
from __future__ import annotations

from dataclasses import dataclass

from tpc.head import kernel as base
from tpc.head.kernel import BOUND_UP, GROUP, ROUND, SUB, Head, pack, slack, unpack  # noqa: F401  (the adversarial suite reads them here)

MID_S = 0.0055                    # what the kept screen score can be off by, per s * ||x_g|| (derivation above); ROUND is part of it
MID_T = 0.002                     # rounding of the residual terms, per t * ||x_g|| (derivation above)
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)


@dataclass
class Mid:
    r: object                     # [N, G, 32] int16, four nibbles each (c + 8), element j of a group in nibble j // 32 of word j % 32
    t: object                     # [N, G]     fp16 scale of the residual code
    e: object                     # [N, 32]    uint8 error norms of W - Q - R per group, rounded up; column G holds ||w|| as in Head.e
    e_unit: object                # [32]       fp32 value of one uint8 step per column
    ratio: object                 # [32]       fp32, e_unit / Head.e_unit rounded up: turns the first pass's row norms into this unit


def rows_of(h: Head, a: int, b: int):
    """The int4 copy of rows a to b in FP64, and its scales [rows, G]: what the screen scores, exactly."""
    import torch

    n, k = h.w.shape
    g = k // GROUP
    word = h.q.transpose(1, 2).reshape(-1, g, 1, 32)[a:b].to(torch.int32) & 0xFFFF
    s = h.s.transpose(1, 2).reshape(-1, g)[a:b].double()
    u = torch.cat([(word >> (4 * p)) & 15 for p in range(4)], 2)
    return (u - 8).double().reshape(b - a, g, GROUP) * s[:, :, None], s


def pack_mid(h: Head) -> Mid:
    import torch

    n, k = h.w.shape
    g = k // GROUP
    D = torch.float64
    rs, ts, es = [], [], []
    for a in range(0, n, 16384):
        part = h.w[a:a + 16384]
        q, s = rows_of(h, a, a + len(part))
        d = part.to(D).reshape(-1, g, GROUP)
        f = d - q                                                     # what the int4 copy lost; exact in FP64
        peak = f.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        best_c, best_t, best_e = None, None, None
        # candidates: the step that just holds an unclipped residual (s / 16), and fractions of the largest residual
        for t in [s[:, :, None] / 16] + [peak * clip / 8 for clip in CLIPS]:
            t = t.to(torch.float16).to(D).clamp_min(2.0**-24)                       # never zero: the smallest FP16 number
            c = (f / t).round().clamp(-8, 7)
            e = (c * t - f).square().sum(-1, keepdim=True)
            if best_c is None:
                best_c, best_t, best_e = c, t, e
            else:
                better = e < best_e
                best_c, best_t, best_e = torch.where(better, c, best_c), torch.where(better, t, best_t), torch.minimum(e, best_e)
        u = (best_c + 8).to(torch.int32).reshape(-1, g, 4, 32)
        word = u[:, :, 0] | u[:, :, 1] << 4 | u[:, :, 2] << 8 | u[:, :, 3] << 12
        rs.append(torch.where(word > 32767, word - 65536, word).to(torch.int16))
        ts.append(best_t[..., 0].to(torch.float16))
        err = (best_c * best_t - f).square().sum(-1).sqrt()
        es.append(torch.cat([err * 1.0001 + MID_S * s + MID_T * best_t[..., 0], d.flatten(1).square().sum(1, keepdim=True).sqrt() * 1.01], 1))
    e = torch.cat(es)                                                 # FP64 [N, G + 1]: what each uint8 code must not fall below
    if not torch.isfinite(e).all():
        raise ValueError("the residual of these weights cannot be certified (NaN or infinite error norms)")
    inf = torch.tensor(float("inf"), device=e.device)
    unit = torch.nextafter((e.amax(0) / 255).float(), inf).clamp_min(1e-30)
    e8 = (e / unit.to(D)).ceil().clamp(0, 255).to(torch.uint8)
    if not (e8.to(D) * unit.to(D) >= e).all():
        raise ValueError("a stored error norm of the middle level decodes below its FP64 value: cannot be certified")
    F = torch.nn.functional.pad
    unit = F(unit, (0, 32 - g - 1))
    first = h.e_unit.to(unit.device)
    ratio = torch.where(first > 0, torch.nextafter(unit / first.clamp_min(1e-38), inf), torch.zeros_like(unit))
    if not (torch.isfinite(ratio).all() and (ratio[: g + 1].double() * first[: g + 1].double() >= unit[: g + 1].double()).all()):
        raise ValueError("the units of the two levels cannot be converted safely")
    return Mid(torch.cat(rs).contiguous(), torch.cat(ts).contiguous(), F(e8, (0, 32 - g - 1)).contiguous(), unit, ratio)


def unpack_mid(h: Head, mid: Mid, dtype=None):
    """Q + R [N, K]: the weights the middle level scores with (for tests and the adversarial suite). FP64 by default, which
    holds them exactly; built 16,384 rows at a time, so that FP32 output fits a GPU beside a large head."""
    import torch

    n, k = h.w.shape
    g = k // GROUP
    out = []
    for a in range(0, n, 16384):
        b = min(n, a + 16384)
        word = mid.r[a:b].reshape(b - a, g, 1, 32).to(torch.int32) & 0xFFFF
        c = torch.cat([(word >> (4 * p)) & 15 for p in range(4)], 2) - 8
        out.append((rows_of(h, a, b)[0] + c.double().reshape(b - a, g, GROUP) * mid.t[a:b].double()[:, :, None]).reshape(b - a, k).to(dtype or torch.float64))
    return torch.cat(out)


def mid_reference(h: Head, mid: Mid, x):
    """The middle level in FP64 on the CPU or GPU, for every token: (score [M, N], bound [M, N]) with the stored error norms,
    as the kernel forms them but without its FP32 rounding. |x . W - score| <= bound is what tests/test_ladder.py checks."""
    import torch

    n, k = h.w.shape
    g = k // GROUP
    f = x.double()
    x16 = x.float().clamp(-65504.0, 65504.0).to(torch.float16).double()
    norms = torch.zeros(len(x), 32, dtype=torch.float64, device=x.device)
    norms[:, :g] = x16.reshape(len(x), g, GROUP).square().sum(-1).sqrt() * 1.0001
    norms[:, g] = f.square().sum(-1).sqrt() * slack(k) + (f - x16).square().sum(-1).sqrt() * 1.0001
    return x16 @ unpack_mid(h, mid).t(), (norms @ (mid.e.double() * mid.e_unit.double()).t()) * BOUND_UP


_K = None


def _kernels():
    global _K
    if _K is not None:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def ladder_screen(x16_ptr, sum_ptr, norm_ptr, q_ptr, s_ptr, e_ptr, top_ptr, idx_ptr, ub_ptr, acc_ptr, M, N, K, TILES, SUBS,
                      G: tl.constexpr, BN: tl.constexpr, SUB: tl.constexpr, GROUP: tl.constexpr, BOUND_UP: tl.constexpr):
        # kernel.py's head_screen, statement for statement, plus the one store that keeps the score of every token
        pn = tl.program_id(0)
        pm = tl.program_id(1)
        rows = pm * 16 + tl.arange(0, 16)
        mm = rows < M
        toks = pn * BN + tl.arange(0, BN)
        nm = toks < N
        c = tl.arange(0, 32)
        acc = tl.zeros((16, BN), dtype=tl.float32)
        for g in range(G):
            word = tl.load(q_ptr + (pn * G + g) * (BN * 32) + tl.arange(0, BN)[:, None] * 32 + c[None, :])
            s = tl.load(s_ptr + (pn * G + g) * BN + tl.arange(0, BN)).to(tl.float32)
            xs = tl.load(sum_ptr + rows * G + g, mask=mm, other=0.0)
            base_ = x16_ptr + rows[:, None] * K + g * GROUP + c[None, :]
            v0 = (((word << 6) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part = tl.dot(tl.load(base_, mask=mm[:, None], other=0.0), tl.trans(v0))
            v1 = (((word << 2) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base_ + 32, mask=mm[:, None], other=0.0), tl.trans(v1))
            v2 = (((word >> 2) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base_ + 64, mask=mm[:, None], other=0.0), tl.trans(v2))
            v3 = (((word >> 6) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base_ + 96, mask=mm[:, None], other=0.0), tl.trans(v3))
            acc += (16.0 * part - 24.0 * xs[:, None]) * s[None, :]
        tl.store(acc_ptr + rows[:, None] * (TILES * BN) + toks[None, :], acc, mask=mm[:, None])     # the value the bound below is about
        xn = tl.load(norm_ptr + rows[:, None] * 32 + c[None, :], mask=mm[:, None], other=0.0)
        en = tl.load(e_ptr + toks[:, None] * 32 + c[None, :]).to(tl.float32)
        bound = tl.dot(xn, tl.trans(en), input_precision="tf32") * BOUND_UP
        acc = tl.where(nm[None, :], acc, float("-inf"))
        tl.store(top_ptr + rows * TILES + pn, tl.max(acc, axis=1), mask=mm)
        tl.store(idx_ptr + rows * TILES + pn, pn * BN + tl.argmax(acc, axis=1), mask=mm)
        ub = tl.max(tl.reshape(acc + bound, (16, BN // SUB, SUB)), axis=2)
        subs = pn * (BN // SUB) + tl.arange(0, BN // SUB)
        tl.store(ub_ptr + rows[:, None] * SUBS + subs[None, :], ub, mask=mm[:, None] & (subs < SUBS)[None, :])

    @triton.jit
    def ladder_mid(x16_ptr, norm_ptr, ratio_ptr, acc_ptr, r_ptr, t_ptr, e_ptr, ub_ptr, floor_ptr, cnt_ptr, K, NP, SUBS, CHUNKS,
                   G: tl.constexpr, CHUNK: tl.constexpr, SUB: tl.constexpr, GROUP: tl.constexpr, BOUND_UP: tl.constexpr):
        m = tl.program_id(0)
        ch = tl.program_id(1)
        subs = ch * CHUNK + tl.arange(0, CHUNK)
        # only blocks the first pass left: a NaN bound or floor compares false and the block is taken
        below = tl.load(ub_ptr + m * SUBS + subs, mask=subs < SUBS, other=0.0) < tl.load(floor_ptr + m)
        hit = tl.where(below, 0, 1) * (subs < SUBS).to(tl.int32)
        count = tl.sum(hit, axis=0)
        c = tl.arange(0, 32)
        xn = tl.load(norm_ptr + m * 32 + c) * tl.load(ratio_ptr + c)      # the row's norms in the unit of this level's error norms
        for _ in range(count):
            j = tl.argmax(hit, axis=0)
            hit = tl.where(tl.arange(0, CHUNK) == j, 0, hit)
            sub = ch * CHUNK + j
            toks = sub.to(tl.int64) * SUB + tl.arange(0, SUB)
            mid = tl.load(acc_ptr + m * NP + toks)
            for g in range(G):
                word = tl.load(r_ptr + (toks[:, None] * G + g) * 32 + c[None, :]).to(tl.int32)
                xb = x16_ptr + m * K + g * GROUP + c
                p = tl.sum(((word & 15) - 8).to(tl.float32) * tl.load(xb).to(tl.float32)[None, :], axis=1)
                p += tl.sum((((word >> 4) & 15) - 8).to(tl.float32) * tl.load(xb + 32).to(tl.float32)[None, :], axis=1)
                p += tl.sum((((word >> 8) & 15) - 8).to(tl.float32) * tl.load(xb + 64).to(tl.float32)[None, :], axis=1)
                p += tl.sum((((word >> 12) & 15) - 8).to(tl.float32) * tl.load(xb + 96).to(tl.float32)[None, :], axis=1)
                mid += p * tl.load(t_ptr + toks * G + g).to(tl.float32)
            en = tl.load(e_ptr + toks[:, None] * 32 + c[None, :]).to(tl.float32)
            bound = tl.sum(en * xn[None, :], axis=1) * BOUND_UP
            new = tl.max(mid + bound, axis=0)
            old = tl.load(ub_ptr + m * SUBS + sub)
            tl.store(ub_ptr + m * SUBS + sub, tl.where(new < old, new, old))     # never raised, and a NaN leaves it as it was
        tl.store(cnt_ptr + m * CHUNKS + ch, count)

    _K = (ladder_screen, ladder_mid)
    return _K


class LadderHead(base.TwoPassHead):
    """
    kernel.py's TwoPassHead with the middle level between its seed and its rescore. The same rules of use apply. `mid = False`
    turns the level off; `prune=False` is the full scan of kernel.py (the middle level is skipped, every block is rescored).
    `cnt` counts the blocks whose BF16 rows were read, as in kernel.py, and `cnt_mid` those the middle level read.
    """

    def __init__(self, w, max_m: int = 16, block_n: int = 64, chunk: int = 32, num_warps: int = 4):
        import torch

        super().__init__(w, max_m=max_m, block_n=block_n, chunk=chunk, num_warps=num_warps)
        self.m = pack_mid(self.h)
        self.mid = True
        self.acc = torch.empty(max_m, self.tiles * block_n, dtype=torch.float32, device=w.device)
        self.cnt_mid = torch.zeros(max_m, self.chunks, dtype=torch.int32, device=w.device)

    @property
    def mid_bytes(self) -> int:
        """What the middle level stores on top of kernel.py's copy."""
        return sum(t.numel() * t.element_size() for t in (self.m.r, self.m.t, self.m.e))

    def __call__(self, x, prune: bool = True):
        import torch

        m, k = x.shape
        if k != self.k or m > self.max_m or x.stride(1) != 1 or x.dtype != torch.bfloat16:
            raise ValueError(f"x {tuple(x.shape)} {x.dtype} does not fit this head (bf16, K {self.k}, max M {self.max_m})")
        if m == 0:
            return self.out[:0]
        prep, _, seed, rescore, pick = base._kernels()
        screen, mid = _kernels()
        h, g, sx = self.h, self.g, x.stride(0)
        prep[(m,)](x, h.e_unit, self.x16, self.sum, self.norm, sx, k, G=g, GROUP=GROUP, SLACK=self.slack, X_LO=base.X_LO, X_HI=base.X_HI)
        screen[(self.tiles, -(-m // 16))](self.x16, self.sum, self.norm, h.q, h.s, h.e, self.top, self.idx, self.ub, self.acc, m, self.n, k,
                                         self.tiles, self.subs, G=g, BN=self.block_n, SUB=SUB, GROUP=GROUP, BOUND_UP=BOUND_UP,
                                         num_warps=self.num_warps)
        seed[(m,)](x, h.w, self.norm, h.e, self.top, self.idx, self.floor, self.seed, sx, self.tiles, self.n, K=k, G=g, BLOCK=base.SEED_BLOCK,
                   BK=self.seed_bk, FLOOR_SLACK=self.floor_slack)
        if not prune:
            self.floor[:m] = float("-inf")
        elif self.mid:
            mid[(m, self.chunks)](self.x16, self.norm, self.m.ratio, self.acc, self.m.r, self.m.t, self.m.e, self.ub, self.floor, self.cnt_mid, k,
                                  self.tiles * self.block_n, self.subs, self.chunks, G=g, CHUNK=self.chunk, SUB=SUB, GROUP=GROUP, BOUND_UP=BOUND_UP)
        rescore[(m, self.chunks)](x, h.w, self.ub, self.floor, self.seed, self.best, self.tok, self.cnt, sx, self.subs, self.chunks, K=k,
                                 CHUNK=self.chunk, SUB=SUB, BK=self.rescore_bk)
        pick[(m,)](self.best, self.tok, self.out, self.score, self.chunks, self.n, BLOCK=1 << (self.chunks - 1).bit_length())
        return self.out[:m]


TwoPassHead = LadderHead          # the name tpc/bench/head_adversarial.py --impl looks for
