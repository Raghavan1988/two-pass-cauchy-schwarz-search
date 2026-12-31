"""
The native scorer of a learned sparse-attention indexer, and the two published indexers as presets.

An indexer decides which past keys full attention may read. For one query row with H heads q_h and head weights w_h, a
stored index key k_i scores

    score_i = gain_i * sum_h  w_h * relu(q_h . k_i)

and attention reads the top-k keys. Only the set of ids leaves the indexer, never the scores, which is what makes an exact
answer possible without scoring every key at full precision.

    DSA              DeepSeek Sparse Attention: one key per token, 64 heads of 128 dimensions, top 2048. Head weights are a
                     plain linear output, so they can be negative. Keys are FP8 E4M3 with one power-of-two scale per key (the gain). Read from the
                     DeepSeek-V3.2-Exp reference code on 2026-12-28 (inference/model.py, kernel.py, config_671B_v3.2.json).
    QSA              Qwen's sparse attention (`qsa` in vLLM): one key per block of tokens, a few query heads sharing one key,
                     top 512 (or 2048) blocks. The score is
                     the plain sum over heads of relu(q_h . k), accumulated in FP32, with no head weights; keys are BF16 by
                     default and FP8 E4M3 without scales as an option. Read from the Triton kernel in vLLM 0.35.0
                     (models/qwen4_exp/nvidia/ops/qsa_indexer.py) on 2026-12-28. Head count, key width and budget come
                     from the model config. Qwen4-35B-A3B, observed with tpc/bench/indexer_capture.py, has 4 query heads
                     of 128 dimensions and keeps the top 512 blocks, as the presets do; one of its keys stands for a block
                     of 4 tokens.
                     `qsa-bf16` is the default key format, `qsa` the FP8 option.

Native arithmetic for this prototype: products and sums in FP64 in a fixed tree, result rounded to FP32, ties to the lower
id (tpc/arith.py). It is an FP64 oracle, not the arithmetic of any serving backend: matching a backend bit for bit means
pinning that backend's dtype, order and tie rule first. Masks beyond a per-row `valid` set, the open block that QSA always
attends to, and any forced local keys are not modelled here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tpc.arith import Arith, ieee, tree_sum

ARITH = Arith(torch.float64, torch.float32)


@dataclass(frozen=True)
class Preset:
    name: str
    heads: int
    dim: int
    topk: int
    key_format: str               # "bf16" | "fp8" | "fp8_scaled"
    signed: bool                  # head weights may be negative
    unit: str                     # what one key stands for


QSA = Preset("qsa", heads=4, dim=128, topk=512, key_format="fp8", signed=False, unit="block of tokens")
QSA_BF16 = Preset("qsa-bf16", heads=4, dim=128, topk=512, key_format="bf16", signed=False, unit="block of tokens")
DSA = Preset("dsa", heads=64, dim=128, topk=2048, key_format="fp8_scaled", signed=True, unit="token")
PRESETS = {p.name: p for p in (QSA, QSA_BF16, DSA)}
KEY_BYTES = {"bf16": 2.0, "fp8": 1.0, "fp8_scaled": 1.0}        # per dimension, as the native cache stores them


@ieee
def native_keys(raw: torch.Tensor, key_format: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Raw keys -> (the values the native cache holds, in FP32; per-key gain or None)."""
    if key_format == "bf16":
        return raw.to(torch.bfloat16).float(), None
    if key_format == "fp8":
        return raw.float().to(torch.float8_e4m3fn).float(), None
    if key_format == "fp8_scaled":
        # 448 is the largest finite FP8 E4M3 value: the gain is the smallest power of two that brings the key's peak within
        # range. The floor of 1e-4 keeps the logarithm finite for an all-zero key.
        amax = raw.float().abs().amax(-1).clamp_min(1e-4)
        gain = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
        return (raw.float() / gain[:, None]).to(torch.float8_e4m3fn).float(), gain
    raise ValueError(f"unknown key format {key_format!r}")


def native_error(dim: int, heads: int) -> float:
    """
    |native - real| <= native_error * gain * ||k|| * sum_h |w_h| ||q_h||, before rounding to FP32.

    The products q . k are exact in FP64 and the gain is a power of two. To first order the scorer then loses one unit of FP64
    round-off per level of the tree over dimensions, one in each product with w_h, and one per level of the tree over heads:
    ceil(log2 d) + ceil(log2 H) + 1 units. The constant is 6 where 1 is needed; the rest is margin for the higher-order terms.
    """
    return (math.ceil(math.log2(max(dim, 2))) + math.ceil(math.log2(max(heads, 2))) + 6) * ARITH.unit


@ieee
def native_scores(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, gain: torch.Tensor | None = None, budget: int = 1 << 24) -> torch.Tensor:
    """q [M, H, d], w [M, H], keys [C, d], all FP32-representable -> native scores [M, C] in FP32."""
    m, h, d = q.shape
    q64, w64 = q.double(), w.double()
    out = torch.empty(m, len(keys), dtype=torch.float32, device=keys.device)
    step = max(1, budget // max(1, m * h * d))
    for i in range(0, len(keys), step):
        dots = tree_sum(q64[:, :, None, :] * keys[i:i + step].double()[None, None, :, :])            # [M, H, c]
        s = tree_sum((w64[:, :, None] * dots.clamp_min(0)).transpose(1, 2))                         # [M, c]
        if gain is not None:
            s = s * gain[i:i + step].double()[None, :]
        out[:, i:i + step] = ARITH.round(s)
    return out
