"""
tpc/head/plugin/tpc_head_plugin.py — PURPOSE
============================================
Runs the two-pass output head (tpc/head/kernel.py) inside vLLM 0.35.0 through vLLM's own plugin mechanism; no vLLM file is
edited. vLLM finds the plugin when this folder is on PYTHONPATH (the .dist-info folder declares the entry point), and it does
nothing unless TPC_HEAD is set. tpc/e2e/server.py sets both.

  TPC_HEAD=1 (or two-pass)   the two-pass head: the same token as vLLM's own head on every checked step so far
  TPC_HEAD=marlin-int4       COMPARISON ARM, NOT EXACT: vLLM's Marlin INT4 GEMM over a round-to-nearest 4-bit copy of the head
                             (groups of 128, no calibration), then argmax. It may pick another token
  TPC_HEAD=marlin-int4-gptq  COMPARISON ARM, NOT EXACT: the same kernel and layout over a CALIBRATED 4-bit copy (GPTQ on captured
                             hidden states, built by tpc/bench/int4_gptq.py). TPC_HEAD_INT4=<file> names the copy. The plugin
                             refuses a copy whose scales are not those of the served weights
  TPC_HEAD=bf16              COMPARISON ARM: the plain BF16 matmul and argmax through the same short cut past vLLM's sampler,
                             to separate what the kernel saves from what skipping the sampler saves

Only the last step of decoding changes: hidden states -> token. It is used when every request in the batch is plain greedy:
temperature 0 and no logprobs, penalties, grammar, masks, speculation or sharding. Any other batch takes vLLM's normal path,
untouched. Speculative decoding in particular is NOT handled here yet: a step with draft tokens falls back.

It refuses to start (an error, not a silent fallback) on another vLLM version, with LoRA, or on an output head it cannot
certify. If vLLM replaces the weights while serving (reload or weight transfer), the packed copy is stale: the head switches
off and vLLM's own path runs.

TPC_HEAD_STATS=<file.json>   how many steps used the head and how many fell back (proof that it really ran). In a timed run
                             it is written every 200 steps and on every step the head does not handle. A measuring client
                             therefore ends with one request that is not greedy (tpc/e2e/client.py: close_out): the counts
                             in the file are then final, and no file is written inside the timed steps for it
TPC_HEAD_VERIFY=1            also run vLLM's own head on every step and count different tokens (never for timed runs). The
                             stats file is then rewritten after EVERY step, so its counts are complete: verify_rows tokens
                             were compared and verify_mismatches of them differ
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
VLLM = "0.35.0"                   # the plugin replaces two methods of an internal class: checked against this version only
MAX_M = 64
EVERY = 200                       # steps between writes of the stats file in a timed run
MODES = {"1": "two-pass", "two-pass": "two-pass", "marlin-int4": "marlin-int4", "marlin-int4-gptq": "marlin-int4-gptq", "bf16": "bf16"}
CASES = 64                        # mismatching steps kept for offline replay, at most


class Baseline:
    """A comparison head behind the same switch as the two-pass head. Measurements only: the marlin-int4 heads are not exact."""

    def __init__(self, mode: str, w):
        import types

        import torch

        n, k = w.shape
        self.k, self.h, self.mode = k, types.SimpleNamespace(w=w), mode
        if mode == "bf16":
            self.fn, self.bytes_read = (lambda x: torch.nn.functional.linear(x, w).float().argmax(-1)), w.numel() * 2
            return
        from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
        from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (get_weight_perm, marlin_permute_scales, marlin_quantize,
                                                                                     marlin_weights)
        from vllm.scalar_type import scalar_types

        if mode == "marlin-int4-gptq":
            path = os.environ.get("TPC_HEAD_INT4")
            if not path or not Path(path).exists():
                raise RuntimeError(f"TPC_HEAD=marlin-int4-gptq needs TPC_HEAD_INT4=<file from tpc.bench.int4_gptq>; got {path!r}")
            d = torch.load(path, map_location="cpu")
            g = w.reshape(n, k // 128, 128)
            s = torch.maximum((g.amax(-1) / 7).abs(), (g.amin(-1) / -8).abs())             # the scales of THESE weights, vLLM's rule
            if tuple(d["q"].shape) != (n, k) or not torch.equal(d["s"].to(s), s):
                raise RuntimeError(f"{path} is not a 4-bit copy of the served head: shape or scales differ")
            q4 = marlin_weights((d["q"].t().int() + 8).contiguous(), k, n, 4, get_weight_perm(4)).to(w.device)      # uint4b8: level + 8
            s4 = marlin_permute_scales(s.t().contiguous(), k, n, 128).to(w.device)
        else:
            _, q4, s4 = marlin_quantize(w.t().contiguous(), scalar_types.uint4b8, 128)
        zp, ws = torch.empty(0, dtype=torch.int, device=w.device), torch.zeros(n * 4, dtype=torch.int, device=w.device)
        self.fn = lambda x: apply_gptq_marlin_linear(x, q4, s4, zp, ws, scalar_types.uint4b8, n, k).float().argmax(-1)
        self.bytes_read = q4.numel() * q4.element_size() + s4.numel() * s4.element_size()

    def __call__(self, x):
        return self.fn(x)


def eligible(runner, hidden_states, batch, grammar) -> bool:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s, head = runner.sampler, runner._head
    if head is None or hidden_states.dtype != head.h.w.dtype or hidden_states.shape[-1] != head.k:
        return False
    if (grammar is not None or runner.batch_sharder is not None or runner.masked_token_ids is not None or type(s) is not Sampler
            or batch.num_reqs == 0 or batch.num_draft_tokens != 0 or batch.logits_indices.shape[0] != batch.num_reqs
            or batch.num_reqs > MAX_M or s.trace_replay_state is not None or s.compute_nans or s.return_sampling_mask):
        return False
    idx = batch.idx_mapping_np
    return bool((s.sampling_states.temperature.np[idx] == 0.0).all() and not s.needs_logits_processing[idx].any()
                and s.get_logprobs_dims(idx) is None)


def register() -> None:
    asked = os.environ.get("TPC_HEAD", "")
    if asked in ("", "0"):
        return
    if asked not in MODES:                                            # a typo must not quietly serve the stock head
        raise RuntimeError(f"TPC_HEAD={asked!r} is not one of {sorted(MODES)}")
    mode = MODES[asked]
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))
    import torch
    import vllm
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from tpc.head.kernel import TwoPassHead

    if vllm.__version__.split("+")[0] != VLLM:
        raise RuntimeError(f"two-pass head: written for vLLM {VLLM}, found {vllm.__version__}. Unset TPC_HEAD to serve without it")
    if getattr(GPUModelRunner, "_tpc_head", False):
        return
    GPUModelRunner._tpc_head = True
    log = init_logger("vllm.tpc_head")
    verify = os.environ.get("TPC_HEAD_VERIFY") == "1"
    stats_path = os.environ.get("TPC_HEAD_STATS")
    load_model, sample, replaced = GPUModelRunner.load_model, GPUModelRunner.sample, GPUModelRunner.on_target_weights_replaced

    def patched_load(self, *args, **kwargs):
        out = load_model(self, *args, **kwargs)
        w = self.model.lm_head.weight
        proc = self.model.logits_processor
        if (self.lora_config is not None or getattr(self.model.lm_head, "bias", None) is not None or w.dtype != torch.bfloat16
                or w.shape[0] != self.vocab_size or proc.scale != 1.0 or proc.soft_cap is not None):
            raise RuntimeError(f"two-pass head: unsupported lm_head {tuple(w.shape)} {w.dtype} (or LoRA, a bias, scaled logits)")
        with torch.inference_mode():
            self._head = TwoPassHead(w.data, max_m=MAX_M) if mode == "two-pass" else Baseline(mode, w.data)
            for m in range(1, 18):                                  # compile every launch variant before serving
                self._head(torch.ones(m, w.shape[1], dtype=torch.bfloat16, device=w.device))
        torch.cuda.empty_cache()                                    # packing leaves large free blocks: give them back before the KV cache is sized
        self._head_stats = {"head": mode, "two_pass_steps": 0, "two_pass_rows": 0, "fallback_steps": 0, "verify": verify,
                            "verify_rows": 0 if verify else None, "verify_mismatches": 0 if verify else None}
        self._head_cases = []
        self._head_bad = torch.zeros((), dtype=torch.int64, device=w.device)
        log.info("%s head active: reads %.3f GB per step instead of %.3f GB%s", mode, self._head.bytes_read / 1e9, w.numel() * 2 / 1e9,
                 "" if mode == "two-pass" else " (COMPARISON ARM)")
        return out

    def flush(self, force: bool = False):
        st = self._head_stats
        if stats_path and (force or verify or (st["two_pass_steps"] + st["fallback_steps"]) % EVERY == 0):
            tmp = Path(stats_path + ".tmp")
            tmp.write_text(json.dumps(st) + "\n")
            os.replace(tmp, stats_path)                               # a reader never sees a half-written file

    def patched_replaced(self):
        if self._head is not None:
            log.warning("two-pass head switched off: the model's weights were replaced, its packed copy is stale")
            self._head = None
        return replaced(self)

    def patched_sample(self, hidden_states, input_batch, grammar_output):
        st = self._head_stats
        if not eligible(self, hidden_states, input_batch, grammar_output):
            st["fallback_steps"] += 1
            if verify:
                idx = input_batch.idx_mapping_np
                log.info("two-pass head fallback: reqs %s, logits %s, temperature %s, processing %s", input_batch.num_reqs,
                         tuple(input_batch.logits_indices.shape), self.sampler.sampling_states.temperature.np[idx][:4],
                         self.sampler.needs_logits_processing[idx][:4])
            flush(self, force=True)
            return sample(self, hidden_states, input_batch, grammar_output)
        tokens = self._head(hidden_states[input_batch.logits_indices]).to(torch.int64)     # a copy: the buffer is reused next step
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs), input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            self.req_states.prefill_len.gpu)
        st["two_pass_steps"] += 1
        st["two_pass_rows"] += int(input_batch.num_reqs)
        if verify:
            ref = sample(self, hidden_states, input_batch, grammar_output)[0].sampled_token_ids[:, 0]
            wrong = (ref != tokens).nonzero()[:, 0].tolist()
            self._head_bad += len(wrong)
            st["verify_rows"] += int(input_batch.num_reqs)
            st["verify_mismatches"] = int(self._head_bad)
            if wrong and stats_path and mode == "two-pass" and len(self._head_cases) < CASES:
                x = hidden_states[input_batch.logits_indices]
                logits = self.model.compute_logits(x)
                for i in wrong:                                      # everything needed to replay the case offline
                    self._head_cases.append({"m": len(x), "row": i, "x": x.cpu(), "ref": int(ref[i]), "ours": int(tokens[i]),
                                             "ref_logits": (float(logits[i, ref[i]]), float(logits[i, tokens[i]]))})
                torch.save(self._head_cases, Path(stats_path).with_name("mismatches.pt"))
        flush(self)
        out = SamplerOutput(sampled_token_ids=tokens.view(-1, 1), logprobs_tensors=None, num_nans=None, num_sampled=num_sampled,
                            num_rejected=num_rejected, sampling_mask_tensors=None)
        return out, num_sampled, num_rejected

    GPUModelRunner._head = None                                         # until load_model has packed one
    GPUModelRunner.load_model, GPUModelRunner.sample = patched_load, patched_sample
    GPUModelRunner.on_target_weights_replaced = patched_replaced
