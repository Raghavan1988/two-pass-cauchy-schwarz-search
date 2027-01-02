"""
Runs the two-pass output head (tpc/head/kernel.py) inside vLLM 0.35.0 through vLLM's own plugin mechanism; no vLLM file is
edited. vLLM finds the plugin when this folder is on PYTHONPATH (the .dist-info folder declares the entry point), and it does
nothing unless TPC_HEAD is set. tpc/e2e/server.py sets both.

  TPC_HEAD=1 (or two-pass)   the two-pass head: the token of the kernel's own pinned scorer. vLLM's matmul head adds in another
                             order and can round a near-tie the other way; verify runs count such tokens and replay each one
                             (docs/METHOD.md, "The serving gate")
  TPC_HEAD=ladder            the two-pass head with a middle level of four more bits between its two passes (tpc/head/ladder.py):
                             the same token, by the same full scan; fewer BF16 rows where the first pass leaves many blocks
  TPC_HEAD=two-pass-target   the same, but a draft model (speculative decoding) keeps vLLM's own head: separates the two effects
  TPC_HEAD=two-pass-draft    the other half: only the draft model's head is the two-pass head, the target keeps vLLM's own. With
                             the two arms above it shows whether the two effects add up
  TPC_HEAD=marlin-int4-draft comparison arm: the approximate Marlin INT4 head (round to nearest) on the draft model only, vLLM's
                             own head on the target. A draft token is a proposal, so the output is the target's either way;
                             what an approximate draft head can change is how many draft tokens are accepted
  TPC_HEAD=marlin-int4       comparison arm, not exact: vLLM's Marlin INT4 GEMM over a round-to-nearest 4-bit copy of the head
                             (groups of 128, no calibration), then argmax. It may pick another token
  TPC_HEAD=marlin-int4-gptq  comparison arm, not exact: the same kernel and layout over a calibrated 4-bit copy (GPTQ on captured
                             hidden states, built by tpc/bench/int4_gptq.py). TPC_HEAD_INT4=<file> names the copy. The plugin
                             refuses a copy whose scales are not those of the served weights
  TPC_HEAD=bf16              comparison arm: the plain BF16 matmul and argmax through the same short cut past vLLM's sampler,
                             to separate what the kernel saves from what skipping the sampler saves

Only the last step of decoding changes: hidden states -> token. It is used when every request in the batch is plain greedy:
temperature 0 and no logprobs, penalties, grammar, masks or sharding. Any other batch takes vLLM's normal path, untouched.

Speculative decoding with a draft model (--speculative-config {"method":"draft_model",...}), greedy on both sides:
  verification   the target's head is asked for one argmax per draft token and one more (tpc/spec.py).
                 The kernel gives all of them in one call; `accept` then applies vLLM's greedy rule: keep draft tokens while each
                 equals the target's argmax, and emit the target's argmax at the first that does not
  drafting       the draft model's own head is a second two-pass head over its weights (DraftModelSpeculator.sample_draft).
                 A draft token is only a proposal: a different one can change how many are accepted, never the output
Not handled, and left to vLLM: probabilistic drafting or rejection, block and FLy verification, watermarking, adaptive
verification, an acceptance estimator.

It refuses to start (an error, not a silent fallback) on another vLLM version, with LoRA, or on an output head it cannot
certify. If vLLM replaces the weights while serving (reload or weight transfer), the packed copy is stale: the head switches
off and vLLM's own path runs.

TPC_HEAD_STATS=<file.json>   how many steps used the head and how many fell back (proof that it really ran). In a timed run
                             it is written every 200 steps and on every step the head does not handle. A measuring client
                             therefore ends with one request that is not greedy (tpc/e2e/client.py: close_out): the counts
                             in the file are then final, and no file is written inside the timed steps for it
TPC_HEAD_VERIFY=1            also run vLLM's own head on every step and count different tokens (never for timed runs). The
                             stats file is then rewritten after every step, so its counts are complete: verify_rows tokens
                             were compared and verify_mismatches of them differ. With draft tokens, vLLM's own rejection
                             sampler also runs: spec_struct_mismatches counts steps where its accepted tokens are not what
                             `accept` gives for vLLM's argmaxes (must be 0), and the draft head's tokens are compared with
                             vLLM's on the GPU (draft_verify_rows counts padded rows of CUDA graphs too)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
VLLM = "0.35.0"                   # the plugin replaces four methods of two internal classes: checked against this version only
MAX_M = 64                        # rows per step the head's buffers hold; a larger step takes vLLM's own path
EVERY = 200                       # steps between writes of the stats file in a timed run
MODES = {"1": "two-pass", "two-pass": "two-pass", "ladder": "two-pass", "two-pass-target": "two-pass", "two-pass-draft": "two-pass", "marlin-int4-draft": "marlin-int4", "marlin-int4": "marlin-int4", "marlin-int4-gptq": "marlin-int4-gptq", "bf16": "bf16"}
CASES = 64                        # differing tokens saved for offline replay; no more are added once this many are held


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
            s = torch.maximum((g.amax(-1) / 7).abs(), (g.amin(-1) / -8).abs())             # the scales of these weights, vLLM's rule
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


def spec_ok(runner, batch) -> bool:
    """A step with draft tokens that vLLM would settle with its plain greedy rule, and that fits the kernel's buffers."""
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    rs = runner.rejection_sampler
    return (type(rs) is RejectionSampler and rs.sampler is runner.sampler and rs.watermark_key is None and not rs.use_block_verification
            and rs.fly_window_size == 0 and rs.synthetic_conditional_rates is None and not rs.enable_adaptive_verification
            and batch.logits_indices.shape[0] <= MAX_M)


def accept(tokens, cu_num_logits, draft_sampled, width: int):
    """
    vLLM's greedy verification, from the target's argmaxes. Request r owns the rows cu[r] .. cu[r+1]-1: one per draft token and a
    last one. Row i of a request answers "which token follows draft token i-1", so it is compared with draft token i, which sits
    at row i+1 of `draft_sampled`. Returns (sampled [R, width], num_sampled [R]): the accepted draft tokens and then the target's
    own token, which is the correction at the first draft token that differs, or the extra token when all were accepted.
    A draft token of -1 (a placeholder) equals no argmax and is rejected. No host synchronisation.
    """
    import torch

    cu = cu_num_logits.long()
    n, r = tokens.shape[0], cu.shape[0] - 1
    row = torch.arange(n, device=tokens.device)
    req = torch.searchsorted(cu[1:].contiguous(), row, right=True)
    pos = row - cu[req]
    nxt = torch.cat([draft_sampled[1:].long(), draft_sampled.new_full((1,), -1).long()])
    ok = torch.zeros(r, width, dtype=torch.bool, device=tokens.device)
    ok[req, pos] = (tokens == nxt) & (row + 1 < cu[req + 1])           # the last row of a request has no draft token to check
    sampled = torch.zeros(r, width, dtype=torch.int64, device=tokens.device)
    sampled[req, pos] = tokens
    return sampled, ok.long().cumprod(1).sum(1) + 1


def eligible(runner, hidden_states, batch, grammar) -> bool:
    """True if the head may take this step: a head is loaded, and every request is plain greedy with nothing applied to the logits."""
    head = runner._head
    if head is None or hidden_states.dtype != head.h.w.dtype or hidden_states.shape[-1] != head.k:
        return False
    return greedy(runner, batch, grammar)


def greedy(runner, batch, grammar) -> bool:
    """Every request of the step is plain greedy with nothing applied to the logits, and the step fits the kernel's buffers."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s = runner.sampler
    if (grammar is not None or runner.batch_sharder is not None or runner.masked_token_ids is not None or type(s) is not Sampler
            or batch.num_reqs == 0 or batch.num_reqs > MAX_M
            or (batch.logits_indices.shape[0] != batch.num_reqs if batch.num_draft_tokens == 0 else not spec_ok(runner, batch))
            or s.trace_replay_state is not None or s.compute_nans or s.return_sampling_mask):
        return False
    idx = batch.idx_mapping_np
    return bool((s.sampling_states.temperature.np[idx] == 0.0).all() and not s.needs_logits_processing[idx].any()
                and s.get_logprobs_dims(idx) is None)


def register() -> None:
    """vLLM's plugin entry point (entry_points.txt). Does nothing unless TPC_HEAD is set; otherwise it patches the model runner."""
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

    from tpc.head.kernel import TwoPassHead, fingerprint

    if vllm.__version__.split("+")[0] != VLLM:
        raise RuntimeError(f"two-pass head: written for vLLM {VLLM}, found {vllm.__version__}. Unset TPC_HEAD to serve without it")
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled      # after the version check: these
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator             # modules may not exist elsewhere

    if getattr(GPUModelRunner, "_tpc_head", False):
        return
    GPUModelRunner._tpc_head = True
    log = init_logger("vllm.tpc_head")
    verify = os.environ.get("TPC_HEAD_VERIFY") == "1"
    stats_path = os.environ.get("TPC_HEAD_STATS")
    load_model, sample, replaced = GPUModelRunner.load_model, GPUModelRunner.sample, GPUModelRunner.on_target_weights_replaced
    sample_draft = DraftModelSpeculator.sample_draft
    target_off = asked in ("two-pass-draft", "marlin-int4-draft")       # the target keeps vLLM's head; only the draft model's changes
    draft_too = asked != "two-pass-target" and (mode in ("two-pass", "bf16") or target_off)

    def build(w):
        if asked == "ladder":                                       # the same head with a middle level: same full scan, same gate
            from tpc.head.ladder import LadderHead

            head = LadderHead(w, max_m=MAX_M)
        else:
            head = TwoPassHead(w, max_m=MAX_M) if mode == "two-pass" else Baseline(mode, w)
        for m in range(1, 18):                                      # compile every launch variant before serving
            head(torch.ones(m, w.shape[1], dtype=torch.bfloat16, device=w.device))
        return head

    def patched_load(self, *args, **kwargs):
        out = load_model(self, *args, **kwargs)
        w = self.model.lm_head.weight
        proc = self.model.logits_processor
        if (self.lora_config is not None or getattr(self.model.lm_head, "bias", None) is not None or w.dtype != torch.bfloat16
                or w.shape[0] != self.vocab_size or proc.scale != 1.0 or proc.soft_cap is not None):
            raise RuntimeError(f"two-pass head: unsupported lm_head {tuple(w.shape)} {w.dtype} (or LoRA, a bias, scaled logits)")
        if not target_off:
            with torch.inference_mode():
                self._head = build(w.data)
        self._head_stats = {"head": "ladder" if asked == "ladder" else mode, "target_stock_steps": 0 if target_off else None, "two_pass_steps": 0, "two_pass_rows": 0, "fallback_steps": 0, "verify": verify,
                            "verify_rows": 0 if verify else None, "verify_mismatches": 0 if verify else None,
                            "spec_steps": 0, "spec_rows": 0, "spec_struct_mismatches": 0 if verify else None,
                            "draft_head": False, "draft_traced_calls": 0, "draft_fallback_calls": 0,
                            "draft_verify_rows": None, "draft_verify_mismatches": None,
                            # a verify run of the two-pass head also rescores every row with every block (prune=False): the
                            # kernel's own reference, on the same state, weights and batch
                            "kernel_verify_rows": 0 if verify and mode == "two-pass" else None,
                            "kernel_verify_mismatches": 0 if verify and mode == "two-pass" else None,
                            "draft_kernel_mismatches": None,
                            # per step with draft tokens and per request in it: draft tokens accepted (the target's own token
                            # comes on top), so accepted / request_steps is the mean number of draft tokens kept per verification
                            "spec_request_steps": 0, "spec_accepted_drafts": 0,
                            "weights_fingerprint": fingerprint(w.data) if verify else None}
        sp = self.speculator
        if isinstance(sp, DraftModelSpeculator) and draft_too:
            dw, dproc = sp.model.lm_head.weight, sp.model.logits_processor
            if (getattr(sp.model.lm_head, "bias", None) is not None or dw.dtype != torch.bfloat16 or dw.shape[0] != w.shape[0]
                    or dw.shape[1] % 128 or dproc.scale != 1.0 or dproc.soft_cap is not None):
                raise RuntimeError(f"two-pass head: unsupported draft lm_head {tuple(dw.shape)} {dw.dtype}. TPC_HEAD=two-pass-target leaves the draft model alone")
            with torch.inference_mode():
                sp._tpc_head = build(dw.data)
            sp._tpc_stats = self._head_stats
            sp._tpc_rows, sp._tpc_bad, sp._tpc_kbad = (torch.zeros((), dtype=torch.int64, device=dw.device) for _ in range(3))
            self._head_stats["draft_head"] = True
            log.info("%s head active on the draft model too: %s", mode, tuple(dw.shape))
        torch.cuda.empty_cache()                                    # packing leaves large free blocks: give them back before the KV cache is sized
        self._head_cases = []
        self._head_bad = torch.zeros((), dtype=torch.int64, device=w.device)
        self._head_kbad, self._kernel_cases = torch.zeros((), dtype=torch.int64, device=w.device), []
        self._spec_acc = torch.zeros((), dtype=torch.int64, device=w.device)       # summed on the GPU: no host synchronisation per step
        if target_off:
            if not self._head_stats["draft_head"]:
                raise RuntimeError(f"TPC_HEAD={asked} needs a draft model (--speculative-config with method draft_model)")
            log.info("%s head on the draft model only: the target keeps vLLM's own head", mode)
            return out
        log.info("%s head active: reads %.3f GB per step instead of %.3f GB%s", mode, self._head.bytes_read / 1e9, w.numel() * 2 / 1e9,
                 "" if mode == "two-pass" else " (COMPARISON ARM)")
        return out

    def flush(self, force: bool = False):
        st = self._head_stats
        sp = getattr(self, "speculator", None)
        if st.get("spec_steps") and (force or verify or (st["two_pass_steps"] + st["fallback_steps"]) % EVERY == 0):
            st["spec_accepted_drafts"] = int(self._spec_acc)
        if verify and getattr(sp, "_tpc_head", None) is not None:
            st["draft_verify_rows"], st["draft_verify_mismatches"] = int(sp._tpc_rows), int(sp._tpc_bad)
            if mode == "two-pass":
                st["draft_kernel_mismatches"] = int(sp._tpc_kbad)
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
        if target_off:                                               # vLLM's own path; the counters are written as in a timed arm
            st["target_stock_steps"] += 1
            out = sample(self, hidden_states, input_batch, grammar_output)
            if input_batch.num_draft_tokens != 0:                    # accepted draft tokens, counted as on the two-pass path: the
                st["spec_steps"] += 1                                # tokens a request got in this step, less the target's own
                st["spec_request_steps"] += int(input_batch.num_reqs)
                self._spec_acc += (out[1] - 1).clamp_min(0).sum()
            if verify or st["target_stock_steps"] % EVERY == 0 or not greedy(self, input_batch, grammar_output):
                flush(self, force=True)
            return out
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
        spec = input_batch.num_draft_tokens != 0
        rows = int(tokens.shape[0])

        def counts(n):
            return get_num_sampled_and_rejected(n, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
                                                self.req_states.prefill_len.gpu)

        if spec:
            width = self.rejection_sampler.num_speculative_steps + 1
            drafts, _ = gather_draft_sampled(input_batch.input_ids, input_batch.positions, input_batch.logits_indices,
                                             input_batch.expanded_idx_mapping, input_batch.expanded_local_pos, self.req_states.prefill_len.gpu)
            sampled, n = accept(tokens, input_batch.cu_num_logits, drafts, width)
            num_sampled, num_rejected = counts(n)
            st["spec_steps"] += 1
            st["spec_rows"] += rows
            st["spec_request_steps"] += int(input_batch.num_reqs)
            self._spec_acc += (n - 1).sum()
        else:
            sampled = tokens.view(-1, 1)
            num_sampled, num_rejected = counts(input_batch.seq_lens.new_ones(input_batch.num_reqs))
        st["two_pass_steps"] += 1
        st["two_pass_rows"] += rows
        if verify:
            theirs = sample(self, hidden_states, input_batch, grammar_output)[0]
            if spec:                                                 # vLLM's argmax of every row, and its rule applied to them
                ref = self.model_state.compute_sample_logits(hidden_states[input_batch.logits_indices]).float().argmax(-1)
                s2, n2 = accept(ref, input_batch.cu_num_logits, drafts, width)
                n2, _ = counts(n2)
                live = torch.arange(width, device=s2.device)[None, :] < n2[:, None].long()
                same = (tuple(theirs.sampled_token_ids.shape) == tuple(s2.shape) and bool((theirs.num_sampled == n2).all())
                        and bool(((theirs.sampled_token_ids == s2) | ~live).all()))
                st["spec_struct_mismatches"] += 0 if same else 1
            else:
                ref = theirs.sampled_token_ids[:, 0]
            if mode == "two-pass":                                   # did pruning change the kernel's result? Every row, every step
                x = hidden_states[input_batch.logits_indices]
                full = self._head(x, prune=False).to(torch.int64)
                off = (full != tokens).nonzero()[:, 0].tolist()
                self._head_kbad += len(off)
                st["kernel_verify_rows"] += rows
                st["kernel_verify_mismatches"] = int(self._head_kbad)
                if off and stats_path and len(self._kernel_cases) < CASES:
                    self._kernel_cases += [{"m": len(x), "row": i, "x": x.cpu(), "pruned": int(tokens[i]), "full": int(full[i])} for i in off]
                    torch.save(self._kernel_cases, Path(stats_path).with_name("kernel_mismatches.pt"))
            wrong = (ref != tokens).nonzero()[:, 0].tolist()
            self._head_bad += len(wrong)
            st["verify_rows"] += rows
            st["verify_mismatches"] = int(self._head_bad)
            if wrong and stats_path and mode == "two-pass" and len(self._head_cases) < CASES:
                x = hidden_states[input_batch.logits_indices]
                logits = self.model.compute_logits(x)
                for i in wrong:                                      # everything needed to replay the case offline
                    self._head_cases.append({"m": len(x), "row": i, "x": x.cpu(), "ref": int(ref[i]), "ours": int(tokens[i]),
                                             "ref_logits": (float(logits[i, ref[i]]), float(logits[i, tokens[i]]))})
                torch.save(self._head_cases, Path(stats_path).with_name("mismatches.pt"))
        flush(self)
        out = SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None, num_sampled=num_sampled,
                            num_rejected=num_rejected, sampling_mask_tensors=None)
        return out, num_sampled, num_rejected

    def patched_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step, draft_logits,
                      spec_step_idx: int = 0, num_steps: int = 1):
        """Runs eagerly and while vLLM captures its draft CUDA graphs: tensors only on the head's path, no host synchronisation."""
        head, args = getattr(self, "_tpc_head", None), (hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                                                         draft_logits, spec_step_idx, num_steps)
        if head is None:
            return sample_draft(self, *args)
        if (draft_logits is not None or self.use_local_argmax_reduction or self.acceptance_estimator is not None or hidden_states.ndim != 2
                or hidden_states.dtype != head.h.w.dtype or hidden_states.shape[1] != head.k or hidden_states.shape[0] > MAX_M
                or hidden_states.stride(1) != 1):
            self._tpc_stats["draft_fallback_calls"] += 1
            return sample_draft(self, *args)
        self._tpc_stats["draft_traced_calls"] += 1                    # calls of this function: a replayed CUDA graph does not come here
        tokens = head(hidden_states).to(torch.int64)
        if verify:
            self._tpc_rows += hidden_states.shape[0]
            self._tpc_bad += (sample_draft(self, *args) != tokens).sum()
            if mode == "two-pass":
                self._tpc_kbad += (head(hidden_states, prune=False).to(torch.int64) != tokens).sum()
        return tokens

    DraftModelSpeculator.sample_draft = patched_draft
    GPUModelRunner._head = None                                         # until load_model has packed one
    GPUModelRunner.load_model, GPUModelRunner.sample = patched_load, patched_sample
    GPUModelRunner.on_target_weights_replaced = patched_replaced
