"""
Real inputs for the output-head checks and benchmarks: the final hidden state at every position where a model predicts an
answer token, the token it predicted there, and the model's output-head weights.

The model answers the trace's questions greedily through Hugging Face transformers (no serving engine). Each answer is then
run once more without padding, so every state is the one an unbatched forward pass produces.

    python -m tpc.bench.states --model Qwen/Qwen3-4B --out cache/states_qwen3-4b.pt [--questions 64] [--max-new-tokens 256]
    python -m tpc.bench.states --trace traces/mgsm_2750.jsonl --questions 550 --out cache/states_qwen3-4b_mgsm.pt

The file holds  h [T, K] bf16,  w [N, K] bf16,  next [T] token ids,  seq [T] question index (consecutive rows of one
question are consecutive positions, which the speculative-verification study needs),  ids, the trace id of every question (seq
indexes it; tpc/bench/head_sets.py groups rows by it), and  src, a description.
Captured tensors stay local: cache/ is git-ignored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tpc.bench.common import REPO, gpu_lock

TRACE = REPO / "traces" / "gsm8k_200.jsonl"


def capture(model_name: str, questions: int, max_new_tokens: int, batch: int, trace: Path = TRACE) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = [json.loads(x) for x in trace.read_text().splitlines()][:questions]
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda().eval()
    w = model.get_output_embeddings().weight.detach()
    hs, nxt, seq, agree = [], [], [], 0
    for b in range(0, len(items), batch):
        chunk = items[b:b + batch]
        # enable_thinking=False: Qwen3's template then opens no reasoning block (other templates ignore the argument)
        prompts = [tok.apply_chat_template(i["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        for j in range(len(chunk)):
            n = int(enc.attention_mask[j].sum())
            ids = gen[j, enc.input_ids.shape[1] - n:]
            answer = ids[n:]
            stop = (answer == tok.eos_token_id).nonzero()
            ids = ids[: n + (int(stop[0]) + 1 if len(stop) else len(answer))]
            if len(ids) == n:
                continue
            h = model.get_decoder()(ids[None]).last_hidden_state[0][n - 1:-1]
            agree += int((torch.nn.functional.linear(h, w).float().argmax(-1) == ids[n:]).sum())
            hs.append(h.cpu())
            nxt.append(ids[n:].cpu())
            seq.append(torch.full((len(h),), b + j))
    h = torch.cat(hs)
    src = f"{model_name}, {len(hs)} questions of {trace.name}, greedy, up to {max_new_tokens} new tokens"
    print(f"{src}: {tuple(h.shape)} states, head {tuple(w.shape)} {w.dtype}; unpadded argmax equals the generated token at {agree / len(h):.2%} of positions")
    return {"h": h, "w": w.cpu().clone(), "next": torch.cat(nxt), "seq": torch.cat(seq), "ids": [i["id"] for i in items], "src": src}


def load_states(cache: str, device: str = "cuda"):
    """(h, w, src) on `device`."""
    d = torch.load(cache)
    return d["h"].to(device), d["w"].to(device), d["src"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--out", required=True)
    p.add_argument("--questions", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--trace", default=str(TRACE), help="the request trace whose first --questions requests the model answers")
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock(), torch.inference_mode():
        torch.save(capture(a.model, a.questions, a.max_new_tokens, a.batch, Path(a.trace)), a.out)


if __name__ == "__main__":
    main()
