"""
tpc/e2e/client.py — PURPOSE
===========================
Replays a fixed request trace against an OpenAI-compatible server with streaming, and times every request.

  ttft_ms    request sent -> first content token received           (time to first token)
  tpot_ms    (last token - first token) / (output tokens - 1)       (time per output token)
  e2e_ms     request sent -> stream closed
Token counts come from the server's usage report, not from counting chunks: a server may pack several tokens in one chunk.

Every request is greedy (temperature 0, seed 0, thinking off), so both arms of a comparison are asked for the same tokens.

  closed loop   `concurrency` requests are in flight at all times: a steady batch size, the right setting to compare steps
  open loop     each request is sent at its `arrival_s` from the trace: bursts and idle gaps, as in real traffic
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

SAMPLING = {"temperature": 0.0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


def payload(item: dict, max_tokens: int | None, thinking: bool = False) -> dict:
    """`thinking` lets the model reason before it answers (Qwen3's chat template): much longer outputs, still greedy."""
    return {"model": "model", "messages": item["messages"], "max_tokens": max_tokens or item["max_tokens"], "stream": True,
            "stream_options": {"include_usage": True}, **SAMPLING, "chat_template_kwargs": {"enable_thinking": thinking}}


def one(client, url: str, item: dict, max_tokens: int | None, t_zero: float, thinking: bool = False) -> dict:
    rec = {"id": item["id"], "error": None, "completion_tokens": None, "prompt_tokens": None, "finish_reason": None}
    text, first, last = [], None, None
    sent = time.perf_counter()
    rec["sent_s"] = sent - t_zero
    try:
        with client.stream("POST", url + "/v1/chat/completions", json=payload(item, max_tokens, thinking)) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                now = time.perf_counter()
                if chunk.get("usage"):
                    rec["completion_tokens"], rec["prompt_tokens"] = chunk["usage"]["completion_tokens"], chunk["usage"]["prompt_tokens"]
                for c in chunk.get("choices") or []:
                    rec["finish_reason"] = c.get("finish_reason") or rec["finish_reason"]
                    piece = (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content")
                    if piece:
                        first, last = first or now, now
                        text.append(piece)
    except Exception as e:
        rec["error"] = repr(e)[:300]
    done = time.perf_counter()
    n = rec["completion_tokens"]
    rec["e2e_ms"] = (done - sent) * 1e3
    rec["ttft_ms"] = (first - sent) * 1e3 if first else None
    rec["tpot_ms"] = (last - first) * 1e3 / (n - 1) if first and n and n > 1 else None
    rec["text"] = "".join(text)
    rec["text_sha256"] = hashlib.sha256(rec["text"].encode()).hexdigest()
    return rec


def replay(url: str, items: list[dict], concurrency: int = 8, mode: str = "closed", max_tokens: int | None = None,
           thinking: bool = False) -> tuple[list[dict], float]:
    """Returns (one record per request in trace order, wall seconds)."""
    import httpx

    if mode not in ("closed", "open"):
        raise ValueError(f"unknown mode {mode!r}")
    t_zero = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0), limits=httpx.Limits(max_connections=None)) as client:
        def go(item):
            if mode == "open":
                wait = t_zero + item["arrival_s"] - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            return one(client, url, item, max_tokens, t_zero, thinking)

        with ThreadPoolExecutor(concurrency if mode == "closed" else len(items)) as pool:
            out = list(pool.map(go, items))
    return out, time.perf_counter() - t_zero


def close_out(url: str) -> None:
    """
    One 1-token request that is NOT greedy. The head plugin leaves such a step to vLLM and writes its counters when it sees
    one, so after this call the counters on disk cover everything served so far. Sent outside every timed window.
    """
    import httpx

    body = {"model": "model", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1, "temperature": 1.0, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    with httpx.Client(timeout=120.0) as client:
        client.post(url + "/v1/chat/completions", json=body).raise_for_status()


def warm_up(url: str, items: list[dict], n: int = 4) -> None:
    """A few short requests outside the measured window: compiles kernels and fills caches."""
    import httpx

    with httpx.Client(timeout=600.0) as client:
        threads = [threading.Thread(target=one, args=(client, url, it, 32, time.perf_counter())) for it in items[:n]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
