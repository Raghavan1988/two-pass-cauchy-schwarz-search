"""
End-to-end runs against vLLM 0.35.0: server.py starts and stops `vllm serve`, client.py replays a request trace and times it,
score.py grades the answers, and run.py compares output heads (`python -m tpc.e2e.run`).
"""
