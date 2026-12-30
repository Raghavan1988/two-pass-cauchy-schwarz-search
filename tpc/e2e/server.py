"""
Starts and stops one `vllm serve` process for an end-to-end run, with or without the two-pass output head. Imported by
tpc/e2e/run.py; not a command of its own.

Every arm runs the same command. Only the environment differs: TPC_HEAD is unset for the stock server, 1 for the two-pass
head, or another mode name of tpc/head/plugin/. The step timer plugin records for every arm when a steps file is given.
Only the process group this module started is ever signalled.
"""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLUGIN, TIMER = REPO / "tpc" / "head" / "plugin", REPO / "tpc" / "head" / "step_timer"
OURS = ("TPC_HEAD", "TPC_HEAD_STATS", "TPC_HEAD_VERIFY", "TPC_STEP_TIMER", "TPC_HEAD_INT4")


def vllm_bin() -> str:
    """The `vllm` of this Python environment: another one on PATH could be another version."""
    exe = Path(sys.executable).parent / "vllm"
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not found: install the pinned environment (uv pip install -r requirements.lock)")
    return str(exe)


def command(model: str, port: int, max_model_len: int = 4096, gpu_memory: float = 0.85, extra: tuple[str, ...] = ()) -> list[str]:
    return [vllm_bin(), "serve", model, "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(gpu_memory), "--seed", "0",
            "--port", str(port), "--served-model-name", "model", *extra]


def environment(head: bool | str | None, stats: Path | None = None, verify: bool = False, steps: Path | None = None,
                int4: Path | str | None = None) -> dict[str, str]:
    """`head`: False or None for the stock server, True for the two-pass head, or a TPC_HEAD mode name (see the plugin)."""
    env = {k: v for k, v in os.environ.items() if k not in OURS}
    env["PYTHONPATH"] = os.pathsep.join([str(PLUGIN), str(TIMER)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if head:
        env["TPC_HEAD"] = "1" if head is True else str(head)
        if stats:
            env["TPC_HEAD_STATS"] = str(stats)
        if verify:
            env["TPC_HEAD_VERIFY"] = "1"
        if int4:
            env["TPC_HEAD_INT4"] = str(int4)
    if steps:
        env["TPC_STEP_TIMER"] = str(steps)
    return env


def healthy(base_url: str) -> bool:
    import httpx

    try:
        return httpx.get(base_url + "/health", timeout=2).status_code == 200
    except Exception:
        return False


def wait_healthy(proc: subprocess.Popen, base_url: str, log: Path, timeout_s: float = 900.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode} during start-up. Log tail:\n" + "".join(open(log).readlines()[-40:]))
        if healthy(base_url):
            return time.monotonic() - t0
        time.sleep(2)
    raise TimeoutError(f"vLLM not healthy after {timeout_s:.0f} s; see {log}")


def _alive(pgid: int, proc: subprocess.Popen) -> bool:
    proc.poll()                                                       # reap the parent so it is not counted as a zombie
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop(proc: subprocess.Popen, grace_s: float = 30.0, kill_wait_s: float = 15.0) -> None:
    """SIGINT our process group, wait, then SIGKILL what is left of it."""
    pgid = proc.pid
    for sig, wait_s in ((signal.SIGINT, grace_s), (signal.SIGKILL, kill_wait_s)):
        if not _alive(pgid, proc):
            return
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        end = time.monotonic() + wait_s
        while _alive(pgid, proc) and time.monotonic() < end:
            time.sleep(0.25)
    if _alive(pgid, proc):
        raise RuntimeError(f"server process group {pgid} is still alive after SIGKILL")


@contextlib.contextmanager
def serving(model: str, port: int, log: Path, head: bool | str | None, stats: Path | None = None, verify: bool = False, steps: Path | None = None,
            extra: tuple[str, ...] = (), max_model_len: int = 4096, gpu_memory: float = 0.85, int4: Path | str | None = None):
    """Yields (base_url, seconds to healthy). Refuses to start if something already answers on the port."""
    url = f"http://127.0.0.1:{port}"
    if healthy(url):
        raise RuntimeError(f"something already serves on {url}: choose another --port")
    cmd = command(model, port, max_model_len, gpu_memory, extra)
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=environment(head, stats, verify, steps, int4))
    try:
        yield url, wait_healthy(proc, url, log)
    finally:
        stop(proc)
