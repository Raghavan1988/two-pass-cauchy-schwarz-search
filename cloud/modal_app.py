"""
cloud/modal_app.py — PURPOSE
============================
Runs the platform-neutral suite (tpc/bench/suite.py) on one Modal GPU and brings the result files back.

    modal run cloud/modal_app.py                                  smoke test on an L4 with Qwen3-0.6B: minutes, well under $1
    modal run cloud/modal_app.py --e2e                            the same, plus vLLM with and without the two-pass head
    modal run cloud/modal_app.py --tier full --model Qwen/Qwen3-4B --gpu L40S --e2e --minutes 120
                                                                  a full run: real money, decide before you start it

Uploaded to Modal: tpc/, tests/, traces/, pyproject.toml and requirements.lock. Never cache/ (captured tensors), results/ or private notes.
Kept on Modal: one Volume with the Hugging Face download cache (`tpc-hf-cache`), so models are fetched once.
Brought back: results/cloud/<run id>/ on this machine. Records carry platform "modal" and the GPU's name.

The image installs requirements.lock, every package at its exact version (all but the Modal client, which Modal supplies), and
the function compares the installed versions with the lock before anything runs: a difference stops the run. torch 2.14 is a
CUDA 13 build: it needs an NVIDIA driver of the 580 series or newer, which the function also checks first.
Modal has data-centre GPUs only (T4, L4, A10, L40S, A100, H100, ...). For a consumer RTX 4090 use cloud/runpod_bootstrap.sh.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
REMOTE = "/root/repo"
SKIP = ["**/__pycache__/**", "**/*.pyc"]
OURS = ("modal",)                                                     # in the lock, but supplied by Modal inside the container


def locked() -> list[str]:
    """The pins of requirements.lock, read on this machine at build time and from its copy in the image inside the container."""
    for path in (ROOT / "requirements.lock", pathlib.Path(REMOTE, "requirements.lock")):
        if path.exists():
            pins = [x.strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")]
            return [x for x in pins if x.split("==")[0] not in OURS]
    raise FileNotFoundError("requirements.lock")


def differences(pins: list[str]) -> list[str]:
    """Packages whose installed version is not the locked one."""
    from importlib import metadata

    out = []
    for pin in pins:
        name, want = pin.split("==")
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = "missing"
        if have != want:
            out.append(f"{name}: locked {want}, installed {have}")
    return out


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")                            # Triton compiles a small launcher at first use
    .uv_pip_install(*locked())
    .env({"HF_HOME": "/hf", "TPC_PLATFORM": "modal", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_dir(ROOT / "tpc", f"{REMOTE}/tpc", ignore=SKIP)
    .add_local_dir(ROOT / "tests", f"{REMOTE}/tests", ignore=SKIP)
    .add_local_dir(ROOT / "traces", f"{REMOTE}/traces")
    .add_local_file(ROOT / "pyproject.toml", f"{REMOTE}/pyproject.toml")
    .add_local_file(ROOT / "requirements.lock", f"{REMOTE}/requirements.lock")
)
app = modal.App("tpc-bench", image=image)
hf_cache = modal.Volume.from_name("tpc-hf-cache", create_if_missing=True)


@app.function(gpu="L4", timeout=30 * 60, cpu=4, memory=32768, volumes={"/hf": hf_cache}, max_containers=1)
def suite(tier: str, model: str, e2e: bool, skip: str, git_sha: str) -> dict:
    import os

    probe = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU:", probe.stdout.strip() or probe.stderr.strip(), flush=True)
    pins = locked()
    wrong = differences(pins)
    print(f"environment: {len(pins) - len(wrong)} of {len(pins)} packages of requirements.lock are installed at the locked version", flush=True)
    if wrong:
        return {"exit_code": 3, "error": "the image does not match requirements.lock: " + "; ".join(wrong[:20]), "files": {}}
    import torch

    if not torch.cuda.is_available():
        return {"exit_code": 2, "error": f"torch {torch.__version__} cannot use this GPU (driver: {probe.stdout.strip()})", "files": {}}
    env = {**os.environ, "TPC_GIT_SHA": git_sha, "TPC_RESULTS": f"{REMOTE}/results"}
    cmd = [sys.executable, "-m", "tpc.bench.suite", "--tier", tier] + (["--model", model] if model else []) + (["--e2e"] if e2e else []) \
        + (["--skip", skip] if skip else [])
    code = subprocess.run(cmd, cwd=REMOTE, env=env).returncode
    hf_cache.commit()
    out = pathlib.Path(REMOTE, "results")
    keep = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".jsonl", ".log", ".json") and p.name != "server.log" and p.stat().st_size < 4 << 20]
    tails = {str(p.relative_to(out)) + ".tail": "".join(p.read_text(errors="replace").splitlines(True)[-60:]) for p in out.rglob("server.log")}
    return {"exit_code": code, "files": {**{str(p.relative_to(out)): p.read_text(errors="replace") for p in keep}, **tails}}


@app.local_entrypoint()
def main(tier: str = "smoke", model: str = "Qwen/Qwen3-0.6B", gpu: str = "L4", e2e: bool = False, skip: str = "", minutes: int = 30):
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    res = suite.with_options(gpu=gpu, timeout=minutes * 60).remote(tier, model, e2e, skip, sha + ("-dirty" if dirty else ""))
    dest = ROOT / "results" / "cloud" / time.strftime(f"modal-{gpu.lower()}-%Y%m%d-%H%M%S")
    for name, text in res["files"].items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(f"\n{len(res['files'])} result files in {dest.relative_to(ROOT)}; {time.time() - t0:.0f} s on the client's clock, GPU {gpu}")
    if res.get("error"):
        print("ERROR:", res["error"])
    if res["exit_code"]:
        raise SystemExit(f"suite failed with exit code {res['exit_code']}")
