"""
One entry point that runs the checks and benchmarks the same way on any machine with one NVIDIA GPU: a laptop, a Modal
container, a rented pod. Cloud wrappers (cloud/) only build the environment and call this.

  smoke   a few minutes. Tests, the synthetic gates, short benchmarks. With --model also real hidden states from that model.
  full    the same steps at each benchmark's default settings. Needs --model. No full-tier run is on record (results/suite.jsonl
          holds smoke runs): the published numbers come from the single commands in how-to-repro.md.

Not run from here: tpc.bench.head_bits, rotation, turned, faiss_cmp, power_check, energy, int4_gptq, indexer_capture and
indexer_turned. Each says in its docstring what it needs and how to run it.

Every step is its own process. Its output is shown and kept in results/suite/<id>/<step>.log; one line per step is appended
to results/suite.jsonl. The suite exits non-zero if any step fails. Timed steps take the GPU lock themselves.

    python -m tpc.bench.suite --tier smoke [--model Qwen/Qwen3-0.6B] [--e2e] [--skip indexer,retrieval]
    python -m tpc.bench.suite --tier full --model Qwen/Qwen3-4B --e2e
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time

from tpc.bench.common import REPO, RESULTS, append, environment, run_id

PY = [sys.executable, "-m"]


def steps(tier: str, model: str | None, e2e: bool) -> list[tuple[str, list[str]]]:
    smoke = tier == "smoke"
    out = [("tests", PY + ["pytest", "-q", "-p", "no:cacheprovider"]),
           ("head_check_synthetic", PY + ["tpc.bench.head_check", "--synthetic", "32768x1024"]),
           ("head_bench_synthetic", PY + ["tpc.bench.head", "run", "--synthetic", "32768x1024", "--m", "1,8", "--rounds", "1", "--seconds", "2",
                                          "--warmup", "3", "--call-iters", "5", "--no-marlin"])]
    if model:
        cache = str(REPO / "cache" / ("states_" + re.sub(r"[^a-z0-9.]+", "-", model.split("/")[-1].lower()) + ("_smoke" if smoke else "") + ".pt"))
        out += [("states", PY + ["tpc.bench.states", "--model", model, "--out", cache] + (["--questions", "16", "--max-new-tokens", "128"] if smoke else [])),
                ("head_check", PY + ["tpc.bench.head_check", "--cache", cache]),
                ("head_adversarial", PY + ["tpc.bench.head_adversarial", "--cache", cache, "--out", str(RESULTS / "head_adversarial.jsonl")]),
                ("head_bench", PY + ["tpc.bench.head", "run", "--cache", cache] + (["--m", "1,8", "--rounds", "1", "--seconds", "2", "--warmup", "3", "--call-iters", "5"] if smoke else [])),
                ("spec", PY + ["tpc.bench.spec", "run", "--cache", cache] + (["--drafts", "3", "--rounds", "1", "--seconds", "2", "--rows", "64"] if smoke else []))]
    out += [("indexer", PY + ["tpc.bench.indexer", "run"] + (["--n", "8192", "--m", "4", "--bits", "4,8", "--structure", "0,0.8"] if smoke else [])),
            ("retrieval", PY + ["tpc.bench.retrieval", "run"] + (["--n", "65536", "--m", "16", "--closeness", "0,0.8", "--k", "1,10", "--rounds", "1", "--seconds", "2"] if smoke else []))]
    if e2e and model:
        out.append(("e2e", PY + ["tpc.e2e.run", "run", "--model", model, "--verify", "--cache", cache] + (["--requests", "16", "--concurrency", "4", "--rounds", "1", "--max-tokens", "64"] if smoke else [])))
    return out


# A step runs only when the steps it rests on passed. Timings rest on the correctness gate of their path, and everything rests
# on the tests: a speed number behind a failed gate is worthless.
NEEDS = {"head_check_synthetic": ("tests",), "head_bench_synthetic": ("head_check_synthetic",),
         "states": ("tests",), "head_check": ("states",), "head_adversarial": ("states",),
         "head_bench": ("head_check", "head_adversarial"), "spec": ("head_check", "head_adversarial"),
         "indexer": ("tests",), "retrieval": ("head_check_synthetic",), "e2e": ("head_check", "head_adversarial")}


def blocked(name: str, bad: dict) -> str | None:
    """Why `name` must not run: the first step it rests on that failed or was itself held back. None when it may run."""
    for need in NEEDS.get(name, ()):
        if need in bad:
            return f"{need} {bad[need]}"
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", choices=("smoke", "full"), default="smoke")
    p.add_argument("--model", help="a Hugging Face causal LM with a BF16 output head, for the steps on real hidden states")
    p.add_argument("--e2e", action="store_true", help="also serve the model with vLLM, with and without the two-pass head")
    p.add_argument("--skip", default="", help="step names to leave out, comma separated")
    a = p.parse_args()
    if a.tier == "full" and not a.model:
        sys.exit("--tier full needs --model")
    sid = run_id("suite")
    logs = RESULTS / "suite" / sid
    logs.mkdir(parents=True)
    env = environment()
    print(f"{sid}: {env.get('gpu_name')} ({env['platform']}), driver {env.get('driver')}, torch {env['torch']}", flush=True)
    skip, failed, bad, held = set(filter(None, a.skip.split(","))), [], {}, []
    for name, cmd in steps(a.tier, a.model, a.e2e):
        if name in skip:
            if any(name in v for v in NEEDS.values()):
                print(f"\n=== {name}: left out with --skip. The steps that rest on it run without this check from this run.", flush=True)
            continue
        why = blocked(name, bad)
        if why:
            bad[name] = "did not run"
            held.append(name)
            append(RESULTS / "suite.jsonl", {"run_id": sid, "kind": "suite", "tier": a.tier, "model": a.model, "step": name, "exit_code": None,
                                             "skipped_because": why, "seconds": 0.0, **env})
            print(f"\n=== {name}: NOT RUN, because {why}", flush=True)
            continue
        print(f"\n=== {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        with open(logs / f"{name}.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
        append(RESULTS / "suite.jsonl", {"run_id": sid, "kind": "suite", "tier": a.tier, "model": a.model, "step": name, "exit_code": code,
                                         "seconds": round(time.time() - t0, 1), **env})
        print(f"=== {name}: {'ok' if code == 0 else f'FAILED (exit {code})'} in {time.time() - t0:.0f} s", flush=True)
        if code:
            failed.append(name)
            bad[name] = "failed"
    print(f"\n{sid}: " + ("all steps passed" if not failed else "FAILED: " + ", ".join(failed)
                          + ("; NOT RUN because of that: " + ", ".join(held) if held else "")))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
