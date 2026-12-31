"""
Single studies on a Modal GPU that are too large or too slow for a 16 GB laptop GPU. Every one of them costs real money: the GPU
is billed for as long as the job runs, up to its --minutes limit, so check the GPU's current price before starting one.
Account setup is as in cloud/modal_app.py (`modal setup`; no other credential is read).

    modal run --detach cloud/modal_jobs.py::retrieval [--rows 1048576] [--gpu L40S] [--minutes 100]
        Embeds BEIR Natural Questions (BeIR/nq) with sentence-transformers/all-mpnet-base-v2 on the GPU, then runs the retrieval
        work study, the top-1 kernel timing and the study of a first pass in rotated ("turned") axes on it. Data: captured
        embeddings of a public set, made and kept on Modal.

    modal run --detach cloud/modal_jobs.py::turned [--rows 1048576] [--gpu L40S] [--minutes 60]
        The kernel with its first pass in turned axes (tpc.bench.turned) on the embeddings an earlier `retrieval` run stored:
        its tests first, then gate, work and time.

    modal run --detach cloud/modal_jobs.py::faiss [--rows 1048576] [--gpu L40S] [--minutes 45]
        FAISS's exact GPU search (GpuIndexFlatIP, FP32 and FP16 storage) against the kernels here on the stored embeddings, with
        the check of the GPU's power reading (tpc.bench.power_check) and the turned kernel fitted to queries and to the corpus.
        FAISS runs in an environment of its own in the image.

    modal run --detach cloud/modal_jobs.py::spec [--model Qwen/Qwen3-4B] [--draft Qwen/Qwen3-0.6B] [--gpu L40S] [--minutes 120]
        Speculative decoding in vLLM with a draft model (tpc.e2e.run): vLLM's own head, two-pass on verification only, two-pass
        on both heads, then the verify gates.

    modal run --detach cloud/modal_jobs.py::qsa_fetch                      # no GPU: weights, tokenizer and documents into the Volume
    modal run --detach cloud/modal_jobs.py::qsa_capture [--docs 3] [--gpu H200] [--minutes 55]
        The tensors a learned sparse-attention indexer scores (tpc.bench.indexer_capture), from Qwen/Qwen4-35B-A3B on long public
        documents ("qsa" is this repository's short name for Qwen's sparse attention). That model needs a newer transformers
        than requirements.lock has, so these two run in an image of their own with its own pins (QSA_PINS). The captured tensors
        stay in the Volume: `modal volume get tpc-work qsa/<name> cache/qsa/`.

What the jobs took when they were run for the results in this repository (the sum of the step times in
results/cloud/<job>/steps.json; image build and container start come on top):

    retrieval     L40S       970 s   modal-retrieval-l40s-20261229-125416
    turned        L40S       555 s   modal-turned-l40s-20261229-140443
    faiss         L40S     1,140 s   modal-faiss-l40s-20261229-170931
    spec          L40S     2,063 s   modal-spec-l40s-20261229-141750
    qsa_fetch     no GPU     359 s   modal-qsa-fetch-20261229-193814 (113.7 GB of weights into the Volume `tpc-hf-cache`)
    qsa_capture   H200       170 s   modal-qsa-h200-20261229-195337

Uploaded to Modal: tpc/, tests/, traces/, pyproject.toml and requirements.lock. Never cache/ or results/.
Brought back: results/cloud/<name>/ with the result records and logs. Embeddings stay in the Modal Volume `tpc-work`; both
Volumes stay in your workspace until you delete them (`modal volume delete tpc-work`, `modal volume delete tpc-hf-cache`).
The image and its check against requirements.lock are copies of those in cloud/modal_app.py, so that each file runs on its own.

A job must outlive its client: a client machine that crashes takes a non-detached run with it. So start a job with
`modal run --detach`, and every job also writes what it returns to the Volume (`results/<name>.json`). If the client is gone
when the job ends:

    modal run cloud/modal_jobs.py::fetch --name <name>      # the name is printed at the start; `modal volume ls tpc-work results`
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
OURS = ("modal",)


def locked() -> list[str]:
    for path in (ROOT / "requirements.lock", pathlib.Path(REMOTE, "requirements.lock")):
        if path.exists():
            pins = [x.strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")]
            return [x for x in pins if x.split("==")[0] not in OURS]
    raise FileNotFoundError("requirements.lock")


def differences(pins: list[str]) -> list[str]:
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


base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")
    .uv_pip_install(*locked())
    .uv_pip_install("pyarrow")                                         # only to read public parquet files; the lock is checked afterwards
)


def with_repo(img):
    return (img.env({"HF_HOME": "/hf", "TPC_PLATFORM": "modal", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
            .add_local_dir(ROOT / "tpc", f"{REMOTE}/tpc", ignore=SKIP)
            .add_local_dir(ROOT / "tests", f"{REMOTE}/tests", ignore=SKIP)
            .add_local_dir(ROOT / "traces", f"{REMOTE}/traces")
            .add_local_file(ROOT / "pyproject.toml", f"{REMOTE}/pyproject.toml")
            .add_local_file(ROOT / "requirements.lock", f"{REMOTE}/requirements.lock"))


image = with_repo(base)
# FAISS's GPU build links CUDA 12 libraries and the locked torch is a CUDA 13 build: FAISS gets an environment of its own, and the
# locked one stays as it is (tpc/bench/faiss_child.py runs in /opt/faiss, everything else in the locked environment).
FAISS_PY = "/opt/faiss/bin/python"
faiss_image = with_repo(base.run_commands("python -m venv /opt/faiss", f"{FAISS_PY} -m pip install --no-cache-dir faiss-gpu==1.16.1 numpy==2.3.5"))
# Qwen4-35B-A3B loads from transformers 5.26 on; requirements.lock has 5.25.1 for vLLM 0.35.0. The capture only observes the model,
# so it gets these pins, the ones the local capture environment was tested with (tests/test_indexer_capture.py), and nothing of
# this image is compared with the locked one.
QSA_PINS = ("torch==2.14.0", "transformers==5.27.1", "accelerate==1.16.0", "huggingface-hub==2.8.0", "hf-xet==1.8.2", "safetensors==0.8.0",
            "tokenizers==0.23.3", "numpy==2.6.0")
qsa_image = with_repo(modal.Image.debian_slim(python_version="3.12").uv_pip_install(*QSA_PINS))
app = modal.App("tpc-jobs", image=image)
hf_cache = modal.Volume.from_name("tpc-hf-cache", create_if_missing=True)
work = modal.Volume.from_name("tpc-work", create_if_missing=True)
VOLUMES = {"/hf": hf_cache, "/work": work}


def ready() -> str | None:
    """None when the container matches requirements.lock and torch sees the GPU, otherwise what is wrong."""
    probe = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU:", probe.stdout.strip() or probe.stderr.strip(), flush=True)
    pins = locked()
    wrong = differences(pins)
    print(f"environment: {len(pins) - len(wrong)} of {len(pins)} packages of requirements.lock are installed at the locked version", flush=True)
    if wrong:
        return "the image does not match requirements.lock: " + "; ".join(wrong[:20])
    import torch

    return None if torch.cuda.is_available() else f"torch {torch.__version__} cannot use this GPU"


def step(name: str, args: list[str], env: dict, log: dict) -> int:
    """One `python -m ...` in the repo, its output shown and kept."""
    print(f"\n=== {name}: python -m {' '.join(args)}", flush=True)
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "-m", *args], cwd=REMOTE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    text = []
    for line in p.stdout:
        print(line, end="", flush=True)
        text.append(line)
    code = p.wait()
    log[name] = {"exit_code": code, "seconds": round(time.time() - t0, 1), "command": "python -m " + " ".join(args)}
    log.setdefault("_text", {})[name + ".log"] = "".join(text)[-(2 << 20):]
    return code


def collect(log: dict) -> dict:
    import json

    out = pathlib.Path(REMOTE, "results")
    files = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".jsonl", ".json") and p.stat().st_size < 8 << 20] if out.exists() else []
    text = log.pop("_text", {})
    return {"files": {**{str(p.relative_to(out)): p.read_text(errors="replace") for p in files}, **text, "steps.json": json.dumps(log, indent=1)},
            "exit_code": int(any(v["exit_code"] for v in log.values()))}


def keep(res: dict, name: str) -> dict:
    """The result goes to the Volume as well as back to the caller, so it survives a client that has disappeared."""
    import json

    path = pathlib.Path("/work/results", f"{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    work.commit()
    return res


@app.function(gpu="L40S", timeout=100 * 60, cpu=8, memory=65536, volumes=VOLUMES, max_containers=1)
def retrieval_job(rows: int, git_sha: str, name: str) -> dict:
    import os

    bad = ready()
    if bad:
        return keep({"exit_code": 3, "error": bad, "files": {}}, name)
    env = {**os.environ, "TPC_GIT_SHA": git_sha, "TPC_RESULTS": f"{REMOTE}/results"}
    emb, log = f"/work/emb_beir_nq_{rows}", {}
    if not pathlib.Path(emb, "meta.json").exists():
        if step("embed", ["tpc.bench.embed_beir", "--out", emb, "--rows", str(rows)], env, log):
            return keep({**collect(log), "error": "embedding failed"}, name)
        work.commit()
        hf_cache.commit()
    log.setdefault("_text", {})["embed_meta.json"] = pathlib.Path(emb, "meta.json").read_text()
    c, q = f"{emb}/corpus.pt", f"{emb}/queries.pt"
    # gate first in each step: every one compares with its native scan before it reports work or time
    step("work", ["tpc.bench.retrieval", "run", "--corpus", c, "--queries", q, "--bits", "3,4", "--k", "1,10,100", "--work-queries", "256", "--no-kernel"], env, log)
    step("kernel_524288", ["tpc.bench.retrieval", "run", "--corpus", c, "--queries", q, "--bits", "4", "--k", "1", "--work-queries", "8",
                           "--block-n", "128", "--kernel-m", "1,16"], env, log)
    step("kernel_1048576", ["tpc.bench.retrieval", "run", "--corpus", c, "--queries", q, "--bits", "4", "--k", "1", "--work-queries", "8",
                            "--block-n", "256", "--kernel-m", "1,16"], env, log)
    step("rotation", ["tpc.bench.rotation", "run", "--cache", f"{emb}/states.pt", "--rows", "512", "--groups", "64", "--avg", "2,3",
                      "--device", "cuda", "--threads", "8"], env, log)
    return keep(collect(log), name)


@app.function(gpu="L40S", timeout=60 * 60, cpu=8, memory=65536, volumes=VOLUMES, max_containers=1)
def turned_job(rows: int, git_sha: str, name: str) -> dict:
    """The turned kernel on the embeddings that retrieval_job stored: its tests, then gate, work and time (tpc.bench.turned)."""
    import os

    bad = ready()
    if bad:
        return keep({"exit_code": 3, "error": bad, "files": {}}, name)
    env = {**os.environ, "TPC_GIT_SHA": git_sha, "TPC_RESULTS": f"{REMOTE}/results"}
    emb, log = f"/work/emb_beir_nq_{rows}", {}
    if not pathlib.Path(emb, "states.pt").exists():
        return keep({"exit_code": 4, "error": f"{emb} is not on the Volume: run the retrieval job first", "files": {}}, name)
    log.setdefault("_text", {})["embed_meta.json"] = pathlib.Path(emb, "meta.json").read_text()
    if step("tests", ["pytest", "-q", "-p", "no:cacheprovider", "tests/test_turned.py", "tests/test_head.py", "tests/test_gpu.py"], env, log):
        return keep({**collect(log), "error": "the tests failed: nothing was timed"}, name)
    step("turned_262144", ["tpc.bench.turned", "run", "--cache", f"{emb}/states.pt", "--rows", "262144", "--block-n", "64", "--stored", "1,2,3,4"], env, log)
    step("turned_1048576", ["tpc.bench.turned", "run", "--cache", f"{emb}/states.pt", "--block-n", "256", "--stored", "1,2,3,4"], env, log)
    return keep(collect(log), name)


@app.function(image=faiss_image, gpu="L40S", timeout=45 * 60, cpu=8, memory=65536, volumes=VOLUMES, max_containers=1)
def faiss_job(rows: int, git_sha: str, name: str) -> dict:
    """
    On the embeddings that retrieval_job stored: the meter check (tpc.bench.power_check), FAISS's exact GPU search against the
    kernels here (tpc.bench.faiss_cmp) at 262,144 rows and at `rows`, and the turned kernel with axes fitted to queries and to
    the corpus (tpc.bench.turned --fit both).
    """
    import os

    bad = ready()
    if bad:
        return keep({"exit_code": 3, "error": bad, "files": {}}, name)
    env = {**os.environ, "TPC_GIT_SHA": git_sha, "TPC_RESULTS": f"{REMOTE}/results"}
    emb, log = f"/work/emb_beir_nq_{rows}", {}
    if not pathlib.Path(emb, "states.pt").exists():
        return keep({"exit_code": 4, "error": f"{emb} is not on the Volume: run the retrieval job first", "files": {}}, name)
    log.setdefault("_text", {})["embed_meta.json"] = pathlib.Path(emb, "meta.json").read_text()
    step("power_check", ["tpc.bench.power_check", "run"], env, log)
    cmp = ["tpc.bench.faiss_cmp", "run", "--cache", f"{emb}/states.pt", "--stored", "2,3", "--fit", "corpus", "--faiss-python", FAISS_PY, "--tmp", "/tmp/faiss_tmp"]
    step("faiss_262144", [*cmp, "--rows", "262144", "--block-n", "64"], env, log)
    step(f"faiss_{rows}", [*cmp, "--block-n", "256"], env, log)
    step("turned_fit", ["tpc.bench.turned", "run", "--cache", f"{emb}/states.pt", "--block-n", "256", "--stored", "1,2,3,4", "--fit", "both"], env, log)
    return keep(collect(log), name)


@app.function(image=qsa_image, timeout=120 * 60, cpu=8, memory=16384, volumes=VOLUMES, max_containers=1)
def qsa_fetch_job(model: str, tokens: int, docs: int, name: str) -> dict:
    """No GPU. The capture script's gate on a random model in this image, then the weights, the tokenizer and the documents into
    the Volume, then the document list again with the Hub switched off, as the GPU job will read it."""
    import os

    env, log = {**os.environ}, {}
    if step("check", ["tpc.bench.indexer_capture", "check"], env, log):
        return keep({**collect(log), "error": "the capture script's gate failed in this image: nothing was downloaded"}, name)
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = pathlib.Path(snapshot_download(model, max_workers=16))
    size, took = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()), round(time.time() - t0, 1)
    print(f"{model}: {size / 1e9:.1f} GB in {took:.0f} s at {path}", flush=True)
    step("documents", ["tpc.bench.indexer_capture", "docs", "--model", model, "--tokens", str(tokens), "--docs", str(docs), "--out", "/tmp/qsa_docs"], env, log)
    hf_cache.commit()
    step("offline", ["tpc.bench.indexer_capture", "docs", "--model", model, "--tokens", str(tokens), "--docs", str(docs), "--out", "/tmp/qsa_docs"],
         {**env, "HF_HUB_OFFLINE": "1"}, log)
    log["download"] = {"exit_code": 0, "seconds": took, "command": f"snapshot_download({model}): {size} bytes"}
    return keep(collect(log), name)


@app.function(image=qsa_image, gpu="H200", timeout=60 * 60, cpu=8, memory=32768, volumes=VOLUMES, max_containers=1)
def qsa_capture_job(model: str, tokens: int, docs: int, rows: int, fit_rows: int, chunk: int, budget: float, git_sha: str, name: str) -> dict:
    """The capture itself. Reads the weights from the Volume with the Hub switched off, so a missing file fails at once instead of
    downloading on the GPU's clock. The script cuts or skips documents to end inside `budget` minutes."""
    import os

    probe = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU:", probe.stdout.strip() or probe.stderr.strip(), flush=True)
    env, log, out = {**os.environ, "HF_HUB_OFFLINE": "1", "TPC_GIT_SHA": git_sha}, {}, f"/work/qsa/{name}"
    log["gpu"] = {"exit_code": probe.returncode, "seconds": 0.0, "command": probe.stdout.strip()}
    step("capture", ["tpc.bench.indexer_capture", "run", "--model", model, "--out", out, "--tokens", str(tokens), "--docs", str(docs), "--rows", str(rows),
                     "--fit-rows", str(fit_rows), "--chunk", str(chunk), "--device", "cuda", "--budget-min", str(budget)], env, log)
    index = pathlib.Path(out, "captures.json")
    if index.exists():
        log.setdefault("_text", {})["captures.json"] = index.read_text()
    work.commit()
    return keep(collect(log), name)


SPEC = '--speculative-config {"method":"draft_model","model":"%s","num_speculative_tokens":%d}'


@app.function(gpu="L40S", timeout=120 * 60, cpu=8, memory=65536, volumes=VOLUMES, max_containers=1)
def spec_job(model: str, draft: str, tokens: int, requests: int, rounds: int, git_sha: str, name: str) -> dict:
    """Speculative decoding in vLLM with a draft model: stock, two-pass on verification only, two-pass on both heads; then the verify gates."""
    import os

    bad = ready()
    if bad:
        return keep({"exit_code": 3, "error": bad, "files": {}}, name)
    env = {**os.environ, "TPC_GIT_SHA": git_sha, "TPC_RESULTS": f"{REMOTE}/results"}
    log, cache = {}, f"cache/states_{model.split('/')[-1].lower()}.pt"
    if step("states", ["tpc.bench.states", "--model", model, "--out", cache], env, log):      # the head weights the verify gate replays with
        return keep({**collect(log), "error": "capturing the states failed"}, name)
    hf_cache.commit()
    if step("head_check", ["tpc.bench.head_check", "--cache", cache], env, log):
        return keep({**collect(log), "error": "the head gate failed: nothing was timed"}, name)
    step("spec", ["tpc.e2e.run", "run", "--model", model, "--trace", "traces/gsm8k_heldout.jsonl", "--requests", str(requests), "--max-tokens", "512",
                  "--rounds", str(rounds), "--arms", "stock,two-pass-target,two-pass-draft,two-pass", "--verify-arms", "two-pass,two-pass-target", "--cache", cache,
                  "--serve-args", SPEC % (draft, tokens)], env, log)
    hf_cache.commit()
    return keep(collect(log), name)


def bring_back(res: dict, name: str, t0: float, gpu: str) -> None:
    dest = ROOT / "results" / "cloud" / name
    for file, text in res["files"].items():
        path = dest / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(f"\n{len(res['files'])} files in {dest.relative_to(ROOT)}; {time.time() - t0:.0f} s on the client's clock, GPU {gpu}")
    if res.get("error"):
        print("ERROR:", res["error"])
    if res["exit_code"]:
        raise SystemExit(f"a step failed (exit code {res['exit_code']}): read steps.json")


def sha() -> str:
    s = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "tpc", "cloud", "tests", "traces", "pyproject.toml",
                            "requirements.lock"], capture_output=True, text=True).stdout.strip()      # as tpc.bench.common.git_sha
    return s + ("-dirty" if dirty else "")


@app.local_entrypoint()
def retrieval(rows: int = 1048576, gpu: str = "L40S", minutes: int = 100):
    t0, name = time.time(), time.strftime(f"modal-retrieval-{gpu.lower()}-%Y%m%d-%H%M%S")
    print(f"job {name}: if this client disappears, fetch the result with `modal run cloud/modal_jobs.py::fetch --name {name}`", flush=True)
    res = retrieval_job.with_options(gpu=gpu, timeout=minutes * 60).remote(rows, sha(), name)
    bring_back(res, name, t0, gpu)


@app.local_entrypoint()
def turned(rows: int = 1048576, gpu: str = "L40S", minutes: int = 60):
    """The turned kernel on a Modal GPU. Needs the embeddings of an earlier `retrieval` run with the same --rows on the Volume."""
    name = time.strftime(f"modal-turned-{gpu.lower()}-%Y%m%d-%H%M%S")
    print(f"if this client goes away, the result stays on the Volume: modal run cloud/modal_jobs.py::fetch --name {name}", flush=True)
    t0 = time.time()
    bring_back(turned_job.with_options(gpu=gpu, timeout=minutes * 60).remote(rows, sha(), name), name, t0, gpu)


@app.local_entrypoint()
def spec(model: str = "Qwen/Qwen3-4B", draft: str = "Qwen/Qwen3-0.6B", tokens: int = 3, requests: int = 512, rounds: int = 3, gpu: str = "L40S",
         minutes: int = 120):
    """Speculative decoding end to end on a Modal GPU (tpc.e2e.run with a draft model)."""
    name = time.strftime(f"modal-spec-{gpu.lower()}-%Y%m%d-%H%M%S")
    print(f"if this client goes away, the result stays on the Volume: modal run cloud/modal_jobs.py::fetch --name {name}", flush=True)
    t0 = time.time()
    bring_back(spec_job.with_options(gpu=gpu, timeout=minutes * 60).remote(model, draft, tokens, requests, rounds, sha(), name), name, t0, gpu)


@app.local_entrypoint()
def faiss(rows: int = 1048576, gpu: str = "L40S", minutes: int = 45):
    """FAISS's exact GPU search against the kernels here, the meter check, and query-fitted against corpus-fitted axes."""
    name = time.strftime(f"modal-faiss-{gpu.lower()}-%Y%m%d-%H%M%S")
    print(f"if this client goes away, the result stays on the Volume: modal run cloud/modal_jobs.py::fetch --name {name}", flush=True)
    t0 = time.time()
    bring_back(faiss_job.with_options(gpu=gpu, timeout=minutes * 60).remote(rows, sha(), name), name, t0, gpu)


@app.local_entrypoint()
def qsa_fetch(model: str = "Qwen/Qwen4-35B-A3B", tokens: int = 131072, docs: int = 3):
    """Without a GPU: the weights of the indexer model, its tokenizer and the documents into the Volume `tpc-hf-cache`."""
    name = time.strftime("modal-qsa-fetch-%Y%m%d-%H%M%S")
    print(f"if this client goes away, the result stays on the Volume: modal run cloud/modal_jobs.py::fetch --name {name}", flush=True)
    t0 = time.time()
    bring_back(qsa_fetch_job.remote(model, tokens, docs, name), name, t0, "none")


@app.local_entrypoint()
def qsa_capture(model: str = "Qwen/Qwen4-35B-A3B", tokens: int = 131072, docs: int = 3, rows: int = 96, fit_rows: int = 2048, chunk: int = 2048,
                budget: float = 40.0, gpu: str = "H200", minutes: int = 55):
    """Queries and block keys of the model's indexers on long documents. Run `qsa_fetch` first. The tensors stay in the Volume."""
    name = time.strftime(f"modal-qsa-{gpu.lower()}-%Y%m%d-%H%M%S")
    print(f"if this client goes away, the result stays on the Volume: modal run cloud/modal_jobs.py::fetch --name {name}", flush=True)
    print(f"the tensors: modal volume get tpc-work qsa/{name} cache/qsa/", flush=True)
    t0 = time.time()
    bring_back(qsa_capture_job.with_options(gpu=gpu, timeout=minutes * 60).remote(model, tokens, docs, rows, fit_rows, chunk, budget, sha(), name), name, t0, gpu)


@app.local_entrypoint()
def fetch(name: str):
    """Bring back the stored result of a job whose client was gone when it ended. Reads the Volume from here: no container, no GPU."""
    import json

    bring_back(json.loads(b"".join(work.read_file(f"results/{name}.json"))), name, time.time(), "as stored (the time is that of the fetch)")
