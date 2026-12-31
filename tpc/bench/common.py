"""
What every benchmark shares: one GPU job at a time (`gpu_lock`, which also keeps the machine awake), CUDA-graph timing, a
10 Hz monitor of clock, temperature, power and power source, and append-only JSONL records that say where they were measured.

Timing method. Serving engines replay decode steps as CUDA graphs, so launches are timed the same way:
    graph_of(fn, reps), drive(g, calls, seconds)   one graph holding `reps` calls on `reps` different inputs, replayed for a
                         fixed time: the mean cost per call, with the least overhead. Host clock, synchronised at both ends
    each_call(fn, n_inputs, iters)                 one graph per input, each replay timed by itself with CUDA events: the
                         per-call distribution (p50, p95, max). A two-pass search does data-dependent work, so its tail
                         matters and a mean hides it.

Clocks are left as the driver sets them and are recorded, because a GPU that heats up or hits its power limit changes speed
mid-run. `locked_clock` pins the clock instead. It is the only thing here that needs root (passwordless `sudo nvidia-smi`),
and it runs only when a benchmark is given --clock.

One GPU is assumed, index 0: the clock pin, the monitor and the driver query all address it.

Environment:
    TPC_RESULTS    directory of the result files (default results/). Set it to results/cloud/<run> to `report` a cloud run
    TPC_GPU_LOCK   lock file of `gpu_lock` (default /tmp/tpc-gpu0.lock)
    TPC_PLATFORM   the `platform` field of every record (default local)
    TPC_GIT_SHA    the `git_sha` field where there is no .git (the cloud wrappers set it)
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("TPC_RESULTS", REPO / "results"))
LOCK = Path(os.environ.get("TPC_GPU_LOCK", "/tmp/tpc-gpu0.lock"))


def run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}-{os.urandom(3).hex()}"


CODE = ("tpc", "cloud", "tests", "traces", "pyproject.toml", "requirements.lock")     # what a result depends on


def git_sha() -> str:
    """The commit, with `-dirty` if code or inputs differ from it. Result files appended by earlier runs do not count."""
    if os.environ.get("TPC_GIT_SHA"):                                 # set by cloud wrappers: the container has no .git
        return os.environ["TPC_GIT_SHA"]
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", *CODE], capture_output=True, text=True, timeout=10).stdout.strip()
        return (sha or "unknown") + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def append(path: Path | str, rec: dict) -> None:
    """One JSON line per attempt. Result files are append-only: never edit or delete a line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def ac_online(root: Path = Path("/sys/class/power_supply")) -> int | None:
    """1 on mains power, 0 on battery, None when the machine does not say (a desktop, a cloud GPU, a container)."""
    try:
        mains = [int((d / "online").read_text()) for d in root.iterdir() if (d / "type").read_text().strip() == "Mains"]
    except (OSError, ValueError):
        return None
    return max(mains) if mains else None


@contextlib.contextmanager
def awake(why: str = "a GPU measurement is running"):
    """
    Keeps the machine from going to sleep while a measurement runs. A suspend with a job on the GPU can crash the NVIDIA
    driver, and on a laptop a lid switch that fires for a few seconds is enough: that ended one series during development.
    Two inhibitors are held, neither of which needs root:
        logind  `systemd-inhibit`        the lid switch, sleep and idle
        gnome   `gnome-session-inhibit`  the desktop's own suspend when idle, which a logind inhibitor of the same user does not stop
    One helper process holds both. It watches this process and lets go when this process ends, however it ends, so a killed run
    cannot leave the machine unable to sleep. Yields the names of the inhibitors held. The list is empty, and nothing is
    printed, where there is no systemd (a container, a cloud GPU); where systemd is present but refuses, a note is printed.
    """
    logind, gnome, tail = shutil.which("systemd-inhibit"), shutil.which("gnome-session-inhibit"), shutil.which("tail")
    watch = [tail, f"--pid={os.getpid()}", "-f", "/dev/null"]              # ends when this process does
    lock = [logind, "--what=handle-lid-switch:sleep:idle", "--mode=block", "--who=tpc", f"--why={why}"]
    tries = []                                                          # both first; logind alone where there is no GNOME session
    if logind and tail:
        if gnome:
            tries.append((["logind", "gnome"], lock + [gnome, "--inhibit", "suspend:idle", "--reason", why] + watch))
        tries.append((["logind"], lock + watch))
    proc, held = None, []
    for names, cmd in tries:
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            continue
        t0 = time.monotonic()
        while p.poll() is None and time.monotonic() - t0 < 0.5:        # a refused inhibitor ends its helper at once
            time.sleep(0.05)
        if p.poll() is None:
            proc, held = p, names
            break
    if tries and not held:
        print("NOTE: no sleep inhibitor could be taken. If this machine suspends during the run (a lid switch, an idle timer), the run is lost.", flush=True)
    try:
        yield held
    finally:
        if proc is not None:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGTERM)                      # the helper and what it started: its own process group
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)


@contextlib.contextmanager
def gpu_lock():
    """
    Exclusive lock: two measurements on one GPU would time each other. Says so loudly when the machine runs on battery, and keeps
    the machine awake for as long as the lock is held (`awake`).
    """
    if ac_online() == 0:
        print("WARNING: this machine is ON BATTERY. A GPU on battery is throttled: timings from this run are not evidence. "
              "Records carry ac_online_min = 0.", flush=True)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another GPU job holds {LOCK}; run one measurement at a time") from None
        with awake():
            yield


@contextlib.contextmanager
def locked_clock(mhz: int | None):
    """
    Pin the GPU's graphics clock so implementations are compared at one frequency, and always release it afterwards.
    Needs passwordless `sudo nvidia-smi`. A run killed with SIGKILL leaves the lock on: release it with `sudo nvidia-smi -rgc`.
    """
    if not mhz:
        yield
        return
    r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", "0", "-lgc", f"{mhz},{mhz}"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"could not lock the GPU clock at {mhz} MHz: {(r.stdout + r.stderr).strip()[:200]}")
    try:
        yield
    finally:
        subprocess.run(["sudo", "-n", "nvidia-smi", "-i", "0", "-rgc"], capture_output=True, text=True)


def environment() -> dict:
    """Where a record was measured. No host or user names."""
    import torch

    env = {"git_sha": git_sha(), "torch": torch.__version__, "platform": os.environ.get("TPC_PLATFORM", "local"),
           "timestamp": datetime.now().isoformat(timespec="seconds")}
    for mod in ("triton", "vllm"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu_name=p.name, gpu_memory_gb=round(p.total_memory / 2**30, 1), gpu_capability=f"{p.major}.{p.minor}")
        try:
            q = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=driver_version,power.limit", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=10).stdout.strip().split(", ")
            env.update(driver=q[0], power_limit=q[1] if len(q) > 1 else None, ac_online=ac_online())
        except Exception:
            pass
    return env


class Monitor:
    """
    Samples graphics clock, temperature, power and the power source (mains or battery) at 10 Hz. Silent no-op when NVML is missing.
    `ac_online_min` = 0 in a record means the machine was on battery at some sample of the timed window: do not use its timing.
    """

    def __init__(self, hz: float = 10.0):
        self.dt, self.rows, self._stop, self._h = 1 / hz, [], threading.Event(), None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass

    def read(self) -> dict:
        nv, h, row = self._nv, self._h, {"t": time.monotonic(), "ac_online": ac_online()}
        for key, fn in (("clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS)),
                        ("temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                        ("power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000)):
            try:
                row[key] = fn()
            except Exception:
                row[key] = None
        return row

    def __enter__(self):
        if self._h is not None:
            def loop():
                while not self._stop.wait(self.dt):
                    self.rows.append(self.read())
            self._t = threading.Thread(target=loop, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._h is not None:
            self._t.join(timeout=2)

    def summary(self, t0: float | None = None, t1: float | None = None) -> dict:
        rows = [r for r in self.rows if (t0 is None or r["t"] >= t0) and (t1 is None or r["t"] <= t1)]
        ac = [r["ac_online"] for r in rows if r.get("ac_online") is not None]
        out = {"monitor_samples": len(rows), "ac_online_min": min(ac) if ac else None, "on_battery_samples": sum(v == 0 for v in ac) if ac else None}
        for key in ("clock_mhz", "temp_c", "power_w"):
            v = [r[key] for r in rows if r.get(key) is not None]
            if v:
                out.update({f"{key}_mean": round(sum(v) / len(v), 2), f"{key}_min": min(v), f"{key}_max": max(v)})
        return out


def graph_of(fn, reps: int):
    """Capture fn(0), fn(1), ... fn(reps - 1) in one CUDA graph. Warm-up and Triton compilation happen outside the capture."""
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(min(3, reps)):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    return g


def replay_us(g, calls: int, iters: int) -> list[float]:
    """`iters` timed replays of a graph of `calls` calls: microseconds per call, one value per replay."""
    import torch

    out = []
    for _ in range(iters):
        b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        b.record()
        g.replay()
        e.record()
        e.synchronize()
        out.append(b.elapsed_time(e) * 1e3 / calls)
    return out


def each_call(fn, n_inputs: int, iters: int) -> list[float]:
    """One graph per input, every replay timed alone: microseconds per call, n_inputs * iters values."""
    graphs = [graph_of(lambda _, i=i: fn(i), 1) for i in range(n_inputs)]
    out = []
    for _ in range(iters):
        for g in graphs:
            out += replay_us(g, 1, 1)
    return out


def each_input(fn, xs: list, iters: int) -> list[float]:
    """
    fn timed on every input alone: one CUDA graph over a fixed buffer, each input copied into it before its replay, and only the
    replay timed (CUDA events). Microseconds per call, len(xs) * iters values. One graph, because a graph per input keeps its own
    outputs: 1,024 graphs of a scan over 1,048,576 rows do not fit a 16 GB GPU.
    """
    buf = xs[0].clone()
    g = graph_of(lambda _: fn(buf), 1)
    out = []
    for _ in range(iters):
        for x in xs:
            buf.copy_(x)
            out += replay_us(g, 1, 1)
    return out


def built(make):
    """make() with the GPU drained before and after: (what it returned, seconds). For the build cost of an index."""
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = make()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def print_builds(recs: list[dict], base: str, saved_us: dict) -> None:
    """
    The build table of a retrieval report. `saved_us[impl]` is the time a query saves against `base` at batch 1; the build is
    paid back after build seconds / that. Builds are timed once, on a warm process, and include the copy to the GPU where the
    implementation makes one.
    """
    rows = [r for r in recs if r.get("record") == "build"]
    if not rows:
        return
    print(f"build, timed once: seconds to fit the axes and to make the index, the bytes it adds to the stored rows, and the queries after which "
          f"it has paid for itself against {base} at batch 1")
    print(f"          {'':<19}{'fit s':>8}{'build s':>9}{'extra MB':>10}{'of the rows':>13}{'paid back after':>17}")
    for r in rows:
        s = saved_us.get(r["impl"])
        total = (r.get("fit_s") or 0.0) + r["build_s"]
        back = f"{total * 1e6 / s:>10,.0f} queries" if s and s > 0 else f"{'never' if s is not None else '':>17}"
        print(f"          {r['impl']:<19}" + (f"{r['fit_s']:>8.2f}" if r.get("fit_s") is not None else f"{'':>8}") + f"{r['build_s']:>9.2f}"
              f"{r['extra_bytes'] / 1e6:>10.1f}{r['extra_bytes'] / r['rows_bytes']:>12.2f}x{back:>17}")


SAMPLING = "every query once per pass, shuffled; the last batch is filled from the start of the same order"


def passes(n: int, m: int, seed: int):
    """
    Batches of m that together hold every one of n queries: a shuffled order cut into ceil(n / m) batches, int64 [B, m]. A timed
    pass over these weighs every query equally, the hard ones included. (Until 2026-12-30 the retrieval benchmarks timed 20
    random batches per size: at batch 1 that is 20 of the queries, and a rare query that needs thousands of blocks was usually
    not among them.)
    """
    import torch

    order_ = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return order_[torch.arange(-(-n // m) * m) % n].reshape(-1, m)       # the last batch is filled from the start of the order


def tail(us: list[float]) -> dict:
    """Per-call times of every batch of a pass, as record fields."""
    q = quantiles(us, (0.5, 0.95, 0.99))
    return {"us_call_mean": q["mean"], "us_call_p50": q["p50"], "us_call_p95": q["p95"], "us_call_p99": q["p99"], "us_call_max": q["max"], "calls_timed": q["n"]}


def print_tails(recs: list[dict]) -> None:
    """The per-call table of a retrieval report: one graph per batch, each replay timed alone on the GPU."""
    rows = [r for r in recs if r.get("record") == "tail"]
    if not rows:
        return
    print("each batch timed alone (microseconds per call over every batch of a pass; the mean above is the figure to compare):")
    for m in sorted({r["m"] for r in rows}):
        print(f"batch {m}: {'':<19}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>10}{'batches':>9}")
        for r in rows:
            if r["m"] == m:
                print(f"          {r['impl']:<19}{r['us_call_mean']:>9.1f}{r['us_call_p50']:>9.1f}{r['us_call_p95']:>9.1f}{r['us_call_p99']:>9.1f}"
                      f"{r['us_call_max']:>10.1f}{r['calls_timed'] // max(1, r.get('tail_iters', 1)):>9}")


def drive(g, calls: int, seconds: float) -> tuple[int, float, float]:
    """Replay a graph for `seconds`. Returns (calls made, t0, t1) on the host clock, synchronised at both ends."""
    import torch

    torch.cuda.synchronize()
    n, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        g.replay()
        g.replay()
        n += 2 * calls
        torch.cuda.synchronize()
    return n, t0, time.monotonic()


def quantiles(v: list[float], qs=(0.5, 0.95, 0.99)) -> dict:
    s = sorted(v)
    out = {f"p{round(q * 100)}": s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))] for q in qs}
    out.update(mean=sum(s) / len(s), min=s[0], max=s[-1], n=len(s))
    return out


def order(impls, rnd: int) -> list[str]:
    """
    Rotate by one place per round, and reverse on every second pass through the rotations. Over 2 * len(impls) rounds every
    implementation runs in every position equally often and follows each neighbour equally often.
    """
    n = len(impls)
    r = rnd % n
    o = list(impls[r:]) + list(impls[:r])
    return o[::-1] if (rnd // n) % 2 else o
