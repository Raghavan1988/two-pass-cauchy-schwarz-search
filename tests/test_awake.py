"""The sleep inhibitor of tpc.bench.common: held for as long as a measurement holds the GPU lock, and never longer than its process."""
import os
import shutil
import subprocess
import sys
import time
import uuid

import pytest

from tpc.bench import common


def _listed(tag: str) -> str:
    """The lines of logind's inhibitor list that carry this tag."""
    out = subprocess.run(["systemd-inhibit", "--list", "--no-pager"], capture_output=True, text=True, timeout=10).stdout
    return "\n".join(x for x in out.splitlines() if tag in x)


def _gone(tag: str, seconds: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if not _listed(tag):
            return True
        time.sleep(0.1)
    return False


def test_awake_does_nothing_where_there_is_no_systemd(monkeypatch, capsys):
    monkeypatch.setattr(common.shutil, "which", lambda name: None)       # a container, a cloud GPU
    with common.awake("no systemd here") as held:
        assert held == []
    assert capsys.readouterr().out == ""                                 # and it is silent about it


def test_awake_says_so_when_the_inhibitor_is_refused(monkeypatch, capsys):
    refuse, tail = shutil.which("false"), shutil.which("tail")
    if not refuse or not tail:
        pytest.skip("needs `false` and `tail`")
    monkeypatch.setattr(common.shutil, "which", lambda name: tail if name == "tail" else refuse)   # every inhibitor exits at once
    with common.awake("refused") as held:
        assert held == []
    assert "no sleep inhibitor" in capsys.readouterr().out


needs_logind = pytest.mark.skipif(not shutil.which("systemd-inhibit"), reason="needs systemd-inhibit")


@needs_logind
def test_awake_holds_the_lid_switch_and_lets_go():
    tag = f"tpc-test-{uuid.uuid4().hex[:8]}"
    with common.awake(tag) as held:
        if not held:
            pytest.skip("this session may not take an inhibitor")
        line = _listed(tag)
        assert "handle-lid-switch" in line and "sleep" in line and "block" in line
    assert _gone(tag)


@needs_logind
def test_the_gpu_lock_keeps_the_machine_awake(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "LOCK", tmp_path / "gpu.lock")
    with common.awake("probe") as held:
        if not held:
            pytest.skip("this session may not take an inhibitor")
    with common.gpu_lock():
        assert "handle-lid-switch" in _listed("a GPU measurement is running")


@needs_logind
def test_a_killed_process_does_not_leave_the_inhibitor_behind():
    tag = f"tpc-test-{uuid.uuid4().hex[:8]}"
    code = ("import os, signal, sys, time\n"
            "from tpc.bench.common import awake\n"
            f"with awake({tag!r}) as held:\n"
            "    print('held' if held else 'none', flush=True)\n"
            "    time.sleep(0.3)\n"
            "    os.kill(os.getpid(), signal.SIGKILL)\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                       env={**os.environ, "PYTHONPATH": str(common.REPO)})
    if p.stdout.strip() != "held":
        pytest.skip("this session may not take an inhibitor")
    assert p.returncode < 0                                              # it was killed, with no chance to clean up
    assert _gone(tag)                                                    # the helper saw it go and released the inhibitor
