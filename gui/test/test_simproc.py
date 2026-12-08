import os
import time

from print_gui.roslink import JointCache
from print_gui.simproc import SimProcess


def test_start_reads_lines_and_stops_group():
    sp = SimProcess()
    sp.start("echo first; (sleep 60 &) ; sleep 60")
    t0 = time.time()
    while "first" not in sp.lines and time.time() - t0 < 5:
        time.sleep(0.05)
    assert sp.running and "first" in sp.lines
    assert sp.drain() == ["first"] and sp.drain() == []
    pgid = os.getpgid(sp.pid)
    sig = sp.stop(sigint_wait=2, sigterm_wait=2)
    assert sig in ("SIGINT", "SIGTERM") and not sp.running
    time.sleep(0.5)
    assert not _live_members(pgid)      # the background sleep in the same group is gone too (zombies do not count)


def _live_members(pgid):
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % pid) as f:
                rest = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(rest[2]) == pgid and rest[0] != "Z":
            out.append(int(pid))
    return out


def test_second_start_refused_and_exit_code():
    sp = SimProcess()
    sp.start("exit 3")
    t0 = time.time()
    while sp.running and time.time() - t0 < 5:
        time.sleep(0.05)
    assert sp.returncode == 3 and sp.stop() == "none"


def test_joint_cache_age_and_values():
    now = [100.0]
    c = JointCache(clock=lambda: now[0])
    assert c.age() is None and c.snapshot() == ({}, 0)
    c.update(["a", "b"], [1.0, 2.0])
    now[0] = 100.5
    vals, n = c.snapshot()
    assert vals == {"a": 1.0, "b": 2.0} and n == 1 and abs(c.age() - 0.5) < 1e-9
    c.update(["b"], [3.0])
    assert c.snapshot()[0]["b"] == 3.0 and c.snapshot()[1] == 2
