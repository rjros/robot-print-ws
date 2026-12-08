"""Run a launch command as a managed process group (no Qt, no ROS imports).

Started in its own process group so Stop reaches every child (gz sim, ros2_control, rviz2...). Stop sends SIGINT first,
as Ctrl+C does, then SIGTERM, then SIGKILL, so the launch can shut its nodes down cleanly.
"""
import collections
import os
import signal
import subprocess
import threading
import time


class SimProcess:
    def __init__(self, max_lines=2000):
        self.proc = None
        self.lines = collections.deque(maxlen=max_lines)
        self._new = collections.deque()
        self._lock = threading.Lock()
        self._thread = None

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self):
        return None if self.proc is None else self.proc.pid

    @property
    def returncode(self):
        return None if self.proc is None else self.proc.poll()

    def start(self, command, cwd=None, env=None):
        if self.running:
            raise RuntimeError("already running (pid %d)" % self.proc.pid)
        self.proc = subprocess.Popen(["bash", "-c", command], cwd=cwd, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        self._thread = threading.Thread(target=self._read, args=(self.proc,), daemon=True)
        self._thread.start()

    def _read(self, proc):
        for line in proc.stdout:
            line = line.rstrip("\n")
            with self._lock:
                self.lines.append(line)
                self._new.append(line)
        proc.stdout.close()

    def drain(self):
        """Lines printed since the last call."""
        with self._lock:
            out = list(self._new)
            self._new.clear()
        return out

    def stop(self, sigint_wait=8.0, sigterm_wait=4.0):
        """Stop the whole group. Returns the signal that ended it: 'none', 'SIGINT', 'SIGTERM' or 'SIGKILL'."""
        if not self.running:
            return "none"
        pgid = os.getpgid(self.proc.pid)
        for name, sig, wait in (("SIGINT", signal.SIGINT, sigint_wait), ("SIGTERM", signal.SIGTERM, sigterm_wait),
                                ("SIGKILL", signal.SIGKILL, 2.0)):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                return name
            t0 = time.time()
            while time.time() - t0 < wait:
                if self.proc.poll() is None:
                    time.sleep(0.05)
                else:
                    self._reap_group(pgid)
                    return name
        return "SIGKILL"

    @staticmethod
    def _reap_group(pgid):
        """After the leader exited, children of the group may still be alive: end them too."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                return
            time.sleep(0.3)


def leftovers(patterns=("gz sim", "ros2_control_node", "move_group", "rviz2", "robot_state_publisher")):
    """Processes that look like a previous run (pid, command): stale ones have broken /joint_states before."""
    found = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        if cmd and any(p in cmd for p in patterns) and "print_gui" not in cmd:
            found.append((int(pid), cmd[:100]))
    return found
