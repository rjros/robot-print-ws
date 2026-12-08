"""Record a servo run and save the results: the servo log rows of the run, a small meta file and the figure.

The servo node writes /tmp/servo_log.csv (one row per control tick while engaged). The recorder remembers how many rows were
there when the run began, and on finish copies the rows after that into data/runs/<time>_<name>/ together with run.json (settings,
RMS and max tracking error) and run.png (scripts/plot_servo_run.py, skipped if matplotlib is missing)."""
import csv
import json
import os
import re
import sys
import time

from print_gui import paths

SERVO_LOG = "/tmp/servo_log.csv"


def count_rows(path):
    """Data rows in a servo log (header excluded); 0 when the file is missing."""
    try:
        with open(path) as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def slug(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("_")


def _plot(folder, label):
    sys.path.insert(0, os.path.join(paths.WORKSPACE, "scripts"))
    try:
        import plot_servo_run as P
        log = os.path.join(folder, "servo_log.csv")
        P.plot([log], [label or "run"], os.path.join(folder, "run.png"))
        return P.stats(P.select(P.load(log)))
    except Exception:  # noqa: BLE001
        return None
    finally:
        sys.path.pop(0)


class RunRecorder:
    def __init__(self, src=SERVO_LOG):
        self.src = src
        self.active = False
        self.offset = 0
        self.meta = {}
        self.t0 = None

    def begin(self, meta=None):
        self.offset, self.meta, self.t0, self.active = count_rows(self.src), dict(meta or {}), time.time(), True

    def cancel(self):
        self.active = False

    def finish(self, out_root, name="", reason=""):
        """Save the run. Returns the folder, or None when nothing was recorded (not active, or no rows)."""
        if not self.active:
            return None
        self.active = False
        try:
            with open(self.src) as f:
                lines = f.read().splitlines()
        except OSError:
            return None
        rows = lines[1 + self.offset:]
        if not lines or len(rows) < 2:
            return None
        folder = os.path.join(out_root, time.strftime("%Y%m%d_%H%M%S") + ("_" + slug(name) if slug(name) else ""))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "servo_log.csv"), "w") as f:
            f.write("\n".join([lines[0]] + rows) + "\n")
        stats = _plot(folder, name)
        info = dict(self.meta, name=name, reason=reason, rows=len(rows), started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
                    rms_mm=None if stats is None else round(stats[0], 3), max_mm=None if stats is None else round(stats[1], 3))
        with open(os.path.join(folder, "run.json"), "w") as f:
            json.dump(info, f, indent=2)
        return folder
