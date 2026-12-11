"""Visible spheres in the Gazebo GUI through the gz marker service (visual only, no physics). No ROS, no Qt.

Two ways to reach Gazebo. Preferred: Gazebo's own Python transport (python3-gz-transport13 + python3-gz-msgs10), one
long-lived node in this process, so a sphere costs a service call and no process start. Fallback: the `gz` command, one
`gz service` process per call (slow: it starts and discovers every time). Spheres are queued and sent by a worker thread.
"""
import queue
import shutil
import subprocess
import threading


def _color(rgb, a=1.0):
    return "{ r: %.3f g: %.3f b: %.3f a: %.2f }" % (rgb[0], rgb[1], rgb[2], a)


def marker_text(spheres, diameter=0.004, ns="print", alpha=1.0):
    """Protobuf text for gz.msgs.Marker_V. spheres: [(id, (x, y, z), (r, g, b))]. alpha < 1 makes ghost (translucent) spheres."""
    out = []
    for i, p, rgb in spheres:
        out.append('marker { action: ADD_MODIFY ns: "%s" id: %d type: SPHERE '
                   'pose { position { x: %.5f y: %.5f z: %.5f } } scale { x: %.5f y: %.5f z: %.5f } '
                   'material { ambient %s diffuse %s } }' % (ns, i, p[0], p[1], p[2], diameter, diameter, diameter,
                                                            _color(rgb, alpha), _color(rgb, alpha)))
    return " ".join(out)


class NativeTransport:
    """Gazebo transport through its Python bindings. `NativeTransport.load()` returns None when they are not installed."""

    def __init__(self, transport, msgs):
        self.node = transport.Node()
        self.t, self.m = transport, msgs
        self.reqtypes = {"gz.msgs.Marker": msgs["Marker"], "gz.msgs.Marker_V": msgs["Marker_V"]}
        self.reptypes = {"gz.msgs.Empty": msgs["Empty"], "gz.msgs.Boolean": msgs["Boolean"]}

    @staticmethod
    def load():
        try:
            from gz.transport13 import Node  # noqa: F401
            import gz.transport13 as transport
            from gz.msgs10.boolean_pb2 import Boolean
            from gz.msgs10.empty_pb2 import Empty
            from gz.msgs10.marker_pb2 import Marker
            from gz.msgs10.marker_v_pb2 import Marker_V
        except Exception:  # noqa: BLE001
            return None
        return NativeTransport(transport, {"Marker": Marker, "Marker_V": Marker_V, "Empty": Empty, "Boolean": Boolean})

    def call(self, service, reqtype, text, reptype, timeout_ms=3000):
        """Returns (ok, message)."""
        from google.protobuf import text_format
        rq, rp = self.reqtypes[reqtype], self.reptypes[reptype]
        req = text_format.Parse(text, rq())
        result, rep = self.node.request(service, req, rq, rp, timeout_ms)
        if not result:
            return False, "no answer within %d ms" % timeout_ms
        if reptype == "gz.msgs.Boolean" and not rep.data:
            return False, "the service answered false"
        return True, ""


class GzMarkers:
    def __init__(self, diameter=0.004, ns="print", batch=200, period=0.05, native="auto", alpha=1.0):
        """native: "auto" tries the Python bindings, None forces the `gz` command, or pass a transport object (tests).
        alpha < 1: translucent spheres (the world-frame ghosts). Use a different `ns` for each instance, since clear() deletes a namespace."""
        self.diameter, self.ns, self.batch, self.period, self.alpha = diameter, ns, batch, period, alpha
        self.native = NativeTransport.load() if native == "auto" else native
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.items = {}                  # id -> (local position, rgb): positions in the frame that moves with the table
        self.offset = (0.0, 0.0, 0.0)    # where that frame is now relative to where the spheres were dropped
        self.dirty = False
        self.refresh_period = 0.25       # s between full re-sends while the table moves
        self._last_refresh = 0.0
        self.refreshes = 0
        self.n = 0
        self.sent = 0
        self.errors = 0
        self.last_error = None
        self.last_ok = None
        self._stop = threading.Event()
        self._thread = None
        self.gz = shutil.which("gz")

    @property
    def available(self):
        return self.native is not None or self.gz is not None

    @property
    def backend(self):
        return "python transport" if self.native is not None else ("gz command (slow)" if self.gz else "none")

    def start(self):
        if self._thread is None and self.available:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def add(self, pos, rgb=(1.0, 0.45, 0.0)):
        """pos is in the table frame (the world frame when the table does not move); shown at pos + offset."""
        self.n += 1
        loc = tuple(float(v) for v in pos)
        with self.lock:
            self.items[self.n] = (loc, rgb)
            off = self.offset
        self.q.put((self.n, tuple(a + b for a, b in zip(loc, off)), rgb))
        self.start()

    def shift(self, offset, min_move=0.0005):
        """The table moved: show every sphere at its local position + offset (re-sent by the worker, a few times a second)."""
        off = tuple(float(v) for v in offset)
        with self.lock:
            moved = max(abs(a - b) for a, b in zip(off, self.offset))
            if moved < min_move:
                return False
            self.offset, self.dirty = off, bool(self.items)
        self.start()
        return True

    def clear(self):
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        with self.lock:
            self.items.clear()
            self.dirty = False
        self.n = 0
        self.sent = 0
        if self.available:
            self._call("/marker", "gz.msgs.Marker", 'action: DELETE_ALL ns: "%s"' % self.ns)

    def stop(self):
        self._stop.set()

    BAD = ("timed out", "timeout", "failed", "unable", "error", "not found")

    def _call(self, service, reqtype, text, reptype="gz.msgs.Empty"):
        """One service call. The CLI can exit with 0 after a timeout, so the output is checked too."""
        if self.native is not None:
            try:
                ok, msg = self.native.call(service, reqtype, text, reptype)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, str(e)
            if ok:
                self.last_ok = "%s answered (%s)" % (service, self.backend)
                return True
            self.errors += 1
            self.last_error = "%s: %s" % (service, msg)
            return False
        try:
            r = subprocess.run([self.gz, "service", "-s", service, "--reqtype", reqtype, "--reptype", reptype,
                                "--timeout", "3000", "--req", text], capture_output=True, text=True, timeout=10)
            out = (r.stdout + r.stderr).strip()
            if r.returncode != 0 or any(b in out.lower() for b in self.BAD):
                self.errors += 1
                self.last_error = "%s: %s" % (service, out[:200] or "exit %d" % r.returncode)
                return False
            self.last_ok = "%s answered%s" % (service, (": " + out[:80]) if out else "")
            return True
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.last_error = str(e)
            return False

    def test_array(self, pos, diameter=0.03):
        """One big blue sphere through /marker_array, the service the print uses. Returns (ok, message)."""
        if not self.available:
            return False, "neither the Python gz transport nor the gz command is available"
        ok = self._call("/marker_array", "gz.msgs.Marker_V", marker_text([(9998, pos, (0.0, 0.2, 1.0))], diameter, "print_test"),
                         "gz.msgs.Boolean")
        return ok, (self.last_ok if ok else self.last_error)

    def test(self, pos, diameter=0.03):
        """One big sphere through /marker (the service the clear uses). Returns (ok, message)."""
        if not self.available:
            return False, "neither the Python gz transport nor the gz command is available"
        text = marker_text([(9999, pos, (1.0, 0.0, 0.0))], diameter, "print_test")
        text = text[len("marker { "):-2]            # Marker_V -> Marker
        ok = self._call("/marker", "gz.msgs.Marker", text)
        return ok, (self.last_ok if ok else self.last_error)

    def _refresh(self):
        import time
        now = time.monotonic()
        with self.lock:
            if not self.dirty or now - self._last_refresh < self.refresh_period:
                return
            self.dirty, self._last_refresh = False, now
            off, allit = self.offset, list(self.items.items())
        self.refreshes += 1
        for k in range(0, len(allit), self.batch):
            chunk = [(i, tuple(a + b for a, b in zip(loc, off)), rgb) for i, (loc, rgb) in allit[k:k + self.batch]]
            self._call("/marker_array", "gz.msgs.Marker_V", marker_text(chunk, self.diameter, self.ns, self.alpha), "gz.msgs.Boolean")

    def _run(self):
        while not self._stop.is_set():
            items = []
            try:
                items.append(self.q.get(timeout=self.period))
                while len(items) < self.batch:
                    items.append(self.q.get_nowait())
            except queue.Empty:
                pass
            if not items:
                self._refresh()
                continue
            # /marker_array replies gz.msgs.Boolean (not Empty): a wrong reply type makes Gazebo ignore the call
            if self._call("/marker_array", "gz.msgs.Marker_V", marker_text(items, self.diameter, self.ns, self.alpha), "gz.msgs.Boolean"):
                self.sent += len(items)
            else:                                       # fall back to one /marker call per sphere
                for it in items:
                    t = marker_text([it], self.diameter, self.ns, self.alpha)[len("marker { "):-2]
                    if self._call("/marker", "gz.msgs.Marker", t):
                        self.sent += 1
            self._refresh()
