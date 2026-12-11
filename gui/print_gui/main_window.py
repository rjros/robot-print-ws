"""Qt window: tabs on the left (Setup, Part, Checks, Run) and one PyVista view that is always visible.

All state, scene and file logic lives in the Qt-free modules; this file only builds widgets and wires them.
"""
import json
import os
import shlex
import shutil
import sys

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtGui, QtWidgets

from print_gui import stlscale, quicklog, runrec, speeds, setupfile, backend, collision, deposit, fullcheck, gzmarkers, homes, jobtraj, paths, primitives, profiles, reach, robotimport, scene, settings, simscene, slidectl
from print_gui.roslink import RosLink, ros_available
from print_gui.viewcube import ViewCube
from print_gui.simproc import SimProcess, leftovers
from print_gui.state import AppState
from print_viz.bench import describe
from print_viz.contract import layer_colour

GREEN, RED, AMBER = "#1e9e3a", "#d02a1e", "#c98a00"
COLLISION = "#8e44ad"
GHOST_COLOURS = (("Light grey", (0.85, 0.85, 0.85)), ("White", (1.0, 1.0, 1.0)), ("Dark grey", (0.3, 0.3, 0.3)), ("Black", (0.0, 0.0, 0.0)),
                 ("Cyan", (0.0, 0.9, 0.9)), ("Magenta", (1.0, 0.0, 1.0)), ("Yellow", (1.0, 0.95, 0.2)), ("Green", (0.2, 0.85, 0.3)))
GHOST_RGB, GHOST_ALPHA = GHOST_COLOURS[0][1], 0.5      # world-frame ghost spheres: one colour, translucent (defaults; the Run tab can change them)
TABLE_COLOUR = "#f08a24"      # the work table: orange and slightly see-through, so the part and the arm stay visible
TABLE_OPACITY = 0.45
TABLE_EDGE = "#3d2200"        # dark outline along the table edges          # reachable but colliding (green = fine, red = not reachable)


def spin(lo, hi, val, step, suffix, dec):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setDecimals(dec)
    return s


class View3D:
    """The shared 3D view: table, print area, part, path, arm. Redraws from the state."""

    def __init__(self, state, log):
        self.state, self.log = state, log
        self.plotter = QtInteractor()
        self.plotter.set_background("#aab6c6", top="#e9eef4")
        self.plotter.enable_lightkit()
        try:
            self.plotter.enable_anti_aliasing("fxaa")
        except Exception:  # noqa: BLE001
            pass

        for i, (m, c) in enumerate(scene.origin_triad()):
            self.plotter.add_mesh(m, color=c, line_width=3, name="origin%d" % i)
        self.plotter.add_text("world origin = arm base; bed grid 10 mm, bold 50 mm; floor grid 500 mm",
                              position="lower_left", font_size=8, color="#38404a", name="origin_text")
        self.axes_widget = None
        self.view_cube = None
        try:                                    # clickable cube in the corner: faces, edges and corners set the view
            self.view_cube = ViewCube(self.plotter, self.look_along)
        except Exception as e:  # noqa: BLE001
            log("view cube not available (%s); using the stock axes widget" % e)
            try:
                self.axes_widget = self.plotter.add_camera_orientation_widget(animate=True)
            except Exception:  # noqa: BLE001
                try:
                    self.plotter.add_axes(interactive=True)
                except Exception:  # noqa: BLE001
                    pass
        self.part_local = None
        self.path_all = None
        self.layers_shown = 10 ** 6
        self.robot_actors = []          # [(link, actor)]
        self.first = True
        state.subscribe(self.refresh)

    # -- fixed views (camera direction from the focus point, view up); world frame: x away from the base, y left, z up --
    VIEWS = {"Front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)), "Back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
             "Left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), "Right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
             "Top": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), "Iso": ((-0.85, -1.0, 0.55), (0.0, 0.0, 1.0))}
    FOCUS = (0.4, 0.0, 0.15)

    def set_view(self, name):
        """Put the camera on a named view around the work area, keeping the zoom; the mouse still orbits freely afterwards."""
        d, up = self.VIEWS[name]
        self.look_along(d, up)

    def look_along(self, direction, up=None):
        """Camera on the line from the focus point in `direction` (unit or not), looking at the focus point; keeps the zoom.
        Used by the View buttons and by the corner cube, so faces, edges and corners of the cube all work."""
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        if up is None:
            up = (1.0, 0.0, 0.0) if abs(d[2]) > 0.95 else (0.0, 0.0, 1.0)      # top and bottom: x up the screen
        pos = np.asarray(self.plotter.camera_position[0], float)
        foc = np.asarray(self.FOCUS, float)
        dist = float(np.linalg.norm(pos - np.asarray(self.plotter.camera_position[1], float)))
        dist = min(max(dist, 0.5), 3.0) if np.isfinite(dist) and dist > 0 else 1.3
        self.plotter.camera_position = [tuple(foc + d * dist), tuple(foc), up]
        self.plotter.render()

    def set_orthographic(self, on):
        if on:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        self.plotter.render()

    # -- helpers used by tabs --
    def set_layers(self, n):
        self.layers_shown = n
        self.draw_path()
        self.plotter.render()

    def load_part_mesh(self, path):
        self.part_local = pv.read(path)
        self.part_local.points = self.part_local.points * 0.001

    # -- drawing --
    def refresh(self, what):
        st, b = self.state, self.state.bench
        if what == "joints":
            self.pose_robot()
            self.plotter.render()
            return
        if what in ("reach", "collision"):
            self.draw_reach()
            self.plotter.render()
            return
        if what == "robot":
            self.build_robot()
            self.pose_robot()
        f = st.fit()
        T = st.world_transform()
        fl, fg = scene.floor_meshes(b)
        self.plotter.add_mesh(fl, color="#5b616b", name="floor", render=False)
        self.plotter.add_mesh(fg, color="#7a818c", line_width=1, name="floor_grid", render=False)
        self.plotter.add_mesh(scene.table_mesh(b), color=TABLE_COLOUR, opacity=TABLE_OPACITY, name="table", render=False)
        self.plotter.add_mesh(scene.table_mesh(b).extract_feature_edges(), color=TABLE_EDGE, line_width=3.0,
                              name="table_edges", render=False)         # opaque outline, so it stays dark under the see-through faces
        plate, g_minor, g_major = scene.bed_meshes(b)
        self.plotter.add_mesh(plate, color="#1f2327", name="bed", render=False)
        self.plotter.add_mesh(g_minor, color="#454c54", line_width=1, name="bed_minor", render=False)
        self.plotter.add_mesh(g_major, color="#7d8791", line_width=1.5, name="bed_major", render=False)
        self.plotter.add_mesh(scene.print_area_outline(b), color=GREEN if (f is None or f["fits"]) else RED,
                              line_width=3, name="area")
        if T is not None and self.part_local is not None:
            self.plotter.add_mesh(self.part_local.transform(T, inplace=False), color="#4a86d8", opacity=0.35, name="part")
        else:
            self.plotter.remove_actor("part", render=False)
        if what in ("part", "placement", "bench"):
            self.draw_path(rebuild=True)
        if what in ("part", "placement", "bench", "robot"):
            self.draw_reach()
        if self.first:
            self.plotter.camera_position = [(-0.45, -1.0, 0.7), (0.4, 0.0, 0.15), (0, 0, 1)]
            self.first = False
        self.plotter.render()

    def build_robot(self):
        for _, a in self.robot_actors:
            self.plotter.remove_actor(a, render=False)
        self.robot_actors = []
        if self.state.robot is None:
            return
        parts, warn = scene.robot_visuals(self.state.robot)
        for w in warn[:3]:
            self.log("robot mesh not shown: " + w)
        if warn:
            self.log("%d of %d robot visuals could not be read" % (len(warn), len(warn) + len(parts)))
        for link, mesh, rgba in parts:
            col = (0.88, 0.88, 0.9) if rgba is None else tuple(rgba[:3])
            actor = self.plotter.add_mesh(mesh, color=col, render=False, show_edges=False, ambient=0.28, diffuse=0.8,
                                          specular=0.35, specular_power=25)
            actor.prop.interpolation = "Phong"
            self.robot_actors.append((link, actor))

    def pose_robot(self):
        if self.state.robot is None:
            return
        poses = self.state.robot.fk(self.state.q)
        for link, actor in self.robot_actors:
            if link in poses:
                actor.user_matrix = poses[link]

    def draw_reach(self):
        """Path points as spheres: green = reachable, red = not reachable, purple = reachable but in collision."""
        run, col = self.state.reach, self.state.collision
        if col is not None and col.reach is not run:
            col = None
        if run is None or run.k == 0:
            for n in ("reach_ok", "reach_bad", "reach_coll"):
                self.plotter.remove_actor(n, render=False)
            return
        done = np.arange(run.total) < run.k
        hit = np.zeros(run.total, bool)
        if col is not None:
            hit = (np.arange(run.total) < col.k) & col.coll
        for name, sel, colour in (("reach_ok", done & run.ok & ~hit, "#1e9e3a"), ("reach_bad", done & ~run.ok, "#d02a1e"),
                                  ("reach_coll", done & run.ok & hit, COLLISION)):
            if sel.any():
                self.plotter.add_mesh(pv.PolyData(run.pos_world[sel]), color=colour, point_size=7,
                                      render_points_as_spheres=True, name=name, render=False)
            else:
                self.plotter.remove_actor(name, render=False)

    def show_preview(self, mesh):
        """A semi-transparent primitive part (world frame) while its size is being edited; None removes it."""
        if mesh is None:
            self.plotter.remove_actor("prim_preview", render=False)
        else:
            self.plotter.add_mesh(mesh, color="#f0a030", opacity=0.55, name="prim_preview", render=False)
        self.plotter.render()

    SHAPE_COLOURS = {"link": "#3b8fd9", "body": "#e8731a", "nozzle": COLLISION, "printed": "#d9b13b"}

    def show_shapes(self, meshes, hide_arm=False):
        """Collision shapes: {group: mesh} (an empty dict clears them). Optionally hides the arm model so they show alone."""
        for g in self.SHAPE_COLOURS:
            name = "shape_" + g
            if meshes.get(g) is not None:
                self.plotter.add_mesh(meshes[g], color=self.SHAPE_COLOURS[g], opacity=0.4, name=name, render=False)
            else:
                self.plotter.remove_actor(name, render=False)
        for _, a in self.robot_actors:
            a.visibility = not (hide_arm and bool(meshes))
        self.plotter.render()

    def show_hit(self, pos):
        """A purple ball where the arm or tool touches something (None clears it)."""
        if pos is None or not np.all(np.isfinite(pos)):
            self.plotter.remove_actor("coll_hit", render=False)
        else:
            self.plotter.add_mesh(pv.Sphere(radius=0.015, center=tuple(pos)), color=COLLISION, opacity=0.8, name="coll_hit",
                                  render=False)
        self.plotter.render()

    def show_printed(self, lines, head=None):
        """The printed section of the path (a thick bright line, drawn over the whole path) and a ball at the tool's position on it.
        lines = (points, cells) from DepositTracker.printed_lines(); None clears both."""
        if lines is None:
            self.plotter.remove_actor("printed", render=False)
        else:
            self.plotter.add_mesh(pv.PolyData(lines[0], lines=lines[1]), color="#ffb000", line_width=6, name="printed", render=False)
        if head is None:
            self.plotter.remove_actor("print_head", render=False)
        else:
            self.plotter.add_mesh(pv.Sphere(radius=0.004, center=tuple(head)), color="#ff3030", name="print_head", render=False)
        self.plotter.render()

    def draw_path(self, rebuild=False):
        st = self.state
        T = st.world_transform()
        if st.contract is None or T is None:
            self.plotter.remove_actor("path", render=False)
            return
        if rebuild or self.path_all is None:
            self.path_all = scene.path_mesh(st.contract, T)
        poly = scene.layers_up_to(self.path_all, self.layers_shown)
        if poly.n_cells:
            self.plotter.add_mesh(poly, scalars="layer_index", cmap="viridis", line_width=2, name="path",
                                  show_scalar_bar=False, render=False)


class AddArmDialog(QtWidgets.QDialog):
    """Bring an arm into robots/: from the xArm description (no simulation), the running simulation, or a URDF/xacro file.
    The import runs in a subprocess (python -m print_gui.robotimport) so it never touches this window's ROS context."""

    imported = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add arm")
        self.resize(560, 460)
        lay = QtWidgets.QVBoxLayout(self)
        self.source = QtWidgets.QComboBox()
        self.source.addItem("xArm model (built from xarm_description, no simulation needed)", "xarm")
        self.source.addItem("Running simulation (reads robot_description from /robot_state_publisher)", "node")
        self.source.addItem("URDF or xacro file", "file")
        lay.addWidget(self.source)

        self.pages = QtWidgets.QStackedWidget()
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.dof = QtWidgets.QComboBox()
        for d in robotimport.XARM_DOFS:
            self.dof.addItem("xArm%d" % d, d)
        self.dof.setCurrentIndex(robotimport.XARM_DOFS.index(6))
        self.gripper = QtWidgets.QCheckBox("with the xArm gripper (tool point link_tcp)")
        f.addRow("Model", self.dof)
        f.addRow("", self.gripper)
        self.pages.addWidget(w)
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.node = QtWidgets.QLineEdit("/robot_state_publisher")
        f.addRow("Node", self.node)
        f.addRow(QtWidgets.QLabel("The simulation must be running (Run tab). The model is exactly the one it uses."))
        self.pages.addWidget(w)
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.file = QtWidgets.QLineEdit()
        b = QtWidgets.QPushButton("Browse...")
        b.clicked.connect(self._browse)
        row.addWidget(self.file, 1)
        row.addWidget(b)
        f.addRow("File", row)
        self.args = QtWidgets.QLineEdit()
        self.args.setPlaceholderText("xacro arguments, e.g. dof=6 add_gripper=true")
        f.addRow("Arguments", self.args)
        self.pages.addWidget(w)
        lay.addWidget(self.pages)
        self.source.currentIndexChanged.connect(self._source_changed)

        f = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit()
        self.reset = QtWidgets.QCheckBox("rewrite the profile if the arm exists (loses its saved home pose)")
        f.addRow("Name", self.name)
        f.addRow("", self.reset)
        lay.addLayout(f)
        self.dof.currentIndexChanged.connect(self._auto_name)
        self.gripper.toggled.connect(self._auto_name)
        self.go = QtWidgets.QPushButton("Import")
        self.go.clicked.connect(self._run)
        lay.addWidget(self.go)
        self.out = QtWidgets.QPlainTextEdit()
        self.out.setReadOnly(True)
        lay.addWidget(self.out, 1)
        self._proc = None
        self._auto_name()

    def _source_changed(self, i):
        self.pages.setCurrentIndex(i)
        self._auto_name()

    def _auto_name(self, *_):
        src = self.source.currentData()
        if src == "xarm":
            self.name.setText(robotimport.xarm_name(self.dof.currentData(), self.gripper.isChecked()))
        elif src == "node":
            self.name.setText("robot_sim")
        elif not self.name.text():
            self.name.setText("my_arm")

    def _browse(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "URDF or xacro", paths.WORKSPACE, "URDF/xacro (*.urdf *.xacro);;All (*)")
        if p:
            self.file.setText(p)
            self.name.setText(robotimport.stem(p))

    def command(self):
        """The robotimport arguments for the current form."""
        a = ["--source", self.source.currentData(), "--name", self.name.text().strip(), "--json"]
        src = self.source.currentData()
        if src == "xarm":
            a += ["--dof", str(self.dof.currentData())] + (["--gripper"] if self.gripper.isChecked() else [])
        elif src == "node":
            a += ["--node", self.node.text().strip() or "/robot_state_publisher"]
        else:
            a += ["--file", self.file.text().strip()]
            for kv in shlex.split(self.args.text()):
                a += ["--arg", kv]
        if self.reset.isChecked():
            a.append("--reset-profile")
        return a

    def _run(self):
        if not self.name.text().strip():
            self.out.appendPlainText("give the arm a name")
            return
        if self.source.currentData() == "file" and not self.file.text().strip():
            self.out.appendPlainText("choose a file")
            return
        self.out.clear()
        self.go.setEnabled(False)
        self._proc = QtCore.QProcess(self)
        self._proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._proc.setWorkingDirectory(os.path.dirname(paths.HERE))
        self._proc.readyReadStandardOutput.connect(self._read)
        self._proc.finished.connect(self._done)
        self._proc.start(sys.executable, ["-m", "print_gui.robotimport"] + self.command())

    def _read(self):
        txt = bytes(self._proc.readAllStandardOutput()).decode(errors="replace")
        self._buf = getattr(self, "_buf", "") + txt
        self.out.appendPlainText("\n".join(l for l in txt.splitlines() if not l.startswith("RESULT ")))

    def _done(self, code, _status):
        self.go.setEnabled(True)
        res = None
        for line in getattr(self, "_buf", "").splitlines():
            if line.startswith("RESULT "):
                res = json.loads(line[7:])
        self._buf = ""
        if code == 0 and res:
            self.out.appendPlainText("done: %s" % res["name"])
            self.imported.emit(res["name"])
        else:
            self.out.appendPlainText("failed (exit %s). Is the GUI started from env_xarm with the venv made with "
                                     "--system-site-packages?" % code)


class SetupTab(QtWidgets.QWidget):
    """Arm profile, home pose, work surface, speeds."""
    speeds_changed = QtCore.Signal(dict)

    def __init__(self, state, view, log):
        super().__init__()
        self.state, self.view, self.log = state, view, log
        self.joint_rows = {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        g = QtWidgets.QGroupBox("1. Arm")
        v = QtWidgets.QVBoxLayout(g)
        self.arm = QtWidgets.QComboBox()
        self.arm.currentIndexChanged.connect(self._on_arm)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.arm, 1)
        add = QtWidgets.QPushButton("Add arm...")
        add.clicked.connect(self._add_arm)
        row.addWidget(add)
        v.addLayout(row)
        self.arm_info = QtWidgets.QLabel("")
        self.arm_info.setWordWrap(True)
        v.addWidget(self.arm_info)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Tool and collision model (saved with the arm)")
        f = QtWidgets.QFormLayout(g)
        self.tl_link = spin(5, 300, 60, 5, " mm", 0)
        self.tl_link.setToolTip("Radius of every arm link; generous on purpose")
        self.tl_body = spin(5, 300, 40, 5, " mm", 0)
        self.tl_body.setToolTip("Tool body between the nozzle and the last arm link")
        self.tl_noz_r = spin(1, 100, 8, 1, " mm", 0)
        self.tl_noz_l = spin(5, 300, 50, 5, " mm", 0)
        self.tl_marg = spin(0, 50, 0.5, 0.5, " mm", 1)
        self.tl_marg.setToolTip("Required gap: less than this to the table or the printed part counts as a collision")
        self._tool_spins = {"link_radius": self.tl_link, "body_radius": self.tl_body, "nozzle_radius": self.tl_noz_r,
                            "nozzle_length": self.tl_noz_l, "margin": self.tl_marg}
        f.addRow("Arm link radius", self.tl_link)
        f.addRow("Tool body radius", self.tl_body)
        f.addRow("Nozzle radius", self.tl_noz_r)
        f.addRow("Nozzle length", self.tl_noz_l)
        f.addRow("Required clearance", self.tl_marg)
        row = QtWidgets.QHBoxLayout()
        self.tool_state = QtWidgets.QLabel("")
        self.tool_state.setWordWrap(True)
        b = QtWidgets.QPushButton("Save to the arm")
        b.clicked.connect(self._save_tool)
        row.addWidget(self.tool_state, 1)
        row.addWidget(b)
        f.addRow(row)
        for key, w in self._tool_spins.items():
            w.valueChanged.connect(self._on_tool)
        lay.addWidget(g)

        self.home_group = QtWidgets.QGroupBox("Home pose (sliders move the arm in the view)")
        self.home_form = QtWidgets.QFormLayout(self.home_group)
        r = QtWidgets.QHBoxLayout()
        for text, fn in (("Saved home", self._saved_home), ("All zero", self._zero), ("Save as home", self._save_home)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            r.addWidget(b)
        self.home_buttons = r
        self.suggest_row = QtWidgets.QHBoxLayout()
        self.b_suggest = QtWidgets.QPushButton("Suggest poses")
        self.b_suggest.setToolTip("Home poses with the tool down that keep the arm clear of the work table (kinematic estimate)")
        self.b_suggest.clicked.connect(self._suggest)
        self.suggest = QtWidgets.QComboBox()
        self.suggest.activated.connect(self._use_suggestion)
        self.suggest_row.addWidget(self.b_suggest)
        self.suggest_row.addWidget(self.suggest, 1)
        self.suggestions = []
        self.suggest_label = QtWidgets.QLabel("")
        self.suggest_label.setWordWrap(True)
        self.tip_label = QtWidgets.QLabel("")
        self.tip_label.setWordWrap(True)
        lay.addWidget(self.home_group)

        g = QtWidgets.QGroupBox("2. Work surface")
        f = QtWidgets.QFormLayout(g)
        b = state.bench
        self.t_len = spin(100, 3000, b.table_length * 1000, 10, " mm", 0)
        self.t_wid = spin(100, 3000, b.table_width * 1000, 10, " mm", 0)
        self.t_hgt = spin(10, 2000, b.table_height * 1000, 10, " mm", 0)
        self.t_x = spin(-2000, 3000, b.table_x * 1000, 10, " mm", 0)
        self.t_y = spin(-2000, 2000, b.table_y * 1000, 10, " mm", 0)
        self.t_yaw = spin(-180, 180, b.table_yaw_deg, 5, " deg", 1)
        for s in (self.t_len, self.t_wid, self.t_hgt, self.t_x, self.t_y, self.t_yaw):
            s.valueChanged.connect(self._on_table)
        f.addRow("Length (x)", self.t_len)
        f.addRow("Width (y)", self.t_wid)
        f.addRow("Height", self.t_hgt)
        f.addRow("Centre x from arm base", self.t_x)
        f.addRow("Centre y from arm base", self.t_y)
        f.addRow("Yaw", self.t_yaw)
        self.clear_label = QtWidgets.QLabel("")
        self.clear_label.setWordWrap(True)
        f.addRow(self.clear_label)
        r = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Load bench...")
        b1.clicked.connect(self._load_bench)
        b2 = QtWidgets.QPushButton("Save bench...")
        b2.clicked.connect(self._save_bench)
        r.addWidget(b1)
        r.addWidget(b2)
        f.addRow(r)
        self.hint = QtWidgets.QPlainTextEdit()
        self.hint.setReadOnly(True)
        self.hint.setMaximumHeight(80)
        self.hint.setPlaceholderText("After saving, the launch command for the saved bench appears here.")
        f.addRow(self.hint)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("3. Speeds (defaults for the runs; the Run tab can change them for one run)")
        f = QtWidgets.QFormLayout(g)
        sp0 = speeds.load()
        self.sp_print = spin(0, 300, sp0["print_mm_s"], 1, " mm/s", 0)
        self.sp_print.setSpecialValueText("contract")
        self.sp_print.setToolTip("Speed while depositing. 'contract' = the median speed stored in the contract. Quick path and servo run")
        self.sp_travel = spin(1, 300, sp0["travel_mm_s"], 5, " mm/s", 0)
        self.sp_travel.setToolTip("Servo run: speed of the moves between paths (lift, travel, lower)")
        self.sp_vmax = spin(10, 500, sp0["vmax_mm_s"], 10, " mm/s", 0)
        self.sp_vmax.setToolTip("Servo run: cap on the commanded tool speed. Keep it above the print speed plus the table speed")
        self.sp_jvmax = spin(0.1, 3.0, sp0["joint_vmax"], 0.1, " rad/s", 1)
        self.sp_jvmax.setToolTip("Servo run: cap on every joint")
        self.sp_gain = spin(0.5, 20, sp0["gain"], 0.5, " 1/s", 1)
        self.sp_gain.setToolTip("Servo run: proportional gain on the position error (higher = stiffer, less lag, more risk of oscillation)")
        for label, w in (("Print speed", self.sp_print), ("Travel speed (between paths)", self.sp_travel), ("Tool speed limit", self.sp_vmax),
                         ("Joint speed limit", self.sp_jvmax), ("Servo gain", self.sp_gain)):
            f.addRow(label, w)
            w.valueChanged.connect(self._on_speeds)
        lay.addWidget(g)
        lay.addStretch(1)

        state.subscribe(self.on_state)
        self._fill_arms()
        self._clearance()

    def speed_values(self):
        return {"print_mm_s": self.sp_print.value(), "travel_mm_s": self.sp_travel.value(), "vmax_mm_s": self.sp_vmax.value(),
                "joint_vmax": self.sp_jvmax.value(), "gain": self.sp_gain.value()}

    def _on_speeds(self, _v=None):
        speeds.save(self.speed_values())
        self.speeds_changed.emit(self.speed_values())

    # ---- arm ----
    def _fill_arms(self, select=None):
        self.arm.blockSignals(True)
        self.arm.clear()
        profs = profiles.list_profiles()
        for name, label in profs:
            self.arm.addItem(label, name)
        self.arm.blockSignals(False)
        if not profs:
            self.arm_info.setText("No arms yet. Press Add arm... to build the xArm from its description or read it from the "
                                  "running simulation.")
            return
        i = max(0, self.arm.findData(select)) if select else 0
        self.arm.blockSignals(True)
        self.arm.setCurrentIndex(i)
        self.arm.blockSignals(False)
        self._on_arm(i)

    def _on_tool(self, _=None):
        self.state.set_tool(**{k: w.value() / 1000.0 for k, w in self._tool_spins.items()})
        self._tool_label()

    def _save_tool(self):
        if self.state.robot is None:
            return
        self.log("saved the tool in %s" % self.state.save_tool())
        self._tool_label()

    def _tool_label(self):
        saved = self.state.tool_saved()
        self.tool_state.setText("saved with the arm" if saved else "edited, not saved: the collision check uses these values; "
                                "the arm profile keeps the old ones")
        self.tool_state.setStyleSheet("" if saved else "color:%s" % AMBER)

    def _show_tool(self):
        for k, w in self._tool_spins.items():
            w.blockSignals(True)
            w.setValue(self.state.tool[k] * 1000.0)
            w.blockSignals(False)
        self._tool_label()

    def _add_arm(self):
        dlg = AddArmDialog(self)
        dlg.imported.connect(self._arm_imported)
        dlg.exec()

    def _arm_imported(self, name):
        """New or refreshed arm on disk: refill the list and show it."""
        self._fill_arms(select=name)
        self.log("arm %s imported" % name)

    def select_arm(self, name):
        i = self.arm.findData(name)
        if i >= 0:
            self.arm.blockSignals(True)
            self.arm.setCurrentIndex(i)
            self.arm.blockSignals(False)

    def _on_arm(self, _):
        name = self.arm.currentData()
        if name:
            try:
                self.state.set_robot(name)
            except Exception as e:  # noqa: BLE001
                self.log("could not load robot %s: %s" % (name, e))

    def _build_rows(self):
        # removeRow() deletes the widgets of a row. The buttons, suggestions and tip label are built once and re-added
        # for every arm, so take their rows out first (takeRow keeps them alive) and delete only the joint rows.
        keep = (self.home_buttons, self.suggest_row, self.suggest_label, self.tip_label)
        for r in range(self.home_form.rowCount() - 1, -1, -1):
            item = self.home_form.itemAt(r, QtWidgets.QFormLayout.SpanningRole)
            if item is not None and (item.widget() in keep or item.layout() in keep):
                self.home_form.takeRow(r)
        while self.home_form.rowCount():
            self.home_form.removeRow(0)
        self.joint_rows = {}
        st = self.state
        for n in st.profile["joint_names"]:
            lo, hi = st.robot.limits(n)
            lo, hi = max(lo, -2 * np.pi), min(hi, 2 * np.pi)
            sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sl.setRange(int(np.degrees(lo) * 10), int(np.degrees(hi) * 10))
            sp = spin(np.degrees(lo), np.degrees(hi), 0, 1, " deg", 1)
            sl.valueChanged.connect(lambda v, n=n: self._joint(n, v / 10.0))
            sp.valueChanged.connect(lambda v, n=n: self._joint(n, v))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(sl, 1)
            row.addWidget(sp)
            self.home_form.addRow(n, row)
            self.joint_rows[n] = (sl, sp)
        self.home_form.addRow(self.home_buttons)
        self.home_form.addRow(self.suggest_row)
        self.home_form.addRow(self.suggest_label)
        self.home_form.addRow(self.tip_label)

    def _joint(self, name, deg):
        sl, sp = self.joint_rows[name]
        for w, v in ((sl, int(round(deg * 10))), (sp, deg)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.state.set_joint(name, np.radians(deg))

    def _suggest(self):
        st = self.state
        if st.robot is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.suggestions = homes.suggest(st.robot, st.profile, st.bench)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.suggest.clear()
        for e in self.suggestions:
            self.suggest.addItem("%s (clear %.0f mm)" % (e["label"], e["clearance"] * 1000))
        good = [e for e in self.suggestions if e["label"] != "All joints zero" and e["clearance"] >= homes.MIN_CLEARANCE]
        self.suggest_label.setText(
            "Pick one to show it in the view, then Save as home. Clearance is the gap between the links (thickened by %.0f mm) "
            "and the table; the base itself is not counted. %s" % (
                homes.LINK_RADIUS * 1000, "" if good else "No pose with the tool down found that clears this table: move the "
                "table further out or lower it."))
        self.suggest_label.setStyleSheet("color:%s" % (GREEN if good else RED))
        if self.suggestions:
            self.suggest.setCurrentIndex(-1)

    def _use_suggestion(self, i):
        if 0 <= i < len(self.suggestions):
            e = self.suggestions[i]
            for n, v in e["q"].items():
                if n in self.joint_rows:
                    self._joint(n, float(np.degrees(v)))
            self.suggest_label.setText("%s: %s; tip at x %.3f y %.3f z %.3f m; clearance to the table %.0f mm; nearest joint "
                                       "limit %.0f deg. Not saved yet: press Save as home." % (
                                           e["label"], e["note"], e["tip"][0], e["tip"][1], e["tip"][2], e["clearance"] * 1000,
                                           np.degrees(e["margin"])))
            self.suggest_label.setStyleSheet("")

    def _saved_home(self):
        self.state.go_home()

    def _zero(self):
        for n in self.joint_rows:
            self._joint(n, 0.0)

    def _save_home(self):
        if self.state.profile:
            self.log("home saved to %s" % self.state.save_home())

    def on_state(self, what):
        st = self.state
        if what == "robot" and st.robot is not None:
            self._show_tool()
            if set(st.profile["joint_names"]) != set(self.joint_rows):
                self._build_rows()
            for n, (sl, sp) in self.joint_rows.items():
                d = float(np.degrees(st.q.get(n, 0.0)))
                for w, v in ((sl, int(round(d * 10))), (sp, d)):
                    w.blockSignals(True)
                    w.setValue(v)
                    w.blockSignals(False)
            p = st.profile
            self.arm_info.setText("%s: %d joints, tip link %s%s" % (
                p["label"], len(p["joint_names"]), p["tip_link"],
                ", gripper closed (%s = %.2f)" % (p["gripper_joint"], p["gripper_closed"]) if p["gripper_joint"] else ", no gripper"))
        if what in ("robot", "joints") and st.robot is not None:
            tip = st.tip_world()
            m = st.limit_margin()
            txt = ""
            if tip is not None:
                txt = "tip at x %.3f, y %.3f, z %.3f m" % tuple(tip)
            if m is not None:
                txt += "; nearest joint limit: %s, %.0f deg away" % (m[1], np.degrees(m[0]))
            self.tip_label.setText(txt)
        if what == "bench":
            self._table_widgets()
        if what in ("bench", "robot"):
            self._clearance()

    # ---- table ----
    def _on_table(self, _):
        self.state.set_table(table_length=self.t_len.value() / 1000, table_width=self.t_wid.value() / 1000,
                             table_height=self.t_hgt.value() / 1000, table_x=self.t_x.value() / 1000,
                             table_y=self.t_y.value() / 1000, table_yaw_deg=self.t_yaw.value())

    def _table_widgets(self):
        b = self.state.bench
        for s, v in ((self.t_len, b.table_length * 1000), (self.t_wid, b.table_width * 1000), (self.t_hgt, b.table_height * 1000),
                     (self.t_x, b.table_x * 1000), (self.t_y, b.table_y * 1000), (self.t_yaw, b.table_yaw_deg)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _clearance(self):
        ok, need = self.state.clearance_ok()
        near = self.state.table_near_edge()
        self.clear_label.setText("near edge %.0f mm from the arm base axis%s" % (
            near * 1000, "" if ok else ": closer than %.0f mm, where planning failed in tests" % (need * 1000)))
        self.clear_label.setStyleSheet("color:%s" % (GREEN if ok else AMBER))

    def _load_bench(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load bench", paths.BENCHES, "YAML (*.yaml *.yml)")
        if path:
            try:
                self.state.load_bench(path)
                self.log("bench loaded from %s" % path)
            except Exception as e:  # noqa: BLE001
                self.log("could not load %s: %s" % (path, e))

    def _save_bench(self):
        os.makedirs(paths.BENCHES, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save bench", os.path.join(paths.BENCHES, "bench_gui.yaml"),
                                                        "YAML (*.yaml)")
        if not path:
            return
        backend.save_bench(self.state.bench, path)
        st = self.state
        c = st.contract_path or (backend.contract_path_for(st.stl_path) if st.stl_path else "<contract.json>")
        self.hint.setPlainText(backend.launch_hint(path, c))
        self.log("saved %s" % path)


class PartTab(QtWidgets.QWidget):
    """STL, slicing, placement of the part on the work surface."""

    def __init__(self, state, view, log):
        super().__init__()
        self.state, self.view, self.log = state, view, log
        self._proc = None
        self._pick_on = False
        self._press_pos = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        g = QtWidgets.QGroupBox("3. Part")
        f = QtWidgets.QFormLayout(g)
        self._scale_base = self._scale_live = None   # live Scale: the unscaled STL and the scaled copy in use
        self.shape = QtWidgets.QComboBox()
        self.shape.currentIndexChanged.connect(self._on_shape)
        b_open = QtWidgets.QPushButton("Open STL...")
        b_open.clicked.connect(self._open_stl)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.shape, 1)
        row.addWidget(b_open)
        b_clear = QtWidgets.QPushButton("Clear table")
        b_clear.setToolTip("Remove the part from the table (the STL and contract files stay on disk). The table, placement and arm stay.")
        b_clear.clicked.connect(self._clear_table)
        row.addWidget(b_clear)
        f.addRow(row)
        self.part_scale = spin(5, 1000, 100.0, 5.0, " %", 0)
        self.part_scale.setToolTip("Scales the chosen STL in all three directions, about the file origin (the base stays on z = 0). The part "
                                   "updates as the value changes: a copy <name>_x<factor>.stl is written in data/shapes and used as the part, "
                                   "and the original is never changed. 100 % returns to the original. Slice again afterwards.")
        self._scale_timer = QtCore.QTimer(self)
        self._scale_timer.setSingleShot(True)
        self._scale_timer.setInterval(250)         # wait for the typing / arrow clicks to settle
        self._scale_timer.timeout.connect(self._scale_part)
        self.part_scale.valueChanged.connect(lambda _v: self._scale_timer.start())
        self.scale_info = QtWidgets.QLabel("")
        self.scale_info.setWordWrap(True)
        row_sc = QtWidgets.QHBoxLayout()
        row_sc.addWidget(self.part_scale, 1)
        f.addRow("Scale", row_sc)
        f.addRow(self.scale_info)
        self.layer_h = spin(0.5, 50, 3.0, 0.5, " mm", 1)
        self.bead_w = spin(1, 50, 6.0, 0.5, " mm", 1)
        f.addRow("Layer height", self.layer_h)
        f.addRow("Bead width", self.bead_w)
        self.spacing = spin(0, 50, 5.0, 0.5, " mm", 1)
        self.spacing.setSpecialValueText("off")
        self.spacing.setToolTip("Largest distance between consecutive points on a path; the slicer adds points to keep to it. "
                                "Smaller = more points per layer. Press Slice to apply")
        f.addRow("Point spacing", self.spacing)
        self.b_slice = QtWidgets.QPushButton("Slice")
        self.b_slice.clicked.connect(self._slice)
        f.addRow(self.b_slice)
        self.part_info = QtWidgets.QLabel("no part")
        self.part_info.setWordWrap(True)
        f.addRow(self.part_info)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Primitive part (no STL needed)")
        f = QtWidgets.QFormLayout(g)
        self.prim_kind = QtWidgets.QComboBox()
        for label, key in (("Box", "box"), ("Cylinder", "cylinder"), ("Polygon (regular prism)", "polygon")):
            self.prim_kind.addItem(label, key)
        f.addRow("Shape", self.prim_kind)
        self.p_len = spin(1, 1000, 100, 5, " mm", 1)
        self.p_wid = spin(1, 1000, 100, 5, " mm", 1)
        self.p_dia = spin(1, 1000, 80, 5, " mm", 1)
        self.p_sides = QtWidgets.QSpinBox()
        self.p_sides.setRange(3, primitives.MAX_SIDES)
        self.p_sides.setValue(6)
        self.p_rad = spin(1, 1000, 50, 5, " mm", 1)
        self.p_rad.setToolTip("Centre to corner")
        self.p_hgt = spin(1, 1000, 50, 5, " mm", 1)
        self.p_x = spin(-1000, 1000, 0, 5, " mm", 1)
        self.p_y = spin(-1000, 1000, 0, 5, " mm", 1)
        for w in (self.p_x, self.p_y):
            w.setToolTip("Centre of the part from the table centre; fills the Placement fields below when the part is created")
        self.prim_rows = {"box": (self.p_len, self.p_wid), "cylinder": (self.p_dia,), "polygon": (self.p_sides, self.p_rad)}
        for label, w in (("Length (x)", self.p_len), ("Width (y)", self.p_wid), ("Diameter", self.p_dia),
                         ("Sides", self.p_sides), ("Radius (centre to corner)", self.p_rad)):
            f.addRow(label, w)
        f.addRow("Height (z)", self.p_hgt)
        f.addRow("x from table centre", self.p_x)
        f.addRow("y from table centre", self.p_y)
        self.prim_preview = QtWidgets.QCheckBox("Live preview in the 3D view")
        self.prim_preview.setChecked(True)
        self.prim_info = QtWidgets.QLabel("")
        self.prim_info.setWordWrap(True)
        f.addRow(self.prim_preview)
        f.addRow(self.prim_info)
        self._prim_touched = False
        self.prim_form = f
        self.prim_kind.currentIndexChanged.connect(self._on_prim_kind)
        for w in (self.p_len, self.p_wid, self.p_dia, self.p_sides, self.p_rad, self.p_hgt):
            w.valueChanged.connect(self._preview_touch)
        self.prim_kind.currentIndexChanged.connect(self._preview_touch)
        self.prim_preview.toggled.connect(lambda _on: self._preview(force=True))
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Create part")
        b.clicked.connect(lambda: self._create_primitive(False))
        b2 = QtWidgets.QPushButton("Create and slice")
        b2.clicked.connect(lambda: self._create_primitive(True))
        row.addWidget(b)
        row.addWidget(b2)
        f.addRow(row)
        lay.addWidget(g)
        self._on_prim_kind()

        g = QtWidgets.QGroupBox("Placement on the work surface")
        f = QtWidgets.QFormLayout(g)
        self.sx = spin(-1000, 1000, 0, 5, " mm", 1)
        self.sy = spin(-1000, 1000, 0, 5, " mm", 1)
        self.syaw = spin(-180, 180, 0, 5, " deg", 1)
        self.sz = spin(0, 200, 0, 1, " mm", 1)
        self.sz.setToolTip("Raise the part above the table top. In simulation the gripper fingers reach below the tool point "
                           "and would touch the table on the first layer")
        for s in (self.sx, self.sy, self.syaw, self.sz):
            s.valueChanged.connect(self._on_spin)
        f.addRow("x from table centre", self.sx)
        f.addRow("y from table centre", self.sy)
        f.addRow("yaw", self.syaw)
        f.addRow("raised above table", self.sz)
        self.pick = QtWidgets.QCheckBox("Click on the table to place the part")
        self.pick.toggled.connect(self._toggle_pick)
        f.addRow(self.pick)
        self.fit_label = QtWidgets.QLabel("")
        self.fit_label.setWordWrap(True)
        f.addRow(self.fit_label)
        self.world_label = QtWidgets.QLabel("")
        self.world_label.setWordWrap(True)
        f.addRow(self.world_label)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Layers shown")
        v = QtWidgets.QVBoxLayout(g)
        self.layer_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.layer_slider.setRange(1, 1)
        self.layer_slider.valueChanged.connect(self._on_layer)
        self.layer_label = QtWidgets.QLabel("")
        v.addWidget(self.layer_slider)
        v.addWidget(self.layer_label)
        lay.addWidget(g)
        lay.addStretch(1)

        view.plotter.iren.add_observer("LeftButtonPressEvent", self._press)
        view.plotter.iren.add_observer("LeftButtonReleaseEvent", self._release)
        self.p_x.valueChanged.connect(self.sx.setValue)           # the primitive's position IS the placement
        self.p_y.valueChanged.connect(self.sy.setValue)
        state.subscribe(self.on_state)
        self._fill_shapes()
        self.on_state("bench")

    # ---- part ----
    def _fill_shapes(self):
        self.shape.blockSignals(True)
        self.shape.clear()
        self.shape.addItem("(choose a part)", None)
        for p in backend.list_shapes():
            self.shape.addItem(os.path.basename(p), p)
        self.shape.blockSignals(False)

    def restore(self, stl, contract, layer_h=None, bead_w=None, spacing=None):
        """Show a part from a saved setup: select the STL (loads its contract if one exists), then the saved contract."""
        for w, v in ((self.layer_h, layer_h), (self.bead_w, bead_w), (self.spacing, spacing)):
            if v is not None:
                w.setValue(v)
        warns = []
        if stl:
            if not os.path.isfile(stl):
                warns.append("part %s not found" % stl)
            else:
                if self.shape.findData(stl) < 0:
                    self.shape.addItem(os.path.basename(stl), stl)
                if self.shape.currentData() == stl:
                    self._on_shape(0)
                else:
                    self.shape.setCurrentIndex(self.shape.findData(stl))
        if contract:
            if os.path.isfile(contract):
                if self.state.contract_path != contract:
                    self.state.set_contract(contract)
            else:
                warns.append("contract %s not found (press Slice)" % contract)
        return warns

    def _clear_table(self):
        self.shape.blockSignals(True)
        self.shape.setCurrentIndex(0)                  # "(choose a part)"
        self.shape.blockSignals(False)
        self._prim_touched = False
        self.view.part_local = None
        self.view.show_preview(None)
        self.prim_info.setText("")
        self.state.clear_part()
        self.log("table cleared: no part")

    def _open_stl(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open STL", paths.SHAPES, "STL (*.stl)")
        if path:
            if self.shape.findData(path) < 0:
                self.shape.addItem(os.path.basename(path), path)
            self.shape.setCurrentIndex(self.shape.findData(path))

    def _scale_part(self):
        """Use a scaled copy of the part chosen before scaling began, as the Scale value changes (the original is never changed)."""
        base = self._scale_base or self.shape.currentData()
        if not base:
            self.scale_info.setText("choose a part first")
            self.scale_info.setStyleSheet("color:%s" % AMBER)
            return
        factor = self.part_scale.value() / 100.0
        old = self._scale_live
        try:
            path = base if abs(factor - 1.0) < 1e-9 else stlscale.scale_file(base, factor)
            size = stlscale.size_mm(path)
        except (ValueError, OSError) as e:
            self.scale_info.setText(str(e))
            self.scale_info.setStyleSheet("color:%s" % RED)
            return
        self._scale_base = base
        self._scale_live = None if path == base else path
        if self.shape.findData(path) < 0:
            self.shape.addItem(os.path.basename(path), path)
        if self.shape.currentData() == path:
            self._on_shape(0)
        else:
            self.shape.setCurrentIndex(self.shape.findData(path))
        if old and old != path:                                 # drop the previous live copy unless it was sliced
            i = self.shape.findData(old)
            if i >= 0:
                self.shape.blockSignals(True)
                self.shape.removeItem(i)
                self.shape.blockSignals(False)
            if not os.path.isfile(backend.contract_path_for(old)):
                try:
                    os.remove(old)
                except OSError:
                    pass
        self.scale_info.setText("%s: %.0f x %.0f x %.0f mm. Press Slice." % (os.path.basename(path), size[0], size[1], size[2]))
        self.scale_info.setStyleSheet("color:%s" % GREEN)
        self.log("scaled %s by %.0f %% -> %s" % (os.path.basename(base), factor * 100, os.path.basename(path)))

    def _preview_touch(self, _=None):
        self._prim_touched = True
        self._preview()

    def _prim_args(self):
        return dict(length=self.p_len.value(), width=self.p_wid.value(), height=self.p_hgt.value(),
                    diameter=self.p_dia.value(), sides=self.p_sides.value(), circumradius=self.p_rad.value())

    def _preview(self, force=False):
        """Show the primitive being edited at the placement, with its fit on the work surface; no file is written."""
        if force and self.prim_preview.isChecked():
            self._prim_touched = True
        if not (self.prim_preview.isChecked() and self._prim_touched):
            self.view.show_preview(None)
            self.prim_info.setText("")
            return
        try:
            _name, tris = primitives.build(self.prim_kind.currentData(), **self._prim_args())
        except ValueError as e:
            self.view.show_preview(None)
            self.prim_info.setText(str(e))
            self.prim_info.setStyleSheet("color:%s" % RED)
            return
        mesh = scene.mesh_from_triangles(tris)
        b = np.array(mesh.bounds).reshape(3, 2)
        lo, hi = b[:, 0], b[:, 1]
        bench = self.state.bench
        self.view.show_preview(mesh.transform(bench.T_world_part(lo, hi), inplace=False))
        f = bench.fit(lo, hi)
        size = (hi - lo) * 1000
        if f["fits"]:
            self.prim_info.setText("preview %.0f x %.0f x %.0f mm: fits the work surface" % tuple(size))
        else:
            self.prim_info.setText("preview %.0f x %.0f x %.0f mm: does not fit (over by %.0f / %.0f mm per side)" % (
                *size, max(f["overflow_mm"][0], 0), max(f["overflow_mm"][1], 0)))
        self.prim_info.setStyleSheet("color:%s;font-weight:bold" % (GREEN if f["fits"] else RED))

    def _on_prim_kind(self, _=None):
        kind = self.prim_kind.currentData()
        used = set(self.prim_rows.get(kind, ()))
        for ws in self.prim_rows.values():
            for w in ws:
                vis = w in used
                w.setVisible(vis)
                lab = self.prim_form.labelForField(w)
                if lab is not None:
                    lab.setVisible(vis)

    def _create_primitive(self, slice_after):
        kind = self.prim_kind.currentData()
        try:
            path = primitives.create(kind, **self._prim_args())
        except (ValueError, OSError) as e:
            self.log("could not create the part: %s" % e)
            return
        self.sx.setValue(self.p_x.value())          # the Placement fields drive the bench
        self.sy.setValue(self.p_y.value())
        if self.shape.findData(path) < 0:
            self.shape.addItem(os.path.basename(path), path)
        if self.shape.currentData() == path:
            self._on_shape(0)                       # same file again: reload it
        else:
            self.shape.setCurrentIndex(self.shape.findData(path))
        self._prim_touched = False                   # the real part is shown now; the preview comes back when a size changes
        self._preview()
        self.log("created %s" % os.path.basename(path))
        if slice_after:
            self._slice()

    def _on_shape(self, _):
        path = self.shape.currentData()
        if path != self._scale_live and path != self._scale_base:        # a different part: the scale starts again from 100 %
            self._scale_base = self._scale_live = None
            self.part_scale.blockSignals(True)
            self.part_scale.setValue(100.0)
            self.part_scale.blockSignals(False)
            self.scale_info.setText("")
        self._prim_touched = False
        self._preview()
        if not path:
            return
        try:
            self.view.load_part_mesh(path)
            self.state.set_stl(path, scene.stl_extent(path))
        except Exception as e:  # noqa: BLE001
            self.log("could not read %s: %s" % (path, e))
            return
        c = backend.contract_path_for(path)
        if os.path.isfile(c):
            self.state.set_contract(c)
            self.log("loaded existing contract %s" % c)
        else:
            self.log("%s has no contract yet: press Slice" % os.path.basename(path))

    def _slice(self):
        if not self.state.stl_path:
            self.log("choose a part first")
            return
        if not backend.slicer_available():
            self.log("slicer environment not found at %s (run scripts/setup_slicer_env.sh)" % paths.SLICER_PY)
            return
        out = backend.contract_path_for(self.state.stl_path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cmd = backend.slice_command(self.state.stl_path, out, self.layer_h.value(), self.bead_w.value(),
                                    spacing_mm=self.spacing.value())
        self.log("slicing: " + " ".join(cmd))
        self.b_slice.setEnabled(False)
        self._proc = QtCore.QProcess(self)
        self._proc.finished.connect(lambda code, _s, o=out: self._sliced(code, o))
        self._proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._proc.start(cmd[0], cmd[1:])

    def _sliced(self, code, out):
        text = bytes(self._proc.readAll()).decode(errors="replace").strip()
        self.b_slice.setEnabled(True)
        if code != 0:
            self.log("slicer failed (exit %d):\n%s" % (code, text))
            return
        self.log(text.splitlines()[-1] if text else "sliced")
        self.state.set_contract(out)

    # ---- placement ----
    def _on_spin(self, _):
        self.state.set_placement(x=self.sx.value() / 1000.0, y=self.sy.value() / 1000.0, yaw_deg=self.syaw.value(), z=self.sz.value() / 1000.0)

    def _toggle_pick(self, on):
        self._pick_on = bool(on)
        self.view.plotter.setCursor(QtCore.Qt.CrossCursor if on else QtCore.Qt.ArrowCursor)

    def _press(self, *_):
        self._press_pos = self.view.plotter.iren.interactor.GetEventPosition()

    def _release(self, *_):
        """A left click that did not move (so it was not a camera drag) places the part on the table plane."""
        if not self._pick_on or self._press_pos is None:
            return
        x, y = self.view.plotter.iren.interactor.GetEventPosition()
        if abs(x - self._press_pos[0]) + abs(y - self._press_pos[1]) > 4:
            return
        hit = scene.click_to_plane(self.view.plotter.renderer, x, y, self.state.bench.top_z)
        if hit is not None:
            self._picked(hit)

    def _picked(self, point):
        p = np.asarray(point, float).ravel()[:3]
        q = np.linalg.inv(self.state.bench.T_world_table()) @ np.r_[p, 1.0]
        self.state.set_placement(x=q[0], y=q[1])

    def _on_layer(self, n):
        self.layer_label.setText("first %d of %d layers" % (n, self.layer_slider.maximum()))
        self.view.set_layers(n)

    def on_state(self, what):
        if what == "joints":
            return
        st, b = self.state, self.state.bench
        for s, v in ((self.sx, b.part_x * 1000), (self.sy, b.part_y * 1000), (self.syaw, b.part_yaw_deg), (self.sz, b.part_z * 1000)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        for s, v in ((self.p_x, b.part_x * 1000), (self.p_y, b.part_y * 1000)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        if what in ("placement", "bench"):
            self._preview()
        f = st.fit()
        if f is None:
            self.fit_label.setText("no part")
            self.fit_label.setStyleSheet("")
        else:
            txt = describe(b, f)
            self.fit_label.setText(txt.split(": ", 1)[1] if ": " in txt else txt)
            self.fit_label.setStyleSheet("color:%s;font-weight:bold" % (GREEN if f["fits"] else RED))
        T = st.world_transform()
        if T is not None:
            self.world_label.setText("part origin in world: [%.3f, %.3f, %.3f] m, yaw %.1f deg" % (
                T[0, 3], T[1, 3], T[2, 3], b.table_yaw_deg + b.part_yaw_deg))
        if what == "part":
            self._part_info()

    def _part_info(self):
        st = self.state
        if not st.stl_path:
            self.part_info.setText("no part")
        elif st.contract is not None:
            lo, hi = st.contract.bbox()
            n = len(st.contract.layers())
            self.part_info.setText("%s: %d points, %d layers, %.0f x %.0f x %.0f mm" % (
                st.stl_name(st.stl_path), len(st.contract), n, *((hi - lo) * 1000)))
            self.layer_slider.blockSignals(True)
            self.layer_slider.setMaximum(max(1, n))
            self.layer_slider.setValue(max(1, n))
            self.layer_slider.blockSignals(False)
            self.layer_label.setText("first %d of %d layers" % (n, n))
            self.view.layers_shown = n
        else:
            self.part_info.setText("%s: not sliced yet" % st.stl_name(st.stl_path))


class ChecksTab(QtWidgets.QWidget):
    """Checks of the arm along the printing path. Quick runs inside the GUI (reach, optionally collisions with the table and the
    printed layers, approximate capsule shapes); Full is the MoveIt check, started from a command."""

    def __init__(self, state, view, log):
        super().__init__()
        self.state, self.view, self.log = state, view, log
        self.reach_run = None                   # the ReachRun this tab is working on (also state.reach)
        self.want_coll = False
        self.reused = False
        self._shapes_for = None                 # (robot name, ArmShapes)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        g = QtWidgets.QGroupBox("Check")
        v = QtWidgets.QVBoxLayout(g)
        self.method = QtWidgets.QComboBox()
        self.method.addItem("Quick (in the GUI, no ROS)", "quick")
        self.method.addItem("Full (MoveIt, real collision model)", "full")
        self.method.currentIndexChanged.connect(self._on_method)
        v.addWidget(self.method)
        legend = QtWidgets.QLabel('<span style="color:%s">&#9679;</span> fine &nbsp; <span style="color:%s">&#9679;</span> not '
                                  'reachable &nbsp; <span style="color:%s">&#9679;</span> reachable but collides'
                                  % (GREEN, RED, COLLISION))
        v.addWidget(legend)

        self.quick = QtWidgets.QWidget()
        q = QtWidgets.QVBoxLayout(self.quick)
        q.setContentsMargins(0, 0, 0, 0)
        note = QtWidgets.QLabel("Tool vertical, joint limits and branch jumps along each path. With collisions on, the arm links, "
                                "tool body and nozzle are tested against the work table and the layers printed below each point "
                                "(capsules: an estimate for comparing placements; self-collision, the extruder hardware and the "
                                "simulation's gripper fingers are not modelled).")
        note.setWordWrap(True)
        q.addWidget(note)
        f = QtWidgets.QFormLayout()
        self.stride = QtWidgets.QSpinBox()
        self.stride.setRange(1, 50)
        self.stride.setValue(3)
        self.stride.setToolTip("Check every Nth contract point")
        f.addRow("Check every Nth point", self.stride)
        q.addLayout(f)
        self.do_coll = QtWidgets.QCheckBox("Also check collisions")
        self.do_coll.setChecked(True)
        q.addWidget(self.do_coll)
        self.tool_label = QtWidgets.QLabel("")
        self.tool_label.setWordWrap(True)
        q.addWidget(self.tool_label)
        r = QtWidgets.QHBoxLayout()
        self.b_run = QtWidgets.QPushButton("Run check")
        self.b_run.clicked.connect(self._start)
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._stop)
        r.addWidget(self.b_run)
        r.addWidget(self.b_stop)
        q.addLayout(r)
        v.addWidget(self.quick)

        self.full = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(self.full)
        fl.setContentsMargins(0, 0, 0, 0)
        t = QtWidgets.QLabel("Runs print_plan's IK check through MoveIt's /compute_ik with collisions on (the arm's collision model, the "
                             "table box, the printed layers as boxes). Needs the simulation with MoveIt running (Run tab) and the GUI "
                             "started from the ROS shell with print_plan built. A sample with no collision-free IK is shown purple "
                             "when the quick kinematic IK can reach it (an obstacle is in the way) and red when it cannot.")
        t.setWordWrap(True)
        fl.addWidget(t)
        ff = QtWidgets.QFormLayout()
        self.f_layers = QtWidgets.QSpinBox()
        self.f_layers.setRange(0, 999)
        self.f_layers.setValue(2)
        self.f_layers.setSpecialValueText("all")
        self.f_layers.setToolTip("Number of layers checked, from the first one (all = every layer; a tall part takes a while)")
        self.f_stride = QtWidgets.QSpinBox()
        self.f_stride.setRange(1, 50)
        self.f_stride.setValue(5)
        self.f_stride.setToolTip("IK every Nth tick of the 100 Hz reference (5 = 20 Hz)")
        self.f_scene = QtWidgets.QComboBox()
        for label, key in (("printed layers below the point", "below"), ("none", "off"), ("all layers (sanity test)", "all")):
            self.f_scene.addItem(label, key)
        self.f_profile = QtWidgets.QLineEdit()
        self.f_profile.setPlaceholderText("print_plan profile yaml (empty: the arm's print_plan_profile or xarm6.yaml)")
        ff.addRow("Layers", self.f_layers)
        ff.addRow("IK every Nth tick", self.f_stride)
        ff.addRow("Printed layers as obstacles", self.f_scene)
        ff.addRow("Profile", self.f_profile)
        self.f_home = QtWidgets.QCheckBox("Start the IK from the home pose selected in Setup (as the GUI does)")
        self.f_home.setChecked(True)
        self.f_home.setToolTip("Without it the first IK is seeded from the pose the simulated arm is in now (often all zeros, which can "
                               "already collide with the table and make the first points fail). The simulated arm itself is not moved.")
        ff.addRow(self.f_home)
        fl.addLayout(ff)
        r = QtWidgets.QHBoxLayout()
        self.b_frun = QtWidgets.QPushButton("Run MoveIt check")
        self.b_frun.clicked.connect(self._full_start)
        self.b_fstop = QtWidgets.QPushButton("Stop")
        self.b_fstop.setEnabled(False)
        self.b_fstop.clicked.connect(self._full_abort)
        self.b_fload = QtWidgets.QPushButton("Load last report")
        self.b_fload.setToolTip("Read /tmp/print_ik_report.json from a run made earlier (use the same Layers and IK-every-Nth values)")
        self.b_fload.clicked.connect(lambda: self._full_load())
        for b in (self.b_frun, self.b_fstop, self.b_fload):
            r.addWidget(b)
        fl.addLayout(r)
        self.f_status = QtWidgets.QLabel("")
        self.f_status.setWordWrap(True)
        fl.addWidget(self.f_status)
        self.f_log = QtWidgets.QPlainTextEdit()
        self.f_log.setReadOnly(True)
        self.f_log.setMaximumBlockCount(300)
        self.f_log.setMaximumHeight(130)
        fl.addWidget(self.f_log)
        b = QtWidgets.QPushButton("Show the command (for a terminal)")
        b.clicked.connect(self._command)
        fl.addWidget(b)
        self.cmd = QtWidgets.QPlainTextEdit()
        self.cmd.setReadOnly(True)
        self.cmd.setMaximumHeight(170)
        fl.addWidget(self.cmd)
        v.addWidget(self.full)
        self.full.setVisible(False)
        self.proc = SimProcess()
        self.loader = None
        self.f_timer = QtCore.QTimer(self)
        self.f_timer.timeout.connect(self._full_poll)
        self.l_timer = QtCore.QTimer(self)
        self.l_timer.timeout.connect(self._full_load_tick)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Result (last quick check)")
        v = QtWidgets.QVBoxLayout(g)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(True)
        v.addWidget(self.progress)
        self.result = QtWidgets.QLabel("not run")
        self.result.setWordWrap(True)
        v.addWidget(self.result)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Layer", "Pts", "Unreach.", "Margin", "Jumps", "Table", "Part"])
        self.table.setToolTip("Per layer: points checked, not reachable, nearest joint limit, branch jumps, collisions with the "
                              "table and with the printed part")
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(180)
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Arm at a checked point")
        v = QtWidgets.QVBoxLayout(g)
        self.point = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.point.setRange(0, 0)
        self.point.setEnabled(False)
        self.point.valueChanged.connect(self._show_point)
        r = QtWidgets.QHBoxLayout()
        self.b_next = QtWidgets.QPushButton("Next problem")
        self.b_next.setToolTip("Jump to the next point that is not reachable, jumps branch or collides")
        self.b_next.setEnabled(False)
        self.b_next.clicked.connect(self._next_problem)
        self.b_home = QtWidgets.QPushButton("Arm to home")
        self.b_home.setToolTip("Put the arm in the view back at the saved home pose (the results are kept)")
        self.b_home.clicked.connect(self._arm_home)
        r.addWidget(self.b_next)
        r.addWidget(self.b_home)
        self.home_on_run = QtWidgets.QCheckBox("Return the arm to home when a check starts")
        self.point_label = QtWidgets.QLabel("run the check first")
        self.point_label.setWordWrap(True)
        v.addWidget(self.point)
        v.addLayout(r)
        v.addWidget(self.home_on_run)
        v.addWidget(self.point_label)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Collision shapes")
        v = QtWidgets.QVBoxLayout(g)
        self.show_shapes = QtWidgets.QCheckBox("Show the collision shapes in the 3D view")
        self.show_shapes.setToolTip("Blue: arm links. Orange: tool body. Purple: nozzle. Yellow boxes: the printed layers below "
                                    "the point selected with the slider. They follow the arm; the sizes are set in Setup.")
        self.hide_arm = QtWidgets.QCheckBox("Hide the arm model (shapes only)")
        self.show_shapes.toggled.connect(self._draw_shapes)
        self.hide_arm.toggled.connect(self._draw_shapes)
        v.addWidget(self.show_shapes)
        v.addWidget(self.hide_arm)
        lay.addWidget(g)
        lay.addStretch(1)
        state.subscribe(self.on_state)
        self.tool_label.setText(self._tool_text())

    def _on_method(self, _=None):
        full = self.method.currentData() == "full"
        self.quick.setVisible(not full)
        self.full.setVisible(full)

    # ---- tool and shapes ----
    def _params(self):
        return collision.Params(**self.state.tool)

    def _tool_text(self):
        t = self.state.tool
        txt = "Tool from Setup: nozzle radius %.0f mm x %.0f mm, tool body radius %.0f mm, arm links radius %.0f mm, " \
              "required clearance %.1f mm" % (t["nozzle_radius"] * 1000, t["nozzle_length"] * 1000, t["body_radius"] * 1000,
                                              t["link_radius"] * 1000, t["margin"] * 1000)
        return txt + ("." if self.state.tool_saved() else " (edited, not saved in the arm profile).")

    def _arm_shapes(self):
        st = self.state
        if st.robot is None:
            return None
        if self._shapes_for is None or self._shapes_for[0] != st.robot_name:
            try:
                chain = reach.Chain(st.robot, st.profile["tip_link"], st.profile["joint_names"])
                self._shapes_for = (st.robot_name, collision.ArmShapes(st.robot, chain))
            except (ValueError, KeyError):
                self._shapes_for = None
                return None
        return self._shapes_for[1]

    def _draw_shapes(self, *_):
        """Capsules of the arm at the shown pose (and the printed boxes below the selected point) in the 3D view."""
        if not self.show_shapes.isChecked():
            self.view.show_shapes({})
            return
        shapes = self._arm_shapes()
        if shapes is None:
            self.view.show_shapes({})
            return
        meshes = scene.capsule_meshes(shapes.capsules(dict(self.state.q), self._params()))
        c = self.state.collision
        if self._alive() and c is not None and c.k and len(c.cloud):
            i = min(self.point.value(), c.total - 1)
            nb = int(np.searchsorted(c.cloud_layer, c.layers[i], side="left"))
            meshes["printed"] = scene.box_cloud_mesh(c.cloud[:nb], c.rxy, c.rz)
        self.view.show_shapes(meshes, hide_arm=self.hide_arm.isChecked())

    # ---- run ----
    def _ready(self):
        st = self.state
        if st.robot is None:
            return "choose an arm in Setup first"
        if st.contract is None:
            return "load and slice a part first (Part tab)"
        f = st.fit()
        if f is not None and not f["fits"] and not st.bench.allow_outside_table:
            return "the part does not fit on the work surface"
        return None

    def _alive(self):
        st = self.state
        return self.reach_run is not None and st.reach is self.reach_run

    def _start(self):
        why = self._ready()
        if why:
            self.result.setText(why)
            self.result.setStyleSheet("color:%s" % AMBER)
            return
        st = self.state
        run = st.reach
        self.reused = run is not None and run.k >= run.total and run.stride == self.stride.value()
        if not self.reused:
            try:
                chain = reach.Chain(st.robot, st.profile["tip_link"], st.profile["joint_names"])
            except ValueError as e:
                self.result.setText(str(e))
                return
            seed = st.start_pose()
            run = reach.ReachRun(chain, st.contract, st.world_transform(), seed, stride=self.stride.value())
            st.reach = run                      # drawn as it fills; cleared if the inputs change
        self.want_coll = self.do_coll.isChecked()
        st.collision = None
        if self.want_coll:
            try:
                st.collision = collision.CollisionRun(run, st.robot, st.bench, self._params())
            except (ValueError, KeyError) as e:
                self.result.setText("cannot check collisions for this arm: %s" % e)
                st.reach = run if self.reused else None
                return
        self.reach_run = run
        if self.home_on_run.isChecked():
            self._arm_home()
        self.table.setRowCount(0)
        self.point.setEnabled(False)
        self.b_next.setEnabled(False)
        self.view.show_hit(None)
        self.progress.setRange(0, max(1, (0 if self.reused else run.total) + (run.total if self.want_coll else 0)))
        self.progress.setValue(0)
        self.b_run.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.result.setText("running...")
        self.result.setStyleSheet("")
        self.timer.start(30)
        self.state._notify("reach")

    def _tick(self):
        if not self._alive():                   # inputs changed: abandon
            self.timer.stop()
            self._idle()
            self.result.setText("stopped: the part, table or arm changed")
            return
        r, c = self.reach_run, self.state.collision
        if r.k < r.total:
            r.step(0.02)
            if c is not None:
                c.step(0.005)
            done = False
        else:
            done = True if c is None else c.step(0.025)
        self.progress.setValue((0 if self.reused else r.k) + (c.k if c is not None else 0))
        self.state._notify("reach")
        if done:
            self.timer.stop()
            self._idle()
            self._finish()

    def _stop(self):
        self.timer.stop()
        self._idle()
        if self._alive() and self.reach_run.k:
            self._finish(partial=True)

    def _idle(self):
        self.b_run.setEnabled(True)
        self.b_stop.setEnabled(False)

    def _finish(self, partial=False):
        r, c = self.reach_run, self.state.collision
        s = r.summary()
        cs = c.summary() if c is not None else None
        txt = "%s%d of %d points checked: %d not reachable, %d branch jumps, nearest joint limit %.0f deg." % (
            "stopped early, " if partial else "", s["points"], r.total, s["failed"], s["jumps"],
            np.degrees(s["min_margin"]) if np.isfinite(s["min_margin"]) else float("nan"))
        if not s["failed"] == 0:
            txt += " First failure at layer %d (point %d)." % (s["first_fail_layer"], s["first_fail"])
        if cs is not None:
            txt += " Collisions: %d (%d with the table, %d with the printed part)" % (cs["colliding"], cs["table"], cs["part"])
            gaps = []
            if np.isfinite(cs["min_table"]):
                gaps.append("closest to the table %.1f mm" % (cs["min_table"] * 1000))
            if np.isfinite(cs["min_part"]):
                gaps.append("closest to the printed part %.1f mm" % (cs["min_part"] * 1000))
            txt += (", " + ", ".join(gaps) if gaps else "") + "."
            if cs["first"]:
                fi = cs["first"]
                txt += " First collision: layer %d, point %d, %s (%s)." % (
                    fi["layer"], fi["point"], collision.KIND_TEXT[fi["kind"]], fi["where"])
            txt += " " + self._tool_text()
        ncoll = cs["colliding"] if cs else 0
        ok = s["failed"] == 0 and ncoll == 0
        if ok and s["jumps"] == 0 and not partial:
            colour, head = GREEN, "OK. "
        elif s["failed"]:
            colour, head = RED, ""
        elif ncoll:
            colour, head = COLLISION, ""
        else:
            colour, head = AMBER, ""
        self.result.setText(head + txt)
        self.result.setStyleSheet("color:%s;font-weight:bold" % colour)
        self.table.setHorizontalHeaderLabels(["Layer", "Pts", "Unreach.", "Margin", "Jumps", "Table", "Part"])
        by_layer = {row[0]: row for row in cs["rows"]} if cs else {}
        self.table.setRowCount(len(s["rows"]))
        for row_i, (layer, n, fail, marg, jumps) in enumerate(s["rows"]):
            cr = by_layer.get(layer)
            vals = [layer, n, fail, "-" if not np.isfinite(marg) else "%.0f deg" % np.degrees(marg), jumps,
                    cr[3] if cr else "-", cr[4] if cr else "-"]
            for col_i, val in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(val))
                if col_i == 2 and fail:
                    it.setForeground(QtGui.QColor(RED))
                if col_i in (5, 6) and cr and val:
                    it.setForeground(QtGui.QColor(COLLISION))
                self.table.setItem(row_i, col_i, it)
        self.point.setEnabled(True)
        self.point.blockSignals(True)
        self.point.setRange(0, max(0, r.total - 1))
        self.point.setValue(0)
        self.point.blockSignals(False)
        self.b_next.setEnabled(bool(self._problems().any()))
        self.point_label.setText("move the slider to put the arm at a checked point")
        self.log("check: " + txt)

    # ---- inspect a point ----
    def _problems(self):
        r, c = self.reach_run, self.state.collision
        k = r.k
        bad = ~r.ok[:k] | r.jump[:k]
        if c is not None:
            bad = bad | c.coll[:k]
        return bad

    def _next_problem(self):
        if not self._alive():
            return
        bad = np.where(self._problems())[0]
        if len(bad) == 0:
            return
        after = bad[bad > self.point.value()]
        self.point.setValue(int(after[0] if len(after) else bad[0]))

    def _show_point(self, i):
        r, c = self.reach_run, self.state.collision
        if not self._alive() or i >= r.total:
            return
        head = "point %d, layer %d: " % (r.idx[i], r.contract.layer[r.idx[i]])
        if not r.ok[i]:
            self.point_label.setText(head + "NOT reachable (arm not moved)")
            self.view.show_hit(None)
            self._draw_shapes()
            return
        self.state.set_q(dict(zip(r.chain.names, r.q[i])))
        txt = head + "reachable, joint-limit margin %.0f deg%s." % (np.degrees(r.margin[i]), ", branch jump" if r.jump[i] else "")
        hit = None
        if c is not None and i < c.k and int(c.kind[i]) == collision.BLOCKED:
            txt += " BLOCKED: MoveIt found no collision-free IK here (the arm shown is the kinematic solution, without obstacles)."
            hit = c.hit[i]
        elif c is not None and i < c.k:
            gap = []
            if np.isfinite(c.table_clr[i]):
                gap.append("table %.1f mm" % (c.table_clr[i] * 1000))
            if np.isfinite(c.part_clr[i]):
                gap.append("printed part %.1f mm" % (c.part_clr[i] * 1000))
            if c.kind[i]:
                txt += " COLLIDES with the %s at %s. Gap: %s." % (collision.KIND_TEXT[int(c.kind[i])], c.where[i], ", ".join(gap))
                hit = c.hit[i]
            else:
                txt += " No collision. Gap: %s." % ", ".join(gap)
        self.point_label.setText(txt)
        self.view.show_hit(hit)
        self._draw_shapes()

    def _arm_home(self):
        """The arm in the view back at the start pose selected in Setup; the check results stay."""
        st = self.state
        if st.profile is None:
            return
        st.set_q(dict(zip(st.profile["joint_names"], st.start_pose())))
        self.view.show_hit(None)

    def on_state(self, what):
        if what in ("part", "placement", "bench", "robot", "start"):
            self._full_abort()
        if what in ("part", "placement", "bench", "robot", "tool", "start"):
            self.tool_label.setText(self._tool_text())
        if what in ("part", "placement", "bench", "robot", "tool", "start") and self.reach_run is not None:
            tool_only = what == "tool"
            self.timer.stop()
            self._idle()
            self.table.setRowCount(0)
            self.point.setEnabled(False)
            self.b_next.setEnabled(False)
            self.progress.setValue(0)
            self.result.setText("not run (the tool changed)" if tool_only else "not run (inputs changed)")
            self.result.setStyleSheet("")
            self.point_label.setText("run the check first")
            self.view.show_hit(None)
            if not tool_only:
                self.reach_run = None
        if what in ("joints", "robot", "part", "placement", "bench", "tool") and self.show_shapes.isChecked():
            self._draw_shapes()

    # ---- full check (MoveIt) ----
    def _full_options(self):
        st = self.state
        os.makedirs(paths.BENCHES, exist_ok=True)
        bench = os.path.join(paths.BENCHES, "bench_gui_current.yaml")
        backend.save_bench(st.bench, bench)
        profile = (self.f_profile.text().strip() or str((st.profile or {}).get("print_plan_profile") or "")
                   or fullcheck.default_print_plan_profile(st.profile or {}))
        return dict(contract=st.contract_path, bench=bench, profile=profile, max_layers=self.f_layers.value(),
                    ik_stride=self.f_stride.value(), printed_scene=self.f_scene.currentData(),
                    close_gripper=bool((st.profile or {}).get("gripper_joint")),
                    seed_joints=st.start_pose() if self.f_home.isChecked() and st.profile else None)

    def _full_start(self):
        why = self._ready()
        if why is None and self.state.contract_path is None:
            why = "load and slice a part first (Part tab)"
        if why is None and shutil.which("ros2") is None:
            why = "ros2 not found: start the GUI from the ROS shell (see the README)"
        if why is None and self.proc.running:
            why = "a MoveIt check is already running"
        if why:
            self.f_status.setText(why)
            self.f_status.setStyleSheet("color:%s" % AMBER)
            return
        opts = self._full_options()
        fullcheck.remove_old_report()
        cmd = fullcheck.command(**opts)
        self.f_log.clear()
        self.f_log.appendPlainText("$ " + cmd)
        try:
            self.proc.start(cmd)
        except OSError as e:
            self.f_status.setText("could not start: %s" % e)
            return
        self.f_status.setText("running: waiting for MoveIt and the IK solutions (Stop ends it)...")
        self.f_status.setStyleSheet("")
        self.b_frun.setEnabled(False)
        self.b_fstop.setEnabled(True)
        self.f_timer.start(250)
        self.log("MoveIt check started")

    def _full_poll(self):
        lines = self.proc.drain()
        for ln in lines:
            self.f_log.appendPlainText(ln)
        bad = next((m for m in (fullcheck.failure(ln) for ln in lines) if m), None)
        if bad:
            self.f_timer.stop()
            self.proc.stop()
            self._full_idle()
            self.f_status.setText(bad)
            self.f_status.setStyleSheet("color:%s" % RED)
        elif any(fullcheck.DONE_MARK in ln for ln in lines):
            self.f_status.setText("done; stopping the launch and reading the report...")
            self.f_timer.stop()
            self.proc.stop()
            self._full_idle()
            self._full_load()
        elif not self.proc.running:
            self.f_timer.stop()
            self._full_idle()
            tail = " | ".join(ln for ln in list(self.proc.lines)[-3:])
            self.f_status.setText("the launch ended without a report (exit %s). Is the simulation with MoveIt running? %s" % (
                self.proc.returncode, tail))
            self.f_status.setStyleSheet("color:%s" % RED)

    def _full_idle(self):
        self.b_frun.setEnabled(True)
        self.b_fstop.setEnabled(False)

    def _full_abort(self):
        self.f_timer.stop()
        self.l_timer.stop()
        self.loader = None
        if self.proc.running:
            self.proc.stop()
            self.f_status.setText("stopped")
        self._full_idle()

    def _full_load(self):
        st = self.state
        why = self._ready()
        if why:
            self.f_status.setText(why)
            return
        try:
            chain = reach.Chain(st.robot, st.profile["tip_link"], st.profile["joint_names"])
            seed = st.start_pose()
            self.loader = fullcheck.FullLoader(st.contract_path, chain, st.world_transform(), self.f_stride.value(), seed=seed)
        except (OSError, ValueError, KeyError) as e:
            self.f_status.setText("could not read the report: %s" % e)
            self.f_status.setStyleSheet("color:%s" % RED)
            return
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.result.setText("reading the MoveIt report...")
        self.result.setStyleSheet("")
        self.l_timer.start(20)

    def _full_load_tick(self):
        ld = self.loader
        if ld is None:
            self.l_timer.stop()
            return
        try:
            done = ld.step(0.03)
        except (ValueError, KeyError) as e:
            self.l_timer.stop()
            self.loader = None
            self.f_status.setText("could not read the report: %s" % e)
            self.f_status.setStyleSheet("color:%s" % RED)
            return
        self.progress.setValue(int(100 * ld.progress) if ld.phase == "sample" else 99)
        if not done:
            return
        self.l_timer.stop()
        st = self.state
        st.reach, st.collision = ld.reach, ld.coll
        self.reach_run = ld.reach
        st._notify("reach")
        self.progress.setValue(100)
        self._finish_full(ld)
        self.f_status.setText("report loaded")
        self.f_status.setStyleSheet("")

    def _finish_full(self, ld):
        t = ld.totals()
        txt = ("MoveIt check: %d samples on %d paths. %d have no collision-free IK: %d blocked by an obstacle (reachable without "
               "obstacles), %d not reachable. %d branch jumps, nearest joint limit %.0f deg, peak joint speed %.0f%% of the limit." % (
                   t["samples"], t["paths"], t["moveit_fails"], t["blocked"], t["unreachable"], t["jumps"],
                   np.degrees(t["min_margin"]) if np.isfinite(t["min_margin"]) else float("nan"),
                   100 * t["peak_speed"] if np.isfinite(t["peak_speed"]) else float("nan")))
        if t["first_blocked"]:
            txt += " First blocked: layer %d." % t["first_blocked"]["layer"]
        if t["moveit_fails"] == 0 and t["jumps"] == 0:
            colour, head = GREEN, "OK. "
        elif t["unreachable"]:
            colour, head = RED, ""
        elif t["blocked"]:
            colour, head = COLLISION, ""
        else:
            colour, head = AMBER, ""
        self.result.setText(head + txt)
        self.result.setStyleSheet("color:%s;font-weight:bold" % colour)
        self.table.setHorizontalHeaderLabels(["Layer", "Pts", "Unreach.", "Margin", "Jumps", "Blocked", "Speed"])
        rows = ld.rows()
        self.table.setRowCount(len(rows))
        for row_i, (layer, n, unreach, marg, jumps, blocked, speed) in enumerate(rows):
            vals = [layer, n, unreach, "-" if not np.isfinite(marg) else "%.0f deg" % np.degrees(marg), jumps, blocked,
                    "-" if not np.isfinite(speed) or speed == 0 else "%.0f%%" % (100 * speed)]
            for col_i, val in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(val))
                if col_i == 2 and unreach:
                    it.setForeground(QtGui.QColor(RED))
                if col_i == 5 and blocked:
                    it.setForeground(QtGui.QColor(COLLISION))
                self.table.setItem(row_i, col_i, it)
        self.point.setEnabled(True)
        self.point.blockSignals(True)
        self.point.setRange(0, max(0, ld.reach.total - 1))
        self.point.setValue(0)
        self.point.blockSignals(False)
        self.b_next.setEnabled(bool(self._problems().any()))
        self.point_label.setText("move the slider to put the arm at a sample (blocked samples show the arm without obstacles)")
        self.log("MoveIt check: " + txt)

    def shutdown(self):
        self.f_timer.stop()
        self.l_timer.stop()
        if self.proc.running:
            self.proc.stop()

    # ---- full check command ----
    def _command(self):
        st = self.state
        if st.contract_path is None:
            self.cmd.setPlainText("load and slice a part first")
            return
        opts = self._full_options()
        mv = fullcheck.moveit_commands(st.profile or {}, bool((st.profile or {}).get("gripper_joint")))
        lines = []
        for i, c in enumerate(mv, 1):
            lines += ["# terminal %d: %s" % (i, "simulation with MoveIt (leave it running)" if len(mv) == 1 else
                                              ("the arm and its controllers (leave it running)" if i == 1 else "MoveIt (leave it running)")), c]
        if not mv:
            lines += ["# (no MoveIt launch known for this arm: set moveit_launch in its profile.yaml)"]
        lines += ["# terminal %d: the check" % (len(mv) + 1 if mv else 2), fullcheck.command(**opts)]
        self.cmd.setPlainText("\n".join(lines))
        self.log("saved %s" % opts["bench"])


RUN_TYPES = [("quick", "Quick path: open loop on a fixed table, no MoveIt"),
             ("servo", "Servo run: the arm tracks a sliding table (static case = table held still)"),
             ("moveit", "MoveIt run: planned and checked motion, fixed table"),
             ("manual", "Manual: scene, home and connection only")]


class RunTab(QtWidgets.QWidget):
    """Start and stop the simulation as a managed process and follow it live (needs the GUI in a ROS shell)."""

    def __init__(self, state, view, log):
        super().__init__()
        self.state, self.view, self.log = state, view, log
        self.sim = SimProcess()
        self.link = RosLink()
        self._seen = 0
        self._seen_sph = 0
        self._tick_n = 0
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        g = QtWidgets.QGroupBox("Run type (shows only what that run needs)")
        v = QtWidgets.QVBoxLayout(g)
        self.run_type = QtWidgets.QComboBox()
        for key, text in RUN_TYPES:
            self.run_type.addItem(text, key)
        i = self.run_type.findData(settings.load().get("run_type", "quick"))
        self.run_type.setCurrentIndex(max(0, i))
        v.addWidget(self.run_type)
        self.type_note = QtWidgets.QLabel("")
        self.type_note.setWordWrap(True)
        v.addWidget(self.type_note)
        lay.addWidget(g)
        self._scene_kind = None
        self.qlog = None
        self._axis_idx = max(1, int(settings.load().get("scene_slide", 1)))

        g = QtWidgets.QGroupBox("Simulation (Gazebo)")
        v = QtWidgets.QVBoxLayout(g)
        self.cmd = QtWidgets.QLineEdit(settings.load()["sim_command"])
        self.cmd.setToolTip("Run through bash in this process's environment. Gazebo with the table: "
                            "ros2 launch xarm_gazebo xarm6_beside_table_gazebo.launch.py")
        v.addWidget(QtWidgets.QLabel("Launch command"))
        v.addWidget(self.cmd)
        r = QtWidgets.QHBoxLayout()
        self.b_start = QtWidgets.QPushButton("Start simulation")
        self.b_start.clicked.connect(self._start)
        self.b_stop = QtWidgets.QPushButton("Stop simulation")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._stop)
        r.addWidget(self.b_start)
        r.addWidget(self.b_stop)
        v.addLayout(r)
        self.sim_status = QtWidgets.QLabel("not running")
        v.addWidget(self.sim_status)
        self.logview = QtWidgets.QPlainTextEdit()
        self.logview.setReadOnly(True)
        self.logview.setMaximumBlockCount(1500)
        self.logview.setMinimumHeight(160)
        v.addWidget(self.logview)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Scene for the simulation")
        v = QtWidgets.QVBoxLayout(g)
        v.addWidget(QtWidgets.QLabel("Writes the Setup scene as a Gazebo world (table, floor) and sets the launch command above "
                                     "to start Gazebo with it: arm at the base origin, controllers loaded."))
        self.gravity = QtWidgets.QCheckBox("gravity on (off = the arm cannot sag; first bring-up)")
        v.addWidget(self.gravity)
        self.table_on = QtWidgets.QCheckBox("table in the simulation (off = no table in Gazebo and none in the MoveIt scene)")
        self.table_on.setChecked(True)
        v.addWidget(self.table_on)
        self.slide_on = QtWidgets.QComboBox()
        self.slide_on.addItems(["table fixed", "table slides along its width", "table slides along its length"])
        self.slide_lbl = QtWidgets.QLabel("Sliding table (starts /mocap/tool, /mocap/table and the table slide):")
        v.addWidget(self.slide_lbl)
        v.addWidget(self.slide_on)
        self.slide_on.currentIndexChanged.connect(self._axis_changed)
        self._build_slide_box(v)
        self.contacts_on = QtWidgets.QCheckBox("debug: report arm-table contacts (gz topic -e -t /table/contacts)")
        v.addWidget(self.contacts_on)
        r = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Write scene and use it")
        b.clicked.connect(self._write_scene)
        self.b_home = QtWidgets.QPushButton("Move to home")
        self.b_home.setToolTip("Sends the saved home pose to the arm's trajectory controller")
        self.b_home.clicked.connect(self._move_home)
        r.addWidget(b)
        r.addWidget(self.b_home)
        v.addLayout(r)
        self.scene_label = QtWidgets.QLabel("")
        self.scene_label.setWordWrap(True)
        v.addWidget(self.scene_label)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Print in Gazebo")
        self.print_group = g
        v = QtWidgets.QVBoxLayout(g)
        n = QtWidgets.QLabel("Run with MoveIt plans the contract (Part tab, with its placement and the table of the scene) with "
                             "plan_node against the move_group that the scene launch started, and executes it on the Gazebo arm. "
                             "Where the tip deposits, a sphere appears in Gazebo (visual only). Needs the simulation up (Write scene "
                             "and use it, Start simulation), the arm at home, and the arm with the gripper (tool point link_tcp).")
        n.setWordWrap(True)
        self.moveit_note = n
        v.addWidget(n)
        f = QtWidgets.QFormLayout()
        self.j_first = QtWidgets.QSpinBox()
        self.j_first.setRange(0, 9999)
        self.j_count = QtWidgets.QSpinBox()
        self.j_count.setRange(0, 9999)
        self.j_count.setSpecialValueText("all")
        self.j_count.setValue(1)
        self.j_speed = spin(0, 300, speeds.load()["print_mm_s"], 1, " mm/s", 0)
        self.j_speed.setSpecialValueText("contract")
        self.j_speed.setToolTip("Quick path and servo run (servo: applied at Engage). 'contract' = the contract's median speed. "
                                "Starts from the Setup tab value; changing it here is for this session only")
        self.j_dia = spin(1, 20, 4, 0.5, " mm", 1)
        self.j_space = spin(1, 50, 4, 0.5, " mm", 1)
        f.addRow("First layer", self.j_first)
        f.addRow("Number of layers", self.j_count)
        f.addRow("Sphere diameter", self.j_dia)
        f.addRow("Sphere spacing", self.j_space)
        self.j_tol = spin(2, 60, 25, 1, " mm", 0)
        self.j_tol.setToolTip("A sphere is dropped when the measured tip is within this distance of a planned deposit point. "
                              "The Gazebo joints lag 0.01-0.02 rad, which is 5-15 mm at the tip")
        f.addRow("Tip tolerance", self.j_tol)
        f.addRow("Print speed", self.j_speed)
        self.j_speed_lbl = f.labelForField(self.j_speed)
        v.addLayout(f)
        r = QtWidgets.QHBoxLayout()
        self.b_mrun = QtWidgets.QPushButton("Run with MoveIt")
        self.b_mrun.clicked.connect(self._moveit_run)
        self.b_mstop = QtWidgets.QPushButton("Stop MoveIt run")
        self.b_mstop.setEnabled(False)
        self.b_mstop.clicked.connect(self._moveit_stop)
        b_jclear = QtWidgets.QPushButton("Clear spheres")
        b_jclear.clicked.connect(self._job_clear)
        b_jtest = QtWidgets.QPushButton("Test sphere")
        b_jtest.setToolTip("Drops one big red sphere 15 cm above the part origin, to check that the markers reach Gazebo")
        b_jtest.clicked.connect(self._sphere_test)
        for b in (self.b_mrun, self.b_mstop, b_jclear, b_jtest):
            r.addWidget(b)
        v.addLayout(r)
        self.spheres = QtWidgets.QCheckBox("Drop spheres where the tip deposits (needs the ROS connection)")
        self.spheres.setChecked(True)
        v.addWidget(self.spheres)
        self.show_progress = QtWidgets.QCheckBox("Show the printed section in the 3D view (bright line and a ball at the tool)")
        self.show_progress.setChecked(bool(settings.load().get("show_progress", True)))
        self.show_progress.toggled.connect(lambda b: (settings.save({"show_progress": bool(b)}), self._draw_progress(force=True)))
        v.addWidget(self.show_progress)
        self._prog_seen, self._prog_t = -1, 0.0
        r_sph = QtWidgets.QHBoxLayout()
        self.sph_lbl = QtWidgets.QLabel("Spheres on a sliding table:")
        r_sph.addWidget(self.sph_lbl)
        self.sphere_mode = QtWidgets.QComboBox()
        self.sphere_mode.addItem("ride on the table (kept in the table frame, as in the paper)", "ride")
        self.sphere_mode.addItem("stay where they were dropped (world frame)", "stay")
        self.sphere_mode.setToolTip("Uses /mocap/table. Deposits are detected in the table frame either way. Choose before starting a run: "
                                    "spheres already drawn keep the mode they were dropped with.")
        i = self.sphere_mode.findData(settings.load().get("sphere_mode", "ride"))
        self.sphere_mode.setCurrentIndex(max(0, i))
        self.sphere_mode.currentIndexChanged.connect(lambda _i: settings.save({"sphere_mode": self.sphere_mode.currentData()}))
        r_sph.addWidget(self.sphere_mode, 1)
        v.addLayout(r_sph)
        self.ghost_cb = QtWidgets.QCheckBox("Also drop single-colour ghost spheres that stay in the world frame (to see how far the table moved)")
        self.ghost_cb.setToolTip("Only with \"ride on the table\" and a sliding table. Each deposit also leaves a translucent grey sphere at the "
                                 "tip's world position, which does not move with the table. Compare them with the coloured spheres that ride on "
                                 "the part. Choose before starting a run.")
        self.ghost_cb.setChecked(bool(settings.load().get("sphere_ghosts", True)))
        self.ghost_cb.toggled.connect(lambda b: settings.save({"sphere_ghosts": bool(b)}))
        v.addWidget(self.ghost_cb)
        r_gh = QtWidgets.QHBoxLayout()
        self.ghost_lbl = QtWidgets.QLabel("Ghost colour:")
        self.ghost_colour = QtWidgets.QComboBox()
        for name, rgb in GHOST_COLOURS:
            self.ghost_colour.addItem(name, rgb)
        self.ghost_colour.setCurrentIndex(max(0, self.ghost_colour.findText(settings.load().get("ghost_colour", GHOST_COLOURS[0][0]))))
        self.ghost_colour.currentTextChanged.connect(lambda t: settings.save({"ghost_colour": t}))
        self.ghost_alpha_lbl = QtWidgets.QLabel("opacity:")
        self.ghost_alpha = QtWidgets.QDoubleSpinBox()
        self.ghost_alpha.setRange(0.1, 1.0)
        self.ghost_alpha.setSingleStep(0.1)
        self.ghost_alpha.setDecimals(2)
        self.ghost_alpha.setValue(float(settings.load().get("ghost_alpha", GHOST_ALPHA)))
        self.ghost_alpha.setToolTip("1.0 = solid, 0.1 = almost invisible. Applies to the next run (spheres already drawn keep their look).")
        self.ghost_alpha.valueChanged.connect(lambda x: settings.save({"ghost_alpha": float(x)}))
        for w in (self.ghost_lbl, self.ghost_colour, self.ghost_alpha_lbl, self.ghost_alpha):
            r_gh.addWidget(w)
        r_gh.addStretch(1)
        v.addLayout(r_gh)
        self.ghost_cb.toggled.connect(lambda b: [w.setEnabled(b) for w in (self.ghost_colour, self.ghost_alpha)])
        self.ghost_colour.setEnabled(self.ghost_cb.isChecked())
        self.ghost_alpha.setEnabled(self.ghost_cb.isChecked())
        self.plan_status = QtWidgets.QLabel("")
        self.plan_status.setWordWrap(True)
        v.addWidget(self.plan_status)
        r = QtWidgets.QHBoxLayout()
        self.quick_lbl = QtWidgets.QLabel("Quick path (no MoveIt, no collision check):")
        r.addWidget(self.quick_lbl)
        self.b_jcompute = QtWidgets.QPushButton("Compute")
        self.b_jcompute.clicked.connect(self._job_compute)
        self.b_jrun = QtWidgets.QPushButton("Run")
        self.b_jrun.setEnabled(False)
        self.b_jrun.clicked.connect(self._job_run)
        b_jstop = QtWidgets.QPushButton("Stop")
        self.b_jstop = b_jstop
        b_jstop.clicked.connect(lambda: self.link.cancel_path())
        for b in (self.b_jcompute, self.b_jrun, b_jstop):
            r.addWidget(b)
        v.addLayout(r)
        self.job_bar = QtWidgets.QProgressBar()
        self.job_bar.setRange(0, 100)
        v.addWidget(self.job_bar)
        self.job_label = QtWidgets.QLabel("")
        self.job_label.setWordWrap(True)
        v.addWidget(self.job_label)
        lay.addWidget(g)
        self._builder, self._job, self._job_q0 = None, None, None
        self._job_running, self.tracker = False, None
        self.plan = SimProcess()
        self.markers = gzmarkers.GzMarkers()
        self.ghosts = gzmarkers.GzMarkers(ns="print_ghost", alpha=self.ghost_alpha.value())

        g = QtWidgets.QGroupBox("Record the run")
        self.rec_box = g
        v = QtWidgets.QVBoxLayout(g)
        v.addWidget(self.rec_on)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(self.rec_name, 1)
        rr.addWidget(self.rec_save)
        v.addLayout(rr)
        v.addWidget(self.rec_label)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Connection to ROS")
        v = QtWidgets.QVBoxLayout(g)
        self.ros_label = QtWidgets.QLabel("")
        self.ros_label.setWordWrap(True)
        v.addWidget(self.ros_label)
        self.follow = QtWidgets.QCheckBox("Follow the simulation (the arm in the view moves with /joint_states)")
        self.follow.toggled.connect(self._follow)
        v.addWidget(self.follow)
        self.link_status = QtWidgets.QLabel("")
        self.link_status.setWordWrap(True)
        v.addWidget(self.link_status)
        self.found = QtWidgets.QLabel("")
        self.found.setWordWrap(True)
        v.addWidget(self.found)
        lay.addWidget(g)
        lay.addStretch(1)

        ok = ros_available()
        self.follow.setEnabled(ok)
        self.ros_label.setText("ROS is available in this Python." if ok else
                               "ROS is not available in this Python: start the GUI from a ROS shell (see the install "
                               "steps for the ROS environment). The simulation can still be started from here.")
        self.ros_label.setStyleSheet("color:%s" % (GREEN if ok else AMBER))
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(100)
        self.run_type.currentIndexChanged.connect(self._type_changed)
        self._apply_run_type()

    # ---- run type ----
    def _type_changed(self, _i=None):
        settings.save({"run_type": self.run_type.currentData()})
        self._apply_run_type()

    def _axis_changed(self, i):
        if self.run_type.currentData() == "servo" and i > 0:
            self._axis_idx = int(i)
            settings.save({"scene_slide": int(i)})

    def _apply_run_type(self):
        """Show only what the chosen run type needs, and set the scene options (table, servo) from it. The widgets stay as the state."""
        rt = self.run_type.currentData()
        for w in (self.slide_lbl, self.slide_on, self.slide_box, self.servo_box, self.sph_lbl, self.sphere_mode, self.ghost_cb, self.ghost_lbl, self.ghost_colour, self.ghost_alpha_lbl, self.ghost_alpha):
            w.setVisible(rt == "servo")
        for w in (self.quick_lbl, self.b_jcompute, self.b_jrun, self.b_jstop, self.job_bar, self.job_label):
            w.setVisible(rt == "quick")
        for w in (self.j_speed, self.j_speed_lbl):
            w.setVisible(rt in ("quick", "servo"))
        for w in (self.b_mrun, self.b_mstop, self.moveit_note):
            w.setVisible(rt == "moveit")
        self.print_group.setVisible(rt != "manual")
        self.rec_box.setVisible(rt in ("quick", "servo"))
        self.slide_on.blockSignals(True)
        self.slide_on.setCurrentIndex(self._axis_idx if rt == "servo" else 0)
        self.slide_on.blockSignals(False)
        self.servo_on.setChecked(rt == "servo")
        self._update_type_note()

    def _scene_kind_now(self):
        return "sliding table + servo" if self.run_type.currentData() == "servo" else "fixed table"

    def _update_type_note(self):
        rt = self.run_type.currentData()
        melfa = self.state.profile is not None and fullcheck._is_melfa_rv4frl(self.state.profile)
        text = {"quick": "Quick path: fixed table, the arm follows the computed job open loop (no collision check). Compute, then Run.",
                "servo": "Servo run: write the scene (sliding table + servo), start the simulation, Start the table (or leave it still for the "
                         "static case), then Engage. Spheres, layers and Record work as below.",
                "moveit": "MoveIt run: plans the contract with plan_node and executes it. Fixed table." +
                          ("  Not available for the MELFA yet (its MoveIt files are not ported to Jazzy): use Quick path or Servo run." if melfa else ""),
                "manual": "Manual: scene, simulation, Move to home and the ROS connection only."}[rt]
        running = self.b_stop.isEnabled()
        if running and self._scene_kind is not None and self._scene_kind != self._scene_kind_now():
            text += "  The running simulation was written for a %s: write the scene again and restart it for this run type." % self._scene_kind
        self.type_note.setText(text)

    # ---- scene and home pose ----
    def _write_scene(self):
        st = self.state
        self._apply_run_type()
        if st.profile is None:
            self.scene_label.setText("choose an arm in Setup first")
            return
        home = dict(zip(st.profile["joint_names"], st.profile["home"]))
        d = simscene.write_scene(st.bench, st.profile, home, gravity=self.gravity.isChecked(),
                                 table=self.table_on.isChecked(), contacts=self.contacts_on.isChecked(),
                                 slide=(None, "width", "length")[self.slide_on.currentIndex()])
        self.cmd.setText(simscene.launch_command(d, st.profile, slide=self.slide_on.currentIndex() > 0,
                                                       servo=self.servo_on.isChecked(), servo_ff=self.servo_ff.isChecked(),
                                                       servo_z=self.servo_z.value() / 1000.0,
                                                       servo_path=(st.contract_path, self.j_first.value(), self.j_count.value())
                                                       if self.servo_follow.isChecked() and st.contract_path else None))
        warn = ""
        if self.servo_on.isChecked() and self.slide_on.currentIndex() == 0:
            warn = ("  WARNING: the servo is ticked but the table is fixed, so the servo, mocap and table nodes will NOT start. Choose "
                    "'table slides ...' above and press this button again.")
        self.log("scene: table %s, servo %s%s" % (("fixed", "slides along its width", "slides along its length")[self.slide_on.currentIndex()],
                                                   "on" if self.servo_on.isChecked() else "off", warn))
        b = st.bench
        self.scene_label.setText("written to %s: table %.0f x %.0f x %.0f mm at x %.0f y %.0f mm, yaw %.0f deg; arm at the "
                                 "origin; the arm moves to the SAVED home (%s deg) once its controller is up. Needs print_sim built (colcon) and the "
                                 "xArm arm profile." % (
                                     d, b.table_length * 1000, b.table_width * 1000, b.table_height * 1000,
                                     b.table_x * 1000, b.table_y * 1000, b.table_yaw_deg,
                                     ", ".join("%.0f" % np.degrees(v) for v in home.values())) + warn)
        self.log("sim scene written to %s" % d)
        self._scene_kind = self._scene_kind_now()
        self._update_type_note()

    # ---- sliding table controls ----
    def _build_slide_box(self, v):
        g = QtWidgets.QGroupBox("Slide the table (needs the simulation running with a sliding table)")
        self.slide_box = g
        f = QtWidgets.QGridLayout(g)
        self.sl_kind = QtWidgets.QComboBox()
        self.sl_kind.addItems(["sine", "ramp"])
        self.sl_amp = QtWidgets.QDoubleSpinBox()
        self.sl_amp.setRange(1, 200)
        self.sl_amp.setValue(100)
        self.sl_amp.setSuffix(" mm")
        self.sl_period = QtWidgets.QDoubleSpinBox()
        self.sl_period.setRange(1, 120)
        self.sl_period.setValue(12)
        self.sl_period.setSuffix(" s (sine)")
        self.sl_speed = QtWidgets.QDoubleSpinBox()
        self.sl_speed.setRange(1, 200)
        self.sl_speed.setValue(20)
        self.sl_speed.setSuffix(" mm/s (ramp)")
        self.sl_go = QtWidgets.QPushButton("Start")
        self.sl_go.setCheckable(True)
        self.sl_go.toggled.connect(self._slide_toggle)
        self.sl_jog = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_jog.setRange(-2000, 2000)                      # 0.1 mm steps
        self.sl_jog_mm = QtWidgets.QDoubleSpinBox()            # the same value, typed
        self.sl_jog_mm.setRange(-200, 200)
        self.sl_jog_mm.setDecimals(1)
        self.sl_jog_mm.setSingleStep(1)
        self.sl_jog_mm.setSuffix(" mm")
        self.sl_jog.valueChanged.connect(lambda v: self._jog_changed(v / 10.0, from_slider=True))
        self.sl_jog_mm.valueChanged.connect(lambda mm: self._jog_changed(mm, from_slider=False))
        self.sl_zero = QtWidgets.QPushButton("Centre")
        self.sl_zero.clicked.connect(lambda: self.sl_jog_mm.setValue(0))
        self.sl_label = QtWidgets.QLabel("")
        for i, w in enumerate((self.sl_kind, self.sl_amp, self.sl_period, self.sl_speed, self.sl_go)):
            f.addWidget(w, 0, i)
        f.addWidget(QtWidgets.QLabel("Jog:"), 1, 0)
        f.addWidget(self.sl_jog, 1, 1, 1, 2)
        f.addWidget(self.sl_jog_mm, 1, 3)
        f.addWidget(self.sl_zero, 1, 4)
        f.addWidget(self.sl_label, 2, 0, 1, 5)
        v.addWidget(g)
        h = QtWidgets.QGroupBox("Servo run: the arm tracks the sliding table")
        self.servo_box = h
        hf = QtWidgets.QGridLayout(h)
        self.servo_on = QtWidgets.QCheckBox("start the servo node with the simulation (idle until Engage)")
        self.servo_follow = QtWidgets.QCheckBox("follow the print path of the loaded contract (layers from the Job section) instead of one point")
        self.servo_ff = QtWidgets.QCheckBox("feedforward")
        self.servo_ff.setChecked(True)
        self.servo_z = QtWidgets.QDoubleSpinBox()
        self.servo_z.setRange(0, 300)
        self.servo_z.setValue(30)
        self.servo_z.setSuffix(" mm above the table")
        _cfg = settings.load()
        self.servo_follow.setChecked(bool(_cfg.get("servo_follow", False)))
        self.servo_ff.setChecked(bool(_cfg.get("servo_ff", True)))
        self.servo_z.setValue(float(_cfg.get("servo_z", 30)))
        self.servo_follow.toggled.connect(lambda b: settings.save({"servo_follow": bool(b)}))
        self.servo_ff.toggled.connect(lambda b: settings.save({"servo_ff": bool(b)}))
        self.servo_z.valueChanged.connect(lambda x: settings.save({"servo_z": float(x)}))
        self.servo_lat = QtWidgets.QDoubleSpinBox()
        self.servo_lat.setRange(0, 500)
        self.servo_lat.setDecimals(0)
        self.servo_lat.setSuffix(" ms")
        self.servo_lat.setValue(float(_cfg.get("servo_lat_ms", 0)))
        self.servo_lat.setToolTip("Delay of the simulated mocap (/mocap/tool and /mocap/table), applied live to mocap_sim and again at Engage. "
                                  "0 = ideal. Match your real system's latency.")
        self.servo_hop = QtWidgets.QCheckBox("hop between layers (lift when the next layer starts right above; off = straight up)")
        self.servo_hop.setChecked(bool(_cfg.get("servo_hop", False)))
        self.servo_hop.setToolTip("Applied at Engage (the path is built then). Paths within a layer keep their lift either way.")
        self.servo_hop.toggled.connect(lambda b: settings.save({"servo_hop": bool(b)}))
        self._lat_timer = QtCore.QTimer(self)
        self._lat_timer.setSingleShot(True)
        self._lat_timer.timeout.connect(self._apply_latency)
        self.servo_lat.valueChanged.connect(lambda x: (settings.save({"servo_lat_ms": float(x)}), self._lat_timer.start(700)))
        _sp = speeds.load()
        self.sv_travel = spin(1, 300, _sp["travel_mm_s"], 5, " mm/s", 0)
        self.sv_travel.setToolTip("Moves between paths. Applied at Engage")
        self.sv_vmax = spin(10, 500, _sp["vmax_mm_s"], 10, " mm/s", 0)
        self.sv_vmax.setToolTip("Cap on the commanded tool speed; applied live")
        self.sv_jvmax = spin(0.1, 3.0, _sp["joint_vmax"], 0.1, " rad/s", 1)
        self.sv_jvmax.setToolTip("Cap on every joint; applied live")
        self.sv_gain = spin(0.5, 20, _sp["gain"], 0.5, " 1/s", 1)
        self.sv_gain.setToolTip("Gain on the position error; applied live")
        self.jp_on = QtWidgets.QCheckBox("Jog program: table position by layer (layer:mm, from that layer on)")
        self.jp_on.setChecked(bool(_cfg.get("jp_on", False)))
        self.jp_text = QtWidgets.QLineEdit(str(_cfg.get("jp_text", "3:10, 6:0, 10:-10")))
        self.jp_text.setToolTip("Contract layer numbers (the layer column of the servo log), each with the table jog in mm from that layer on, "
                                "e.g. 3:10, 6:0, 10:-10. Add @ for how fast: 3:10@5 (5 mm/s) or 3:10@2s (in 2 s); without it the table moves at the speed of the "
                                "'mm/s (ramp)' box above. It moves while the servo runs. "
                                "Before the first listed layer the table stays where it is. The table must be sliding (Servo run).")
        self.jp_preset = QtWidgets.QComboBox()
        self.jp_preset.addItem("Preset from the paper...", None)
        for key, label in slidectl.PRESETS:
            self.jp_preset.addItem(label, key)
        self.jp_preset.setToolTip("Fills the program for the layers selected in the Job section (First layer, Number of layers). "
                                  "The paper does not say where the continuous motion turns around; it is put at the third layer.")
        self.jp_preset.activated.connect(self._jp_use_preset)
        self.jp_label = QtWidgets.QLabel("")
        self.jp_label.setWordWrap(True)
        self._jp_last = None
        self.jp_on.toggled.connect(lambda b: (settings.save({"jp_on": bool(b)}), self._jp_check()))
        self.jp_text.textChanged.connect(lambda t: (settings.save({"jp_text": t}), self._jp_check()))
        self.sv_reset = QtWidgets.QPushButton("Reset speeds to Setup")
        self.sv_reset.clicked.connect(lambda: self.set_speed_defaults(speeds.load()))
        for w in (self.sv_vmax, self.sv_jvmax, self.sv_gain):
            w.valueChanged.connect(lambda _x: self._lat_timer.start(700))
        self.servo_engage = QtWidgets.QPushButton("Engage")
        self.servo_release = QtWidgets.QPushButton("Release")
        self.servo_engage.clicked.connect(lambda: self._servo_call(True))
        self.servo_release.clicked.connect(lambda: self._servo_call(False))
        self.servo_ff.toggled.connect(self._servo_ff_live)
        self.servo_label = QtWidgets.QLabel("Write the scene, start the simulation, Start the table (or leave it still for the static case), then Engage."
                                            "")
        self.servo_label.setWordWrap(True)
        self.servo_on.setVisible(False)          # derived from the run type (servo run = on)
        hf.addWidget(self.servo_follow, 4, 0, 1, 3)
        hf.addWidget(QtWidgets.QLabel("Mocap latency"), 5, 0)
        hf.addWidget(self.servo_lat, 5, 1, 1, 2)
        hf.addWidget(self.servo_hop, 6, 0, 1, 3)
        for i, (label, w) in enumerate((("Travel speed", self.sv_travel), ("Tool speed limit", self.sv_vmax),
                                        ("Joint speed limit", self.sv_jvmax), ("Gain", self.sv_gain))):
            hf.addWidget(QtWidgets.QLabel(label), 7 + i, 0)
            hf.addWidget(w, 7 + i, 1, 1, 2)
        hf.addWidget(self.sv_reset, 11, 0, 1, 3)
        hf.addWidget(self.jp_on, 12, 0, 1, 3)
        hf.addWidget(self.jp_text, 13, 0, 1, 3)
        hf.addWidget(self.jp_preset, 14, 0, 1, 3)
        hf.addWidget(self.jp_label, 15, 0, 1, 3)
        self._jp_check()
        hf.addWidget(self.servo_ff, 1, 0)
        hf.addWidget(self.servo_z, 1, 1, 1, 2)
        hf.addWidget(self.servo_engage, 2, 0)
        hf.addWidget(self.servo_release, 2, 1)
        hf.addWidget(self.servo_label, 3, 0, 1, 3)
        self.rec_on = QtWidgets.QCheckBox("Record the run and save the results when it finishes")
        self.rec_on.setChecked(True)
        self.rec_on.setToolTip("Saved to data/runs/<time>_<name>/: servo_log.csv, run.json (settings, RMS and max error) and run.png (the figure). "
                               "Servo run: saves when the path finishes, on Release, or on a fault (hold-one-point: Save now). "
                               "Quick path: saves when the run ends; the error is the commanded joint trajectory against /joint_states, both through "
                               "forward kinematics to the tool point (open loop, so no tool measurement).")
        self.rec_name = QtWidgets.QLineEdit()
        self.rec_name.setPlaceholderText("run name, e.g. ff_on (optional)")
        self.rec_save = QtWidgets.QPushButton("Save now")
        self.rec_save.clicked.connect(lambda: self._rec_finish("saved by hand"))
        self.rec_label = QtWidgets.QLabel("")
        self.rec_label.setWordWrap(True)
        self.recorder = runrec.RunRecorder()
        self.rec_timer = QtCore.QTimer(self)
        self.rec_timer.timeout.connect(self._rec_poll)
        self.rec_timer.start(500)
        v.addWidget(h)
        self.ros_proc = None
        self.ros_poll = QtCore.QTimer(self)
        self.ros_poll.timeout.connect(self._ros_poll)
        self.slide = None
        self.sl_timer = QtCore.QTimer(self)
        self.sl_timer.timeout.connect(self._slide_tick)

    def _ros_run(self, command):
        """Run a ros2 command in the background and show its output in the servo label when it ends."""
        import subprocess
        if self.ros_proc is not None and self.ros_proc.poll() is None:
            self.servo_label.setText("the previous command is still running")
            return
        self.ros_proc = subprocess.Popen(["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.ros_t0 = __import__("time").monotonic()
        self.ros_poll.start(200)

    def _ros_poll(self):
        import time
        p = self.ros_proc
        if p is None:
            self.ros_poll.stop()
            return
        if p.poll() is None and time.monotonic() - self.ros_t0 < 25:
            return
        self.ros_poll.stop()
        if p.poll() is None:
            p.kill()
        out = (p.stdout.read() or "").strip().splitlines()
        keep = [l for l in out if "ROS_LOCALHOST_ONLY" not in l and "automatic_discovery_range" not in l]
        self.servo_label.setText(" ".join(keep[-3:]) or "no answer: is the simulation up and the servo node started?")

    def _rec_meta(self):
        st = self.state
        return {"feedforward": self.servo_ff.isChecked(), "slide": ("fixed", "width", "length")[self.slide_on.currentIndex()],
                "sphere_mode": self.sphere_mode.currentData(), "path_mode": bool(self.servo_follow.isChecked() and st.contract_path),
                "layers": [self.j_first.value(), self.j_count.value()], "standoff_mm": self.servo_z.value(),
                "mocap_latency_ms": self.servo_lat.value(), "layer_hop": self.servo_hop.isChecked(),
                "speeds": self.speed_values(),
                "jog_program": self.jp_text.text() if self.jp_on.isChecked() else ""}

    def _quick_stop_log(self):
        if self.qlog is not None:
            self.qlog.active = False
        self.link.on_joints = None

    def _quick_finish(self, reason):
        ql = self.qlog
        if ql is None or not ql.active:
            return
        self._quick_stop_log()
        st, job = self.state, self._job
        t0 = self.link.path_t0
        if t0 is None or not ql.samples:
            self.rec_label.setText("no quick path samples were recorded (the controller did not report a start time or /joint_states was silent)")
            return
        tip = st.profile["tip_link"]
        c, _ = st.bench.box_pose_world()
        table = [float(c[0]), float(c[1]), float(st.bench.top_z)]
        lines = ql.lines(t0, lambda q: st.robot.fk({**st.q, **q})[tip][:3, 3], table)
        if len(lines) < 3:
            self.rec_label.setText("no samples inside the run window: nothing saved")
            return
        meta = {"run_type": "quick", "open_loop": True, "slide": "fixed", "layers": [self.j_first.value(), self.j_count.value()],
                "speed_mm_s": round(job.v_max * 1000, 1), "points": len(job.t), "duration_s": round(job.duration, 1),
                "error": "FK(commanded joints) - FK(measured joints), tool point; IK residual not included"}
        folder = runrec.save_run(os.path.join(paths.WORKSPACE, "data", "runs"), lines, self.rec_name.text(), reason, meta)
        err = runrec.LAST_PLOT_ERROR[0]
        self.rec_label.setText("Saved (%s): %s%s" % (reason, folder, "" if not err else "  (no figure: %s)" % err))

    def _rec_finish(self, reason):
        if self.qlog is not None and self.qlog.active:
            self._quick_finish(reason)
            return
        if not self.recorder.active:
            self.rec_label.setText("nothing is being recorded (engage the servo with recording ticked)")
            return
        out = os.path.join(paths.WORKSPACE, "data", "runs")
        folder = self.recorder.finish(out, self.rec_name.text(), reason)
        self.rec_label.setText(("Saved (%s): %s%s" % (reason, folder, "" if not self.recorder.last_plot_error else "  (no figure: %s)" % self.recorder.last_plot_error)) if folder else "no rows were logged, nothing saved (is the servo log being written?)")

    def _rec_poll(self):
        if not self.recorder.active:
            return
        s = (self.link.servo_state or "").split(" ")[0]
        if s == "DONE":
            self._rec_finish("path finished")
        elif s == "FAULT":
            self._rec_finish("fault")
        else:
            self.rec_label.setText("Recording... servo state: %s" % (self.link.servo_state or "unknown"))

    def _jp_use_preset(self, _i=None):
        key = self.jp_preset.currentData()
        c = self.state.contract
        if key is None or c is None:
            if key is not None:
                self.jp_label.setText("jog program: load a contract first (Part tab), the preset is placed on its layers")
            return
        layers = list(c.layers())[self.j_first.value():]
        if self.j_count.value() > 0:
            layers = layers[:self.j_count.value()]
        if not layers:
            return
        self.jp_text.setText(slidectl.preset_text(key, layers))
        self.jp_on.setChecked(True)
        self.jp_preset.setCurrentIndex(0)

    def _jp_program(self):
        """The parsed jog program, [] when it is off or empty; raises ValueError for bad text."""
        return slidectl.parse_program(self.jp_text.text()) if self.jp_on.isChecked() else []

    def _jp_check(self):
        try:
            prog = self._jp_program()
        except ValueError as e:
            self.jp_label.setText("jog program: %s" % e)
            self.jp_label.setStyleSheet("color:%s" % AMBER)
            return None
        self.jp_label.setStyleSheet("")
        def how(st):
            return " in %g s" % st.time if st.time else (" at %g mm/s" % st.speed if st.speed else "")
        self.jp_label.setText(("jog program: " + "; ".join("layer %d: %+g mm%s" % (st.layer, st.mm, how(st)) for st in prog)) if prog else "")
        return prog

    def _jog_program_tick(self):
        """While the servo runs its path, ramp the table to the jog the program asks for the current layer (changes only)."""
        if self.run_type.currentData() != "servo" or not self.jp_on.isChecked():
            return
        if not (self.link.servo_state or "").startswith("RUN") or self.link.servo_layer is None or self.link.servo_layer < 0:
            return
        prog = self._jp_check()
        step = slidectl.program_target(prog, self.link.servo_layer) if prog else None
        if step is None or step == self._jp_last:
            return
        d = self._slide_driver()
        if d is None:
            return
        self._jp_last = step
        self.sl_go.blockSignals(True)
        self.sl_go.setChecked(False)
        self.sl_go.setText("Start")
        self.sl_go.blockSignals(False)
        speed = slidectl.step_speed(step, d.jog * 1000.0, self.sl_speed.value())
        d.goto(step.mm / 1000.0, speed / 1000.0)
        self.log("jog program: layer %d, table to %+g mm at %.1f mm/s" % (self.link.servo_layer, step.mm, speed))

    def _latency_cmd(self):
        return "ros2 param set /mocap_sim latency %g" % (self.servo_lat.value() / 1000.0)

    def speed_values(self):
        return {"print_mm_s": self.j_speed.value(), "travel_mm_s": self.sv_travel.value(), "vmax_mm_s": self.sv_vmax.value(),
                "joint_vmax": self.sv_jvmax.value(), "gain": self.sv_gain.value()}

    def set_speed_defaults(self, v):
        """The Setup tab's speeds (or the reset button) become the Run tab's values."""
        for w, k in ((self.j_speed, "print_mm_s"), (self.sv_travel, "travel_mm_s"), (self.sv_vmax, "vmax_mm_s"),
                     (self.sv_jvmax, "joint_vmax"), (self.sv_gain, "gain")):
            w.blockSignals(True)
            w.setValue(float(v[k]))
            w.blockSignals(False)
        self._lat_timer.start(700)

    def _servo_load_cmd(self, live_only=False):
        params = speeds.servo_params(self.speed_values(), live_only, None if live_only else self.servo_hop.isChecked())
        return "ros2 param load /servo %s" % speeds.param_file(params)

    def _apply_latency(self):
        """Latency and the live speed limits, a moment after they were edited (servo run only)."""
        if self.run_type.currentData() == "servo":
            self._ros_run("%s && %s" % (self._latency_cmd(), self._servo_load_cmd(live_only=True)))

    def _servo_call(self, on):
        st = self.state
        if on:
            self._jp_last = None                                      # the program starts again from its first layer
        if on and self.rec_on.isChecked():
            if self.link.started or self.link.start():
                self.recorder.begin(self._rec_meta())
                self.rec_label.setText("Recording...")
            else:
                self.rec_label.setText("not recording: no ROS connection for the GUI (%s)" % self.link.error)
        elif not on and self.recorder.active:
            self.servo_label.setText("releasing... saving the recording")
            QtCore.QTimer.singleShot(1200, lambda: self._rec_finish("released"))   # let the servo flush its log first
        if on and self.servo_follow.isChecked() and st.contract is not None and self.spheres.isChecked():
            # path mode: new spheres for this run, on the same layers the servo was started with (Job section)
            if self.link.started or self.link.start():
                self._new_tracker()
            else:
                self.log("no ROS connection for the GUI: no spheres (%s)" % self.link.error)
        call = 'ros2 service call /servo/enable std_srvs/srv/SetBool "{data: %s}"' % ("true" if on else "false")
        self._ros_run(" && ".join([self._latency_cmd(), self._servo_load_cmd(), call]) if on else call)       # settings first, then engage

    def _servo_ff_live(self, on):
        self._ros_run("ros2 param set /servo feedforward %s" % ("true" if on else "false"))

    def _slide_driver(self):
        if self.slide is None:
            self.slide = slidectl.SlideDriver(topic=simscene.SLIDE_TOPIC, limit=simscene.SLIDE_TRAVEL)
            if self.slide.ok:
                self.sl_timer.start(20)
        if not self.slide.ok:
            self.sl_label.setText(self.slide.error + ". Slide it from a terminal instead: gz topic -t %s -m gz.msgs.Double "
                                  "-p 'data: 0.1'" % simscene.SLIDE_TOPIC)
            return None
        return self.slide

    def _slide_toggle(self, on):
        d = self._slide_driver()
        if d is None:
            self.sl_go.blockSignals(True)
            self.sl_go.setChecked(False)
            self.sl_go.blockSignals(False)
            return
        if on:
            import time
            d.start(time.monotonic(), self.sl_kind.currentText(), self.sl_amp.value() / 1000.0, self.sl_period.value(),
                    self.sl_speed.value() / 1000.0)
        else:
            d.stop()
            self._set_jog_widgets(d.jog * 1000)
        self.sl_go.setText("Stop" if on else "Start")

    def _set_jog_widgets(self, mm):
        for w, v in ((self.sl_jog, int(round(mm * 10))), (self.sl_jog_mm, round(mm, 1))):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    def _jog_changed(self, mm, from_slider):
        """Slider and typed value show the same jog; either one moves the table."""
        self._set_jog_widgets(mm)
        self._slide_jog(mm)

    def _slide_jog(self, mm):
        d = self._slide_driver()
        if d is None:
            return
        self.sl_go.blockSignals(True)
        self.sl_go.setChecked(False)
        self.sl_go.setText("Start")
        self.sl_go.blockSignals(False)
        d.set_jog(mm / 1000.0)

    def _slide_tick(self):
        import time
        v = self.slide.tick(time.monotonic()) if self.slide is not None else None
        if v is not None:
            self.sl_label.setText("commanded %+.1f mm" % (v * 1000))

    def _move_home(self):
        st = self.state
        if not self.link.started and not self.link.start():
            self.scene_label.setText("ROS connection failed: %s" % self.link.error)
            return
        action = self.link.arm_action()
        if st.profile is None or action is None:
            self.scene_label.setText("no arm trajectory action server found yet (is the simulation up and are the "
                                     "controllers loaded?)")
            return
        home = dict(zip(st.profile["joint_names"], st.profile["home"]))
        cur, _ = self.link.joints.snapshot()
        dur = simscene.trajectory_duration(cur, home)
        if self.link.move_to(action, home, dur):
            note = ""
            g, gact = st.profile.get("gripper_joint"), self.link.gripper_action()
            if g and gact and self.link.move_to(gact, {g: float(st.profile["gripper_closed"])}, 2.0, track=False):
                note = ", gripper to %.2f" % st.profile["gripper_closed"]
            self.scene_label.setText("moving to home on %s (%.1f s)%s" % (action, dur, note))
            self._moving = True

    # ---- print in Gazebo: MoveIt run, spheres, quick path ----
    def _new_tracker(self):
        st = self.state
        self.markers.stop()
        self.markers = gzmarkers.GzMarkers(diameter=self.j_dia.value() / 1000.0)
        self.ghosts.stop()
        self.ghosts = gzmarkers.GzMarkers(diameter=self.j_dia.value() / 1000.0, ns="print_ghost", alpha=self.ghost_alpha.value())
        if self.markers.available:
            self.markers.clear()
            self.ghosts.clear()
        else:
            self.log("gz command not found: no spheres will be shown")
        self.tracker = deposit.DepositTracker(st.contract, st.world_transform(), self.j_first.value(), self.j_count.value(),
                                              spacing=self.j_space.value() / 1000.0, tol=self.j_tol.value() / 1000.0)
        self._draw_progress(force=True)

    def _moveit_run(self):
        st = self.state
        if st.contract is None or st.contract_path is None or st.profile is None:
            self.plan_status.setText("needs an arm (Setup) and a contract (Part tab)")
            return
        if st.profile["tip_link"] != "link_tcp":
            self.plan_status.setText("the planning profile uses link_tcp (the gripper): choose the arm with the gripper in Setup, "
                                     "write the scene again and restart the simulation with it")
            return
        if self.plan.running:
            return
        if not self.link.started and not self.link.start():
            self.plan_status.setText("ROS connection failed: %s" % self.link.error)
            return
        self._write_scene()
        d = simscene.DEFAULT_DIR
        cmd = simscene.plan_command(d, st.contract_path, self.j_first.value(), self.j_count.value())
        self._new_tracker()
        try:
            self.plan.start(cmd, cwd=paths.WORKSPACE)
        except Exception as e:  # noqa: BLE001
            self.plan_status.setText("could not start: %s" % e)
            return
        self.log("MoveIt run started: %s" % cmd)
        self.b_mrun.setEnabled(False)
        self.b_mstop.setEnabled(True)

    def _moveit_stop(self):
        self.plan_status.setText("stopping...")
        QtWidgets.QApplication.processEvents()
        self.plan.stop()
        self.log("MoveIt run stopped")

    def _sphere_test(self):
        T = self.state.world_transform()
        pos = (T[:3, 3] + [0, 0, 0.15]) if T is not None else (0.5, 0.0, 0.25)
        m = gzmarkers.GzMarkers()
        ok1, msg1 = m.test(pos)                                   # red, /marker
        ok2, msg2 = m.test_array(pos + np.array([0.0, 0.08, 0.0]))   # blue, /marker_array (what the print uses)
        self.plan_status.setText("red sphere (/marker) %s; blue sphere 8 cm to its side (/marker_array, used by the print) %s. "
                                 "Both are 15 cm above the part origin %s" % (
                                     "sent" if ok1 else "FAILED: %s" % msg1, "sent" if ok2 else "FAILED: %s" % msg2,
                                     np.round(pos, 3).tolist()))
        self.plan_status.setStyleSheet("color:%s" % (GREEN if ok1 and ok2 else RED))

    def _job_clear(self):
        if self.markers.available:
            self.markers.clear()
            self.ghosts.clear()
        if self.tracker is not None:
            self.tracker.reset()
        self._draw_progress(force=True)
        self.plan_status.setText("spheres cleared")

    def _table_shift(self):
        """How far the sliding table is from its rest place (world frame, m), or None when the table is fixed or /mocap/table is silent."""
        st = self.state
        if self.slide_on.currentIndex() == 0:
            return None
        pos = self.link.mocap_fresh("table")
        if pos is None:
            return None
        c, _ = st.bench.box_pose_world()
        rest = np.array([c[0], c[1], st.bench.top_z])       # centre of the table top at rest = the mocap table frame origin
        return np.array(pos) - rest

    def _sphere_poll(self, vals):
        tr, st = self.tracker, self.state
        if tr is None or not self.spheres.isChecked() or st.robot is None or not vals:
            return
        shift = self._table_shift()
        tool = self.link.mocap_fresh("tool") if shift is not None else None
        if tool is not None:                                  # the point the servo tracks, as the mocap sees it
            tip = np.array(tool)
        else:
            T = st.robot.fk({**st.q, **vals}).get(st.profile["tip_link"])
            if T is None:
                return
            tip = T[:3, 3]
        detect, mark, d = deposit.placement(tip, shift, self.sphere_mode.currentData() == "ride")
        hit = tr.update(detect, active=self._printing_now())  # compared with the deposit points in the table frame
        self.markers.shift(d)
        if hit is not None:
            self.markers.add(mark, tr.colour(hit[1]))
            if shift is not None and self.sphere_mode.currentData() == "ride" and self.ghost_cb.isChecked():
                self.ghosts.add(tip, self.ghost_colour.currentData())               # same deposit, but left in the world frame, one colour
        self._draw_progress()

    def _draw_progress(self, force=False):
        """Redraw the printed section when it changed (at most 4 times a second). The overlay is in the part's rest place, like the path."""
        import time
        view, tr = self.view, self.tracker
        if view is None or not hasattr(view, "show_printed"):
            return
        now = time.monotonic()
        if not force and (tr is None or tr.changed == self._prog_seen or now - self._prog_t < 0.25):
            return
        self._prog_t = now
        if tr is None or not self.show_progress.isChecked():
            view.show_printed(None)
            self._prog_seen = -1
            return
        self._prog_seen = tr.changed
        view.show_printed(tr.printed_lines(), None if tr.head is None else tr.P[tr.head])

    def _printing_now(self, margin=0.1):
        """False while a quick-path job is running and its time is outside every printing move (approach, hops, layer changes).
        The margin must stay small: the approach and lift legs are minimum-jerk over ~1 s, so 0.5 s before or after a window the tip is
        still half of the 20 mm lift away, well inside the deposit tolerance (that dropped a sphere above the first and last layer)."""
        if self.run_type.currentData() == "servo" and self.servo_follow.isChecked() and self.link.servo_deposit is not None:
            return bool(self.link.servo_deposit) and self.link.servo_state.startswith("RUN")   # the servo's own flag: not while it approaches, lowers or hops
        job = self._job
        if not self._job_running or job is None or getattr(job, "windows", None) is None:
            return True
        st, t0 = self.link.joints.stamp(), self.link.path_t0
        if st is None or t0 is None:
            return False
        el = st - t0
        return any(a - margin <= el <= b + margin for a, b in job.windows)

    def _plan_poll(self):
        for line in self.plan.drain():
            self.logview.appendPlainText("[plan] " + line)
        tr = self.tracker
        info = ""
        if tr is not None:
            s = tr.stats()
            info = "spheres %d (sent %d)%s%s" % (
                tr.n, self.markers.sent,
                (", tip near the plan: mean %.1f mm, max %.1f mm" % (s[0] * 1000, s[1] * 1000)) if s else "",
                (", closest approach %.1f mm" % (tr.closest * 1000)) if tr.closest is not None else ", no joint states used yet")
            if self.markers.errors:
                info += "; marker errors %d (%s)" % (self.markers.errors, self.markers.last_error)
            elif self.markers.last_ok:
                info += "; %s" % self.markers.last_ok
            info += " [%s]" % self.markers.backend
        if self.plan.running:
            self.plan_status.setText("MoveIt run in progress (pid %d). %s" % (self.plan.pid, info))
        elif self.plan.proc is not None:
            ok = self.plan.returncode in (0, -2, 130)
            self.plan_status.setText("MoveIt run finished (exit %s; report /tmp/print_plan_report.json). %s" % (self.plan.returncode, info))
            self.plan_status.setStyleSheet("color:%s" % (GREEN if ok else AMBER))
            self.b_mrun.setEnabled(True)
            self.b_mstop.setEnabled(False)

    def _job_compute(self):
        st = self.state
        if st.contract is None or st.robot is None or st.profile is None:
            self.job_label.setText("needs an arm (Setup) and a contract (Part tab)")
            return
        try:
            chain = reach.Chain(st.robot, st.profile["tip_link"], st.profile["joint_names"])
            q0 = np.array([st.q.get(n, 0.0) for n in chain.names])
            p = jobtraj.JobParams(first_layer=self.j_first.value(), n_layers=max(1, self.j_count.value()),
                                  sphere_spacing=self.j_space.value() / 1000.0,
                                  v_max=self.j_speed.value() / 1000.0 if self.j_speed.value() > 0 else None)
            self._builder = jobtraj.JobBuilder(chain, st.contract, st.world_transform(), q0, p)
        except Exception as e:  # noqa: BLE001
            self.job_label.setText("cannot start: %s (the sampler needs ruckig: pip install ruckig in the GUI venv)" % e)
            return
        self._job, self._job_q0 = None, q0
        self.b_jrun.setEnabled(False)
        self.job_label.setText("computing...")

    def _job_step(self):
        b = self._builder
        done = b.step()
        n, m = b.progress
        self.job_bar.setValue(int(100 * n / max(1, m)))
        if not done:
            return
        self._builder = None
        job = b.result()
        if job is None:
            self.job_label.setText("failed: %s" % b.error)
            self.job_label.setStyleSheet("color:%s" % RED)
            return
        self._job = job
        self.b_jrun.setEnabled(True)
        self.job_label.setText("ready: " + job.summary())
        self.job_label.setStyleSheet("color:%s" % GREEN)

    def _job_run(self):
        job = self._job
        if job is None:
            return
        if not self.link.started and not self.link.start():
            self.job_label.setText("ROS connection failed: %s" % self.link.error)
            return
        action = self.link.arm_action()
        if action is None:
            self.job_label.setText("no arm trajectory action server found (is the simulation up with controllers?)")
            return
        cur, _ = self.link.joints.snapshot()
        q = np.array([cur.get(n, np.nan) for n in job.names])
        if not np.all(np.isfinite(q)) or np.max(np.abs(q - self._job_q0)) > 0.05:
            self.job_label.setText("the arm is not where the path was computed from: Move to home (or move it), tick Follow, "
                                   "then Compute again")
            return
        self._new_tracker()
        self._quick_stop_log()
        if self.rec_on.isChecked() and self.state.robot is not None:
            self.qlog = quicklog.QuickLogger(job)
            self.qlog.begin()
            self.link.on_joints = self.qlog.add
            self.rec_label.setText("Recording the quick path...")
        if self.link.send_path(action, job.names, job.t, job.q, job.v):
            self._job_running = True
            self.job_label.setStyleSheet("")
            self.job_label.setText("sent %d points to %s" % (len(job.t), action))

    def _job_poll(self):
        job = self._job
        stt = self.link.path_status
        if stt == "running" and self.link.path_t0 is not None and self.link.joints.stamp() is not None:
            el = self.link.joints.stamp() - self.link.path_t0
            self.job_bar.setValue(int(100 * min(1.0, el / max(job.duration, 1e-6))))
            self.job_label.setText("running: %.0f of %.0f s" % (el, job.duration))
        elif stt in ("done", "cancelled") or stt.startswith("error"):
            self._job_running = False
            if self.qlog is not None and self.qlog.active:
                QtCore.QTimer.singleShot(1200, lambda s=stt: self._quick_finish(s))     # keep logging the settling after the last point
            self.job_bar.setValue(100 if stt == "done" else self.job_bar.value())
            self.job_label.setText(stt)
            self.job_label.setStyleSheet("color:%s" % (GREEN if stt == "done" else AMBER))

    # ---- simulation process ----
    def _start(self):
        cmd = self.cmd.text().strip()
        if not cmd:
            return
        old = leftovers()
        if old:
            text = "Possible leftovers from an earlier run:\n" + "\n".join("  %d  %s" % x for x in old[:8]) + \
                "\n\nStale processes have broken /joint_states before. Start anyway?"
            if QtWidgets.QMessageBox.question(self, "Leftover processes", text) != QtWidgets.QMessageBox.Yes:
                return
        settings.save({"sim_command": cmd})
        self.logview.clear()
        try:
            self.sim.start(cmd, cwd=paths.WORKSPACE)
        except Exception as e:  # noqa: BLE001
            self.log("could not start: %s" % e)
            return
        self.log("simulation started (pid %d): %s" % (self.sim.pid, cmd))
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)

    def _stop(self):
        self.b_stop.setEnabled(False)
        self.sim_status.setText("stopping...")
        QtWidgets.QApplication.processEvents()
        sig = self.sim.stop()
        self.log("simulation stopped (%s)" % sig)

    def shutdown(self):
        """Called when the window closes: do not leave the simulation running behind the GUI."""
        self.timer.stop()
        self.markers.stop()
        self.ghosts.stop()
        if self.plan.running:
            self.plan.stop()
        if self.sim.running:
            self.sim.stop()
        self.link.stop()

    # ---- live connection ----
    def _follow(self, on):
        if on and not self.link.started and not self.link.start():
            self.log("ROS connection failed: %s" % self.link.error)
            self.follow.blockSignals(True)
            self.follow.setChecked(False)
            self.follow.blockSignals(False)

    def _poll(self):
        self._tick_n += 1
        if self._builder is not None:
            self._job_step()
        if self._job_running and self._job is not None:
            self._job_poll()
        if self.plan.proc is not None or self.tracker is not None:
            self._plan_poll()
        for line in self.sim.drain():
            self.logview.appendPlainText(line)
        if self.sim.running:
            self.sim_status.setText("running (pid %d)" % self.sim.pid)
            self.sim_status.setStyleSheet("color:%s" % GREEN)
        elif self.sim.proc is not None:
            self.sim_status.setText("stopped (exit code %s)" % self.sim.returncode)
            self.sim_status.setStyleSheet("color:%s" % (GREEN if self.sim.returncode in (0, -2, 130) else AMBER))
            self.b_start.setEnabled(True)
            self.b_stop.setEnabled(False)
        if not self.link.started:
            return
        self._jog_program_tick()
        if getattr(self, "_moving", False):
            ms = self.link.move_status
            self.scene_label.setText("move to home: %s" % ms)
            if ms in ("done",) or ms.startswith(("failed", "rejected", "finished")):
                self._moving = False
        vals, n = self.link.joints.snapshot()
        age = self.link.joints.age()
        if age is None:
            self.link_status.setText("connected; no /joint_states yet")
        else:
            self.link_status.setText("/joint_states: %d messages, last %.1f s ago" % (n, age))
            self.link_status.setStyleSheet("color:%s" % (GREEN if age < 1.0 else AMBER))
        if n != self._seen_sph:
            self._seen_sph = n
            self._sphere_poll(vals)
        if self.follow.isChecked() and n != self._seen and self.state.robot is not None:
            self._seen = n
            use = {k: v for k, v in vals.items() if k in self.state.robot.joints}
            if use:
                self.state.set_q(use)
        if self._tick_n % 20 == 0:
            d = self.link.discover()
            key = [x for x in d["nodes"] if "controller_manager" in x or "move_group" in x or "gz" in x]
            self.found.setText("nodes: %s\ntrajectory actions: %s" % (", ".join(key) or "none of interest yet",
                                                                      ", ".join(d["actions"]) or "none yet"))


class PlaceholderTab(QtWidgets.QWidget):
    def __init__(self, title, lines):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.addStretch(1)
        h = QtWidgets.QLabel(title)
        h.setStyleSheet("font-size:18px;font-weight:bold")
        v.addWidget(h, alignment=QtCore.Qt.AlignHCenter)
        t = QtWidgets.QLabel("Not built yet. Planned:\n" + "\n".join("  - " + s for s in lines))
        v.addWidget(t, alignment=QtCore.Qt.AlignHCenter)
        v.addStretch(2)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, bench_file=None):
        super().__init__()
        self.setWindowTitle("Print pipeline (proof of concept)")
        self.resize(1400, 850)
        self.state = AppState(bench_file)
        self.logbox = QtWidgets.QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(500)
        self.logbox.setMaximumHeight(110)
        self.view = View3D(self.state, self.log)
        tabs = QtWidgets.QTabWidget()
        self.setup = SetupTab(self.state, self.view, self.log)
        self.part = PartTab(self.state, self.view, self.log)
        self.checks = ChecksTab(self.state, self.view, self.log)
        self.run_tab = RunTab(self.state, self.view, self.log)
        self.setup.speeds_changed.connect(self.run_tab.set_speed_defaults)
        for w, name in ((self.setup, "Setup"), (self.part, "Part"), (self.checks, "Checks"), (self.run_tab, "Run")):
            sa = QtWidgets.QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(w)
            tabs.addTab(sa, name)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(tabs)
        pane = QtWidgets.QWidget()
        pv_ = QtWidgets.QVBoxLayout(pane)
        pv_.setContentsMargins(0, 0, 0, 0)
        pv_.setSpacing(0)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        bar.addWidget(QtWidgets.QLabel("View:"))
        for name in View3D.VIEWS:
            b = QtWidgets.QPushButton(name)
            b.setToolTip("%s view. Drag in the view to orbit freely, scroll to zoom, middle-drag to pan; the axes cube in the "
                         "corner also sets the view." % name)
            b.clicked.connect(lambda _c=False, n=name: self.view.set_view(n))
            bar.addWidget(b)
        ortho = QtWidgets.QCheckBox("Orthographic")
        ortho.setToolTip("Parallel projection: no perspective, useful for the top and side views")
        ortho.toggled.connect(self.view.set_orthographic)
        bar.addSpacing(8)
        bar.addWidget(ortho)
        bar.addStretch(1)
        pv_.addLayout(bar)
        pv_.addWidget(self.view.plotter.interactor, 1)
        split.addWidget(pane)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 1000])
        c = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(c)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(split, 1)
        v.addWidget(self.logbox)
        self.setCentralWidget(c)
        self.setup_file = None
        m = self.menuBar().addMenu("&Setup file")
        m.addAction("Save setup", self._save_setup, QtGui.QKeySequence.Save)
        m.addAction("Save setup as...", self._save_setup_as)
        m.addAction("Load setup...", self._load_setup)
        self.log("workspace: %s" % paths.WORKSPACE)
        self.state.set_placement()          # first draw of table, area and origin

    def log(self, msg):
        self.logbox.appendPlainText(msg)

    # ---- setup files (arm, pose, tool, table, placement, part) ----
    def _save_setup(self):
        if self.setup_file:
            self._write_setup(self.setup_file)
        else:
            self._save_setup_as()

    def _save_setup_as(self):
        os.makedirs(setupfile.SETUPS, exist_ok=True)
        start = self.setup_file or os.path.join(setupfile.SETUPS, "setup_%s.yaml" % (self.state.robot_name or "arm"))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save setup", start, "YAML (*.yaml)")
        if path:
            if not path.lower().endswith((".yaml", ".yml")):
                path += ".yaml"
            self._write_setup(path)

    def _write_setup(self, path):
        data = setupfile.snapshot(self.state, self.part.layer_h.value(), self.part.bead_w.value(), self.part.spacing.value())
        try:
            setupfile.save(path, data)
        except OSError as e:
            self.log("could not save %s: %s" % (path, e))
            return
        self.setup_file = path
        self.setWindowTitle("Print pipeline - %s" % os.path.basename(path))
        settings.save({"last_setup": path})
        self.log("saved setup %s (arm %s, part %s)" % (path, data["robot"], os.path.basename(data["part"]["stl"] or "none")))

    def _load_setup(self):
        start = settings.load().get("last_setup") or setupfile.SETUPS
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load setup", start if os.path.isdir(start) else os.path.dirname(start),
                                                        "YAML (*.yaml *.yml)")
        if path:
            self.open_setup(path)

    def open_setup(self, path):
        try:
            data = setupfile.load(path)
        except (OSError, ValueError, yaml_error()) as e:
            self.log("could not load %s: %s" % (path, e))
            return False
        names = {n for n, _l in profiles.list_profiles()}
        try:
            warns = setupfile.apply_robot_and_table(self.state, data, lambda n: n in names)
        except Exception as e:  # noqa: BLE001
            self.log("could not apply %s: %s" % (path, e))
            return False
        if self.state.robot_name:
            self.setup.select_arm(self.state.robot_name)
        stl, contract = setupfile.part_paths(data)
        sl = data.get("slicer") or {}
        warns += self.part.restore(stl, contract, sl.get("layer_height_mm"), sl.get("bead_width_mm"), sl.get("point_spacing_mm"))
        self.setup_file = path
        self.setWindowTitle("Print pipeline - %s" % os.path.basename(path))
        settings.save({"last_setup": path})
        self.log("loaded setup %s" % path)
        for w in warns:
            self.log("  warning: %s" % w)
        return True

    def closeEvent(self, e):
        self.run_tab.shutdown()
        self.checks.shutdown()
        self.view.plotter.close()
        super().closeEvent(e)


def yaml_error():
    import yaml
    return yaml.YAMLError


def main(argv=None):
    import sys
    app = QtWidgets.QApplication(sys.argv if argv is None else argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
