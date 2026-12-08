"""Clickable view widget in a corner of the 3D view: a generic arm, table and part model in a faint pick box. Faces, edges and
corners of the box set the view direction; the region under the cursor is highlighted.

A second VTK renderer (layer 1) in the top-right corner draws a small cube that turns with the main camera. A click on a face looks
along that axis, a click near an edge or a corner looks along the diagonal (the outer band of a face counts as an edge or corner:
|coordinate| > 0.55 on an axis counts as that axis). Dragging in the corner still orbits the main view, as anywhere else.
No Qt imports; the interactor events come from pyvista.
"""
import numpy as np
import vtk

FACE_LABELS = {(0, -1, 0): "FRONT", (0, 1, 0): "BACK", (-1, 0, 0): "LEFT", (1, 0, 0): "RIGHT", (0, 0, 1): "TOP", (0, 0, -1): "BOTTOM"}
# per face: (text x direction, text y direction); x cross y = outward normal, so the text reads correctly seen from outside
FACE_FRAME = {(0, -1, 0): ((1, 0, 0), (0, 0, 1)), (0, 1, 0): ((-1, 0, 0), (0, 0, 1)), (-1, 0, 0): ((0, -1, 0), (0, 0, 1)),
              (1, 0, 0): ((0, 1, 0), (0, 0, 1)), (0, 0, 1): ((0, -1, 0), (1, 0, 0)), (0, 0, -1): ((0, 1, 0), (1, 0, 0))}
BAND = 0.55           # |coordinate| beyond this (cube half size 1) counts as that axis in a picked direction
CLICK_PX = 4          # press and release closer than this = a click, not a drag


def direction_from_point(p, band=BAND):
    """View direction (unit vector, from the focus towards the camera) for a point picked on the cube surface."""
    s = np.where(np.abs(np.asarray(p, float)) > band, np.sign(p), 0.0)
    n = np.linalg.norm(s)
    return None if n == 0 else s / n


class ViewCube:
    def __init__(self, plotter, on_pick, size_px=120, margin_px=6):
        self.plotter, self.on_pick = plotter, on_pick
        self.size, self.margin = size_px, margin_px
        self.ren = vtk.vtkRenderer()
        self.ren.SetLayer(1)
        self.ren.InteractiveOff()
        self.ren.SetBackgroundAlpha(0.0)
        self.ren.GetActiveCamera().SetViewAngle(30)
        win = plotter.ren_win
        win.SetNumberOfLayers(max(2, win.GetNumberOfLayers()))
        win.AddRenderer(self.ren)
        self._build()
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.001)
        self.picker.PickFromListOn()
        self.picker.AddPickList(self.cube_actor)
        self._press = None
        self._build_highlight()
        self.layout()
        self.sync()
        cam = plotter.renderer.GetActiveCamera()
        self._cam, self._cam_obs = cam, cam.AddObserver("ModifiedEvent", lambda *_: self.sync())
        iren = plotter.iren
        if iren is not None:
            iren.add_observer("LeftButtonPressEvent", self._on_press)
            iren.add_observer("LeftButtonReleaseEvent", self._on_release)
            iren.add_observer("MouseMoveEvent", self._on_move)
            iren.add_observer("ConfigureEvent", lambda *_: self.layout())
        win.AddObserver("WindowResizeEvent", lambda *_: self.layout())

    # ---- drawing ----
    def _add(self, mesh, colour, opacity=1.0, edges=None, lighting=True):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        p = actor.GetProperty()
        p.SetColor(*colour)
        p.SetOpacity(opacity)
        if edges is not None:
            p.SetEdgeVisibility(True)
            p.SetEdgeColor(*edges)
            p.SetLineWidth(1.5)
        if not lighting:
            p.LightingOff()
        self.ren.AddActor(actor)
        return actor

    def _build(self):
        """A generic arm, a work table and a cube part inside a faint pick box: the model shows which way each view looks.
        World layout as in the GUI: arm base at the back (-x), table in front of it (+x), z up. The pick box is what a click hits."""
        import pyvista as pv
        # faint pick box (faces, edges, corners)
        self.cube_actor = self._add(pv.Cube(x_length=2, y_length=2, z_length=2), (0.93, 0.95, 0.98), opacity=0.10,
                                    edges=(0.35, 0.4, 0.5))
        # table: top and legs
        grey = (0.55, 0.58, 0.63)
        self._add(pv.Box(bounds=(-0.05, 0.95, -0.42, 0.42, -0.72, -0.62)), grey)
        for lx in (0.0, 0.9):
            for ly in (-0.36, 0.36):
                self._add(pv.Box(bounds=(lx - 0.03, lx + 0.03, ly - 0.03, ly + 0.03, -1.0, -0.72)), (0.42, 0.45, 0.5))
        # the cube part
        self._add(pv.Box(bounds=(0.32, 0.60, -0.14, 0.14, -0.62, -0.34)), (0.25, 0.5, 0.85), edges=(0.1, 0.2, 0.45))
        # generic arm: base, links, joints, tool
        dark = (0.2, 0.22, 0.27)
        orange = (0.95, 0.55, 0.15)
        self._add(pv.Cylinder(center=(-0.6, 0, -0.93), direction=(0, 0, 1), radius=0.22, height=0.14, resolution=24), dark)
        pts = [(-0.6, 0, -0.86), (-0.6, 0, -0.35), (-0.2, 0, 0.30), (0.45, 0, 0.22)]
        for a, b in zip(pts[:-1], pts[1:]):
            self._add(pv.Line(a, b).tube(radius=0.10, n_sides=16), orange)
        for p in pts[1:]:
            self._add(pv.Sphere(radius=0.14, center=p, theta_resolution=16, phi_resolution=16), dark)
        self._add(pv.Line((0.45, 0, 0.22), (0.45, 0, -0.08)).tube(radius=0.06, n_sides=12), (0.75, 0.78, 0.82))
        self._add(pv.Cone(center=(0.45, 0, -0.14), direction=(0, 0, -1), height=0.12, radius=0.07, resolution=16), (0.85, 0.2, 0.15))
        # axes along the three edges at one corner
        for axis, colour in ((0, (0.85, 0.15, 0.1)), (1, (0.1, 0.65, 0.2)), (2, (0.15, 0.3, 0.9))):
            line = pv.Line((-1.0, -1.0, -1.0), tuple(np.where(np.arange(3) == axis, 1.25, -1.0))).tube(radius=0.04)
            self._add(line, colour, lighting=False)
        self.labels = []
        for (x, y, z), text in FACE_LABELS.items():            # small text on each face, near its upper edge
            actor = self._face_label(text, np.array([x, y, z], float), *FACE_FRAME[(x, y, z)])
            self.ren.AddActor(actor)
            self.labels.append((np.array([x, y, z], float), actor))

    @staticmethod
    def _face_label(text, normal, tx, ty):
        import pyvista as pv
        m = pv.Text3D(text, depth=0.0)
        b = np.array(m.bounds).reshape(3, 2)
        c = b.mean(axis=1)
        width = b[0, 1] - b[0, 0]
        m.points = (m.points - c) * (0.8 / max(width, 1e-6)) + np.array([0.0, 0.80, 0.0])   # 0.8 wide, near the upper edge
        R = np.column_stack([tx, ty, normal])
        m.points = m.points @ R.T + normal * 1.012
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(m)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.3, 0.34, 0.42)
        actor.GetProperty().LightingOff()
        return actor

    def layout(self):
        w, h = self.plotter.ren_win.GetSize()
        if w <= 0 or h <= 0:
            return
        s, m = self.size, self.margin
        self.ren.SetViewport(max(0.0, 1.0 - (s + m) / w), max(0.0, 1.0 - (s + m) / h), max(0.0, 1.0 - m / w), max(0.0, 1.0 - m / h))

    def sync(self):
        """Turn the cube like the main camera (same viewing direction and up)."""
        cam = self.plotter.renderer.GetActiveCamera()
        d = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
        n = np.linalg.norm(d)
        if n == 0:
            return
        c = self.ren.GetActiveCamera()
        c.SetPosition(*(d / n * 7.5))
        c.SetFocalPoint(0, 0, 0)
        c.SetViewUp(*cam.GetViewUp())
        self.ren.ResetCameraClippingRange()
        for normal, actor in getattr(self, "labels", []):                 # only the faces turned towards us (no mirrored text)
            actor.SetVisibility(bool(np.dot(normal, d / n) > 0.35))

    # ---- hover highlight ----
    def _build_highlight(self):
        import pyvista as pv
        self.hl = self._add(pv.Cube(), (1.0, 0.85, 0.2), opacity=0.45, lighting=False)
        self.hl.SetVisibility(False)
        self.hl.PickableOff()
        self._hl_dir = None

    def highlight(self, d):
        """Show the region a click would select for direction d (None hides it); returns True when something changed."""
        key = None if d is None else tuple(np.round(d, 3))
        if key == self._hl_dir:
            return False
        self._hl_dir = key
        if d is None:
            self.hl.SetVisibility(False)
            return True
        s = np.where(np.abs(d) > 1e-6, np.sign(d), 0.0)
        lo, hi = np.empty(3), np.empty(3)
        for i in range(3):
            if s[i] == 0:
                lo[i], hi[i] = -BAND, BAND
            elif s[i] > 0:
                lo[i], hi[i] = BAND, 1.02
            else:
                lo[i], hi[i] = -1.02, -BAND
        import pyvista as pv
        self.hl.GetMapper().SetInputData(pv.Box(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])))
        self.hl.SetVisibility(True)
        return True

    def _on_move(self, *_):
        x, y = self.plotter.iren.get_event_position()
        d = self.pick(x, y) if self._inside(x, y) else None
        if self.highlight(d):
            self.plotter.render()

    # ---- picking ----
    def _inside(self, x, y):
        w, h = self.plotter.ren_win.GetSize()
        v = self.ren.GetViewport()
        return v[0] * w <= x <= v[2] * w and v[1] * h <= y <= v[3] * h

    def _on_press(self, *_):
        x, y = self.plotter.iren.get_event_position()
        self._press = (x, y) if self._inside(x, y) else None

    def _on_release(self, *_):
        if self._press is None:
            return
        x0, y0 = self._press
        self._press = None
        x, y = self.plotter.iren.get_event_position()
        if abs(x - x0) > CLICK_PX or abs(y - y0) > CLICK_PX:
            return
        d = self.pick(x, y)
        if d is not None:
            self.on_pick(d)

    def pick(self, x, y):
        """View direction for a click at display position (x, y), or None when the cube was not hit."""
        if not self.picker.Pick(x, y, 0, self.ren):
            return None
        return direction_from_point(self.picker.GetPickPosition())
