"""3D scene builders: PyVista meshes only, no Qt."""
import os

import numpy as np
import pyvista as pv


def _apply(mesh, T):
    return mesh.transform(np.asarray(T, float), inplace=False)


def table_mesh(bench):
    box = pv.Box(bounds=(-bench.table_length / 2, bench.table_length / 2,
                         -bench.table_width / 2, bench.table_width / 2, -bench.table_height, 0.0))
    return _apply(box, bench.T_world_table())


def print_area_outline(bench):
    hx, hy = bench.print_area()
    pts = np.array([[-hx, -hy, 0.002], [hx, -hy, 0.002], [hx, hy, 0.002], [-hx, hy, 0.002], [-hx, -hy, 0.002]])
    T = bench.T_world_table()
    w = (T @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    return pv.lines_from_points(w)


def _grid_lines(hx, hy, step, z):
    """Line segments x = k*step and y = k*step over [-hx, hx] x [-hy, hy], through the origin, at height z."""
    xs = np.arange(-np.floor(hx / step + 1e-9), np.floor(hx / step + 1e-9) + 1) * step
    ys = np.arange(-np.floor(hy / step + 1e-9), np.floor(hy / step + 1e-9) + 1) * step
    pts, cells = [], []
    for x in xs:
        cells += [2, len(pts), len(pts) + 1]
        pts += [[x, -hy, z], [x, hy, z]]
    for y in ys:
        cells += [2, len(pts), len(pts) + 1]
        pts += [[-hx, y, z], [hx, y, z]]
    return pv.PolyData(np.array(pts, float), lines=np.array(cells))


def bed_meshes(bench, minor=0.010, major=0.050):
    """The printable area as a print bed: dark plate with a 10 mm grid and brighter 50 mm lines, on the table top.
    Returns (plate, minor_lines, major_lines) in the world frame."""
    hx, hy = bench.print_area()
    T = bench.T_world_table()
    plate = pv.Plane(center=(0, 0, 0.0006), direction=(0, 0, 1), i_size=2 * hx, j_size=2 * hy, i_resolution=1, j_resolution=1)
    return (_apply(plate, T), _apply(_grid_lines(hx, hy, minor, 0.0012), T), _apply(_grid_lines(hx, hy, major, 0.0016), T))


def floor_meshes(bench, size=3.0, step=0.5):
    """Solid floor plane under everything, with a faint coarse grid (default 500 mm)."""
    z = bench.floor_z - 0.002
    cx = 0.4
    plane = pv.Plane(center=(cx, 0.0, z), direction=(0, 0, 1), i_size=size, j_size=size, i_resolution=1, j_resolution=1)
    g = _grid_lines(size / 2, size / 2, step, z + 0.001)
    g.points = g.points + np.array([cx, 0.0, 0.0])
    return plane, g


def part_mesh(stl_path, T_world_part):
    """STL (mm) in the part frame, placed in the world. Same frame as the contract."""
    m = pv.read(stl_path)
    m.points = m.points * 0.001
    return _apply(m, T_world_part)


def path_mesh(contract, T_world_part):
    """One polyline per (layer, path), deposit points only, with a cell scalar `layer_index`."""
    layers = contract.layers()
    index = {l: i for i, l in enumerate(layers)}
    pts, lines, scal = [], [], []
    n = 0
    for layer in layers:
        for path in sorted(set(contract.path[contract.layer == layer].tolist())):
            sel = np.where((contract.layer == layer) & (contract.path == path) & contract.deposit)[0]
            if len(sel) < 2:
                continue
            p = contract.position[sel]
            pts.append(p)
            lines.append(np.r_[len(p), np.arange(n, n + len(p))])
            scal.append(index[layer])
            n += len(p)
    if not pts:
        return pv.PolyData()
    P = np.vstack(pts)
    P = (np.asarray(T_world_part) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    poly = pv.PolyData(P, lines=np.concatenate(lines))
    poly.cell_data["layer_index"] = np.array(scal, float)
    return poly


def layers_up_to(poly, n_layers):
    """Sub-mesh with the first n layers (n >= 1)."""
    if poly.n_cells == 0:
        return poly
    return poly.extract_cells(np.where(poly.cell_data["layer_index"] < n_layers)[0])


def stl_extent(stl_path):
    """(lo, hi) of an STL in m (the file is in mm)."""
    b = np.array(pv.read(stl_path).bounds).reshape(3, 2) * 0.001
    return b[:, 0], b[:, 1]


def origin_triad(length=0.15):
    """World origin (arm base) as three coloured lines and a small sphere: [(mesh, colour), ...]."""
    out = [(pv.Line((0, 0, 0), (length, 0, 0)), "red"), (pv.Line((0, 0, 0), (0, length, 0)), "green"),
           (pv.Line((0, 0, 0), (0, 0, length)), "blue"), (pv.Sphere(radius=0.02, center=(0, 0, 0)), "#bbbbbb")]
    return out


def ray_plane_hit(near, far, z):
    """Where the line through two world points crosses the horizontal plane at height z (None if parallel)."""
    near, far = np.asarray(near, float), np.asarray(far, float)
    d = far - near
    if abs(d[2]) < 1e-12:
        return None
    t = (z - near[2]) / d[2]
    return near + t * d


def click_to_plane(renderer, x, y, z):
    """World point where the mouse ray through display pixel (x, y) meets the plane at height z."""
    pts = []
    for depth in (0.0, 1.0):
        renderer.SetDisplayPoint(float(x), float(y), depth)
        renderer.DisplayToWorld()
        w = renderer.GetWorldPoint()
        pts.append(np.array(w[:3]) / (w[3] if abs(w[3]) > 1e-12 else 1.0))
    return ray_plane_hit(pts[0], pts[1], z)


def _read_mesh(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dae":
        import trimesh
        tm = trimesh.load(path, force="mesh")
        return pv.wrap(tm)
    return pv.read(path)


def shade(mesh, feature_angle=50.0):
    """Clean triangle mesh with fresh normals: consistent winding, split at sharp edges, smooth on curves.
    Normals stored in CAD-exported STL files are often inconsistent and give dark speckles when smooth shaded."""
    m = mesh.extract_surface().triangulate().clean(tolerance=1e-7)
    if m.n_cells == 0:
        return m
    return m.compute_normals(cell_normals=False, point_normals=True, split_vertices=True, feature_angle=feature_angle,
                             consistent_normals=True, auto_orient_normals=False, inplace=False)


def floor_mesh(size=2.0, z=0.0):
    return pv.Plane(center=(0.4, 0.0, z - 0.002), direction=(0, 0, 1), i_size=size, j_size=size, i_resolution=int(size / 0.1),
                    j_resolution=int(size / 0.1))


def robot_visuals(model):
    """[(link, mesh in the link frame, rgba or None)] and a list of warnings for visuals that could not be read."""
    out, warn = [], []
    for v in model.visuals:
        try:
            if v.kind == "mesh":
                m = _read_mesh(model.mesh_path(v)).copy()
                m.points = m.points * np.array(v.scale)
            elif v.kind == "box":
                sx, sy, sz = v.size
                m = pv.Box(bounds=(-sx / 2, sx / 2, -sy / 2, sy / 2, -sz / 2, sz / 2))
            elif v.kind == "cylinder":
                m = pv.Cylinder(radius=v.radius, height=v.length, direction=(0, 0, 1))
            elif v.kind == "sphere":
                m = pv.Sphere(radius=v.radius)
            else:
                continue
            out.append((v.link, shade(_apply(m, v.T)) if v.kind == "mesh" else _apply(m, v.T), v.rgba))
        except Exception as e:  # noqa: BLE001
            warn.append("%s: %s" % (os.path.basename(v.mesh or v.kind), e))
    return out, warn


def mesh_from_triangles(tris_mm):
    """PyVista mesh (metres) from [(a, b, c), ...] triangles given in millimetres."""
    pts = np.asarray(tris_mm, float).reshape(-1, 3) * 0.001
    n = len(pts) // 3
    faces = np.c_[np.full(n, 3), np.arange(3 * n).reshape(n, 3)].ravel()
    return pv.PolyData(pts, faces)


def capsule_meshes(capsules):
    """{group: mesh} from [(a, b, radius, label, group), ...]: a tube with a sphere on each end per capsule."""
    out = {}
    for a, b, r, _label, group in capsules:
        m = pv.Line(tuple(a), tuple(b)).tube(radius=r, n_sides=16, capping=False)
        m = m.merge(pv.Sphere(radius=r, center=tuple(a), theta_resolution=16, phi_resolution=16))
        m = m.merge(pv.Sphere(radius=r, center=tuple(b), theta_resolution=16, phi_resolution=16))
        out[group] = m if group not in out else out[group].merge(m)
    return out


def box_cloud_mesh(centres, rxy, rz):
    """Boxes (half sizes rxy, rxy, rz) at the given points, merged into one mesh (None for no points)."""
    if len(centres) == 0:
        return None
    return pv.PolyData(np.asarray(centres, float)).glyph(
        geom=pv.Cube(x_length=2 * rxy, y_length=2 * rxy, z_length=2 * rz), orient=False, scale=False)
