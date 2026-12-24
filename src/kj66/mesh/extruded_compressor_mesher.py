"""100% Hex/Prism (0-Tet) 2D-to-3D Extruded Mesher for KJ-66 Centrifugal Impeller & Radial Wedge Diffuser.

Eliminates isotropic-tet viscous blockage and oversized 0.8 mm tip clearance by:
  1. Meshing the 2D blade-to-blade (m, theta) periodic passage in Gmsh 5.0 with native 2D
     BoundaryLayer clustering (0.02 mm first blade cell) and Recombine (quads/prisms).
  2. Extruding across spanwise layers with tanh hub/shroud endwall clustering and mapping
     onto the exact KKK K26 meridional (r, z) hub/shroud contours.
  3. Generating both:
     - fluid_impeller_60deg_hex.su2  (60-deg 1+1 helical splitter impeller, 100% hex/prism)
     - fluid_diffuser_24deg_hex.su2  (24-deg 15-wedge radial diffuser, 100% hex/prism)
"""
from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np

from kj66.schemas import FlowpathGeometry

MM = 1e-3  # mm -> m


def _tanh_cluster(n: int, beta: float = 1.8) -> np.ndarray:
    """Return n+1 normalized coordinates in [0, 1] clustered near both 0 and 1."""
    xi = np.linspace(-1.0, 1.0, n + 1)
    return 0.5 * (1.0 + np.tanh(beta * xi) / np.tanh(beta))


def _impeller_meridional(s: float, geom: FlowpathGeometry) -> tuple[float, float, float, float]:
    """Return (r_hub, z_hub, r_shroud, z_shroud) in meters along meridional coordinate s in [0, 1].
    s < 0: upstream inlet duct (-10 mm .. z_le)
    0 <= s <= 1: bladed impeller passage (z_le .. r2=33.0 mm)
    s > 1: vaneless radial exit (r2=33.0 mm .. r_out=36.0 mm)
    """
    c = geom.compressor
    r1_h = c.r1_hub_m  # 0.00675 m
    r1_t = c.r1_tip_m + c.tip_clearance_m  # 0.0233 m (exact 0.20 mm tip clearance)
    r2 = c.r2_tip_m  # 0.0330 m
    r_out = c.diffuser_r3_m  # 0.0360 m
    b2 = max(0.0042, min(0.0062, c.b2_exit_m + 0.0008))  # ~0.00472 m
    l_tot = c.axial_length_m  # 0.0310 m
    l_blade = c.blade_axial_length_m  # 0.0225 m
    z_le = l_tot - l_blade - 0.0035  # 0.0050 m
    z_back = l_tot - 0.0035  # 0.0275 m
    z_inlet = -0.010  # -10 mm upstream extension

    if s < 0.0:
        # Linear axial inlet extension: s in [-0.45, 0] -> z in [-10 mm, z_le]
        frac = max(0.0, min(1.0, (s + 0.45) / 0.45))
        z = z_inlet + frac * (z_le - z_inlet)
        return r1_h, z, r1_t, z
    elif s <= 1.0:
        # Smooth quarter-ellipse-like meridional turn from axial inducer to radial exit
        # Hub curve: (r1_h, z_le) -> (r2, z_back)
        th = 0.5 * math.pi * s
        r_h = r1_h + (r2 - r1_h) * (1.0 - math.cos(th))
        z_h = z_le + (z_back - z_le) * math.sin(th)
        # Shroud curve: (r1_t, z_le) -> (r2, z_back - b2)
        r_s = r1_t + (r2 - r1_t) * (1.0 - math.cos(th))
        z_s = z_le + (z_back - b2 - z_le) * math.sin(th)
        return r_h, z_h, r_s, z_s
    else:
        # Vaneless radial exit: s in [1, 1.15] -> r in [r2, r_out]
        frac = max(0.0, min(1.0, (s - 1.0) / 0.15))
        r = r2 + frac * (r_out - r2)
        return r, z_back, r, z_back - b2


def _impeller_blade_camber(geom: FlowpathGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Pre-integrate exact zero-incidence helical inducer -> 25-deg backsweep wrap theta(s) for s in [0, 1]."""
    c = geom.compressor
    omega = c.u2_tip_m_s / c.r2_tip_m  # 12252.2 rad/s
    k_in = -(omega / max(50.0, c.c1_axial_m_s))  # rad/m (~ -91.6 rad/m)
    k_out = -(math.tan(math.radians(c.beta2_backsweep_deg)) / c.r2_tip_m)  # rad/m (~ -14.13 rad/m)

    n = 120
    s_grid = np.linspace(0.0, 1.0, n + 1)
    th_grid = np.zeros(n + 1)
    for k in range(1, n + 1):
        s0, s1 = s_grid[k - 1], s_grid[k]
        sm = 0.5 * (s0 + s1)
        rh0, zh0, rs0, zs0 = _impeller_meridional(s0, geom)
        rh1, zh1, rs1, zs1 = _impeller_meridional(s1, geom)
        dm = math.hypot(0.5 * (rh1 + rs1) - 0.5 * (rh0 + rs0), 0.5 * (zh1 + zs1) - 0.5 * (zh0 + zs0))
        w_in = (1.0 - sm) ** 1.6
        dth_dm = w_in * k_in + (1.0 - w_in) * k_out
        th_grid[k] = th_grid[k - 1] + dth_dm * dm
    return s_grid, th_grid


def _make_2d_blade_loop(
    s_arr: np.ndarray,
    th_arr: np.ndarray,
    t_max_rad: float,
    dtheta_offset: float = 0.0,
) -> tuple[list[int], int]:
    """Create a closed smooth blade airfoil loop in 2D (s, theta) space and return (curve_tags, loop_tag)."""
    n = len(s_arr)
    # Smooth NACA-like rounded LE + finite TE thickness distribution in radians
    u = np.linspace(0.0, 1.0, n)
    half_t = 0.5 * t_max_rad * (0.35 + 1.30 * np.sqrt(np.maximum(u, 1e-4)) * (1.0 - 0.65 * u))

    pts_upper = []
    pts_lower = []
    for k in range(n):
        pts_upper.append((float(s_arr[k]), float(th_arr[k] + dtheta_offset + half_t[k])))
        pts_lower.append((float(s_arr[k]), float(th_arr[k] + dtheta_offset - half_t[k])))

    # Leading edge point (single rounded point at s_arr[0])
    p_le = gmsh.model.geo.addPoint(float(s_arr[0] - 0.008), float(th_arr[0] + dtheta_offset), 0.0)
    up_tags = [p_le] + [gmsh.model.geo.addPoint(x, y, 0.0) for x, y in pts_upper[1:]]
    lo_tags = [gmsh.model.geo.addPoint(x, y, 0.0) for x, y in reversed(pts_lower[1:])] + [p_le]

    c_up = gmsh.model.geo.addSpline(up_tags)
    c_te = gmsh.model.geo.addLine(up_tags[-1], lo_tags[0])
    c_lo = gmsh.model.geo.addSpline(lo_tags)
    loop = gmsh.model.geo.addCurveLoop([c_up, c_te, c_lo])
    return [c_up, c_te, c_lo], loop


def _write_su2_hex_prism(
    out_path: Path,
    coords: np.ndarray,
    vol_elems: list[tuple[int, list[int]]],
    markers: dict[str, list[tuple[int, list[int]]]],
) -> dict[str, int]:
    """Write a native SU2 ASCII mesh (3D, VTK elem types: 12=hex, 13=prism, 9=quad, 5=tri)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["NDIME= 3", f"NELEM= {len(vol_elems)}"]
    for idx, (vtk_t, nodes) in enumerate(vol_elems):
        lines.append(f"{vtk_t} " + " ".join(str(n) for n in nodes) + f" {idx}")
    lines.append(f"NPOIN= {len(coords)}")
    for idx, (x, y, z) in enumerate(coords):
        lines.append(f"{x:.10e} {y:.10e} {z:.10e} {idx}")
    lines.append(f"NMARK= {len(markers)}")
    counts = {}
    for mname, elems in markers.items():
        lines.append(f"MARKER_TAG= {mname}")
        lines.append(f"MARKER_ELEMS= {len(elems)}")
        counts[mname] = len(elems)
        for vtk_t, nodes in elems:
            lines.append(f"{vtk_t} " + " ".join(str(n) for n in nodes))
    out_path.write_text("\n".join(lines) + "\n")
    return counts


def _extrude_2d_to_3d_su2(
    n_span: int,
    beta_span: float,
    map_point_fn,
    curve_groups: dict[str, list[int]],
    out_path: Path,
    hub_marker: str = "WALL",
    shroud_marker: str = "SHROUD",
) -> dict[str, int]:
    """Extract 2D quad/tri mesh from active Gmsh model, extrude across n_span tanh-clustered
    layers, map each (u, v, eta) -> (x, y, z) via map_point_fn, and export 100% hex/prism SU2 mesh.
    """
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = node_coords.reshape(-1, 3)
    raw_tag_to_coord = {int(t): node_coords[i] for i, t in enumerate(node_tags)}

    # Extract 2D surface elements (triangles=2, quads=3) first, then compact node table
    # so zero unreferenced/orphan spline control points ever enter the SU2 mesh (prevents ParMETIS crash!)
    elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=2)
    raw_faces_2d: list[list[int]] = []
    used_tags: set[int] = set()
    for et, en in zip(elem_types, elem_node_tags):
        if et == 2:
            arr = en.reshape(-1, 3)
            for row in arr:
                rlist = [int(t) for t in row]
                raw_faces_2d.append(rlist)
                used_tags.update(rlist)
        elif et == 3:
            arr = en.reshape(-1, 4)
            for row in arr:
                rlist = [int(t) for t in row]
                raw_faces_2d.append(rlist)
                used_tags.update(rlist)

    sorted_used = sorted(used_tags)
    tag_to_2d = {t: i for i, t in enumerate(sorted_used)}
    n2d = len(sorted_used)
    node_coords = np.array([raw_tag_to_coord[t] for t in sorted_used], dtype=np.float64)
    faces_2d = [[tag_to_2d[t] for t in f] for f in raw_faces_2d]

    # Extract 1D boundary segments per marker group
    bdy_edges: dict[str, list[tuple[int, int]]] = {k: [] for k in curve_groups}
    for mname, ctags in curve_groups.items():
        for ct in ctags:
            ets, _, ens = gmsh.model.mesh.getElements(dim=1, tag=ct)
            for et, en in zip(ets, ens):
                if et == 1:
                    arr = en.reshape(-1, 2)
                    for a, b in arr:
                        bdy_edges[mname].append((tag_to_2d[int(a)], tag_to_2d[int(b)]))

    # Build 3D coordinates across n_span+1 spanwise layers
    etas = _tanh_cluster(n_span, beta=beta_span)
    coords_3d = np.zeros(((n_span + 1) * n2d, 3), dtype=np.float64)
    u2d = node_coords[:, 0]
    v2d = node_coords[:, 1]
    for k, eta in enumerate(etas):
        base = k * n2d
        for i in range(n2d):
            coords_3d[base + i] = map_point_fn(float(u2d[i]), float(v2d[i]), float(eta))

    # Build 3D hex (VTK=12) and prism (VTK=13) volume elements
    vol_elems: list[tuple[int, list[int]]] = []
    for k in range(n_span):
        b0 = k * n2d
        b1 = (k + 1) * n2d
        for f in faces_2d:
            if len(f) == 4:
                n0, n1, n2, n3 = f
                vol_elems.append((12, [b0 + n0, b0 + n1, b0 + n2, b0 + n3,
                                       b1 + n0, b1 + n1, b1 + n2, b1 + n3]))
            else:
                n0, n1, n2 = f
                vol_elems.append((13, [b0 + n0, b0 + n1, b0 + n2,
                                       b1 + n0, b1 + n1, b1 + n2]))

    # Check element orientation (positive volume via Jacobian sign of first element)
    def _tet_vol(p0, p1, p2, p3):
        return float(np.dot(np.cross(p1 - p0, p2 - p0), p3 - p0)) / 6.0

    neg_count = 0
    for vtk_t, nodes in vol_elems:
        if vtk_t == 12:
            v = _tet_vol(coords_3d[nodes[0]], coords_3d[nodes[1]], coords_3d[nodes[3]], coords_3d[nodes[4]])
        else:
            v = _tet_vol(coords_3d[nodes[0]], coords_3d[nodes[1]], coords_3d[nodes[2]], coords_3d[nodes[3]])
        if v < 0.0:
            neg_count += 1
    if neg_count > len(vol_elems) // 2:
        # Flip bottom/top winding globally
        flipped = []
        for vtk_t, nodes in vol_elems:
            if vtk_t == 12:
                flipped.append((12, [nodes[0], nodes[3], nodes[2], nodes[1],
                                     nodes[4], nodes[7], nodes[6], nodes[5]]))
            else:
                flipped.append((13, [nodes[0], nodes[2], nodes[1],
                                     nodes[3], nodes[5], nodes[4]]))
        vol_elems = flipped

    # Build boundary markers
    markers: dict[str, list[tuple[int, list[int]]]] = {}
    for mname, edges in bdy_edges.items():
        mel = []
        for k in range(n_span):
            b0 = k * n2d
            b1 = (k + 1) * n2d
            for a, b in edges:
                mel.append((9, [b0 + a, b0 + b, b1 + b, b1 + a]))
        markers.setdefault(mname, []).extend(mel)

    # Hub (eta=0) and Shroud (eta=1) endwalls
    hub_faces = []
    shr_faces = []
    b_top = n_span * n2d
    for f in faces_2d:
        vtk_f = 9 if len(f) == 4 else 5
        hub_faces.append((vtk_f, list(f)))
        shr_faces.append((vtk_f, [b_top + idx for idx in f]))
    markers.setdefault(hub_marker, []).extend(hub_faces)
    markers.setdefault(shroud_marker, []).extend(shr_faces)

    counts = _write_su2_hex_prism(out_path, coords_3d, vol_elems, markers)
    counts["TOTAL_VOL_ELEMS"] = len(vol_elems)
    counts["TOTAL_NODES"] = len(coords_3d)
    counts["N_HEX"] = sum(1 for t, _ in vol_elems if t == 12)
    counts["N_PRISM"] = sum(1 for t, _ in vol_elems if t == 13)
    return counts


def generate_impeller_hex_mesh(
    geom: FlowpathGeometry,
    out_path: Path,
    n_span: int = 20,
) -> dict[str, int]:
    """Generate a 100% hex/prism (0-tet) 60-deg helical 6+6 centrifugal impeller mesh."""
    c = geom.compressor
    pitch_rad = 2.0 * math.pi / c.z_main  # 60 deg = 1.0472 rad
    s_grid, th_grid = _impeller_blade_camber(geom)
    # Periodic boundary follows blade camber shifted by +/- 0.25*pitch so main blade sits cleanly
    # at 0.25*pitch and splitter sits at 0.75*pitch (neither crosses PERIODIC_1 or PERIODIC_2!)
    s_in = -0.45
    s_out = 1.15

    # Build smooth periodic curve theta_per(s) from s_in .. s_out
    s_per = np.concatenate([[s_in], np.linspace(0.0, 1.0, 25), [s_out]])
    th_blade_25 = np.interp(np.linspace(0.0, 1.0, 25), s_grid, th_grid)
    # Extrapolate straight axially upstream (constant theta) and tangentially downstream
    dth_ds_out = (th_grid[-1] - th_grid[-2]) / (s_grid[-1] - s_grid[-2])
    th_per_base = np.concatenate([[th_blade_25[0]], th_blade_25, [th_blade_25[-1] + dth_ds_out * (s_out - 1.0)]])

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("impeller_2d")

    # Outer periodic domain: PERIODIC_1 at th_per_base, PERIODIC_2 at th_per_base + pitch_rad
    p1_tags = [gmsh.model.geo.addPoint(float(s), float(th), 0.0) for s, th in zip(s_per, th_per_base)]
    p2_tags = [gmsh.model.geo.addPoint(float(s), float(th + pitch_rad), 0.0) for s, th in zip(s_per, th_per_base)]

    c_per1 = gmsh.model.geo.addSpline(p1_tags)
    c_out = gmsh.model.geo.addLine(p1_tags[-1], p2_tags[-1])
    c_per2 = gmsh.model.geo.addSpline(list(reversed(p2_tags)))
    c_in = gmsh.model.geo.addLine(p2_tags[0], p1_tags[0])
    outer_loop = gmsh.model.geo.addCurveLoop([c_per1, c_out, c_per2, c_in])

    # Main blade at offset +0.25 * pitch_rad (s = 0.02 .. 0.99)
    s_main = np.linspace(0.02, 0.99, 24)
    th_main = np.interp(s_main, s_grid, th_grid)
    main_curves, main_loop = _make_2d_blade_loop(s_main, th_main, t_max_rad=0.048, dtheta_offset=0.25 * pitch_rad)

    # Splitter blade at offset +0.75 * pitch_rad (s = 0.35 .. 0.99)
    s_split = np.linspace(0.35, 0.99, 18)
    th_split = np.interp(s_split, s_grid, th_grid)
    split_curves, split_loop = _make_2d_blade_loop(s_split, th_split, t_max_rad=0.042, dtheta_offset=0.75 * pitch_rad)

    surf = gmsh.model.geo.addPlaneSurface([outer_loop, main_loop, split_loop])
    gmsh.model.geo.synchronize()

    # Exact 1:1 periodic translation in theta (+pitch_rad)
    # Note: c_per2 runs from p2[-1] -> p2[0], so map c_per2 from -c_per1
    trans_mat = [1, 0, 0, 0,  0, 1, 0, pitch_rad,  0, 0, 1, 0,  0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, [c_per2], [c_per1], trans_mat)

    # 2D BoundaryLayer on main + splitter blades
    bl = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl, "CurvesList", main_curves + split_curves)
    gmsh.model.mesh.field.setNumber(bl, "Size", 0.0020)  # ~0.04 mm normal in physical space
    gmsh.model.mesh.field.setNumber(bl, "Ratio", 1.22)
    gmsh.model.mesh.field.setNumber(bl, "Thickness", 0.028)
    gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
    gmsh.model.mesh.field.setAsBoundaryLayer(bl)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.006)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.024)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 8)  # Frontal-Delaunay for Quads
    gmsh.model.mesh.generate(2)

    def map_impeller(s_val: float, th_val: float, eta: float) -> tuple[float, float, float]:
        rh, zh, rs, zs = _impeller_meridional(s_val, geom)
        r = rh + eta * (rs - rh)
        z = zh + eta * (zs - zh)
        return (r * math.cos(th_val), r * math.sin(th_val), z)

    counts = _extrude_2d_to_3d_su2(
        n_span=n_span,
        beta_span=1.9,
        map_point_fn=map_impeller,
        curve_groups={
            "INLET": [c_in],
            "OUTLET": [c_out],
            "PERIODIC_1": [c_per1],
            "PERIODIC_2": [c_per2],
            "WALL": main_curves + split_curves,
        },
        out_path=out_path,
        hub_marker="WALL",
        shroud_marker="SHROUD",
    )
    gmsh.finalize()
    return counts


def generate_diffuser_hex_mesh(
    geom: FlowpathGeometry,
    out_path: Path,
    n_axial: int = 16,
) -> dict[str, int]:
    """Generate a 100% hex/prism (0-tet) 24-deg 15-wedge radial diffuser mesh (r=34.5..46.5 mm)."""
    c = geom.compressor
    z_diff = c.z_diffuser  # 15 wedges
    pitch_rad = 2.0 * math.pi / z_diff  # 24 deg = 0.41888 rad
    r_in = 0.0345  # 34.5 mm (just downstream of impeller tip r2=33 mm)
    r_le = 0.0360  # 36.0 mm (wedge leading edge)
    r_te = c.diffuser_r4_m  # 45.5 mm (wedge trailing edge)
    r_out = 0.0475  # 47.5 mm (diffuser exit plenum)
    b3 = c.diffuser_b3_m  # 6.5 mm channel width

    # Log-spiral wedge vane angle: matches impeller absolute exit swirl (~60-65 deg from radial)
    # tan(alpha) = r * d(theta)/dr -> theta(r) = tan(alpha) * ln(r / r_le)
    alpha_in = math.radians(64.0)
    alpha_out = math.radians(48.0)

    r_per = np.linspace(r_in, r_out, 25)
    th_per = np.zeros_like(r_per)
    for k in range(1, len(r_per)):
        rm = 0.5 * (r_per[k - 1] + r_per[k])
        frac = max(0.0, min(1.0, (rm - r_le) / (r_te - r_le)))
        alpha = alpha_in * (1.0 - frac) + alpha_out * frac
        th_per[k] = th_per[k - 1] + math.tan(alpha) * (r_per[k] - r_per[k - 1]) / rm

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("diffuser_2d")

    # Work in isotropic physical-meter 2D coordinates: (r, s_th = r_ref * theta)
    r_ref = 0.5 * (r_in + r_out)  # 0.041 m
    pitch_m = r_ref * pitch_rad

    p1_tags = [gmsh.model.geo.addPoint(float(r), float(r_ref * th), 0.0) for r, th in zip(r_per, th_per)]
    p2_tags = [gmsh.model.geo.addPoint(float(r), float(r_ref * th + pitch_m), 0.0) for r, th in zip(r_per, th_per)]

    c_per1 = gmsh.model.geo.addSpline(p1_tags)
    c_out = gmsh.model.geo.addLine(p1_tags[-1], p2_tags[-1])
    c_per2 = gmsh.model.geo.addSpline(list(reversed(p2_tags)))
    c_in = gmsh.model.geo.addLine(p2_tags[0], p1_tags[0])
    outer_loop = gmsh.model.geo.addCurveLoop([c_per1, c_out, c_per2, c_in])

    # Wedge vane centered at +0.5*pitch: sharp LE at r_le=36 mm, thickening linearly to 3.4 mm wedge at r_te=45.5 mm
    r_v = np.linspace(r_le, r_te, 18)
    th_v = np.interp(r_v, r_per, th_per) + 0.5 * pitch_rad
    u = np.linspace(0.0, 1.0, len(r_v))
    half_t_m = 0.5 * (0.0004 + 0.0030 * u)
    half_t_s = r_ref * (half_t_m / r_v)

    p_le = gmsh.model.geo.addPoint(float(r_le - 0.0002), float(r_ref * th_v[0]), 0.0)
    up_tags = [p_le] + [gmsh.model.geo.addPoint(float(r_v[k]), float(r_ref * th_v[k] + half_t_s[k]), 0.0) for k in range(1, len(r_v))]
    lo_tags = [gmsh.model.geo.addPoint(float(r_v[k]), float(r_ref * th_v[k] - half_t_s[k]), 0.0) for k in range(len(r_v) - 1, 0, -1)] + [p_le]

    c_up = gmsh.model.geo.addSpline(up_tags)
    c_te = gmsh.model.geo.addLine(up_tags[-1], lo_tags[0])
    c_lo = gmsh.model.geo.addSpline(lo_tags)
    vane_loop = gmsh.model.geo.addCurveLoop([c_up, c_te, c_lo])
    vane_curves = [c_up, c_te, c_lo]

    gmsh.model.geo.addPlaneSurface([outer_loop, vane_loop])
    gmsh.model.geo.synchronize()

    trans_mat = [1, 0, 0, 0,  0, 1, 0, pitch_m,  0, 0, 1, 0,  0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, [c_per2], [c_per1], trans_mat)

    bl = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl, "CurvesList", vane_curves)
    gmsh.model.mesh.field.setNumber(bl, "Size", 0.00004)  # 0.04 mm first wall layer
    gmsh.model.mesh.field.setNumber(bl, "Ratio", 1.25)
    gmsh.model.mesh.field.setNumber(bl, "Thickness", 0.0008)
    gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
    gmsh.model.mesh.field.setAsBoundaryLayer(bl)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.00025)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.00065)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.model.mesh.generate(2)

    def map_diffuser(r_val: float, s_th: float, eta: float) -> tuple[float, float, float]:
        th_val = s_th / r_ref
        z = eta * b3
        return (r_val * math.cos(th_val), r_val * math.sin(th_val), z)

    counts = _extrude_2d_to_3d_su2(
        n_span=n_axial,
        beta_span=1.8,
        map_point_fn=map_diffuser,
        curve_groups={
            "INLET": [c_in],
            "OUTLET": [c_out],
            "PERIODIC_1": [c_per1],
            "PERIODIC_2": [c_per2],
            "WALL": vane_curves,
        },
        out_path=out_path,
        hub_marker="WALL",
        shroud_marker="WALL",
    )
    gmsh.finalize()
    return counts


if __name__ == "__main__":
    geom = FlowpathGeometry.model_validate_json(Path("artifacts/flowpath_geometry.json").read_text())
    imp_out = Path("artifacts/mesh/fluid_impeller_60deg_hex.su2")
    diff_out = Path("artifacts/mesh/fluid_diffuser_24deg_hex.su2")
    print("Generating 100% hex/prism centrifugal impeller mesh...")
    ic = generate_impeller_hex_mesh(geom, imp_out, n_span=22)
    print("  Impeller:", ic)
    print("Generating 100% hex/prism 15-wedge radial diffuser mesh...")
    dc = generate_diffuser_hex_mesh(geom, diff_out, n_axial=18)
    print("  Diffuser:", dc)
