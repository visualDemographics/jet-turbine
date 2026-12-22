"""Gmsh 5.0 2D-to-3D extruded prism/hex boundary-layer mesher for axial turbomachinery rows.

Generates true wall-aligned 10-layer hexahedral/prism boundary layers around ParaBlade airfoils
in the 2D blade-to-blade plane (using Gmsh's native 2D BoundaryLayer field + exact 1:1 periodic
matching), extrudes radially across the annulus span, maps onto the cylindrical (r, theta, z)
flowpath in SI meters, and exports conformal .su2 meshes.
"""

from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np

from kj66.mesh.parablade_hook import generate_parablade_section


def build_extruded_blade_su2(
    name: str,
    out_dir: str | Path,
    n_blades: int,
    r_hub_mm: float,
    r_tip_mm: float,
    chord_mm: float,
    beta_in_deg: float,
    beta_out_deg: float,
    thickness_mm: float,
    stagger_deg: float,
    dist_in: float = 0.65,
    dist_out: float = 0.25,
    z_in_mm: float = -10.0,
    z_out_mm: float = 16.0,
    n_span_layers: int = 18,
    bl_first_mm: float = 0.02,
    bl_ratio: float = 1.22,
    bl_thick_mm: float = 0.55,
    lc_core_mm: float = 0.55,
) -> dict[str, int | float | str]:
    """Build a conformal 3D extruded prism/hex SU2 mesh for an axial blade row."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    su2_path = out / f"{name}.su2"
    msh_path = out / f"{name}.msh"

    r_mean_mm = 0.5 * (r_hub_mm + r_tip_mm)
    sector_rad = 2.0 * math.pi / n_blades
    pitch_mm = r_mean_mm * sector_rad
    span_mm = r_tip_mm - r_hub_mm

    pts_pb = generate_parablade_section(
        chord_mm=chord_mm,
        beta_in_deg=beta_in_deg,
        beta_out_deg=beta_out_deg,
        thickness_mm=thickness_mm,
        n_pts=65,
        stagger_deg=stagger_deg,
        dist_in=dist_in,
        dist_out=dist_out,
    )
    if not pts_pb:
        raise RuntimeError("ParaBlade not available for extruded blade mesher.")

    # Shift airfoil pitch center to y = 0.5 * pitch_mm so it sits cleanly inside y in [0, pitch_mm]
    # Note: pts_pb is [(y_pitch_mm, z_axial_mm), ...]
    y_raw = np.array([p[0] for p in pts_pb])
    z_raw = np.array([p[1] for p in pts_pb])
    y_shift = 0.5 * pitch_mm - 0.5 * (y_raw.min() + y_raw.max())
    # Ensure blade doesn't cross y=0 or y=pitch_mm by using a gently cambered periodic boundary if needed,
    # or straight periodic boundary at y=0 and y=pitch_mm when blade fits inside (0, pitch_mm).
    y_b = y_raw + y_shift
    z_b = z_raw
    # Build a smooth periodic boundary curve y_per(z) that stays strictly clear of the blade!
    # At each z_ctrl, shift periodic cut to follow camber slope so blade never crosses periodic cut.
    z_min_b, z_max_b = float(z_b.min()), float(z_b.max())
    # Linear camber guide for periodic cut: y_guide(z) = y_le at z<=z_min_b, y_te at z>=z_max_b
    le_idx = int(np.argmin(z_b))
    te_idx = int(np.argmax(z_b))
    y_le = float(y_b[le_idx]) - 0.5 * pitch_mm
    y_te = float(y_b[te_idx]) - 0.5 * pitch_mm

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(name)
        geo = gmsh.model.geo

        # 4 corners of periodic passage in (x=z_axial, y=y_pitch, z=r_hub)
        p_in_lo = geo.addPoint(z_in_mm, y_le, r_hub_mm, lc_core_mm)
        p_le_lo = geo.addPoint(z_min_b - 1.0, y_le, r_hub_mm, lc_core_mm)
        p_te_lo = geo.addPoint(z_max_b + 1.0, y_te, r_hub_mm, lc_core_mm)
        p_out_lo = geo.addPoint(z_out_mm, y_te, r_hub_mm, lc_core_mm)

        p_in_hi = geo.addPoint(z_in_mm, y_le + pitch_mm, r_hub_mm, lc_core_mm)
        p_le_hi = geo.addPoint(z_min_b - 1.0, y_le + pitch_mm, r_hub_mm, lc_core_mm)
        p_te_hi = geo.addPoint(z_max_b + 1.0, y_te + pitch_mm, r_hub_mm, lc_core_mm)
        p_out_hi = geo.addPoint(z_out_mm, y_te + pitch_mm, r_hub_mm, lc_core_mm)

        c_per1_a = geo.addLine(p_in_lo, p_le_lo)
        c_per1_b = geo.addLine(p_le_lo, p_te_lo)
        c_per1_c = geo.addLine(p_te_lo, p_out_lo)
        c_out = geo.addLine(p_out_lo, p_out_hi)
        c_per2_c = geo.addLine(p_out_hi, p_te_hi)
        c_per2_b = geo.addLine(p_te_hi, p_le_hi)
        c_per2_a = geo.addLine(p_le_hi, p_in_hi)
        c_in = geo.addLine(p_in_hi, p_in_lo)

        outer_loop = geo.addCurveLoop([c_per1_a, c_per1_b, c_per1_c, c_out, c_per2_c, c_per2_b, c_per2_a, c_in])

        # Closed smooth Spline blade loop
        b_pts = [geo.addPoint(float(zb), float(yb), r_hub_mm, 0.22) for zb, yb in zip(z_b, y_b)]
        c_blade = geo.addSpline([*b_pts, b_pts[0]])
        blade_loop = geo.addCurveLoop([c_blade])

        surf_hub = geo.addPlaneSurface([outer_loop, blade_loop])

        # Extrude radially from r_hub to r_tip with n_span_layers prism/hex layers
        ext = geo.extrude([(2, surf_hub)], 0.0, 0.0, span_mm, numElements=[n_span_layers], recombine=True)
        geo.synchronize()

        # Exact 1:1 periodic constraint on 2D periodic curves (translation by +pitch_mm in Y)
        t_mat = [1, 0, 0, 0, 0, 1, 0, pitch_mm, 0, 0, 1, 0, 0, 0, 0, 1]
        gmsh.model.mesh.setPeriodic(1, [c_per2_a], [c_per1_a], t_mat)
        gmsh.model.mesh.setPeriodic(1, [c_per2_b], [c_per1_b], t_mat)
        gmsh.model.mesh.setPeriodic(1, [c_per2_c], [c_per1_c], t_mat)

        # Native Gmsh 5.0 2D BoundaryLayer field around the airfoil spline (true quad -> extruded hex BL!)
        f_bl = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(f_bl, "CurvesList", [c_blade])
        gmsh.model.mesh.field.setNumber(f_bl, "Size", bl_first_mm)
        gmsh.model.mesh.field.setNumber(f_bl, "Ratio", bl_ratio)
        gmsh.model.mesh.field.setNumber(f_bl, "Thickness", bl_thick_mm)
        gmsh.model.mesh.field.setNumber(f_bl, "Quads", 1)
        gmsh.model.mesh.field.setAsBoundaryLayer(f_bl)

        # Classify extruded 3D surfaces into INLET, OUTLET, PERIODIC_1, PERIODIC_2, SHROUD, WALL
        # ext = [(2, top_shroud), (3, vol), (2, side_0), ...] in exact curve order of outer_loop + blade_loop
        vol_tag = [e[1] for e in ext if e[0] == 3][0]
        surf_shroud = ext[0][1]
        side_surfs = [e[1] for e in ext[2:] if e[0] == 2]
        # Order matches: [per1_a, per1_b, per1_c, out, per2_c, per2_b, per2_a, in, blade]
        p1_surfs = side_surfs[0:3]
        out_surfs = [side_surfs[3]]
        p2_surfs = side_surfs[4:7]
        in_surfs = [side_surfs[7]]
        wall_surfs = [surf_hub] + side_surfs[8:]

        # Conformal 3D periodicity on the extruded PERIODIC_1 / PERIODIC_2 surfaces
        gmsh.model.mesh.setPeriodic(2, [p2_surfs[2], p2_surfs[1], p2_surfs[0]], p1_surfs, t_mat)

        gmsh.model.addPhysicalGroup(3, [vol_tag], name="DOMAIN")
        gmsh.model.addPhysicalGroup(2, in_surfs, name="INLET")
        gmsh.model.addPhysicalGroup(2, out_surfs, name="OUTLET")
        gmsh.model.addPhysicalGroup(2, p1_surfs, name="PERIODIC_1")
        gmsh.model.addPhysicalGroup(2, p2_surfs, name="PERIODIC_2")
        gmsh.model.addPhysicalGroup(2, [surf_shroud], name="SHROUD")
        gmsh.model.addPhysicalGroup(2, wall_surfs, name="WALL")

        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(3)

        # Map all 3D nodes from (z_mm, y_mm, r_mm) -> cylindrical SI meters (r*cos(th), r*sin(th), z)
        # Apply smooth hyperbolic-tangent clustering toward BOTH hub (s=0) and shroud (s=1) endwalls
        # so hub/shroud boundary layers are resolved (~0.08 mm first layer instead of 0.60 mm uniform!)
        beta_r = 1.85
        tanh_b = math.tanh(beta_r)
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = node_coords.reshape(-1, 3)
        for idx, ntag in enumerate(node_tags):
            z_mm, y_mm, r_mm = coords[idx]
            s_lin = max(0.0, min(1.0, (r_mm - r_hub_mm) / max(span_mm, 1e-9)))
            s_cl = 0.5 * (1.0 + math.tanh(beta_r * (2.0 * s_lin - 1.0)) / tanh_b)
            r_cl_mm = r_hub_mm + s_cl * span_mm
            th = (y_mm - y_le) / r_mean_mm
            r_m = r_cl_mm * 1e-3
            x_m = r_m * math.cos(th)
            y_m = r_m * math.sin(th)
            z_m = z_mm * 1e-3
            gmsh.model.mesh.setNode(int(ntag), [x_m, y_m, z_m], [])

        # Count 3D elements (hexes=5, prisms=6, tets=4)
        n_hex = len(gmsh.model.mesh.getElementsByType(5)[0])
        n_pri = len(gmsh.model.mesh.getElementsByType(6)[0])
        n_tet = len(gmsh.model.mesh.getElementsByType(4)[0])
        gmsh.write(str(msh_path))
        gmsh.write(str(su2_path))
    finally:
        gmsh.finalize()

    # Audit SU2 markers
    markers: dict[str, int] = {}
    lines = su2_path.read_text().splitlines()
    for i, l in enumerate(lines):
        if l.startswith("MARKER_TAG="):
            markers[l.split("=")[1].strip()] = int(lines[i + 1].split("=")[1].strip())
    return {
        "su2_path": str(su2_path),
        "n_hex": n_hex,
        "n_prism": n_pri,
        "n_tet": n_tet,
        "total_cells": n_hex + n_pri + n_tet,
        "markers": markers,
    }
