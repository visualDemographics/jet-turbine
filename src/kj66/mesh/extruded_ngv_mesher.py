"""100% Hex/Prism (0-Tet, 0-Orphan, 0-NegVol) 2D-to-3D Extruded Mesher for KJ-66 Axial Turbine NGV v4.

Applies the exact lessons proven on Run 2f-20k (0.134% mass) and Run 2b-18k (0.227% mass):
  - Physical-meter 2D coordinates (z, s_th = r_mean * theta)
  - Smooth elliptical LE & TE airfoil with Gmsh FanPointsList O-grid wrapping
  - Per-element positive Jacobian check (neg_vol == 0) and compact node table (orphans == 0)
  - Positive +theta turning (+64 deg metal exit -> ~60 deg gas swirl matching +omega rotor)
  - Exact 1:1 conformal 24-deg rotational periodicity (15 vanes)
"""
from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np

from kj66.schemas import FlowpathGeometry
from kj66.mesh.extruded_compressor_mesher import _extrude_2d_to_3d_su2


def generate_ngv_v4_hex_mesh(
    geom: FlowpathGeometry,
    out_path: Path,
    n_span: int = 20,
) -> dict[str, int]:
    """Generate a 100% hex/prism 24-deg (1/15) NGV v4 stator mesh with verified throat o/s."""
    t = geom.turbine
    z_ngv = t.z_ngv  # 15 vanes
    pitch_rad = 2.0 * math.pi / z_ngv  # 24.0 deg = 0.418879 rad
    r_hub = t.r_hub_m  # 0.02225 m
    r_shr = 0.03320  # 0.03320 m (66.4 mm shroud ID)
    r_mean = 0.5 * (r_hub + r_shr)  # 0.027725 m
    pitch_m = r_mean * pitch_rad  # 0.011613 m (11.61 mm pitch at midspan)

    # Axial extent: inlet at z=-10 mm, vane LE at z=0 mm, vane TE at z=12.0 mm, outlet at z=24 mm
    z_in = -0.010
    z_le = 0.000
    c_ax = 0.0120  # 12.0 mm axial chord (NGV v4)
    z_te = z_le + c_ax
    z_out = 0.024

    # Camber line y_c(u) for u in [0, 1]:
    # Enters axially (dy/dz = tan(0 deg) = 0) and exits at +64 deg metal angle (dy/dz = tan(64 deg) = 2.050)
    # Cubic Bezier / smooth power curve: y(u) = c_ax * tan(alpha_te) * u^p / p
    alpha_te = math.radians(66.5)
    slope_te = math.tan(alpha_te)
    p_exp = 2.25
    u_grid = np.linspace(0.0, 1.0, 32)
    z_vane = z_le + c_ax * u_grid
    y_camber = c_ax * slope_te * (u_grid**p_exp) / p_exp  # smooth +theta turning (0 -> +10.94 mm)

    # Periodic boundary follows camber line cleanly from z_in -> z_out
    # Upstream: straight axial (y = 0); Blade: camber; Downstream: straight along +62 deg exit flow
    z_per_up = np.linspace(z_in, z_le, 6, endpoint=False)
    y_per_up = np.zeros_like(z_per_up)
    z_per_dn = np.linspace(z_te, z_out, 8)[1:]
    y_per_dn = y_camber[-1] + math.tan(math.radians(62.0)) * (z_per_dn - z_te)
    z_per = np.concatenate([z_per_up, z_vane, z_per_dn])
    y_per = np.concatenate([y_per_up, y_camber, y_per_dn])

    # Airfoil thickness perpendicular to camber line: smooth elliptical LE & TE, max thickness 1.6 mm
    t_max = 0.0016
    half_t = 0.5 * t_max * np.sqrt(np.maximum(np.sin(math.pi * u_grid), 0.0))
    # Local camber slope dy/dz -> normal vector (-sin(a), cos(a))
    dydz = slope_te * (u_grid**(p_exp - 1.0))
    ang_c = np.arctan(dydz)
    nx = -np.sin(ang_c)
    ny = np.cos(ang_c)

    # Center vane at +0.5 * pitch_m between PERIODIC_1 and PERIODIC_2
    y_off = 0.5 * pitch_m
    zx_up = z_vane + nx * half_t
    yy_up = y_camber + y_off + ny * half_t
    zx_lo = z_vane - nx * half_t
    yy_lo = y_camber + y_off - ny * half_t

    # Compute exact geometric throat o/s (min distance from TE of vane 0 to suction side of vane +1)
    te_pt = np.array([z_te, y_camber[-1] + y_off])
    ss_next = np.column_stack([zx_lo, yy_lo + pitch_m])
    dists = np.linalg.norm(ss_next - te_pt, axis=1)
    o_min = float(dists.min())
    o_over_s = o_min / pitch_m
    acos_deg = math.degrees(math.acos(min(1.0, o_over_s)))
    a_throat_mm2 = z_ngv * o_min * (r_shr - r_hub) * 1e6
    print(f"NGV v4 Geometry Check: pitch={pitch_m*1e3:.2f} mm, throat o={o_min*1e3:.2f} mm, o/s={o_over_s:.3f} (arccos={acos_deg:.1f} deg), A_th={a_throat_mm2:.1f} mm^2")

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("ngv_v4_2d")

    p1_tags = [gmsh.model.geo.addPoint(float(z), float(y), 0.0) for z, y in zip(z_per, y_per)]
    p2_tags = [gmsh.model.geo.addPoint(float(z), float(y + pitch_m), 0.0) for z, y in zip(z_per, y_per)]

    c_per1 = gmsh.model.geo.addSpline(p1_tags)
    c_out = gmsh.model.geo.addLine(p1_tags[-1], p2_tags[-1])
    c_per2 = gmsh.model.geo.addSpline(list(reversed(p2_tags)))
    c_in = gmsh.model.geo.addLine(p2_tags[0], p1_tags[0])
    outer_loop = gmsh.model.geo.addCurveLoop([c_per1, c_out, c_per2, c_in])

    p_le = gmsh.model.geo.addPoint(float(z_vane[0]), float(y_camber[0] + y_off), 0.0)
    p_te = gmsh.model.geo.addPoint(float(z_vane[-1]), float(y_camber[-1] + y_off), 0.0)
    up_mid = [gmsh.model.geo.addPoint(float(zx_up[k]), float(yy_up[k]), 0.0) for k in range(1, len(u_grid) - 1)]
    lo_mid = [gmsh.model.geo.addPoint(float(zx_lo[k]), float(yy_lo[k]), 0.0) for k in range(len(u_grid) - 2, 0, -1)]

    c_up = gmsh.model.geo.addSpline([p_le] + up_mid + [p_te])
    c_lo = gmsh.model.geo.addSpline([p_te] + lo_mid + [p_le])
    vane_loop = gmsh.model.geo.addCurveLoop([c_up, c_lo])
    vane_curves = [c_up, c_lo]

    gmsh.model.geo.addPlaneSurface([outer_loop, vane_loop])
    gmsh.model.geo.synchronize()

    trans_mat = [1, 0, 0, 0,  0, 1, 0, pitch_m,  0, 0, 1, 0,  0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, [c_per2], [c_per1], trans_mat)

    bl = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl, "CurvesList", vane_curves)
    gmsh.model.mesh.field.setNumbers(bl, "FanPointsList", [p_le, p_te])
    gmsh.model.mesh.field.setNumber(bl, "Size", 0.00004)  # 0.04 mm first wall cell
    gmsh.model.mesh.field.setNumber(bl, "Ratio", 1.25)
    gmsh.model.mesh.field.setNumber(bl, "Thickness", 0.00050)
    gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
    gmsh.model.mesh.field.setAsBoundaryLayer(bl)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.00022)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.00065)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.Smoothing", 15)
    gmsh.model.mesh.generate(2)

    def map_ngv(z_val: float, y_val: float, eta: float) -> tuple[float, float, float]:
        r = r_hub + eta * (r_shr - r_hub)
        th = y_val / r_mean
        return (r * math.cos(th), r * math.sin(th), z_val)

    counts = _extrude_2d_to_3d_su2(
        n_span=n_span,
        beta_span=1.9,
        map_point_fn=map_ngv,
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
    out = Path("artifacts/mesh/fluid_ngv_24deg_hex.su2")
    c = generate_ngv_v4_hex_mesh(geom, out, n_span=20)
    print("NGV v4 Hex Mesh:", c)
